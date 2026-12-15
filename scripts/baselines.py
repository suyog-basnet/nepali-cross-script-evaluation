"""Repeat notebook 03's validation search, with portable, pickle-free linear weights."""
import argparse
import json
import time

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from dataset import LABELS, SEEDS, load_data, save_csv
from evaluate_consistency import ARTIFACTS, RESULTS, export, scores, verify_run
from limited import headroom


GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
FEATURES = ['char_2-5', 'word_1-2+char_3-5']
MODELS = {'logreg': 'TF-IDF + Logistic Regression', 'svm': 'TF-IDF + Linear SVM'}


def vectorizer(name):
    if name == FEATURES[0]:
        return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2,
                               sublinear_tf=True, max_features=400000)
    return FeatureUnion([(kind, TfidfVectorizer(analyzer=kind, ngram_range=rng, min_df=2,
                                              sublinear_tf=True, max_features=size))
                         for kind, rng, size in [('word', (1, 2), 200000), ('char', (3, 5), 300000)]])


def estimator(name, c, seed=SEEDS[0]):
    return (LinearSVC(C=c, random_state=seed) if name == 'svm' else
            LogisticRegression(alpha=1/c, max_iter=2000, random_state=seed))


def run_name(name, seed):
    return f'baselines/{name}' + ('' if seed == SEEDS[0] else f'/seed_{seed}')


def weight_path(name, seed):
    return ARTIFACTS / (f'{name}.npz' if seed == SEEDS[0] else f'{name}_{seed}.npz')


def fit_selected(name, seed, data, x, features, c):
    headroom()
    start = time.monotonic()
    clf = estimator(name, c, seed).fit(x['train'], [r['sentiment'] for r in data['train']])
    if list(clf.classes_) != LABELS:
        raise ValueError('Unexpected label order in linear weights')
    pred = {k: clf.predict(matrix).tolist() for k, matrix in x.items() if k != 'train'}
    val = scores([r['sentiment'] for r in data['validation']], pred['validation'])
    record = dict(model=name, features=features, C=c, val_accuracy=val['accuracy'],
                  val_macro_f1=val['macro_f1'], seconds=round(time.monotonic()-start, 2))
    ARTIFACTS.mkdir(exist_ok=True)
    np.savez_compressed(weight_path(name, seed), weights=clf.coef_, bias=clf.intercept_,
                        labels=np.array(LABELS), features=features)
    return pred, record


def fit_runs(data, name, features, c, history=None):
    # Tune once, then vary the solver seed with the validation-selected configuration fixed.
    vec = vectorizer(features)
    x = {'train': vec.fit_transform([r['text'] for r in data['train']])}
    x.update({k: vec.transform([r['text'] for r in rs]) for k, rs in data.items() if k != 'train'})
    first = None
    for seed in SEEDS if history else SEEDS[1:]:
        pred, record = fit_selected(name, seed, data, x, features, c)
        config = dict(model=MODELS[name], seed=seed, selected_features=features,
                      selected_C=c, sklearn=sklearn.__version__)
        if seed == SEEDS[0]:
            config['search_grid'] = dict(features=FEATURES, C=GRID)
        else:
            config['selection_run'] = run_name(name, SEEDS[0])
        result = export(run_name(name, seed), config, data, pred, history if seed == SEEDS[0] else [record])
        if seed == SEEDS[0]:
            first = result
    return first


def repeat_selected():
    data = load_data()
    for name in MODELS:
        run = run_name(name, SEEDS[0])
        verify_run(run, data)
        cfg = json.loads((RESULTS / run / 'config.json').read_text())
        fit_runs(data, name, cfg['selected_features'], cfg['selected_C'])


def train():
    data = load_data()
    text = {k: [r['text'] for r in rs] for k, rs in data.items()}
    y = {k: [r['sentiment'] for r in rs] for k, rs in data.items()}
    search = {k: [] for k in MODELS}
    for feature in FEATURES:
        headroom()
        vec = vectorizer(feature)
        x = vec.fit_transform(text['train'])
        val = vec.transform(text['validation'])
        for name, history in search.items():
            for c in GRID:
                headroom()
                t = time.monotonic()
                clf = estimator(name, c).fit(x, y['train'])
                out = scores(y['validation'], clf.predict(val))
                history.append(dict(model=name, features=feature, C=c, val_accuracy=out['accuracy'],
                                    val_macro_f1=out['macro_f1'], seconds=round(time.monotonic()-t, 2)))
        del vec, x, val
    comparison, by_form = [], []
    for name, history in search.items():
        headroom()
        ranked = sorted(history, key=lambda r: (-r['val_macro_f1'], r['C']))
        save_csv(RESULTS / 'baselines' / f'{name}_validation_search.csv', ranked)
        best = ranked[0]
        result = fit_runs(data, name, best['features'], best['C'], history)
        test = result['test']
        comparison.append({'Model': MODELS[name], 'Features': best['features'], 'C': best['C'],
                           'Val Macro-F1': best['val_macro_f1'], 'Test Accuracy': test['accuracy'],
                           'Test Macro-Precision': test['macro_precision'], 'Test Macro-Recall': test['macro_recall'],
                           'Test Macro-F1': test['macro_f1'], **{f'Test Macro-F1 ({s})': m['macro_f1']
                                                              for s, m in test['per_script'].items()}})
        for form, stats in test['per_script'].items():
            by_form.append({'Model': MODELS[name], 'Script': form, 'n': stats['n'],
                            'Accuracy': stats['accuracy'], 'Macro-F1': stats['macro_f1']})
    save_csv(RESULTS / 'baselines/baseline_comparison.csv', comparison)
    save_csv(RESULTS / 'baselines/baseline_per_script.csv', by_form)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat-selected', action='store_true', help='Run the other seeds using saved search results')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        repeat_selected() if args.repeat_selected else train()
