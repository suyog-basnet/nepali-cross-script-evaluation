"""Recompute comparisons and paired uncertainty from aligned prediction files."""
from collections import defaultdict
import itertools
import json

import numpy as np
from sklearn.metrics import confusion_matrix

from dataset import (CONTROL, DATA, FORMS, LABELS, ROOT, SEEDS, SOURCE, SPLITS, digest, identity, load_data,
                     read_csv, save_csv, save_json)
from evaluate_consistency import RESULTS, agreement, hashes, metrics, scores, verify_run
from paired_analysis import comparisons, flip_analysis, grouped_confusions


OUT = RESULTS / 'comparison'
NAMES = {'logreg': 'Logistic regression', 'svm': 'Linear SVM', 'bilstm': 'BiLSTM',
         'xlmr': 'XLM-R', 'muril': 'MuRIL'}
BASELINES = ('logreg', 'svm')
BOOTSTRAPS = 10000
BOOT_SEED = 2026
FLIPS = {f'flip_{a}_{b}': (a, b) for a, b in itertools.combinations(FORMS, 2)}
RATES = ['CCR', 'PFR', 'CCCR', 'consistent_wrong', *FLIPS]


def runs(model):
    if model in BASELINES:
        from baselines import run_name
        return [run_name(model, seed) for seed in SEEDS]
    return [f'{model}/seed_{seed}' for seed in SEEDS]


def name(model):
    return NAMES[model.removesuffix('_augmented')] + (' + augmentation' if model.endswith('_augmented') else '')


def checked_run(model, run, data):
    """Ensure a score, its data, its predictions and its selected epoch all agree."""
    folder = RESULTS / run
    records = verify_run(run, data)
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    history = read_csv(folder / 'training_history.csv')
    best = max(float(r['val_macro_f1']) for r in history)
    if config['labels'] != LABELS or config['fit_on'] != 'train' or config['selection_metric'] != 'validation macro-F1':
        raise ValueError(f'Unexpected evaluation protocol for {run}')
    if model not in BASELINES:
        if (config['model'] != model.removesuffix('_augmented') or
                config['augmentation'] != model.endswith('_augmented') or
                run != f"{model}/seed_{config['seed']}" or
                int(max(history, key=lambda r: float(r['val_macro_f1']))['epoch']) != config['best_epoch']):
            raise ValueError(f'Wrong model, seed or epoch for {run}')
    else:
        reference = runs(model)[0]
        if (run != runs(model)[SEEDS.index(config['seed'])] or
                (run != reference and config.get('selection_run') != reference)):
            raise ValueError(f'Wrong baseline seed or reference for {run}')
        search = read_csv(RESULTS / reference / 'training_history.csv')
        selected = min(search, key=lambda r: (-float(r['val_macro_f1']), float(r['C'])))
        if (selected['features'], float(selected['C'])) != (config['selected_features'], config['selected_C']):
            raise ValueError(f'Wrong validation selection for {run}')
    result = {k: metrics(v) for k, v in records.items()}
    result['consistency'], groups = agreement(records['triplets'])
    result['provisional'] = config['provisional']
    if (abs(result['validation']['macro_f1'] - best) > 1e-10 or
            result != json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))):
        raise ValueError(f'Predictions disagree with saved metrics or validation history for {run}')
    stored = read_csv(folder / 'triplet_groups.csv')
    if stored != [{k: str(v) for k, v in r.items()} for r in groups]:
        raise ValueError(f'Wrong triplet details for {run}')
    return records, result, groups


def indicators(group):
    return [group['consistent'], 1 - group['consistent'], group['all_correct'], group['consistent_wrong'],
            *(int(group[a] != group[b]) for a, b in FLIPS.values())]


def intervals(values, weights):
    """Rows are independent opinions. Each cell is already averaged over fixed seeds."""
    samples = weights @ values
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return {k: dict(estimate=float(est), low=float(l), high=float(h))
            for k, est, l, h in zip(RATES, values.mean(axis=0), lo, hi, strict=True)}


def breakdown(records, data):
    from prepare_triplets import classify_romanized_row
    for split in ('test', 'triplets'):
        sections = defaultdict(list)
        for r, original in zip(records[split], data[split], strict=True):
            sections['script', r['script']].append(r)
            if split == 'test':
                sections['source', r['source']].append(r)
                sections['source_script', r['source'] + '/' + r['script']].append(r)
                category = (classify_romanized_row(original['text'])
                            if r['script'] == 'romanized' else 'devanagari')
                sections['heuristic', category].append(r)
        for (dimension, category), subset in sorted(sections.items()):
            stats = scores([r['true_sentiment'] for r in subset], [r['predicted_sentiment'] for r in subset])
            yield split, dimension, category, stats


def matched_pairs(rows):
    pairs = [dict(r, group_id=r['split_group_id']) for r in rows if r['source'] == 'romanized_sentiment']
    stats, _ = agreement(pairs, FORMS[:2])
    return dict(pairs=stats['groups'], pair_flip=stats['PFR'], pair_both_correct=stats['CCCR'])


def controlled_subsets(ids, data, values):
    gold = {r['group_id']: r['sentiment'] for r in data['triplets']}
    source = {r['group_id']: identity(r['id'])[0] for r in read_csv(SOURCE)}
    for dimension, labels in [('sentiment', gold), ('source', source)]:
        for key in sorted({labels[g] for g in ids}):
            mask = [labels[g] == key for g in ids]
            yield dict(dimension=dimension, category=key, groups=sum(mask),
                       **dict(zip(RATES, values[mask].mean(axis=0), strict=True)))


def compare():
    data = load_data()
    freeze = json.loads((CONTROL / 'FROZEN.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT / 'reports/leakage_report.json').read_text(encoding='utf-8'))
    if (audit['freeze'] != freeze or audit['split_sha256'] != {k: digest(p) for k, p in SPLITS.items()}
            or audit.get('variant_sha256') != digest(DATA / 'augmented/train_variants.csv')
            or audit.get('reserved_sha256') != digest(SOURCE)
            or any(not r['retained_reason'] for r in audit['near_matches_cosine_ge_0.85'])):
        raise ValueError('Run check_splits.py --report and resolve leakage flags before comparing')
    selection = json.loads((RESULTS / 'augmentation_selection.json').read_text(encoding='utf-8'))
    chosen = selection['selected']
    augmented = f'{chosen}_augmented'
    ids = sorted({r['group_id'] for r in data['triplets']})
    n = len(ids)
    rng = np.random.default_rng(BOOT_SEED)
    weights = rng.multinomial(n, np.ones(n) / n, size=BOOTSTRAPS) / n
    all_runs, per_slice, overall, matrices, groups_by_model, errors = [], [], [], {}, {}, []
    units = {key:i for i,key in enumerate(sorted({r['split_group_id'] for r in data['test']}))}
    test_counts, all_groups = defaultdict(list), defaultdict(dict)
    subsets = []
    for model in [*NAMES, augmented]:
        per_seed, indicators_by_seed, cm = [], [], []
        sections = defaultdict(list)
        for run in runs(model):
            records, result, groups = checked_run(model, run, data)
            groups.sort(key=lambda g: g['group_id'])
            if [g['group_id'] for g in groups] != ids:
                raise ValueError(f'Missing paired groups in {run}')
            flags = np.array([indicators(g) for g in groups])
            all_groups[model][run] = groups
            indicators_by_seed.append(flags)
            for g in groups:
                if not g['all_correct']:
                    errors.append(dict(run=run, **g))
            test = records['test']
            test_counts[model].append(grouped_confusions(test, units))
            cm.append(confusion_matrix([r['true_sentiment'] for r in test],
                                       [r['predicted_sentiment'] for r in test], labels=LABELS))
            for split, dim, category, stats in breakdown(records, data):
                sections[split, dim, category].append(stats)
            stats = dict(val_macro_f1=result['validation']['macro_f1'],
                         test_accuracy=result['test']['accuracy'], test_macro_f1=result['test']['macro_f1'],
                         test_macro_precision=result['test']['macro_precision'],
                         test_macro_recall=result['test']['macro_recall'],
                         **dict(zip(RATES, flags.mean(axis=0))), **matched_pairs(test))
            per_seed.append(stats)
            all_runs.append(dict(model=model, run=run, provisional=freeze['provisional'], **stats,
                                 **{k: result['consistency'][k] for k in ('groups', 'consistent', 'all_correct')}))
        matrices[model] = np.mean(cm, axis=0)
        values = groups_by_model[model] = np.mean(indicators_by_seed, axis=0)
        subsets.extend(dict(model=model, **stats) for stats in controlled_subsets(ids, data, values))
        row = dict(model=model, runs=len(per_seed), provisional=freeze['provisional'], groups=n)
        for key in per_seed[0]:
            nums = [v[key] for v in per_seed]
            row[key] = nums[0] if key == 'pairs' else float(np.mean(nums))
            if key != 'pairs':
                row[key + '_sd'] = 0.0 if len(set(nums)) == 1 else float(np.std(nums, ddof=1))
        for key, ci in intervals(values, weights).items():
            row[key + '_low'], row[key + '_high'] = ci['low'], ci['high']
        overall.append(row)
        for (split, dim, category), records in sections.items():
            per_slice.append(dict(model=model, split=split, dimension=dim, category=category,
                                  n=records[0]['n'], **{k: float(np.mean([s[k] for s in records]))
                                                       for k in ('accuracy', 'macro_f1')}))
    by_model = {r['model']: r for r in overall}
    validation = {k: by_model[k]['val_macro_f1'] for k in ('muril', 'xlmr')}
    if (chosen != max(validation, key=validation.get) or
            any(abs(v - selection['validation_macro_f1'][k]) > 1e-10 for k, v in validation.items())):
        raise ValueError('Augmentation selection disagrees with validation predictions')
    contrasts = []
    for a, b in [(augmented, chosen), *[(chosen, k) for k in BASELINES]]:
        delta = groups_by_model[a] - groups_by_model[b]
        for key, ci in intervals(delta, weights).items():
            contrasts.append(dict(model=a, reference=b, metric=key, **ci))
    tests = comparisons(test_counts, groups_by_model, weights, by_model, BOOTSTRAPS, BOOT_SEED)
    flip_summary, flips = flip_analysis(all_groups)
    save_csv(OUT / 'paired_tests.csv', tests)
    save_csv(OUT / 'flip_summary.csv', flip_summary)
    save_csv(OUT / 'flip_events.csv', flips, ['model','run','group_id','gold','form_a','form_b','prediction_a','prediction_b','outcome'])
    save_csv(OUT / 'by_run.csv', all_runs)
    save_csv(OUT / 'models.csv', overall)
    save_csv(OUT / 'breakdown.csv', per_slice)
    save_csv(OUT / 'controlled_subsets.csv', subsets)
    save_csv(OUT / 'paired_differences.csv', contrasts)
    save_csv(OUT / 'errors.csv', errors, ['run', 'group_id', 'gold', *FORMS, 'consistent', 'all_correct', 'consistent_wrong'])
    save_json(OUT / 'protocol.json', dict(data_sha256=hashes(), freeze=freeze, seeds=SEEDS,
              variant_sha256=digest(DATA / 'augmented/train_variants.csv'), selection=selection,
              interval='Paired percentile bootstrap. Resample full test clusters or controlled opinions, then average seed scores.',
              test_clusters=len(units), tests=len(tests), correction='Holm across all model pairs and three endpoints',
              inference='Two-sided model swaps on complete clusters across all seeds. Exact for CCR and CCCR. Monte Carlo for test Macro-F1.',
              draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED, confidence=0.95))
    from figures import figures
    from report import write_report
    figures(overall, per_slice, matrices)
    write_report(data, by_model, per_slice, subsets, contrasts, freeze, chosen, tests, flip_summary)
    print(f'Checked {len(all_runs)} runs on {len(data["test"])} test rows and {n} triplets.')
    for row in overall:
        print(name(row['model']), *(f'{k} {row[k]:.2%}' for k in ('test_macro_f1', 'CCR', 'CCCR')))


if __name__ == '__main__':
    compare()
