"""Metrics for a single, aligned set of predictions. Group bootstraps are in compare.py."""
from collections import defaultdict
import itertools
import json
import platform

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from dataset import (CONTROL, DATA, FORMS, LABELS, ROOT, SPLITS, TRIPLETS, digest,
                     read_csv, save_csv, save_json)


RESULTS = ROOT / 'results'
ARTIFACTS = ROOT / 'trained'


def scores(truth, pred):
    if len(truth) != len(pred) or not len(truth) or not (set(truth) | set(pred)).issubset(LABELS):
        raise ValueError('Expected one sentiment prediction for every row')
    cm = confusion_matrix(truth, pred, labels=LABELS)
    correct = cm.diagonal()
    predicted, actual = cm.sum(axis=0), cm.sum(axis=1)
    return {'n': len(pred), 'accuracy': float(correct.sum() / cm.sum()),
            'macro_precision': float((correct / np.maximum(predicted, 1)).mean()),
            'macro_recall': float((correct / np.maximum(actual, 1)).mean()),
            'macro_f1': float((2 * correct / np.maximum(actual + predicted, 1)).mean())}


def agreement(rows, forms=FORMS):
    """Evaluate matched versions of an opinion, independently of input order."""
    groups = defaultdict(dict)
    gold = {}
    for r in rows:
        g, form, y = r['group_id'], r['script'], r['true_sentiment']
        if (not g or form in groups[g] or y != gold.setdefault(g, y) or
                y not in LABELS or r['predicted_sentiment'] not in LABELS):
            raise ValueError(f'Duplicate version or inconsistent label for {g}')
        groups[g][form] = r['predicted_sentiment']
    if not groups or any(set(v) != set(forms) for v in groups.values()):
        raise ValueError(f'Each group must have exactly one of each form in {forms}')
    details = []
    for g, v in groups.items():
        consistent = len(set(v.values())) == 1
        correct = all(label == gold[g] for label in v.values())
        details.append(dict(group_id=g, gold=gold[g], **v, consistent=int(consistent),
                            all_correct=int(correct), consistent_wrong=int(consistent and not correct)))
    n = len(details)
    agreed = sum(r['consistent'] for r in details)
    right = sum(r['all_correct'] for r in details)
    pairwise = {f'{a}/{b}': sum(r[a] != r[b] for r in details) / n
                for a, b in itertools.combinations(forms, 2)}
    return dict(groups=n, consistent=agreed, all_correct=right, consistent_wrong=agreed-right,
                CCR=agreed/n, PFR=(n-agreed)/n, CCCR=right/n, pairwise_flips=pairwise), details


def metrics(rows):
    def subset(selected):
        return scores([r['true_sentiment'] for r in selected], [r['predicted_sentiment'] for r in selected])
    result = subset(rows)
    result['per_script'] = {f: subset([r for r in rows if r['script'] == f])
                            for f in sorted({r['script'] for r in rows})}
    if 'source' in rows[0]:
        result['per_source'] = {s: subset([r for r in rows if r['source'] == s])
                                for s in sorted({r['source'] for r in rows})}
    report = classification_report([r['true_sentiment'] for r in rows],
                                   [r['predicted_sentiment'] for r in rows],
                                   labels=LABELS, output_dict=True, zero_division=0)
    result['per_class'] = {l: report[l] for l in LABELS}
    return result


def predictions(model, rows, labels):
    output = []
    for r, label in zip(rows, labels, strict=True):
        fields = {k: v for k, v in r.items() if k != 'sentiment' and (k != 'text' or 'id' not in r)}
        output.append(dict(model=model, **fields, true_sentiment=r['sentiment'], predicted_sentiment=label))
    return output


def hashes():
    return {name: digest(path) for name, path in {**SPLITS, 'triplets': TRIPLETS}.items()}


def export(name, config, data, pred, history):
    folder = RESULTS / name
    freeze = json.loads((CONTROL / 'FROZEN.json').read_text(encoding='utf-8'))
    config.update(python=platform.python_version(), data_sha256=hashes(), labels=LABELS,
                  human_verified=freeze['human_verified'], provisional=freeze['provisional'],
                  selection_metric='validation macro-F1', fit_on='train')
    if config.get('augmentation'):
        config['variant_sha256'] = digest(DATA / 'augmented/train_variants.csv')
    records = {}
    for split in ('validation', 'test', 'triplets'):
        records[split] = predictions(name, data[split], pred[split])
    result = {split: metrics(rows) for split, rows in records.items()}
    result['consistency'], details = agreement(records['triplets'])
    result['provisional'] = config['provisional']
    save_json(folder / 'config.json', config)
    save_json(folder / 'metrics.json', result)
    save_csv(folder / 'training_history.csv', history)
    save_csv(folder / 'triplet_groups.csv', details)
    for split, rows in records.items():
        tag = 'val' if split == 'validation' else split
        save_csv(folder / f'predictions_{tag}.csv', rows)
    truth = [r['sentiment'] for r in data['test']]
    cm = confusion_matrix(truth, pred['test'], labels=LABELS)
    save_csv(folder / 'confusion_matrix_test.csv', [dict(actual=y, **dict(zip(LABELS, row)))
                                                      for y, row in zip(LABELS, cm)])
    report = classification_report(truth, pred['test'], labels=LABELS, digits=4, zero_division=0)
    (folder / 'classification_report_test.txt').write_text(report, encoding='utf-8')
    print(name, 'validation F1', round(result['validation']['macro_f1'], 4), flush=True)
    return result


def verify_run(name, data):
    folder = RESULTS / name
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    if cfg['data_sha256'] != hashes():
        raise ValueError(f'Stale split or controlled predictions for {name}')
    freeze = json.loads((CONTROL / 'FROZEN.json').read_text(encoding='utf-8'))
    if any(cfg[key] != freeze[key] for key in ('human_verified', 'provisional')):
        raise ValueError(f'Stale review status for {name}. Rescore the controlled set.')
    if cfg.get('augmentation') and cfg['variant_sha256'] != digest(DATA / 'augmented/train_variants.csv'):
        raise ValueError(f'Stale augmentation for {name}')
    records = {}
    for split in ('validation', 'test', 'triplets'):
        tag = 'val' if split == 'validation' else split
        rows = read_csv(folder / f'predictions_{tag}.csv')
        if len(rows) != len(data[split]) or rows != predictions(name, data[split], [r['predicted_sentiment'] for r in rows]):
            raise ValueError(f'Misaligned {split} records for {name}')
        records[split] = rows
    return records
