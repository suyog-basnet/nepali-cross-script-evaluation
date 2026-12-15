"""Audit a pinned GitHub snapshot and evaluate its revised text on the local fitted models."""
import argparse
from collections import Counter
import csv
import gc
import hashlib
import io
import itertools
import json
import subprocess

import numpy as np

from compare import NAMES, checked_run, runs
from dataset import (CONTROL, DATA, FORMS, ROOT, SEEDS, SOURCE, SPLITS, TRIPLETS,
                     check_controlled_rows, digest, identity, load_data, norm, read_csv, save_csv, save_json)
from evaluate_consistency import RESULTS, agreement, hashes, predictions, scores


COMMIT = '10a9af3112b7d2a48033bebf2e7ab47b577bae6a'
OUT = RESULTS / 'sensitivity'
EDITS = CONTROL / 'review/main_wording_changes.csv'
AUDIT = ROOT / 'reports/github_main_audit.json'


def blob(path):
    return subprocess.check_output(['git', 'show', f'{COMMIT}:{path}'], cwd=ROOT)


def records(path):
    return list(csv.DictReader(io.StringIO(blob(path).decode('utf-8-sig'))))


def key(row):
    return row['group_id'], row['script']


def check_wording(rows, data):
    from phase1_review import leakage_report
    import pandas as pd
    source = read_csv(SOURCE)
    count = check_controlled_rows(rows, source)
    if len({norm(r['text']) for r in rows}) != len(rows):
        raise ValueError('Duplicate controlled text')
    parts = {k: pd.DataFrame(data[k]) for k in SPLITS}
    parts['augmentation'] = pd.DataFrame(read_csv(DATA / 'augmented/train_variants.csv'))
    report = leakage_report(pd.DataFrame(rows), parts)
    if any(report['group_overlap'].values()) or any(report['exact_text_overlap'].values()) or report['near_duplicates']:
        raise ValueError(report)
    return count


def audit_snapshot():
    data = load_data()
    filename = TRIPLETS.relative_to(ROOT).as_posix()
    frozen = json.loads(blob('data/controlled/FROZEN.json'))
    summary = json.loads(blob('reports/dataset_summary.json'))
    raw = blob(filename).replace(b'\r\n', b'\n')
    checksums = {'LF': hashlib.sha256(raw).hexdigest(),
                 'CRLF': hashlib.sha256(raw.replace(b'\n', b'\r\n')).hexdigest()}
    rows = records(filename)
    source = records('data/controlled/cross_script_source.csv')
    if source != read_csv(SOURCE) or records('data/raw/nepsee.csv') != read_csv(DATA / 'raw/nepsee.csv'):
        raise ValueError('Source data differs between revisions')
    groups = check_wording(rows, data)
    if frozen['file'] != filename or frozen['sha256'] not in checksums.values() or frozen['groups'] != groups:
        raise ValueError('The GitHub freeze does not identify this sample')
    original = {key(r): r for r in data['triplets']}
    if {key(r) for r in rows} != set(original):
        raise ValueError('The two controlled samples have different membership')
    edits = []
    for r in rows:
        prior = original[key(r)]
        if r['sentiment'] != prior['sentiment']:
            raise ValueError('Label changed across revisions')
        if r['text'] != prior['text']:
            edits.append(dict(group_id=r['group_id'], script=r['script'], sentiment=r['sentiment'],
                              bigya_text=prior['text'], main_text=r['text']))
    review = {}
    for number in (1, 2):
        for r in records(f'data/controlled/review/sheets/review_round{number}.csv'):
            review[r['group_id']] = r
    parts = {k: records(f'data/splits/{k}.csv') for k in SPLITS}
    held = {r['group_id'] for r in rows}
    parts.update(reserved=source, triplets=[r for r in source if r['group_id'] in held])
    tweets = {k: {identity(r['id'])[1] for r in rs if r['id'].startswith('nepsee_')} for k, rs in parts.items()}
    overlap = {}
    for a, b in itertools.combinations(parts, 2):
        if a == 'reserved':
            continue
        left, right = parts[a], rows if b == 'triplets' else parts[b]
        overlap[f'{a}/{b}'] = dict(shared_tweets=len(tweets[a] & tweets[b]),
            shared_groups=len({r['group_id'] for r in left} & {r['group_id'] for r in right}),
            shared_texts=len({norm(r['text']) for r in left} & {norm(r['text']) for r in right}))
    shared = sorted(tweets['train'] & tweets['test'])
    example = {k: [r['id'] for r in parts[k] if identity(r['id'])[1] == shared[0]]
               for k in ('train','test')} if shared else {}
    published = {}
    for m in ['baselines/logreg', 'baselines/svm', 'dl/bilstm', 'dl/xlmr', 'dl/muril']:
        triplets = records(f'results/{m}/predictions_triplets.csv')
        if ({key(r): (r['text'], r['true_sentiment']) for r in triplets} !=
                {key(r): (r['text'], r['sentiment']) for r in rows}):
            raise ValueError(f'GitHub predictions refer to different triplets for {m}')
        test = records(f'results/{m}/predictions_test.csv')
        if [r['id'] for r in test] != [r['id'] for r in parts['test']]:
            raise ValueError(f'GitHub test IDs misaligned for {m}')
        stats = scores([r['sentiment'] for r in parts['test']], [r['predicted_sentiment'] for r in test])
        published[m] = dict(test_macro_f1=stats['macro_f1'], controlled=agreement(triplets)[0])
    report = dict(commit=COMMIT, local_triplet_sha256=digest(TRIPLETS), upstream_freeze=frozen,
                  upstream_sha256=checksums, matched_line_endings=next(k for k,v in checksums.items() if v==frozen['sha256']),
                  groups=groups, rows=len(rows), source_rows=len(source), unique_normalized_texts=len(rows),
                  labels_by_group=dict(Counter(r['sentiment'] for r in rows if r['script']==FORMS[0])),
                  changed_groups=len({r['group_id'] for r in edits}), changed_rows=len(edits),
                  changed_by_script=dict(Counter(r['script'] for r in edits)),
                  latest_review_decisions=len(review), named_confirmations=sum(bool(r['confirmed_by'].strip()) for r in review.values()),
                  groups_differing_from_review_text=len({r['group_id'] for r in rows if r['text']!=review[r['group_id']][r['script']]}),
                  upstream_summary=dict(source_rows=summary['rows'], labels=summary['final_sentiment_distribution'],
                                        checks=summary['quality_checks']),
                  splits={k:len(parts[k]) for k in SPLITS}, overlap=overlap, example=example,
                  upstream_results_on_original_splits=published,
                  interpretation='The upstream freeze declares human verification. The committed sheets and summary do not corroborate it.')
    save_csv(EDITS, edits)
    save_json(AUDIT, report)
    print('Checked GitHub', COMMIT, 'edits', len(edits), 'shared train/test tweets',len(shared))


def revised_rows(data):
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    if audit['commit'] != COMMIT or audit['local_triplet_sha256'] != digest(TRIPLETS):
        raise ValueError('Wording comparison requires the original matched freeze')
    changes = {key(r):r['main_text'] for r in read_csv(EDITS)}
    rows = [dict(r, text=changes.get(key(r),r['text'])) for r in data['triplets']]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if hashlib.sha256(buf.getvalue().encode()).hexdigest() != audit['upstream_sha256']['LF']:
        raise ValueError('The review edits do not reproduce the GitHub CSV')
    return rows


def evaluate():
    from predict import infer_seeds
    data = load_data()
    revised = revised_rows(data)
    check_wording(revised, data)
    selected = json.loads((RESULTS / 'augmentation_selection.json').read_text())['selected']
    summary, changes = [], []
    texts = [r['text'] for r in revised]
    for model in [*NAMES, selected+'_augmented']:
        for run, (seed, labels) in zip(runs(model), infer_seeds(model, texts, SEEDS), strict=True):
            records_local, metrics, _ = checked_run(model, run, data)
            new = predictions(run, revised, labels)
            stats, _ = agreement(new)
            changed = 0
            for a,b in zip(records_local['triplets'], new, strict=True):
                diff = a['predicted_sentiment'] != b['predicted_sentiment']
                if a['text'] == b['text']:
                    if diff:
                        raise ValueError(f'Unexpected prediction change on unchanged text in {run}')
                    continue
                changed += int(diff)
                changes.append(dict(run=run, group_id=b['group_id'], script=b['script'], gold=b['true_sentiment'],
                                    original=a['predicted_sentiment'], revised=b['predicted_sentiment'], changed=int(diff)))
            summary.append(dict(model=model, seed=seed, predictions_changed=changed,
                                **{f'{version}_{k}':v[k] for version,v in [('original',metrics['consistency']),('revised',stats)]
                                   for k in ('CCR','PFR','CCCR')}))
            print(run, 'changed',changed,'revised all correct',stats['all_correct'],flush=True)
            gc.collect()
    save_csv(OUT / 'by_run.csv', summary)
    save_csv(OUT / 'edited_predictions.csv', changes)
    save_csv(OUT / 'models.csv', [dict(model=m, **{k:float(np.mean([r[k] for r in summary if r['model']==m]))
                                  for k in summary[0] if k not in ('seed','model')}) for m in dict.fromkeys(r['model'] for r in summary)])
    save_json(OUT / 'protocol.json', dict(comparison_revision=COMMIT, local_data=hashes(),
              local_predictions={run: digest(RESULTS / run / 'predictions_triplets.csv') for run in sorted({r['run'] for r in changes})},
              interpretation='Same local models and gold labels. Only the wording differs. Secondary exploratory check.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', help='Read pinned Git objects and extract wording changes')
    args = parser.parse_args()
    if args.audit:
        audit_snapshot()
    else:
        evaluate()
