"""Rebuild the corrected splits from raw data and the retained v1 membership manifest."""
from collections import Counter
import json
import re

from sklearn.model_selection import StratifiedGroupKFold

from dataset import (DATA, ROOT, SOURCE, SPLITS, TRIPLETS, digest, identity, read_csv,
                     save_csv, save_json, validate)


def raw_data():
    raw = {}

    def add(rid, text, label):
        if rid in raw:
            raise ValueError(f'Duplicate raw ID {rid}')
        raw[rid] = (re.sub(r'\s+', ' ', text).strip(), label.lower().strip())

    for r in read_csv(DATA / 'raw/nepsee.csv'):
        add('nepsee_' + r['item_id'], r['sentence_text'], r['label3'])
    for r in read_csv(DATA / 'raw/romanized_sentiment.csv'):
        add('romanized_' + r['id'], r['Comment'], r['label'])
        add('romanized_dev_' + r['id'], r['Devnagri'], r['label'])
    for r in read_csv(DATA / 'raw/merged_code_mixed_sentiment.csv'):
        add('code_mixed_' + r['id'], r['text'], r['sentiment'])
    return raw


def prepare():
    raw = raw_data()
    source = read_csv(SOURCE)
    held = {identity(r['id'])[1] for r in source}
    for r in source:
        if raw[r['id']] != (r['text'], r['sentiment']):
            raise ValueError(f'Source mismatch for {r["id"]}')
    manifest = read_csv(DATA / 'protocol/snapshot_f3958be.csv')
    parts = {name: [] for name in SPLITS}
    removed = []
    tweets = []
    for item in manifest:
        rid = item['id']
        text, label = raw[rid]
        src, cluster = identity(rid)
        row = dict(id=rid, group_id=item['group_id'], text=text, sentiment=label,
                   script=item['script'], source=src, split_group_id=cluster)
        if cluster in held:
            removed.append(dict(id=rid, reason='reserved source cluster'))
        elif src == 'nepsee':
            tweets.append(row)
        else:
            parts[item['original_split']].append(row)

    tweets.sort(key=lambda r: r['id'])
    splitter = StratifiedGroupKFold(n_splits=10, random_state=42, shuffle=True)
    folds = splitter.split(tweets, [r['sentiment'] for r in tweets], [r['split_group_id'] for r in tweets])
    for fold, (_, indices) in enumerate(folds):
        target = {0: 'validation', 1: 'test'}.get(fold, 'train')
        parts[target].extend(tweets[i] for i in indices)

    excluded = {'pair_605': 'corrupted transliteration', 'pair_1112': 'raw and processed mismatch'}
    for review in read_csv(DATA / 'protocol/near_review.csv'):
        for side in ('first', 'second'):
            if review['exclude'] in (side, 'both'):
                excluded[identity(review[side])[1]] = review['reason']
    for name, rows in parts.items():
        removed.extend(dict(id=r['id'], reason=excluded[r['split_group_id']])
                       for r in rows if r['split_group_id'] in excluded)
        parts[name] = [r for r in rows if r['split_group_id'] not in excluded]
    if sum(map(len, parts.values())) + len(removed) != len(manifest):
        raise ValueError('Lost track of input rows')
    validate(parts, source, read_csv(TRIPLETS))
    return parts, removed


def summary(parts):
    source, triplets = read_csv(SOURCE), read_csv(TRIPLETS)
    audit = validate(parts, source, triplets)
    def describe(rows):
        return {'rows': len(rows), 'unique_groups': len({r['group_id'] for r in rows}),
                **({'independent_split_groups': len({r['split_group_id'] for r in rows})}
                   if 'split_group_id' in rows[0] else {}),
                **{key: dict(Counter(r[key] for r in rows)) for key in ('sentiment', 'script', 'source')
                    if key in rows[0]}}
    summary = {'reserved': describe(source), 'controlled': describe(triplets),
               'controlled_labels_by_group': dict(Counter(r['sentiment'] for r in triplets
                                                           if r['script'] == 'devanagari')),
               'human_verified': audit['freeze']['human_verified'],
               'provisional': audit['freeze']['provisional'],
               'splits': {k: describe(rs) for k, rs in parts.items()},
               'sha256': {k: digest(path) for k, path in {**SPLITS, 'source': SOURCE, 'triplets': TRIPLETS}.items()}}
    path = ROOT / 'reports/dataset_summary.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if ('controlled_phase1' in previous and previous.get('sha256', {}).get('triplets') == digest(TRIPLETS)
            and previous['controlled_phase1'].get('finalized_utc') == audit['freeze']['frozen_utc']):
        summary['controlled_phase1'] = previous['controlled_phase1']
    save_json(path, summary)
    print(json.dumps(summary['splits'], indent=2))


if __name__ == '__main__':
    data, log = prepare()
    for split, path in SPLITS.items():
        save_csv(path, data[split])
    save_csv(DATA / 'protocol/exclusions.csv', log)
    summary(data)
