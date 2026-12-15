"""Shared identity, normalization and dataset invariants for all experiments."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CONTROL = DATA / 'controlled'
SOURCE = CONTROL / 'cross_script_source.csv'
TRIPLETS = CONTROL / 'cross_script_triplets_final.csv'
SPLITS = {k: DATA / 'splits' / (k + '.csv') for k in ('train', 'validation', 'test')}
LABELS = ['negative', 'neutral', 'positive']
FORMS = ['devanagari', 'romanized', 'code_mixed']
SEEDS = (42, 43, 44)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fields or list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def norm(text):
    # Python's \w drops Devanagari vowel signs and virama. Retain combining marks.
    text = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(ch for ch in text if unicodedata.category(ch)[0] in 'LMN')


@lru_cache(maxsize=1)
def tweets():
    return {'nepsee_' + r['item_id']: r['tweet_id'] for r in read_csv(DATA / 'raw/nepsee.csv')}


def identity(rid):
    if rid.startswith('nepsee_'):
        tweet = tweets()[rid]
        if not tweet:
            raise ValueError(f'Missing tweet for {rid}')
        return 'nepsee', 'tweet_' + tweet
    if rid.startswith('romanized_'):
        return 'romanized_sentiment', 'pair_' + rid.split('_')[-1]
    if rid.startswith('code_mixed_'):
        return 'merged_code_mixed', rid
    raise ValueError(f'Unknown dataset ID {rid}')


def check_controlled_rows(rows, source):
    originals = defaultdict(set)
    clusters = defaultdict(set)
    for r in source:
        originals[r['group_id']].add(r['sentiment'])
        clusters[r['group_id']].add(identity(r['id'])[1])
    groups = defaultdict(list)
    for r in rows:
        text = r['text']
        dev, lat = bool(re.search(r'[\u0900-\u097f]', text)), bool(re.search('[a-zA-Z]', text))
        if not norm(text) or (dev, lat) != ((True, False) if r['script'] == 'devanagari' else (False, True)):
            raise ValueError(f'Empty or misidentified writing system in {r["group_id"]}')
        groups[r['group_id']].append(r)
    if not groups:
        raise ValueError('No triplets')
    used = set()
    for group, versions in groups.items():
        if (Counter(r['script'] for r in versions) != Counter(FORMS) or
                len({r['sentiment'] for r in versions}) != 1 or
                originals[group] != {versions[0]['sentiment']}):
            raise ValueError(f'Invalid or misaligned triplet {group}')
        if clusters[group] & used:
            raise ValueError(f'Controlled groups share an original tweet or pair at {group}')
        used.update(clusters[group])
    return len(groups)


def validate_triplets(rows, source):
    count = check_controlled_rows(rows, source)
    freeze = json.loads((CONTROL / 'FROZEN.json').read_text(encoding='utf-8'))
    if freeze['groups'] != count or freeze['sha256'] != digest(TRIPLETS):
        raise ValueError('Controlled set differs from its freeze record')
    if freeze['provisional'] == freeze['human_verified']:
        raise ValueError('Invalid review status in freeze record')
    if freeze['human_verified']:
        log = CONTROL / 'review/triplet_review.csv'
        decisions = read_csv(log)
        approved = {r['group_id'] for r in decisions if r['status'] == 'approved'}
        if (digest(log) != freeze.get('review_sha256') or approved != {r['group_id'] for r in rows}
                or any(not d['confirmed_by'].strip() or d['status'] not in ('approved', 'rejected') for d in decisions)):
            raise ValueError('Missing confirmations or mismatched human review record')
    return freeze


def validate(parts, source, controlled):
    if set(parts) != set(SPLITS) or not source:
        raise ValueError('All splits and the full reserved source pool are required')
    freeze = validate_triplets(controlled, source)
    source_by_group = defaultdict(list)
    for row in source:
        source_by_group[row['group_id']].append(row)
    keys = {}
    for name, rows in {**parts, 'reserved': source, 'triplets': controlled}.items():
        if {r['sentiment'] for r in rows} != set(LABELS):
            raise ValueError(f'Missing or invalid class in {name}')
        keys[name] = {k: set() for k in ('id', 'group_id', 'tweet', 'pair', 'text')}
        seen = keys[name]
        pairs = defaultdict(list)
        for r in rows:
            key = norm(r['text'])
            if not key or (name != 'reserved' and key in seen['text']):
                raise ValueError(f'Empty or repeated text in {name}, {r["group_id"]}')
            seen['text'].add(key)
            seen['group_id'].add(r['group_id'])
            if name == 'triplets':
                for original in source_by_group[r['group_id']]:
                    seen['id'].add(original['id'])
                    src, cluster = identity(original['id'])
                    if src == 'nepsee':
                        seen['tweet'].add(cluster)
                    elif src == 'romanized_sentiment':
                        seen['pair'].add(cluster)
                continue
            rid = r['id']
            if rid in seen['id']:
                raise ValueError(f'Repeated ID {rid}')
            seen['id'].add(rid)
            src, cluster = identity(rid)
            if name != 'reserved' and (r['source'], r['split_group_id']) != (src, cluster):
                raise ValueError(f'Wrong split metadata for {rid}')
            if src == 'nepsee':
                seen['tweet'].add(cluster)
            elif src == 'romanized_sentiment':
                seen['pair'].add(cluster)
                pairs[cluster].append(r)
        for pair, versions in pairs.items():
            if (Counter(r['script'] for r in versions) != Counter(FORMS[:2]) or
                    len({r['sentiment'] for r in versions}) != 1):
                raise ValueError(f'Incomplete or mislabeled transliteration pair {pair}')
    overlaps = {}
    for a, b in itertools.combinations(keys, 2):
        if a == 'reserved':  # triplets are drawn from this pool
            continue
        counts = {k: len(v & keys[b][k]) for k, v in keys[a].items()}
        if any(counts.values()):
            raise ValueError(f'Leakage between {a} and {b}: {counts}')
        overlaps[f'{a}/{b}'] = counts
    return {'overlap_counts': overlaps, 'freeze': freeze}


def load_data():
    rows = {name: read_csv(path) for name, path in SPLITS.items()}
    triplets = read_csv(TRIPLETS)
    validate(rows, read_csv(SOURCE), triplets)
    return {**rows, 'triplets': triplets}
