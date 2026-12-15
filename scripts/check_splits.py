"""Validate all source identities, including the full controlled pool, then scan for near matches."""
import argparse
from collections import Counter
import itertools
import unicodedata

from dataset import (ROOT, DATA, SOURCE, SPLITS, TRIPLETS, digest, identity, norm,
                     read_csv, save_json, validate)


def near_matches(parts, source, triplets, augmented):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from limited import headroom
    from itertools import chain

    def texts(rows):
        return [unicodedata.normalize('NFKC', r['text']).lower() for r in rows]

    rows = {**parts, 'variants': augmented, 'reserved': source, 'triplets': triplets}
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
    vec.fit(texts(chain.from_iterable(parts.values())))
    x = {k: vec.transform(texts(rs)) for k, rs in rows.items()}
    reviewed = {frozenset([r['first'], r['second']]): r for r in read_csv(DATA / 'protocol/near_review.csv')}
    flags = []
    for a, b in itertools.combinations(rows, 2):
        if a == 'reserved' or (a, b) == ('train', 'variants'):
            continue
        for offset in range(0, len(rows[b]), 128):
            headroom()
            sim = cosine_similarity(x[b][offset:offset + 128], x[a], dense_output=False).tocoo()
            high = sim.data >= 0.85
            for i, j, score in zip(sim.row[high], sim.col[high], sim.data[high]):
                left, right = rows[a][j], rows[b][i + offset]
                ids = [left['id'], right.get('id', right['group_id'])]
                review = reviewed.get(frozenset(ids))
                flags.append({'partitions': [a, b], 'ids': ids, 'cosine': round(float(score), 5),
                              'retained_reason': review['reason'] if review and not review['exclude'] else None})
    return flags


def original_overlap(source, triplets):
    snapshot = read_csv(DATA / 'protocol/snapshot_f3958be.csv')
    old = {name: {identity(r['id'])[1] for r in snapshot
                  if r['original_split'] == name and r['id'].startswith('nepsee_')}
           for name in SPLITS}
    groups = {r['group_id'] for r in triplets}
    old['triplets'] = {identity(r['id'])[1] for r in source
                       if r['group_id'] in groups and r['id'].startswith('nepsee_')}
    return {f'{a}/{b}': len(old[a] & old[b]) for a, b in itertools.combinations(old, 2)}


def audit(report=False):
    parts = {k: read_csv(p) for k, p in SPLITS.items()}
    source, triplets = read_csv(SOURCE), read_csv(TRIPLETS)
    result = validate(parts, source, triplets)
    result['rows'] = {k: len(rs) for k, rs in parts.items()}
    result['split_sha256'] = {k: digest(p) for k, p in SPLITS.items()}
    print('Disjoint IDs, groups, pairs, tweets and normalized texts.', result['rows'])
    if report:
        from augment_training import variants
        from prepare_splits import prepare
        rebuilt, log = prepare()
        if parts != rebuilt or read_csv(DATA / 'protocol/exclusions.csv') != log:
            raise ValueError('Split or exclusion log differs from the raw-data rebuild')
        augmented = read_csv(DATA / 'augmented/train_variants.csv')
        if variants(parts['train']) != augmented:
            raise ValueError('Training variants do not match the current training rows')
        existing = {norm(r['text']) for rows in [*parts.values(), source, triplets] for r in rows}
        extra = {norm(r['text']) for r in augmented}
        if extra & existing or len(extra) != len(augmented):
            raise ValueError('Duplicate or overlapping training variants')
        result['original_f3958be_shared_tweets'] = original_overlap(source, triplets)
        result['augmented'] = dict(Counter(r['augmentation'] for r in augmented))
        result['variant_sha256'] = digest(DATA / 'augmented/train_variants.csv')
        result['reserved_sha256'] = digest(SOURCE)
        flags = near_matches(parts, source, triplets, augmented)
        result['near_matches_cosine_ge_0.85'] = flags
        save_json(ROOT / 'reports/leakage_report.json', result)
        if any(f['retained_reason'] is None for f in flags):
            raise ValueError('Unresolved near matches in reports/leakage_report.json')
        print(f'Raw-data rebuild matches. {len(flags)} near matches reviewed and retained.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', action='store_true', help='Audit the rebuild and write reports/leakage_report.json')
    audit(parser.parse_args().report)
