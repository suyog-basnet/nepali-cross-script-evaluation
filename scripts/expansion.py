"""Check additional AI drafts from reserved groups. Opt in to add a blank review sheet."""
import argparse
from collections import Counter
import random

from dataset import (CONTROL, DATA, FORMS, SOURCE, check_controlled_rows, load_data, norm,
                     read_csv)


CANDIDATES = CONTROL / 'expansion/candidates.csv'
SHEET = CONTROL / 'review/sheets/review_round1_expansion.csv'


def drafts():
    source = {r['id']: r for r in read_csv(SOURCE)}
    existing = read_csv(CONTROL / 'drafts/cross_script_triplets_draft.csv')
    rows = []
    for item in read_csv(CANDIDATES):
        original = source[item['source_id']]
        for form in FORMS:
            text = item[form].strip()
            rows.append(dict(group_id=original['group_id'], text=text, script=form,
                             sentiment=original['sentiment']))
    check_controlled_rows(existing + rows, list(source.values()))
    return rows


def prepare(assign=False):
    import pandas as pd
    from phase1_review import SHEET_COLS, N_REVIEWERS, leakage_report, reviewer_name, write
    rows = drafts()
    parts = load_data()
    controlled = parts.pop('triplets')
    parts['variants'] = read_csv(DATA / 'augmented/train_variants.csv')
    normalized = {norm(r['text']) for r in rows}
    active = {r['group_id'] for r in rows}
    if len(normalized) != len(rows) or normalized & {norm(r['text']) for r in controlled if r['group_id'] not in active}:
        raise ValueError('Repeated candidate text or collision with the controlled set')
    report = leakage_report(pd.DataFrame(rows), {k: pd.DataFrame(v) for k, v in parts.items()})
    if any(report['group_overlap'].values()) or any(report['exact_text_overlap'].values()) or report['near_duplicates']:
        raise ValueError(report)
    groups = {}
    for r in rows:
        item = groups.setdefault(r['group_id'], dict(group_id=r['group_id'], round='1',
                                 gold_sentiment=r['sentiment'], ai_prefilled='N',
                                 ai_note='AI-drafted text. Review against the original source.'))
        item[r['script']] = r['text']
    print('Additional unscored drafts:', dict(Counter(g['gold_sentiment'] for g in groups.values())))
    if assign:
        if SHEET.exists():
            raise FileExistsError(f'{SHEET} already exists. Review it in place.')
        items = list(groups.values())
        random.Random(42).shuffle(items)
        items.sort(key=lambda r: r['gold_sentiment'])
        for i, r in enumerate(items):
            r['reviewer'] = reviewer_name(i % N_REVIEWERS)
        df = pd.DataFrame(items).reindex(columns=SHEET_COLS, fill_value='')
        write(df.sort_values(['reviewer', 'group_id']), str(SHEET), bom=True)
        print('Assigned', len(items), 'groups for review in', SHEET)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assign', action='store_true', help='Include these drafts in the active review cycle')
    prepare(parser.parse_args().assign)
