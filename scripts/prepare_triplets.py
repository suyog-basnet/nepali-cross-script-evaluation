# -*- coding: utf-8 -*-
"""
Cross-script triplet preparation pipeline (reproducible).

Usage:
  python build_drafts_csv.py                      # writes drafts.csv, manual_review_reasons.csv
  python prepare_triplets.py --source cross_script_source.csv \
        [--train train.csv --val val.csv --test test.csv] --out outputs/

Nothing produced by this pipeline is human verified. Automatic checks only test
structure (3 rows, scripts, labels, duplicates, overlap). Semantic equivalence of the
draft text must still be confirmed by a human annotator.
"""
import argparse, json, os, re, unicodedata, difflib
import pandas as pd

DEV = re.compile(r'[\u0900-\u097F]')
LAT = re.compile(r'[A-Za-z]')
SCRIPTS = ['devanagari', 'romanized', 'code_mixed']

# --- heuristic word lists (used ONLY to describe/flag source rows, never to relabel) ---
NEP = set("""ko ka ki ma lai le ho hoo hun hunx huncha hunu hola hai xa cha chha xan chan chhan chu xu xau ra ani yo tyo
ke k ta nai pani ni kasto kasari kina kati hami timi tapai tapaiko hajur mero timro tero uha uni haru haruko garna garnu
garxa garcha gare bhayo vayo bhanera vanera bhane vane vaneko gareko dherai ramro naya aja aaja aba aile ahile pachi paxi
sabai ho hoina haina yati yeti jasto yasto testo yesto dai bhai didi bahini baini aama buwa nagarnu hera herna hernu lagyo
lagxa raixa thiyo xaina chaina bhako vako vayeko bho vo vai bhanda vanda dekhi sanga man parcha parxa paryo""".split())
ENG = set("""the is are was were be am i you he she it we they my your this that and or but not no yes so very really just only
also too with for from to of in on at by if when what why how who all best good bad great nice love like please thank
thanks sir bro mam shame real hero people country government media news video song show program interview time day life
friend family always never forever keep go ahead fan big win winner job work money power vision corruption police
minister president party vote leader question comment host actor wishes luck congratulations wow""".split())

def toks(t): return re.findall(r"[a-z']+", t.lower())

def classify_romanized_row(t):
    """Heuristic only. Used to describe the source; a human should confirm."""
    ts = toks(t); n = sum(w in NEP for w in ts); e = sum(w in ENG and w not in NEP for w in ts)
    if n == 0 and e >= max(2, len(ts) * 0.6): return 'english_only_like'
    if e >= 1 and n >= 1: return 'code_mixed_like'
    return 'romanized_nepali_like'

def norm(t):
    t = unicodedata.normalize('NFC', str(t)).lower()
    return re.sub(r'[\W_]+', '', t)       # drop punctuation, emoji, whitespace

def load_source(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    for c in df.columns: df[c] = df[c].str.strip()
    return df

def inspect(df):
    s = {}
    s['rows'] = len(df); s['columns'] = list(df.columns)
    s['unique_groups'] = df.group_id.nunique()
    s['sentiment_rows'] = df.sentiment.value_counts().to_dict()
    s['script_rows'] = df.script.value_counts().to_dict()
    s['empty_text_rows'] = int((df.text == '').sum())
    s['duplicate_ids'] = int(df.id.duplicated().sum())
    s['exact_duplicate_texts'] = int(df.text.duplicated().sum())
    s['group_composition'] = df.groupby('group_id').script.apply(lambda x: '+'.join(sorted(x))).value_counts().to_dict()
    s['groups_with_conflicting_sentiment'] = int((df.groupby('group_id').sentiment.nunique() > 1).sum())
    r = df[df.script == 'romanized']
    s['romanized_rows_heuristic_class'] = r.text.map(classify_romanized_row).value_counts().to_dict()
    s['group_sentiment_distribution'] = df.groupby('group_id').sentiment.first().value_counts().to_dict()
    # near duplicates between different groups (normalised text ratio >= .92)
    base = df.drop_duplicates('group_id')[['group_id', 'text']].copy(); base['n'] = base.text.map(norm)
    near = []
    items = list(zip(base.group_id, base.n))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a and b and abs(len(a) - len(b)) < 8 and difflib.SequenceMatcher(None, a, b).ratio() >= .92:
                near.append((items[i][0], items[j][0]))
    s['near_duplicate_group_pairs'] = near
    return s

def auto_flags(g_rows):
    f = []
    base = g_rows.iloc[0].text; n = len(base.split())
    if n > 16: f.append('long_source(>16 tokens)')
    if re.search(r'(.)\1{4,}', base): f.append('repeated_characters')
    if re.search(r'https?://', base): f.append('url')
    if g_rows.sentiment.nunique() > 1: f.append('CONFLICTING_SENTIMENT')
    if (g_rows.text == '').any(): f.append('EMPTY_TEXT')
    rom = g_rows[g_rows.script == 'romanized']
    if len(rom) and classify_romanized_row(rom.iloc[0].text) == 'english_only_like': f.append('english_only_like_source')
    return f

def build_working(df, drafts, manual):
    rows, review = [], []
    dmap = drafts.set_index('group_id').to_dict('index') if len(drafts) else {}
    mmap = manual.set_index('group_id').to_dict('index') if len(manual) else {}
    for gid, g in df.groupby('group_id', sort=False):
        src_txt = ' || '.join(f"{r.id}|{r.script}|{r.text}" for r in g.itertuples())
        sent = g.sentiment.iloc[0]
        flags = auto_flags(g)
        row = dict(group_id=gid, sentiment=sent, devanagari_text='', romanized_text='', code_mixed_text='',
                   source_texts=src_txt, label_review='', triplet_status='', human_verified='no')
        if g.sentiment.nunique() > 1:
            row['sentiment'] = 'CONFLICT:' + '/'.join(sorted(g.sentiment.unique()))
            row['label_review'] = 'conflicting source labels - not resolved'
            row['triplet_status'] = 'needs_manual_review'
            review.append(dict(group_id=gid, sentiment=row['sentiment'], source_texts=src_txt,
                               reason_code='CONFLICT', reason='Conflicting sentiment labels within the group'))
        elif gid in dmap:
            d = dmap[gid]; src = d['src']
            srcrow = g[g.script == 'devanagari'] if src == 'dev' else g[g.script == 'romanized']
            st = srcrow.iloc[0].text
            vals = dict(devanagari_text=d['devanagari_text'] or '', romanized_text=d['romanized_text'] or '',
                        code_mixed_text=d['code_mixed_text'] or '')
            field = {'dev': 'devanagari_text', 'rom': 'romanized_text', 'cm': 'code_mixed_text'}[src]
            vals[field] = st                      # original source text, preserved verbatim
            row.update(vals)
            note = d.get('draft_note', '') or ''
            row['label_review'] = ('check: ' + note) if note else 'no issue noted in draft (not human reviewed)'
            row['triplet_status'] = 'draft_generated_unverified'
            if src != 'dev' and (g.script == 'devanagari').any():
                row['label_review'] += ' | source Devanagari was a machine transliteration, replaced by a new Devanagari draft (original kept in source_texts)'
        else:
            if gid in mmap:
                code, why = mmap[gid]['reason_code'], mmap[gid]['reason']
                row['triplet_status'] = 'needs_manual_review'
            else:
                code = 'NOT_DRAFTED'
                why = ('Not drafted in this pass' + (' (auto flags: ' + ';'.join(flags) + ')' if flags else
                       ': not selected (meaning too context-dependent/unclear for a reliable triplet, or not yet reviewed)'))
                row['triplet_status'] = 'not_drafted'
            row['label_review'] = code
            review.append(dict(group_id=gid, sentiment=sent, source_texts=src_txt, reason_code=code, reason=why))
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(review)

def check_group(r):
    """structural checks for one drafted group; returns list of problems"""
    p = []
    t = {'devanagari': r.devanagari_text, 'romanized': r.romanized_text, 'code_mixed': r.code_mixed_text}
    if any(not str(v).strip() for v in t.values()): p.append('empty_text')
    if len({norm(v) for v in t.values()}) < 3: p.append('duplicate_version_in_group')
    if not DEV.search(t['devanagari']) or LAT.search(t['devanagari']): p.append('devanagari_script_mismatch')
    for k in ('romanized', 'code_mixed'):
        if DEV.search(t[k]) or not LAT.search(t[k]): p.append(k + '_script_mismatch')
    rt, ct = set(toks(t['romanized'])), set(toks(t['code_mixed']))
    if not (ct - rt): p.append('no_code_switch_detected_vs_romanized')
    return p

def overlap_check(final, paths):
    if not paths: return None
    ref = set()
    for p in paths:
        d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        col = 'text' if 'text' in d.columns else d.columns[0]
        ref |= {norm(x) for x in d[col]}
    hits = final[final.text.map(norm).isin(ref)]
    return sorted(hits.group_id.unique())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='cross_script_source.csv')
    ap.add_argument('--drafts', default='drafts.csv')
    ap.add_argument('--manual', default='manual_review_reasons.csv')
    ap.add_argument('--train'); ap.add_argument('--val'); ap.add_argument('--test')
    ap.add_argument('--out', default='outputs')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    df = load_source(a.source)
    drafts = pd.read_csv(a.drafts, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    manual = pd.read_csv(a.manual, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    stats = inspect(df)
    work, review = build_working(df, drafts, manual)

    # structural checks on drafted groups
    problems = {}
    for r in work[work.triplet_status == 'draft_generated_unverified'].itertuples():
        pr = check_group(r)
        if pr: problems[r.group_id] = pr
    for gid, pr in problems.items():
        work.loc[work.group_id == gid, 'triplet_status'] = 'needs_manual_review'
        work.loc[work.group_id == gid, 'label_review'] += ' | AUTO CHECK FAILED: ' + ','.join(pr)
        w = work[work.group_id == gid].iloc[0]
        review.loc[len(review)] = dict(group_id=gid, sentiment=w.sentiment, source_texts=w.source_texts,
                                       reason_code='AUTO_CHECK_FAILED', reason=','.join(pr))

    ok = work[work.triplet_status == 'draft_generated_unverified']
    long_rows = []
    for r in ok.itertuples():
        for sc, col in zip(SCRIPTS, ['devanagari_text', 'romanized_text', 'code_mixed_text']):
            long_rows.append(dict(group_id=r.group_id, text=getattr(r, col), script=sc, sentiment=r.sentiment))
    final = pd.DataFrame(long_rows, columns=['group_id', 'text', 'script', 'sentiment'])

    # final-set checks
    q = {}
    q['groups_in_final'] = final.group_id.nunique()
    q['all_groups_have_3_rows'] = bool((final.groupby('group_id').size() == 3).all()) if len(final) else True
    q['all_groups_have_all_3_scripts'] = bool((final.groupby('group_id').script.nunique() == 3).all()) if len(final) else True
    q['groups_with_conflicting_sentiment'] = int((final.groupby('group_id').sentiment.nunique() > 1).sum())
    q['empty_texts'] = int((final.text.str.strip() == '').sum())
    q['duplicate_script_within_group'] = int(final.duplicated(['group_id', 'script']).sum())
    q['duplicate_normalised_text_across_final'] = int(final.assign(n=final.text.map(norm)).duplicated('n').sum())
    q['original_ids_preserved'] = bool(set(final.group_id) <= set(df.group_id))
    sent_match = df.drop_duplicates('group_id').set_index('group_id').sentiment
    q['sentiment_equals_source_label'] = bool((final.drop_duplicates('group_id').set_index('group_id').sentiment == sent_match.reindex(final.group_id.unique())).all()) if len(final) else True
    ov = overlap_check(final, [p for p in (a.train, a.val, a.test) if p])
    q['train_val_test_overlap'] = 'NOT RUN (no train/val/test files supplied)' if ov is None else (ov if ov else 'none found')
    q['auto_check_failures'] = problems
    q['semantic_equivalence'] = 'NOT human verified - unverified draft; manual check required'
    stats['quality_checks'] = q
    stats['triplet_status_counts'] = work.triplet_status.value_counts().to_dict()
    stats['final_sentiment_distribution'] = final.drop_duplicates('group_id').sentiment.value_counts().to_dict() if len(final) else {}
    stats['review_reason_counts'] = review.reason_code.value_counts().to_dict()

    work.to_csv(f'{a.out}/cross_script_triplets_working_draft.csv', index=False, encoding='utf-8-sig')
    final.to_csv(f'{a.out}/cross_script_triplets_final.csv', index=False, encoding='utf-8-sig')
    review.to_csv(f'{a.out}/triplet_review.csv', index=False, encoding='utf-8-sig')
    with open(f'{a.out}/dataset_summary.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))

if __name__ == '__main__':
    main()
