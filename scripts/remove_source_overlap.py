# -*- coding: utf-8 -*-
"""
Remove from train/validation/test every row that overlaps the controlled-evaluation SOURCE pool,
so that the controlled triplets can be drawn from the source without leaking into the splits.

A split row is flagged when it matches a source row by id, by normalised text, or by character
3-5-gram TF-IDF cosine >= 0.85.  Every flagged row's whole group_id is removed (keeps Devanagari/
romanized partners together).  Dry run by default; --apply rewrites the split CSVs and writes
data/processed/source_overlap_removal_log.csv.

    python scripts/remove_source_overlap.py            # dry run
    python scripts/remove_source_overlap.py --apply
"""
import argparse, re, unicodedata
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SOURCE = "data/controlled/cross_script_source.csv"
SPLITS = {"train": "data/splits/train.csv", "validation": "data/splits/validation.csv",
          "test": "data/splits/test.csv"}
LOG = "data/processed/source_overlap_removal_log.csv"
THR = 0.85
norm = lambda t: re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(t)).lower())

ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
src = pd.read_csv(SOURCE, encoding="utf-8-sig")
sp = {k: pd.read_csv(p) for k, p in SPLITS.items()}
pool = pd.concat([d.assign(split=k) for k, d in sp.items()], ignore_index=True)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(pd.concat([pool.text, src.text]).astype(str))
sim = cosine_similarity(vec.transform(pool.text.astype(str)), vec.transform(src.text.astype(str)))
pool["why"] = ""
pool.loc[pool.id.isin(src.id), "why"] += "id;"
pool.loc[pool.text.map(norm).isin(set(src.text.map(norm))), "why"] += "text;"
pool.loc[sim.max(axis=1) >= THR, "why"] += "near_duplicate;"
direct = pool[pool.why != ""]
drop = pool[pool.group_id.isin(set(direct.group_id))].copy()
drop.loc[drop.why == "", "why"] = "group_partner"
print(f"rows matching the source: {len(direct)} | rows removed (incl. group partners): {len(drop)}")
print(pd.crosstab(drop.split, drop.sentiment))
for k, d in sp.items():
    keep = d[~d.id.isin(drop[drop.split == k].id)]
    print(f"{k:11s} {len(d):6d} -> {len(keep):6d}")
    if a.apply:
        keep.to_csv(SPLITS[k], index=False)
if a.apply:
    drop[["split", "id", "group_id", "script", "sentiment", "why", "text"]].to_csv(LOG, index=False)
    print("APPLIED; log:", LOG)
else:
    print("DRY RUN - re-run with --apply")
