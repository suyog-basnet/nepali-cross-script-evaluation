# -*- coding: utf-8 -*-
"""
Remove sentences that appear (after normalisation) in more than one of train / validation / test.

The copy in the lower-priority split is removed (priority: test > validation > train), so the
evaluation sets stay as they are and only training data shrinks.  A removed row's whole group_id is
removed (keeps Devanagari/romanized partners together).  Dry run by default.

    python scripts/remove_cross_split_duplicates.py            # dry run
    python scripts/remove_cross_split_duplicates.py --apply    # rewrite splits + write log
"""
import argparse, re, unicodedata
import pandas as pd

SPLITS = {"train": "data/splits/train.csv", "validation": "data/splits/validation.csv",
          "test": "data/splits/test.csv"}
PRIORITY = {"test": 3, "validation": 2, "train": 1}
LOG = "data/processed/cross_split_duplicates_log.csv"
norm = lambda t: re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(t)).lower())

ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
sp = {k: pd.read_csv(p) for k, p in SPLITS.items()}
pool = pd.concat([d.assign(split=k) for k, d in sp.items()], ignore_index=True)
pool["n"] = pool.text.map(norm)
splits_of = pool.groupby("n").split.agg(lambda s: set(s))
shared = splits_of[splits_of.map(len) > 1].index
rows = []
for n in shared:
    hit = pool[pool.n == n]
    keep = max(hit.split, key=lambda s: PRIORITY[s])
    for _, r in hit[hit.split != keep].iterrows():
        rows.append(r)
drop = pd.DataFrame(rows)
if drop.empty:
    print("No sentence is shared between splits. Nothing to do."); raise SystemExit
drop_groups = set(zip(drop.split, drop.group_id))
log = pool[[(s, g) in drop_groups for s, g in zip(pool.split, pool.group_id)]].copy()
log["why"] = log.apply(lambda r: "shared_text" if r.n in set(shared) else "group_partner", axis=1)
print(f"{len(shared)} shared text(s); rows to remove (incl. group partners): {len(log)}")
print(log[["split", "id", "group_id", "script", "sentiment", "why", "text"]].to_string(index=False))
for k, d in sp.items():
    keep_rows = d[[(k, g) not in drop_groups for g in d.group_id]]
    print(f"{k:11s} {len(d):6d} -> {len(keep_rows):6d}")
    if a.apply:
        keep_rows.to_csv(SPLITS[k], index=False)
if a.apply:
    log.drop(columns="n").to_csv(LOG, index=False); print("APPLIED; log:", LOG)
else:
    print("DRY RUN - re-run with --apply")