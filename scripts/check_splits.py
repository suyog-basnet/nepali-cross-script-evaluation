# -*- coding: utf-8 -*-
"""
Sanity check for train / validation / test (run from the repo root):

    python scripts/check_splits.py

Fails (exit code 1) if any sentence or group_id is shared between splits, or if a split
contains duplicate sentences. If data/controlled/cross_script_triplets_final.csv exists,
also checks that no controlled-triplet group or sentence appears in any split.
"""
import os, re, sys, unicodedata
import pandas as pd

norm = lambda t: re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(t)).lower())
s = {k: pd.read_csv(f"data/splits/{k}.csv") for k in ["train", "validation", "test"]}
txt = {k: set(v.text.map(norm)) for k, v in s.items()}
grp = {k: set(v.group_id) for k, v in s.items()}
bad = 0
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    t, g = len(txt[a] & txt[b]), len(grp[a] & grp[b])
    print(f"{a}/{b}: shared texts = {t} | shared groups = {g}")
    bad += t + g
for k, v in s.items():
    d = int(v.text.map(norm).duplicated().sum())
    print(f"{k}: rows {len(v)} | duplicate texts inside: {d}")
    bad += d
ctrl = "data/controlled/cross_script_triplets_final.csv"
if os.path.exists(ctrl):
    c = pd.read_csv(ctrl)
    cg, ct = set(c.group_id), set(c.text.map(norm))
    for k in s:
        gi, ti = len(cg & grp[k]), len(ct & txt[k])
        print(f"controlled/{k}: shared groups = {gi} | shared texts = {ti}")
        bad += gi + ti

# Known limitation: sentences from the same NepSee tweet can land in different splits
# even though their text and group_id are distinct. Report it as a warning, not a failure.
def nepsee_tweet(group_ids):
    return {m.group(1) for g in group_ids
            if (m := re.match(r"^merged_nepsee_(\d+):", str(g)))}

tweets = {k: nepsee_tweet(v.group_id) for k, v in s.items()}
print("known limitation - shared NepSee source tweet ids (not counted as errors):")
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    print(f"  {a}/{b}: shared tweet ids = {len(tweets[a] & tweets[b])}")

print("RESULT:", "CLEAN" if bad == 0 else f"PROBLEMS FOUND ({bad})")
sys.exit(0 if bad == 0 else 1)