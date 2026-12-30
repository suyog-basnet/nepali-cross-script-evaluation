# -*- coding: utf-8 -*-
"""
Triplet-accuracy gains tested across triplets (68 units) instead of across sentences (204 items).

The three forms of a triplet are not independent, so McNemar's test on the 204 sentences is
anti-conservative. Here each triplet contributes one number: how many of its three forms a model
gets right (0-3). Models are compared with a Wilcoxon signed-rank test (exact), a sign test, and a
bootstrap over triplets.

    python scripts/triplet_cluster_tests.py                      # ensembles vs baseline MuRIL
    python scripts/triplet_cluster_tests.py --models xlmr muril_translit

Reads results/dl/<model>/predictions_triplets.csv, writes results/comparison/triplet_cluster_tests.csv.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--baseline", default="muril")
ap.add_argument("--models", nargs="+", default=["ensemble_neural", "ensemble_tier2_all"])
ap.add_argument("--boot", type=int, default=20000)
ap.add_argument("--out", default="results/comparison/triplet_cluster_tests.csv")
a = ap.parse_args()


def correct_per_triplet(model):
    d = pd.read_csv(f"results/dl/{model}/predictions_triplets.csv")
    pred = [c for c in d.columns if "pred" in c.lower()][0]
    true = [c for c in d.columns if "true" in c.lower() or "gold" in c.lower()][0]
    return (d[pred] == d[true]).astype(int).groupby(d["group_id"]).sum()


base = correct_per_triplet(a.baseline)
rng = np.random.default_rng(0)
rows = []
for m in a.models:
    diff = (correct_per_triplet(m).reindex(base.index) - base).to_numpy()
    nz = diff[diff != 0]
    better, worse = int((nz > 0).sum()), int((nz < 0).sum())
    boot = np.array([rng.choice(diff, len(diff)).mean() for _ in range(a.boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5]) / 3 * 100
    rows.append({
        "model": m, "baseline": a.baseline, "n_triplets": len(diff),
        "mean_gain_pp": diff.mean() / 3 * 100, "triplets_better": better, "triplets_worse": worse,
        "triplets_same": int((diff == 0).sum()),
        "wilcoxon_exact_p": wilcoxon(nz, method="exact").pvalue if len(nz) else 1.0,
        "sign_test_p": binomtest(min(better, worse), better + worse, 0.5).pvalue if better + worse else 1.0,
        "boot_ci95_low_pp": lo, "boot_ci95_high_pp": hi})
out = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.round(4).to_csv(a.out, index=False)
print(out.round(4).to_string(index=False))
