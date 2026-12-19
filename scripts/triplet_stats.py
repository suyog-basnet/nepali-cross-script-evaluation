# -*- coding: utf-8 -*-
"""Bootstrap CIs and McNemar tests for cross-script consistency.

Run from the repo root:  python scripts/triplet_stats.py
Writes results/comparison/triplet_ci.csv and triplet_mcnemar.csv.
"""
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stats import (bootstrap_ci, consistency_flags, holm_adjust,  # noqa: E402
                       load_triplet_predictions, mcnemar_exact)

MODELS = {
    "TF-IDF + LogReg": ROOT / "results/baselines/logreg/predictions_triplets.csv",
    "TF-IDF + SVM": ROOT / "results/baselines/svm/predictions_triplets.csv",
    "BiLSTM": ROOT / "results/dl/bilstm/predictions_triplets.csv",
    "XLM-R": ROOT / "results/dl/xlmr/predictions_triplets.csv",
    "MuRIL": ROOT / "results/dl/muril/predictions_triplets.csv",
}


def main() -> None:
    flags, rows = {}, []
    for name, path in MODELS.items():
        f = consistency_flags(load_triplet_predictions(path))
        flags[name] = f
        for metric in ["consistent", "consistent_correct"]:
            m, lo, hi = bootstrap_ci(f[metric])
            rows.append({"model": name, "metric": metric, "n_groups": len(f),
                         "count": int(f[metric].sum()), "mean": round(m, 4),
                         "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)})
    out = ROOT / "results/comparison"
    ci = pd.DataFrame(rows)
    ci.to_csv(out / "triplet_ci.csv", index=False)
    print(ci.to_string(index=False))

    tests = []
    for a, b in combinations(MODELS, 2):
        for metric in ["consistent", "consistent_correct"]:
            idx = flags[a].index.intersection(flags[b].index)
            r = mcnemar_exact(flags[a].loc[idx, metric], flags[b].loc[idx, metric])
            tests.append({"model_a": a, "model_b": b, "metric": metric, **r})
    t = pd.DataFrame(tests)
    # Holm correction within each metric (10 model pairs per metric)
    t["p_holm"] = t.groupby("metric")["p_value"].transform(
        lambda x: pd.Series(holm_adjust(x.values), index=x.index))
    t.to_csv(out / "triplet_mcnemar.csv", index=False)
    print()
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()