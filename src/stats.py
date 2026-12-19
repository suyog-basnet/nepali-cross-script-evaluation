# -*- coding: utf-8 -*-
"""Uncertainty estimates for cross-script consistency on the frozen triplets.

Works only from saved ``predictions_triplets.csv`` files, so no retraining is needed.
All resampling is done over triplet *groups* (not sentences), because the three
forms of one triplet are not independent observations.
"""
from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = ["devanagari", "romanized", "code_mixed"]


def load_triplet_predictions(path: Path | str) -> pd.DataFrame:
    """Read a predictions_triplets.csv; return one row per group.

    Columns: true, pred_devanagari, pred_romanized, pred_code_mixed.
    """
    df = pd.read_csv(path)
    needed = {"group_id", "script", "true_sentiment", "predicted_sentiment"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if df.duplicated(["group_id", "script"]).any():
        raise ValueError(f"{path}: duplicate (group_id, script) rows")
    wide = df.pivot(index="group_id", columns="script", values="predicted_sentiment")
    if set(wide.columns) != set(SCRIPTS) or wide.isna().any().any():
        raise ValueError(f"{path}: every group needs exactly the three forms {SCRIPTS}")
    wide = wide[SCRIPTS].add_prefix("pred_")
    wide.insert(0, "true", df.groupby("group_id")["true_sentiment"].first())
    return wide.sort_index()


def consistency_flags(wide: pd.DataFrame) -> pd.DataFrame:
    """Per-group booleans: ``consistent`` (all 3 equal) and ``consistent_correct``."""
    p = wide[[f"pred_{s}" for s in SCRIPTS]]
    consistent = p.nunique(axis=1).eq(1)
    correct = consistent & p["pred_devanagari"].eq(wide["true"])
    return pd.DataFrame({"consistent": consistent, "consistent_correct": correct})


def bootstrap_ci(flags, n_boot: int = 10_000, seed: int = 42, alpha: float = 0.05):
    """Percentile bootstrap CI for the mean of a 0/1 vector (resampling groups).

    Returns (mean, lower, upper).
    """
    x = np.asarray(flags, dtype=float)
    if x.size == 0:
        raise ValueError("empty input")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def mcnemar_exact(flags_a, flags_b) -> dict:
    """Exact two-sided McNemar test on paired 0/1 outcomes (same groups, same order).

    b = groups where only A succeeds, c = groups where only B succeeds.
    p-value is the exact binomial test of b vs c with p = 0.5.
    """
    a = np.asarray(flags_a, dtype=bool)
    b_ = np.asarray(flags_b, dtype=bool)
    if a.shape != b_.shape:
        raise ValueError("flag vectors must be aligned and the same length")
    only_a = int((a & ~b_).sum())
    only_b = int((~a & b_).sum())
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return {"only_a": only_a, "only_b": only_b, "p_value": float(min(1.0, p))}


def holm_adjust(p_values) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
