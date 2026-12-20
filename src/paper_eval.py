# -*- coding: utf-8 -*-
"""
Tier 3 paper evaluation utilities:
- Model run discovery across results/baselines/* and results/dl/*
- Overall and per-script comparison tables
- Disaggregated test.csv source reporting (nepsee_, code_mixed_, romanized_, romanized_dev_, merged_romanized_pair_*)
- Exact & asymptotic paired McNemar's test and paired bootstrap 95% confidence intervals
- Multi-seed aggregation (mean +/- std)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

from src.cross_script_eval import LABEL2ID, LABELS, evaluate_triplets

CANONICAL_RUN_ORDER: list[tuple[str, str, str]] = [
    ("logreg", "TF-IDF + LogReg", "baselines/logreg"),
    ("svm", "TF-IDF + SVM", "baselines/svm"),
    ("bilstm", "BiLSTM", "dl/bilstm"),
    ("bilstm_bpe", "BiLSTM-BPE", "dl/bilstm_bpe"),
    ("xlmr", "XLM-R", "dl/xlmr"),
    ("xlmr_translit", "XLM-R + Translit", "dl/xlmr_translit"),
    ("xlmr_consistency_l1", "XLM-R + Consistency (L1)", "dl/xlmr_consistency_l1"),
    ("muril", "MuRIL", "dl/muril"),
    ("muril_translit", "MuRIL + Translit", "dl/muril_translit"),
    ("muril_consistency_l1", "MuRIL + Consistency (L1)", "dl/muril_consistency_l1"),
    ("muril_translit_tuned", "MuRIL + Translit (Tuned)", "dl/muril_translit_tuned"),
    ("ensemble_neural", "Ensemble (Neural)", "dl/ensemble_neural"),
    ("ensemble_tier2_all", "Ensemble (Tier 2 All)", "dl/ensemble_tier2_all"),
]

TIER1_AND_TIER2_RUN_KEYS: list[str] = [
    "xlmr_translit",
    "xlmr_consistency_l1",
    "muril_translit",
    "muril_consistency_l1",
    "bilstm_bpe",
    "muril_translit_tuned",
    "ensemble_neural",
    "ensemble_tier2_all",
]

BASE_MODEL_RUN_KEYS: list[str] = ["muril", "xlmr"]

SOURCE_PREFIXES: list[str] = [
    "nepsee_",
    "code_mixed_",
    "romanized_",
    "romanized_dev_",
]

_SEED_SUFFIX_RE = re.compile(r"(?:_s|_seed)\d+$")


@dataclass
class ModelRun:
    run_key: str
    display_name: str
    run_dir: Path
    metrics: dict[str, Any]
    pred_test: pd.DataFrame
    pred_triplets: pd.DataFrame


def strip_seed_suffix(run_key: str) -> str:
    """Strip trailing _s<N> or _seed<N> suffix to identify a multi-seed run family."""
    return _SEED_SUFFIX_RE.sub("", run_key)


def fast_macro_f1_from_ids(
    y_true_ids: np.ndarray,
    y_pred_ids: np.ndarray,
    num_classes: int = len(LABELS),
) -> float:
    """Compute Macro-F1 from integer label IDs matching sklearn zero_division=0."""
    if len(y_true_ids) == 0:
        return 0.0
    cm = np.bincount(
        y_true_ids * num_classes + y_pred_ids,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.divide(
        2.0 * tp,
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0.0,
    )
    return float(f1s.mean())


def _display_name_for_run(run_key: str, metrics_data: dict[str, Any]) -> str:
    known = {rk: name for rk, name, _ in CANONICAL_RUN_ORDER}
    if run_key in known:
        return known[run_key]
    family = strip_seed_suffix(run_key)
    if family in known and family != run_key:
        suffix = run_key[len(family) :]
        return f"{known[family]} ({suffix.lstrip('_')})"
    raw_name = str(metrics_data.get("model", run_key))
    if raw_name == run_key:
        return run_key
    return f"{raw_name} ({run_key})"


def discover_model_runs(
    results_dir: Path | str,
    triplets_df: pd.DataFrame,
) -> list[ModelRun]:
    """Discover all completed model runs in results/baselines/* and results/dl/*."""
    results_dir = Path(results_dir)
    seen_dirs: set[Path] = set()
    ordered_entries: list[tuple[str, str, Path]] = []

    for run_key, display_name, rel_path in CANONICAL_RUN_ORDER:
        run_dir = results_dir / rel_path
        if (run_dir / "metrics.json").exists():
            ordered_entries.append((run_key, display_name, run_dir))
            seen_dirs.add(run_dir.resolve())

    for sub_root in (results_dir / "baselines", results_dir / "dl"):
        if sub_root.exists():
            for sub in sorted(sub_root.iterdir()):
                if not sub.is_dir():
                    continue
                if sub.resolve() in seen_dirs:
                    continue
                if (sub / "metrics.json").exists():
                    metrics_tmp = json.loads((sub / "metrics.json").read_text(encoding="utf-8"))
                    run_key = sub.name
                    ordered_entries.append(
                        (run_key, _display_name_for_run(run_key, metrics_tmp), sub)
                    )
                    seen_dirs.add(sub.resolve())

    runs: list[ModelRun] = []
    for run_key, display_name, run_dir in ordered_entries:
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        pred_test = pd.read_csv(run_dir / "predictions_test.csv")
        pred_triplets = pd.read_csv(run_dir / "predictions_triplets.csv")
        if "triplets" not in metrics:
            metrics["triplets"] = evaluate_triplets(
                triplets_df, pred_triplets["predicted_sentiment"].astype(str).tolist()
            )
        runs.append(
            ModelRun(
                run_key=run_key,
                display_name=display_name,
                run_dir=run_dir,
                metrics=metrics,
                pred_test=pred_test,
                pred_triplets=pred_triplets,
            )
        )
    return runs


def build_overall_and_per_script_tables(
    runs: list[ModelRun],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build model_comparison_overall.csv and model_comparison_per_script.csv DataFrames."""
    overall_rows: list[dict[str, Any]] = []
    per_script_rows: list[dict[str, Any]] = []

    for run in runs:
        m = run.metrics
        val_m = m["validation"]
        test_m = m["test"]
        trip_m = m["triplets"]
        test_ps = test_m.get("per_script", {})
        trip_ps = trip_m.get("per_script", {})
        flips = trip_m.get("pairwise_flip_rates", {})

        overall_rows.append(
            {
                "Model": run.display_name,
                "Run Key": run.run_key,
                "Val Macro-F1": round(float(val_m["macro_f1"]), 4),
                "Test Accuracy": round(float(test_m["accuracy"]), 4),
                "Test Macro-F1": round(float(test_m["macro_f1"]), 4),
                "Triplet Accuracy": round(float(trip_m["overall_accuracy"]), 4),
                "Triplet Macro-F1": round(float(trip_m["overall_macro_f1"]), 4),
                "3-Way Agreement": round(float(trip_m["three_way_agreement_rate"]), 4),
                "3-Way Flip Rate": round(float(trip_m["three_way_flip_rate"]), 4),
                "All-3-Correct": round(float(trip_m["all_three_correct_consistency"]), 4),
            }
        )

        per_script_rows.append(
            {
                "Model": run.display_name,
                "Run Key": run.run_key,
                "Test Devanagari F1": round(float(test_ps.get("devanagari", {}).get("macro_f1", np.nan)), 4),
                "Test Romanized F1": round(float(test_ps.get("romanized", {}).get("macro_f1", np.nan)), 4),
                "Triplet Devanagari F1": round(float(trip_ps.get("devanagari", {}).get("macro_f1", np.nan)), 4),
                "Triplet Code-Mixed F1": round(float(trip_ps.get("code_mixed", {}).get("macro_f1", np.nan)), 4),
                "Triplet Romanized F1": round(float(trip_ps.get("romanized", {}).get("macro_f1", np.nan)), 4),
                "Flip Dev vs Rom": round(float(flips.get("devanagari_vs_romanized_flip_rate", np.nan)), 4),
                "Flip Dev vs CM": round(float(flips.get("devanagari_vs_code_mixed_flip_rate", np.nan)), 4),
                "Flip Rom vs CM": round(float(flips.get("romanized_vs_code_mixed_flip_rate", np.nan)), 4),
            }
        )

    return pd.DataFrame(overall_rows), pd.DataFrame(per_script_rows)


def classify_test_source(row_id: str) -> str:
    """Classify a test.csv id into its source prefix (checking romanized_dev_ before romanized_)."""
    s = str(row_id)
    if s.startswith("romanized_dev_"):
        return "romanized_dev_"
    for prefix in ("nepsee_", "code_mixed_", "romanized_"):
        if s.startswith(prefix):
            return prefix
    return "other"


def evaluate_test_disaggregated_by_source(
    pred_test_df: pd.DataFrame,
    triplets_df: pd.DataFrame | None = None,
    pred_triplets_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Break down predictions_test.csv by source prefix (nepsee_, code_mixed_,
    romanized_, romanized_dev_) and compute merged_romanized_pair_* flip/both-correct
    rates alongside frozen 68-group triplet metrics.
    """
    df = pred_test_df.copy()
    df["source_prefix"] = df["id"].astype(str).map(classify_test_source)
    y_true_col = "true_sentiment" if "true_sentiment" in df.columns else "sentiment"

    out: dict[str, Any] = {}
    for prefix in SOURCE_PREFIXES:
        sub = df[df["source_prefix"] == prefix]
        n = int(len(sub))
        out[f"{prefix} N"] = n
        if n == 0:
            out[f"{prefix} Accuracy"] = np.nan
            out[f"{prefix} Macro-F1"] = np.nan
        else:
            yt = sub[y_true_col].astype(str).tolist()
            yp = sub["predicted_sentiment"].astype(str).tolist()
            out[f"{prefix} Accuracy"] = round(float(accuracy_score(yt, yp)), 4)
            out[f"{prefix} Macro-F1"] = round(
                float(f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)),
                4,
            )

    pairs_df = df[df["group_id"].astype(str).str.startswith("merged_romanized_pair_")].copy()
    if len(pairs_df) > 0:
        piv_pred = pairs_df.pivot(index="group_id", columns="script", values="predicted_sentiment")
        piv_true = pairs_df.groupby("group_id")[y_true_col].first()
        valid_mask = (
            piv_pred["devanagari"].notna() & piv_pred["romanized"].notna()
            if ("devanagari" in piv_pred.columns and "romanized" in piv_pred.columns)
            else pd.Series(False, index=piv_pred.index)
        )
        piv_pred = piv_pred[valid_mask]
        piv_true = piv_true.loc[piv_pred.index]
        n_pairs = int(len(piv_pred))
    else:
        n_pairs = 0

    out["RomPair N"] = n_pairs
    if n_pairs == 0:
        out["RomPair Flip Rate"] = np.nan
        out["RomPair Both-Correct Rate"] = np.nan
    else:
        flips = piv_pred["devanagari"].astype(str) != piv_pred["romanized"].astype(str)
        both_correct = (
            (piv_pred["devanagari"].astype(str) == piv_true.astype(str))
            & (piv_pred["romanized"].astype(str) == piv_true.astype(str))
        )
        out["RomPair Flip Rate"] = round(float(flips.mean()), 4)
        out["RomPair Both-Correct Rate"] = round(float(both_correct.mean()), 4)

    if triplets_df is not None and pred_triplets_df is not None:
        trip_m = evaluate_triplets(
            triplets_df,
            pred_triplets_df["predicted_sentiment"].astype(str).tolist(),
        )
        out["Triplet N Groups"] = int(trip_m["num_groups"])
        out["Triplet Accuracy"] = round(float(trip_m["overall_accuracy"]), 4)
        out["Triplet Macro-F1"] = round(float(trip_m["overall_macro_f1"]), 4)
        out["Triplet 3-Way Flip Rate"] = round(float(trip_m["three_way_flip_rate"]), 4)
        out["Triplet All-3-Correct"] = round(
            float(trip_m["all_three_correct_consistency"]), 4
        )

    return out


def build_disaggregated_source_table(
    runs: list[ModelRun],
    triplets_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build results/comparison/test_disaggregated_by_source.csv across all runs."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        row: dict[str, Any] = {
            "Model": run.display_name,
            "Run Key": run.run_key,
        }
        row.update(
            evaluate_test_disaggregated_by_source(
                run.pred_test,
                triplets_df=triplets_df,
                pred_triplets_df=run.pred_triplets,
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def mcnemar_test(
    correct_a: np.ndarray | list[bool] | list[int],
    correct_b: np.ndarray | list[bool] | list[int],
) -> dict[str, Any]:
    """
    Exact (binomial) and asymptotic (continuity-corrected chi2) paired McNemar's test.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}")

    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n00 = int(np.sum(~a & ~b))
    discordant = n10 + n01

    if discordant == 0:
        chi2_stat = 0.0
        p_asymptotic = 1.0
        p_exact = 1.0
    else:
        chi2_stat = float((max(0.0, abs(n10 - n01) - 1.0) ** 2) / discordant)
        p_asymptotic = float(stats.chi2.sf(chi2_stat, df=1))
        p_exact = float(
            stats.binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue
        )

    return {
        "n": int(len(a)),
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "discordant": discordant,
        "chi2_stat": chi2_stat,
        "p_asymptotic": p_asymptotic,
        "p_exact": p_exact,
    }


def paired_bootstrap_ci(
    y_true: np.ndarray | list[str],
    pred_a: np.ndarray | list[str],
    pred_b: np.ndarray | list[str],
    *,
    metric: str = "accuracy",
    n_bootstrap: int = 2000,
    seed: int = 42,
    group_ids: np.ndarray | list[str] | None = None,
) -> dict[str, Any]:
    """
    Paired bootstrap 95% confidence interval for (metric(A) - metric(B)).
    Supports:
    - metric='accuracy'
    - metric='macro_f1'
    - metric='all_three_correct' (requires group_ids; evaluates at group level)
    When group_ids is provided, resampling is done at the group level to preserve
    cluster correlation (e.g., 68 frozen triplet groups).
    """
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    yt_ids = np.array([LABEL2ID[str(x)] for x in y_true], dtype=np.int64)
    pa_ids = np.array([LABEL2ID[str(x)] for x in pred_a], dtype=np.int64)
    pb_ids = np.array([LABEL2ID[str(x)] for x in pred_b], dtype=np.int64)

    if not (len(yt_ids) == len(pa_ids) == len(pb_ids)):
        raise ValueError("y_true, pred_a, pred_b must have equal length")

    rng = np.random.default_rng(seed)

    if group_ids is not None:
        g_arr = np.asarray(group_ids)
        if len(g_arr) != len(yt_ids):
            raise ValueError("group_ids must have same length as y_true")
        unique_groups = np.unique(g_arr)
        n_groups = len(unique_groups)
        group_indices = [np.where(g_arr == g)[0] for g in unique_groups]
        group_a_all = np.array(
            [bool(np.all(pa_ids[idx] == yt_ids[idx]) and np.all(pa_ids[idx] == pa_ids[idx][0])) for idx in group_indices],
            dtype=np.float64,
        )
        group_b_all = np.array(
            [bool(np.all(pb_ids[idx] == yt_ids[idx]) and np.all(pb_ids[idx] == pb_ids[idx][0])) for idx in group_indices],
            dtype=np.float64,
        )

        if metric == "all_three_correct":
            obs_a = float(group_a_all.mean())
            obs_b = float(group_b_all.mean())
            sample_idx = rng.integers(0, n_groups, size=(n_bootstrap, n_groups))
            diffs = group_a_all[sample_idx].mean(axis=1) - group_b_all[sample_idx].mean(axis=1)
        elif metric == "accuracy":
            group_corr_a = np.array([(pa_ids[idx] == yt_ids[idx]).sum() for idx in group_indices], dtype=np.float64)
            group_corr_b = np.array([(pb_ids[idx] == yt_ids[idx]).sum() for idx in group_indices], dtype=np.float64)
            group_sizes = np.array([len(idx) for idx in group_indices], dtype=np.float64)
            obs_a = float((pa_ids == yt_ids).mean())
            obs_b = float((pb_ids == yt_ids).mean())
            sample_idx = rng.integers(0, n_groups, size=(n_bootstrap, n_groups))
            denom = group_sizes[sample_idx].sum(axis=1)
            diffs = (group_corr_a[sample_idx].sum(axis=1) - group_corr_b[sample_idx].sum(axis=1)) / denom
        elif metric == "macro_f1":
            obs_a = fast_macro_f1_from_ids(yt_ids, pa_ids)
            obs_b = fast_macro_f1_from_ids(yt_ids, pb_ids)
            diffs = np.empty(n_bootstrap, dtype=np.float64)
            for b_i in range(n_bootstrap):
                g_sample = rng.integers(0, n_groups, size=n_groups)
                flat_idx = np.concatenate([group_indices[g] for g in g_sample])
                diffs[b_i] = fast_macro_f1_from_ids(yt_ids[flat_idx], pa_ids[flat_idx]) - fast_macro_f1_from_ids(
                    yt_ids[flat_idx], pb_ids[flat_idx]
                )
        else:
            raise ValueError(f"Unsupported metric '{metric}'")
    else:
        n = len(yt_ids)
        if metric == "accuracy":
            corr_a = (pa_ids == yt_ids).astype(np.float64)
            corr_b = (pb_ids == yt_ids).astype(np.float64)
            obs_a = float(corr_a.mean())
            obs_b = float(corr_b.mean())
            sample_idx = rng.integers(0, n, size=(n_bootstrap, n))
            diffs = corr_a[sample_idx].mean(axis=1) - corr_b[sample_idx].mean(axis=1)
        elif metric == "macro_f1":
            obs_a = fast_macro_f1_from_ids(yt_ids, pa_ids)
            obs_b = fast_macro_f1_from_ids(yt_ids, pb_ids)
            diffs = np.empty(n_bootstrap, dtype=np.float64)
            for b_i in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                diffs[b_i] = fast_macro_f1_from_ids(yt_ids[idx], pa_ids[idx]) - fast_macro_f1_from_ids(
                    yt_ids[idx], pb_ids[idx]
                )
        else:
            raise ValueError(f"Metric '{metric}' requires group_ids or is unsupported")

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_pos = (np.sum(diffs <= 0.0) + 1.0) / (n_bootstrap + 1.0)
    p_neg = (np.sum(diffs >= 0.0) + 1.0) / (n_bootstrap + 1.0)
    p_boot = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "score_a": float(obs_a),
        "score_b": float(obs_b),
        "diff": float(obs_a - obs_b),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_boot": p_boot,
        "significant_95": bool(ci_low > 0.0 or ci_high < 0.0),
        "n_bootstrap": int(n_bootstrap),
    }


def compute_significance_tests(
    runs: list[ModelRun],
    *,
    target_keys: list[str] | None = None,
    baseline_keys: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Run paired McNemar's test and paired bootstrap 95% CIs comparing Tier 1 & Tier 2
    models/ensembles against Base MuRIL and Base XLM-R.
    """
    run_map = {r.run_key: r for r in runs}
    targets = [k for k in (target_keys or TIER1_AND_TIER2_RUN_KEYS) if k in run_map]
    baselines = [k for k in (baseline_keys or BASE_MODEL_RUN_KEYS) if k in run_map]

    csv_rows: list[dict[str, Any]] = []
    json_records: list[dict[str, Any]] = []

    for base_key in baselines:
        base_run = run_map[base_key]
        test_true = base_run.pred_test["true_sentiment"].astype(str).tolist()
        base_test_pred = base_run.pred_test["predicted_sentiment"].astype(str).tolist()

        trip_true = base_run.pred_triplets["true_sentiment"].astype(str).tolist()
        trip_groups = base_run.pred_triplets["group_id"].astype(str).tolist()
        base_trip_pred = base_run.pred_triplets["predicted_sentiment"].astype(str).tolist()

        # Group-level all-3-correct boolean arrays for McNemar on triplets
        base_trip_df = base_run.pred_triplets.copy()
        base_trip_df["correct"] = (
            base_trip_df["predicted_sentiment"].astype(str)
            == base_trip_df["true_sentiment"].astype(str)
        )
        base_all3 = base_trip_df.groupby("group_id", sort=True)["correct"].all()

        for tgt_key in targets:
            if tgt_key == base_key:
                continue
            tgt_run = run_map[tgt_key]
            if "id" in base_run.pred_test.columns and "id" in tgt_run.pred_test.columns:
                if base_run.pred_test["id"].astype(str).tolist() != tgt_run.pred_test["id"].astype(str).tolist():
                    raise ValueError(f"Test predictions id mismatch between {tgt_key} and {base_key}")
            for col in ("group_id", "script"):
                if col in base_run.pred_triplets.columns and col in tgt_run.pred_triplets.columns:
                    if base_run.pred_triplets[col].astype(str).tolist() != tgt_run.pred_triplets[col].astype(str).tolist():
                        raise ValueError(f"Triplet predictions '{col}' mismatch between {tgt_key} and {base_key}")
            tgt_test_pred = tgt_run.pred_test["predicted_sentiment"].astype(str).tolist()
            tgt_trip_pred = tgt_run.pred_triplets["predicted_sentiment"].astype(str).tolist()

            tgt_trip_df = tgt_run.pred_triplets.copy()
            tgt_trip_df["correct"] = (
                tgt_trip_df["predicted_sentiment"].astype(str)
                == tgt_trip_df["true_sentiment"].astype(str)
            )
            tgt_all3 = tgt_trip_df.groupby("group_id", sort=True)["correct"].all()

            comparisons = [
                (
                    "test_accuracy",
                    mcnemar_test(
                        [p == y for p, y in zip(tgt_test_pred, test_true)],
                        [p == y for p, y in zip(base_test_pred, test_true)],
                    ),
                    paired_bootstrap_ci(
                        test_true,
                        tgt_test_pred,
                        base_test_pred,
                        metric="accuracy",
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                    ),
                ),
                (
                    "test_macro_f1",
                    None,
                    paired_bootstrap_ci(
                        test_true,
                        tgt_test_pred,
                        base_test_pred,
                        metric="macro_f1",
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                    ),
                ),
                (
                    "triplet_accuracy",
                    mcnemar_test(
                        [p == y for p, y in zip(tgt_trip_pred, trip_true)],
                        [p == y for p, y in zip(base_trip_pred, trip_true)],
                    ),
                    paired_bootstrap_ci(
                        trip_true,
                        tgt_trip_pred,
                        base_trip_pred,
                        metric="accuracy",
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        group_ids=trip_groups,
                    ),
                ),
                (
                    "triplet_all_3_correct",
                    mcnemar_test(
                        tgt_all3.loc[base_all3.index].to_numpy(dtype=bool),
                        base_all3.to_numpy(dtype=bool),
                    ),
                    paired_bootstrap_ci(
                        trip_true,
                        tgt_trip_pred,
                        base_trip_pred,
                        metric="all_three_correct",
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        group_ids=trip_groups,
                    ),
                ),
            ]

            for metric_name, mcn, boot in comparisons:
                row = {
                    "Model": tgt_run.display_name,
                    "Run Key": tgt_key,
                    "Baseline": base_run.display_name,
                    "Baseline Key": base_key,
                    "Metric": metric_name,
                    "Model Score": round(boot["score_a"], 4),
                    "Baseline Score": round(boot["score_b"], 4),
                    "Diff (Model - Base)": round(boot["diff"], 4),
                    "Bootstrap 95% CI Low": round(boot["ci_low"], 4),
                    "Bootstrap 95% CI High": round(boot["ci_high"], 4),
                    "Bootstrap p": round(boot["p_boot"], 4),
                    "Bootstrap Sig (95%)": boot["significant_95"],
                    "McNemar n10": mcn["n10"] if mcn is not None else np.nan,
                    "McNemar n01": mcn["n01"] if mcn is not None else np.nan,
                    "McNemar chi2": round(mcn["chi2_stat"], 4) if mcn is not None else np.nan,
                    "McNemar p (asymptotic)": round(mcn["p_asymptotic"], 4) if mcn is not None else np.nan,
                    "McNemar p (exact)": round(mcn["p_exact"], 4) if mcn is not None else np.nan,
                }
                csv_rows.append(row)
                json_records.append(
                    {
                        "model": tgt_run.display_name,
                        "run_key": tgt_key,
                        "baseline": base_run.display_name,
                        "baseline_key": base_key,
                        "metric": metric_name,
                        "bootstrap": boot,
                        "mcnemar": mcn,
                    }
                )

    payload = {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "baselines": baselines,
        "targets": targets,
        "comparisons": json_records,
    }
    return pd.DataFrame(csv_rows), payload


def aggregate_multiseed_tables(overall_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate overall_df rows by seed-stripped family key (e.g. muril_translit_s43 -> muril_translit)
    and compute mean +/- std across seeds.
    """
    if overall_df.empty:
        return pd.DataFrame()

    df = overall_df.copy()
    df["Family Key"] = df["Run Key"].astype(str).map(strip_seed_suffix)

    metric_cols = [
        c
        for c in df.columns
        if c not in ("Model", "Run Key", "Family Key")
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    known_names = {rk: name for rk, name, _ in CANONICAL_RUN_ORDER}
    agg_rows: list[dict[str, Any]] = []

    for family_key, grp in df.groupby("Family Key", sort=False):
        n_seeds = int(len(grp))
        display_name = known_names.get(str(family_key), str(grp["Model"].iloc[0]))
        row: dict[str, Any] = {
            "Model": display_name,
            "Family Key": str(family_key),
            "N Seeds": n_seeds,
            "Run Keys": ", ".join(grp["Run Key"].astype(str).tolist()),
        }
        for col in metric_cols:
            vals = grp[col].astype(float).to_numpy()
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
            row[f"{col} (mean ± std)"] = (
                f"{mean_val:.4f} ± {std_val:.4f}" if n_seeds > 1 else f"{mean_val:.4f}"
            )
            row[f"{col} Mean"] = round(mean_val, 4)
            row[f"{col} Std"] = round(std_val, 4)
        agg_rows.append(row)

    return pd.DataFrame(agg_rows)
