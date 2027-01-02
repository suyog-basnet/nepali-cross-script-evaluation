# -*- coding: utf-8 -*-
"""Stage 6 final evaluation helpers on the independent frozen Stage 5 set.

Stage 6 evaluates already-selected models and the fixed Stage 4 ensemble on the
new human-reviewed Stage 5 triplets.  It never trains, tunes, calibrates or
selects anything on Stage 5.  Loading requires a genuine Stage 5 ``FROZEN.json``
with ``human_verified: true`` and ``frozen: true`` plus a matching SHA-256;
provisional/unfrozen Stage 5 files are rejected.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from src.cross_script_eval import (
    LABELS,
    PROB_COLS,
    evaluate_split,
    evaluate_triplets,
    sha256_file,
)
from src.paper_eval import fast_macro_f1_from_ids
from src.stage4_ensemble import (
    apply_calibration,
    calibration_metrics,
    probs_to_labels,
    validate_and_normalize_probs,
    weighted_average_probs,
)
from src.stage5_eval import (
    LONG_COLUMNS,
    SCRIPTS,
    stage5_leakage_report,
    validate_stage5_long_triplets,
)
from src.stats import holm_adjust, mcnemar_exact

CONTROLLED_TRIPLETS = Path("data/controlled/cross_script_triplets_final.csv")
CONTROLLED_FROZEN = Path("data/controlled/FROZEN.json")
EXPECTED_CONTROLLED_TRIPLETS_SHA256 = (
    "90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8"
)
STAGE5_FINAL_NAME = "stage5_triplets_final.csv"
STAGE5_FROZEN_NAME = "FROZEN.json"
STAGE6_SIGNIFICANCE_METRICS = (
    "accuracy",
    "three_way_agreement_rate",
    "all_three_correct_consistency",
)


class Stage5FrozenError(ValueError):
    """Raised when Stage 6 is asked to use an unfrozen/invalid Stage 5 set."""


class Stage5AlignmentError(ValueError):
    """Raised when Stage 5 prediction rows do not align with the frozen set."""


def _resolve(root: Path, path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def load_frozen_stage5(
    root: Path | str = ".",
    stage5_dir: Path | str = "data/stage5",
    *,
    verify_leakage: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Stage 5 final triplets only after human-verified freeze checks pass."""
    root = Path(root)
    stage5_path = _resolve(root, stage5_dir)
    frozen_path = stage5_path / STAGE5_FROZEN_NAME
    if not frozen_path.exists():
        raise Stage5FrozenError(
            f"Stage 5 is not frozen: missing {frozen_path}. Provisional machine drafts "
            "must not be used for Stage 6 evaluation."
        )

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if not isinstance(frozen, dict):
        raise Stage5FrozenError(f"{frozen_path}: expected a JSON object")
    if frozen.get("provisional") is True:
        raise Stage5FrozenError(f"{frozen_path}: provisional Stage 5 data is rejected")
    if frozen.get("human_verified") is not True:
        raise Stage5FrozenError(
            f"{frozen_path}: human_verified must be true before Stage 6 evaluation"
        )
    # ``scripts/stage5_review.py finalize`` writes human_verified/provisional
    # without an explicit ``frozen: true`` field; reject only explicit false.
    if "frozen" in frozen and frozen.get("frozen") is not True:
        raise Stage5FrozenError(f"{frozen_path}: frozen must be true")

    final_path = stage5_path / STAGE5_FINAL_NAME
    if frozen.get("file"):
        recorded = _resolve(root, frozen["file"])
        if not recorded.exists():
            raise Stage5FrozenError(
                f"{frozen_path}: recorded Stage 5 file is missing: {recorded}"
            )
        final_path = recorded
    if not final_path.exists():
        raise Stage5FrozenError(f"Missing frozen Stage 5 triplet file: {final_path}")

    actual_sha = sha256_file(final_path)
    expected_sha = str(frozen.get("sha256", ""))
    if not expected_sha or actual_sha != expected_sha:
        raise Stage5FrozenError(
            f"Stage 5 SHA-256 mismatch for {final_path}: "
            f"{actual_sha} != {expected_sha or '(missing)'}"
        )

    df = pd.read_csv(final_path, dtype=str, keep_default_na=False)
    missing_cols = [c for c in LONG_COLUMNS if c not in df.columns]
    if missing_cols:
        raise Stage5FrozenError(f"{final_path}: missing columns {missing_cols}")
    df = df[LONG_COLUMNS].copy()
    long_errors = validate_stage5_long_triplets(df)
    if long_errors:
        raise Stage5FrozenError(
            f"{final_path}: invalid Stage 5 triplets: " + "; ".join(long_errors[:10])
        )
    if frozen.get("groups") is not None:
        if int(frozen["groups"]) != int(df["group_id"].nunique()):
            raise Stage5FrozenError(
                f"Stage 5 group count mismatch: {df['group_id'].nunique()} != {frozen['groups']}"
            )
    if frozen.get("sentences") is not None:
        if int(frozen["sentences"]) != int(len(df)):
            raise Stage5FrozenError(
                f"Stage 5 sentence count mismatch: {len(df)} != {frozen['sentences']}"
            )

    controlled_frozen_path = root / CONTROLLED_FROZEN
    controlled_triplets_path = root / CONTROLLED_TRIPLETS
    if not controlled_frozen_path.exists() or not controlled_triplets_path.exists():
        raise Stage5FrozenError(
            "Cannot verify original controlled dataset integrity: missing controlled "
            "FROZEN.json or frozen triplets file"
        )
    controlled_frozen = json.loads(controlled_frozen_path.read_text(encoding="utf-8"))
    controlled_actual = sha256_file(controlled_triplets_path)
    if controlled_actual != EXPECTED_CONTROLLED_TRIPLETS_SHA256:
        raise Stage5FrozenError(
            "Original controlled frozen triplets SHA-256 changed unexpectedly: "
            f"{controlled_actual} != {EXPECTED_CONTROLLED_TRIPLETS_SHA256}"
        )
    if controlled_actual != controlled_frozen.get("sha256"):
        raise Stage5FrozenError(
            "Original controlled FROZEN.json does not match the frozen triplets: "
            f"{controlled_actual} != {controlled_frozen.get('sha256')}"
        )
    recorded_controlled = frozen.get("controlled_source_frozen_sha256")
    if recorded_controlled and recorded_controlled != controlled_actual:
        raise Stage5FrozenError(
            "Stage 5 FROZEN.json refers to a different controlled frozen SHA-256"
        )

    if verify_leakage:
        rep = stage5_leakage_report(df, root)
        if not rep["clean"]:
            raise Stage5FrozenError(
                "Frozen Stage 5 triplets overlap reference data: "
                + json.dumps(rep["counts"], ensure_ascii=False)
            )

    info = dict(frozen)
    info["resolved_file"] = str(final_path)
    info["resolved_frozen"] = str(frozen_path)
    info["actual_sha256"] = actual_sha
    info["controlled_actual_sha256"] = controlled_actual
    return df.reset_index(drop=True), info


def validate_stage6_prediction_frame(
    pred_df: pd.DataFrame,
    stage5_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Validate and align a long prediction table to the frozen Stage 5 set."""
    needed = {"group_id", "script", "predicted_sentiment"}
    missing = sorted(needed - set(pred_df.columns))
    if missing:
        raise Stage5AlignmentError(f"prediction table missing columns: {missing}")

    expected = stage5_df.reset_index(drop=True).copy()
    for col in ("group_id", "script", "sentiment"):
        expected[col] = expected[col].astype(str).str.strip()
    if expected.duplicated(["group_id", "script"]).any():
        raise Stage5AlignmentError("frozen Stage 5 table has duplicate (group_id, script) rows")

    pred = pred_df.copy()
    for col in ("group_id", "script", "predicted_sentiment"):
        pred[col] = pred[col].astype(str).str.strip()
    if pred.duplicated(["group_id", "script"]).any():
        dups = pred.loc[
            pred.duplicated(["group_id", "script"], keep=False), ["group_id", "script"]
        ]
        raise Stage5AlignmentError(
            f"prediction table has duplicate keys: {dups.drop_duplicates().values.tolist()[:10]}"
        )

    stage5_keys = list(zip(expected["group_id"], expected["script"]))
    pred_keys = set(zip(pred["group_id"], pred["script"]))
    expected_keys = set(stage5_keys)
    missing_keys = sorted(expected_keys - pred_keys)
    extra_keys = sorted(pred_keys - expected_keys)
    if missing_keys or extra_keys:
        raise Stage5AlignmentError(
            f"prediction keys do not align with Stage 5: missing={missing_keys[:5]}, "
            f"extra={extra_keys[:5]}"
        )

    stage5_index = pd.MultiIndex.from_tuples(stage5_keys, names=["group_id", "script"])
    aligned = (
        pred.set_index(["group_id", "script"])
        .reindex(stage5_index)
        .reset_index()
    )

    bad_labels = sorted(set(aligned["predicted_sentiment"]) - set(LABELS))
    if bad_labels:
        raise Stage5AlignmentError(
            f"prediction table contains invalid labels: {bad_labels}"
        )

    if "true_sentiment" in aligned.columns:
        left = aligned["true_sentiment"].astype(str).str.strip().to_numpy()
        right = expected["sentiment"].astype(str).str.strip().to_numpy()
        if not np.array_equal(left, right):
            raise Stage5AlignmentError("true_sentiment does not align with frozen Stage 5 labels")
    elif "sentiment" in aligned.columns:
        left = aligned["sentiment"].astype(str).str.strip().to_numpy()
        right = expected["sentiment"].astype(str).str.strip().to_numpy()
        if not np.array_equal(left, right):
            raise Stage5AlignmentError("sentiment column does not align with frozen Stage 5 labels")
    if "text" in aligned.columns:
        left = aligned["text"].astype(str).to_numpy()
        right = expected["text"].astype(str).to_numpy()
        if not np.array_equal(left, right):
            raise Stage5AlignmentError("text column does not align with frozen Stage 5 texts")

    prob_cols_present = [c for c in PROB_COLS if c in aligned.columns]
    probs: np.ndarray | None = None
    if prob_cols_present:
        missing_probs = [c for c in PROB_COLS if c not in aligned.columns]
        if missing_probs:
            raise Stage5AlignmentError(
                f"prediction table has partial probability columns; missing {missing_probs}"
            )
        try:
            raw_probs = (
                aligned[PROB_COLS]
                .apply(pd.to_numeric, errors="raise")
                .to_numpy(dtype=np.float64)
            )
        except Exception as exc:  # pragma: no cover - pandas error type varies
            raise Stage5AlignmentError(f"invalid probability columns: {exc}") from exc
        probs = validate_and_normalize_probs(raw_probs, name="stage6_prediction_probs")

    out = expected[["group_id", "text", "script", "sentiment"]].rename(
        columns={"sentiment": "true_sentiment"}
    )
    out["predicted_sentiment"] = aligned["predicted_sentiment"].to_numpy()
    if probs is not None:
        for idx, col in enumerate(PROB_COLS):
            out[col] = probs[:, idx]
    return out.reset_index(drop=True), probs


def load_stage6_prediction_csv(
    path: Path | str,
    stage5_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    path = Path(path)
    pred_df = pd.read_csv(path)
    try:
        return validate_stage6_prediction_frame(pred_df, stage5_df)
    except Stage5AlignmentError as exc:
        raise Stage5AlignmentError(f"{path}: {exc}") from exc


def resolve_prediction_path(
    pred_dir: Path | str | None,
    model_key: str,
) -> Path | None:
    if not pred_dir:
        return None
    base = Path(pred_dir)
    candidates = [
        base / f"{model_key}.csv",
        base / f"{model_key}_stage5.csv",
        base / f"{model_key}_predictions.csv",
        base / model_key / "stage5_predictions.csv",
        base / model_key / "predictions_stage5.csv",
        base / model_key / "predictions.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _per_group_arrays(
    aligned: pd.DataFrame,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
]:
    pred_wide = aligned.pivot(index="group_id", columns="script", values="predicted_sentiment")
    true_wide = aligned.pivot(index="group_id", columns="script", values="true_sentiment")
    if set(pred_wide.columns) != set(SCRIPTS) or set(true_wide.columns) != set(SCRIPTS):
        raise Stage5AlignmentError(f"every group needs scripts {list(SCRIPTS)}")
    group_ids = sorted(pred_wide.index.astype(str))
    pred_wide = pred_wide.reindex(group_ids)
    true_wide = true_wide.reindex(group_ids)
    if pred_wide.isna().any().any() or true_wide.isna().any().any():
        raise Stage5AlignmentError("missing script rows while pivoting predictions")
    scripts = list(SCRIPTS)
    pred_arr = pred_wide[scripts].to_numpy()
    true_arr = true_wide[scripts].to_numpy()
    consistent = (pred_arr[:, 0] == pred_arr[:, 1]) & (pred_arr[:, 1] == pred_arr[:, 2])
    all_correct = consistent & (pred_arr == true_arr).all(axis=1)
    correct = pred_arr == true_arr
    pair_flags = {
        "devanagari_vs_romanized_flip_rate": pred_arr[:, 0] != pred_arr[:, 1],
        "devanagari_vs_code_mixed_flip_rate": pred_arr[:, 0] != pred_arr[:, 2],
        "romanized_vs_code_mixed_flip_rate": pred_arr[:, 1] != pred_arr[:, 2],
    }
    return group_ids, pred_arr, true_arr, consistent, all_correct, correct, pair_flags


def evaluate_stage6_predictions(
    stage5_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray | None]:
    """Compute Stage 5 final metrics for one model without any tuning."""
    aligned, probs = validate_stage6_prediction_frame(pred_df, stage5_df)
    stage5_eval = aligned[["group_id", "text", "script", "true_sentiment"]].rename(
        columns={"true_sentiment": "sentiment"}
    )
    y_pred = aligned["predicted_sentiment"].astype(str).tolist()
    split_metrics = evaluate_split(stage5_eval, y_pred)
    trip_metrics = evaluate_triplets(stage5_eval, y_pred)

    per_script: dict[str, dict[str, Any]] = {}
    for script in SCRIPTS:
        sub = aligned[aligned["script"] == script]
        yt = sub["true_sentiment"].astype(str).tolist()
        yp = sub["predicted_sentiment"].astype(str).tolist()
        precision, recall, f1, _ = precision_recall_fscore_support(
            yt,
            yp,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )
        per_script[script] = {
            "n": int(len(sub)),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
            "support_total": int(len(sub)),
        }

    prob_metrics = (
        calibration_metrics(aligned["true_sentiment"].astype(str).tolist(), probs)
        if probs is not None
        else None
    )
    metrics = {
        "n_groups": int(trip_metrics["num_groups"]),
        "n_sentences": int(trip_metrics["num_utterances"]),
        "overall": {
            "accuracy": float(split_metrics["accuracy"]),
            "macro_precision": float(split_metrics["macro_precision"]),
            "macro_recall": float(split_metrics["macro_recall"]),
            "macro_f1": float(split_metrics["macro_f1"]),
        },
        "per_label": split_metrics["per_class"],
        "per_script": per_script,
        "consistency": {
            "three_way_agreement_rate": float(trip_metrics["three_way_agreement_rate"]),
            "three_way_flip_rate": float(trip_metrics["three_way_flip_rate"]),
            "all_three_correct_consistency": float(
                trip_metrics["all_three_correct_consistency"]
            ),
            "pairwise_flip_rates": {
                str(k): float(v)
                for k, v in trip_metrics["pairwise_flip_rates"].items()
            },
            "num_groups": int(trip_metrics["num_groups"]),
            "num_utterances": int(trip_metrics["num_utterances"]),
        },
        "probability": prob_metrics,
    }
    return metrics, aligned, probs


def bootstrap_stage6_group_metrics(
    stage5_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Group-cluster bootstrap CIs for Stage 5 sentence/consistency metrics."""
    aligned, _ = validate_stage6_prediction_frame(pred_df, stage5_df)
    group_ids, pred_arr, true_arr, consistent, all_correct, correct, pair_flags = (
        _per_group_arrays(aligned)
    )
    n_groups = len(group_ids)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if n_groups == 0:
        raise ValueError("no Stage 5 groups available for bootstrap")

    label_to_id = {label: idx for idx, label in enumerate(LABELS)}
    unknown = sorted(
        (set(np.unique(true_arr)) | set(np.unique(pred_arr))) - set(label_to_id)
    )
    if unknown:
        raise Stage5AlignmentError(f"unknown sentiment labels: {unknown}")
    true_ids = np.vectorize(label_to_id.get)(true_arr)
    pred_ids = np.vectorize(label_to_id.get)(pred_arr)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))

    f1_samples = np.empty(n_boot, dtype=np.float64)
    for i, row in enumerate(idx):
        f1_samples[i] = fast_macro_f1_from_ids(
            true_ids[row].ravel(), pred_ids[row].ravel()
        )

    point_macro_f1 = fast_macro_f1_from_ids(true_ids.ravel(), pred_ids.ravel())
    samples: dict[str, np.ndarray] = {
        "accuracy": correct[idx].mean(axis=(1, 2)),
        "macro_f1": f1_samples,
        "three_way_agreement_rate": consistent[idx].mean(axis=1),
        "three_way_flip_rate": 1.0 - consistent[idx].mean(axis=1),
        "all_three_correct_consistency": all_correct[idx].mean(axis=1),
    }
    for name, flags in pair_flags.items():
        samples[name] = flags[idx].mean(axis=1)

    point_estimates: dict[str, float] = {
        "accuracy": float(correct.mean()),
        "macro_f1": float(point_macro_f1),
        "three_way_agreement_rate": float(consistent.mean()),
        "three_way_flip_rate": float(1.0 - consistent.mean()),
        "all_three_correct_consistency": float(all_correct.mean()),
    }
    for name, flags in pair_flags.items():
        point_estimates[name] = float(flags.mean())

    rows: list[dict[str, Any]] = []
    for name, values in samples.items():
        lo, hi = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
        rows.append(
            {
                "metric": name,
                "estimate": point_estimates[name],
                "ci_lower": float(lo),
                "ci_upper": float(hi),
                "n_groups": int(n_groups),
                "n_boot": int(n_boot),
                "alpha": float(alpha),
            }
        )
    return rows


def paired_stage6_significance(
    preds_by_model: dict[str, pd.DataFrame],
    stage5_df: pd.DataFrame,
    *,
    reference_key: str,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired group-level comparisons against a fixed reference model."""
    columns = [
        "metric",
        "model",
        "reference",
        "model_value",
        "reference_value",
        "delta",
        "ci_lower",
        "ci_upper",
        "only_model",
        "only_reference",
        "mcnemar_p",
        "mcnemar_p_holm",
    ]
    if reference_key not in preds_by_model:
        raise ValueError(f"reference model '{reference_key}' not in predictions")
    if len(preds_by_model) < 2:
        return pd.DataFrame(columns=columns)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    arrays: dict[str, dict[str, Any]] = {}
    for key, pred_df in preds_by_model.items():
        aligned, _ = validate_stage6_prediction_frame(pred_df, stage5_df)
        (
            group_ids,
            pred_arr,
            true_arr,
            consistent,
            all_correct,
            correct,
            pair_flags,
        ) = _per_group_arrays(aligned)
        arrays[key] = {
            "group_ids": group_ids,
            "consistent": consistent,
            "all_correct": all_correct,
            "correct": correct,
        }
    ref_ids = arrays[reference_key]["group_ids"]
    for key, arr in arrays.items():
        if arr["group_ids"] != ref_ids:
            raise Stage5AlignmentError(f"group order mismatch for model '{key}'")

    n_groups = len(ref_ids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    ref = arrays[reference_key]
    rows: list[dict[str, Any]] = []

    for key in preds_by_model:
        if key == reference_key:
            continue
        other = arrays[key]
        metric_specs = [
            ("accuracy", other["correct"].mean(axis=1), ref["correct"].mean(axis=1), False),
            (
                "three_way_agreement_rate",
                other["consistent"].astype(float),
                ref["consistent"].astype(float),
                True,
            ),
            (
                "all_three_correct_consistency",
                other["all_correct"].astype(float),
                ref["all_correct"].astype(float),
                True,
            ),
        ]
        for metric, other_group_vals, ref_group_vals, is_binary in metric_specs:
            model_value = float(np.mean(other_group_vals))
            ref_value = float(np.mean(ref_group_vals))
            delta_samples = (
                other_group_vals[idx].mean(axis=1)
                - ref_group_vals[idx].mean(axis=1)
            )
            lo, hi = np.quantile(delta_samples, [alpha / 2.0, 1.0 - alpha / 2.0])
            only_model = None
            only_reference = None
            p_value = None
            if is_binary:
                mc = mcnemar_exact(
                    other_group_vals.astype(bool), ref_group_vals.astype(bool)
                )
                only_model = int(mc["only_a"])
                only_reference = int(mc["only_b"])
                p_value = float(mc["p_value"])
            rows.append(
                {
                    "metric": metric,
                    "model": key,
                    "reference": reference_key,
                    "model_value": model_value,
                    "reference_value": ref_value,
                    "delta": float(model_value - ref_value),
                    "ci_lower": float(lo),
                    "ci_upper": float(hi),
                    "only_model": only_model,
                    "only_reference": only_reference,
                    "mcnemar_p": p_value,
                    "mcnemar_p_holm": None,
                }
            )

    for metric in sorted({row["metric"] for row in rows}):
        indices = [
            i for i, row in enumerate(rows)
            if row["metric"] == metric and row["mcnemar_p"] is not None
        ]
        if not indices:
            continue
        adjusted = holm_adjust([rows[i]["mcnemar_p"] for i in indices])
        for i, p_adj in zip(indices, adjusted):
            rows[i]["mcnemar_p_holm"] = float(p_adj)

    return pd.DataFrame(rows, columns=columns)


def load_stage4_selected_config(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Stage 4 selected config not found: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if config.get("selection_split") not in (None, "validation_only"):
        raise ValueError(
            f"{path}: selection_split must be validation_only, got {config.get('selection_split')}"
        )
    calibration = config.get("calibration") or {}
    if config.get("calibration_fitted_on") not in (None, "validation_only"):
        raise ValueError(f"{path}: calibration must be fitted on validation only")
    if calibration.get("fitted_on") not in (None, "validation_only"):
        raise ValueError(f"{path}: calibration must be fitted on validation only")
    method = calibration.get("method", "none")
    if method not in {"none", "temperature_scaling"}:
        raise ValueError(f"{path}: unsupported calibration method '{method}'")

    members = config.get("members")
    weights = config.get("weights")
    if not isinstance(members, list) or not members:
        raise ValueError(f"{path}: members must be a non-empty list")
    if not isinstance(weights, dict) or set(weights) != set(members):
        raise ValueError(f"{path}: weights must contain exactly the ensemble members")
    weight_values = np.array([float(weights[m]) for m in members], dtype=np.float64)
    if not np.isfinite(weight_values).all() or (weight_values < 0).any() or weight_values.sum() <= 0:
        raise ValueError(f"{path}: invalid ensemble weights")
    if method == "temperature_scaling":
        temp = float(calibration.get("temperature", 0.0))
        if not np.isfinite(temp) or temp <= 0:
            raise ValueError(f"{path}: invalid calibration temperature {temp}")
    return config


def build_stage4_ensemble_predictions(
    stage5_df: pd.DataFrame,
    member_probs: dict[str, np.ndarray],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Apply the fixed Stage 4 ensemble weights and calibration to Stage 5."""
    members = list(config["members"])
    missing = [m for m in members if m not in member_probs]
    if missing:
        raise ValueError(f"missing Stage 5 probabilities for ensemble members: {missing}")
    probs_list = [
        validate_and_normalize_probs(member_probs[m], name=f"{m}_stage5_probs")
        for m in members
    ]
    weights = np.array([float(config["weights"][m]) for m in members], dtype=np.float64)
    uncalibrated = weighted_average_probs(probs_list, weights)
    calibration = config.get("calibration") or {"method": "none"}
    calibrated = apply_calibration(uncalibrated, calibration)
    pred_df = pd.DataFrame(
        {
            "group_id": stage5_df["group_id"].astype(str).to_numpy(),
            "script": stage5_df["script"].astype(str).to_numpy(),
            "predicted_sentiment": probs_to_labels(calibrated),
        }
    )
    return pred_df, calibrated, uncalibrated
