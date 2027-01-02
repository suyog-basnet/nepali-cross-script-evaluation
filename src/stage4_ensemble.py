# -*- coding: utf-8 -*-
"""Stage 4 validation-only ensemble optimization and probability calibration.

Stage 4 consumes saved class probabilities from ``results/dl/<run_key>/`` and
``results/stage3/dl/<run_key>/``.  Model weights, ensemble selection and
calibration are fitted strictly on the validation split.  The test split and
the frozen 68 cross-script triplets are used only for the final held-out
evaluation after all choices have been fixed.

No model is trained in Stage 4, so the pipeline runs on CPU using only the
saved probability files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score

from src.cross_script_eval import (
    ID2LABEL,
    LABELS,
    PROB_COLS,
    evaluate_split,
)
from src.paper_eval import fast_macro_f1_from_ids

DEFAULT_SEED = 42
STAGE3_SELECTED_MODEL = "muril_s3_consistency_l0.5"

DEFAULT_CANDIDATE_MODELS: tuple[str, ...] = (
    "muril",
    "xlmr",
    "muril_translit",
    "xlmr_translit",
    "muril_consistency_l1",
    "xlmr_consistency_l1",
    "muril_translit_tuned",
    STAGE3_SELECTED_MODEL,
)

# Pre-declared candidate sets keep the validation search small and
# interpretable.  The first two reproduce the members of the existing
# Ensemble (Neural) and Ensemble (All) runs; the remaining sets add the
# validation-selected Stage 3 model to those groups and to the full strong
# Transformer pool.
DEFAULT_CANDIDATE_SETS: dict[str, tuple[str, ...]] = {
    "prior_neural": (
        "muril_translit",
        "xlmr_translit",
        "muril_consistency_l1",
    ),
    "prior_tier2_all": (
        "muril_translit",
        "muril_translit_tuned",
        "muril_consistency_l1",
        "xlmr_translit",
        "xlmr_consistency_l1",
    ),
    "prior_neural_plus_s3": (
        "muril_translit",
        "xlmr_translit",
        "muril_consistency_l1",
        STAGE3_SELECTED_MODEL,
    ),
    "prior_tier2_all_plus_s3": (
        "muril_translit",
        "muril_translit_tuned",
        "muril_consistency_l1",
        "xlmr_translit",
        "xlmr_consistency_l1",
        STAGE3_SELECTED_MODEL,
    ),
    "all_transformers_plus_s3": (
        "muril",
        "xlmr",
        "muril_translit",
        "xlmr_translit",
        "muril_consistency_l1",
        "xlmr_consistency_l1",
        "muril_translit_tuned",
        STAGE3_SELECTED_MODEL,
    ),
}

DEFAULT_WEIGHTING_SPECS: tuple[dict[str, Any], ...] = (
    {"weighting": "val_f1", "weight_power": 2.0},
    {"weighting": "softmax_val_f1", "temperature": 0.05},
    {"weighting": "uniform"},
    {"weighting": "dirichlet_search", "grid_samples": 5000, "seed": DEFAULT_SEED},
)

SUPPORTED_WEIGHTINGS = (
    "val_f1",
    "softmax_val_f1",
    "uniform",
    "dirichlet_search",
    "grid_search",
)


def probs_to_labels(probs: np.ndarray) -> list[str]:
    """Convert an (N, 3) probability matrix to predicted sentiment labels."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(LABELS):
        raise ValueError(f"Expected probs shape (N, {len(LABELS)}), got {arr.shape}")
    return [ID2LABEL[int(i)] for i in arr.argmax(axis=1)]


def validate_and_normalize_probs(probs: np.ndarray, name: str = "probs") -> np.ndarray:
    """Validate an (N, 3) probability matrix and row-normalize it."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(LABELS):
        raise ValueError(f"{name}: expected shape (N, {len(LABELS)}), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains NaN or Inf values")
    if (arr < -1e-9).any():
        raise ValueError(f"{name}: contains negative probabilities")
    arr = np.clip(arr, 0.0, None)
    row_sums = arr.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError(f"{name}: has zero-sum probability row(s)")
    return arr / row_sums


def load_probs_csv(path: Path | str, expected_df: pd.DataFrame) -> np.ndarray:
    """Load a saved probability file and verify row alignment with a split."""
    path = Path(path)
    df = pd.read_csv(path)
    if len(df) != len(expected_df):
        raise ValueError(f"{path}: row count {len(df)} != expected {len(expected_df)}")

    missing_cols = [c for c in PROB_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path}: missing probability columns {missing_cols}")

    for key_col in ("id", "group_id", "script"):
        if key_col not in expected_df.columns:
            continue
        if key_col not in df.columns:
            raise ValueError(f"{path}: missing alignment column '{key_col}'")
        left = df[key_col].astype(str).tolist()
        right = expected_df[key_col].astype(str).tolist()
        if left != right:
            raise ValueError(f"{path}: column '{key_col}' does not align with split")

    if "true_sentiment" in df.columns and "sentiment" in expected_df.columns:
        left = df["true_sentiment"].astype(str).tolist()
        right = expected_df["sentiment"].astype(str).tolist()
        if left != right:
            raise ValueError(f"{path}: true_sentiment does not align with split")
    elif "sentiment" in df.columns and "sentiment" in expected_df.columns:
        left = df["sentiment"].astype(str).tolist()
        right = expected_df["sentiment"].astype(str).tolist()
        if left != right:
            raise ValueError(f"{path}: sentiment does not align with split")

    return validate_and_normalize_probs(
        df[PROB_COLS].to_numpy(dtype=np.float64), name=str(path)
    )


def resolve_model_dir(model_key: str, root: Path | str = ".") -> Path:
    """Resolve a model run key under results/dl/ or results/stage3/dl/."""
    root = Path(root)
    for relative in (Path("results/dl"), Path("results/stage3/dl")):
        candidate = root / relative / model_key
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Model run '{model_key}' not found under results/dl or results/stage3/dl"
    )


def load_model_probability_bundle(
    model_key: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    triplets_df: pd.DataFrame,
    root: Path | str = ".",
) -> dict[str, np.ndarray]:
    """Load aligned val/test/triplet probabilities for one saved model run."""
    model_dir = resolve_model_dir(model_key, root=root)
    return {
        "val": load_probs_csv(model_dir / "probs_val.csv", val_df),
        "test": load_probs_csv(model_dir / "probs_test.csv", test_df),
        "triplets": load_probs_csv(model_dir / "probs_triplets.csv", triplets_df),
    }


def multiclass_log_loss(y_true: list[str] | np.ndarray, probs: np.ndarray) -> float:
    """Multiclass log loss for labels in LABELS using row-normalized probabilities."""
    arr = validate_and_normalize_probs(probs, name="probs")
    y = [str(v) for v in y_true]
    if len(y) != len(arr):
        raise ValueError(f"y_true length {len(y)} != probs rows {len(arr)}")
    label_to_id = {label: idx for idx, label in enumerate(LABELS)}
    unknown = sorted(set(y) - set(label_to_id))
    if unknown:
        raise ValueError(f"Unknown sentiment labels: {unknown}")
    y_ids = np.array([label_to_id[label] for label in y], dtype=np.int64)
    true_probs = np.clip(arr[np.arange(len(arr)), y_ids], 1e-12, 1.0)
    return float(-np.log(true_probs).mean())


def brier_score_multiclass(y_true: list[str] | np.ndarray, probs: np.ndarray) -> float:
    """Mean multiclass Brier score (lower is better)."""
    arr = validate_and_normalize_probs(probs, name="probs")
    y = [str(v) for v in y_true]
    if len(y) != len(arr):
        raise ValueError(f"y_true length {len(y)} != probs rows {len(arr)}")
    label_to_id = {label: idx for idx, label in enumerate(LABELS)}
    y_ids = np.array([label_to_id[label] for label in y], dtype=np.int64)
    one_hot = np.zeros_like(arr, dtype=np.float64)
    one_hot[np.arange(len(arr)), y_ids] = 1.0
    return float(np.mean(np.sum((arr - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    y_true: list[str] | np.ndarray,
    probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    arr = validate_and_normalize_probs(probs, name="probs")
    y = [str(v) for v in y_true]
    if len(y) != len(arr):
        raise ValueError(f"y_true length {len(y)} != probs rows {len(arr)}")

    pred_ids = arr.argmax(axis=1)
    confidences = arr.max(axis=1)
    y_ids = np.array([{label: i for i, label in enumerate(LABELS)}[label] for label in y])
    correct = (pred_ids == y_ids).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(arr)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correct[mask].mean())
        ece += (count / n) * abs(avg_conf - avg_acc)
    return float(ece)


def calibration_metrics(
    y_true: list[str] | np.ndarray,
    probs: np.ndarray,
) -> dict[str, float]:
    """Compute accuracy, macro-F1 and probability-quality metrics."""
    arr = validate_and_normalize_probs(probs, name="probs")
    y = [str(v) for v in y_true]
    preds = probs_to_labels(arr)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, labels=LABELS, average="macro", zero_division=0)),
        "log_loss": multiclass_log_loss(y, arr),
        "brier_score": brier_score_multiclass(y, arr),
        "expected_calibration_error": expected_calibration_error(y, arr),
        "mean_confidence": float(arr.max(axis=1).mean()),
    }


def weighted_average_probs(
    probs_list: list[np.ndarray],
    weights: np.ndarray | list[float],
) -> np.ndarray:
    """Compute a weighted probability average across models."""
    if not probs_list:
        raise ValueError("probs_list cannot be empty")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(probs_list),):
        raise ValueError(f"weights shape {w.shape} != ({len(probs_list)},)")
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError(f"Invalid ensemble weights: {w}")
    w = w / w.sum()

    base_shape = probs_list[0].shape
    acc = np.zeros(base_shape, dtype=np.float64)
    for weight, probs in zip(w, probs_list):
        arr = validate_and_normalize_probs(probs, name="member_probs")
        if arr.shape != base_shape:
            raise ValueError(f"Probability matrix shape mismatch: {arr.shape} != {base_shape}")
        acc += weight * arr
    return validate_and_normalize_probs(acc, name="ensemble")


def compute_validation_weights(
    val_df: pd.DataFrame,
    val_probs_list: list[np.ndarray],
    *,
    weighting: str = "val_f1",
    weight_power: float = 2.0,
    temperature: float = 0.05,
    grid_samples: int = 5000,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, list[float]]:
    """Fit ensemble weights strictly on validation metrics and probabilities."""
    n_models = len(val_probs_list)
    if n_models == 0:
        raise ValueError("At least one model is required for ensembling")
    if weighting not in SUPPORTED_WEIGHTINGS:
        raise ValueError(f"Unsupported weighting strategy: {weighting}")

    norm_probs = [
        validate_and_normalize_probs(p, name=f"model_{i}_val")
        for i, p in enumerate(val_probs_list)
    ]
    individual_f1s = [
        float(evaluate_split(val_df, probs_to_labels(p))["macro_f1"])
        for p in norm_probs
    ]

    if n_models == 1:
        return np.array([1.0], dtype=np.float64), individual_f1s

    if weighting == "uniform":
        return np.full(n_models, 1.0 / n_models, dtype=np.float64), individual_f1s

    if weighting == "val_f1":
        if weight_power < 0:
            raise ValueError(f"weight_power must be >= 0, got {weight_power}")
        scores = np.maximum(np.array(individual_f1s, dtype=np.float64), 1e-8) ** weight_power
        weights = scores / scores.sum()
        return weights, individual_f1s

    if weighting == "softmax_val_f1":
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        scaled = np.array(individual_f1s, dtype=np.float64) / temperature
        scaled -= scaled.max()
        exp_scores = np.exp(scaled)
        weights = exp_scores / exp_scores.sum()
        return weights, individual_f1s

    # Dirichlet / simplex search (grid_search is kept as an alias for the
    # existing ensemble_models.py naming).
    if grid_samples < 0:
        raise ValueError(f"grid_samples must be >= 0, got {grid_samples}")
    rng = np.random.default_rng(seed)
    candidates: list[np.ndarray] = [
        np.eye(n_models, dtype=np.float64)[i] for i in range(n_models)
    ]
    candidates.append(np.full(n_models, 1.0 / n_models, dtype=np.float64))
    if grid_samples > 0:
        candidates.extend(rng.dirichlet(np.ones(n_models), size=grid_samples))

    y_val = val_df["sentiment"].astype(str).tolist()
    label_to_id = {label: idx for idx, label in enumerate(LABELS)}
    unknown = sorted(set(y_val) - set(label_to_id))
    if unknown:
        raise ValueError(f"Unknown sentiment labels: {unknown}")
    y_true_ids = np.array([label_to_id[label] for label in y_val], dtype=np.int64)
    stacked = np.stack(norm_probs, axis=0)
    best_score: tuple[float, float] | None = None
    best_w = candidates[-1]
    for w in candidates:
        blended = np.tensordot(w, stacked, axes=(0, 0))
        pred_ids = blended.argmax(axis=1)
        f1 = fast_macro_f1_from_ids(y_true_ids, pred_ids)
        if best_score is None or f1 > best_score[0] + 1e-12:
            loss = multiclass_log_loss(y_val, blended)
            best_score = (f1, -loss)
            best_w = w
        elif abs(f1 - best_score[0]) <= 1e-12:
            loss = multiclass_log_loss(y_val, blended)
            if -loss > best_score[1]:
                best_score = (f1, -loss)
                best_w = w
    return best_w / best_w.sum(), individual_f1s


def temperature_scale_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling in log-probability space; labels are preserved."""
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    arr = validate_and_normalize_probs(probs, name="probs")
    log_probs = np.log(np.clip(arr, 1e-12, 1.0)) / temp
    log_probs -= log_probs.max(axis=1, keepdims=True)
    exp_probs = np.exp(log_probs)
    return validate_and_normalize_probs(exp_probs, name="calibrated_probs")


def fit_temperature_scaling(
    val_probs: np.ndarray,
    val_labels: list[str] | np.ndarray,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> tuple[float, float]:
    """Fit a single temperature by minimizing validation multiclass log loss."""
    if bounds[0] <= 0 or bounds[1] <= bounds[0]:
        raise ValueError(f"Invalid temperature bounds: {bounds}")
    y_val = [str(v) for v in val_labels]
    norm_probs = validate_and_normalize_probs(val_probs, name="val_probs")

    def objective(temp: float) -> float:
        return multiclass_log_loss(y_val, temperature_scale_probs(norm_probs, temp))

    result = minimize_scalar(
        objective,
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-4},
    )
    if not np.isfinite(result.fun):
        raise ValueError("Temperature scaling optimization failed")
    best_temp = float(result.x)
    return best_temp, float(result.fun)


def fit_calibration(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    *,
    method: str = "auto",
    temperature_bounds: tuple[float, float] = (0.05, 20.0),
) -> dict[str, Any]:
    """Fit calibration on validation only and report validation before/after.

    ``auto`` considers temperature scaling and keeps it only when it lowers
    validation log loss; otherwise it falls back to the identity mapping.
    """
    if method not in {"auto", "temperature", "none"}:
        raise ValueError(f"Unsupported calibration method: {method}")
    y_val = val_df["sentiment"].astype(str).tolist()
    base_probs = validate_and_normalize_probs(val_probs, name="val_probs")
    before = calibration_metrics(y_val, base_probs)

    if method == "none":
        return {
            "method": "none",
            "temperature": 1.0,
            "selection": "disabled",
            "validation_before": before,
            "validation_after": before,
        }

    temperature, optimized_log_loss = fit_temperature_scaling(
        base_probs, y_val, bounds=temperature_bounds
    )
    calibrated = temperature_scale_probs(base_probs, temperature)
    after = calibration_metrics(y_val, calibrated)

    if method == "auto" and after["log_loss"] >= before["log_loss"] - 1e-12:
        return {
            "method": "none",
            "temperature": 1.0,
            "selection": "validation_log_loss_fallback_to_identity",
            "requested_temperature": temperature,
            "optimized_validation_log_loss": optimized_log_loss,
            "validation_before": before,
            "validation_after": before,
        }

    return {
        "method": "temperature_scaling",
        "temperature": temperature,
        "selection": "validation_log_loss",
        "requested_temperature": temperature,
        "optimized_validation_log_loss": optimized_log_loss,
        "validation_before": before,
        "validation_after": after,
    }


def apply_calibration(probs: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    """Apply a fitted calibration configuration to any split's probabilities."""
    method = calibration.get("method", "none")
    if method == "none":
        return validate_and_normalize_probs(probs, name="calibrated_probs")
    if method == "temperature_scaling":
        return temperature_scale_probs(probs, float(calibration["temperature"]))
    raise ValueError(f"Unsupported fitted calibration method: {method}")


def _weighting_spec_label(spec: dict[str, Any]) -> str:
    weighting = str(spec["weighting"])
    if weighting == "val_f1":
        return f"val_f1_p{float(spec.get('weight_power', 2.0)):g}"
    if weighting == "softmax_val_f1":
        return f"softmax_val_f1_t{float(spec.get('temperature', 0.05)):g}"
    if weighting == "uniform":
        return "uniform"
    if weighting in {"dirichlet_search", "grid_search"}:
        return f"{weighting}_n{int(spec.get('grid_samples', 5000))}"
    return weighting


def select_stage4_configuration(
    val_df: pd.DataFrame,
    model_val_probs: dict[str, np.ndarray],
    *,
    candidate_sets: dict[str, tuple[str, ...]] | None = None,
    weighting_specs: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
    default_seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Select the ensemble configuration using validation data only.

    This function intentionally receives only validation probabilities and
    labels, so test and frozen-triplet metrics cannot affect selection.
    """
    sets = candidate_sets if candidate_sets is not None else DEFAULT_CANDIDATE_SETS
    specs = list(weighting_specs if weighting_specs is not None else DEFAULT_WEIGHTING_SPECS)
    if not sets:
        raise ValueError("No candidate model sets provided")
    if not specs:
        raise ValueError("No weighting specifications provided")

    y_val = val_df["sentiment"].astype(str).tolist()
    rows: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []

    for set_name, members in sets.items():
        member_list = tuple(str(m) for m in members)
        if not member_list:
            continue
        missing = [m for m in member_list if m not in model_val_probs]
        if missing:
            continue
        member_probs = [
            validate_and_normalize_probs(model_val_probs[m], name=f"{m}_val")
            for m in member_list
        ]
        for spec in specs:
            weighting = str(spec["weighting"])
            if weighting not in SUPPORTED_WEIGHTINGS:
                raise ValueError(f"Unsupported weighting strategy: {weighting}")
            weight_power = float(spec.get("weight_power", 2.0))
            softmax_temp = float(spec.get("temperature", 0.05))
            grid_samples = int(spec.get("grid_samples", 5000))
            seed = int(spec.get("seed", default_seed))

            weights, member_f1s = compute_validation_weights(
                val_df,
                member_probs,
                weighting=weighting,
                weight_power=weight_power,
                temperature=softmax_temp,
                grid_samples=grid_samples,
                seed=seed,
            )
            blended = weighted_average_probs(member_probs, weights)
            val_metrics = evaluate_split(val_df, probs_to_labels(blended))
            cal_metrics = calibration_metrics(y_val, blended)
            spec_label = _weighting_spec_label(spec)

            row = {
                "candidate_set": set_name,
                "members": " ".join(member_list),
                "n_models": len(member_list),
                "weighting_spec": spec_label,
                "weighting": weighting,
                "weight_power": weight_power if weighting == "val_f1" else np.nan,
                "softmax_temperature": softmax_temp
                if weighting == "softmax_val_f1"
                else np.nan,
                "grid_samples": grid_samples
                if weighting in {"dirichlet_search", "grid_search"}
                else np.nan,
                "seed": seed,
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
                "val_log_loss": float(cal_metrics["log_loss"]),
                "val_brier_score": float(cal_metrics["brier_score"]),
                "val_ece": float(cal_metrics["expected_calibration_error"]),
            }
            rows.append(row)

            cfg = {
                "candidate_set": set_name,
                "members": list(member_list),
                "weighting": weighting,
                "weighting_spec": spec_label,
                "weight_power": weight_power if weighting == "val_f1" else None,
                "temperature": softmax_temp if weighting == "softmax_val_f1" else None,
                "grid_samples": grid_samples
                if weighting in {"dirichlet_search", "grid_search"}
                else None,
                "seed": seed,
                "weights": {
                    member: float(weight)
                    for member, weight in zip(member_list, weights)
                },
                "member_val_macro_f1": {
                    member: float(f1)
                    for member, f1 in zip(member_list, member_f1s)
                },
                "validation": val_metrics,
                "validation_probability_metrics": cal_metrics,
            }
            configs.append(cfg)

    if not rows:
        raise ValueError(
            "No candidate set could be evaluated; missing required model probabilities"
        )

    # Primary criterion: validation macro-F1.  Ties break on lower validation
    # log loss, then higher validation accuracy, then deterministic names.
    ranked_indices = sorted(
        range(len(rows)),
        key=lambda i: (
            -rows[i]["val_macro_f1"],
            rows[i]["val_log_loss"],
            -rows[i]["val_accuracy"],
            rows[i]["candidate_set"],
            rows[i]["weighting_spec"],
        ),
    )
    best_idx = ranked_indices[0]
    selected = dict(configs[best_idx])
    selected["selection_criterion"] = (
        "max validation macro-F1; tie-break lower validation log loss"
    )
    return {
        "selected": selected,
        "candidates": rows,
        "candidate_sets": {
            name: list(members) for name, members in sets.items()
        },
    }


def _metrics_to_comparison_row(
    display_name: str,
    run_key: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    val_m = metrics["validation"]
    test_m = metrics["test"]
    trip_m = metrics["triplets"]
    return {
        "Model": display_name,
        "Run Key": run_key,
        "Val Macro-F1": round(float(val_m["macro_f1"]), 4),
        "Test Accuracy": round(float(test_m["accuracy"]), 4),
        "Test Macro-F1": round(float(test_m["macro_f1"]), 4),
        "Triplet Accuracy": round(float(trip_m["overall_accuracy"]), 4),
        "Triplet Macro-F1": round(float(trip_m["overall_macro_f1"]), 4),
        "3-Way Agreement": round(float(trip_m["three_way_agreement_rate"]), 4),
        "3-Way Flip Rate": round(float(trip_m["three_way_flip_rate"]), 4),
        "All-3-Correct": round(float(trip_m["all_three_correct_consistency"]), 4),
    }
