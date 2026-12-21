# -*- coding: utf-8 -*-
"""
Validation-weighted probability ensembling over strong neural models.

Supports:
- Reading saved class probabilities (probs_val.csv, probs_test.csv, probs_triplets.csv)
  from results/dl/<run_key>/
- Computing missing probabilities directly from saved HuggingFace checkpoints
  in checkpoints/<run_key>/
- Weighting strategies fit strictly on validation:
  - val_f1: weights proportional to (val_macro_f1 ** weight_power)
  - softmax_val_f1: softmax(val_macro_f1 / temperature)
  - grid_search: simplex search maximizing validation Macro-F1
  - uniform: equal weights across neural models

Usage (from repo root):
    python scripts/ensemble_models.py --models muril_consistency_l1 xlmr_consistency_l1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_transformer import SentimentDataset, predict_probs_loader
from src.cross_script_eval import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    PROB_COLS,
    evaluate_split,
    load_splits_and_triplets,
    save_model_outputs,
)
from src.normalization import normalize_texts


def probs_to_labels(probs: np.ndarray) -> list[str]:
    """Convert (N, 3) probability matrix to predicted sentiment labels."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(LABELS):
        raise ValueError(f"Expected probs shape (N, {len(LABELS)}), got {arr.shape}")
    return [ID2LABEL[int(i)] for i in arr.argmax(axis=1)]


def validate_and_normalize_probs(probs: np.ndarray, name: str = "probs") -> np.ndarray:
    """Ensure probability matrix is (N, 3), finite, non-negative, and row-normalized."""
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


def load_probs_csv(path: Path, expected_df: pd.DataFrame) -> np.ndarray:
    """Load and validate alignment of a probs_{split}.csv file against expected_df."""
    df = pd.read_csv(path)
    if len(df) != len(expected_df):
        raise ValueError(
            f"{path}: row count {len(df)} != expected {len(expected_df)}"
        )
    missing_cols = [c for c in PROB_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path}: missing probability columns {missing_cols}")

    for key_col in ("id", "group_id", "script"):
        if key_col in df.columns and key_col in expected_df.columns:
            left = df[key_col].astype(str).tolist()
            right = expected_df[key_col].astype(str).tolist()
            if left != right:
                raise ValueError(f"{path}: column '{key_col}' does not align with split")

    return validate_and_normalize_probs(df[PROB_COLS].to_numpy(dtype=np.float64), name=str(path))


def compute_validation_weights(
    val_df: pd.DataFrame,
    val_probs_list: list[np.ndarray],
    *,
    weighting: str = "val_f1",
    weight_power: float = 2.0,
    temperature: float = 0.05,
    grid_samples: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Compute non-negative ensemble weights summing to 1 using validation split only."""
    n_models = len(val_probs_list)
    if n_models == 0:
        raise ValueError("At least one model is required for ensembling")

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
        weights = np.full(n_models, 1.0 / n_models, dtype=np.float64)
        return weights, individual_f1s

    if weighting == "val_f1":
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

    if weighting == "grid_search":
        rng = np.random.default_rng(seed)
        candidates: list[np.ndarray] = [
            np.eye(n_models, dtype=np.float64)[i] for i in range(n_models)
        ]
        candidates.append(np.full(n_models, 1.0 / n_models, dtype=np.float64))
        if grid_samples > 0:
            candidates.extend(rng.dirichlet(np.ones(n_models), size=grid_samples))

        best_f1 = -1.0
        best_w = candidates[-1]
        for w in candidates:
            blended = weighted_average_probs(norm_probs, w)
            f1 = float(evaluate_split(val_df, probs_to_labels(blended))["macro_f1"])
            if f1 > best_f1:
                best_f1 = f1
                best_w = w
        return best_w / best_w.sum(), individual_f1s

    raise ValueError(f"Unsupported weighting strategy: {weighting}")


def weighted_average_probs(
    probs_list: list[np.ndarray], weights: np.ndarray | list[float]
) -> np.ndarray:
    """Compute weighted probability average across models."""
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
    for weight, p in zip(w, probs_list):
        if p.shape != base_shape:
            raise ValueError(f"Probability matrix shape mismatch: {p.shape} != {base_shape}")
        acc += weight * p
    return validate_and_normalize_probs(acc, name="ensemble")


def _compute_probs_from_hf_checkpoint(
    ckpt_dir: Path,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    triplets_df: pd.DataFrame,
    *,
    batch_size: int,
    max_len: int,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (ckpt_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Missing HuggingFace checkpoint config at {ckpt_dir / 'config.json'}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)

    def _infer(df: pd.DataFrame) -> np.ndarray:
        texts = df["text"].astype(str).tolist()
        if normalize:
            texts = normalize_texts(texts)
        ds = SentimentDataset(
            texts,
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            tokenizer,
            max_len,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        _, probs = predict_probs_loader(model, loader, device, use_amp)
        return probs

    return _infer(val_df), _infer(test_df), _infer(triplets_df)


def _save_split_probs_cache(
    res_dir: Path,
    model_name: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    triplets_df: pd.DataFrame,
    val_probs: np.ndarray,
    test_probs: np.ndarray,
    trip_probs: np.ndarray,
) -> None:
    res_dir.mkdir(parents=True, exist_ok=True)
    for split_name, df_split, probs in [
        ("val", val_df, val_probs),
        ("test", test_df, test_probs),
    ]:
        out_df = df_split[["id", "group_id", "script", "sentiment"]].copy()
        out_df = out_df.rename(columns={"sentiment": "true_sentiment"})
        out_df["predicted_sentiment"] = probs_to_labels(probs)
        out_df.insert(0, "model", model_name)
        for idx, col in enumerate(PROB_COLS):
            out_df[col] = probs[:, idx]
        out_df.to_csv(res_dir / f"probs_{split_name}.csv", index=False)

    trip_out = triplets_df[["group_id", "script", "sentiment"]].copy()
    trip_out = trip_out.rename(columns={"sentiment": "true_sentiment"})
    trip_out["predicted_sentiment"] = probs_to_labels(trip_probs)
    trip_out.insert(0, "model", model_name)
    for idx, col in enumerate(PROB_COLS):
        trip_out[col] = trip_probs[:, idx]
    trip_out.to_csv(res_dir / "probs_triplets.csv", index=False)


def load_or_compute_model_probs(
    model_key: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    triplets_df: pd.DataFrame,
    *,
    root: Path = ROOT,
    batch_size: int = 32,
    max_len: int = 128,
    normalize_override: bool | None = None,
    save_missing_probs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    res_dir = root / "results/dl" / model_key
    probs_val_path = res_dir / "probs_val.csv"
    probs_test_path = res_dir / "probs_test.csv"
    probs_trip_path = res_dir / "probs_triplets.csv"

    if probs_val_path.exists() and probs_test_path.exists() and probs_trip_path.exists():
        return (
            load_probs_csv(probs_val_path, val_df),
            load_probs_csv(probs_test_path, test_df),
            load_probs_csv(probs_trip_path, triplets_df),
        )

    ckpt_dir = root / "checkpoints" / model_key
    cfg_path = res_dir / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    use_norm = (
        normalize_override
        if normalize_override is not None
        else bool(cfg.get("normalize", False))
    )
    use_max_len = int(cfg.get("max_len", max_len))
    display_name = str(cfg.get("model", model_key))

    print(
        f"Computing missing probabilities for '{model_key}' from {ckpt_dir} "
        f"(normalize={use_norm}, max_len={use_max_len})..."
    )
    val_probs, test_probs, trip_probs = _compute_probs_from_hf_checkpoint(
        ckpt_dir,
        val_df,
        test_df,
        triplets_df,
        batch_size=batch_size,
        max_len=use_max_len,
        normalize=use_norm,
    )
    if save_missing_probs:
        _save_split_probs_cache(
            res_dir,
            display_name,
            val_df,
            test_df,
            triplets_df,
            val_probs,
            test_probs,
            trip_probs,
        )
    return val_probs, test_probs, trip_probs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of neural run keys under results/dl/ or checkpoints/ (e.g., muril_consistency_l1 xlmr_consistency_l1).",
    )
    parser.add_argument(
        "--weighting",
        choices=["val_f1", "softmax_val_f1", "grid_search", "uniform"],
        default="val_f1",
        help="Validation-only weighting scheme.",
    )
    parser.add_argument("--weight-power", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--grid-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Force text normalization when computing probabilities from checkpoints.",
    )
    parser.add_argument(
        "--save-missing-probs",
        action="store_true",
        help="Cache computed probs_*.csv into each model's results/dl/<key>/ directory.",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default="ensemble_neural",
        help="Output directory name under results/dl/.",
    )
    args = parser.parse_args(argv)
    if args.temperature <= 0:
        parser.error("--temperature must be > 0")
    if args.grid_samples < 0:
        parser.error("--grid-samples must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    _, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT, verify_frozen=True)

    val_probs_list: list[np.ndarray] = []
    test_probs_list: list[np.ndarray] = []
    trip_probs_list: list[np.ndarray] = []

    for model_key in args.models:
        vp, tp, trp = load_or_compute_model_probs(
            model_key,
            val_df,
            test_df,
            triplets_df,
            root=ROOT,
            batch_size=args.batch_size,
            max_len=args.max_len,
            normalize_override=True if args.normalize else None,
            save_missing_probs=args.save_missing_probs,
        )
        val_probs_list.append(vp)
        test_probs_list.append(tp)
        trip_probs_list.append(trp)

    weights, member_val_f1s = compute_validation_weights(
        val_df,
        val_probs_list,
        weighting=args.weighting,
        weight_power=args.weight_power,
        temperature=args.temperature,
        grid_samples=args.grid_samples,
        seed=args.seed,
    )

    for model_key, f1, w in zip(args.models, member_val_f1s, weights):
        print(f"Member {model_key}: val_macro_f1={f1:.4f} | weight={w:.4f}")

    ens_val_probs = weighted_average_probs(val_probs_list, weights)
    ens_test_probs = weighted_average_probs(test_probs_list, weights)
    ens_trip_probs = weighted_average_probs(trip_probs_list, weights)

    ens_val_preds = probs_to_labels(ens_val_probs)
    ens_test_preds = probs_to_labels(ens_test_probs)
    ens_trip_preds = probs_to_labels(ens_trip_probs)

    config = {
        "model": f"NeuralEnsemble ({args.weighting})",
        "run_key": args.out_name,
        "members": list(args.models),
        "member_val_macro_f1": {
            m: round(f1, 6) for m, f1 in zip(args.models, member_val_f1s)
        },
        "weights": {m: round(float(w), 6) for m, w in zip(args.models, weights)},
        "weighting": args.weighting,
        "weight_power": args.weight_power if args.weighting == "val_f1" else None,
        "temperature": args.temperature if args.weighting == "softmax_val_f1" else None,
        "grid_samples": args.grid_samples if args.weighting == "grid_search" else None,
        "seed": args.seed,
    }
    metrics = save_model_outputs(
        ROOT / "results/dl" / args.out_name,
        config["model"],
        config,
        val_df,
        ens_val_preds,
        test_df,
        ens_test_preds,
        triplets_df,
        ens_trip_preds,
        val_probs=ens_val_probs,
        test_probs=ens_test_probs,
        triplets_probs=ens_trip_probs,
    )
    print(
        f"Ensemble Done! Val Macro-F1={metrics['validation']['macro_f1']:.4f} | "
        f"Test Macro-F1={metrics['test']['macro_f1']:.4f} | "
        f"Triplet Flip Rate={metrics['triplets']['three_way_flip_rate']:.4f} | "
        f"All-3-Correct={metrics['triplets']['all_three_correct_consistency']:.4f}"
    )


if __name__ == "__main__":
    main()
