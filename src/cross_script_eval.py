# -*- coding: utf-8 -*-
"""
Shared data loading, SHA-256 triplet freeze verification, and evaluation metrics
for Nepali cross-script sentiment analysis (Devanagari, Romanized, Code-Mixed).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}
PROB_COLS = [f"prob_{label}" for label in LABELS]
TRIPLET_SCRIPTS = ["devanagari", "romanized", "code_mixed"]


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, with line endings normalised to LF
    (so the digest is identical on Windows, macOS and Linux)."""
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_splits_and_triplets(
    root: Path | str = ".",
    verify_frozen: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, test splits and frozen controlled triplets."""
    root = Path(root)
    train_df = pd.read_csv(root / "data/splits/train.csv")
    val_df = pd.read_csv(root / "data/splits/validation.csv")
    test_df = pd.read_csv(root / "data/splits/test.csv")

    triplets_path = root / "data/controlled/cross_script_triplets_final.csv"
    frozen_path = root / "data/controlled/FROZEN.json"
    if verify_frozen and frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        actual = sha256_file(triplets_path)
        if actual != frozen["sha256"]:
            raise ValueError(
                f"Triplets file SHA-256 mismatch: {actual} != {frozen['sha256']}"
            )

    triplets_df = pd.read_csv(triplets_path)
    return train_df, val_df, test_df, triplets_df


def evaluate_split(df: pd.DataFrame, y_pred: list[str] | np.ndarray) -> dict[str, Any]:
    """Compute overall, per-class, and per-script metrics for a split."""
    y_true = df["sentiment"].astype(str).tolist()
    y_pred_list = [str(p) for p in y_pred]

    per_class_report = classification_report(
        y_true, y_pred_list, labels=LABELS, output_dict=True, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": float(per_class_report[lbl]["precision"]),
            "recall": float(per_class_report[lbl]["recall"]),
            "f1": float(per_class_report[lbl]["f1-score"]),
            "support": int(per_class_report[lbl]["support"]),
        }
        for lbl in LABELS
    }

    per_script: dict[str, dict[str, Any]] = {}
    if "script" in df.columns:
        for script_name, sub in df.groupby("script"):
            idx = sub.index.to_numpy()
            sub_true = df.loc[idx, "sentiment"].astype(str).tolist()
            sub_pred = [y_pred_list[df.index.get_loc(i)] for i in idx]
            per_script[str(script_name)] = {
                "n": int(len(sub)),
                "accuracy": float(accuracy_score(sub_true, sub_pred)),
                "macro_f1": float(
                    f1_score(sub_true, sub_pred, labels=LABELS, average="macro", zero_division=0)
                ),
            }

    return {
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred_list)),
        "macro_precision": float(
            precision_score(y_true, y_pred_list, labels=LABELS, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred_list, labels=LABELS, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred_list, labels=LABELS, average="macro", zero_division=0)
        ),
        "per_class": per_class,
        "per_script": per_script,
    }


def evaluate_triplets(
    triplets_df: pd.DataFrame, y_pred: list[str] | np.ndarray
) -> dict[str, Any]:
    """Compute per-script metrics and cross-script consistency on controlled triplets."""
    df = triplets_df.copy()
    df["predicted_sentiment"] = [str(p) for p in y_pred]

    split_metrics = evaluate_split(df, df["predicted_sentiment"].tolist())

    pivoted_pred = df.pivot(index="group_id", columns="script", values="predicted_sentiment")
    pivoted_true = df.groupby("group_id")["sentiment"].first()

    n_groups = len(pivoted_pred)
    all_agree = (
        (pivoted_pred["devanagari"] == pivoted_pred["romanized"])
        & (pivoted_pred["romanized"] == pivoted_pred["code_mixed"])
    )
    all_correct = all_agree & (pivoted_pred["devanagari"] == pivoted_true)

    pair_flips = {}
    for a, b in [
        ("devanagari", "romanized"),
        ("devanagari", "code_mixed"),
        ("romanized", "code_mixed"),
    ]:
        pair_flips[f"{a}_vs_{b}_flip_rate"] = float((pivoted_pred[a] != pivoted_pred[b]).mean())

    return {
        "num_groups": int(n_groups),
        "num_utterances": int(len(df)),
        "overall_accuracy": split_metrics["accuracy"],
        "overall_macro_f1": split_metrics["macro_f1"],
        "per_script": split_metrics["per_script"],
        "three_way_agreement_rate": float(all_agree.mean()),
        "three_way_flip_rate": float(1.0 - all_agree.mean()),
        "all_three_correct_consistency": float(all_correct.mean()),
        "pairwise_flip_rates": pair_flips,
    }


def save_model_outputs(
    out_dir: Path | str,
    model_name: str,
    config: dict[str, Any],
    val_df: pd.DataFrame,
    val_pred: list[str] | np.ndarray,
    test_df: pd.DataFrame,
    test_pred: list[str] | np.ndarray,
    triplets_df: pd.DataFrame,
    triplets_pred: list[str] | np.ndarray,
    val_probs: np.ndarray | None = None,
    test_probs: np.ndarray | None = None,
    triplets_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Save predictions, metrics, confusion matrix, classification report, and optional probabilities."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_metrics = evaluate_split(val_df, val_pred)
    test_metrics = evaluate_split(test_df, test_pred)
    triplet_metrics = evaluate_triplets(triplets_df, triplets_pred)

    metrics = {
        "model": model_name,
        "validation": val_metrics,
        "test": test_metrics,
        "triplets": triplet_metrics,
    }

    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    y_true_test = test_df["sentiment"].astype(str).tolist()
    y_pred_test = [str(p) for p in test_pred]
    cm = confusion_matrix(y_true_test, y_pred_test, labels=LABELS)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
        out_dir / "confusion_matrix_test.csv"
    )
    (out_dir / "classification_report_test.txt").write_text(
        classification_report(y_true_test, y_pred_test, labels=LABELS, digits=4, zero_division=0),
        encoding="utf-8",
    )

    for split_name, df_split, preds, probs in [
        ("val", val_df, val_pred, val_probs),
        ("test", test_df, test_pred, test_probs),
    ]:
        out_df = df_split[["id", "group_id", "script", "text", "sentiment"]].copy()
        out_df = out_df.rename(columns={"sentiment": "true_sentiment"})
        out_df["predicted_sentiment"] = [str(p) for p in preds]
        out_df.insert(0, "model", model_name)
        out_df.to_csv(out_dir / f"predictions_{split_name}.csv", index=False)
        if probs is not None:
            probs_arr = np.asarray(probs, dtype=np.float64)
            if probs_arr.shape != (len(df_split), len(LABELS)):
                raise ValueError(
                    f"Expected {split_name} probs shape {(len(df_split), len(LABELS))}, got {probs_arr.shape}"
                )
            prob_df = out_df.drop(columns=["text"]).copy()
            for col_idx, col_name in enumerate(PROB_COLS):
                prob_df[col_name] = probs_arr[:, col_idx]
            prob_df.to_csv(out_dir / f"probs_{split_name}.csv", index=False)

    trip_out = triplets_df[["group_id", "script", "text", "sentiment"]].copy()
    trip_out = trip_out.rename(columns={"sentiment": "true_sentiment"})
    trip_out["predicted_sentiment"] = [str(p) for p in triplets_pred]
    trip_out.insert(0, "model", model_name)
    trip_out.to_csv(out_dir / "predictions_triplets.csv", index=False)
    if triplets_probs is not None:
        trip_probs_arr = np.asarray(triplets_probs, dtype=np.float64)
        if trip_probs_arr.shape != (len(triplets_df), len(LABELS)):
            raise ValueError(
                f"Expected triplets probs shape {(len(triplets_df), len(LABELS))}, got {trip_probs_arr.shape}"
            )
        trip_prob_df = trip_out.drop(columns=["text"]).copy()
        for col_idx, col_name in enumerate(PROB_COLS):
            trip_prob_df[col_name] = trip_probs_arr[:, col_idx]
        trip_prob_df.to_csv(out_dir / "probs_triplets.csv", index=False)

    return metrics
