# -*- coding: utf-8 -*-
"""Run Stage 4 validation-only ensemble optimization and calibration.

Usage (from repo root):
    python scripts/stage4_ensemble_calibration.py

Outputs are written under ``results/stage4/``.  Existing model outputs,
baselines, splits and frozen triplets are never modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import (  # noqa: E402
    evaluate_split,
    evaluate_triplets,
    load_splits_and_triplets,
    save_model_outputs,
)
from src.stage4_ensemble import (  # noqa: E402
    DEFAULT_CANDIDATE_MODELS,
    DEFAULT_WEIGHTING_SPECS,
    STAGE3_SELECTED_MODEL,
    _metrics_to_comparison_row,
    apply_calibration,
    calibration_metrics,
    fit_calibration,
    load_model_probability_bundle,
    probs_to_labels,
    select_stage4_configuration,
    weighted_average_probs,
)

COMPARISON_RUNS: list[tuple[str, str]] = [
    ("MuRIL", "muril"),
    ("XLM-R", "xlmr"),
    ("MuRIL + Translit", "muril_translit"),
    ("MuRIL + Translit (Tuned)", "muril_translit_tuned"),
    ("MuRIL + Consistency (L1)", "muril_consistency_l1"),
    ("XLM-R + Translit", "xlmr_translit"),
    ("XLM-R + Consistency (L1)", "xlmr_consistency_l1"),
    ("Stage 3 MuRIL (lambda=0.5)", STAGE3_SELECTED_MODEL),
    ("Ensemble (Neural, existing)", "ensemble_neural"),
    ("Ensemble (All, existing)", "ensemble_tier2_all"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_CANDIDATE_MODELS),
        help="Candidate model run keys under results/dl/ or results/stage3/dl/.",
    )
    parser.add_argument(
        "--out-dir",
        default="results/stage4",
        help="Output directory for Stage 4 artifacts.",
    )
    parser.add_argument(
        "--calibration",
        choices=["auto", "temperature", "none"],
        default="auto",
        help="Calibration fitting mode on validation only (default: auto).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-samples", type=int, default=5000)
    parser.add_argument("--weight-power", type=float, default=2.0)
    parser.add_argument("--softmax-temperature", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.grid_samples < 0:
        parser.error("--grid-samples must be >= 0")
    if args.weight_power < 0:
        parser.error("--weight-power must be >= 0")
    if args.softmax_temperature <= 0:
        parser.error("--softmax-temperature must be > 0")
    return args


def _load_existing_metrics(root: Path, run_key: str) -> dict[str, Any] | None:
    for relative in (Path("results/dl"), Path("results/stage3/dl")):
        path = root / relative / run_key / "metrics.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def build_comparison_table(
    root: Path,
    selected_metrics: dict[str, Any],
    selected_run_key: str,
) -> pd.DataFrame:
    rows = [
        _metrics_to_comparison_row(
            "Stage 4 Ensemble (selected)", selected_run_key, selected_metrics
        )
    ]
    for display_name, run_key in COMPARISON_RUNS:
        metrics = _load_existing_metrics(root, run_key)
        if metrics is None:
            continue
        rows.append(_metrics_to_comparison_row(display_name, run_key, metrics))
    return pd.DataFrame(rows)


def build_calibration_comparison(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_before_probs: np.ndarray,
    val_after_probs: np.ndarray,
    test_before_probs: np.ndarray,
    test_after_probs: np.ndarray,
) -> pd.DataFrame:
    y_val = val_df["sentiment"].astype(str).tolist()
    y_test = test_df["sentiment"].astype(str).tolist()
    splits = {
        "validation": (
            calibration_metrics(y_val, val_before_probs),
            calibration_metrics(y_val, val_after_probs),
        ),
        "test": (
            calibration_metrics(y_test, test_before_probs),
            calibration_metrics(y_test, test_after_probs),
        ),
    }
    rows: list[dict[str, Any]] = []
    for split_name, (before, after) in splits.items():
        for metric in before:
            rows.append(
                {
                    "Split": split_name,
                    "Metric": metric,
                    "Before": float(before[metric]),
                    "After": float(after[metric]),
                    "Delta": float(after[metric] - before[metric]),
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _, val_df, test_df, triplets_df = load_splits_and_triplets(
        ROOT, verify_frozen=True
    )

    models = list(dict.fromkeys(args.models))
    bundles: dict[str, dict[str, np.ndarray]] = {}
    for model_key in models:
        try:
            bundles[model_key] = load_model_probability_bundle(
                model_key, val_df, test_df, triplets_df, root=ROOT
            )
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc

    weighting_specs = (
        {"weighting": "val_f1", "weight_power": float(args.weight_power)},
        {
            "weighting": "softmax_val_f1",
            "temperature": float(args.softmax_temperature),
        },
        {"weighting": "uniform"},
        {
            "weighting": "dirichlet_search",
            "grid_samples": int(args.grid_samples),
            "seed": int(args.seed),
        },
    )

    # Selection receives validation probabilities only.
    model_val_probs = {key: bundle["val"] for key, bundle in bundles.items()}
    selection = select_stage4_configuration(
        val_df,
        model_val_probs,
        weighting_specs=weighting_specs,
        default_seed=args.seed,
    )
    selected = selection["selected"]
    members = list(selected["members"])
    weights = np.array(
        [float(selected["weights"][member]) for member in members],
        dtype=np.float64,
    )

    ens_val_uncal = weighted_average_probs(
        [bundles[m]["val"] for m in members], weights
    )
    ens_test_uncal = weighted_average_probs(
        [bundles[m]["test"] for m in members], weights
    )
    ens_trip_uncal = weighted_average_probs(
        [bundles[m]["triplets"] for m in members], weights
    )

    calibration = fit_calibration(
        val_df, ens_val_uncal, method=args.calibration
    )
    calibration["fitted_on"] = "validation_only"
    ens_val_cal = apply_calibration(ens_val_uncal, calibration)
    ens_test_cal = apply_calibration(ens_test_uncal, calibration)
    ens_trip_cal = apply_calibration(ens_trip_uncal, calibration)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = f"Stage4Ensemble ({selected['weighting_spec']})"
    config: dict[str, Any] = {
        "stage": 4,
        "model": model_name,
        "run_key": "stage4_selected",
        "selection_split": "validation_only",
        "selection_criterion": selected["selection_criterion"],
        "candidate_set": selected["candidate_set"],
        "members": members,
        "weighting": selected["weighting"],
        "weighting_spec": selected["weighting_spec"],
        "weight_power": selected["weight_power"],
        "softmax_temperature": selected["temperature"],
        "grid_samples": selected["grid_samples"],
        "seed": using_seed if (using_seed := selected["seed"]) is not None else args.seed,
        "weights": selected["weights"],
        "member_val_macro_f1": selected["member_val_macro_f1"],
        "validation_before_calibration": calibration["validation_before"],
        "calibration": calibration,
        "calibration_fitted_on": "validation_only",
        "frozen_triplets_sha256_verified": True,
    }

    metrics = save_model_outputs(
        out_dir,
        model_name,
        config,
        val_df,
        probs_to_labels(ens_val_cal),
        test_df,
        probs_to_labels(ens_test_cal),
        triplets_df,
        probs_to_labels(ens_trip_cal),
        val_probs=ens_val_cal,
        test_probs=ens_test_cal,
        triplets_probs=ens_trip_cal,
    )

    test_before_cal = calibration_metrics(
        test_df["sentiment"].astype(str).tolist(), ens_test_uncal
    )
    test_after_cal = calibration_metrics(
        test_df["sentiment"].astype(str).tolist(), ens_test_cal
    )
    metrics["stage"] = 4
    metrics["selection"] = {
        "split": "validation_only",
        "criterion": selected["selection_criterion"],
        "candidate_set": selected["candidate_set"],
        "weighting": selected["weighting"],
        "weighting_spec": selected["weighting_spec"],
        "weights": selected["weights"],
    }
    metrics["calibration"] = {
        "fitted_on": "validation_only",
        "method": calibration["method"],
        "temperature": calibration["temperature"],
        "selection": calibration["selection"],
        "validation_before": calibration["validation_before"],
        "validation_after": calibration["validation_after"],
        "test_before": test_before_cal,
        "test_after": test_after_cal,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "selected_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    search_df = pd.DataFrame(selection["candidates"]).sort_values(
        ["val_macro_f1", "val_log_loss", "val_accuracy"],
        ascending=[False, True, False],
        kind="mergesort",
    )
    search_df.to_csv(out_dir / "candidate_search.csv", index=False)

    cal_df = build_calibration_comparison(
        val_df,
        test_df,
        ens_val_uncal,
        ens_val_cal,
        ens_test_uncal,
        ens_test_cal,
    )
    cal_df.to_csv(out_dir / "calibration_comparison.csv", index=False)

    comparison_df = build_comparison_table(
        ROOT, metrics, "stage4_selected"
    )
    comparison_df.to_csv(out_dir / "comparison.csv", index=False)

    print(
        f"Selected: {selected['candidate_set']} | "
        f"{selected['weighting_spec']} | members={members}"
    )
    print(
        "Weights: "
        + ", ".join(f"{m}={selected['weights'][m]:.4f}" for m in members)
    )
    print(
        f"Validation macro-F1={metrics['validation']['macro_f1']:.4f} | "
        f"log loss {calibration['validation_before']['log_loss']:.4f} -> "
        f"{calibration['validation_after']['log_loss']:.4f} | "
        f"calibration={calibration['method']} (T={calibration['temperature']:.4f})"
    )
    print(
        f"Test macro-F1={metrics['test']['macro_f1']:.4f} | "
        f"Triplet macro-F1={metrics['triplets']['overall_macro_f1']:.4f} | "
        f"All-3-Correct={metrics['triplets']['all_three_correct_consistency']:.4f}"
    )
    print(f"Artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
