# -*- coding: utf-8 -*-
"""Unit/integration tests for Stage 4 ensemble optimization and calibration."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cross_script_eval import PROB_COLS, evaluate_split
from src.stage4_ensemble import (
    DEFAULT_CANDIDATE_MODELS,
    DEFAULT_CANDIDATE_SETS,
    _metrics_to_comparison_row,
    apply_calibration,
    calibration_metrics,
    compute_validation_weights,
    expected_calibration_error,
    fit_calibration,
    fit_temperature_scaling,
    load_probs_csv,
    probs_to_labels,
    select_stage4_configuration,
    temperature_scale_probs,
    validate_and_normalize_probs,
    weighted_average_probs,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_SHA = "90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8"
STAGE4 = ROOT / "results/stage4"


def _sample_df(n_per_class: int = 8) -> pd.DataFrame:
    labels = ["negative", "neutral", "positive"]
    rows = []
    idx = 0
    for label in labels:
        for _ in range(n_per_class):
            rows.append(
                {
                    "id": f"row_{idx}",
                    "group_id": f"group_{idx}",
                    "script": "devanagari" if idx % 2 == 0 else "romanized",
                    "text": f"text {idx}",
                    "sentiment": label,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def _one_hot_probs(df: pd.DataFrame) -> np.ndarray:
    labels = ["negative", "neutral", "positive"]
    out = np.zeros((len(df), 3), dtype=np.float64)
    for i, label in enumerate(df["sentiment"].astype(str)):
        out[i, labels.index(label)] = 1.0
    return out


class TestStage4ProbabilityValidation(unittest.TestCase):
    def test_normalization_rejects_invalid_probabilities(self) -> None:
        valid = validate_and_normalize_probs(
            np.array([[0.2, 0.3, 0.5], [0.1, 0.2, 0.7]]), name="ok"
        )
        self.assertTrue(np.allclose(valid.sum(axis=1), 1.0))

        with self.assertRaises(ValueError):
            validate_and_normalize_probs(np.array([[0.2, 0.8]]), name="bad_shape")
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(
                np.array([[0.2, np.nan, 0.8]]), name="nan"
            )
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(
                np.array([[0.2, -0.1, 0.9]]), name="negative"
            )
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(np.zeros((2, 3)), name="zero_rows")

    def test_load_probs_csv_checks_alignment(self) -> None:
        df = _sample_df(2)
        probs = _one_hot_probs(df)
        saved = df[["id", "group_id", "script", "sentiment"]].copy()
        saved = saved.rename(columns={"sentiment": "true_sentiment"})
        for idx, col in enumerate(PROB_COLS):
            saved[col] = probs[:, idx]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probs_val.csv"
            saved.to_csv(path, index=False)
            loaded = load_probs_csv(path, df)
            self.assertEqual(loaded.shape, (len(df), 3))
            self.assertTrue(np.allclose(loaded, probs))

            bad_id = saved.copy()
            bad_id.loc[0, "id"] = "different_id"
            bad_id.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_probs_csv(path, df)

            bad_label = saved.copy()
            bad_label.loc[0, "true_sentiment"] = "positive"
            bad_label.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_probs_csv(path, df)

            short = saved.iloc[:-1].copy()
            short.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_probs_csv(path, df)


class TestStage4Weighting(unittest.TestCase):
    def test_weighting_strategies_produce_valid_weights(self) -> None:
        df = _sample_df(4)
        perfect = _one_hot_probs(df)
        weaker = np.full_like(perfect, 1.0 / 3.0)

        for weighting in ["uniform", "val_f1", "softmax_val_f1", "dirichlet_search"]:
            weights, member_f1s = compute_validation_weights(
                df,
                [perfect, weaker],
                weighting=weighting,
                grid_samples=30,
                seed=42,
            )
            self.assertEqual(weights.shape, (2,))
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
            self.assertTrue((weights >= 0).all())
            self.assertEqual(len(member_f1s), 2)
            self.assertGreater(member_f1s[0], member_f1s[1])

        with self.assertRaises(ValueError):
            compute_validation_weights(df, [perfect], weighting="unknown")

    def test_weighted_average_validates_weights_and_shapes(self) -> None:
        p1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        p2 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        blended = weighted_average_probs([p1, p2], [0.75, 0.25])
        self.assertTrue(np.allclose(blended[0], [0.75, 0.0, 0.25]))
        self.assertTrue(np.allclose(blended.sum(axis=1), 1.0))

        with self.assertRaises(ValueError):
            weighted_average_probs([], [])
        with self.assertRaises(ValueError):
            weighted_average_probs([p1, p2], [1.0, -0.1])
        with self.assertRaises(ValueError):
            weighted_average_probs([p1, p2], [1.0])
        with self.assertRaises(ValueError):
            weighted_average_probs([p1, p1[:1]], [0.5, 0.5])


class TestStage4Calibration(unittest.TestCase):
    def test_temperature_scaling_preserves_argmax_and_improves_log_loss(self) -> None:
        labels = ["negative", "neutral", "positive"]
        y = [labels[i % 3] for i in range(30)]
        probs = np.full((30, 3), 0.01, dtype=np.float64)
        # 24 confident correct predictions and 6 confident wrong predictions:
        # scaling down the overconfidence should reduce validation log loss.
        for i, true_label in enumerate(y):
            true_idx = labels.index(true_label)
            if i < 24:
                probs[i, true_idx] = 0.98
            else:
                wrong_idx = (true_idx + 1) % 3
                probs[i, wrong_idx] = 0.98
        probs = validate_and_normalize_probs(probs)

        before = calibration_metrics(y, probs)
        temperature, _ = fit_temperature_scaling(probs, y)
        calibrated = temperature_scale_probs(probs, temperature)
        after = calibration_metrics(y, calibrated)

        self.assertGreater(temperature, 0.0)
        self.assertLess(after["log_loss"], before["log_loss"])
        self.assertEqual(probs_to_labels(probs), probs_to_labels(calibrated))
        self.assertTrue(np.allclose(calibrated.sum(axis=1), 1.0))
        self.assertTrue(np.isfinite(after["brier_score"]))
        self.assertTrue(0.0 <= after["expected_calibration_error"] <= 1.0)

        df = pd.DataFrame({"sentiment": y})
        fit = fit_calibration(df, probs, method="auto")
        self.assertEqual(fit["method"], "temperature_scaling")
        self.assertLess(
            fit["validation_after"]["log_loss"],
            fit["validation_before"]["log_loss"],
        )
        applied = apply_calibration(probs, fit)
        self.assertEqual(probs_to_labels(applied), probs_to_labels(probs))

    def test_calibration_none_and_invalid_temperature(self) -> None:
        df = _sample_df(2)
        probs = np.full((len(df), 3), 1.0 / 3.0)
        fit = fit_calibration(df, probs, method="none")
        self.assertEqual(fit["method"], "none")
        self.assertEqual(fit["temperature"], 1.0)
        self.assertTrue(np.allclose(apply_calibration(probs, fit), probs))

        with self.assertRaises(ValueError):
            temperature_scale_probs(probs, 0.0)
        with self.assertRaises(ValueError):
            fit_calibration(df, probs, method="unsupported")

    def test_ece_handles_empty_bins(self) -> None:
        y = ["positive", "negative"]
        probs = np.array([[0.99, 0.005, 0.005], [0.99, 0.005, 0.005]])
        ece = expected_calibration_error(y, probs, n_bins=10)
        # One correct at 0.99 confidence and one incorrect at 0.99 confidence.
        self.assertAlmostEqual(ece, 0.49, places=6)
        with self.assertRaises(ValueError):
            expected_calibration_error(y, probs, n_bins=0)


class TestStage4Selection(unittest.TestCase):
    def test_selection_uses_validation_only_and_prefers_best_set(self) -> None:
        df = _sample_df(4)
        perfect = _one_hot_probs(df)
        random_like = np.full_like(perfect, 1.0 / 3.0)

        result = select_stage4_configuration(
            df,
            {"good": perfect, "weak": random_like},
            candidate_sets={
                "single_good": ("good",),
                "single_weak": ("weak",),
                "pair": ("good", "weak"),
            },
            weighting_specs=(
                {"weighting": "uniform"},
                {"weighting": "val_f1", "weight_power": 2.0},
            ),
        )
        selected = result["selected"]
        self.assertEqual(selected["candidate_set"], "single_good")
        self.assertEqual(selected["members"], ["good"])
        self.assertEqual(selected["validation"]["macro_f1"], 1.0)
        self.assertEqual(selected["selection_criterion"], "max validation macro-F1; tie-break lower validation log loss")
        self.assertTrue(all("val_" in key or key in {"candidate_set", "members", "n_models", "weighting_spec", "weighting", "weight_power", "softmax_temperature", "grid_samples", "seed"} for row in result["candidates"] for key in row))

    def test_default_candidate_sets_match_existing_ensemble_configs(self) -> None:
        self.assertIn("muril_s3_consistency_l0.5", DEFAULT_CANDIDATE_MODELS)
        neural_cfg = ROOT / "results/dl/ensemble_neural/config.json"
        tier2_cfg = ROOT / "results/dl/ensemble_tier2_all/config.json"
        if neural_cfg.exists():
            cfg = json.loads(neural_cfg.read_text(encoding="utf-8"))
            self.assertEqual(
                list(DEFAULT_CANDIDATE_SETS["prior_neural"]), cfg["members"]
            )
        if tier2_cfg.exists():
            cfg = json.loads(tier2_cfg.read_text(encoding="utf-8"))
            self.assertEqual(
                list(DEFAULT_CANDIDATE_SETS["prior_tier2_all"]), cfg["members"]
            )


class TestStage4Artifacts(unittest.TestCase):
    def test_generated_stage4_artifacts_are_consistent(self) -> None:
        if not (STAGE4 / "selected_config.json").exists():
            self.skipTest("Stage 4 artifacts not generated yet")
        cfg = json.loads((STAGE4 / "selected_config.json").read_text(encoding="utf-8"))
        metrics = json.loads((STAGE4 / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["stage"], 4)
        self.assertEqual(cfg["selection_split"], "validation_only")
        self.assertAlmostEqual(sum(cfg["weights"].values()), 1.0, places=5)
        self.assertEqual(set(cfg["weights"]), set(cfg["members"]))

        val_df = pd.read_csv(ROOT / "data/splits/validation.csv")
        test_df = pd.read_csv(ROOT / "data/splits/test.csv")
        triplets_df = pd.read_csv(
            ROOT / "data/controlled/cross_script_triplets_final.csv"
        )
        val_probs = load_probs_csv(STAGE4 / "probs_val.csv", val_df)
        test_probs = load_probs_csv(STAGE4 / "probs_test.csv", test_df)
        trip_probs = load_probs_csv(STAGE4 / "probs_triplets.csv", triplets_df)
        self.assertTrue(np.allclose(val_probs.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(test_probs.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(trip_probs.sum(axis=1), 1.0))

        recomputed_val = evaluate_split(val_df, probs_to_labels(val_probs))
        recomputed_test = evaluate_split(test_df, probs_to_labels(test_probs))
        self.assertAlmostEqual(
            recomputed_val["macro_f1"], metrics["validation"]["macro_f1"], places=6
        )
        self.assertAlmostEqual(
            recomputed_test["macro_f1"], metrics["test"]["macro_f1"], places=6
        )
        self.assertEqual(cfg["calibration"]["fitted_on"], "validation_only")
        self.assertEqual(metrics["calibration"]["fitted_on"], "validation_only")

        from src.cross_script_eval import sha256_file

        self.assertEqual(
            sha256_file(ROOT / "data/controlled/cross_script_triplets_final.csv"),
            FROZEN_SHA,
        )
        comparison = pd.read_csv(STAGE4 / "comparison.csv")
        self.assertIn("Stage 4 Ensemble (selected)", comparison["Model"].tolist())


if __name__ == "__main__":
    unittest.main()
