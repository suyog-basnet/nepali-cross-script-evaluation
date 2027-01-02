# -*- coding: utf-8 -*-
"""Unit/integration tests for Stage 6 final Stage 5 evaluation helpers."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.cross_script_eval import PROB_COLS, LABELS, sha256_file
from src.stage4_ensemble import (
    apply_calibration,
    probs_to_labels,
    weighted_average_probs,
)
from src.stage6_eval import (
    Stage5AlignmentError,
    Stage5FrozenError,
    bootstrap_stage6_group_metrics,
    build_stage4_ensemble_predictions,
    evaluate_stage6_predictions,
    load_frozen_stage5,
    load_stage4_selected_config,
    load_stage6_prediction_csv,
    paired_stage6_significance,
    resolve_prediction_path,
    validate_stage6_prediction_frame,
)


def _stage5_long() -> pd.DataFrame:
    rows = []
    groups = [
        ("g1", "positive", "नेपाल राम्रो छ", "nepal ramro chha", "nepal ramro chha yaar"),
        ("g2", "negative", "यो नराम्रो छ", "yo naramro chha", "yo is naramro chha"),
        ("g3", "neutral", "आज सामान्य दिन", "aaja samanya din", "aaja normal din"),
    ]
    for gid, label, dev, rom, cm in groups:
        rows.extend(
            [
                {"group_id": gid, "text": dev, "script": "devanagari", "sentiment": label},
                {"group_id": gid, "text": rom, "script": "romanized", "sentiment": label},
                {"group_id": gid, "text": cm, "script": "code_mixed", "sentiment": label},
            ]
        )
    return pd.DataFrame(rows)


def _write_minimal_root(root: Path, *, stage5_long: pd.DataFrame | None = None) -> pd.DataFrame:
    (root / "data/controlled").mkdir(parents=True, exist_ok=True)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    (root / "data/stage2/processed").mkdir(parents=True, exist_ok=True)
    (root / "data/stage5").mkdir(parents=True, exist_ok=True)

    controlled = pd.DataFrame(
        [
            {
                "group_id": "ref_group",
                "text": "ok",
                "script": "romanized",
                "sentiment": "neutral",
            }
        ]
    )
    controlled_path = root / "data/controlled/cross_script_triplets_final.csv"
    controlled.to_csv(controlled_path, index=False)
    controlled_sha = sha256_file(controlled_path)
    (root / "data/controlled/FROZEN.json").write_text(
        json.dumps(
            {
                "file": "data/controlled/cross_script_triplets_final.csv",
                "sha256": controlled_sha,
            }
        ),
        encoding="utf-8",
    )

    empty = pd.DataFrame(
        columns=["id", "group_id", "text", "sentiment", "script"]
    )
    for rel in [
        "data/splits/train.csv",
        "data/splits/validation.csv",
        "data/splits/test.csv",
        "data/stage2/processed/external_real_train.csv",
    ]:
        empty.to_csv(root / rel, index=False)

    if stage5_long is None:
        stage5_long = _stage5_long()
    final_path = root / "data/stage5/stage5_triplets_final.csv"
    stage5_long.to_csv(final_path, index=False)
    stage5_sha = sha256_file(final_path)
    # Match the schema written by ``scripts/stage5_review.py finalize``:
    # human_verified/provisional are explicit, ``frozen`` is not required.
    frozen = {
        "file": "data/stage5/stage5_triplets_final.csv",
        "sha256": stage5_sha,
        "groups": int(stage5_long["group_id"].nunique()),
        "sentences": int(len(stage5_long)),
        "frozen_utc": "2027-01-01T00:00:00+00:00",
        "provisional": False,
        "human_verified": True,
        "controlled_source_frozen_sha256": controlled_sha,
    }
    (root / "data/stage5/FROZEN.json").write_text(
        json.dumps(frozen, indent=2), encoding="utf-8"
    )
    return stage5_long


def _perfect_predictions(stage5_long: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": stage5_long["group_id"],
            "script": stage5_long["script"],
            "predicted_sentiment": stage5_long["sentiment"],
        }
    )


def _predictions_with_probs(stage5_long: pd.DataFrame) -> pd.DataFrame:
    pred = _perfect_predictions(stage5_long)
    for idx, label in enumerate(LABELS):
        pred[f"prob_{label}"] = (
            stage5_long["sentiment"].astype(str) == label
        ).astype(float)
    return pred


class TestStage6FrozenGuard(unittest.TestCase):
    def test_load_frozen_stage5_accepts_valid_and_rejects_bad_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage5_long = _write_minimal_root(root)
            controlled_sha = sha256_file(
                root / "data/controlled/cross_script_triplets_final.csv"
            )
            with mock.patch(
                "src.stage6_eval.EXPECTED_CONTROLLED_TRIPLETS_SHA256",
                controlled_sha,
            ):
                loaded, info = load_frozen_stage5(
                    root, "data/stage5", verify_leakage=True
                )
                self.assertEqual(len(loaded), len(stage5_long))
                self.assertTrue(info["human_verified"])
                self.assertNotEqual(info.get("frozen"), False)
                self.assertFalse(info["provisional"])

                frozen_path = root / "data/stage5/FROZEN.json"
                original = json.loads(frozen_path.read_text(encoding="utf-8"))

                cases = [
                    ({**original, "human_verified": False}, "human_verified"),
                    ({**original, "frozen": False}, "frozen"),
                    ({**original, "provisional": True}, "provisional"),
                    ({**original, "sha256": "0" * 64}, "SHA-256"),
                    ({**original, "file": "data/stage5/missing.csv"}, "missing"),
                ]
                for record, needle in cases:
                    frozen_path.write_text(json.dumps(record), encoding="utf-8")
                    with self.subTest(needle=needle):
                        with self.assertRaises(Stage5FrozenError) as ctx:
                            load_frozen_stage5(
                                root, "data/stage5", verify_leakage=False
                            )
                        self.assertIn(needle, str(ctx.exception))

                frozen_path.unlink()
                with self.assertRaises(Stage5FrozenError) as ctx:
                    load_frozen_stage5(root, "data/stage5", verify_leakage=False)
                self.assertIn("not frozen", str(ctx.exception))


class TestStage6PredictionValidationAndMetrics(unittest.TestCase):
    def test_validation_alignment_and_errors(self) -> None:
        stage5 = _stage5_long()
        pred = _predictions_with_probs(stage5)
        aligned, probs = validate_stage6_prediction_frame(pred, stage5)
        self.assertEqual(len(aligned), len(stage5))
        self.assertIsNotNone(probs)
        self.assertEqual(probs.shape, (len(stage5), 3))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)

        missing = pred.iloc[:-1].copy()
        with self.assertRaises(Stage5AlignmentError):
            validate_stage6_prediction_frame(missing, stage5)

        duplicate = pd.concat([pred, pred.iloc[[0]]], ignore_index=True)
        with self.assertRaises(Stage5AlignmentError):
            validate_stage6_prediction_frame(duplicate, stage5)

        bad_label = pred.copy()
        bad_label.loc[0, "predicted_sentiment"] = "mixed"
        with self.assertRaises(Stage5AlignmentError):
            validate_stage6_prediction_frame(bad_label, stage5)

        bad_true = pred.copy()
        bad_true["true_sentiment"] = stage5["sentiment"].tolist()
        bad_true.loc[0, "true_sentiment"] = "negative"
        with self.assertRaises(Stage5AlignmentError):
            validate_stage6_prediction_frame(bad_true, stage5)

    def test_evaluation_metrics_for_perfect_and_consistent_wrong_preds(self) -> None:
        stage5 = _stage5_long()
        pred = _predictions_with_probs(stage5)
        metrics, aligned, probs = evaluate_stage6_predictions(stage5, pred)
        self.assertEqual(len(aligned), 9)
        self.assertIsNotNone(probs)
        self.assertEqual(metrics["overall"]["accuracy"], 1.0)
        self.assertEqual(metrics["overall"]["macro_f1"], 1.0)
        self.assertEqual(metrics["consistency"]["three_way_agreement_rate"], 1.0)
        self.assertEqual(
            metrics["consistency"]["all_three_correct_consistency"], 1.0
        )
        self.assertIsNotNone(metrics["probability"])
        self.assertEqual(metrics["per_script"]["devanagari"]["n"], 3)

        wrong = _perfect_predictions(stage5)
        wrong["predicted_sentiment"] = "negative"
        wrong_metrics, _, _ = evaluate_stage6_predictions(stage5, wrong)
        self.assertEqual(wrong_metrics["consistency"]["three_way_agreement_rate"], 1.0)
        # Only the negative group (g2) is all-three-correct.
        self.assertAlmostEqual(
            wrong_metrics["consistency"]["all_three_correct_consistency"], 1 / 3
        )
        self.assertAlmostEqual(wrong_metrics["overall"]["accuracy"], 1 / 3)


class TestStage6BootstrapAndSignificance(unittest.TestCase):
    def test_group_bootstrap_and_paired_significance(self) -> None:
        stage5 = _stage5_long()
        perfect = _perfect_predictions(stage5)
        ci_rows = bootstrap_stage6_group_metrics(
            stage5, perfect, n_boot=50, seed=7
        )
        metrics = {row["metric"] for row in ci_rows}
        self.assertIn("accuracy", metrics)
        self.assertIn("all_three_correct_consistency", metrics)
        self.assertIn("three_way_flip_rate", metrics)
        for row in ci_rows:
            self.assertLessEqual(row["ci_lower"], row["ci_upper"])
            self.assertGreaterEqual(row["ci_lower"], 0.0)
            self.assertLessEqual(row["ci_upper"], 1.0)

        all_negative = _perfect_predictions(stage5)
        all_negative["predicted_sentiment"] = "negative"
        sig = paired_stage6_significance(
            {"perfect": perfect, "all_negative": all_negative},
            stage5,
            reference_key="perfect",
            n_boot=50,
            seed=7,
        )
        self.assertEqual(
            set(sig["metric"]),
            {"accuracy", "three_way_agreement_rate", "all_three_correct_consistency"},
        )
        acc_row = sig[sig["metric"] == "accuracy"].iloc[0]
        self.assertLess(acc_row["delta"], 0)
        all3_row = sig[sig["metric"] == "all_three_correct_consistency"].iloc[0]
        self.assertEqual(int(all3_row["only_model"]), 0)
        self.assertEqual(int(all3_row["only_reference"]), 2)
        self.assertIsNotNone(all3_row["mcnemar_p_holm"])


class TestStage6Stage4Ensemble(unittest.TestCase):
    def test_fixed_stage4_ensemble_application_and_config_validation(self) -> None:
        stage5 = _stage5_long()
        m1 = np.zeros((len(stage5), 3), dtype=float)
        m2 = np.zeros((len(stage5), 3), dtype=float)
        label_to_idx = {label: idx for idx, label in enumerate(LABELS)}
        for i, label in enumerate(stage5["sentiment"].astype(str)):
            m1[i, label_to_idx[label]] = 1.0
            m2[i, (label_to_idx[label] + 1) % 3] = 1.0
        config = {
            "stage": 4,
            "model": "Test Stage 4 Ensemble",
            "run_key": "stage4_selected",
            "selection_split": "validation_only",
            "calibration_fitted_on": "validation_only",
            "members": ["m1", "m2"],
            "weights": {"m1": 0.75, "m2": 0.25},
            "calibration": {
                "method": "temperature_scaling",
                "temperature": 1.5,
                "fitted_on": "validation_only",
            },
        }
        pred_df, calibrated, uncalibrated = build_stage4_ensemble_predictions(
            stage5, {"m1": m1, "m2": m2}, config
        )
        expected_uncal = weighted_average_probs([m1, m2], [0.75, 0.25])
        expected_cal = apply_calibration(expected_uncal, config["calibration"])
        np.testing.assert_allclose(uncalibrated, expected_uncal)
        np.testing.assert_allclose(calibrated, expected_cal)
        self.assertEqual(
            pred_df["predicted_sentiment"].tolist(), probs_to_labels(expected_cal)
        )
        self.assertEqual(len(pred_df), len(stage5))

        with self.assertRaises(ValueError):
            build_stage4_ensemble_predictions(stage5, {"m1": m1}, config)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selected_config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            loaded = load_stage4_selected_config(path)
            self.assertEqual(loaded["members"], ["m1", "m2"])
            bad = {**config, "selection_split": "test"}
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_stage4_selected_config(path)


class TestStage6ScriptEndToEnd(unittest.TestCase):
    def test_cli_evaluates_precomputed_predictions_and_fixed_ensemble(self) -> None:
        from scripts import stage6_evaluate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage5 = _write_minimal_root(root)
            pred_dir = root / "preds"
            pred_dir.mkdir()
            for key, shift in [("m1", 0), ("m2", 1)]:
                pred = _perfect_predictions(stage5)
                if shift:
                    pred["predicted_sentiment"] = "negative"
                for idx, label in enumerate(LABELS):
                    if shift == 0:
                        values = (
                            stage5["sentiment"].astype(str) == label
                        ).astype(float).to_numpy()
                    else:
                        values = np.full(
                            len(stage5), 0.2 if label != "negative" else 0.6
                        )
                    pred[f"prob_{label}"] = values
                pred.to_csv(pred_dir / f"{key}.csv", index=False)

            stage4_config = {
                "stage": 4,
                "model": "Test Stage 4 Ensemble",
                "run_key": "stage4_selected",
                "selection_split": "validation_only",
                "calibration_fitted_on": "validation_only",
                "members": ["m1", "m2"],
                "weights": {"m1": 0.5, "m2": 0.5},
                "calibration": {
                    "method": "temperature_scaling",
                    "temperature": 1.2,
                    "fitted_on": "validation_only",
                },
            }
            cfg_path = root / "stage4_selected.json"
            cfg_path.write_text(json.dumps(stage4_config), encoding="utf-8")
            out_dir = root / "results/stage6"

            args = [
                "--pred-dir",
                str(pred_dir),
                "--stage4-config",
                str(cfg_path),
                "--out-dir",
                str(out_dir),
                "--stage5-dir",
                "data/stage5",
                "--skip-inference",
                "--bootstrap-samples",
                "20",
                "--seed",
                "11",
            ]
            controlled_sha = sha256_file(
                root / "data/controlled/cross_script_triplets_final.csv"
            )
            with mock.patch.object(stage6_evaluate, "ROOT", root), mock.patch(
                "src.stage6_eval.EXPECTED_CONTROLLED_TRIPLETS_SHA256",
                controlled_sha,
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = stage6_evaluate.main(args)
            self.assertEqual(rc, 0)
            for name in [
                "stage6_config.json",
                "metrics.json",
                "stage6_comparison.csv",
                "stage6_per_script.csv",
                "stage6_per_label.csv",
                "stage6_bootstrap_ci.csv",
                "stage6_significance.csv",
            ]:
                self.assertTrue((out_dir / name).exists(), name)
            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(metrics["stage5"]["human_verified"])
            self.assertIn("m1", metrics["models"])
            self.assertIn("m2", metrics["models"])
            self.assertIn("stage4_selected", metrics["models"])
            comp = pd.read_csv(out_dir / "stage6_comparison.csv")
            self.assertEqual(
                set(comp["Run Key"]), {"m1", "m2", "stage4_selected"}
            )
            self.assertTrue((out_dir / "predictions/m1.csv").exists())
            self.assertTrue((out_dir / "predictions/stage4_selected.csv").exists())

    def test_cli_refuses_unfrozen_stage5_without_writing_outputs(self) -> None:
        from scripts import stage6_evaluate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_root(root)
            (root / "data/stage5/FROZEN.json").unlink()
            out_dir = root / "results/stage6"

            args = [
                "--out-dir",
                str(out_dir),
                "--stage5-dir",
                "data/stage5",
                "--skip-inference",
            ]
            with mock.patch.object(stage6_evaluate, "ROOT", root):
                with self.assertRaises(Stage5FrozenError) as ctx:
                    stage6_evaluate.main(args)
            self.assertIn("not frozen", str(ctx.exception))
            self.assertFalse(out_dir.exists())

    def test_prediction_path_resolution_and_csv_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage5 = _write_minimal_root(root)
            pred = _packed = _predictions_with_probs(stage5)
            path = root / "preds/m1.csv"
            path.parent.mkdir()
            pred.to_csv(path, index=False)
            self.assertEqual(resolve_prediction_path(path.parent, "m1"), path)
            self.assertIsNone(resolve_prediction_path(path.parent, "missing"))
            loaded, probs = load_stage6_prediction_csv(path, stage5)
            self.assertEqual(len(loaded), len(stage5))
            self.assertIsNotNone(probs)


if __name__ == "__main__":
    unittest.main()
