# -*- coding: utf-8 -*-
"""Unit tests for Tier 3 paper rigor, disaggregated evaluation, significance tests, and multi-seed aggregation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from scripts.generate_paper_tables import generate_all_tables
from scripts.train_bilstm import parse_args as bilstm_parse_args, resolve_out_key as bilstm_resolve_out_key
from scripts.train_transformer import (
    parse_args as transformer_parse_args,
    resolve_out_key as transformer_resolve_out_key,
)
from src.cross_script_eval import LABEL2ID, LABELS
from src.paper_eval import (
    ModelRun,
    aggregate_multiseed_tables,
    classify_test_source,
    compute_significance_tests,
    evaluate_test_disaggregated_by_source,
    fast_macro_f1_from_ids,
    mcnemar_test,
    paired_bootstrap_ci,
    strip_seed_suffix,
)

ROOT = Path(__file__).resolve().parents[1]


class TestDisaggregatedSourceEvaluation(unittest.TestCase):
    def test_classify_test_source_prefix_ordering(self) -> None:
        self.assertEqual(classify_test_source("romanized_dev_1008"), "romanized_dev_")
        self.assertEqual(classify_test_source("romanized_1008"), "romanized_")
        self.assertEqual(classify_test_source("nepsee_123:0"), "nepsee_")
        self.assertEqual(classify_test_source("code_mixed_456"), "code_mixed_")
        self.assertEqual(classify_test_source("unknown_1"), "other")

    def test_disaggregated_metrics_and_romanized_pair_rates(self) -> None:
        pred_test = pd.DataFrame(
            [
                {"id": "nepsee_1", "group_id": "merged_nepsee_1", "script": "devanagari", "true_sentiment": "positive", "predicted_sentiment": "positive"},
                {"id": "nepsee_2", "group_id": "merged_nepsee_2", "script": "devanagari", "true_sentiment": "negative", "predicted_sentiment": "neutral"},
                {"id": "code_mixed_1", "group_id": "merged_code_mixed_1", "script": "romanized", "true_sentiment": "neutral", "predicted_sentiment": "neutral"},
                # Pair 1: both correct (no flip)
                {"id": "romanized_10", "group_id": "merged_romanized_pair_10", "script": "romanized", "true_sentiment": "positive", "predicted_sentiment": "positive"},
                {"id": "romanized_dev_10", "group_id": "merged_romanized_pair_10", "script": "devanagari", "true_sentiment": "positive", "predicted_sentiment": "positive"},
                # Pair 2: flipped (romanized wrong, devanagari right)
                {"id": "romanized_11", "group_id": "merged_romanized_pair_11", "script": "romanized", "true_sentiment": "negative", "predicted_sentiment": "neutral"},
                {"id": "romanized_dev_11", "group_id": "merged_romanized_pair_11", "script": "devanagari", "true_sentiment": "negative", "predicted_sentiment": "negative"},
            ]
        )
        res = evaluate_test_disaggregated_by_source(pred_test)
        self.assertEqual(res["nepsee_ N"], 2)
        self.assertAlmostEqual(res["nepsee_ Accuracy"], 0.5, places=4)
        self.assertEqual(res["code_mixed_ N"], 1)
        self.assertAlmostEqual(res["code_mixed_ Accuracy"], 1.0, places=4)
        self.assertEqual(res["romanized_ N"], 2)
        self.assertAlmostEqual(res["romanized_ Accuracy"], 0.5, places=4)
        self.assertEqual(res["romanized_dev_ N"], 2)
        self.assertAlmostEqual(res["romanized_dev_ Accuracy"], 1.0, places=4)
        self.assertEqual(res["RomPair N"], 2)
        self.assertAlmostEqual(res["RomPair Flip Rate"], 0.5, places=4)
        self.assertAlmostEqual(res["RomPair Both-Correct Rate"], 0.5, places=4)

    def test_disaggregated_handles_empty_subsets(self) -> None:
        empty_df = pd.DataFrame(
            columns=["id", "group_id", "script", "true_sentiment", "predicted_sentiment"]
        )
        res = evaluate_test_disaggregated_by_source(empty_df)
        self.assertEqual(res["nepsee_ N"], 0)
        self.assertTrue(np.isnan(res["nepsee_ Accuracy"]))
        self.assertEqual(res["RomPair N"], 0)
        self.assertTrue(np.isnan(res["RomPair Flip Rate"]))


class TestSignificanceTests(unittest.TestCase):
    def test_fast_macro_f1_matches_sklearn(self) -> None:
        rng = np.random.default_rng(123)
        for _ in range(10):
            yt_ids = rng.integers(0, 3, size=80)
            yp_ids = rng.integers(0, 3, size=80)
            yt_lbl = [LABELS[i] for i in yt_ids]
            yp_lbl = [LABELS[i] for i in yp_ids]
            expected = float(f1_score(yt_lbl, yp_lbl, labels=LABELS, average="macro", zero_division=0))
            actual = fast_macro_f1_from_ids(yt_ids, yp_ids)
            self.assertAlmostEqual(actual, expected, places=10)

        # Degenerate missing-class case
        yt_ids = np.array([0, 0, 1, 1], dtype=np.int64)
        yp_ids = np.array([0, 0, 0, 0], dtype=np.int64)
        expected = float(f1_score([LABELS[i] for i in yt_ids], [LABELS[i] for i in yp_ids], labels=LABELS, average="macro", zero_division=0))
        self.assertAlmostEqual(fast_macro_f1_from_ids(yt_ids, yp_ids), expected, places=10)

    def test_mcnemar_exact_and_asymptotic(self) -> None:
        # Identical arrays -> discordant=0, p=1.0
        same = [True, False, True, True]
        res_same = mcnemar_test(same, same)
        self.assertEqual(res_same["discordant"], 0)
        self.assertEqual(res_same["p_exact"], 1.0)
        self.assertEqual(res_same["p_asymptotic"], 1.0)

        # Known discordant counts: n10=15, n01=3
        a = [True] * 15 + [False] * 3 + [True] * 10
        b = [False] * 15 + [True] * 3 + [True] * 10
        res = mcnemar_test(a, b)
        self.assertEqual(res["n10"], 15)
        self.assertEqual(res["n01"], 3)
        expected_exact = float(stats.binomtest(3, n=18, p=0.5, alternative="two-sided").pvalue)
        expected_chi2 = ((abs(15 - 3) - 1.0) ** 2) / 18.0
        self.assertAlmostEqual(res["p_exact"], expected_exact, places=10)
        self.assertAlmostEqual(res["chi2_stat"], expected_chi2, places=10)
        self.assertLess(res["p_exact"], 0.01)

    def test_paired_bootstrap_ci_and_group_resampling(self) -> None:
        y_true = ["positive"] * 30 + ["negative"] * 30 + ["neutral"] * 30
        pred_a = list(y_true)  # 100% accurate
        pred_b = ["neutral"] * 90  # 33.3% accurate
        res_acc = paired_bootstrap_ci(
            y_true, pred_a, pred_b, metric="accuracy", n_bootstrap=300, seed=42
        )
        self.assertGreater(res_acc["diff"], 0.5)
        self.assertGreater(res_acc["ci_low"], 0.4)
        self.assertTrue(res_acc["significant_95"])
        self.assertLessEqual(res_acc["ci_low"], res_acc["diff"])
        self.assertGreaterEqual(res_acc["ci_high"], res_acc["diff"])

        res_f1 = paired_bootstrap_ci(
            y_true, pred_a, pred_b, metric="macro_f1", n_bootstrap=300, seed=42
        )
        self.assertTrue(res_f1["significant_95"])

        # Group-level all_three_correct
        groups = [f"g{i // 3}" for i in range(90)]
        res_all3 = paired_bootstrap_ci(
            y_true,
            pred_a,
            pred_b,
            metric="all_three_correct",
            n_bootstrap=300,
            seed=42,
            group_ids=groups,
        )
        self.assertAlmostEqual(res_all3["score_a"], 1.0, places=6)
        self.assertAlmostEqual(res_all3["score_b"], 1.0 / 3.0, places=6)
        self.assertTrue(res_all3["significant_95"])

    def test_compute_significance_tests_detects_id_mismatch(self) -> None:
        df_a = pd.DataFrame(
            [{"id": "1", "true_sentiment": "positive", "predicted_sentiment": "positive"}]
        )
        df_b = pd.DataFrame(
            [{"id": "2", "true_sentiment": "positive", "predicted_sentiment": "positive"}]
        )
        trip_df = pd.DataFrame(
            [{"group_id": "g1", "script": "devanagari", "true_sentiment": "positive", "predicted_sentiment": "positive"}]
        )
        run_a = ModelRun("muril", "MuRIL", Path("."), {}, df_a, trip_df)
        run_b = ModelRun("muril_translit", "MuRIL + Translit", Path("."), {}, df_b, trip_df)
        with self.assertRaises(ValueError):
            compute_significance_tests(
                [run_a, run_b],
                target_keys=["muril_translit"],
                baseline_keys=["muril"],
                n_bootstrap=100,
            )


class TestMultiSeedAndRunName(unittest.TestCase):
    def test_strip_seed_suffix_and_aggregation(self) -> None:
        self.assertEqual(strip_seed_suffix("muril_translit_s43"), "muril_translit")
        self.assertEqual(strip_seed_suffix("muril_translit_seed44"), "muril_translit")
        self.assertEqual(strip_seed_suffix("muril_consistency_l1"), "muril_consistency_l1")

        overall_df = pd.DataFrame(
            [
                {
                    "Model": "MuRIL + Translit",
                    "Run Key": "muril_translit",
                    "Val Macro-F1": 0.7300,
                    "Test Accuracy": 0.7600,
                    "Test Macro-F1": 0.7600,
                    "Triplet Accuracy": 0.8700,
                    "Triplet Macro-F1": 0.8700,
                    "3-Way Agreement": 0.8500,
                    "3-Way Flip Rate": 0.1500,
                    "All-3-Correct": 0.7900,
                },
                {
                    "Model": "MuRIL + Translit (s43)",
                    "Run Key": "muril_translit_s43",
                    "Val Macro-F1": 0.7400,
                    "Test Accuracy": 0.7700,
                    "Test Macro-F1": 0.7700,
                    "Triplet Accuracy": 0.8800,
                    "Triplet Macro-F1": 0.8800,
                    "3-Way Agreement": 0.8600,
                    "3-Way Flip Rate": 0.1400,
                    "All-3-Correct": 0.8000,
                },
                {
                    "Model": "MuRIL + Translit (s44)",
                    "Run Key": "muril_translit_s44",
                    "Val Macro-F1": 0.7500,
                    "Test Accuracy": 0.7800,
                    "Test Macro-F1": 0.7800,
                    "Triplet Accuracy": 0.8900,
                    "Triplet Macro-F1": 0.8900,
                    "3-Way Agreement": 0.8700,
                    "3-Way Flip Rate": 0.1300,
                    "All-3-Correct": 0.8100,
                },
            ]
        )
        agg = aggregate_multiseed_tables(overall_df)
        self.assertEqual(len(agg), 1)
        row = agg.iloc[0]
        self.assertEqual(row["Family Key"], "muril_translit")
        self.assertEqual(row["N Seeds"], 3)
        self.assertAlmostEqual(row["Test Macro-F1 Mean"], 0.7700, places=4)
        self.assertAlmostEqual(row["Test Macro-F1 Std"], 0.0100, places=4)
        self.assertEqual(row["Test Macro-F1 (mean ± std)"], "0.7700 ± 0.0100")

    def test_seed_run_name_resolution_avoids_double_prefix(self) -> None:
        t_args_1 = transformer_parse_args(["--model", "muril", "--translit-aug", "--seed", "43", "--run-name", "translit_s43"])
        self.assertEqual(transformer_resolve_out_key(t_args_1)[2], "muril_translit_s43")

        t_args_2 = transformer_parse_args(["--model", "muril", "--translit-aug", "--seed", "43", "--run-name", "muril_translit_s43"])
        self.assertEqual(transformer_resolve_out_key(t_args_2)[2], "muril_translit_s43")

        b_args_1 = bilstm_parse_args(["--seed", "43", "--run-name", "bpe_s43"])
        self.assertEqual(bilstm_resolve_out_key(b_args_1), "bilstm_bpe_s43")

        b_args_2 = bilstm_parse_args(["--seed", "43", "--run-name", "bilstm_bpe_s43"])
        self.assertEqual(bilstm_resolve_out_key(b_args_2), "bilstm_bpe_s43")

    def test_generated_comparison_outputs_exist_and_complete(self) -> None:
        cmp_dir = ROOT / "results/comparison"
        overall = pd.read_csv(cmp_dir / "model_comparison_overall.csv")
        per_script = pd.read_csv(cmp_dir / "model_comparison_per_script.csv")
        disagg = pd.read_csv(cmp_dir / "test_disaggregated_by_source.csv")
        sig_csv = pd.read_csv(cmp_dir / "significance_tests.csv")
        sig_json = json.loads((cmp_dir / "significance_tests.json").read_text(encoding="utf-8"))

        expected_keys = {
            "logreg",
            "svm",
            "bilstm",
            "bilstm_bpe",
            "xlmr",
            "xlmr_translit",
            "xlmr_consistency_l1",
            "muril",
            "muril_translit",
            "muril_consistency_l1",
            "muril_translit_tuned",
            "ensemble_neural",
            "ensemble_tier2_all",
        }
        self.assertTrue(expected_keys.issubset(set(overall["Run Key"])))
        self.assertTrue(expected_keys.issubset(set(per_script["Run Key"])))
        self.assertTrue(expected_keys.issubset(set(disagg["Run Key"])))
        self.assertEqual(len(sig_csv), len(sig_json["comparisons"]))
        self.assertGreaterEqual(len(sig_csv), 64)

    def test_unequal_group_sizes_bootstrap_accuracy(self) -> None:
        # Group g0 has 1 item (wrong for A, right for B), g1 has 3 items (all right for A, all wrong for B)
        # True row-weighted diff = (3/4) - (1/4) = +0.50 (unweighted group mean would be 0.5 - 0.5 = 0.0)
        y_true = ["positive", "positive", "positive", "positive"]
        pred_a = ["negative", "positive", "positive", "positive"]
        pred_b = ["positive", "negative", "negative", "negative"]
        groups = ["g0", "g1", "g1", "g1"]
        res = paired_bootstrap_ci(
            y_true, pred_a, pred_b, metric="accuracy", n_bootstrap=200, seed=7, group_ids=groups
        )
        self.assertAlmostEqual(res["diff"], 0.5, places=6)

    def test_end_to_end_multiseed_discovery_on_disk(self) -> None:
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            res_dir = tmp_path / "results"
            out_dir = res_dir / "comparison"
            for src_rel, dst_rel in [
                ("dl/muril", "dl/muril"),
                ("dl/muril_translit", "dl/muril_translit"),
                ("dl/muril_translit", "dl/muril_translit_s43"),
            ]:
                shutil.copytree(ROOT / "results" / src_rel, res_dir / dst_rel)

            paths = generate_all_tables(
                root=ROOT,
                results_dir=res_dir,
                out_dir=out_dir,
                n_bootstrap=100,
                seed=42,
            )
            ms_df = pd.read_csv(paths["multiseed"])
            row = ms_df[ms_df["Family Key"] == "muril_translit"].iloc[0]
            self.assertEqual(int(row["N Seeds"]), 2)
            self.assertIn("±", str(row["Test Macro-F1 (mean ± std)"]))


if __name__ == "__main__":
    unittest.main()
