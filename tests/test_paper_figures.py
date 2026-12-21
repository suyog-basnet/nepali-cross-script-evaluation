# -*- coding: utf-8 -*-
"""Unit tests for scripts/generate_paper_figures.py."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.generate_paper_figures import (
    CONFUSION_MATRIX_MODELS,
    _load_confusion_matrix,
    generate_all_figures,
    parse_args,
    plot_fig1_overall_f1_vs_consistency,
    plot_fig3_pairwise_flip_rates,
    plot_fig4_test_confusion_matrices,
    plot_fig5_disaggregated_by_source,
    plot_fig6_significance_bootstrap_ci,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ROOT = Path(__file__).resolve().parents[1]


class TestGeneratePaperFigures(unittest.TestCase):
    def test_parse_args_defaults_and_validation(self) -> None:
        args = parse_args([])
        self.assertEqual(args.dpi, 300)
        self.assertEqual(args.results_dir, ROOT / "results")
        self.assertEqual(args.out_dir, ROOT / "results/figures/comparison")

        custom = parse_args(["--dpi", "150", "--out-dir", "tmp_figs"])
        self.assertEqual(custom.dpi, 150)
        self.assertEqual(custom.out_dir, Path("tmp_figs"))

        with self.assertRaises(SystemExit):
            parse_args(["--dpi", "50"])

    def test_generate_all_figures_on_synthetic_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            cmp_dir = res_dir / "comparison"
            out_dir = Path(tmp) / "out_figs"
            cmp_dir.mkdir(parents=True)

            models = [
                ("TF-IDF + LogReg", "logreg"),
                ("MuRIL", "muril"),
                ("MuRIL + Translit", "muril_translit"),
                ("XLM-R + Translit", "xlmr_translit"),
                ("Ensemble (All)", "ensemble_tier2_all"),
            ]

            overall_rows = []
            per_script_rows = []
            disagg_rows = []
            for i, (name, key) in enumerate(models):
                overall_rows.append(
                    {
                        "Model": name,
                        "Run Key": key,
                        "Val Macro-F1": 0.70 + 0.01 * i,
                        "Test Accuracy": 0.72 + 0.01 * i,
                        "Test Macro-F1": 0.71 + 0.01 * i,
                        "Triplet Accuracy": 0.75 + 0.02 * i,
                        "Triplet Macro-F1": 0.74 + 0.02 * i,
                        "3-Way Agreement": 0.60 + 0.05 * i,
                        "3-Way Flip Rate": 0.40 - 0.05 * i,
                        "All-3-Correct": 0.50 + 0.05 * i,
                    }
                )
                per_script_rows.append(
                    {
                        "Model": name,
                        "Run Key": key,
                        "Test Devanagari F1": 0.75 + 0.01 * i,
                        "Test Romanized F1": 0.70 + 0.01 * i,
                        "Triplet Devanagari F1": 0.80 + 0.02 * i,
                        "Triplet Code-Mixed F1": 0.75 + 0.02 * i,
                        "Triplet Romanized F1": 0.70 + 0.02 * i,
                        "Flip Dev vs Rom": 0.30 - 0.04 * i,
                        "Flip Dev vs CM": 0.20 - 0.03 * i,
                        "Flip Rom vs CM": 0.25 - 0.03 * i,
                    }
                )
                disagg_rows.append(
                    {
                        "Model": name,
                        "Run Key": key,
                        "nepsee_ N": 310,
                        "nepsee_ Accuracy": 0.80,
                        "nepsee_ Macro-F1": 0.78 + 0.01 * i,
                        "code_mixed_ N": 1031,
                        "code_mixed_ Accuracy": 0.73,
                        "code_mixed_ Macro-F1": 0.72 + 0.01 * i,
                        "romanized_ N": 148,
                        "romanized_ Accuracy": 0.63,
                        "romanized_ Macro-F1": 0.62 + 0.01 * i,
                        "romanized_dev_ N": 148,
                        "romanized_dev_ Accuracy": 0.65,
                        "romanized_dev_ Macro-F1": 0.64 + 0.01 * i,
                        "RomPair N": 148,
                        "RomPair Flip Rate": 0.35 - 0.02 * i,
                        "RomPair Both-Correct Rate": 0.50 + 0.02 * i,
                        "Triplet N Groups": 68,
                        "Triplet Accuracy": 0.80,
                        "Triplet Macro-F1": 0.80,
                        "Triplet 3-Way Flip Rate": 0.25,
                        "Triplet All-3-Correct": 0.70,
                    }
                )

            pd.DataFrame(overall_rows).to_csv(cmp_dir / "model_comparison_overall.csv", index=False)
            pd.DataFrame(per_script_rows).to_csv(cmp_dir / "model_comparison_per_script.csv", index=False)
            pd.DataFrame(disagg_rows).to_csv(cmp_dir / "test_disaggregated_by_source.csv", index=False)

            sig_rows = []
            for name, key in models[2:]:
                for metric, diff, low, high, sig in [
                    ("test_accuracy", 0.02, 0.005, 0.035, True),
                    ("test_macro_f1", 0.018, -0.002, 0.038, False),
                ]:
                    sig_rows.append(
                        {
                            "Model": name,
                            "Run Key": key,
                            "Baseline": "MuRIL",
                            "Baseline Key": "muril",
                            "Metric": metric,
                            "Model Score": 0.76,
                            "Baseline Score": 0.74,
                            "Diff (Model - Base)": diff,
                            "Bootstrap 95% CI Low": low,
                            "Bootstrap 95% CI High": high,
                            "Bootstrap p": 0.01 if sig else 0.12,
                            "Bootstrap Sig (95%)": sig,
                        }
                    )
            pd.DataFrame(sig_rows).to_csv(cmp_dir / "significance_tests.csv", index=False)

            for run_key, _ in CONFUSION_MATRIX_MODELS:
                cm_dir = res_dir / "dl" / run_key
                cm_dir.mkdir(parents=True)
                cm_df = pd.DataFrame(
                    [[30, 5, 2], [4, 25, 6], [1, 3, 35]],
                    index=["negative", "neutral", "positive"],
                    columns=["negative", "neutral", "positive"],
                )
                cm_df.to_csv(cm_dir / "confusion_matrix_test.csv")

            paths = generate_all_figures(
                root=ROOT, results_dir=res_dir, out_dir=out_dir, dpi=120
            )
            self.assertEqual(len(paths), 6)
            for p in paths.values():
                self.assertTrue(p.exists(), f"Missing generated figure: {p}")
                data = p.read_bytes()
                self.assertGreater(len(data), 1000)
                self.assertTrue(data.startswith(PNG_MAGIC), f"Invalid PNG header in {p}")

    def test_real_results_generate_cleanly_at_300_dpi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "real_figs"
            paths = generate_all_figures(root=ROOT, out_dir=out_dir, dpi=300)
            expected_names = {
                "fig1_overall_f1_vs_consistency.png",
                "fig2_triplet_f1_by_script.png",
                "fig3_pairwise_flip_rates.png",
                "fig4_test_confusion_matrices.png",
                "fig5_disaggregated_by_source.png",
                "fig6_significance_bootstrap_ci.png",
            }
            self.assertEqual({p.name for p in paths.values()}, expected_names)
            for p in paths.values():
                self.assertTrue(p.exists())
                data = p.read_bytes()
                self.assertGreater(len(data), 10000)
                self.assertTrue(data.startswith(PNG_MAGIC))

    def test_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_sig = pd.DataFrame(
                columns=[
                    "Model",
                    "Run Key",
                    "Baseline Key",
                    "Metric",
                    "Diff (Model - Base)",
                    "Bootstrap 95% CI Low",
                    "Bootstrap 95% CI High",
                    "Bootstrap Sig (95%)",
                ]
            )
            with self.assertRaises(ValueError):
                plot_fig6_significance_bootstrap_ci(empty_sig, tmp_path / "sig.png")

            with self.assertRaises(FileNotFoundError):
                plot_fig4_test_confusion_matrices(tmp_path, tmp_path / "cm.png")

            with self.assertRaises(ValueError):
                plot_fig1_overall_f1_vs_consistency(pd.DataFrame(), tmp_path / "f1.png")
            with self.assertRaises(ValueError):
                plot_fig3_pairwise_flip_rates(pd.DataFrame(), pd.DataFrame(), tmp_path / "f3.png")
            with self.assertRaises(ValueError):
                plot_fig5_disaggregated_by_source(pd.DataFrame(), tmp_path / "f5.png")

    def test_load_confusion_matrix_baseline_and_dl_formats(self) -> None:
        baseline_cm_path = ROOT / "results" / "baselines" / "logreg" / "confusion_matrix_test.csv"
        dl_cm_path = ROOT / "results" / "dl" / "muril" / "confusion_matrix_test.csv"

        cm_base, labels_base = _load_confusion_matrix(baseline_cm_path)
        self.assertEqual(labels_base, ["negative", "neutral", "positive"])
        self.assertEqual(cm_base.shape, (3, 3))
        self.assertEqual(int(cm_base.sum()), 1637)

        cm_dl, labels_dl = _load_confusion_matrix(dl_cm_path)
        self.assertEqual(labels_dl, ["negative", "neutral", "positive"])
        self.assertEqual(cm_dl.shape, (3, 3))
        self.assertEqual(int(cm_dl.sum()), 1637)


if __name__ == "__main__":
    unittest.main()
