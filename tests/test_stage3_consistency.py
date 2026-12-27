# -*- coding: utf-8 -*-
"""Unit/integration tests for Stage 3 three-view JS consistency helpers."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from scripts.train_stage3_consistency import (
    ThreeViewSentimentDataset,
    make_three_view_collate,
    parse_args,
    resolve_out_key,
)
from src.stage3_consistency import (
    LAMBDA_MAX,
    LAMBDA_MIN,
    STAGE3_LAMBDA_GRID,
    build_three_view_records,
    js_divergence_multi,
    js_divergence_three_views,
    load_stage3_inputs,
    summarize_validation_lambda_results,
    three_view_consistency_loss,
    validate_stage3_training_inputs,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/stage2/processed"
FROZEN_SHA = "90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8"


def _aug_row(
    row_id: str,
    text: str,
    sentiment: str,
    script: str,
    *,
    group_id: str | None = None,
    aug_type: str = "original",
    parent_id: str | None = None,
    variant_index: int = 0,
) -> dict[str, object]:
    return {
        "id": row_id,
        "group_id": group_id or row_id,
        "text": text,
        "sentiment": sentiment,
        "script": script,
        "source": "original_train" if aug_type != "external_real" else "nepemo",
        "source_group": "original_train" if aug_type != "external_real" else "nepemo",
        "source_id": parent_id or row_id,
        "label_quality": "original",
        "default_include": True,
        "original_language": "",
        "original_script": script,
        "is_augmented": aug_type != "original",
        "aug_type": aug_type,
        "base_id": parent_id or row_id,
        "parent_id": parent_id or row_id,
        "variant_index": variant_index,
        "seed": -1 if aug_type == "original" else 42 + variant_index,
    }


def _sample_inputs():
    augmented = pd.DataFrame(
        [
            _aug_row("d1", "नेपाल राम्रो छ", "positive", "devanagari", group_id="g1"),
            _aug_row("r1", "nepal ramro chha", "positive", "romanized", group_id="g1"),
            _aug_row(
                "d1__translit_0",
                "nepaal ramro cha",
                "positive",
                "romanized",
                group_id="g1",
                aug_type="translit_stochastic",
                parent_id="d1",
                variant_index=0,
            ),
            _aug_row(
                "d1__translit_1",
                "nepal raamro chha",
                "positive",
                "romanized",
                group_id="g1",
                aug_type="translit_stochastic",
                parent_id="d1",
                variant_index=1,
            ),
            _aug_row("sp1", "nepal raamro xa", "positive", "romanized", group_id="g1"),
            _aug_row("d2", "यो राम्रो छैन", "negative", "devanagari", group_id="g2"),
            _aug_row(
                "d2__translit_0",
                "yo raamro chaina",
                "negative",
                "romanized",
                group_id="g2",
                aug_type="translit_stochastic",
                parent_id="d2",
                variant_index=0,
            ),
            _aug_row("ext1", "ekdam ramro", "positive", "romanized", aug_type="external_real"),
        ]
    )
    pairs = pd.DataFrame(
        [
            {
                "pair_id": "d1__pair_real",
                "group_id": "g1",
                "source_row_id": "d1",
                "text": "नेपाल राम्रो छ",
                "pair_text": "nepal ramro chha",
                "sentiment": "positive",
                "pair_type": "real_pair",
                "source": "original_train",
                "source_group": "original_train",
                "original_language": "",
            },
            {
                "pair_id": "d2__pair_synth",
                "group_id": "g2",
                "source_row_id": "d2",
                "text": "यो राम्रो छैन",
                "pair_text": "yo ramro chaina",
                "sentiment": "negative",
                "pair_type": "synthetic_translit",
                "source": "original_train",
                "source_group": "original_train",
                "original_language": "",
            },
        ]
    )
    return augmented, pairs


class TestStage3Data(unittest.TestCase):
    def test_validate_detects_provenance_and_leakage_errors(self) -> None:
        augmented, pairs = _sample_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/splits").mkdir(parents=True)
            pd.DataFrame(
                [{"text": "नेपाल राम्रो छ", "sentiment": "positive"}]
            ).to_csv(root / "data/splits/validation.csv", index=False)
            checks = validate_stage3_training_inputs(root, augmented, pairs)
            self.assertFalse(checks["frozen_triplets_hash_ok"])
            self.assertFalse(checks["no_exact_eval_or_triplet_overlap"])
            self.assertTrue(checks["pair_labels_match_source"])

            bad_pairs = pairs.copy()
            bad_pairs.loc[0, "sentiment"] = "negative"
            checks_bad = validate_stage3_training_inputs(root, augmented, bad_pairs)
            self.assertFalse(checks_bad["pair_labels_match_source"])

            missing_source = pairs.copy()
            missing_source.loc[0, "source_row_id"] = "does_not_exist"
            checks_missing = validate_stage3_training_inputs(root, augmented, missing_source)
            self.assertFalse(checks_missing["pair_source_ids_known"])

    def test_build_three_view_records_uses_variant_and_deduplicates_pool(self) -> None:
        augmented, pairs = _sample_inputs()
        records1, stats = build_three_view_records(augmented, pairs, seed=42)
        records2, _ = build_three_view_records(augmented, pairs, seed=42)
        self.assertEqual(records1, records2)

        paired = [r for r in records1 if r["has_triplet"]]
        self.assertEqual(len(paired), 2)
        self.assertEqual(stats["paired_records"], 2)
        self.assertEqual(stats["total_view_examples"], 2 * 3 + stats["unpaired_records"])

        real = next(r for r in paired if r["record_id"] == "d1__pair_real")
        self.assertEqual(real["has_triplet"], True)
        self.assertEqual(len(real["views"]), 3)
        self.assertEqual(real["views"][0], "नेपाल राम्रो छ")
        self.assertEqual(real["views"][1], "nepal ramro chha")
        self.assertNotEqual(real["views"][2], real["views"][1])
        self.assertEqual(real["third_view_origin"], "augmented_translit")
        self.assertEqual(real["sentiment"], "positive")

        synth = next(r for r in paired if r["record_id"] == "d2__pair_synth")
        self.assertEqual(synth["views"][2], "yo raamro chaina")
        self.assertNotEqual(synth["views"][2], synth["views"][1])

        unpaired = [r for r in records1 if not r["has_triplet"]]
        unpaired_ids = {r["record_id"] for r in unpaired}
        # Source Devanagari rows, paired Romanized row / variants used as views
        # are removed from the unpaired pool; independent spelling variant and
        # external row stay unpaired.
        self.assertNotIn("d1", unpaired_ids)
        self.assertNotIn("r1", unpaired_ids)
        self.assertNotIn("d2", unpaired_ids)
        self.assertIn("sp1", unpaired_ids)
        self.assertIn("ext1", unpaired_ids)
        self.assertTrue(all(len(r["views"]) == 1 for r in unpaired))
        self.assertTrue(all(r["pair_text"] == "" and r["third_text"] == "" for r in unpaired))
        self.assertGreater(stats["third_view_origin"]["augmented_translit"], 0)

    def test_build_falls_back_to_generated_transliteration(self) -> None:
        augmented = pd.DataFrame(
            [_aug_row("d1", "नेपाल राम्रो छ", "positive", "devanagari", group_id="g1")]
        )
        pairs = pd.DataFrame(
            [
                {
                    "pair_id": "d1__pair_synth",
                    "group_id": "g1",
                    "source_row_id": "d1",
                    "text": "नेपाल राम्रो छ",
                    "pair_text": "nepal ramro cha",
                    "sentiment": "positive",
                    "pair_type": "synthetic_translit",
                }
            ]
        )
        records, stats = build_three_view_records(augmented, pairs, seed=42)
        paired = [r for r in records if r["has_triplet"]]
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["third_view_origin"], "generated_translit")
        self.assertTrue(paired[0]["views"][2].strip())
        self.assertNotEqual(paired[0]["views"][2], paired[0]["views"][0])
        self.assertEqual(stats["third_view_origin"]["generated_translit"], 1)

    def test_build_rejects_conflicting_source_label(self) -> None:
        augmented, pairs = _sample_inputs()
        bad = pairs.copy()
        bad.loc[0, "sentiment"] = "negative"
        with self.assertRaises(ValueError):
            build_three_view_records(augmented, bad)

    def test_processed_stage2_artifacts_are_three_view_ready(self) -> None:
        if not (PROCESSED / "train_stage2_augmented.csv").exists():
            self.skipTest("Stage 2 processed artifacts not built yet")
        augmented, pairs = load_stage3_inputs(ROOT)
        checks = validate_stage3_training_inputs(ROOT, augmented, pairs)
        self.assertTrue(all(checks.values()), f"failed checks: {checks}")
        records, stats = build_three_view_records(augmented, pairs, seed=42)
        self.assertEqual(stats["paired_records"], len(pairs))
        self.assertEqual(stats["paired_records"], 3640)
        self.assertEqual(len(records), stats["total_records"])
        self.assertTrue(
            all(
                len(r["views"]) == 3 and all(str(v).strip() for v in r["views"])
                for r in records
                if r["has_triplet"]
            )
        )
        self.assertTrue(
            all(len(r["views"]) == 1 for r in records if not r["has_triplet"])
        )
        self.assertEqual(
            sha256_hex(ROOT / "data/controlled/cross_script_triplets_final.csv"),
            FROZEN_SHA,
        )


class TestStage3Loss(unittest.TestCase):
    def test_three_way_js_properties(self) -> None:
        torch.manual_seed(0)
        a = torch.randn(4, 3)
        b = torch.randn(4, 3)
        c = torch.randn(4, 3)

        same = js_divergence_three_views(a, a, a)
        self.assertLess(float(same.abs().max()), 1e-6)

        js = js_divergence_three_views(a, b, c)
        self.assertEqual(js.shape, (4,))
        self.assertTrue(torch.isfinite(js).all())
        self.assertTrue((js >= -1e-6).all())
        self.assertLessEqual(float(js.max()), math.log(3.0) + 1e-5)

        perm1 = js_divergence_three_views(a, b, c)
        perm2 = js_divergence_three_views(c, a, b)
        self.assertTrue(torch.allclose(perm1, perm2, atol=1e-6))

        multi = js_divergence_multi([a, b, c])
        self.assertTrue(torch.allclose(js, multi, atol=1e-6))
        with self.assertRaises(ValueError):
            js_divergence_multi([a])

    def test_three_view_consistency_loss_and_lambda_effect(self) -> None:
        torch.manual_seed(1)
        logits_a = torch.randn(5, 3, requires_grad=True)
        logits_b = torch.randn(5, 3, requires_grad=True)
        logits_c = torch.randn(5, 3, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 1, 0])

        loss_low = three_view_consistency_loss(
            [logits_a, logits_b, logits_c], labels, consistency_lambda=0.1
        )
        loss_high = three_view_consistency_loss(
            [logits_a, logits_b, logits_c], labels, consistency_lambda=2.0
        )
        js = js_divergence_three_views(logits_a, logits_b, logits_c).sum().detach()
        expected_diff = float((2.0 - 0.1) * js) / len(labels)
        self.assertAlmostEqual(
            float((loss_high - loss_low).detach()), expected_diff, places=5
        )
        loss_high.backward()
        self.assertIsNotNone(logits_a.grad)
        self.assertTrue(torch.isfinite(logits_a.grad).all())

        # Identical confident logits still incur CE but zero JS penalty.
        logits = torch.tensor([[4.0, 0.0, 0.0]] * 5, requires_grad=True)
        loss_with_js = three_view_consistency_loss(
            [logits, logits, logits], labels, consistency_lambda=2.0
        )
        loss_no_js = three_view_consistency_loss(
            [logits, logits, logits], labels, consistency_lambda=0.0
        )
        self.assertAlmostEqual(
            float(loss_with_js.detach()), float(loss_no_js.detach()), places=6
        )

    def test_dataset_and_dynamic_collate_shapes(self) -> None:
        class FakeTokenizer:
            pad_token_id = 0

            def __call__(
                self,
                texts,
                truncation=True,
                padding=False,
                max_length=8,
                return_tensors=None,
            ):
                ids = [[1] + [2] * min(len(t.split()), 3) + [3] for t in texts]
                if return_tensors == "pt":
                    max_len = max(len(x) for x in ids)
                    padded = [x + [0] * (max_len - len(x)) for x in ids]
                    return {
                        "input_ids": torch.tensor(padded, dtype=torch.long),
                        "attention_mask": torch.tensor(
                            [[1] * len(x) + [0] * (max_len - len(x)) for x in ids],
                            dtype=torch.long,
                        ),
                    }
                return {
                    "input_ids": ids,
                    "attention_mask": [[1] * len(x) for x in ids],
                }

        augmented, pairs = _sample_inputs()
        records, _ = build_three_view_records(augmented, pairs, seed=42)
        ds = ThreeViewSentimentDataset(
            records, FakeTokenizer(), max_len=8, dynamic_padding=True
        )
        self.assertEqual(len(ds), len(records))
        collate = make_three_view_collate(0)
        batch = collate([ds[0], ds[1], ds[2]])
        self.assertEqual(batch["labels"].shape, (3,))
        self.assertEqual(batch["has_triplet"].dtype, torch.bool)
        for view in range(3):
            ids = batch[f"view{view}_input_ids"]
            mask = batch[f"view{view}_attention_mask"]
            self.assertEqual(ids.shape, mask.shape)
        # Static padding path stores fixed max-length tensors.
        ds_static = ThreeViewSentimentDataset(
            records, FakeTokenizer(), max_len=8, dynamic_padding=False
        )
        self.assertEqual(ds_static[0]["labels"].dtype, torch.long)


class TestStage3TuningAndCLI(unittest.TestCase):
    def test_validation_only_lambda_selection_ignores_test_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, lam, val_f1, test_f1 in [
                ("muril_s3_consistency_l0.1", 0.1, 0.70, 0.99),
                ("muril_s3_consistency_l1", 1.0, 0.75, 0.10),
                ("muril_s3_consistency_l2", 2.0, 0.74, 0.95),
            ]:
                d = root / name
                d.mkdir()
                (d / "config.json").write_text(
                    json.dumps(
                        {
                            "stage": 3,
                            "model": "MuRIL",
                            "consistency_lambda": lam,
                            "seed": 42,
                        }
                    ),
                    encoding="utf-8",
                )
                (d / "metrics.json").write_text(
                    json.dumps(
                        {
                            "validation": {
                                "accuracy": val_f1 - 0.01,
                                "macro_f1": val_f1,
                                "per_class": {
                                    "negative": {"f1": val_f1},
                                    "neutral": {"f1": val_f1},
                                    "positive": {"f1": val_f1},
                                },
                                "per_script": {
                                    "romanized": {"macro_f1": val_f1},
                                },
                            },
                            "test": {"accuracy": test_f1, "macro_f1": test_f1},
                            "triplets": {"three_way_agreement_rate": test_f1},
                        }
                    ),
                    encoding="utf-8",
                )
            table, best = summarize_validation_lambda_results(root)
            self.assertEqual(len(table), 3)
            self.assertEqual(best["consistency_lambda"], 1.0)
            self.assertEqual(best["run_key"], "muril_s3_consistency_l1")
            self.assertNotIn("test_macro_f1", table.columns)
            self.assertNotIn("triplets", table.columns)
            self.assertTrue((table["val_macro_f1"].diff().dropna() <= 0).all())

    def test_cli_lambda_range_and_output_key(self) -> None:
        self.assertEqual(STAGE3_LAMBDA_GRID[0], LAMBDA_MIN)
        self.assertEqual(STAGE3_LAMBDA_GRID[-1], LAMBDA_MAX)
        for lam in STAGE3_LAMBDA_GRID:
            args = parse_args(["--model", "muril", "--consistency-lambda", str(lam)])
            self.assertEqual(args.consistency_lambda, lam)
            display, hf, out_key = resolve_out_key(args)
            self.assertEqual(display, "MuRIL")
            self.assertEqual(hf, "google/muril-base-cased")
            self.assertTrue(out_key.startswith("muril_s3_consistency_l"))
        with self.assertRaises(SystemExit):
            parse_args(["--model", "muril", "--consistency-lambda", "0.05"])
        with self.assertRaises(SystemExit):
            parse_args(["--model", "muril", "--consistency-lambda", "2.5"])
        args = parse_args(
            ["--model", "xlmr", "--consistency-lambda", "0.5", "--run-name", "s3_trial"]
        )
        self.assertEqual(resolve_out_key(args)[2], "xlmr_s3_trial")


def sha256_hex(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
