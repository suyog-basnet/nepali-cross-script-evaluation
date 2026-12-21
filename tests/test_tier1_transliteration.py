# -*- coding: utf-8 -*-
"""Unit tests for Tier 1 transliteration, train-only augmentation, and consistency pair construction."""
from __future__ import annotations

import ast
import py_compile
import random
import re
import unittest
from pathlib import Path

import pandas as pd

from src.cross_script_eval import load_splits_and_triplets
from src.transliteration import (
    DEVANAGARI_RE,
    build_consistency_training_records,
    build_translit_augmented_train_df,
    select_clean_nepsee_devanagari_mask,
    transliterate_devanagari_to_roman,
)

ROOT = Path(__file__).resolve().parents[1]


class TestTransliteration(unittest.TestCase):
    def test_empty_and_non_devanagari(self) -> None:
        self.assertEqual(transliterate_devanagari_to_roman(""), "")
        self.assertEqual(transliterate_devanagari_to_roman(None), "")  # type: ignore[arg-type]
        self.assertEqual(transliterate_devanagari_to_roman(float("nan")), "")  # type: ignore[arg-type]
        self.assertEqual(transliterate_devanagari_to_roman("hello 123!"), "hello 123!")
        self.assertEqual(transliterate_devanagari_to_roman("ॐ नमः शिवाय"), "om namah shiway")
        self.assertFalse(DEVANAGARI_RE.search(transliterate_devanagari_to_roman("ॐऽ")))

    def test_canonical_nepali_words(self) -> None:
        cases = {
            "नेपाल": "nepal",
            "राम्रो": "ramro",
            "छ": "chha",
            "छैन": "chhaina",
            "होइन": "hoina",
            "भयो": "bhayo",
            "गर्न": "garna",
            "मानिस": "manis",
            "विज्ञान": "wigyan",
            "पुनः": "punah",
            "माननीय": "mananiya",
            "स्वास्थ्य": "swasthya",
            "१२३।": "123.",
        }
        for dev, expected in cases.items():
            with self.subTest(dev=dev):
                self.assertEqual(transliterate_devanagari_to_roman(dev), expected)

    def test_stochastic_variants_and_reproducibility(self) -> None:
        sentence = "आज नेपालमा धेरै राम्रो काम भयो र मान्छे खुसी छ।"
        out1 = transliterate_devanagari_to_roman(sentence, rng=random.Random(123))
        out2 = transliterate_devanagari_to_roman(sentence, rng=random.Random(123))
        self.assertEqual(out1, out2)
        self.assertFalse(DEVANAGARI_RE.search(out1))

        # Across multiple seeds, realistic variants (xa, vayo, aa) should appear
        variants = {
            transliterate_devanagari_to_roman("छ भयो आज", rng=random.Random(s))
            for s in range(50)
        }
        joined = " ".join(variants)
        self.assertIn("xa", joined)
        self.assertIn("vayo", joined)
        self.assertIn("aaja", joined)


class TestTrainOnlyAugmentationAndPairs(unittest.TestCase):
    def test_synthetic_mask_excludes_romanized_pair_and_dirty_rows(self) -> None:
        df = pd.DataFrame(
            [
                {"id": "nepsee_1", "group_id": "g1", "text": "नेपाल राम्रो छ", "sentiment": "positive", "script": "devanagari"},
                {"id": "nepsee_2", "group_id": "g2", "text": "   ", "sentiment": "neutral", "script": "devanagari"},
                {"id": "nepsee_3", "group_id": "g3", "text": "only english", "sentiment": "neutral", "script": "devanagari"},
                {"id": "romanized_1", "group_id": "merged_romanized_pair_1", "text": "नेपाल राम्रो छ", "sentiment": "positive", "script": "devanagari"},
                {"id": "romanized_1", "group_id": "merged_romanized_pair_1", "text": "nepal ramro chha", "sentiment": "positive", "script": "romanized"},
                {"id": "code_1", "group_id": "g4", "text": "ramro lagyo", "sentiment": "positive", "script": "romanized"},
            ]
        )
        mask = select_clean_nepsee_devanagari_mask(df)
        self.assertEqual(mask.tolist(), [True, False, False, False, False, False])

        aug = build_translit_augmented_train_df(df, seed=42, num_variants=2)
        self.assertEqual(len(aug), len(df) + 2)
        self.assertEqual(aug.iloc[-1]["id"], "nepsee_1__translit_1")
        self.assertEqual(aug.iloc[-1]["script"], "romanized")
        self.assertFalse(DEVANAGARI_RE.search(aug.iloc[-1]["text"]))

        records = build_consistency_training_records(df, seed=42)
        self.assertEqual([r["has_pair"] for r in records], [True, False, False, False, False, False])
        self.assertTrue(len(records[0]["pair_text"]) > 0)
        self.assertFalse(DEVANAGARI_RE.search(records[0]["pair_text"]))
        for r in records[1:]:
            self.assertEqual(r["pair_text"], "")

        # Non-unique DataFrame index must not crash build_consistency_training_records
        dup_idx_df = pd.DataFrame(
            [
                {"id": "nepsee_1", "group_id": "g1", "text": "नेपाल", "sentiment": "positive", "script": "devanagari"},
                {"id": "code_1", "group_id": "g2", "text": "ramro", "sentiment": "positive", "script": "romanized"},
            ],
            index=[0, 0],
        )
        dup_records = build_consistency_training_records(dup_idx_df, seed=42)
        self.assertEqual([r["has_pair"] for r in dup_records], [True, False])

    def test_real_splits_and_frozen_integrity(self) -> None:
        train_df, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT, verify_frozen=True)
        mask = select_clean_nepsee_devanagari_mask(train_df)
        self.assertEqual(int(mask.sum()), 2371)

        # Ensure romanized_* rows are never selected
        rom_rows = train_df["id"].astype(str).str.startswith("romanized_")
        self.assertEqual(int((mask & rom_rows).sum()), 0)

        aug = build_translit_augmented_train_df(train_df, seed=42, num_variants=1)
        self.assertEqual(len(aug), len(train_df) + 2371)
        aug_only = aug.iloc[len(train_df):]
        self.assertTrue((aug_only["script"] == "romanized").all())
        self.assertFalse(aug_only["text"].str.contains(DEVANAGARI_RE).any())

        records = build_consistency_training_records(train_df, seed=42)
        self.assertEqual(len(records), len(train_df))
        self.assertEqual(sum(1 for r in records if r["has_pair"]), 2371)
        self.assertEqual(sum(1 for r in records if not r["has_pair"]), len(train_df) - 2371)

        # Val, test, triplets unchanged
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)
        self.assertEqual(len(triplets_df), 204)

    def test_train_transformer_syntax_and_cli_functions(self) -> None:
        script_path = ROOT / "scripts" / "train_transformer.py"
        py_compile.compile(str(script_path), doraise=True)
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
        fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertTrue(
            {"parse_args", "resolve_out_key", "js_divergence_from_logits", "main"}.issubset(fn_names)
        )


if __name__ == "__main__":
    unittest.main()
