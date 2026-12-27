# -*- coding: utf-8 -*-
"""Unit/integration tests for Stage 2 real data and train-only augmentation."""
from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.cross_script_eval import sha256_file
from src.split_utils import NEAR_DUPLICATE_THRESHOLD, normalize_text
from src.stage2_data import (
    COMMON_ENGLISH_GUARD,
    EXTERNAL_COLUMNS,
    TRAIN_BUNDLE_COLUMNS,
    build_pair_table,
    build_spelling_augmented_stage2_df,
    build_spelling_lexicon,
    build_spelling_variant_map,
    build_stage2_train_bundles,
    build_translit_augmented_stage2_df,
    detect_script,
    filter_and_deduplicate_external,
    load_external_sources,
    load_reference_texts,
    romanized_spelling_variant,
    sanitize_external_text,
    validate_stage2_artifacts,
)
from src.transliteration import DEVANAGARI_RE

ROOT = Path(__file__).resolve().parents[1]
FROZEN_SHA = "90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8"
PROCESSED = ROOT / "data/stage2/processed"


def _write_min_raw(raw_dir: Path) -> None:
    (raw_dir / "nepemo").mkdir(parents=True, exist_ok=True)
    (raw_dir / "kaggle").mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "post_id": "p1",
                "title": "This is English only",
                "selftext": "Nothing Nepali here",
                "Language": "English",
                "Sentiment": 0,
            },
            {
                "post_id": "p2",
                "title": "Ekdam ramro cha",
                "selftext": "Manxe haru khushi chha",
                "Language": "Nepali",
                "Sentiment": 1,
            },
            {
                "post_id": "p3",
                "title": "यो नेपाली पोस्ट हो",
                "selftext": "गम्भीर कुरा",
                "Language": "Nepali",
                "Sentiment": 2,
            },
        ]
    ).to_csv(raw_dir / "nepemo" / "labeled_dataset.csv", index=False)

    pd.DataFrame(
        [
            {"comment": "nepal ramro chha", "sentiment": "positive"},
            {"comment": "border issue thik chhaina", "sentiment": "negative"},
        ]
    ).to_csv(raw_dir / "unicorn_comments_manual_review.csv", index=False)
    pd.DataFrame(
        [
            {"comment": "nepal ramro chha", "sentiment": "positive"},
            {"comment": "yo comment silver ho", "sentiment": "neutral"},
        ]
    ).to_csv(raw_dir / "unicorn_nepal_comments_labelled.csv", index=False)

    pd.DataFrame(
        [
            {"review_content": "This product is good", "sentiment": "Positive"},
            {"review_content": "ekdam ramro lagyo", "sentiment": "Positive"},
            {"review_content": "ramro chha tara delivery slow", "sentiment": "Negative"},
        ]
    ).to_csv(raw_dir / "kaggle" / "augmented_sentiment_data.csv", index=False)


def _train_bundle_row(
    row_id: str,
    text: str,
    sentiment: str,
    script: str,
    group_id: str | None = None,
) -> dict[str, object]:
    return {
        "id": row_id,
        "group_id": group_id or row_id,
        "text": text,
        "sentiment": sentiment,
        "script": script,
        "source": "original_train",
        "source_group": "original_train",
        "source_id": row_id,
        "label_quality": "original",
        "default_include": True,
        "original_language": "",
        "original_script": script,
        "is_augmented": False,
        "aug_type": "original",
        "base_id": row_id,
        "parent_id": row_id,
        "variant_index": 0,
        "seed": -1,
    }


class TestStage2Helpers(unittest.TestCase):
    def test_sanitize_and_script_detection(self) -> None:
        raw = (
            "Check https://example.com/a?b=1 and www.example.org @someuser "
            "u/reddit_name mail@example.com call 9843557301 **राम्रो**\\nछ"
        )
        clean = sanitize_external_text(raw)
        self.assertNotIn("http", clean)
        self.assertNotIn("www.", clean)
        self.assertNotIn("@someuser", clean)
        self.assertNotIn("u/reddit_name", clean)
        self.assertNotIn("mail@example.com", clean)
        self.assertNotIn("9843557301", clean)
        self.assertNotIn("\\n", clean)
        self.assertIn("राम्रो", clean)
        self.assertIn("छ", clean)
        # Short numbers/years are preserved; only long digit runs are stripped.
        self.assertIn("2081", sanitize_external_text("year 2081"))
        self.assertEqual(sanitize_external_text(None), "")
        self.assertEqual(sanitize_external_text(float("nan")), "")

        self.assertEqual(detect_script("नेपाल राम्रो छ"), "devanagari")
        self.assertEqual(detect_script("nepal ramro chha"), "romanized")
        self.assertEqual(detect_script("nepal नेपाल"), "code_mixed")
        self.assertEqual(detect_script("123 🎉"), "other")

    def test_load_external_sources_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            _write_min_raw(raw_dir)
            df = load_external_sources(raw_dir)
            required = set(EXTERNAL_COLUMNS) - {"id", "group_id"}
            self.assertTrue(required.issubset(df.columns))
            self.assertTrue(df["sentiment"].isin(["negative", "neutral", "positive"]).all())
            self.assertTrue(df["script"].isin(["devanagari", "romanized", "code_mixed"]).all())

            counts = df["source"].value_counts().to_dict()
            self.assertEqual(counts["nepemo"], 2)  # English row filtered out
            self.assertEqual(counts["unicorn_gold"], 2)
            self.assertEqual(counts["unicorn_silver"], 2)
            self.assertEqual(counts["kaggle_erabhash"], 2)  # English-only row filtered out

            nepemo = df[df["source"] == "nepemo"]
            self.assertEqual(nepemo.set_index("source_id")["sentiment"].to_dict()["post_p2"], "positive")
            self.assertEqual(nepemo.set_index("source_id")["sentiment"].to_dict()["post_p3"], "negative")
            self.assertEqual(
                nepemo.set_index("source_id")["original_language"].to_dict()["post_p2"], "Nepali"
            )
            self.assertTrue((nepemo["source_group"] == "nepemo").all())
            self.assertTrue(nepemo["original_script"].isin(["romanized", "devanagari", "code_mixed"]).all())

            gold = df[df["source"] == "unicorn_gold"]
            silver = df[df["source"] == "unicorn_silver"]
            self.assertTrue(gold["default_include"].all())
            self.assertFalse(silver["default_include"].any())
            self.assertTrue((gold["source_group"] == "unicorn").all())
            self.assertTrue((silver["source_group"] == "unicorn").all())

    def test_filter_dedup_conflicts_and_leakage(self) -> None:
        eval_sentences = [
            "Nepal border issue is very important for all citizens",
            "The weather in Kathmandu is pleasant today",
        ]
        external = pd.DataFrame(
            [
                # Same-source conflicting labels: both dropped.
                {"source": "unicorn_gold", "source_id": "a1", "text": "ramro chha", "sentiment": "positive", "script": "romanized", "source_group": "unicorn", "label_quality": "manual", "default_include": True, "original_language": "", "original_script": "romanized"},
                {"source": "unicorn_gold", "source_id": "a2", "text": "ramro chha", "sentiment": "negative", "script": "romanized", "source_group": "unicorn", "label_quality": "manual", "default_include": True, "original_language": "", "original_script": "romanized"},
                # Gold/silver duplicate: gold kept, silver dropped.
                {"source": "unicorn_gold", "source_id": "g1", "text": "yo ramro chha", "sentiment": "positive", "script": "romanized", "source_group": "unicorn", "label_quality": "manual", "default_include": True, "original_language": "", "original_script": "romanized"},
                {"source": "unicorn_silver", "source_id": "s1", "text": "Yo ramro chha!", "sentiment": "positive", "script": "romanized", "source_group": "unicorn", "label_quality": "silver_auto", "default_include": False, "original_language": "", "original_script": "romanized"},
                # Exact eval overlap.
                {"source": "nepemo", "source_id": "e1", "text": eval_sentences[0], "sentiment": "neutral", "script": "romanized", "source_group": "nepemo", "label_quality": "manual", "default_include": True, "original_language": "Nepali", "original_script": "romanized"},
                # Near-duplicate eval overlap (different normalized text).
                {"source": "nepemo", "source_id": "n1", "text": "The weather in Kathmandu is very pleasant today", "sentiment": "positive", "script": "romanized", "source_group": "nepemo", "label_quality": "manual", "default_include": True, "original_language": "Nepali", "original_script": "romanized"},
                # Valid row.
                {"source": "nepemo", "source_id": "ok1", "text": "mero desh mero gaurav", "sentiment": "positive", "script": "romanized", "source_group": "nepemo", "label_quality": "manual", "default_include": True, "original_language": "Nepali", "original_script": "romanized"},
            ]
        )
        external["_priority"] = external["source"].map(
            {"nepemo": 0, "unicorn_gold": 1, "unicorn_silver": 2, "kaggle_erabhash": 3}
        )
        external["_row_order"] = range(len(external))

        kept, exclusions, stats = filter_and_deduplicate_external(
            external, eval_sentences, near_threshold=NEAR_DUPLICATE_THRESHOLD
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(
            set(kept["id"]),
            {"ext_unicorn_gold_g1", "ext_nepemo_ok1"},
        )
        self.assertTrue((kept["id"] == kept["group_id"]).all())
        self.assertTrue(
            (kept["max_eval_cosine"].astype(float) < NEAR_DUPLICATE_THRESHOLD).all()
        )

        reasons = exclusions["reason"].value_counts().to_dict()
        self.assertEqual(reasons["conflicting_labels_same_source_priority"], 2)
        self.assertEqual(reasons["duplicate_normalized_text_of_unicorn_gold"], 1)
        self.assertEqual(reasons["exact_overlap_eval_or_controlled"], 1)
        self.assertEqual(reasons["near_duplicate_eval_or_controlled"], 1)
        self.assertIn("excluded_rows_by_reason", stats)
        near_excluded = exclusions[
            exclusions["reason"] == "near_duplicate_eval_or_controlled"
        ]
        self.assertEqual(near_excluded["source_id"].tolist(), ["n1"])
        self.assertGreaterEqual(
            float(near_excluded["max_eval_cosine"].iloc[0]), NEAR_DUPLICATE_THRESHOLD
        )
        self.assertIn("source_group", kept.columns)
        self.assertIn("original_language", kept.columns)
        self.assertIn("original_script", kept.columns)

    def test_filter_excludes_near_duplicates_of_existing_train(self) -> None:
        train_sentences = ["The government announced a new education policy today"]
        external = pd.DataFrame(
            [
                {
                    "source": "nepemo",
                    "source_group": "nepemo",
                    "source_id": "t_near",
                    "text": "The government announced a very new education policy today",
                    "sentiment": "neutral",
                    "script": "romanized",
                    "label_quality": "manual",
                    "default_include": True,
                    "original_language": "Nepali",
                    "original_script": "romanized",
                },
                {
                    "source": "nepemo",
                    "source_group": "nepemo",
                    "source_id": "t_ok",
                    "text": "mero gaun ko maya",
                    "sentiment": "positive",
                    "script": "romanized",
                    "label_quality": "manual",
                    "default_include": True,
                    "original_language": "Nepali",
                    "original_script": "romanized",
                },
            ]
        )
        external["_priority"] = external["source"].map(
            {"nepemo": 0, "unicorn_gold": 1, "unicorn_silver": 2, "kaggle_erabhash": 3}
        )
        external["_row_order"] = range(len(external))
        kept, exclusions, stats = filter_and_deduplicate_external(
            external,
            eval_reference_texts=["unrelated eval sentence for this test"],
            train_reference_texts=train_sentences,
            near_threshold=NEAR_DUPLICATE_THRESHOLD,
        )
        self.assertEqual(kept["source_id"].tolist(), ["t_ok"])
        near_exc = exclusions[exclusions["source_id"] == "t_near"]
        self.assertEqual(near_exc["reason"].tolist(), ["near_duplicate_existing_train"])
        self.assertGreaterEqual(
            float(near_exc["max_train_cosine"].iloc[0]), NEAR_DUPLICATE_THRESHOLD
        )
        self.assertGreaterEqual(float(stats["near_duplicate_max_train_cosine"]), 0.0)
        self.assertLess(
            float(kept["max_train_cosine"].iloc[0]), NEAR_DUPLICATE_THRESHOLD
        )

    def test_spelling_variant_map_and_guard(self) -> None:
        canonical, accepted = build_spelling_lexicon(["नेपाल राम्रो छ र मान्छे खुसी छ"])
        self.assertIn("ramro", canonical)
        self.assertIn("chha", canonical)
        self.assertIn("xa", accepted)  # stochastic transliteration variant
        self.assertNotIn("good", accepted)
        self.assertNotIn("video", accepted)

        variant_map, stats = build_spelling_variant_map(["नेपाल राम्रो छ र मान्छे खुसी छ"])
        self.assertIn("xa", variant_map)
        self.assertTrue(set(variant_map["xa"]).issubset({"cha", "chha"}))
        self.assertGreater(stats["tokens_with_variants"], 0)
        self.assertTrue(set(variant_map).isdisjoint(COMMON_ENGLISH_GUARD))

    def test_romanized_spelling_variant_deterministic_and_english_safe(self) -> None:
        variant_map = {"xa": ["cha", "chha"], "ramro": ["ramroo"]}
        text = "This video is good ramro xa"
        import random

        out1, changes1 = romanized_spelling_variant(
            text, random.Random(7), variant_map, token_prob=1.0
        )
        out2, changes2 = romanized_spelling_variant(
            text, random.Random(7), variant_map, token_prob=1.0
        )
        self.assertEqual(out1, out2)
        self.assertEqual(changes1, changes2)
        self.assertIn("This video is good", out1)
        self.assertIn("ramroo", out1)
        self.assertTrue("cha" in out1 or "chha" in out1)
        self.assertGreaterEqual(changes1, 2)


def _sample_train_real() -> pd.DataFrame:
    rows = [
        _train_bundle_row("d1", "नेपाल राम्रो छ", "positive", "devanagari", "g1"),
        _train_bundle_row("r1", "nepal ramro chha", "positive", "romanized", "g1"),
        _train_bundle_row("d2", "यो राम्रो छैन", "negative", "devanagari", "g2"),
        _train_bundle_row("r2", "yo ramro xaina", "negative", "romanized", "g2"),
        _train_bundle_row("c1", "video ramro xa", "positive", "romanized", "g3"),
        _train_bundle_row("d3", "गम्भीर कुरा हो", "neutral", "devanagari", "g4"),
    ]
    return pd.DataFrame(rows).reindex(columns=TRAIN_BUNDLE_COLUMNS)


class TestStage2Augmentation(unittest.TestCase):
    def test_translit_augmentation_covers_all_devanagari_rows(self) -> None:
        real = _sample_train_real()
        out1 = build_translit_augmented_stage2_df(real, seed=42, num_variants=2)
        out2 = build_translit_augmented_stage2_df(real, seed=42, num_variants=2)
        self.assertEqual(len(out1), 3 * 2)
        self.assertListEqual(out1["text"].tolist(), out2["text"].tolist())
        self.assertTrue((out1["script"] == "romanized").all())
        self.assertFalse(out1["text"].str.contains(DEVANAGARI_RE).any())
        self.assertTrue(out1["is_augmented"].all())
        self.assertTrue((out1["aug_type"] == "translit_stochastic").all())
        self.assertTrue(out1["id"].is_unique)

        base_labels = real.set_index("id")["sentiment"].to_dict()
        for row in out1.itertuples(index=False):
            self.assertEqual(row.sentiment, base_labels[row.base_id])
            self.assertEqual(str(row.parent_id), str(row.base_id))
            self.assertEqual(int(row.seed), 42 + int(row.variant_index))
            self.assertTrue(str(row.id).startswith(str(row.base_id) + "__translit_"))

    def test_spelling_augmentation_labels_provenance_and_determinism(self) -> None:
        real = _sample_train_real()
        out1, stats1 = build_spelling_augmented_stage2_df(
            real, seed=42, token_prob=1.0, num_variants=1
        )
        out2, stats2 = build_spelling_augmented_stage2_df(
            real, seed=42, token_prob=1.0, num_variants=1
        )
        self.assertEqual(stats1, stats2)
        self.assertEqual(out1["text"].tolist(), out2["text"].tolist())
        self.assertGreater(stats1["changed_rows"], 0)
        self.assertTrue(out1["id"].is_unique)
        self.assertTrue(out1["is_augmented"].all())
        self.assertTrue((out1["aug_type"] == "spelling_variant").all())

        base_by_id = real.set_index("id")
        for row in out1.itertuples(index=False):
            self.assertIn(row.base_id, base_by_id.index)
            base = base_by_id.loc[row.base_id]
            self.assertEqual(row.sentiment, base["sentiment"])
            self.assertEqual(row.script, base["script"])
            self.assertNotEqual(row.text, base["text"])
            self.assertEqual(row.id, f"{row.base_id}__spell_0")
            self.assertEqual(str(row.parent_id), str(row.base_id))
            self.assertEqual(int(row.seed), 42)
        # English tokens inside code-mixed/romanized rows are untouched.
        for _, row in out1.iterrows():
            base_text = base_by_id.loc[row["base_id"], "text"]
            for token in ("video", "good"):
                if token in base_text:
                    self.assertIn(token, row["text"])

    def test_pair_table_real_and_synthetic(self) -> None:
        real = _sample_train_real()
        # Add a conflicting group whose romanized label disagrees.
        conflict_dev = _train_bundle_row("d4", "अर्को वाक्य हो", "positive", "devanagari", "g5")
        conflict_rom = _train_bundle_row("r4", "arko vakya ho", "negative", "romanized", "g5")
        real = pd.concat([real, pd.DataFrame([conflict_dev, conflict_rom])], ignore_index=True)
        pairs, stats = build_pair_table(real, seed=42)
        self.assertEqual(stats["real_pairs"], 2)
        self.assertEqual(stats["synthetic_pairs"], 2)  # d3 and conflicting d4
        self.assertEqual(stats["conflicting_pair_groups_skipped"], 1)
        self.assertEqual(len(pairs), 4)
        self.assertTrue(pairs["pair_id"].is_unique)
        self.assertTrue(pairs["sentiment"].isin(["negative", "neutral", "positive"]).all())
        real_pairs = pairs[pairs["pair_type"] == "real_pair"]
        self.assertTrue((real_pairs["group_id"].isin(["g1", "g2"])).all())
        self.assertFalse(pairs["pair_text"].str.contains(DEVANAGARI_RE).any())

    def test_stage2_train_bundles_isolated_from_eval(self) -> None:
        real = _sample_train_real()
        # Synthetic "external" table with 1 row; function expects metadata columns.
        ext = pd.DataFrame(
            [
                {
                    "id": "ext_nepemo_post_p2",
                    "group_id": "ext_nepemo_post_p2",
                    "text": "ekdam ramro cha",
                    "sentiment": "positive",
                    "script": "romanized",
                    "source": "nepemo",
                    "source_group": "nepemo",
                    "source_id": "post_p2",
                    "label_quality": "manual",
                    "default_include": True,
                    "original_language": "Nepali",
                    "original_script": "romanized",
                }
            ]
        )
        # Adapt to the baseline train schema expected by attach_train_metadata.
        baseline = real[["id", "group_id", "text", "sentiment", "script"]].iloc[:6].copy()
        train_real, augmented, stats = build_stage2_train_bundles(
            baseline,
            ext,
            seed=42,
            num_translit_variants=1,
            spelling_num_variants=1,
        )
        self.assertEqual(len(train_real), len(baseline) + 1)
        self.assertEqual(stats["external_real_rows"], 1)
        self.assertEqual(augmented["id"].nunique(), len(augmented))
        self.assertEqual(int((train_real["source"] == "nepemo").sum()), 1)
        self.assertTrue((train_real["parent_id"].astype(str) == train_real["id"].astype(str)).all())
        self.assertTrue((train_real["seed"].astype(int) == -1).all())
        # Re-augmentation must preserve labels of all parents.
        self.assertTrue(
            (
                augmented.loc[augmented["is_augmented"]]
                .merge(
                    train_real[["id", "sentiment"]].rename(
                        columns={"id": "base_id", "sentiment": "base_sentiment"}
                    ),
                    on="base_id",
                )
                .eval("sentiment == base_sentiment")
                .all()
            )
        )


class TestStage2Artifacts(unittest.TestCase):
    def test_script_and_module_compile(self) -> None:
        py_compile.compile(str(ROOT / "scripts" / "build_stage2_dataset.py"), doraise=True)
        py_compile.compile(str(ROOT / "src" / "stage2_data.py"), doraise=True)

    def test_frozen_and_splits_unchanged(self) -> None:
        frozen = json.loads((ROOT / "data/controlled/FROZEN.json").read_text(encoding="utf-8"))
        self.assertEqual(frozen["sha256"], FROZEN_SHA)
        self.assertEqual(
            sha256_file(ROOT / "data/controlled/cross_script_triplets_final.csv"),
            FROZEN_SHA,
        )

    def test_processed_artifacts_if_present(self) -> None:
        required = [
            PROCESSED / "external_real_train.csv",
            PROCESSED / "external_exclusions.csv",
            PROCESSED / "stage2_source_summary.csv",
            PROCESSED / "train_stage2_real.csv",
            PROCESSED / "train_stage2_augmented.csv",
            PROCESSED / "train_stage2_pairs.csv",
            PROCESSED / "stage2_summary.json",
        ]
        if not all(p.exists() for p in required):
            self.skipTest("Stage 2 processed artifacts not built yet")

        external = pd.read_csv(required[0])
        train_real = pd.read_csv(required[3])
        train_aug = pd.read_csv(required[4])
        pairs = pd.read_csv(required[5])
        summary = json.loads(required[6].read_text(encoding="utf-8"))
        source_summary = pd.read_csv(required[2])
        eval_refs, _ = load_reference_texts(ROOT)

        self.assertTrue(all(summary["integrity_checks"].values()))
        self.assertEqual(summary["frozen_triplets"]["sha256"], FROZEN_SHA)
        checks = validate_stage2_artifacts(
            ROOT, external, train_real, train_aug, pairs, eval_refs
        )
        self.assertTrue(all(checks.values()), checks)

        eval_norm = {normalize_text(t) for t in eval_refs}
        self.assertFalse(train_real["text"].map(normalize_text).isin(eval_norm).any())
        self.assertFalse(train_aug["text"].map(normalize_text).isin(eval_norm).any())
        # Default bundle includes original train + NepEMO + Unicorn gold only.
        self.assertEqual(
            set(train_real["source"].unique()),
            {"original_train", "nepemo", "unicorn_gold"},
        )
        # Original train rows are preserved unchanged.
        orig_train = pd.read_csv(ROOT / "data/splits/train.csv")
        base = train_real[train_real["source"] == "original_train"]
        self.assertEqual(len(base), len(orig_train))
        self.assertEqual(set(base["id"].astype(str)), set(orig_train["id"].astype(str)))
        self.assertEqual(len(train_aug), int(summary["augmentation"]["augmented_total_rows"]))

        for col in ("id", "group_id", "text", "sentiment", "script", "source", "source_group",
                    "source_id", "label_quality", "default_include", "original_language",
                    "original_script"):
            self.assertIn(col, external.columns)
        for col in ("aug_type", "base_id", "parent_id", "seed"):
            self.assertIn(col, train_aug.columns)
        self.assertTrue(
            (external["max_train_cosine"].astype(float) < NEAR_DUPLICATE_THRESHOLD).all()
        )
        self.assertTrue(
            (train_aug.loc[train_aug["is_augmented"], "seed"].astype(int) >= 0).all()
        )
        self.assertTrue(
            (train_aug.loc[~train_aug["is_augmented"], "seed"].astype(int) == -1).all()
        )
        self.assertEqual(
            set(source_summary["source"]),
            {"nepemo", "unicorn_gold", "unicorn_silver", "kaggle_erabhash"},
        )
        self.assertEqual(int(source_summary["kept_rows"].sum()), len(external))


if __name__ == "__main__":
    unittest.main()
