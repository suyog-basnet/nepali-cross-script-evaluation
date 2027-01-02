# -*- coding: utf-8 -*-
"""Unit/integration tests for Stage 5 independent evaluation-set helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.cross_script_eval import sha256_file
from src.stage5_eval import (
    DRAFTING_COLUMNS,
    LONG_COLUMNS,
    REVIEW_COLUMNS,
    apply_stage5_machine_drafts,
    assign_stage5_reviewers,
    build_stage5_candidate_pool,
    build_stage5_drafting_sheet,
    build_stage5_long_triplets,
    build_stage5_review_sheets,
    drafting_sheet_to_long,
    select_stage5_candidates,
    stage5_leakage_report,
    validate_stage5_draft_sheet,
    validate_stage5_long_triplets,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_SHA = "90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8"


def _pool_row(
    gid: str,
    sentiment: str,
    *,
    dev: str = "",
    rom: str = "",
) -> dict[str, object]:
    scripts = []
    if dev:
        scripts.append("devanagari")
    if rom:
        scripts.append("romanized")
    return {
        "group_id": gid,
        "sentiment": sentiment,
        "source_script_composition": "+".join(sorted(scripts)),
        "source_row_ids": gid,
        "source_texts": f"{gid}|{'devanagari' if dev else 'romanized'}|{dev or rom}",
        "source_devanagari": dev,
        "source_romanized": rom,
        "max_reference_cosine": 0.1,
    }


def _valid_approved_row(gid: str = "g1") -> dict[str, object]:
    row = {
        "group_id": gid,
        "round": "1",
        "reviewer": "Reviewer 1",
        "gold_sentiment": "positive",
        "devanagari": "नेपाल राम्रो छ",
        "romanized": "nepal ramro chha",
        "code_mixed": "Nepal is ramro chha",
        "source_sentiment": "positive",
        "source_script_composition": "devanagari",
        "source_row_ids": gid,
        "source_texts": gid,
        "source_devanagari": "नेपाल राम्रो छ",
        "source_romanized": "",
        "auto_draft_fields": "romanized",
        "draft_notes": "",
        "status": "approved",
        "issue_tags": "",
        "reason": "",
        "revised_devanagari": "",
        "revised_romanized": "",
        "revised_code_mixed": "",
        "confirmed_by": "Reviewer 1",
    }
    for check in [
        "meaning_ok",
        "polarity_ok",
        "context_ok",
        "intensity_ok",
        "label_ok",
    ]:
        row[check] = "y"
    return row


def _write_minimal_reference_data(root: Path) -> None:
    (root / "data/controlled").mkdir(parents=True)
    (root / "data/splits").mkdir(parents=True)
    (root / "data/stage2/processed").mkdir(parents=True)

    source = pd.DataFrame(
        [
            {"id": "s1", "group_id": "g1", "text": "ramro chha", "sentiment": "positive", "script": "romanized"},
            {"id": "s2", "group_id": "g2", "text": "नेपाल राम्रो छैन", "sentiment": "negative", "script": "devanagari"},
            {"id": "s3d", "group_id": "g3", "text": "सामान्य समाचार", "sentiment": "neutral", "script": "devanagari"},
            {"id": "s3r", "group_id": "g3", "text": "samanya samachar", "sentiment": "neutral", "script": "romanized"},
            {"id": "s4", "group_id": "g4", "text": "frozen group", "sentiment": "positive", "script": "romanized"},
            {"id": "s5d", "group_id": "g5", "text": "यो दोहोरो समूह हो", "sentiment": "neutral", "script": "devanagari"},
            {"id": "s5d2", "group_id": "g5", "text": "यो दोहोरो समूह हो", "sentiment": "neutral", "script": "devanagari"},
        ]
    )
    source.to_csv(root / "data/controlled/cross_script_source.csv", index=False)

    frozen = pd.DataFrame(
        [
            {"group_id": "g4", "text": "frozen group", "script": "romanized", "sentiment": "positive"},
            {"group_id": "g4", "text": "फ्रोजन समूह", "script": "devanagari", "sentiment": "positive"},
            {"group_id": "g4", "text": "frozen group code", "script": "code_mixed", "sentiment": "positive"},
        ]
    )
    frozen.to_csv(root / "data/controlled/cross_script_triplets_final.csv", index=False)
    (root / "data/controlled/FROZEN.json").write_text(
        json.dumps(
            {
                "file": "data/controlled/cross_script_triplets_final.csv",
                "sha256": sha256_file(root / "data/controlled/cross_script_triplets_final.csv"),
            }
        ),
        encoding="utf-8",
    )

    empty = pd.DataFrame(
        columns=["id", "group_id", "text", "sentiment", "script"]
    )
    empty.to_csv(root / "data/splits/train.csv", index=False)
    empty.to_csv(root / "data/splits/validation.csv", index=False)
    empty.to_csv(root / "data/splits/test.csv", index=False)
    empty.to_csv(root / "data/stage2/processed/external_real_train.csv", index=False)


class TestStage5CandidatePool(unittest.TestCase):
    def test_pool_filters_frozen_splits_duplicates_and_near_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_reference_data(root)
            pool, stats = build_stage5_candidate_pool(root)
            self.assertEqual(set(pool["group_id"]), {"g1", "g2", "g3"})
            self.assertEqual(stats["source_groups"], 5)
            self.assertEqual(stats["frozen_groups"], 1)
            self.assertEqual(stats["multi_row_script_groups"], 1)
            self.assertEqual(stats["eligible_groups"], 3)
            self.assertEqual(stats["eligible_by_label"], {"positive": 1, "negative": 1, "neutral": 1})
            self.assertTrue((pool["max_reference_cosine"] < 0.85).all())

    def test_selection_is_deterministic_and_label_balanced(self) -> None:
        pool = pd.DataFrame(
            [
                _pool_row(f"n{i}", "negative", rom=f"negative sentence {i}") for i in range(5)
            ]
            + [
                _pool_row(f"u{i}", "neutral", rom=f"neutral sentence {i}") for i in range(5)
            ]
            + [
                _pool_row(f"p{i}", "positive", rom=f"positive sentence {i}") for i in range(5)
            ]
        )
        a = select_stage5_candidates(pool, n_per_label=3, seed=7)
        b = select_stage5_candidates(pool, n_per_label=3, seed=7)
        self.assertEqual(a["group_id"].tolist(), b["group_id"].tolist())
        self.assertEqual(a["sentiment"].value_counts().to_dict(), {"negative": 3, "neutral": 3, "positive": 3})
        self.assertEqual(len(a), len(a.drop_duplicates("group_id")))
        with self.assertRaises(ValueError):
            select_stage5_candidates(pool, n_per_label=0)

    def test_drafting_sheet_prefills_source_and_flags_auto_translit(self) -> None:
        selected = pd.DataFrame(
            [
                _pool_row("dev", "positive", dev="नेपाल राम्रो छ"),
                _pool_row("rom", "negative", rom="nepal ramro chhaina"),
                _pool_row("pair", "neutral", dev="सामान्य समाचार", rom="samanya samachar"),
            ]
        )
        draft = build_stage5_drafting_sheet(selected).set_index("group_id")
        self.assertEqual(draft.loc["dev", "devanagari"], "नेपाल राम्रो छ")
        self.assertTrue(draft.loc["dev", "romanized"])
        self.assertEqual(draft.loc["dev", "code_mixed"], "")
        self.assertEqual(draft.loc["dev", "auto_draft_fields"], "romanized")
        self.assertEqual(draft.loc["rom", "devanagari"], "")
        self.assertEqual(draft.loc["rom", "romanized"], "nepal ramro chhaina")
        self.assertEqual(draft.loc["pair", "romanized"], "samanya samachar")
        self.assertEqual(draft.loc["pair", "auto_draft_fields"], "")
        self.assertTrue((draft["status"] == "pending_human_draft").all())
        self.assertEqual(list(draft.reset_index().columns), list(DRAFTING_COLUMNS))


class TestStage5Validation(unittest.TestCase):
    def test_valid_approved_row_passes_and_errors_are_caught(self) -> None:
        valid = pd.DataFrame([_valid_approved_row()])
        self.assertEqual(validate_stage5_draft_sheet(valid, require_complete=True), [])

        missing_confirm = valid.copy()
        missing_confirm.loc[0, "confirmed_by"] = ""
        errors = validate_stage5_draft_sheet(missing_confirm, require_complete=True)
        self.assertTrue(any("confirmed_by" in e for e in errors))

        missing_check = valid.copy()
        missing_check.loc[0, "meaning_ok"] = "n"
        errors = validate_stage5_draft_sheet(missing_check, require_complete=True)
        self.assertTrue(any("checks not 'y'" in e for e in errors))

        latin_dev = valid.copy()
        latin_dev.loc[0, "devanagari"] = "नेपाल ramro छ"
        errors = validate_stage5_draft_sheet(latin_dev, require_complete=True)
        self.assertTrue(any("Latin" in e for e in errors))

        no_switch = valid.copy()
        no_switch.loc[0, "code_mixed"] = "nepal ramro chha"
        errors = validate_stage5_draft_sheet(no_switch, require_complete=True)
        self.assertTrue(any("code_mixed has no detected switch" in e for e in errors))

        rejected = valid.copy()
        rejected.loc[0, "status"] = "rejected"
        rejected.loc[0, "reason"] = ""
        rejected.loc[0, "issue_tags"] = ""
        errors = validate_stage5_draft_sheet(rejected, require_complete=True)
        self.assertTrue(any("needs a reason" in e for e in errors))
        self.assertTrue(any("issue tag" in e for e in errors))

    def test_existing_frozen_triplets_pass_stage5_validator(self) -> None:
        frozen = pd.read_csv(
            ROOT / "data/controlled/cross_script_triplets_final.csv",
            dtype=str,
            keep_default_na=False,
        )
        wide = frozen.pivot(index="group_id", columns="script", values="text")
        labels = frozen.drop_duplicates("group_id").set_index("group_id")["sentiment"]
        sheet = pd.DataFrame(
            {
                "group_id": wide.index,
                "gold_sentiment": labels.reindex(wide.index).values,
                "devanagari": wide["devanagari"].values,
                "romanized": wide["romanized"].values,
                "code_mixed": wide["code_mixed"].values,
                "auto_draft_fields": "",
                "status": "approved",
                "reviewer": "Existing reviewer",
                "confirmed_by": "Existing reviewer",
                "issue_tags": "",
                "reason": "",
                "meaning_ok": "y",
                "polarity_ok": "y",
                "context_ok": "y",
                "intensity_ok": "y",
                "label_ok": "y",
            }
        )
        self.assertEqual(validate_stage5_draft_sheet(sheet, require_complete=True), [])
        self.assertEqual(
            sha256_file(ROOT / "data/controlled/cross_script_triplets_final.csv"),
            FROZEN_SHA,
        )

    def test_apply_machine_drafts_preserves_source_and_flags_generated(self) -> None:
        draft = build_stage5_drafting_sheet(
            pd.DataFrame(
                [
                    _pool_row("rom", "negative", rom="nepal ramro chhaina"),
                    _pool_row("dev", "positive", dev="नेपाल राम्रो छ"),
                    _pool_row(
                        "pair",
                        "neutral",
                        dev="सामान्य समाचार",
                        rom="samanya samachar",
                    ),
                ]
            )
        )
        machine = pd.DataFrame(
            [
                {
                    "group_id": "rom",
                    "devanagari": "नेपाल राम्रो छैन",
                    "romanized": "nepal ramro chhaina",
                    "code_mixed": "Nepal ramro chhaina",
                },
                {
                    "group_id": "dev",
                    "devanagari": "नेपाल राम्रो छ",
                    "romanized": "nepal ramro chha",
                    "code_mixed": "Nepal ramro chha",
                },
                {
                    "group_id": "pair",
                    "devanagari": "सामान्य समाचार",
                    "romanized": "samanya samachar",
                    "code_mixed": "samanya news samachar",
                },
            ]
        )
        out, stats = apply_stage5_machine_drafts(draft, machine)
        by_id = out.set_index("group_id")
        self.assertEqual(by_id.loc["rom", "romanized"], "nepal ramro chhaina")
        self.assertEqual(by_id.loc["rom", "auto_draft_fields"], "code_mixed;devanagari")
        self.assertEqual(
            by_id.loc["dev", "auto_draft_fields"], "code_mixed;romanized"
        )
        self.assertEqual(by_id.loc["pair", "auto_draft_fields"], "code_mixed")
        self.assertEqual(stats["auto_draft_field_counts"]["code_mixed"], 3)
        self.assertTrue((out["status"] == "pending_human_draft").all())
        self.assertTrue((out["confirmed_by"] == "").all())

    def test_reviewer_assignment_is_balanced_and_reproducible(self) -> None:
        rows = []
        for label in ["negative", "neutral", "positive"]:
            for i in range(4):
                rows.append(_valid_approved_row(f"{label}_{i}"))
                rows[-1]["gold_sentiment"] = label
        df = pd.DataFrame(rows)
        a = assign_stage5_reviewers(df, n_reviewers=4, seed=11)
        b = assign_stage5_reviewers(df, n_reviewers=4, seed=11)
        self.assertEqual(a["group_id"].tolist(), b["group_id"].tolist())
        self.assertEqual(a["reviewer"].value_counts().to_dict(), {f"Reviewer {i}": 3 for i in range(1, 5)})
        for reviewer, group in a.groupby("reviewer"):
            self.assertEqual(group["gold_sentiment"].value_counts().to_dict(), {"negative": 1, "neutral": 1, "positive": 1})

        draft = build_stage5_drafting_sheet(
            pd.DataFrame([_pool_row(f"g{i}", "positive", dev="नेपाल राम्रो छ") for i in range(4)])
        )
        review = build_stage5_review_sheets(draft, n_reviewers=2, seed=42)
        self.assertEqual(set(review.columns), set(REVIEW_COLUMNS))
        self.assertTrue((review["status"] == "pending_human_draft").all())
        self.assertTrue((review["confirmed_by"] == "").all())

    def test_long_triplets_and_leakage_report(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "group_id": "synthetic_stage5_group",
                    "gold_sentiment": "positive",
                    "devanagari": "कृत्रिम वाक्य परीक्षण",
                    "romanized": "kritrim vakya parikshan",
                    "code_mixed": "kritrim sentence for test",
                }
            ]
        )
        long = build_stage5_long_triplets(df)
        self.assertEqual(list(long.columns), LONG_COLUMNS)
        self.assertEqual(len(long), 3)
        self.assertEqual(validate_stage5_long_triplets(long), [])

        bad = long.copy()
        bad.loc[0, "text"] = bad.loc[1, "text"]
        self.assertTrue(validate_stage5_long_triplets(bad))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_reference_data(root)
            rep = stage5_leakage_report(long, root)
            self.assertTrue(rep["clean"])
            self.assertEqual(rep["counts"], {"group_overlap": 0, "exact_text_overlap": 0, "near_duplicates": 0})

            overlap = long.copy()
            overlap.loc[0, "text"] = "frozen group"
            overlap.loc[0, "script"] = "romanized"
            rep = stage5_leakage_report(overlap, root)
            self.assertFalse(rep["clean"])
            self.assertGreater(rep["counts"]["exact_text_overlap"], 0)

        wide = pd.DataFrame([_valid_approved_row()])
        self.assertEqual(len(drafting_sheet_to_long(wide)), 3)


class TestStage5ReviewScript(unittest.TestCase):
    def test_status_revisions_and_finalize_flow_in_temp_dir(self) -> None:
        from scripts import stage5_review

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Use repository data for leak references, but temp Stage 5 paths.
            stage5 = root / "data/stage5"
            drafts = stage5 / "drafts"
            review = stage5 / "review"
            sheets = review / "sheets"
            sheets.mkdir(parents=True)
            draft_sheet = drafts / "drafting_sheet.csv"
            finalized = stage5 / "stage5_triplets_final.csv"
            frozen = stage5 / "FROZEN.json"
            summary = stage5 / "stage5_summary.json"
            status = stage5 / "STATUS.json"

            draft_rows = []
            for gid, label, dev, rom, cm in [
                ("g1", "positive", "कृत्रिम सकारात्मक वाक्य", "kritrim sakaratmak vakya", "kritrim positive sentence"),
                ("g2", "negative", "कृत्रिम नकारात्मक वाक्य", "kritrim nakaratmak vakya", "kritrim negative sentence"),
            ]:
                row = _valid_approved_row(gid)
                row.update(
                    gold_sentiment=label,
                    devanagari=dev,
                    romanized=rom,
                    code_mixed=cm,
                    source_sentiment=label,
                    status="pending_human_draft",
                    confirmed_by="",
                    reviewer="Reviewer 1",
                )
                draft_rows.append(row)
            draft = pd.DataFrame(draft_rows)
            draft["gold_sentiment"] = draft["gold_sentiment"]
            for col in DRAFTING_COLUMNS:
                if col not in draft.columns:
                    draft[col] = ""
            draft_sheet.parent.mkdir(parents=True)
            draft[DRAFTING_COLUMNS].to_csv(draft_sheet, index=False)

            review_rows = draft.copy()
            review_rows["round"] = "1"
            for col in REVIEW_COLUMNS:
                if col not in review_rows.columns:
                    review_rows[col] = ""
            review_rows["status"] = "needs_revision"
            review_rows["issue_tags"] = "UNNATURAL"
            review_rows["reason"] = "needs polish"
            review_rows["revised_devanagari"] = draft["devanagari"]
            review_rows["revised_romanized"] = draft["romanized"]
            review_rows["revised_code_mixed"] = draft["code_mixed"]
            review_rows[["meaning_ok", "polarity_ok", "context_ok", "intensity_ok", "label_ok"]] = "n"
            review_rows["confirmed_by"] = ""
            review_rows[REVIEW_COLUMNS].to_csv(sheets / "review_round1_reviewer1.csv", index=False)

            patches = {
                "STAGE5": stage5,
                "DRAFTS": drafts,
                "REVIEW": review,
                "SHEETS": sheets,
                "CANDIDATE_POOL": stage5 / "candidate_pool.csv",
                "CANDIDATE_SUMMARY": stage5 / "candidate_summary.json",
                "STATUS_FILE": status,
                "DRAFT_SHEET": draft_sheet,
                "FINAL": finalized,
                "FROZEN": frozen,
                "SUMMARY": summary,
            }
            with mock.patch.multiple(stage5_review, **patches):
                self.assertEqual(stage5_review.cmd_status(mock.Mock()), 0)
                self.assertEqual(stage5_review.cmd_revisions(mock.Mock(force=False)), 0)
                round2 = sheets / "review_round2.csv"
                self.assertTrue(round2.exists())
                r2 = pd.read_csv(round2, dtype=str, keep_default_na=False)
                self.assertEqual(set(r2["round"]), {"2"})
                self.assertNotIn("Reviewer 1", set(r2["reviewer"]))

                # Round 2: another reviewer approves both rows.
                approved = r2.copy()
                approved["reviewer"] = "Reviewer 2"
                approved["status"] = "approved"
                approved["confirmed_by"] = "Reviewer 2"
                for check in ["meaning_ok", "polarity_ok", "context_ok", "intensity_ok", "label_ok"]:
                    approved[check] = "y"
                approved["issue_tags"] = ""
                approved["reason"] = ""
                approved[REVIEW_COLUMNS].to_csv(sheets / "review_round2.csv", index=False)

                self.assertEqual(stage5_review.cmd_finalize(mock.Mock()), 0)
                self.assertTrue(finalized.exists())
                self.assertTrue(frozen.exists())
                frozen_data = json.loads(frozen.read_text(encoding="utf-8"))
                self.assertTrue(frozen_data["human_verified"])
                self.assertEqual(frozen_data["groups"], 2)
                self.assertEqual(frozen_data["sentences"], 6)
                self.assertEqual(
                    sha256_file(finalized), frozen_data["sha256"]
                )
                summary_data = json.loads(summary.read_text(encoding="utf-8"))
                self.assertTrue(summary_data["human_verified"])
                self.assertEqual(summary_data["approved_groups"], 2)
                self.assertEqual(summary_data["rejected_groups"], 0)
                self.assertEqual(
                    sha256_file(ROOT / "data/controlled/cross_script_triplets_final.csv"),
                    FROZEN_SHA,
                )


if __name__ == "__main__":
    unittest.main()
