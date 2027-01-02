#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build clearly-marked provisional Stage 5 artifacts from machine drafts.

This is NOT a human review path.  It fills missing Devanagari/Romanized/
code-mixed forms from ``data/stage5/drafts/machine_drafts.tsv``, records every
machine-filled field in ``auto_draft_fields``, validates the triplet structure
and leakage, and writes provisional files under ``data/stage5/provisional/``.

It never writes ``data/stage5/FROZEN.json``, never sets human_verified=true and
never modifies the existing frozen ``data/controlled/`` triplets.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import sha256_file  # noqa: E402
from src.stage5_eval import (  # noqa: E402
    DRAFTING_COLUMNS,
    LONG_COLUMNS,
    REVIEW_COLUMNS,
    SCRIPTS,
    apply_stage5_machine_drafts,
    build_stage5_long_triplets,
    stage5_leakage_report,
    validate_stage5_draft_sheet,
    validate_stage5_long_triplets,
)

STAGE5 = ROOT / "data/stage5"
DRAFTS = STAGE5 / "drafts"
REVIEW = STAGE5 / "review"
SHEETS = REVIEW / "sheets"
PROVISIONAL = STAGE5 / "provisional"
MACHINE_DRAFTS = DRAFTS / "machine_drafts.tsv"
DRAFT_SHEET = DRAFTS / "drafting_sheet.csv"
STATUS_FILE = STAGE5 / "STATUS.json"
FROZEN_STAGE5 = STAGE5 / "FROZEN.json"
CONTROLLED_TRIPLETS = ROOT / "data/controlled/cross_script_triplets_final.csv"
CONTROLLED_FROZEN = ROOT / "data/controlled/FROZEN.json"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write_csv(df: pd.DataFrame, path: Path, *, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig" if bom else "utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_machine_drafts() -> pd.DataFrame:
    if not MACHINE_DRAFTS.exists():
        sys.exit(f"Missing {rel(MACHINE_DRAFTS)}")
    df = pd.read_csv(
        MACHINE_DRAFTS,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    for col in ["group_id", *SCRIPTS]:
        if col not in df.columns:
            sys.exit(f"{rel(MACHINE_DRAFTS)} missing column: {col}")
    df = df[["group_id", *SCRIPTS]].copy()
    for col in ["group_id", *SCRIPTS]:
        df[col] = df[col].astype(str).str.strip()
    return df


def main() -> int:
    if FROZEN_STAGE5.exists():
        sys.exit(
            f"{rel(FROZEN_STAGE5)} already exists. Refusing to treat a frozen "
            "Stage 5 dataset as provisional."
        )
    if not DRAFT_SHEET.exists():
        sys.exit(f"Missing {rel(DRAFT_SHEET)}; run scripts/stage5_review.py prepare")

    draft = read_csv(DRAFT_SHEET)
    drafts = load_machine_drafts()
    provisional, draft_stats = apply_stage5_machine_drafts(draft, drafts)

    errors = validate_stage5_draft_sheet(provisional, require_complete=False)
    if errors:
        sys.exit("Provisional drafting sheet validation errors:\n  " + "\n  ".join(errors))

    long_df = build_stage5_long_triplets(provisional)
    long_errors = validate_stage5_long_triplets(long_df)
    if long_errors:
        sys.exit("Provisional long-format validation errors:\n  " + "\n  ".join(long_errors))

    rep = stage5_leakage_report(long_df, ROOT)
    if not rep["clean"]:
        sys.exit(
            "Provisional Stage 5 data overlaps existing data:\n"
            + json.dumps(rep, ensure_ascii=False, indent=2)[:4000]
        )

    controlled_frozen = json.loads(CONTROLLED_FROZEN.read_text(encoding="utf-8"))
    controlled_actual = sha256_file(CONTROLLED_TRIPLETS)
    if controlled_actual != controlled_frozen["sha256"]:
        sys.exit(
            "Original controlled frozen triplets SHA-256 changed unexpectedly: "
            f"{controlled_actual} != {controlled_frozen['sha256']}"
        )

    PROVISIONAL.mkdir(parents=True, exist_ok=True)
    draft_out = PROVISIONAL / "drafting_sheet_provisional.csv"
    final_out = PROVISIONAL / "stage5_triplets_provisional.csv"
    review_out_dir = PROVISIONAL / "review_sheets"
    review_out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(provisional[DRAFTING_COLUMNS], draft_out, bom=True)
    write_csv(long_df[LONG_COLUMNS], final_out)

    review_files: list[str] = []
    sheet_files = sorted(SHEETS.glob("*.csv"))
    for path in sheet_files:
        sheet = read_csv(path)
        sheet = sheet.drop(
            columns=[
                c
                for c in [*SCRIPTS, "auto_draft_fields", "draft_notes"]
                if c in sheet.columns
            ]
        )
        filled = provisional.set_index("group_id")[
            [*SCRIPTS, "auto_draft_fields", "draft_notes"]
        ]
        merged = sheet.join(filled, on="group_id")
        merged["status"] = "pending_human_review"
        out_cols = [c for c in REVIEW_COLUMNS if c in merged.columns]
        out_path = review_out_dir / path.name.replace("review_round1_", "provisional_round1_")
        write_csv(merged[out_cols], out_path, bom=True)
        review_files.append(rel(out_path))

    created_utc = utc_now()
    final_sha = sha256_file(final_out)
    record = {
        "stage": 5,
        "status": "provisional_machine_drafted_pending_human_review",
        "provisional": True,
        "human_verified": False,
        "frozen": False,
        "created_utc": created_utc,
        "selected_groups": int(len(provisional)),
        "sentences": int(len(long_df)),
        "auto_draft_field_counts": draft_stats["auto_draft_field_counts"],
        "groups_by_source_composition": draft_stats["groups_by_source_composition"],
        "all_code_mixed_machine_drafted": draft_stats["all_code_mixed_machine_drafted"],
        "leakage": {
            "clean": bool(rep["clean"]),
            "counts": rep["counts"],
            "near_threshold": 0.85,
        },
        "stage5_provisional_sha256": final_sha,
        "drafting_sheet_provisional_sha256": sha256_file(draft_out),
        "machine_drafts_sha256": sha256_file(MACHINE_DRAFTS),
        "controlled_source_frozen_sha256": controlled_frozen["sha256"],
        "files": {
            "machine_drafts": rel(MACHINE_DRAFTS),
            "drafting_sheet_provisional": rel(draft_out),
            "stage5_triplets_provisional": rel(final_out),
            "provisional_review_sheets": review_files,
        },
        "note": (
            "PROVISIONAL MACHINE DRAFTS ONLY. NOT human verified and NOT frozen. "
            "Do not use for final Stage 5 evaluation or paper claims. "
            "No Stage 5 FROZEN.json was created. Complete human review with "
            "scripts/stage5_review.py and then run finalize."
        ),
    }
    record_path = PROVISIONAL / "PROVISIONAL.json"
    record_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    status = {}
    if STATUS_FILE.exists():
        status = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    status.update(
        {
            "stage": 5,
            "status": "provisional_machine_drafted_pending_human_review",
            "human_verified": False,
            "frozen": False,
            "provisional": True,
            "provisional_utc": created_utc,
            "selected_groups": int(len(provisional)),
            "provisional_files": record["files"],
            "provisional_record": rel(record_path),
            "stage5_provisional_sha256": final_sha,
            "note": record["note"],
        }
    )
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Provisional drafting sheet: {rel(draft_out)}")
    print(f"Provisional triplets: {rel(final_out)} ({len(long_df)} sentences)")
    print(f"Auto-draft fields: {draft_stats['auto_draft_field_counts']}")
    print(f"Leakage: {rep['counts']} -> {'CLEAN' if rep['clean'] else 'LEAKAGE'}")
    print(f"Provisional record: {rel(record_path)}")
    print("NOT HUMAN VERIFIED. NOT FROZEN. No FROZEN.json written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
