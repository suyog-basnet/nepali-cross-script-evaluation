#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 5 independent human-reviewed evaluation-set workflow.

Sub-commands (run from the repository root):

  prepare    Build the unused controlled-source candidate pool, select a
             label-balanced draft set, assign reviewers and write unverified
             review sheets under data/stage5/.
  status     Show review progress and validation errors (read-only).
  revisions  Turn needs_revision rows with revised_* fields filled in into a
             round-2 sheet for a DIFFERENT reviewer.
  leakage    Check a Stage 5 sheet/final file against train/validation/test,
             Stage 2 external training data and the existing frozen 68 triplets.
  finalize   Require completed human review, validate leakage/freeze integrity
             and write data/stage5/stage5_triplets_final.csv + FROZEN.json.

Nothing here marks a triplet as human verified automatically: only rows a
human sets to status=approved with all checks and confirmed_by filled in reach
the final Stage 5 file.  Existing data/controlled/ files are never modified.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import sha256_file  # noqa: E402
from src.stage5_eval import (  # noqa: E402
    DEFAULT_N_PER_LABEL,
    DEFAULT_REVIEWERS,
    DEFAULT_SEED,
    DRAFTING_COLUMNS,
    ISSUE_TAGS,
    LONG_COLUMNS,
    REVIEW_COLUMNS,
    SCRIPTS,
    TERMINAL_STATUSES,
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

STAGE5 = ROOT / "data/stage5"
DRAFTS = STAGE5 / "drafts"
REVIEW = STAGE5 / "review"
SHEETS = REVIEW / "sheets"
CANDIDATE_POOL = STAGE5 / "candidate_pool.csv"
CANDIDATE_SUMMARY = STAGE5 / "candidate_summary.json"
STATUS_FILE = STAGE5 / "STATUS.json"
DRAFT_SHEET = DRAFTS / "drafting_sheet.csv"
FINAL = STAGE5 / "stage5_triplets_final.csv"
FROZEN = STAGE5 / "FROZEN.json"
SUMMARY = STAGE5 / "stage5_summary.json"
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


def _reviewer_number(name: object) -> int | None:
    match = re.search(r"(\d+)\s*$", str(name or "").strip())
    return int(match.group(1)) if match else None


def load_reviews() -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(SHEETS.glob("*.csv"))
    if not files:
        sys.exit(f"No review sheets in {rel(SHEETS)}. Run 'prepare' first.")
    frames = []
    for path in files:
        df = read_csv(path)
        for col in REVIEW_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df["_file"] = path.name
        frames.append(df)
    all_rows = pd.concat(frames, ignore_index=True)
    for col in ["status", *[c for c in REVIEW_COLUMNS if c.endswith("_ok")]]:
        all_rows[col] = all_rows[col].astype(str).str.strip().str.lower()
    all_rows["issue_tags"] = all_rows["issue_tags"].astype(str).str.strip()
    all_rows["round"] = pd.to_numeric(all_rows["round"], errors="coerce").fillna(1).astype(int)
    latest = (
        all_rows.sort_values(["group_id", "round"], kind="stable")
        .groupby("group_id", sort=False)
        .tail(1)
        .reset_index(drop=True)
    )
    return all_rows, latest


def cmd_prepare(args: argparse.Namespace) -> int:
    if not args.force and (
        DRAFT_SHEET.exists() or (SHEETS.exists() and any(SHEETS.glob("*.csv")))
    ):
        sys.exit(
            f"Stage 5 sheets already exist under {rel(STAGE5)}; "
            "use --force only if you intend to discard existing human review work."
        )

    pool, stats = build_stage5_candidate_pool(ROOT)
    selected = select_stage5_candidates(
        pool, n_per_label=args.n_per_label, seed=args.seed
    )
    draft = build_stage5_drafting_sheet(selected)
    draft_errors = validate_stage5_draft_sheet(draft, require_complete=False)
    if draft_errors:
        sys.exit("Prepared draft has validation errors:\n  " + "\n  ".join(draft_errors))

    review = build_stage5_review_sheets(
        draft, n_reviewers=args.reviewers, seed=args.seed, round_num=1
    )

    write_csv(pool, CANDIDATE_POOL)
    write_csv(draft[DRAFTING_COLUMNS], DRAFT_SHEET, bom=True)

    reviewer_label_counts: dict[str, dict[str, int]] = {}
    for i in range(1, args.reviewers + 1):
        reviewer = f"Reviewer {i}"
        sub = review[review["reviewer"] == reviewer].sort_values("group_id")
        if sub.empty:
            continue
        path = SHEETS / f"review_round1_reviewer{i}.csv"
        write_csv(sub[REVIEW_COLUMNS], path, bom=True)
        counts = sub["gold_sentiment"].value_counts().to_dict()
        reviewer_label_counts[reviewer] = {str(k): int(v) for k, v in counts.items()}

    prepared_utc = utc_now()
    summary = {
        "stage": 5,
        "status": "pending_human_draft_and_review",
        "human_verified": False,
        "frozen": False,
        "prepared_utc": prepared_utc,
        "candidate_pool": stats,
        "selection": {
            "n_per_label": int(args.n_per_label),
            "seed": int(args.seed),
            "selected_groups": int(len(selected)),
            "selected_by_label": {
                str(k): int(v) for k, v in selected["sentiment"].value_counts().items()
            },
            "selected_by_composition": {
                str(k): int(v)
                for k, v in selected["source_script_composition"].value_counts().items()
            },
            "auto_draft_fields": {
                str(k or "(none)"): int(v)
                for k, v in draft["auto_draft_fields"].value_counts().items()
            },
            "reviewers": int(args.reviewers),
            "reviewer_label_counts": reviewer_label_counts,
        },
        "files": {
            "candidate_pool": rel(CANDIDATE_POOL),
            "drafting_sheet": rel(DRAFT_SHEET),
            "review_sheets": sorted(rel(p) for p in SHEETS.glob("review_round1_reviewer*.csv")),
        },
        "note": (
            "Stage 5 sheets are NOT human verified. Do not use for evaluation or "
            "freeze until every row is reviewed and scripts/stage5_review.py "
            "finalize succeeds."
        ),
    }
    CANDIDATE_SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    STATUS_FILE.write_text(
        json.dumps(
            {
                "stage": 5,
                "status": "pending_human_draft_and_review",
                "human_verified": False,
                "frozen": False,
                "prepared_utc": prepared_utc,
                "selected_groups": int(len(selected)),
                "review_sheets": summary["files"]["review_sheets"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Candidate pool: {len(pool)} eligible groups -> {rel(CANDIDATE_POOL)}")
    print(f"Selected: {len(selected)} groups ({args.n_per_label} per label)")
    print(f"Selected by label: {summary['selection']['selected_by_label']}")
    print(f"Selected by composition: {summary['selection']['selected_by_composition']}")
    print(f"Auto-drafted fields: {summary['selection']['auto_draft_fields']}")
    print(f"Drafting sheet: {rel(DRAFT_SHEET)}")
    for reviewer, counts in reviewer_label_counts.items():
        print(f"  {reviewer}: {sum(counts.values())} groups {counts}")
    print(
        "NOT HUMAN VERIFIED. Complete the review sheets under "
        f"{rel(SHEETS)}, then run 'status' and 'finalize'."
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    all_rows, latest = load_reviews()
    errors = validate_stage5_draft_sheet(latest, require_complete=False)
    status_display = latest["status"].replace("", "(blank)")
    print(status_display.value_counts().to_string())
    print()
    print(latest.groupby(["reviewer", status_display]).size().unstack(fill_value=0).to_string())
    if DRAFT_SHEET.exists():
        draft = read_csv(DRAFT_SHEET)
        missing = sorted(set(draft["group_id"]) - set(latest["group_id"]))
        extra = sorted(set(latest["group_id"]) - set(draft["group_id"]))
    else:
        missing, extra = [], []
    pending = latest[~latest["status"].isin(TERMINAL_STATUSES)]
    print(
        f"\n{len(latest)} groups in sheets | pending/non-terminal: {len(pending)} | "
        f"errors: {len(errors)} | missing from sheets: {len(missing)} | extra: {len(extra)}"
    )
    if missing:
        print("  MISSING:", missing[:10])
    if extra:
        print("  EXTRA:", extra[:10])
    for error in errors:
        print("  ERROR", error)
    if FROZEN.exists():
        print(f"Frozen Stage 5 file exists: {rel(FINAL)}")
    else:
        print("Stage 5 is NOT frozen yet.")
    return 0


def cmd_revisions(args: argparse.Namespace) -> int:
    all_rows, latest = load_reviews()
    todo = latest[latest["status"] == "needs_revision"]
    if todo.empty:
        print("No needs_revision rows.")
        return 0

    numbers = sorted(
        num
        for num in (_reviewer_number(v) for v in latest["reviewer"].tolist())
        if num is not None
    )
    # At least two reviewers are required so a revision never goes back to the
    # same reviewer number (even in a partially filled sheet).
    n_reviewers = max(max(numbers, default=0), 2)

    new_rows: list[dict[str, object]] = []
    for _, row in todo.iterrows():
        revised = {s: str(row.get(f"revised_{s}", "")).strip() for s in SCRIPTS}
        if not any(revised.values()):
            print(f"WARN {row['group_id']}: no revised_* text filled in - skipped")
            continue
        current_num = _reviewer_number(row.get("reviewer", "")) or 1
        next_num = current_num % n_reviewers + 1
        out_row = {col: "" for col in REVIEW_COLUMNS}
        for col in REVIEW_COLUMNS:
            if col in row.index:
                out_row[col] = row[col]
        for script in SCRIPTS:
            out_row[script] = revised[script] or str(row.get(script, "")).strip()
            out_row[f"revised_{script}"] = ""
        auto_fields = {
            f.strip()
            for f in str(row.get("auto_draft_fields", "")).split(";")
            if f.strip()
        }
        auto_fields -= {s for s in SCRIPTS if revised[s]}
        out_row["auto_draft_fields"] = ";".join(sorted(auto_fields))
        out_row["round"] = int(row["round"]) + 1
        out_row["reviewer"] = f"Reviewer {next_num}"
        out_row["status"] = ""
        for col in [
            "meaning_ok",
            "polarity_ok",
            "context_ok",
            "intensity_ok",
            "label_ok",
            "issue_tags",
            "reason",
            "confirmed_by",
        ]:
            out_row[col] = ""
        out_row["_file"] = ""
        new_rows.append(out_row)

    if not new_rows:
        print("No revised rows with revised_* text to assign.")
        return 0

    new_df = pd.DataFrame(new_rows)
    for round_num, group in new_df.groupby("round", sort=True):
        path = SHEETS / f"review_round{int(round_num)}.csv"
        if path.exists() and not args.force:
            sys.exit(f"{rel(path)} exists; use --force to overwrite it")
        write_csv(group[REVIEW_COLUMNS], path, bom=True)
        print(
            f"{rel(path)}: {len(group)} revised triplets for round {int(round_num)} "
            "(reviewer column points to a different reviewer)"
        )
    return 0


def _load_any_for_leakage(path: Path) -> pd.DataFrame:
    df = read_csv(path)
    if set(LONG_COLUMNS) <= set(df.columns):
        return df[LONG_COLUMNS].copy()
    if {"devanagari", "romanized", "code_mixed", "gold_sentiment"} <= set(df.columns):
        return drafting_sheet_to_long(df)
    raise ValueError(
        f"Cannot interpret {path}: expected long columns {LONG_COLUMNS} or "
        "wide columns devanagari/romanized/code_mixed/gold_sentiment"
    )


def cmd_leakage(args: argparse.Namespace) -> int:
    if args.file:
        path = Path(args.file)
        if not path.is_absolute():
            path = ROOT / path
    elif FINAL.exists():
        path = FINAL
    else:
        path = DRAFT_SHEET
    if not path.exists():
        sys.exit(f"File not found: {path}")
    long_df = _load_any_for_leakage(path)
    rep = stage5_leakage_report(long_df, ROOT)
    print(f"checked {rel(path)} ({len(long_df)} sentences)")
    print("group_overlap:", {k: len(v) for k, v in rep["group_overlap"].items()})
    print(
        "exact_text_overlap:",
        {k: len(v) for k, v in rep["exact_text_overlap"].items()},
    )
    print("near_duplicates (cosine>=0.85):", len(rep["near_duplicates"]))
    for rec in rep["near_duplicates"][:20]:
        print(
            f"  {rec['group_id']} {rec['script']} ~ {rec['source']} "
            f"{rec['ref_group_id']} cos={rec['cosine']}"
        )
    print("RESULT:", "CLEAN" if rep["clean"] else "LEAKAGE FOUND")
    return 0 if rep["clean"] else 1


def cmd_finalize(args: argparse.Namespace) -> int:
    if not DRAFT_SHEET.exists():
        sys.exit(f"Missing {rel(DRAFT_SHEET)}; run 'prepare' first.")
    all_rows, latest = load_reviews()

    draft = read_csv(DRAFT_SHEET)
    missing = sorted(set(draft["group_id"]) - set(latest["group_id"]))
    extra = sorted(set(latest["group_id"]) - set(draft["group_id"]))
    if missing:
        sys.exit(f"{len(missing)} selected groups missing from review sheets: {missing[:10]}")
    if extra:
        sys.exit(f"Review sheets contain groups not in the draft selection: {extra[:10]}")

    pending = latest[~latest["status"].isin(TERMINAL_STATUSES)]
    if not pending.empty:
        sys.exit(
            f"{len(pending)} groups are not finished (blank/needs_revision): "
            f"{pending['group_id'].tolist()[:10]}\n"
            "Complete every row as approved or rejected before finalize."
        )

    errors = validate_stage5_draft_sheet(latest, require_complete=True)
    if errors:
        sys.exit("Fix these review errors first:\n  " + "\n  ".join(errors))

    approved = latest[latest["status"] == "approved"].copy()
    rejected = latest[latest["status"] == "rejected"].copy()
    if approved.empty:
        sys.exit("No approved triplets - Stage 5 cannot be frozen.")

    long = build_stage5_long_triplets(approved)
    long_errors = validate_stage5_long_triplets(long)
    if long_errors:
        sys.exit("Long-format validation errors:\n  " + "\n  ".join(long_errors))

    rep = stage5_leakage_report(long, ROOT)
    if not rep["clean"]:
        sys.exit(
            "Stage 5 overlaps existing data - fix before freezing:\n"
            + json.dumps(rep, ensure_ascii=False, indent=2)[:4000]
        )

    # Guard the original frozen controlled dataset; Stage 5 never modifies it.
    controlled_frozen = json.loads(CONTROLLED_FROZEN.read_text(encoding="utf-8"))
    controlled_actual = sha256_file(CONTROLLED_TRIPLETS)
    if controlled_actual != controlled_frozen["sha256"]:
        sys.exit(
            "Original controlled frozen triplets SHA-256 changed unexpectedly: "
            f"{controlled_actual} != {controlled_frozen['sha256']}"
        )

    finalized_utc = utc_now()
    write_csv(long[LONG_COLUMNS], FINAL)

    review_out = latest[
        [
            "group_id",
            "gold_sentiment",
            "status",
            "reviewer",
            "round",
            *[
                c
                for c in [
                    "meaning_ok",
                    "polarity_ok",
                    "context_ok",
                    "intensity_ok",
                    "label_ok",
                ]
            ],
            "issue_tags",
            "reason",
            "auto_draft_fields",
            "confirmed_by",
            "source_sentiment",
            "source_script_composition",
        ]
    ].rename(columns={"gold_sentiment": "sentiment"})
    write_csv(review_out.sort_values("group_id"), REVIEW / "triplet_review.csv", bom=True)

    hist = all_rows[all_rows["status"].isin(["rejected", "needs_revision"])]
    reasons = hist[
        ["group_id", "round", "reviewer", "status", "issue_tags", "reason"]
    ].sort_values(["group_id", "round"])
    write_csv(reasons, REVIEW / "manual_review_reasons.csv", bom=True)

    n_groups = int(long["group_id"].nunique())
    stage5_sha = sha256_file(FINAL)
    frozen_record = {
        "file": rel(FINAL),
        "sha256": stage5_sha,
        "groups": n_groups,
        "sentences": int(len(long)),
        "frozen_utc": finalized_utc,
        "provisional": False,
        "human_verified": True,
        "controlled_source_frozen_sha256": controlled_frozen["sha256"],
        "note": "Never edit, train on, augment from, or tune on this file.",
    }
    FROZEN.write_text(
        json.dumps(frozen_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tags_series = (
        reasons["issue_tags"]
        .astype(str)
        .str.upper()
        .str.split(";")
        .explode()
        .str.strip()
        .replace("", pd.NA)
        .dropna()
    )
    summary = {
        "stage": 5,
        "finalized_utc": finalized_utc,
        "status": "frozen_human_verified",
        "frozen": True,
        "human_verified": True,
        "verification": "human confirmed",
        "draft_groups": int(draft["group_id"].nunique()),
        "approved_groups": n_groups,
        "rejected_groups": int(len(rejected)),
        "pending_groups": 0,
        "approved_sentences": int(len(long)),
        "approved_sentiment_distribution": {
            str(k): int(v) for k, v in approved["gold_sentiment"].value_counts().items()
        },
        "approved_source_composition": {
            str(k): int(v)
            for k, v in approved["source_script_composition"].value_counts().items()
        },
        "auto_drafted_groups": int(
            (approved["auto_draft_fields"].astype(str).str.strip() != "").sum()
        ),
        "review_issue_tags": {
            str(k): int(v) for k, v in tags_series.value_counts().items()
        },
        "leakage": {
            "group_overlap": rep["counts"]["group_overlap"],
            "exact_text_overlap": rep["counts"]["exact_text_overlap"],
            "near_duplicates_cos_ge_0.85": rep["counts"]["near_duplicates"],
        },
        "human_confirmed_by": sorted(
            set(latest["confirmed_by"].astype(str).str.strip()) - {""}
        ),
        "reviewers": sorted(
            set(latest["reviewer"].astype(str).str.strip()) - {""}
        ),
        "stage5_sha256": stage5_sha,
        "controlled_source_frozen_sha256": controlled_frozen["sha256"],
        "files": {
            "final": rel(FINAL),
            "frozen": rel(FROZEN),
            "triplet_review": rel(REVIEW / "triplet_review.csv"),
            "manual_review_reasons": rel(REVIEW / "manual_review_reasons.csv"),
        },
    }
    SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    STATUS_FILE.write_text(
        json.dumps(
            {
                "stage": 5,
                "status": "frozen_human_verified",
                "human_verified": True,
                "frozen": True,
                "frozen_utc": finalized_utc,
                "approved_groups": n_groups,
                "approved_sentences": int(len(long)),
                "stage5_sha256": stage5_sha,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"FROZEN: {n_groups} approved Stage 5 triplets ({len(long)} sentences); "
        f"{len(rejected)} rejected."
    )
    print(f"Final: {rel(FINAL)} sha256={stage5_sha}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--n-per-label", type=int, default=DEFAULT_N_PER_LABEL)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--reviewers", type=int, default=DEFAULT_REVIEWERS)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("status")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("revisions")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_revisions)

    p = sub.add_parser("leakage")
    p.add_argument("--file")
    p.set_defaults(func=cmd_leakage)

    p = sub.add_parser("finalize")
    p.set_defaults(func=cmd_finalize)

    args = parser.parse_args()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
