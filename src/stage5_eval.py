# -*- coding: utf-8 -*-
"""Stage 5 independent human-reviewed evaluation-set helpers.

Stage 5 builds a new evaluation pool from controlled-source groups that are
not in the existing frozen 68 triplets, not in train/validation/test, and not
in the Stage 2 external training data.  The generated drafting/review sheets
are intentionally **not human verified**.  Human annotators must complete and
confirm every triplet before Stage 5 can be frozen or used for S6 evaluation.

This module never modifies the existing frozen triplets or the original
splits.  Stage 5 outputs live under ``data/stage5/``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.cross_script_eval import LABELS
from src.split_utils import NEAR_DUPLICATE_THRESHOLD, max_cosine_similarity, normalize_text
from src.transliteration import transliterate_devanagari_to_roman

DEFAULT_SEED = 42
DEFAULT_N_PER_LABEL = 30
DEFAULT_REVIEWERS = 4
STAGE5_DIR = Path("data/stage5")
SOURCE_PATH = Path("data/controlled/cross_script_source.csv")
FROZEN_PATH = Path("data/controlled/cross_script_triplets_final.csv")
SPLIT_PATHS = {
    "train": Path("data/splits/train.csv"),
    "validation": Path("data/splits/validation.csv"),
    "test": Path("data/splits/test.csv"),
}
STAGE2_EXTERNAL_PATH = Path("data/stage2/processed/external_real_train.csv")

SCRIPTS = ("devanagari", "romanized", "code_mixed")
CHECK_COLUMNS = (
    "meaning_ok",
    "polarity_ok",
    "context_ok",
    "intensity_ok",
    "label_ok",
)
TERMINAL_STATUSES = {"approved", "rejected"}
PENDING_STATUSES = {"", "pending", "pending_human_draft", "pending_review", "needs_revision"}
ALLOWED_STATUSES = PENDING_STATUSES | TERMINAL_STATUSES
ISSUE_TAGS = {
    "MISTRANSLATION",
    "UNNATURAL",
    "AMBIGUOUS",
    "SENTIMENT_SHIFT",
    "WRONG_LABEL",
    "SARCASM",
    "TOXIC",
    "ENGLISH_ONLY",
    "INCOMPLETE",
    "SOURCE_TYPO",
    "NO_CODE_MIX_SWITCH",
    "DUPLICATE",
    "UNSUPPORTED_SCRIPT",
    "OTHER",
}

DRAFTING_COLUMNS = [
    "group_id",
    "source_sentiment",
    "source_script_composition",
    "source_row_ids",
    "source_texts",
    "source_devanagari",
    "source_romanized",
    "devanagari",
    "romanized",
    "code_mixed",
    "auto_draft_fields",
    "draft_notes",
    "gold_sentiment",
    "status",
    "reviewer",
    "meaning_ok",
    "polarity_ok",
    "context_ok",
    "intensity_ok",
    "label_ok",
    "issue_tags",
    "reason",
    "confirmed_by",
]

REVIEW_COLUMNS = [
    "group_id",
    "round",
    "reviewer",
    "gold_sentiment",
    "devanagari",
    "romanized",
    "code_mixed",
    "source_sentiment",
    "source_script_composition",
    "source_row_ids",
    "source_texts",
    "source_devanagari",
    "source_romanized",
    "auto_draft_fields",
    "draft_notes",
    "meaning_ok",
    "polarity_ok",
    "context_ok",
    "intensity_ok",
    "label_ok",
    "status",
    "issue_tags",
    "reason",
    "revised_devanagari",
    "revised_romanized",
    "revised_code_mixed",
    "confirmed_by",
]

REQUIRED_VALIDATION_COLUMNS = [
    "group_id",
    "gold_sentiment",
    "devanagari",
    "romanized",
    "code_mixed",
    "auto_draft_fields",
    "status",
    "reviewer",
    "confirmed_by",
    "issue_tags",
    "reason",
    *CHECK_COLUMNS,
]

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
LATIN_TOKEN_RE = re.compile(r"[a-z']+")

LONG_COLUMNS = ["group_id", "text", "script", "sentiment"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _reference_frames(root: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    frozen = _read_csv(root / FROZEN_PATH)
    splits = {
        name: _read_csv(root / path)
        for name, path in SPLIT_PATHS.items()
        if (root / path).exists()
    }
    stage2_path = root / STAGE2_EXTERNAL_PATH
    stage2 = _read_csv(stage2_path) if stage2_path.exists() else pd.DataFrame(
        columns=["id", "group_id", "text", "sentiment", "script"]
    )
    return frozen, splits, stage2


def build_stage5_candidate_pool(
    root: Path | str = ".",
    *,
    near_threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return eligible unused controlled-source groups and an audit summary."""
    root = Path(root)
    source = _read_csv(root / SOURCE_PATH)
    frozen, splits, stage2 = _reference_frames(root)

    frozen_groups = set(frozen["group_id"].astype(str))
    split_groups: set[str] = set()
    ref_texts: list[str] = frozen["text"].astype(str).tolist()
    for df in splits.values():
        split_groups.update(df["group_id"].astype(str))
        ref_texts.extend(df["text"].astype(str).tolist())
    stage2_groups = set(stage2["group_id"].astype(str))
    ref_texts.extend(stage2["text"].astype(str).tolist())

    ref_norms = {normalize_text(t) for t in ref_texts if str(t).strip()}
    excluded_groups = frozen_groups | split_groups | stage2_groups
    remaining = source[~source["group_id"].astype(str).isin(excluded_groups)].copy()

    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "source_rows": int(len(source)),
        "source_groups": int(source["group_id"].nunique()),
        "frozen_groups": len(frozen_groups),
        "split_groups": len(split_groups),
        "stage2_external_rows": int(len(stage2)),
        "stage2_external_groups": len(stage2_groups),
        "reference_overlap_source_rows": int(
            source["group_id"].astype(str).isin(excluded_groups).sum()
        ),
        "conflicting_or_invalid_label_groups": 0,
        "unsupported_script_groups": 0,
        "multi_row_script_groups": 0,
        "exact_reference_overlap_groups": 0,
        "near_duplicate_groups": 0,
        "near_threshold": float(near_threshold),
    }

    skipped_group_ids: set[str] = set()
    for gid, group in remaining.groupby("group_id", sort=True):
        gid = str(gid)
        labels = set(group["sentiment"].astype(str))
        if len(labels) != 1 or next(iter(labels)) not in LABELS:
            stats["conflicting_or_invalid_label_groups"] += 1
            skipped_group_ids.add(gid)
            continue
        scripts = set(group["script"].astype(str))
        if not scripts <= {"devanagari", "romanized"}:
            stats["unsupported_script_groups"] += 1
            skipped_group_ids.add(gid)
            continue
        counts = group["script"].astype(str).value_counts()
        if (counts > 1).any():
            stats["multi_row_script_groups"] += 1
            skipped_group_ids.add(gid)
            continue

        dev_rows = group[group["script"].astype(str) == "devanagari"]
        rom_rows = group[group["script"].astype(str) == "romanized"]
        dev_text = str(dev_rows["text"].iloc[0]).strip() if len(dev_rows) else ""
        rom_text = str(rom_rows["text"].iloc[0]).strip() if len(rom_rows) else ""
        texts = [t for t in (dev_text, rom_text) if t]
        if not texts:
            skipped_group_ids.add(gid)
            continue
        if any(normalize_text(t) in ref_norms for t in texts):
            stats["exact_reference_overlap_groups"] += 1
            skipped_group_ids.add(gid)
            continue

        records.append(
            {
                "group_id": gid,
                "sentiment": next(iter(labels)),
                "source_script_composition": "+".join(sorted(scripts)),
                "source_row_ids": " || ".join(group["id"].astype(str).tolist()),
                "source_texts": " || ".join(
                    f"{r.id}|{r.script}|{r.text}" for r in group.itertuples(index=False)
                ),
                "source_devanagari": dev_text,
                "source_romanized": rom_text,
                "_candidate_texts": texts,
            }
        )

    if records:
        flat_texts = [t for row in records for t in row["_candidate_texts"]]
        max_sims = max_cosine_similarity(flat_texts, ref_texts)
        cursor = 0
        kept: list[dict[str, Any]] = []
        for row in records:
            n = len(row["_candidate_texts"])
            group_max = float(max_sims[cursor : cursor + n].max()) if n else 0.0
            cursor += n
            if group_max >= near_threshold:
                stats["near_duplicate_groups"] += 1
                skipped_group_ids.add(str(row["group_id"]))
                continue
            row["max_reference_cosine"] = group_max
            row.pop("_candidate_texts", None)
            kept.append(row)
        pool = pd.DataFrame(kept)
    else:
        pool = pd.DataFrame(
            columns=[
                "group_id",
                "sentiment",
                "source_script_composition",
                "source_row_ids",
                "source_texts",
                "source_devanagari",
                "source_romanized",
                "max_reference_cosine",
            ]
        )

    stats["eligible_groups"] = int(len(pool))
    stats["eligible_by_label"] = (
        pool["sentiment"].value_counts().to_dict() if len(pool) else {}
    )
    stats["eligible_by_composition"] = (
        pool["source_script_composition"].value_counts().to_dict()
        if len(pool)
        else {}
    )
    stats["additional_skipped_groups"] = int(len(skipped_group_ids))
    return pool, stats


def select_stage5_candidates(
    pool: pd.DataFrame,
    *,
    n_per_label: int = DEFAULT_N_PER_LABEL,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Deterministically select a label-balanced subset for human drafting/review."""
    if n_per_label < 1:
        raise ValueError(f"n_per_label must be >= 1, got {n_per_label}")
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for label in ("negative", "neutral", "positive"):
        sub = pool[pool["sentiment"].astype(str) == label].sort_values("group_id")
        sub = sub.reset_index(drop=True)
        if sub.empty:
            continue
        n_take = min(n_per_label, len(sub))
        chosen = np.sort(rng.choice(len(sub), size=n_take, replace=False))
        parts.append(sub.iloc[chosen].copy())
    if not parts:
        raise ValueError("No candidate groups available for selection")
    selected = pd.concat(parts, ignore_index=True)
    selected["selected_for_review"] = True
    return selected


def build_stage5_drafting_sheet(selected: pd.DataFrame) -> pd.DataFrame:
    """Create the human drafting/review template for selected Stage 5 groups.

    Existing source text is preserved in its original script.  When only
    Devanagari source exists, a deterministic Romanized draft is prefilled and
    explicitly flagged in ``auto_draft_fields``.  Code-mixed text is never
    auto-generated.
    """
    rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        dev = str(getattr(row, "source_devanagari", "") or "").strip()
        rom = str(getattr(row, "source_romanized", "") or "").strip()
        auto_fields: list[str] = []
        if not rom and dev:
            rom = transliterate_devanagari_to_roman(dev, rng=None)
            if rom:
                auto_fields.append("romanized")
        rows.append(
            {
                "group_id": str(row.group_id),
                "source_sentiment": str(row.sentiment),
                "source_script_composition": str(row.source_script_composition),
                "source_row_ids": str(row.source_row_ids),
                "source_texts": str(row.source_texts),
                "source_devanagari": dev,
                "source_romanized": str(getattr(row, "source_romanized", "") or "").strip(),
                "devanagari": dev,
                "romanized": rom,
                "code_mixed": "",
                "auto_draft_fields": ";".join(auto_fields),
                "draft_notes": "",
                "gold_sentiment": str(row.sentiment),
                "status": "pending_human_draft",
                "reviewer": "",
                "meaning_ok": "",
                "polarity_ok": "",
                "context_ok": "",
                "intensity_ok": "",
                "label_ok": "",
                "issue_tags": "",
                "reason": "",
                "confirmed_by": "",
            }
        )
    sheet = pd.DataFrame(rows)
    for col in DRAFTING_COLUMNS:
        if col not in sheet.columns:
            sheet[col] = ""
    return sheet[DRAFTING_COLUMNS]


def apply_stage5_machine_drafts(
    draft_sheet: pd.DataFrame,
    machine_drafts: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill missing Stage 5 script forms from provisional machine drafts.

    Source-provided Devanagari/Romanized text is always preserved.  Any field
    filled from ``machine_drafts`` is recorded in ``auto_draft_fields``.  The
    result remains unverified: status is set to ``pending_human_draft`` and no
    reviewer checks or confirmations are created.
    """
    required = {"group_id", *SCRIPTS}
    missing_cols = sorted(required - set(machine_drafts.columns))
    if missing_cols:
        raise ValueError(f"machine_drafts missing columns: {missing_cols}")
    if machine_drafts["group_id"].astype(str).duplicated().any():
        dups = sorted(
            set(
                machine_drafts.loc[
                    machine_drafts["group_id"].astype(str).duplicated(keep=False),
                    "group_id",
                ].astype(str)
            )
        )
        raise ValueError(f"machine_drafts has duplicate group_id rows: {dups[:10]}")

    draft_gids = set(draft_sheet["group_id"].astype(str))
    md_gids = set(machine_drafts["group_id"].astype(str))
    missing = sorted(draft_gids - md_gids)
    extra = sorted(md_gids - draft_gids)
    if missing:
        raise ValueError(f"machine_drafts missing selected groups: {missing[:10]}")
    if extra:
        raise ValueError(f"machine_drafts has extra groups: {extra[:10]}")

    drafts = machine_drafts.set_index(machine_drafts["group_id"].astype(str))
    out = draft_sheet.copy()
    field_counts: dict[str, int] = {s: 0 for s in SCRIPTS}
    composition_fields: dict[str, int] = {}

    for i, row in out.iterrows():
        gid = str(row["group_id"])
        draft = drafts.loc[gid]
        source_dev = str(row.get("source_devanagari", "") or "").strip()
        source_rom = str(row.get("source_romanized", "") or "").strip()
        existing_dev = str(row.get("devanagari", "") or "").strip()
        existing_rom = str(row.get("romanized", "") or "").strip()

        values = {
            "devanagari": (
                source_dev
                or existing_dev
                or str(draft["devanagari"] or "").strip()
            ),
            "romanized": (
                source_rom
                or existing_rom
                or str(draft["romanized"] or "").strip()
            ),
            "code_mixed": str(draft["code_mixed"] or "").strip(),
        }
        auto_fields: list[str] = []
        if not source_dev:
            auto_fields.append("devanagari")
        if not source_rom:
            auto_fields.append("romanized")
        if values["code_mixed"]:
            auto_fields.append("code_mixed")
        auto_fields = sorted(set(auto_fields))

        for script in SCRIPTS:
            out.at[i, script] = values[script]
            if script in auto_fields:
                field_counts[script] += 1
        out.at[i, "auto_draft_fields"] = ";".join(auto_fields)
        notes = "provisional machine draft; human review required"
        if auto_fields:
            notes += " (auto fields: " + ", ".join(auto_fields) + ")"
        out.at[i, "draft_notes"] = notes
        out.at[i, "status"] = "pending_human_draft"
        for col in (
            "meaning_ok",
            "polarity_ok",
            "context_ok",
            "intensity_ok",
            "label_ok",
            "issue_tags",
            "reason",
            "confirmed_by",
        ):
            if col in out.columns:
                out.at[i, col] = ""
        comp = str(row.get("source_script_composition", ""))
        composition_fields[comp] = composition_fields.get(comp, 0) + 1

    stats = {
        "groups": int(len(out)),
        "auto_draft_field_counts": field_counts,
        "groups_by_source_composition": composition_fields,
        "all_code_mixed_machine_drafted": bool(field_counts["code_mixed"] == len(out)),
    }
    return out, stats


def assign_stage5_reviewers(
    df: pd.DataFrame,
    *,
    n_reviewers: int = DEFAULT_REVIEWERS,
    seed: int = DEFAULT_SEED,
    label_column: str = "gold_sentiment",
) -> pd.DataFrame:
    """Shuffle deterministically and assign labels evenly across reviewer columns."""
    if n_reviewers < 1:
        raise ValueError(f"n_reviewers must be >= 1, got {n_reviewers}")
    if df["group_id"].astype(str).duplicated().any():
        raise ValueError("Cannot assign reviewers: duplicate group_id values")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    shuffled = df.iloc[order].reset_index(drop=True)
    shuffled = shuffled.sort_values(label_column, kind="stable").reset_index(drop=True)
    shuffled["reviewer"] = [
        f"Reviewer {i % n_reviewers + 1}" for i in range(len(shuffled))
    ]
    return shuffled


def build_stage5_review_sheets(
    draft_sheet: pd.DataFrame,
    *,
    n_reviewers: int = DEFAULT_REVIEWERS,
    seed: int = DEFAULT_SEED,
    round_num: int = 1,
) -> pd.DataFrame:
    """Convert a drafting sheet into review-ready rows with blank verdicts."""
    missing = [c for c in DRAFTING_COLUMNS if c not in draft_sheet.columns]
    if missing:
        raise ValueError(f"draft_sheet missing columns: {missing}")
    assigned = assign_stage5_reviewers(
        draft_sheet,
        n_reviewers=n_reviewers,
        seed=seed,
        label_column="gold_sentiment",
    )
    out = assigned.copy()
    out["round"] = str(round_num)
    out["status"] = "pending_human_draft"
    for col in (
        "meaning_ok",
        "polarity_ok",
        "context_ok",
        "intensity_ok",
        "label_ok",
        "issue_tags",
        "reason",
        "confirmed_by",
    ):
        out[col] = ""
    for script in SCRIPTS:
        out[f"revised_{script}"] = ""
    for col in REVIEW_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    return out[REVIEW_COLUMNS]


def _latin_tokens(text: str) -> set[str]:
    return set(LATIN_TOKEN_RE.findall(text.lower()))


def _parse_issue_tags(value: object) -> set[str]:
    return {t.strip().upper() for t in str(value or "").split(";") if t.strip()}


def validate_stage5_draft_sheet(
    df: pd.DataFrame,
    *,
    require_complete: bool = False,
) -> list[str]:
    """Validate structure and human-review fields of a Stage 5 sheet.

    ``require_complete=True`` requires all three script versions for every
    non-rejected row.  Approved rows always require complete forms and checks,
    even when this flag is false.
    """
    errors: list[str] = []
    missing = [c for c in REQUIRED_VALIDATION_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing required columns: {missing}"]

    if df["group_id"].astype(str).duplicated().any():
        dups = sorted(
            set(
                df.loc[
                    df["group_id"].astype(str).duplicated(keep=False), "group_id"
                ].astype(str)
            )
        )
        errors.append(f"duplicate group_id rows: {dups[:10]}")

    for _, row in df.iterrows():
        gid = str(row["group_id"])
        ctx = f"group {gid}"
        gold = str(row["gold_sentiment"]).strip()
        if gold not in LABELS:
            errors.append(f"{ctx}: invalid gold_sentiment '{gold}'")

        texts = {
            "devanagari": str(row["devanagari"] or "").strip(),
            "romanized": str(row["romanized"] or "").strip(),
            "code_mixed": str(row["code_mixed"] or "").strip(),
        }
        status = str(row.get("status", "")).strip().lower()
        if status not in ALLOWED_STATUSES:
            errors.append(f"{ctx}: status '{status}' not in {sorted(ALLOWED_STATUSES)}")

        need_complete = require_complete and status != "rejected"
        need_complete = need_complete or status == "approved"
        if need_complete:
            empty = [s for s, t in texts.items() if not t]
            if empty:
                errors.append(f"{ctx}: empty script(s) {empty}")
                continue

        if texts["devanagari"]:
            if not DEVANAGARI_RE.search(texts["devanagari"]):
                errors.append(f"{ctx}: devanagari field has no Devanagari text")
            if LATIN_RE.search(texts["devanagari"]):
                errors.append(f"{ctx}: devanagari field contains Latin letters")
        for script in ("romanized", "code_mixed"):
            if texts[script]:
                if DEVANAGARI_RE.search(texts[script]):
                    errors.append(f"{ctx}: {script} field contains Devanagari")
                if not LATIN_RE.search(texts[script]):
                    errors.append(f"{ctx}: {script} field has no Latin text")
        if all(texts.values()):
            norms = [normalize_text(texts[s]) for s in SCRIPTS]
            if len(set(norms)) < 3:
                errors.append(f"{ctx}: duplicate script versions after normalization")
            rom_tokens = _latin_tokens(texts["romanized"])
            cm_tokens = _latin_tokens(texts["code_mixed"])
            if not (cm_tokens - rom_tokens):
                errors.append(f"{ctx}: code_mixed has no detected switch vs romanized")

        tags = _parse_issue_tags(row.get("issue_tags", ""))
        if tags - ISSUE_TAGS:
            errors.append(f"{ctx}: unknown issue tag(s) {sorted(tags - ISSUE_TAGS)}")

        if status == "approved":
            checks = {c: str(row.get(c, "")).strip().lower() for c in CHECK_COLUMNS}
            bad = [c for c, v in checks.items() if v != "y"]
            if bad:
                errors.append(f"{ctx}: approved but checks not 'y': {bad}")
            if not str(row.get("reviewer", "")).strip():
                errors.append(f"{ctx}: approved but reviewer is blank")
            if not str(row.get("confirmed_by", "")).strip():
                errors.append(f"{ctx}: approved but confirmed_by is blank")
            if str(row.get("auto_draft_fields", "")).strip() and not str(
                row.get("confirmed_by", "")
            ).strip():
                errors.append(f"{ctx}: auto-drafted fields require a human confirmed_by")
        elif status in {"rejected", "needs_revision"}:
            if not str(row.get("reason", "")).strip():
                errors.append(f"{ctx}: {status} needs a reason")
            if not tags:
                errors.append(f"{ctx}: {status} needs at least one issue tag")
    return errors


def drafting_sheet_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Convert non-empty drafting-sheet rows to long triplet format."""
    present = df[
        (df["devanagari"].astype(str).str.strip() != "")
        & (df["romanized"].astype(str).str.strip() != "")
        & (df["code_mixed"].astype(str).str.strip() != "")
    ].copy()
    if present.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)
    long = present.melt(
        id_vars=["group_id", "gold_sentiment"],
        value_vars=list(SCRIPTS),
        var_name="script",
        value_name="text",
    ).rename(columns={"gold_sentiment": "sentiment"})
    long["_order"] = long["script"].map({s: i for i, s in enumerate(SCRIPTS)})
    long = long.sort_values(["group_id", "_order"])[
        ["group_id", "text", "script", "sentiment"]
    ]
    long["text"] = long["text"].astype(str).str.strip()
    return long.reset_index(drop=True)


def build_stage5_long_triplets(approved_df: pd.DataFrame) -> pd.DataFrame:
    """Convert approved review rows to the long triplet CSV schema."""
    if approved_df.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)
    return drafting_sheet_to_long(approved_df)


def validate_stage5_long_triplets(long_df: pd.DataFrame) -> list[str]:
    """Validate structure of an approved Stage 5 long-format triplet table."""
    errors: list[str] = []
    missing = [c for c in LONG_COLUMNS if c not in long_df.columns]
    if missing:
        return [f"missing long-format columns: {missing}"]
    if long_df.empty:
        return ["no approved triplets"]

    for gid, group in long_df.groupby("group_id", sort=False):
        scripts = group["script"].astype(str).tolist()
        if sorted(scripts) != sorted(SCRIPTS):
            errors.append(
                f"group {gid}: expected scripts {list(SCRIPTS)}, got {scripts}"
            )
        labels = set(group["sentiment"].astype(str))
        if len(labels) != 1 or next(iter(labels)) not in LABELS:
            errors.append(f"group {gid}: invalid or inconsistent labels {sorted(labels)}")
        if (group["text"].astype(str).str.strip() == "").any():
            errors.append(f"group {gid}: empty text")
        if group.duplicated(["script"]).any():
            errors.append(f"group {gid}: duplicate script rows")
    if long_df.duplicated(["group_id", "script"]).any():
        errors.append("duplicate (group_id, script) rows")

    norms = long_df["text"].astype(str).map(normalize_text)
    dup_norms = sorted(set(norms[norms.duplicated(keep=False)]))
    if dup_norms:
        errors.append(f"duplicate normalized Stage 5 texts: {len(dup_norms)}")

    for row in long_df.itertuples(index=False):
        script = str(row.script)
        text = str(row.text).strip()
        if script == "devanagari":
            if not DEVANAGARI_RE.search(text):
                errors.append(f"group {row.group_id}: devanagari row has no Devanagari")
            if LATIN_RE.search(text):
                errors.append(f"group {row.group_id}: devanagari row contains Latin letters")
        elif script in {"romanized", "code_mixed"}:
            if DEVANAGARI_RE.search(text):
                errors.append(f"group {row.group_id}: {script} row contains Devanagari")
            if not LATIN_RE.search(text):
                errors.append(f"group {row.group_id}: {script} row has no Latin text")
    return errors


def stage5_leakage_report(
    long_df: pd.DataFrame,
    root: Path | str = ".",
    *,
    near_threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> dict[str, Any]:
    """Check a Stage 5 triplet table against splits, stage 2 external data and the
    existing frozen 68 triplets."""
    root = Path(root)
    frozen, splits, stage2 = _reference_frames(root)
    sources: dict[str, pd.DataFrame] = {
        "frozen_triplets": frozen,
        **{name: df for name, df in splits.items()},
        "stage2_external": stage2,
    }
    ref_groups: dict[str, set[str]] = {}
    ref_texts: list[str] = []
    ref_meta: list[tuple[str, str, str]] = []
    for source_name, df in sources.items():
        if df.empty:
            ref_groups[source_name] = set()
            continue
        ref_groups[source_name] = set(df["group_id"].astype(str))
        for row in df.itertuples(index=False):
            text = str(getattr(row, "text", "") or "").strip()
            if not text:
                continue
            ref_texts.append(text)
            ref_meta.append(
                (
                    source_name,
                    str(getattr(row, "id", "")),
                    str(getattr(row, "group_id", "")),
                )
            )
    ref_norms = {normalize_text(t) for t in ref_texts if str(t).strip()}

    if long_df.empty:
        return {
            "group_overlap": {source: [] for source in sources},
            "exact_text_overlap": {source: [] for source in sources},
            "near_duplicates": [],
            "counts": {
                "group_overlap": 0,
                "exact_text_overlap": 0,
                "near_duplicates": 0,
            },
            "clean": True,
        }

    if not set(LONG_COLUMNS) <= set(long_df.columns):
        raise ValueError(f"long_df must contain columns {LONG_COLUMNS}")

    candidate_groups = set(long_df["group_id"].astype(str))
    group_overlap = {
        source: sorted(candidate_groups & groups)
        for source, groups in ref_groups.items()
    }

    exact_overlap: dict[str, list[dict[str, str]]] = {source: [] for source in sources}
    for row in long_df.itertuples(index=False):
        text = str(getattr(row, "text", "") or "").strip()
        if normalize_text(text) not in ref_norms:
            continue
        for ref_source, df in sources.items():
            if df.empty:
                continue
            matched = df[df["text"].astype(str).map(normalize_text) == normalize_text(text)]
            for m in matched.itertuples(index=False):
                exact_overlap[ref_source].append(
                    {
                        "group_id": str(row.group_id),
                        "script": str(row.script),
                        "text": text,
                        "ref_group_id": str(getattr(m, "group_id", "")),
                        "ref_id": str(getattr(m, "id", "")),
                    }
                )

    near_duplicates: list[dict[str, Any]] = []
    if ref_texts and len(long_df):
        import unicodedata

        from sklearn.feature_extraction.text import TfidfVectorizer

        def clean(values: list[str]) -> list[str]:
            return [unicodedata.normalize("NFKC", v).lower() for v in values]

        ref_clean = clean(ref_texts)
        cand_clean = clean(long_df["text"].astype(str).tolist())
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        all_matrix = vectorizer.fit_transform(ref_clean + cand_clean)
        ref_matrix = all_matrix[: len(ref_clean)]
        cand_matrix = all_matrix[len(ref_clean) :]
        for row_idx, row in enumerate(long_df.itertuples(index=False)):
            sims = (cand_matrix[row_idx] @ ref_matrix.T).toarray().ravel()
            if not len(sims):
                continue
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim >= near_threshold:
                source_name, ref_id, ref_group_id = ref_meta[best_idx]
                near_duplicates.append(
                    {
                        "group_id": str(row.group_id),
                        "script": str(row.script),
                        "text": str(row.text),
                        "source": source_name,
                        "ref_group_id": ref_group_id,
                        "ref_id": ref_id,
                        "cosine": round(best_sim, 4),
                    }
                )

    counts = {
        "group_overlap": sum(len(v) for v in group_overlap.values()),
        "exact_text_overlap": sum(len(v) for v in exact_overlap.values()),
        "near_duplicates": len(near_duplicates),
    }
    clean = (
        counts["group_overlap"] == 0
        and counts["exact_text_overlap"] == 0
        and counts["near_duplicates"] == 0
    )
    return {
        "group_overlap": group_overlap,
        "exact_text_overlap": exact_overlap,
        "near_duplicates": near_duplicates,
        "counts": counts,
        "clean": bool(clean),
    }
