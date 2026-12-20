#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild leak-free train / validation / test splits.

The original splits treated each NepSee sentence as an independent group, so
sentences from the same original tweet could land in different splits.  This
script rebuilds splits from the cleaned, deduplicated corpus using canonical
source clusters:

* all sentences from one NepSee tweet stay together;
* Devanagari/Romanized transliteration pairs stay together;
* rows merged by the exact-text connected-component step stay together.

Every cluster touching the reserved controlled-evaluation source pool is
removed, as are clusters with a near-duplicate (char 3-5-gram TF-IDF cosine
>= 0.85) of a reserved source sentence or a frozen controlled triplet.  The
remaining clusters are split 80/10/10, stratified on cluster majority
sentiment, with a fixed seed.

Dry run by default; ``--apply`` rewrites the split CSVs and writes the
exclusion log and summary.

    python scripts/rebuild_splits.py            # preview
    python scripts/rebuild_splits.py --apply    # rewrite splits + reports
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import sha256_file  # noqa: E402
from src.split_utils import (  # noqa: E402
    LABELS,
    NEAR_DUPLICATE_THRESHOLD,
    SCRIPTS,
    derive_clusters,
    load_tweet_map,
    max_cosine_similarity,
    normalize_text,
    source_identity,
)

RAW_NEPSEE = ROOT / "data/raw/nepsee.csv"
UNIFIED = ROOT / "data/processed/unified_sentiment.csv"
FULL_CLEAN = ROOT / "data/processed/full_clean.csv"
SOURCE = ROOT / "data/controlled/cross_script_source.csv"
TRIPLETS = ROOT / "data/controlled/cross_script_triplets_final.csv"
FROZEN = ROOT / "data/controlled/FROZEN.json"
SPLITS = {
    "train": ROOT / "data/splits/train.csv",
    "validation": ROOT / "data/splits/validation.csv",
    "test": ROOT / "data/splits/test.csv",
}
EXCLUSIONS = ROOT / "data/processed/split_rebuild_exclusions.csv"
SUMMARY = ROOT / "reports/split_summary.json"
SEED = 42
BASE_COLUMNS = ["id", "group_id", "text", "sentiment", "script"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_base() -> tuple[pd.DataFrame, dict[str, str]]:
    """Load cleaned dataset, restore merged group IDs, and derive clusters."""
    uni = _read_csv(UNIFIED)
    missing = set(BASE_COLUMNS) - set(uni.columns)
    if missing:
        raise ValueError(f"{UNIFIED} is missing columns: {sorted(missing)}")
    uni = uni[BASE_COLUMNS].copy()
    for col in ["id", "group_id", "sentiment", "script"]:
        uni[col] = uni[col].str.strip()
    uni["sentiment"] = uni["sentiment"].str.lower()
    uni["script"] = uni["script"].str.lower()

    if uni.empty:
        raise ValueError(f"{UNIFIED} is empty")
    if (uni["text"].str.strip() == "").any():
        raise ValueError("Blank text rows in unified dataset")
    if not uni["sentiment"].isin(LABELS).all():
        bad = sorted(set(uni["sentiment"]) - set(LABELS))
        raise ValueError(f"Invalid sentiment labels in unified dataset: {bad}")
    if not uni["script"].isin(SCRIPTS).all():
        bad = sorted(set(uni["script"]) - set(SCRIPTS))
        raise ValueError(f"Invalid script labels in unified dataset: {bad}")
    if uni["id"].duplicated().any():
        raise ValueError("Duplicate IDs in unified dataset")
    if uni["text"].map(normalize_text).duplicated().any():
        raise ValueError("Duplicate normalised texts in unified dataset")

    full = _read_csv(FULL_CLEAN)
    if {"id", "group_id"} - set(full.columns):
        raise ValueError(f"{FULL_CLEAN} must contain id and group_id")
    if full["id"].duplicated().any():
        raise ValueError("Duplicate IDs in full_clean dataset")
    merged_gid = dict(zip(full["id"], full["group_id"]))
    missing_gid = ~uni["id"].isin(merged_gid)
    if missing_gid.any():
        examples = uni.loc[missing_gid, "id"].head(5).tolist()
        raise ValueError(f"IDs missing from full_clean group map: {examples}")

    uni["group_id"] = uni["id"].map(merged_gid)
    tweet_map = load_tweet_map(RAW_NEPSEE)
    uni["source_id"] = [source_identity(rid, tweet_map) for rid in uni["id"]]
    uni["cluster_id"] = derive_clusters(uni["id"], uni["group_id"], tweet_map)
    return uni, tweet_map


def load_controlled(tweet_map: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    source = _read_csv(SOURCE)
    triplets = _read_csv(TRIPLETS)
    for name, df, required in [
        ("cross_script_source.csv", source, {"id", "group_id", "text", "script", "sentiment"}),
        ("cross_script_triplets_final.csv", triplets, {"group_id", "text", "script", "sentiment"}),
    ]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    if not FROZEN.exists():
        raise ValueError(f"Missing freeze record: {FROZEN}")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    actual = sha256_file(TRIPLETS)
    if actual != frozen.get("sha256"):
        raise ValueError(
            f"Triplets file SHA-256 mismatch: {actual} != {frozen.get('sha256')}"
        )
    if int(frozen.get("groups", -1)) != int(triplets["group_id"].nunique()):
        raise ValueError("FROZEN.json group count does not match triplets")

    script_counts = triplets.groupby("group_id")["script"].nunique()
    if not (script_counts == 3).all():
        bad = script_counts[script_counts != 3].index.tolist()[:5]
        raise ValueError(f"Triplet groups without all three scripts: {bad}")
    if not (triplets.groupby("group_id")["sentiment"].nunique() == 1).all():
        raise ValueError("Triplet group has conflicting sentiment labels")

    source["source_id"] = [source_identity(rid, tweet_map) for rid in source["id"]]
    return source, triplets, frozen


def _dominant_label(values: pd.Series) -> str:
    counts = values.value_counts()
    top = counts[counts == counts.max()].index.tolist()
    return sorted(top)[0]


def split_clusters(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Assign whole clusters to train/validation/test, stratified by label."""
    cluster_table = (
        df.groupby("cluster_id", sort=True)
        .agg(n_rows=("id", "size"), label=("sentiment", _dominant_label))
        .reset_index()
    )
    if set(cluster_table["label"]) != set(LABELS):
        raise ValueError("Cannot stratify: not all sentiment labels are present")

    train_groups, temp_groups = train_test_split(
        cluster_table,
        test_size=0.20,
        stratify=cluster_table["label"],
        random_state=seed,
    )
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.50,
        stratify=temp_groups["label"],
        random_state=seed,
    )

    assignment = {}
    for name, frame in [
        ("train", train_groups),
        ("validation", val_groups),
        ("test", test_groups),
    ]:
        assignment.update({cid: name for cid in frame["cluster_id"]})

    if df["cluster_id"].map(assignment).isna().any():
        raise ValueError("Some rows were not assigned to a split")

    parts = {}
    for name in ("train", "validation", "test"):
        part = df[df["cluster_id"].map(assignment) == name].copy()
        parts[name] = part[BASE_COLUMNS].reset_index(drop=True)

    assigned_sets = {
        name: set(part_clusters)
        for name, part_clusters in [
            ("train", train_groups["cluster_id"]),
            ("validation", val_groups["cluster_id"]),
            ("test", test_groups["cluster_id"]),
        ]
    }
    if (
        assigned_sets["train"] & assigned_sets["validation"]
        or assigned_sets["train"] & assigned_sets["test"]
        or assigned_sets["validation"] & assigned_sets["test"]
    ):
        raise ValueError("Cluster assignment overlaps between splits")
    if set().union(*assigned_sets.values()) != set(cluster_table["cluster_id"]):
        raise ValueError("Cluster table does not match DataFrame clusters")
    return parts


def rebuild(seed: int = SEED) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    base, tweet_map = load_base()
    source, triplets, frozen = load_controlled(tweet_map)

    reserved_sids = set(source["source_id"])
    triplet_groups = set(triplets["group_id"])
    triplet_sids = set(source.loc[source["group_id"].isin(triplet_groups), "source_id"])
    if not triplet_sids <= reserved_sids:
        raise ValueError("Triplet sources are not a subset of the reserved source pool")

    base = base.copy()
    is_reserved = base["source_id"].isin(reserved_sids)
    reserved_rows = base[is_reserved].copy()
    reserved_clusters = set(reserved_rows["cluster_id"])
    triplet_clusters = set(base.loc[base["source_id"].isin(triplet_sids), "cluster_id"])
    if not triplet_clusters <= reserved_clusters:
        raise ValueError("Triplet source cluster was not reserved")

    candidate = base[~is_reserved].copy()
    reference_texts = source["text"].tolist() + triplets["text"].tolist()
    candidate["max_controlled_cosine"] = max_cosine_similarity(
        candidate["text"].tolist(), reference_texts
    )
    cluster_max = candidate.groupby("cluster_id")["max_controlled_cosine"].transform("max")
    near_clusters = set(candidate.loc[cluster_max >= NEAR_DUPLICATE_THRESHOLD, "cluster_id"])
    near_rows = candidate[candidate["cluster_id"].isin(near_clusters)].copy()
    remaining = candidate[~candidate["cluster_id"].isin(near_clusters)].copy()

    log_frames = []
    reserved_log = reserved_rows[
        ["id", "group_id", "source_id", "script", "sentiment"]
    ].copy()
    reserved_log["reason"] = "reserved_source_cluster"
    reserved_log["max_controlled_cosine"] = float("nan")
    log_frames.append(reserved_log)
    if not near_rows.empty:
        near_log = near_rows[
            ["id", "group_id", "source_id", "script", "sentiment"]
        ].copy()
        near_log["reason"] = "near_duplicate_controlled"
        near_log["max_controlled_cosine"] = near_rows["max_controlled_cosine"].round(6)
        log_frames.append(near_log)

    log = pd.concat(log_frames, ignore_index=True)
    log["text"] = pd.concat(
        [reserved_rows["text"], near_rows["text"]], ignore_index=True
    )
    log = log[
        ["id", "group_id", "source_id", "script", "sentiment", "reason",
         "max_controlled_cosine", "text"]
    ]

    parts = split_clusters(remaining, seed=seed)

    def describe(part: pd.DataFrame, clusters: int | None = None) -> dict:
        info = {
            "rows": int(len(part)),
            "unique_group_ids": int(part["group_id"].nunique()),
            "sentiment": {k: int(v) for k, v in part["sentiment"].value_counts().items()},
            "script": {k: int(v) for k, v in part["script"].value_counts().items()},
        }
        if clusters is not None:
            info["clusters"] = int(clusters)
        return info

    # Count clusters per split directly from part IDs (deterministic, no overlap).
    cluster_sets = {
        name: set(remaining.loc[remaining["id"].isin(set(part["id"])), "cluster_id"])
        for name, part in parts.items()
    }

    summary = {
        "seed": seed,
        "method": (
            "Canonical source clusters (NepSee tweet_id, Romanized pairing, "
            "code-mixed source row, and merged exact-text group) split "
            "80/10/10, stratified by cluster majority sentiment."
        ),
        "inputs": {
            "rows": int(len(base)),
            "clusters": int(base["cluster_id"].nunique()),
            "group_ids": int(base["group_id"].nunique()),
        },
        "controlled": {
            "source_rows": int(len(source)),
            "source_groups": int(source["group_id"].nunique()),
            "source_identities": int(len(reserved_sids)),
            "triplet_rows": int(len(triplets)),
            "triplet_groups": int(triplets["group_id"].nunique()),
            "triplet_source_identities": int(len(triplet_sids)),
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
            "freeze_sha256": frozen["sha256"],
            "human_verified": bool(frozen.get("human_verified", False)),
        },
        "exclusions": {
            "reserved_source_cluster_rows": int(len(reserved_rows)),
            "reserved_source_cluster_ids": int(len(reserved_clusters)),
            "near_duplicate_rows": int(len(near_rows)),
            "near_duplicate_clusters": int(len(near_clusters)),
            "triplet_source_clusters_excluded": int(len(triplet_clusters)),
        },
        "remaining": {
            "rows": int(len(remaining)),
            "clusters": int(remaining["cluster_id"].nunique()),
            "group_ids": int(remaining["group_id"].nunique()),
        },
        "splits": {
            name: describe(parts[name], len(cluster_sets[name]))
            for name in ("train", "validation", "test")
        },
    }
    return parts, log, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the split CSVs, exclusion log and summary (dry run otherwise)",
    )
    args = parser.parse_args()

    parts, log, summary = rebuild(SEED)

    for name in ("train", "validation", "test"):
        info = summary["splits"][name]
        print(
            f"{name:10s} rows={info['rows']:5d} | clusters={info['clusters']:5d} | "
            f"groups={info['unique_group_ids']:5d} | "
            f"sentiment={info['sentiment']} | script={info['script']}"
        )
    exc = summary["exclusions"]
    print(
        f"excluded: reserved source clusters {exc['reserved_source_cluster_ids']} "
        f"({exc['reserved_source_cluster_rows']} rows) | "
        f"near-duplicate clusters {exc['near_duplicate_clusters']} "
        f"({exc['near_duplicate_rows']} rows) | "
        f"triplet source clusters excluded {exc['triplet_source_clusters_excluded']}"
    )
    print(
        f"remaining: {summary['remaining']['rows']} rows, "
        f"{summary['remaining']['clusters']} clusters"
    )

    if not args.apply:
        print("DRY RUN - re-run with --apply to rewrite splits and logs")
        return

    for name, path in SPLITS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        parts[name].to_csv(
            path, index=False, encoding="utf-8", lineterminator="\n"
        )
    EXCLUSIONS.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(
        EXCLUSIONS, index=False, encoding="utf-8", lineterminator="\n"
    )
    for name, path in SPLITS.items():
        summary["splits"][name]["sha256"] = sha256_file(path)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"WROTE {', '.join(str(p.relative_to(ROOT)) for p in SPLITS.values())}")
    print(f"WROTE {EXCLUSIONS.relative_to(ROOT)}")
    print(f"WROTE {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
