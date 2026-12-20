#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict leakage and integrity checks for train / validation / test.

Run from anywhere:

    python scripts/check_splits.py

Fails (exit code 1) if any of the following overlap between splits, with the
reserved controlled-evaluation source pool, or with the frozen controlled
triplets: row IDs, group IDs, source identities (NepSee tweet IDs, transliteration
pairs, code-mixed rows), or normalised texts.  It also fails on duplicate rows
inside a split, a mismatched frozen-triplet hash, or any near-duplicate
(char 3-5-gram TF-IDF cosine >= 0.85) of the controlled source/triplets.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import sha256_file  # noqa: E402
from src.split_utils import (  # noqa: E402
    NEAR_DUPLICATE_THRESHOLD,
    identity_kind,
    load_tweet_map,
    max_cosine_similarity,
    normalize_text,
    source_identity,
)

SPLIT_NAMES = ["train", "validation", "test"]
PAIRS = [("train", "validation"), ("train", "test"), ("validation", "test")]
SPLIT_PATHS = {name: ROOT / f"data/splits/{name}.csv" for name in SPLIT_NAMES}
RAW_NEPSEE = ROOT / "data/raw/nepsee.csv"
SOURCE = ROOT / "data/controlled/cross_script_source.csv"
TRIPLETS = ROOT / "data/controlled/cross_script_triplets_final.csv"
FROZEN = ROOT / "data/controlled/FROZEN.json"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main() -> int:
    bad = 0
    tweet_map = load_tweet_map(RAW_NEPSEE)
    splits = {name: read_csv(path) for name, path in SPLIT_PATHS.items()}
    source = read_csv(SOURCE)
    triplets = read_csv(TRIPLETS)

    required = {"id", "group_id", "text", "sentiment", "script"}
    for name, df in splits.items():
        missing = required - set(df.columns)
        if missing:
            print(f"ERROR {name} missing columns: {sorted(missing)}")
            return 1

    for name, df in splits.items():
        try:
            df["source_id"] = [
                source_identity(rid, tweet_map) for rid in df["id"]
            ]
        except ValueError as exc:
            print(f"ERROR {name}: {exc}")
            return 1
        df["norm_text"] = df["text"].map(normalize_text)
        id_dups = int(df["id"].duplicated().sum())
        text_dups = int(df["norm_text"].duplicated().sum())
        empty = int((df["text"].str.strip() == "").sum())
        print(
            f"{name:10s}: rows {len(df):5d} | duplicate ids {id_dups} | "
            f"duplicate texts inside {text_dups} | empty texts {empty}"
        )
        bad += id_dups + text_dups + empty

    ids = {k: set(v["id"]) for k, v in splits.items()}
    groups = {k: set(v["group_id"]) for k, v in splits.items()}
    texts = {k: set(v["norm_text"]) for k, v in splits.items()}
    sources = {k: set(v["source_id"]) for k, v in splits.items()}

    for a, b in PAIRS:
        overlap_ids = len(ids[a] & ids[b])
        overlap_groups = len(groups[a] & groups[b])
        overlap_texts = len(texts[a] & texts[b])
        overlap_sources = sources[a] & sources[b]
        by_kind = {
            kind: len([s for s in overlap_sources if identity_kind(s) == kind])
            for kind in ("tweet", "pair", "code")
        }
        print(
            f"{a}/{b}: shared ids = {overlap_ids} | shared groups = {overlap_groups} | "
            f"shared texts = {overlap_texts} | shared source identities = "
            f"{len(overlap_sources)} (tweets={by_kind['tweet']}, "
            f"pairs={by_kind['pair']}, code={by_kind['code']})"
        )
        bad += overlap_ids + overlap_groups + overlap_texts + len(overlap_sources)

    source["source_id"] = [
        source_identity(rid, tweet_map) for rid in source["id"]
    ]
    source["norm_text"] = source["text"].map(normalize_text)
    src_ids = set(source["id"])
    src_groups = set(source["group_id"])
    src_texts = set(source["norm_text"])
    src_sources = set(source["source_id"])

    for name in SPLIT_NAMES:
        gi = len(src_ids & ids[name])
        gg = len(src_groups & groups[name])
        gt = len(src_texts & texts[name])
        gs = len(src_sources & sources[name])
        print(
            f"controlled_source/{name}: shared ids = {gi} | shared groups = {gg} | "
            f"shared source identities = {gs} | shared texts = {gt}"
        )
        bad += gi + gg + gs + gt

    triplets["norm_text"] = triplets["text"].map(normalize_text)
    trip_groups = set(triplets["group_id"])
    trip_texts = set(triplets["norm_text"])
    trip_sources = set(source.loc[source["group_id"].isin(trip_groups), "source_id"])
    print(
        f"controlled triplets: {len(triplets)} rows | {len(trip_groups)} groups | "
        f"{len(trip_sources)} source identities"
    )
    for name in SPLIT_NAMES:
        gg = len(trip_groups & groups[name])
        gt = len(trip_texts & texts[name])
        gs = len(trip_sources & sources[name])
        print(
            f"controlled_triplets/{name}: shared groups = {gg} | "
            f"shared source identities = {gs} | shared texts = {gt}"
        )
        bad += gg + gs + gt

    if FROZEN.exists():
        frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
        actual = sha256_file(TRIPLETS)
        ok = actual == frozen.get("sha256")
        print(f"frozen triplet SHA-256 matches: {ok}")
        bad += 0 if ok else 1

    candidates = pd.concat(
        [splits[name].assign(_split=name) for name in SPLIT_NAMES],
        ignore_index=True,
    )
    reference_texts = source["text"].tolist() + triplets["text"].tolist()
    max_sim = max_cosine_similarity(candidates["text"].tolist(), reference_texts)
    candidates["_max_controlled_cosine"] = max_sim
    near_threshold = NEAR_DUPLICATE_THRESHOLD
    for name in SPLIT_NAMES:
        sub = candidates[candidates["_split"] == name]
        hits = sub[sub["_max_controlled_cosine"] >= near_threshold]
        max_score = float(sub["_max_controlled_cosine"].max()) if len(sub) else 0.0
        print(
            f"near_duplicate_controlled/{name}: max cosine = {max_score:.4f} | "
            f"rows >= {near_threshold:.2f} = {len(hits)}"
        )
        for _, row in hits.head(5).iterrows():
            print(
                f"  HIT {row['id']} split={name} cosine={row['_max_controlled_cosine']:.4f}"
            )
        bad += len(hits)

    print("RESULT:", "CLEAN" if bad == 0 else f"PROBLEMS FOUND ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
