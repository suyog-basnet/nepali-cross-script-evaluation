# -*- coding: utf-8 -*-
"""Build Stage 2 real Romanized/code-mixed data and train-only augmentation.

This script reads the external Stage 2 raw downloads under ``data/stage2/raw``
and the frozen baseline train split, then writes processed artifacts under
``data/stage2/processed``.  It never modifies ``data/splits`` or
``data/controlled``.

Usage (from repo root):
    .venv/bin/python scripts/build_stage2_dataset.py
    .venv/bin/python scripts/build_stage2_dataset.py --include-weak
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.cross_script_eval import sha256_file  # noqa: E402
from src.split_utils import NEAR_DUPLICATE_THRESHOLD  # noqa: E402
from src.stage2_data import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_SPELLING_TOKEN_PROB,
    DEFAULT_TRANSLIT_VARIANTS,
    build_pair_table,
    build_stage2_train_bundles,
    filter_and_deduplicate_external,
    load_external_sources,
    load_reference_texts,
    write_stage2_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for train-only augmentation and synthetic pairs.",
    )
    parser.add_argument(
        "--translit-variants",
        type=int,
        default=DEFAULT_TRANSLIT_VARIANTS,
        help="Number of stochastic Devanagari->Romanized variants per row.",
    )
    parser.add_argument(
        "--spelling-token-prob",
        type=float,
        default=DEFAULT_SPELLING_TOKEN_PROB,
        help="Per-token probability of applying a Romanized spelling variant.",
    )
    parser.add_argument(
        "--spelling-variants",
        type=int,
        default=1,
        help="Number of spelling-variant copies of Romanized/code-mixed rows.",
    )
    parser.add_argument(
        "--include-weak",
        action="store_true",
        help=(
            "Include optional silver/weak external sources (Unicorn silver, "
            "Kaggle) in the training bundle. Off by default."
        ),
    )
    parser.add_argument(
        "--skip-near-dup",
        action="store_true",
        help="Debug only: skip expensive char n-gram near-duplicate filtering.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = ROOT
    raw_dir = root / "data/stage2/raw"
    frozen_json = json.loads(
        (root / "data/controlled/FROZEN.json").read_text(encoding="utf-8")
    )
    frozen_before = sha256_file(root / "data/controlled/cross_script_triplets_final.csv")
    if frozen_before != frozen_json["sha256"]:
        raise SystemExit("Frozen triplet hash changed before Stage 2 build; aborting.")

    split_hashes_before = {
        name: sha256_file(root / f"data/splits/{name}.csv")
        for name in ("train", "validation", "test")
    }

    eval_refs, train_refs = load_reference_texts(root)
    external_raw = load_external_sources(raw_dir)
    external, exclusions, external_stats = filter_and_deduplicate_external(
        external_raw,
        eval_reference_texts=eval_refs,
        train_reference_texts=train_refs,
        near_threshold=1e9 if args.skip_near_dup else NEAR_DUPLICATE_THRESHOLD,
    )
    if not args.skip_near_dup and "max_eval_cosine" in external.columns:
        external["max_eval_cosine"] = external["max_eval_cosine"].astype(float)
        external["max_train_cosine"] = external["max_train_cosine"].astype(float)
    else:
        external["max_eval_cosine"] = 0.0
        external["max_train_cosine"] = 0.0

    train_df = pd.read_csv(root / "data/splits/train.csv")
    train_real, train_augmented, augmentation_stats = build_stage2_train_bundles(
        train_df,
        external,
        seed=args.seed,
        num_translit_variants=args.translit_variants,
        spelling_token_prob=args.spelling_token_prob,
        spelling_num_variants=args.spelling_variants,
        include_weak=args.include_weak,
    )
    pairs, pair_stats = build_pair_table(train_real, seed=args.seed)

    summary = write_stage2_outputs(
        root,
        external,
        exclusions,
        train_real,
        train_augmented,
        pairs,
        external_stats,
        augmentation_stats,
        pair_stats,
    )

    # Re-verify split/frozen immutability after writing.
    frozen_after = sha256_file(root / "data/controlled/cross_script_triplets_final.csv")
    split_hashes_after = {
        name: sha256_file(root / f"data/splits/{name}.csv")
        for name in ("train", "validation", "test")
    }
    if frozen_after != frozen_before or split_hashes_after != split_hashes_before:
        raise SystemExit("Input splits or frozen triplets changed during Stage 2 build!")

    print("Stage 2 dataset build complete.")
    print(
        json.dumps(
            {
                "external_kept_rows": summary["external"]["kept_rows"],
                "external_default_include_rows": summary["external"][
                    "default_include_rows"
                ],
                "external_kept_by_source": summary["external"]["kept_rows_by_source"],
                "external_excluded_by_reason": summary["external"][
                    "excluded_rows_by_reason"
                ],
                "train_real_rows": summary["augmentation"]["train_real_rows"],
                "translit_rows": summary["augmentation"]["translit_rows"],
                "spelling_rows": summary["augmentation"]["spelling_rows"],
                "augmented_total_rows": summary["augmentation"]["augmented_total_rows"],
                "pairs": summary["pairs"],
                "integrity_checks_all_pass": all(
                    summary["integrity_checks"].values()
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
