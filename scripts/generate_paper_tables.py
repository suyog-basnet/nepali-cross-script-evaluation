# -*- coding: utf-8 -*-
"""
Generate Tier 3 paper comparison tables, disaggregated test source breakdown,
statistical significance tests (McNemar + paired bootstrap 95% CIs), and
multi-seed aggregation tables in results/comparison/.

Usage (from repo root):
    python scripts/generate_paper_tables.py
    python scripts/generate_paper_tables.py --n-bootstrap 5000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import load_splits_and_triplets
from src.paper_eval import (
    aggregate_multiseed_tables,
    build_disaggregated_source_table,
    build_overall_and_per_script_tables,
    compute_significance_tests,
    discover_model_runs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Tier 3 paper comparison, disaggregation, and significance tables."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
        help="Root results directory (default: results/).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/comparison",
        help="Output directory for comparison tables (default: results/comparison/).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="Number of paired bootstrap resamples (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for paired bootstrap (default: 42).",
    )
    args = parser.parse_args(argv)
    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be >= 100")
    return args


def generate_all_tables(
    *,
    root: Path = ROOT,
    results_dir: Path | None = None,
    out_dir: Path | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Path]:
    res_dir = results_dir or (root / "results")
    cmp_dir = out_dir or (res_dir / "comparison")
    cmp_dir.mkdir(parents=True, exist_ok=True)

    _, _, _, triplets_df = load_splits_and_triplets(root)
    runs = discover_model_runs(res_dir, triplets_df)
    if not runs:
        raise RuntimeError(f"No model runs found under {res_dir}")

    overall_df, per_script_df = build_overall_and_per_script_tables(runs)
    disagg_df = build_disaggregated_source_table(runs, triplets_df)
    sig_df, sig_json = compute_significance_tests(
        runs, n_bootstrap=n_bootstrap, seed=seed
    )
    multiseed_df = aggregate_multiseed_tables(overall_df)

    paths = {
        "overall": cmp_dir / "model_comparison_overall.csv",
        "per_script": cmp_dir / "model_comparison_per_script.csv",
        "disaggregated": cmp_dir / "test_disaggregated_by_source.csv",
        "significance_csv": cmp_dir / "significance_tests.csv",
        "significance_json": cmp_dir / "significance_tests.json",
        "multiseed": cmp_dir / "model_comparison_multiseed.csv",
    }

    overall_df.to_csv(paths["overall"], index=False)
    per_script_df.to_csv(paths["per_script"], index=False)
    disagg_df.to_csv(paths["disaggregated"], index=False)
    sig_df.to_csv(paths["significance_csv"], index=False)
    paths["significance_json"].write_text(
        json.dumps(sig_json, indent=2), encoding="utf-8"
    )
    multiseed_df.to_csv(paths["multiseed"], index=False)
    return paths


def main() -> None:
    args = parse_args()
    paths = generate_all_tables(
        root=ROOT,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print("Generated Tier 3 paper tables:")
    for key, path in paths.items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
