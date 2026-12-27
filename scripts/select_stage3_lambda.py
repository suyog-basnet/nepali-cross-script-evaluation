# -*- coding: utf-8 -*-
"""Select the Stage 3 consistency lambda using validation metrics only.

Usage (from repo root):
    python scripts/select_stage3_lambda.py \
        --results-dir results/stage3/dl \
        --out results/stage3/lambda_tuning.csv \
        --best-out results/stage3/best_lambda.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage3_consistency import summarize_validation_lambda_results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/stage3/dl")
    parser.add_argument("--out", default="results/stage3/lambda_tuning.csv")
    parser.add_argument("--best-out", default="results/stage3/best_lambda.json")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    table, best = summarize_validation_lambda_results(results_dir)
    if table.empty:
        raise SystemExit(f"No Stage 3 runs with config.json/metrics.json found in {results_dir}")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)

    best_path = Path(args.best_out)
    if not best_path.is_absolute():
        best_path = ROOT / best_path
    best_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")

    print(table.to_string(index=False))
    print(
        f"Best validation run: {best['run_key']} "
        f"(lambda={best['consistency_lambda']}, val_macro_f1={best['val_macro_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
