#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 6 final evaluation on the frozen, human-reviewed Stage 5 set.

The script refuses provisional/unfrozen Stage 5 data.  It evaluates saved
predictions/probabilities (``--pred-dir``) or runs inference from frozen
checkpoints (HuggingFace or BiLSTM) and applies the fixed Stage 4 ensemble
weights/calibration without any tuning on Stage 5.

Usage (from repo root, after Stage 5 human review and finalize):
    python scripts/stage6_evaluate.py --out-dir results/stage6
    python scripts/stage6_evaluate.py --pred-dir path/to/stage5_predictions \
        --models muril_translit xlmr_translit \
        --stage4-config results/stage4/selected_config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_script_eval import PROB_COLS, sha256_file  # noqa: E402
from src.stage4_ensemble import (  # noqa: E402
    probs_to_labels,
    validate_and_normalize_probs,
)
from src.stage6_eval import (  # noqa: E402
    Stage5AlignmentError,
    Stage5FrozenError,
    bootstrap_stage6_group_metrics,
    build_stage4_ensemble_predictions,
    evaluate_stage6_predictions,
    load_frozen_stage5,
    load_stage4_selected_config,
    load_stage6_prediction_csv,
    paired_stage6_significance,
    resolve_prediction_path,
    validate_stage6_prediction_frame,
)
from src.stage5_eval import SCRIPTS  # noqa: E402

DISPLAY_NAMES = {
    "bilstm": "BiLSTM",
    "bilstm_bpe": "BiLSTM-BPE",
    "muril": "MuRIL",
    "xlmr": "XLM-R",
    "muril_translit": "MuRIL + Translit",
    "xlmr_translit": "XLM-R + Translit",
    "muril_consistency_l1": "MuRIL + Consistency (L1)",
    "xlmr_consistency_l1": "XLM-R + Consistency (L1)",
    "muril_translit_tuned": "MuRIL + Translit (Tuned)",
    "muril_s3_consistency_l0.5": "Stage 3 MuRIL (lambda=0.5)",
    "ensemble_neural": "Ensemble (Neural, existing)",
    "ensemble_tier2_all": "Ensemble (All, existing)",
    "stage4_selected": "Stage 4 Ensemble (selected)",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Model run keys to evaluate. If omitted, uses Stage 4 ensemble members "
            "from --stage4-config."
        ),
    )
    parser.add_argument(
        "--pred-dir",
        default="",
        help=(
            "Directory containing precomputed Stage 5 predictions. Files may be "
            "<model>.csv, <model>_stage5.csv, or <model>/stage5_predictions.csv."
        ),
    )
    parser.add_argument(
        "--stage4-config",
        default="results/stage4/selected_config.json",
        help="Fixed Stage 4 selected ensemble configuration (weights + calibration).",
    )
    parser.add_argument(
        "--skip-stage4-ensemble",
        action="store_true",
        help="Do not construct/evaluate the Stage 4 ensemble.",
    )
    parser.add_argument(
        "--reference-model",
        default="",
        help="Reference model key for paired significance tests (default: Stage 4 ensemble).",
    )
    parser.add_argument("--stage5-dir", default="data/stage5")
    parser.add_argument("--out-dir", default="results/stage6")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument(
        "--device", choices=["auto", "cuda", "mps", "cpu"], default="auto"
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Require precomputed files in --pred-dir; never load checkpoints.",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.max_len < 1:
        parser.error("--max-len must be >= 1")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be >= 1")
    return args


def _resolve(path: str | Path, root: Path = ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def _rel(path: Path, root: Path = ROOT) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _load_run_config(run_key: str, root: Path = ROOT) -> tuple[dict[str, Any], Path | None]:
    for relative in (Path("results/dl") / run_key, Path("results/stage3/dl") / run_key):
        path = root / relative / "config.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), path
    return {}, None


def _display_name(run_key: str, config: dict[str, Any] | None = None) -> str:
    if run_key in DISPLAY_NAMES:
        return DISPLAY_NAMES[run_key]
    if config and config.get("model") and str(config["model"]) != run_key:
        return str(config["model"])
    return run_key


def _resolve_checkpoint_dir(
    run_key: str,
    config_path: Path | None,
    checkpoint_root: Path,
    root: Path = ROOT,
) -> Path | None:
    candidates: list[Path] = []
    if config_path is not None and "stage3" in config_path.parts:
        candidates.append(checkpoint_root / "stage3" / run_key)
        candidates.append(root / "checkpoints/stage3" / run_key)
    candidates.extend(
        [
            checkpoint_root / run_key,
            root / "checkpoints" / run_key,
            root / "checkpoints/stage3" / run_key,
        ]
    )
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "config.json").exists() or (candidate / "best.pt").exists():
            return candidate
    return None


def _resolve_device(name: str):
    import torch

    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        return torch.device("cuda")
    if name == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise SystemExit("MPS requested but not available")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _infer_hf_checkpoint_probs(
    checkpoint_dir: Path,
    stage5_df: pd.DataFrame,
    config: dict[str, Any],
    args: argparse.Namespace,
) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.train_transformer import SentimentDataset, predict_probs_loader
    from src.normalization import normalize_texts

    device = _resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    texts = stage5_df["text"].astype(str).tolist()
    if bool(config.get("normalize", False)):
        texts = normalize_texts(texts)
    max_len = int(config.get("max_len", args.max_len) or args.max_len)
    dataset = SentimentDataset(
        texts,
        [0] * len(texts),
        tokenizer,
        max_len,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    _, probs = predict_probs_loader(
        model, loader, device, device.type == "cuda"
    )
    return validate_and_normalize_probs(probs, name=str(checkpoint_dir))


def _infer_bilstm_checkpoint_probs(
    checkpoint_dir: Path,
    stage5_df: pd.DataFrame,
    config: dict[str, Any],
    args: argparse.Namespace,
) -> np.ndarray:
    import torch
    from tokenizers import Tokenizer
    from torch.utils.data import DataLoader

    from scripts.train_bilstm import (
        BiLSTMClassifier,
        BiLSTMTokenizer,
        TextDataset,
        collate_batch,
        predict_probs_loader,
    )

    device = _resolve_device(args.device)
    mode = str(config.get("tokenizer") or "bpe")
    normalize = bool(config.get("normalize", mode == "bpe"))
    if mode == "bpe":
        bpe = Tokenizer.from_file(str(checkpoint_dir / "tokenizer.json"))
        tokenizer = BiLSTMTokenizer("bpe", normalize=normalize, bpe_tokenizer=bpe)
    else:
        vocab_path = checkpoint_dir / "vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"Missing BiLSTM vocab file: {vocab_path}")
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        tokenizer = BiLSTMTokenizer(
            mode,
            normalize=normalize,
            vocab=vocab,
            ngram_n=int(config.get("ngram_n") or 3),
        )
    model = BiLSTMClassifier(
        vocab_size=tokenizer.vocab_size,
        embed_dim=int(config.get("embed_dim", 128)),
        hidden_dim=int(config.get("hidden_dim", 128)),
        padding_idx=tokenizer.pad_id,
    ).to(device)
    state = torch.load(checkpoint_dir / "best.pt", map_location=device)
    model.load_state_dict(state)
    texts = stage5_df["text"].astype(str).tolist()
    max_len = int(config.get("max_len", args.max_len) or args.max_len)
    dataset = TextDataset(texts, [0] * len(texts), tokenizer, max_len)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    _, probs = predict_probs_loader(model, loader, device)
    return validate_and_normalize_probs(probs, name=str(checkpoint_dir))


def load_or_compute_stage5_predictions(
    run_key: str,
    stage5_df: pd.DataFrame,
    args: argparse.Namespace,
    *,
    root: Path = ROOT,
) -> tuple[pd.DataFrame, np.ndarray | None, str]:
    pred_path = resolve_prediction_path(
        _resolve(args.pred_dir, root) if args.pred_dir else None, run_key
    )
    if pred_path is not None:
        aligned, probs = load_stage6_prediction_csv(pred_path, stage5_df)
        return aligned, probs, f"pred_file:{_rel(pred_path, root)}"

    if args.skip_inference:
        raise SystemExit(
            f"No Stage 5 prediction file for '{run_key}' in {args.pred_dir!r} and "
            "--skip-inference was set. Expected one of: "
            f"{run_key}.csv, {run_key}_stage5.csv, {run_key}/stage5_predictions.csv"
        )

    config, config_path = _load_run_config(run_key, root=root)
    checkpoint_root = _resolve(args.checkpoint_root, root)
    checkpoint_dir = _resolve_checkpoint_dir(
        run_key, config_path, checkpoint_root, root=root
    )
    if checkpoint_dir is None:
        raise SystemExit(
            f"No checkpoint or precomputed predictions found for '{run_key}'. "
            f"Looked in {checkpoint_root} and {args.pred_dir!r}."
        )
    is_bilstm = "tokenizer" in config or run_key.startswith("bilstm")
    if is_bilstm:
        probs = _infer_bilstm_checkpoint_probs(
            checkpoint_dir, stage5_df, config, args
        )
    else:
        probs = _infer_hf_checkpoint_probs(
            checkpoint_dir, stage5_df, config, args
        )

    pred_df = pd.DataFrame(
        {
            "group_id": stage5_df["group_id"].astype(str).to_numpy(),
            "script": stage5_df["script"].astype(str).to_numpy(),
            "predicted_sentiment": probs_to_labels(probs),
        }
    )
    for idx, col in enumerate(PROB_COLS):
        pred_df[col] = probs[:, idx]
    aligned, aligned_probs = validate_stage6_prediction_frame(pred_df, stage5_df)
    return aligned, aligned_probs, f"checkpoint:{_rel(checkpoint_dir, root)}"


def _comparison_row(
    run_key: str,
    display_name: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    overall = metrics["overall"]
    cons = metrics["consistency"]
    per_script = metrics["per_script"]
    prob = metrics.get("probability")
    row = {
        "Model": display_name,
        "Run Key": run_key,
        "Stage5 Accuracy": round(float(overall["accuracy"]), 4),
        "Stage5 Macro-F1": round(float(overall["macro_f1"]), 4),
        "Devanagari Macro-F1": round(
            float(per_script["devanagari"]["macro_f1"]), 4
        ),
        "Romanized Macro-F1": round(
            float(per_script["romanized"]["macro_f1"]), 4
        ),
        "Code-Mixed Macro-F1": round(
            float(per_script["code_mixed"]["macro_f1"]), 4
        ),
        "3-Way Agreement": round(
            float(cons["three_way_agreement_rate"]), 4
        ),
        "3-Way Flip Rate": round(float(cons["three_way_flip_rate"]), 4),
        "All-3-Correct": round(
            float(cons["all_three_correct_consistency"]), 4
        ),
        "Log Loss": round(float(prob["log_loss"]), 4) if prob else np.nan,
        "Brier Score": round(float(prob["brier_score"]), 4) if prob else np.nan,
        "ECE": round(float(prob["expected_calibration_error"]), 4)
        if prob
        else np.nan,
        "Mean Confidence": round(float(prob["mean_confidence"]), 4)
        if prob
        else np.nan,
    }
    return row


def _per_script_rows(
    run_key: str, display_name: str, metrics: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for script in SCRIPTS:
        m = metrics["per_script"][script]
        rows.append(
            {
                "Model": display_name,
                "Run Key": run_key,
                "Script": script,
                "N": int(m["n"]),
                "Accuracy": round(float(m["accuracy"]), 4),
                "Macro Precision": round(float(m["macro_precision"]), 4),
                "Macro Recall": round(float(m["macro_recall"]), 4),
                "Macro F1": round(float(m["macro_f1"]), 4),
            }
        )
    return rows


def _per_label_rows(
    run_key: str, display_name: str, metrics: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for label, m in metrics["per_label"].items():
        rows.append(
            {
                "Model": display_name,
                "Run Key": run_key,
                "Label": label,
                "Precision": round(float(m["precision"]), 4),
                "Recall": round(float(m["recall"]), 4),
                "F1": round(float(m["f1"]), 4),
                "Support": int(m["support"]),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = ROOT

    stage5_df, frozen_info = load_frozen_stage5(
        root, args.stage5_dir, verify_leakage=True
    )

    selected_config: dict[str, Any] | None = None
    stage4_config_path: Path | None = None
    ensemble_key = "stage4_selected"
    ensemble_members: list[str] = []
    if not args.skip_stage4_ensemble:
        stage4_config_path = _resolve(args.stage4_config, root)
        selected_config = load_stage4_selected_config(stage4_config_path)
        ensemble_key = str(selected_config.get("run_key") or "stage4_selected")
        ensemble_members = list(selected_config["members"])

    model_keys: list[str] = list(args.models or [])
    for member in ensemble_members:
        if member not in model_keys:
            model_keys.append(member)
    if not model_keys:
        raise SystemExit(
            "No models specified. Pass --models and/or provide --stage4-config."
        )

    preds_by_model: dict[str, pd.DataFrame] = {}
    probs_by_model: dict[str, np.ndarray | None] = {}
    sources: dict[str, str] = {}
    configs_by_model: dict[str, dict[str, Any]] = {}
    for run_key in model_keys:
        aligned, probs, source = load_or_compute_stage5_predictions(
            run_key, stage5_df, args, root=root
        )
        preds_by_model[run_key] = aligned
        probs_by_model[run_key] = probs
        sources[run_key] = source
        config, _ = _load_run_config(run_key, root=root)
        configs_by_model[run_key] = config

    if selected_config is not None:
        missing_probs = [
            m for m in ensemble_members if probs_by_model.get(m) is None
        ]
        if missing_probs:
            raise SystemExit(
                "Stage 4 ensemble requires probabilities for members: "
                f"{missing_probs}. Add prob_negative/prob_neutral/prob_positive "
                "columns to precomputed prediction files or allow checkpoint inference."
            )
        ens_pred, ens_probs, _ = build_stage4_ensemble_predictions(
            stage5_df,
            {m: probs_by_model[m] for m in ensemble_members if probs_by_model[m] is not None},
            selected_config,
        )
        for idx, col in enumerate(PROB_COLS):
            ens_pred[col] = ens_probs[:, idx]
        aligned_ens, aligned_ens_probs = validate_stage6_prediction_frame(
            ens_pred, stage5_df
        )
        preds_by_model[ensemble_key] = aligned_ens
        probs_by_model[ensemble_key] = aligned_ens_probs
        sources[ensemble_key] = f"stage4_config:{_rel(stage4_config_path, root)}"
        configs_by_model[ensemble_key] = selected_config

    display_names = {
        key: _display_name(key, configs_by_model.get(key))
        for key in preds_by_model
    }
    if selected_config is not None and ensemble_key in display_names:
        display_names[ensemble_key] = str(
            selected_config.get("model", "Stage 4 Ensemble (selected)")
        )

    metrics_by_model: dict[str, dict[str, Any]] = {}
    for key in preds_by_model:
        metrics, aligned_eval, probs_eval = evaluate_stage6_predictions(
            stage5_df, preds_by_model[key]
        )
        metrics_by_model[key] = metrics
        preds_by_model[key] = aligned_eval
        probs_by_model[key] = probs_eval

    out_dir = _resolve(args.out_dir, root)
    predictions_dir = out_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    for key, aligned in preds_by_model.items():
        save_df = aligned.copy()
        save_df.insert(0, "model", display_names[key])
        save_df.to_csv(predictions_dir / f"{key}.csv", index=False)

    comparison_rows = [
        _comparison_row(key, display_names[key], metrics_by_model[key])
        for key in preds_by_model
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(out_dir / "stage6_comparison.csv", index=False)

    per_script_rows: list[dict[str, Any]] = []
    per_label_rows: list[dict[str, Any]] = []
    for key in preds_by_model:
        per_script_rows.extend(
            _per_script_rows(key, display_names[key], metrics_by_model[key])
        )
        per_label_rows.extend(
            _per_label_rows(key, display_names[key], metrics_by_model[key])
        )
    pd.DataFrame(per_script_rows).to_csv(
        out_dir / "stage6_per_script.csv", index=False
    )
    pd.DataFrame(per_label_rows).to_csv(
        out_dir / "stage6_per_label.csv", index=False
    )

    bootstrap_rows: list[dict[str, Any]] = []
    for key in preds_by_model:
        rows = bootstrap_stage6_group_metrics(
            stage5_df,
            preds_by_model[key],
            n_boot=args.bootstrap_samples,
            seed=args.seed,
        )
        for row in rows:
            row = {"model": key, "model_name": display_names[key], **row}
            bootstrap_rows.append(row)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(out_dir / "stage6_bootstrap_ci.csv", index=False)

    if args.reference_model:
        reference_key = args.reference_model
        if reference_key not in preds_by_model:
            raise SystemExit(
                f"--reference-model '{reference_key}' is not among evaluated models"
            )
    elif ensemble_key in preds_by_model:
        reference_key = ensemble_key
    else:
        reference_key = next(iter(preds_by_model))

    significance_df = paired_stage6_significance(
        preds_by_model,
        stage5_df,
        reference_key=reference_key,
        n_boot=args.bootstrap_samples,
        seed=args.seed,
    )
    if not significance_df.empty:
        significance_df["model_name"] = significance_df["model"].map(display_names)
        significance_df["reference_name"] = significance_df["reference"].map(
            display_names
        )
        significance_df.to_csv(out_dir / "stage6_significance.csv", index=False)
    else:
        significance_df.to_csv(out_dir / "stage6_significance.csv", index=False)

    stage5_info = {
        "file": _rel(Path(frozen_info["resolved_file"]), root),
        "frozen_file": _rel(Path(frozen_info["resolved_frozen"]), root),
        "sha256": frozen_info["actual_sha256"],
        "groups": frozen_info.get("groups"),
        "sentences": frozen_info.get("sentences"),
        "human_verified": True,
        "frozen": True,
        "provisional": False,
        "controlled_source_frozen_sha256": frozen_info[
            "controlled_actual_sha256"
        ],
    }
    stage4_info: dict[str, Any] | None = None
    if selected_config is not None and stage4_config_path is not None:
        stage4_info = {
            "path": _rel(stage4_config_path, root),
            "sha256": sha256_file(stage4_config_path),
            "run_key": ensemble_key,
            "model": selected_config.get("model"),
            "selection_split": selected_config.get("selection_split"),
            "members": list(selected_config["members"]),
            "weights": selected_config["weights"],
            "calibration": selected_config.get("calibration"),
            "calibration_fitted_on": selected_config.get("calibration_fitted_on"),
        }

    config_record = {
        "stage": 6,
        "evaluation_set": "frozen_independent_stage5_human_verified",
        "no_tuning_on_stage5": True,
        "stage5": stage5_info,
        "stage4_fixed_config": stage4_info,
        "models": {
            key: {
                "display_name": display_names[key],
                "source": sources[key],
                "has_probabilities": probs_by_model[key] is not None,
            }
            for key in preds_by_model
        },
        "reference_model": reference_key,
        "bootstrap": {
            "samples": int(args.bootstrap_samples),
            "seed": int(args.seed),
        },
    }
    (out_dir / "stage6_config.json").write_text(
        json.dumps(config_record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    metrics_payload = {
        "stage": 6,
        "evaluation_set": "frozen_independent_stage5_human_verified",
        "no_tuning_on_stage5": True,
        "stage5": stage5_info,
        "models": {
            key: {
                "display_name": display_names[key],
                **metrics_by_model[key],
            }
            for key in preds_by_model
        },
        "significance_reference": reference_key,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        "Stage 6 evaluation on frozen human-verified Stage 5 "
        f"({len(stage5_df)} sentences, sha256={frozen_info['actual_sha256'][:12]}...)"
    )
    for row in comparison_rows:
        print(
            f"  {row['Model']}: Acc={row['Stage5 Accuracy']:.4f} | "
            f"Macro-F1={row['Stage5 Macro-F1']:.4f} | "
            f"3-way agreement={row['3-Way Agreement']:.4f} | "
            f"All-3-correct={row['All-3-Correct']:.4f}"
        )
    print(f"Artifacts written to {_rel(out_dir, root)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Stage5FrozenError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    except Stage5AlignmentError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
