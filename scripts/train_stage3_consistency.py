# -*- coding: utf-8 -*-
"""Stage 3: three-way JS consistency training on Stage 2 train-only data.

Separate from the baseline training script so existing splits, baseline
results and ``scripts/train_transformer.py`` remain untouched.  Each Stage 2
Devanagari/Romanized pair contributes three aligned views:

    Devanagari source  |  paired Romanized text  |  train-only translit variant

Cross-entropy is applied to every view and a generalized three-way
Jensen--Shannon divergence penalty (lambda in [0.1, 2.0]) is applied to the
three predicted distributions.  Validation is used for early stopping and
lambda tuning; the frozen 68 triplets are evaluated only after training and
are never used to build records or select lambda.

Usage (from repo root, GPU recommended):
    python scripts/train_stage3_consistency.py --model muril --consistency-lambda 1.0
    python scripts/train_stage3_consistency.py --model xlmr --consistency-lambda 0.5
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_transformer import (
    BucketedBatchSampler,
    SentimentDataset,
    compute_ce_loss,
    predict_probs_loader,
    set_seed,
)
from src.cross_script_eval import (
    ID2LABEL,
    LABEL2ID,
    evaluate_split,
    load_splits_and_triplets,
    save_model_outputs,
    sha256_file,
)
from src.normalization import normalize_texts
from src.stage3_consistency import (
    LAMBDA_MAX,
    LAMBDA_MIN,
    STAGE2_AUGMENTED_PATH,
    STAGE2_PAIRS_PATH,
    VIEW_COUNT,
    build_three_view_records,
    js_divergence_three_views,
    load_stage3_inputs,
    validate_stage3_training_inputs,
)

MODEL_ALIASES = {
    "xlmr": ("XLM-R", "xlm-roberta-base"),
    "xlmr-large": ("XLM-R-Large", "xlm-roberta-large"),
    "muril": ("MuRIL", "google/muril-base-cased"),
    "indicbertv2": ("IndicBERTv2", "ai4bharat/IndicBERTv2-MLM-Sam-TLM"),
    "nepberta": ("NepBERTa", "NepBERTa/NepBERTa"),
}


class ThreeViewSentimentDataset(Dataset):
    """Three views for paired records; one view for unpaired records."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer,
        max_len: int,
        dynamic_padding: bool = False,
    ):
        self.dynamic_padding = dynamic_padding
        self.texts0 = [str(r.get("text", "")) for r in records]
        self.texts1 = [str(r.get("pair_text", "")) for r in records]
        self.texts2 = [str(r.get("third_text", "")) for r in records]
        self.encodings = self._encode(tokenizer, self.texts0, max_len, dynamic_padding)
        self.encodings1 = self._encode(tokenizer, self.texts1, max_len, dynamic_padding)
        self.encodings2 = self._encode(tokenizer, self.texts2, max_len, dynamic_padding)
        self.has_triplet = torch.tensor(
            [bool(r.get("has_triplet", False)) for r in records], dtype=torch.bool
        )
        self.labels = torch.tensor(
            [LABEL2ID[str(r["sentiment"])] for r in records], dtype=torch.long
        )
        self.lengths = (
            [len(ids) for ids in self.encodings["input_ids"]] if dynamic_padding else None
        )

    @staticmethod
    def _encode(tokenizer, texts: list[str], max_len: int, dynamic_padding: bool):
        if dynamic_padding:
            return tokenizer(
                texts,
                truncation=True,
                padding=False,
                max_length=max_len,
            )
        return tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def _get_item(self, idx: int, prefix: str, enc) -> dict[str, torch.Tensor]:
        if self.dynamic_padding:
            return {
                f"{prefix}{key}": torch.tensor(value[idx], dtype=torch.long)
                for key, value in enc.items()
            }
        return {f"{prefix}{key}": value[idx] for key, value in enc.items()}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item: dict[str, torch.Tensor] = {}
        item.update(self._get_item(idx, "view0_", self.encodings))
        item.update(self._get_item(idx, "view1_", self.encodings1))
        item.update(self._get_item(idx, "view2_", self.encodings2))
        item["has_triplet"] = self.has_triplet[idx]
        item["labels"] = self.labels[idx]
        return item


def make_three_view_collate(pad_token_id: int):
    """Pad each batch dynamically; pad masks/token types with 0 and inputs with pad id."""

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "labels": torch.stack([b["labels"] for b in batch]),
            "has_triplet": torch.stack([b["has_triplet"] for b in batch]),
        }
        for key in batch[0]:
            if key in ("labels", "has_triplet"):
                continue
            seqs = [b[key] for b in batch]
            max_len = max(int(s.size(0)) for s in seqs)
            pad_val = (
                0
                if (key.endswith("attention_mask") or key.endswith("token_type_ids"))
                else pad_token_id
            )
            padded = torch.full((len(batch), max_len), pad_val, dtype=seqs[0].dtype)
            for i, seq in enumerate(seqs):
                padded[i, : seq.size(0)] = seq
            out[key] = padded
        return out

    return collate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3 three-view JS consistency training on Stage 2 data"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="xlmr, xlmr-large, muril, indicbertv2, nepberta, or HuggingFace model id",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply light NFKC + repeated-char normalization in memory to eval splits.",
    )
    parser.add_argument(
        "--consistency-lambda",
        type=float,
        default=1.0,
        help=f"Three-way JS consistency weight in [{LAMBDA_MIN}, {LAMBDA_MAX}].",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional suffix for checkpoint/results directory.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--dynamic-padding", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--length-bucketing", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument(
        "--augmented-path",
        type=str,
        default="",
        help=f"Override Stage 2 augmented table (default: {STAGE2_AUGMENTED_PATH}).",
    )
    parser.add_argument(
        "--pairs-path",
        type=str,
        default="",
        help=f"Override Stage 2 pair table (default: {STAGE2_PAIRS_PATH}).",
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default="results/stage3/dl",
        help="Directory for S3 predictions/metrics/config outputs.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=str,
        default="checkpoints/stage3",
        help="Directory for S3 checkpoints.",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.grad_accum < 1:
        parser.error("--grad-accum must be >= 1")
    if args.eval_batch_size < 0:
        parser.error("--eval-batch-size must be >= 0")
    if not (0.0 <= args.label_smoothing < 1.0):
        parser.error("--label-smoothing must be in [0.0, 1.0)")
    if not (0.0 <= args.warmup_ratio < 1.0):
        parser.error("--warmup-ratio must be in [0.0, 1.0)")
    if not (LAMBDA_MIN <= args.consistency_lambda <= LAMBDA_MAX):
        parser.error(
            f"--consistency-lambda must be in [{LAMBDA_MIN}, {LAMBDA_MAX}]"
        )
    return args


def resolve_out_key(args: argparse.Namespace) -> tuple[str, str, str]:
    key = args.model.lower()
    display_name, hf_name = MODEL_ALIASES.get(key, (args.model, args.model))
    base_key = key if key in MODEL_ALIASES else key.replace("/", "_")
    if args.run_name:
        out_key = (
            args.run_name
            if args.run_name.startswith(f"{base_key}_")
            else f"{base_key}_{args.run_name}"
        )
    else:
        out_key = f"{base_key}_s3_consistency_l{args.consistency_lambda:g}"
    return display_name, hf_name, out_key


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    num_warmup_steps: int,
    num_training_steps: int,
):
    if scheduler_name == "linear":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    if scheduler_name == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def main() -> None:
    args = parse_args()
    display_name, hf_name, out_key = resolve_out_key(args)
    set_seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    aug_path = Path(args.augmented_path) if args.augmented_path else ROOT / STAGE2_AUGMENTED_PATH
    pairs_path = Path(args.pairs_path) if args.pairs_path else ROOT / STAGE2_PAIRS_PATH
    augmented_df, pairs_df = load_stage3_inputs(
        ROOT, augmented_path=aug_path, pairs_path=pairs_path
    )
    checks = validate_stage3_training_inputs(ROOT, augmented_df, pairs_df)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Stage 3 input validation failed: {failed}")

    records, record_stats = build_three_view_records(
        augmented_df, pairs_df, seed=args.seed
    )
    if not records:
        raise RuntimeError("No Stage 3 training records were built")

    print(
        f"Model: {display_name} ({hf_name}) | Run: {out_key} | "
        f"Stage 3 three-view JS consistency lambda={args.consistency_lambda:g} | "
        f"Device: {device} | AMP: {use_amp} | "
        f"paired={record_stats['paired_records']} unpaired={record_stats['unpaired_records']} "
        f"view_examples={record_stats['total_view_examples']}",
        flush=True,
    )

    train_df, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT)
    if args.normalize:
        val_df = val_df.copy()
        val_df["text"] = normalize_texts(val_df["text"])
        test_df = test_df.copy()
        test_df["text"] = normalize_texts(test_df["text"])
        triplets_df = triplets_df.copy()
        triplets_df["text"] = normalize_texts(triplets_df["text"])

    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    dynamic = bool(args.dynamic_padding)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    dynamic_collate = make_three_view_collate(pad_id) if dynamic else None

    train_ds: Dataset = ThreeViewSentimentDataset(
        records, tokenizer, args.max_len, dynamic_padding=dynamic
    )
    if args.length_bucketing and dynamic and train_ds.lengths is not None:
        train_sampler = BucketedBatchSampler(
            train_ds.lengths, args.batch_size, seed=args.seed
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=dynamic_collate,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=dynamic_collate,
        )

    def make_eval_loader(df, apply_norm: bool = False) -> DataLoader:
        texts = df["text"].astype(str).tolist()
        if apply_norm:
            texts = normalize_texts(texts)
        ds = SentimentDataset(
            texts,
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            tokenizer,
            args.max_len,
            dynamic_padding=dynamic,
        )
        return DataLoader(
            ds,
            batch_size=args.eval_batch_size or args.batch_size,
            shuffle=False,
            collate_fn=(
                (lambda batch: _eval_dynamic_collate(batch, pad_id)) if dynamic else None
            ),
        )

    val_loader = make_eval_loader(val_df)
    test_loader = make_eval_loader(test_df)
    trip_loader = make_eval_loader(triplets_df)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = build_scheduler(
        optimizer,
        args.scheduler,
        num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mps_device = device.type == "mps"

    ckpt_dir = ROOT / args.checkpoint_root / out_key
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    wait = 0
    t0 = time.time()
    lam = float(args.consistency_lambda)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(
            tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        ):
            labels = batch["labels"].to(device)
            triplet_mask_cpu = batch["has_triplet"]
            triplet_mask = triplet_mask_cpu.to(device)
            inputs0 = {
                k[len("view0_"):]: v.to(device)
                for k, v in batch.items()
                if k.startswith("view0_")
            }
            inputs1 = inputs2 = logits1 = logits2 = ce1 = ce2 = js = None
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits0 = model(**inputs0).logits
                ce0 = compute_ce_loss(
                    logits0,
                    labels,
                    label_smoothing=args.label_smoothing,
                    reduction="none",
                )
                if triplet_mask.any():
                    inputs1 = {
                        k[len("view1_"):]: v[triplet_mask_cpu].to(device)
                        for k, v in batch.items()
                        if k.startswith("view1_")
                    }
                    inputs2 = {
                        k[len("view2_"):]: v[triplet_mask_cpu].to(device)
                        for k, v in batch.items()
                        if k.startswith("view2_")
                    }
                    logits1 = model(**inputs1).logits
                    logits2 = model(**inputs2).logits
                    pair_labels = labels[triplet_mask]
                    ce1 = compute_ce_loss(
                        logits1,
                        pair_labels,
                        label_smoothing=args.label_smoothing,
                        reduction="none",
                    )
                    ce2 = compute_ce_loss(
                        logits2,
                        pair_labels,
                        label_smoothing=args.label_smoothing,
                        reduction="none",
                    )
                    js = js_divergence_three_views(
                        logits0[triplet_mask], logits1, logits2
                    )
                    loss = (
                        ce0.sum() + ce1.sum() + ce2.sum() + lam * js.sum()
                    ) / labels.size(0)
                else:
                    loss = ce0.mean()
            batch_size_cur = labels.size(0)
            total_loss += float(loss.detach().item()) * batch_size_cur
            scaler.scale(loss / args.grad_accum).backward()
            is_last = step + 1 == len(train_loader)
            if (step + 1) % args.grad_accum == 0 or is_last:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            del loss, logits0, ce0, labels, triplet_mask, triplet_mask_cpu
            del inputs0, inputs1, inputs2, logits1, logits2, ce1, ce2, js
            if mps_device:
                torch.mps.empty_cache()

        if mps_device:
            torch.mps.empty_cache()
        val_preds = predict_probs_loader(model, val_loader, device, use_amp)[0]
        val_f1 = evaluate_split(val_df, val_preds)["macro_f1"]
        avg_train_loss = total_loss / len(train_loader.dataset)
        print(
            f"Epoch {epoch:02d} | train_loss={avg_train_loss:.4f} | "
            f"val_macro_f1={val_f1:.4f} | elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        if mps_device:
            torch.mps.empty_cache()

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            wait = 0
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
        else:
            wait += 1
            if wait >= args.patience:
                print(
                    f"Early stopping at epoch {epoch} (best val_macro_f1={best_val_f1:.4f})"
                )
                break

    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    val_preds, val_probs = predict_probs_loader(best_model, val_loader, device, use_amp)
    test_preds, test_probs = predict_probs_loader(best_model, test_loader, device, use_amp)
    trip_preds, trip_probs = predict_probs_loader(best_model, trip_loader, device, use_amp)

    config = {
        "stage": 3,
        "model": display_name,
        "hf_name": hf_name,
        "run_key": out_key,
        "seed": args.seed,
        "epochs_max": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": args.max_len,
        "label_smoothing": args.label_smoothing,
        "scheduler": args.scheduler,
        "warmup_ratio": args.warmup_ratio,
        "normalize": bool(args.normalize),
        "train_source": "stage2_train_only",
        "stage2_augmented_path": str(aug_path.relative_to(ROOT)) if aug_path.is_relative_to(ROOT) else str(aug_path),
        "stage2_pairs_path": str(pairs_path.relative_to(ROOT)) if pairs_path.is_relative_to(ROOT) else str(pairs_path),
        "stage2_augmented_sha256": sha256_file(aug_path),
        "stage2_pairs_sha256": sha256_file(pairs_path),
        "consistency_mode": "three_view_generalized_js",
        "consistency_views": VIEW_COUNT,
        "view_order": ["devanagari_source", "pair_romanized", "augmented_translit_variant"],
        "consistency_lambda": lam,
        "train_records": record_stats["total_records"],
        "train_view_examples": record_stats["total_view_examples"],
        "paired_records": record_stats["paired_records"],
        "unpaired_records": record_stats["unpaired_records"],
        "paired_by_type": record_stats["pairs_by_type"],
        "paired_by_source": record_stats["paired_by_source"],
        "third_view_origin": record_stats["third_view_origin"],
        "device": str(device),
        "amp": use_amp,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "grad_checkpointing": bool(args.grad_checkpointing),
        "dynamic_padding": bool(args.dynamic_padding),
        "length_bucketing": bool(args.length_bucketing),
        "eval_batch_size": args.eval_batch_size or args.batch_size,
        "cpu_threads": args.cpu_threads,
        "train_seconds": round(time.time() - t0, 2),
    }
    metrics = save_model_outputs(
        ROOT / args.results_root / out_key,
        display_name,
        config,
        val_df,
        val_preds,
        test_df,
        test_preds,
        triplets_df,
        trip_preds,
        val_probs=val_probs,
        test_probs=test_probs,
        triplets_probs=trip_probs,
    )
    print(
        f"Done! Val Macro-F1={metrics['validation']['macro_f1']:.4f} | "
        f"Test Macro-F1={metrics['test']['macro_f1']:.4f} | "
        f"Triplet Flip Rate={metrics['triplets']['three_way_flip_rate']:.4f} | "
        f"All-3-Correct={metrics['triplets']['all_three_correct_consistency']:.4f}"
    )


def _eval_dynamic_collate(batch: list[dict[str, torch.Tensor]], pad_token_id: int):
    out: dict[str, torch.Tensor] = {}
    if "labels" in batch[0]:
        out["labels"] = torch.stack([b["labels"] for b in batch])
    for key in batch[0]:
        if key == "labels":
            continue
        seqs = [b[key] for b in batch]
        max_len = max(int(s.size(0)) for s in seqs)
        pad_val = (
            0
            if (key.endswith("attention_mask") or key.endswith("token_type_ids"))
            else pad_token_id
        )
        padded = torch.full((len(batch), max_len), pad_val, dtype=seqs[0].dtype)
        for i, seq in enumerate(seqs):
            padded[i, : seq.size(0)] = seq
        out[key] = padded
    return out


if __name__ == "__main__":
    main()
