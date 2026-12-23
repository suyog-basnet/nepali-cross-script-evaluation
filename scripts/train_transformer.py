# -*- coding: utf-8 -*-
"""
Fine-tune and evaluate XLM-R or MuRIL (or any HuggingFace sequence classifier)
on the frozen splits and controlled cross-script triplets.

Usage (from repo root):
    # Base:
    python scripts/train_transformer.py --model muril
    # + Transliteration Augmentation (train-only on clean nepsee Devanagari):
    python scripts/train_transformer.py --model muril --translit-aug
    # + Cross-Script Consistency Regularization (JS divergence on clean nepsee pairs):
    python scripts/train_transformer.py --model muril --consistency-lambda 1.0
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
import torch.nn.functional as F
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

from src.cross_script_eval import (
    ID2LABEL,
    LABEL2ID,
    evaluate_split,
    load_splits_and_triplets,
    save_model_outputs,
)
from src.normalization import normalize_texts
from src.transliteration import (
    build_consistency_training_records,
    build_translit_augmented_train_df,
    select_clean_nepsee_devanagari_mask,
)

MODEL_ALIASES = {
    "xlmr": ("XLM-R", "xlm-roberta-base"),
    "xlmr-large": ("XLM-R-Large", "xlm-roberta-large"),
    "muril": ("MuRIL", "google/muril-base-cased"),
    "indicbertv2": ("IndicBERTv2", "ai4bharat/IndicBERTv2-MLM-Sam-TLM"),
    "nepberta": ("NepBERTa", "NepBERTa/NepBERTa"),
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dynamic_collate(pad_token_id: int):
    """Pad each batch only to its own longest sequence (dynamic padding)."""

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if "labels" in batch[0]:
            out["labels"] = torch.stack([b["labels"] for b in batch])
        if "has_pair" in batch[0]:
            out["has_pair"] = torch.stack([b["has_pair"] for b in batch])
        for key in batch[0]:
            if key in ("labels", "has_pair"):
                continue
            seqs = [b[key] for b in batch]
            max_len = max(int(s.size(0)) for s in seqs)
            pad_val = 0 if (key.endswith("attention_mask") or key.endswith("token_type_ids")) else pad_token_id
            padded = torch.full((len(batch), max_len), pad_val, dtype=seqs[0].dtype)
            for i, seq in enumerate(seqs):
                padded[i, : seq.size(0)] = seq
            out[key] = padded
        return out

    return collate


class SentimentDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_len: int,
        dynamic_padding: bool = False,
    ):
        self.dynamic_padding = dynamic_padding
        if dynamic_padding:
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding=False,
                max_length=max_len,
            )
        else:
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.lengths = (
            [len(ids) for ids in self.encodings["input_ids"]] if dynamic_padding else None
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.dynamic_padding:
            item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        else:
            item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class BucketedBatchSampler:
    """Length-bucketed batch sampler: shuffles, sorts small pools by length, then shuffles batch order."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int = 42,
        pool_factor: int = 20,
    ):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.pool_size = batch_size * pool_factor
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        self.epoch += 1
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = rng.permutation(len(self.lengths)).tolist()
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            chunk = indices[start : start + self.pool_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for bstart in range(0, len(chunk), self.batch_size):
                batch = chunk[bstart : bstart + self.batch_size]
                rng.shuffle(batch)
                batches.append(batch)
        rng.shuffle(batches)
        yield from batches


class ConsistencySentimentDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer,
        max_len: int,
        dynamic_padding: bool = False,
    ):
        self.dynamic_padding = dynamic_padding
        texts = [str(r["text"]) for r in records]
        pair_texts = [str(r["pair_text"]) for r in records]
        if dynamic_padding:
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding=False,
                max_length=max_len,
            )
            self.pair_encodings = tokenizer(
                pair_texts,
                truncation=True,
                padding=False,
                max_length=max_len,
            )
        else:
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
            self.pair_encodings = tokenizer(
                pair_texts,
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
        self.has_pair = torch.tensor([bool(r["has_pair"]) for r in records], dtype=torch.bool)
        self.labels = torch.tensor([LABEL2ID[str(r["sentiment"])] for r in records], dtype=torch.long)
        self.lengths = (
            [len(ids) for ids in self.encodings["input_ids"]] if dynamic_padding else None
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.dynamic_padding:
            item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
            for k, v in self.pair_encodings.items():
                item[f"pair_{k}"] = torch.tensor(v[idx], dtype=torch.long)
        else:
            item = {k: v[idx] for k, v in self.encodings.items()}
            for k, v in self.pair_encodings.items():
                item[f"pair_{k}"] = v[idx]
        item["has_pair"] = self.has_pair[idx]
        item["labels"] = self.labels[idx]
        return item


def js_divergence_from_logits(
    logits_p: torch.Tensor, logits_q: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Compute per-example Jensen-Shannon divergence JS(p || q) in float32."""
    p = torch.softmax(logits_p.float(), dim=-1).clamp_min(eps)
    q = torch.softmax(logits_q.float(), dim=-1).clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def compute_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute cross-entropy loss with optional label smoothing."""
    return F.cross_entropy(
        logits, labels, reduction=reduction, label_smoothing=label_smoothing
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    num_warmup_steps: int,
    num_training_steps: int,
):
    """Build linear or cosine LR schedule with warmup."""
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


@torch.no_grad()
def predict_probs_loader(
    model, loader: DataLoader, device: torch.device, use_amp: bool
) -> tuple[list[str], np.ndarray]:
    model.eval()
    preds: list[str] = []
    prob_chunks: list[np.ndarray] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**inputs).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        prob_chunks.append(probs)
        pred_ids = probs.argmax(axis=-1).tolist()
        preds.extend(ID2LABEL[i] for i in pred_ids)
    all_probs = np.concatenate(prob_chunks, axis=0) if prob_chunks else np.empty((0, 3), dtype=np.float32)
    return preds, all_probs


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device: torch.device, use_amp: bool) -> list[str]:
    preds, _ = predict_probs_loader(model, loader, device, use_amp)
    return preds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing factor in [0.0, 1.0) for cross-entropy loss (e.g., 0.05 or 0.1).",
    )
    parser.add_argument(
        "--scheduler",
        choices=["linear", "cosine"],
        default="linear",
        help="Learning rate schedule type after warmup.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Fraction of total training steps used for linear warmup.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply light NFKC + repeated-char normalization in memory (leaves split files untouched).",
    )
    parser.add_argument(
        "--translit-aug",
        action="store_true",
        help="Augment train.csv with Romanized transliterations of clean nepsee Devanagari rows (train-only).",
    )
    parser.add_argument(
        "--translit-variants",
        type=int,
        default=1,
        help="Number of Romanized variants per clean nepsee Devanagari row when --translit-aug is set.",
    )
    parser.add_argument(
        "--consistency-lambda",
        type=float,
        default=0.0,
        help="Weight lambda for JS(p(x_dev) || p(x_rom)) consistency loss on clean nepsee pairs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional suffix for checkpoint/results directory (auto-derived for ablations if omitted).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Training device. auto prefers cuda, then mps, then cpu.",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Gradient accumulation steps (effective batch size = batch_size * grad_accum).",
    )
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce activation memory.",
    )
    parser.add_argument(
        "--dynamic-padding",
        action="store_true",
        help="Pad each batch dynamically to its longest sequence instead of max_len.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Batch size for validation/test/triplet inference (0 = use --batch-size).",
    )
    parser.add_argument(
        "--length-bucketing",
        action="store_true",
        help="Group similar-length training examples into batches to speed up dynamic padding.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="Set torch CPU thread count when running on CPU (0 = torch default).",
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
    if args.consistency_lambda < 0:
        parser.error("--consistency-lambda must be >= 0")
    if args.translit_aug and args.translit_variants < 1:
        parser.error("--translit-variants must be >= 1")
    if args.translit_aug and args.consistency_lambda > 0:
        parser.error(
            "--translit-aug and --consistency-lambda > 0 cannot be combined "
            "(consistency mode already trains on paired x_rom)."
        )
    return args


def resolve_out_key(args: argparse.Namespace) -> tuple[str, str, str]:
    key = args.model.lower()
    display_name, hf_name = MODEL_ALIASES.get(key, (args.model, args.model))
    base_key = key if key in MODEL_ALIASES else key.replace("/", "_")
    if args.run_name:
        out_key = args.run_name if args.run_name.startswith(f"{base_key}_") else f"{base_key}_{args.run_name}"
    elif args.consistency_lambda > 0:
        out_key = f"{base_key}_consistency_l{args.consistency_lambda:g}"
    elif args.translit_aug:
        out_key = f"{base_key}_translit"
    else:
        out_key = base_key
    return display_name, hf_name, out_key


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
    print(
        f"Model: {display_name} ({hf_name}) | Run: {out_key} | "
        f"Device: {device} | AMP: {use_amp} | "
        f"batch={args.batch_size} x accum={args.grad_accum} | "
        f"grad_checkpointing={args.grad_checkpointing} | dynamic_padding={args.dynamic_padding} | "
        f"length_bucketing={args.length_bucketing} | threads={torch.get_num_threads()}"
    )

    train_df, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT)
    if args.normalize:
        train_df = train_df.copy()
        train_df["text"] = normalize_texts(train_df["text"])

    clean_nepsee_count = int(select_clean_nepsee_devanagari_mask(train_df).sum())
    use_consistency = args.consistency_lambda > 0.0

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
    dynamic_collate = (
        make_dynamic_collate(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        if dynamic
        else None
    )

    def make_loader(
        df,
        shuffle: bool,
        apply_norm: bool = False,
        batch_size: int | None = None,
        bucket: bool = False,
    ) -> DataLoader:
        texts = df["text"].astype(str).tolist()
        if apply_norm:
            texts = normalize_texts(texts)
        bs = batch_size or args.batch_size
        ds = SentimentDataset(
            texts,
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            tokenizer,
            args.max_len,
            dynamic_padding=dynamic,
        )
        if bucket and dynamic and ds.lengths is not None:
            sampler = BucketedBatchSampler(ds.lengths, bs, seed=args.seed)
            return DataLoader(ds, batch_sampler=sampler, collate_fn=dynamic_collate)
        return DataLoader(
            ds,
            batch_size=bs,
            shuffle=shuffle,
            collate_fn=dynamic_collate,
        )

    if use_consistency:
        train_records = build_consistency_training_records(train_df, seed=args.seed)
        train_ds: Dataset = ConsistencySentimentDataset(
            train_records, tokenizer, args.max_len, dynamic_padding=dynamic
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
        print(
            f"Consistency mode enabled (lambda={args.consistency_lambda}): "
            f"{clean_nepsee_count} clean nepsee (dev, rom) pairs + "
            f"{len(train_records) - clean_nepsee_count} unpaired train rows."
        )
    elif args.translit_aug:
        aug_train_df = build_translit_augmented_train_df(
            train_df, seed=args.seed, num_variants=args.translit_variants
        )
        train_loader = make_loader(
            aug_train_df, shuffle=True, apply_norm=False, bucket=args.length_bucketing
        )
        print(
            f"Transliteration aug enabled (variants={args.translit_variants}): "
            f"train size {len(train_df)} -> {len(aug_train_df)}."
        )
    else:
        train_loader = make_loader(
            train_df, shuffle=True, apply_norm=False, bucket=args.length_bucketing
        )

    eval_bs = args.eval_batch_size or args.batch_size
    val_loader = make_loader(val_df, shuffle=False, apply_norm=args.normalize, batch_size=eval_bs)
    test_loader = make_loader(test_df, shuffle=False, apply_norm=args.normalize, batch_size=eval_bs)
    trip_loader = make_loader(triplets_df, shuffle=False, apply_norm=args.normalize, batch_size=eval_bs)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        fused=True,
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

    ckpt_dir = ROOT / f"checkpoints/{out_key}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    wait = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(
            tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        ):
            if use_consistency:
                has_pair_cpu = batch["has_pair"]
                pair_mask = has_pair_cpu.to(device)
                labels = batch["labels"].to(device)
                inputs_1 = {
                    k: v.to(device)
                    for k, v in batch.items()
                    if k in ("input_ids", "attention_mask", "token_type_ids")
                }
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits_1 = model(**inputs_1).logits
                    ce_1 = compute_ce_loss(
                        logits_1,
                        labels,
                        label_smoothing=args.label_smoothing,
                        reduction="none",
                    )
                    if pair_mask.any():
                        inputs_2 = {
                            k[len("pair_"):]: v[has_pair_cpu].to(device)
                            for k, v in batch.items()
                            if k in ("pair_input_ids", "pair_attention_mask", "pair_token_type_ids")
                        }
                        logits_2 = model(**inputs_2).logits
                        ce_2 = compute_ce_loss(
                            logits_2,
                            labels[pair_mask],
                            label_smoothing=args.label_smoothing,
                            reduction="none",
                        )
                        js = js_divergence_from_logits(logits_1[pair_mask], logits_2)
                        loss = (
                            ce_1.sum() + ce_2.sum() + args.consistency_lambda * js.sum()
                        ) / labels.size(0)
                    else:
                        loss = ce_1.mean()
                batch_size_cur = labels.size(0)
            else:
                labels = batch["labels"].to(device)
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(**inputs).logits
                    loss = compute_ce_loss(
                        logits,
                        labels,
                        label_smoothing=args.label_smoothing,
                        reduction="mean",
                    )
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
            del loss
            batch = inputs = inputs_1 = inputs_2 = logits = logits_1 = logits_2 = None
            labels = pair_mask = has_pair_cpu = ce_1 = ce_2 = js = None
            if mps_device:
                torch.mps.empty_cache()

        if mps_device:
            torch.mps.empty_cache()
        val_preds = predict_loader(model, val_loader, device, use_amp)
        val_f1 = evaluate_split(val_df, val_preds)["macro_f1"]
        avg_train_loss = total_loss / len(train_loader.dataset)
        print(
            f"Epoch {epoch:02d} | train_loss={avg_train_loss:.4f} | val_macro_f1={val_f1:.4f} "
            f"| elapsed={time.time() - t0:.1f}s",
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
                print(f"Early stopping at epoch {epoch} (best val_macro_f1={best_val_f1:.4f})")
                break

    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    val_preds, val_probs = predict_probs_loader(best_model, val_loader, device, use_amp)
    test_preds, test_probs = predict_probs_loader(best_model, test_loader, device, use_amp)
    trip_preds, trip_probs = predict_probs_loader(best_model, trip_loader, device, use_amp)

    config = {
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
        "translit_aug": bool(args.translit_aug),
        "translit_variants": args.translit_variants if args.translit_aug else 0,
        "consistency_lambda": args.consistency_lambda,
        "train_examples": len(train_loader.dataset),
        "clean_nepsee_pairs": clean_nepsee_count if (args.translit_aug or use_consistency) else 0,
        "device": str(device),
        "amp": use_amp,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "grad_checkpointing": bool(args.grad_checkpointing),
        "dynamic_padding": bool(args.dynamic_padding),
        "length_bucketing": bool(args.length_bucketing),
        "eval_batch_size": eval_bs,
        "cpu_threads": args.cpu_threads,
        "train_seconds": round(time.time() - t0, 2),
    }
    metrics = save_model_outputs(
        ROOT / f"results/dl/{out_key}",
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
        f"Done! Test Macro-F1={metrics['test']['macro_f1']:.4f} | "
        f"Triplet Flip Rate={metrics['triplets']['three_way_flip_rate']:.4f} | "
        f"All-3-Correct={metrics['triplets']['all_three_correct_consistency']:.4f}"
    )


if __name__ == "__main__":
    main()
