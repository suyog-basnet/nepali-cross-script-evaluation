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


class SentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class ConsistencySentimentDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], tokenizer, max_len: int):
        texts = [str(r["text"]) for r in records]
        pair_texts = [str(r["pair_text"]) for r in records]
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

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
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
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"Model: {display_name} ({hf_name}) | Run: {out_key} | "
        f"Device: {device} | AMP: {use_amp}"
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

    def make_loader(df, shuffle: bool, apply_norm: bool = False) -> DataLoader:
        texts = df["text"].astype(str).tolist()
        if apply_norm:
            texts = normalize_texts(texts)
        ds = SentimentDataset(
            texts,
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            tokenizer,
            args.max_len,
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    if use_consistency:
        train_records = build_consistency_training_records(train_df, seed=args.seed)
        train_ds: Dataset = ConsistencySentimentDataset(train_records, tokenizer, args.max_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        print(
            f"Consistency mode enabled (lambda={args.consistency_lambda}): "
            f"{clean_nepsee_count} clean nepsee (dev, rom) pairs + "
            f"{len(train_records) - clean_nepsee_count} unpaired train rows."
        )
    elif args.translit_aug:
        aug_train_df = build_translit_augmented_train_df(
            train_df, seed=args.seed, num_variants=args.translit_variants
        )
        train_loader = make_loader(aug_train_df, shuffle=True, apply_norm=False)
        print(
            f"Transliteration aug enabled (variants={args.translit_variants}): "
            f"train size {len(train_df)} -> {len(aug_train_df)}."
        )
    else:
        train_loader = make_loader(train_df, shuffle=True, apply_norm=False)

    val_loader = make_loader(val_df, shuffle=False, apply_norm=args.normalize)
    test_loader = make_loader(test_df, shuffle=False, apply_norm=args.normalize)
    trip_loader = make_loader(triplets_df, shuffle=False, apply_norm=args.normalize)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = build_scheduler(
        optimizer,
        args.scheduler,
        num_warmup_steps=int(args.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = ROOT / f"checkpoints/{out_key}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    wait = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            optimizer.zero_grad()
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

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item()) * batch_size_cur

        val_preds = predict_loader(model, val_loader, device, use_amp)
        val_f1 = evaluate_split(val_df, val_preds)["macro_f1"]
        avg_train_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch:02d} | train_loss={avg_train_loss:.4f} | val_macro_f1={val_f1:.4f}")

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
