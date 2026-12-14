# -*- coding: utf-8 -*-
"""
Fine-tune and evaluate XLM-R or MuRIL (or any HuggingFace sequence classifier)
on the frozen splits and controlled cross-script triplets.

Usage (from repo root):
    python scripts/train_transformer.py --model xlmr
    python scripts/train_transformer.py --model muril
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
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

MODEL_ALIASES = {
    "xlmr": ("XLM-R", "xlm-roberta-base"),
    "muril": ("MuRIL", "google/muril-base-cased"),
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


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device: torch.device, use_amp: bool) -> list[str]:
    model.eval()
    preds: list[str] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**inputs).logits
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        preds.extend(ID2LABEL[i] for i in pred_ids)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="xlmr, muril, or HuggingFace model id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()

    key = args.model.lower()
    display_name, hf_name = MODEL_ALIASES.get(key, (args.model, args.model))
    out_key = key if key in MODEL_ALIASES else key.replace("/", "_")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Model: {display_name} ({hf_name}) | Device: {device} | AMP: {use_amp}")

    train_df, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT)
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    def make_loader(df, shuffle: bool) -> DataLoader:
        ds = SentimentDataset(
            df["text"].astype(str).tolist(),
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            tokenizer,
            args.max_len,
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = make_loader(train_df, shuffle=True)
    val_loader = make_loader(val_df, shuffle=False)
    test_loader = make_loader(test_df, shuffle=False)
    trip_loader = make_loader(triplets_df, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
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
            batch_gpu = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model(**batch_gpu).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item()) * len(batch_gpu["labels"])

        val_preds = predict_loader(model, val_loader, device, use_amp)
        val_f1 = evaluate_split(val_df, val_preds)["macro_f1"]
        print(f"Epoch {epoch:02d} | train_loss={total_loss/len(train_df):.4f} | val_macro_f1={val_f1:.4f}")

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
    val_preds = predict_loader(best_model, val_loader, device, use_amp)
    test_preds = predict_loader(best_model, test_loader, device, use_amp)
    trip_preds = predict_loader(best_model, trip_loader, device, use_amp)

    config = {
        "model": display_name,
        "hf_name": hf_name,
        "seed": args.seed,
        "epochs_max": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": args.max_len,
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
    )
    print(
        f"Done! Test Macro-F1={metrics['test']['macro_f1']:.4f} | "
        f"Triplet Flip Rate={metrics['triplets']['three_way_flip_rate']:.4f} | "
        f"All-3-Correct={metrics['triplets']['all_three_correct_consistency']:.4f}"
    )


if __name__ == "__main__":
    main()
