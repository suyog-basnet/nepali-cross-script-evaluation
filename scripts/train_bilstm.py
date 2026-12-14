# -*- coding: utf-8 -*-
"""
Train and evaluate a 2-layer BiLSTM sentiment classifier on the frozen splits
and controlled cross-script triplets.

Usage (from repo root):
    python scripts/train_bilstm.py
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def build_vocab(texts: list[str], min_freq: int = 2, max_size: int = 30000) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.most_common(max_size - 2):
        if freq < min_freq:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)[:max_len]]
    return ids if ids else [1]


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int):
        self.encodings = [encode_text(t, vocab, max_len) for t in texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.encodings[idx], self.labels[idx]


def collate_batch(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.emb_drop(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        mask = (input_ids != 0).unsqueeze(-1)
        mean_pool = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        masked_for_max = out.masked_fill(~mask, float("-inf"))
        max_pool = masked_for_max.max(dim=1).values
        feat = torch.cat([mean_pool, max_pool], dim=1)
        return self.head(feat)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> list[str]:
    model.eval()
    preds: list[str] = []
    for x, lengths, _ in loader:
        logits = model(x.to(device), lengths)
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        preds.extend(ID2LABEL[i] for i in pred_ids)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT)
    vocab = build_vocab(train_df["text"].astype(str).tolist(), min_freq=2, max_size=30000)
    print(f"Vocab size: {len(vocab)}")

    def make_loader(df, shuffle: bool) -> DataLoader:
        ds = TextDataset(
            df["text"].astype(str).tolist(),
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            vocab,
            args.max_len,
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_batch)

    train_loader = make_loader(train_df, shuffle=True)
    val_loader = make_loader(val_df, shuffle=False)
    test_loader = make_loader(test_df, shuffle=False)
    trip_loader = make_loader(triplets_df, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    ckpt_dir = ROOT / "checkpoints/bilstm"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"

    best_val_f1 = -1.0
    wait = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, lengths, y in train_loader:
            optimizer.zero_grad()
            logits = model(x.to(device), lengths)
            loss = criterion(logits, y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(y)

        val_preds = predict_loader(model, val_loader, device)
        val_f1 = evaluate_split(val_df, val_preds)["macro_f1"]
        print(f"Epoch {epoch:02d} | train_loss={total_loss/len(train_df):.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            wait = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch} (best val_macro_f1={best_val_f1:.4f})")
                break

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    val_preds = predict_loader(model, val_loader, device)
    test_preds = predict_loader(model, test_loader, device)
    trip_preds = predict_loader(model, trip_loader, device)

    config = {
        "model": "BiLSTM",
        "seed": args.seed,
        "epochs_max": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": args.max_len,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "vocab_size": len(vocab),
        "device": str(device),
        "train_seconds": round(time.time() - t0, 2),
    }
    metrics = save_model_outputs(
        ROOT / "results/dl/bilstm",
        "BiLSTM",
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
