# -*- coding: utf-8 -*-
"""
Train and evaluate a 2-layer BiLSTM sentiment classifier on the frozen splits
and controlled cross-script triplets.

Tier 2 upgrades:
- Light text normalization (NFKC + collapsing 3+ repeated chars like ramrooo -> ramro)
- Subword BPE (default) or character n-gram tokenization to eliminate Devanagari OOV
- Cosine LR schedule, optional label smoothing, and saved class probabilities

Usage (from repo root):
    python scripts/train_bilstm.py
    python scripts/train_bilstm.py --tokenizer char_ngram --ngram-n 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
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
from src.normalization import normalize_text

_WORD_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_for_bilstm(text: Any, normalize: bool = True) -> str:
    if normalize:
        return normalize_text(text, lowercase=True, collapse_repeats=True, max_repeat=1)
    return unicodedata.normalize("NFKC", "" if text is None else str(text)).lower()


def tokenize(text: Any, normalize: bool = True) -> list[str]:
    return _WORD_RE.findall(preprocess_for_bilstm(text, normalize=normalize))


def extract_char_ngrams(text: Any, n: int = 3, normalize: bool = True) -> list[str]:
    if n < 1:
        raise ValueError(f"ngram n must be >= 1, got {n}")
    tokens = tokenize(text, normalize=normalize)
    ngrams: list[str] = []
    for tok in tokens:
        wrapped = f"<{tok}>"
        if len(wrapped) <= n:
            ngrams.append(wrapped)
        else:
            for i in range(len(wrapped) - n + 1):
                ngrams.append(wrapped[i : i + n])
    return ngrams


class BiLSTMTokenizer:
    """Unified tokenizer wrapper supporting 'bpe', 'char_ngram', and 'word' modes."""

    def __init__(
        self,
        mode: str,
        *,
        normalize: bool = True,
        vocab: dict[str, int] | None = None,
        bpe_tokenizer: Tokenizer | None = None,
        ngram_n: int = 3,
    ):
        self.mode = mode
        self.normalize = normalize
        self.vocab = vocab
        self.bpe_tokenizer = bpe_tokenizer
        self.ngram_n = ngram_n
        self.pad_id = 0
        self.unk_id = 1
        if mode == "bpe":
            if bpe_tokenizer is None:
                raise ValueError("bpe_tokenizer is required for mode='bpe'")
            self.pad_id = int(bpe_tokenizer.token_to_id("<pad>"))
            self.unk_id = int(bpe_tokenizer.token_to_id("<unk>"))
            self.vocab_size = int(bpe_tokenizer.get_vocab_size())
        else:
            if vocab is None:
                raise ValueError(f"vocab is required for mode='{mode}'")
            self.vocab_size = len(vocab)

    def encode(self, text: Any, max_len: int) -> list[int]:
        if self.mode == "bpe":
            assert self.bpe_tokenizer is not None
            norm = preprocess_for_bilstm(text, normalize=self.normalize)
            ids = self.bpe_tokenizer.encode(norm).ids[:max_len]
            return ids if ids else [self.unk_id]

        assert self.vocab is not None
        if self.mode == "char_ngram":
            toks = extract_char_ngrams(text, n=self.ngram_n, normalize=self.normalize)
        elif self.mode == "word":
            toks = tokenize(text, normalize=self.normalize)
        else:
            raise ValueError(f"Unsupported tokenizer mode: {self.mode}")

        ids = [self.vocab.get(tok, self.unk_id) for tok in toks[:max_len]]
        return ids if ids else [self.unk_id]

    def compute_oov_rate(self, texts: list[str], max_len: int = 512) -> float:
        total = 0
        unk = 0
        for t in texts:
            ids = self.encode(t, max_len=max_len)
            total += len(ids)
            unk += sum(1 for i in ids if i == self.unk_id)
        return float(unk / total) if total > 0 else 0.0

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.mode == "bpe" and self.bpe_tokenizer is not None:
            self.bpe_tokenizer.save(str(out_dir / "tokenizer.json"))
        elif self.vocab is not None:
            (out_dir / "vocab.json").write_text(
                json.dumps(self.vocab, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


def build_vocab(
    texts: list[str],
    min_freq: int = 2,
    max_size: int = 30000,
    *,
    mode: str = "word",
    ngram_n: int = 3,
    normalize: bool = True,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for t in texts:
        toks = (
            extract_char_ngrams(t, n=ngram_n, normalize=normalize)
            if mode == "char_ngram"
            else tokenize(t, normalize=normalize)
        )
        counter.update(toks)
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.most_common(max_size - 2):
        if freq < min_freq:
            break
        vocab[tok] = len(vocab)
    return vocab


def build_bilstm_tokenizer(
    texts: list[str],
    *,
    mode: str = "bpe",
    vocab_size: int = 8000,
    min_freq: int = 2,
    ngram_n: int = 3,
    normalize: bool = True,
) -> BiLSTMTokenizer:
    if mode == "bpe":
        norm_texts = [preprocess_for_bilstm(t, normalize=normalize) for t in texts]
        bpe = Tokenizer(BPE(unk_token="<unk>"))
        bpe.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_freq,
            special_tokens=["<pad>", "<unk>"],
        )
        bpe.train_from_iterator(norm_texts, trainer=trainer)
        return BiLSTMTokenizer("bpe", normalize=normalize, bpe_tokenizer=bpe)

    if mode in ("char_ngram", "word"):
        vocab = build_vocab(
            texts,
            min_freq=min_freq,
            max_size=vocab_size,
            mode=mode,
            ngram_n=ngram_n,
            normalize=normalize,
        )
        return BiLSTMTokenizer(mode, normalize=normalize, vocab=vocab, ngram_n=ngram_n)

    raise ValueError(f"Unsupported tokenizer mode: {mode}")


class TextDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: BiLSTMTokenizer,
        max_len: int,
    ):
        self.encodings = [tokenizer.encode(t, max_len) for t in texts]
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
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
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
def predict_probs_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[str], np.ndarray]:
    model.eval()
    preds: list[str] = []
    prob_chunks: list[np.ndarray] = []
    for x, lengths, _ in loader:
        logits = model(x.to(device), lengths)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        prob_chunks.append(probs)
        pred_ids = probs.argmax(axis=-1).tolist()
        preds.extend(ID2LABEL[i] for i in pred_ids)
    all_probs = np.concatenate(prob_chunks, axis=0) if prob_chunks else np.empty((0, 3), dtype=np.float32)
    return preds, all_probs


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> list[str]:
    preds, _ = predict_probs_loader(model, loader, device)
    return preds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--tokenizer",
        choices=["bpe", "char_ngram", "word"],
        default="bpe",
        help="Subword/tokenization mode: bpe (default), char_ngram, or legacy word.",
    )
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--ngram-n", type=int, default=3)
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable light NFKC + repeated-char normalization (enabled by default).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Label smoothing factor in [0.0, 1.0) for CrossEntropyLoss.",
    )
    parser.add_argument(
        "--scheduler",
        choices=["none", "cosine"],
        default="cosine",
        help="Learning rate schedule across epochs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional suffix for checkpoint/results directory.",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.vocab_size < 10:
        parser.error("--vocab-size must be >= 10")
    if args.min_freq < 1:
        parser.error("--min-freq must be >= 1")
    if args.ngram_n < 1:
        parser.error("--ngram-n must be >= 1")
    if not (0.0 <= args.label_smoothing < 1.0):
        parser.error("--label-smoothing must be in [0.0, 1.0)")
    return args


def resolve_out_key(args: argparse.Namespace) -> str:
    if args.run_name:
        return args.run_name if args.run_name.startswith("bilstm_") else f"bilstm_{args.run_name}"
    if args.tokenizer == "word" and args.no_normalize:
        return "bilstm"
    return f"bilstm_{args.tokenizer}"


def main() -> None:
    args = parse_args()
    out_key = resolve_out_key(args)
    normalize = not args.no_normalize

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Run: {out_key} | Tokenizer: {args.tokenizer} | Normalize: {normalize}")

    train_df, val_df, test_df, triplets_df = load_splits_and_triplets(ROOT)
    tokenizer = build_bilstm_tokenizer(
        train_df["text"].astype(str).tolist(),
        mode=args.tokenizer,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        ngram_n=args.ngram_n,
        normalize=normalize,
    )

    val_dev_texts = val_df[val_df["script"] == "devanagari"]["text"].astype(str).tolist()
    val_rom_texts = val_df[val_df["script"] == "romanized"]["text"].astype(str).tolist()
    val_dev_oov = tokenizer.compute_oov_rate(val_dev_texts)
    val_rom_oov = tokenizer.compute_oov_rate(val_rom_texts)
    print(
        f"Vocab size: {tokenizer.vocab_size} | "
        f"Val Devanagari OOV: {val_dev_oov:.4%} | Val Romanized OOV: {val_rom_oov:.4%}"
    )

    def make_loader(df, shuffle: bool) -> DataLoader:
        ds = TextDataset(
            df["text"].astype(str).tolist(),
            [LABEL2ID[s] for s in df["sentiment"].astype(str)],
            tokenizer,
            args.max_len,
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_batch)

    train_loader = make_loader(train_df, shuffle=True)
    val_loader = make_loader(val_df, shuffle=False)
    test_loader = make_loader(test_df, shuffle=False)
    trip_loader = make_loader(triplets_df, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=tokenizer.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        padding_idx=tokenizer.pad_id,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.scheduler == "cosine"
        else None
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    ckpt_dir = ROOT / f"checkpoints/{out_key}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(ckpt_dir)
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

        if scheduler is not None:
            scheduler.step()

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
    val_preds, val_probs = predict_probs_loader(model, val_loader, device)
    test_preds, test_probs = predict_probs_loader(model, test_loader, device)
    trip_preds, trip_probs = predict_probs_loader(model, trip_loader, device)

    display_name = f"BiLSTM-{args.tokenizer.upper()}" if args.tokenizer != "word" else "BiLSTM"
    config = {
        "model": display_name,
        "run_key": out_key,
        "seed": args.seed,
        "epochs_max": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": args.max_len,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "tokenizer": args.tokenizer,
        "ngram_n": args.ngram_n if args.tokenizer == "char_ngram" else None,
        "normalize": normalize,
        "label_smoothing": args.label_smoothing,
        "scheduler": args.scheduler,
        "vocab_size": tokenizer.vocab_size,
        "val_devanagari_oov_rate": round(val_dev_oov, 6),
        "val_romanized_oov_rate": round(val_rom_oov, 6),
        "device": str(device),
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
