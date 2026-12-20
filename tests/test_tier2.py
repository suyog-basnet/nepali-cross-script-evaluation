# -*- coding: utf-8 -*-
"""Unit tests for Tier 2: normalization, transformer tuning/aliases, BiLSTM BPE/char-ngram, and ensembling."""
from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import DataLoader
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from scripts.ensemble_models import (
    compute_validation_weights,
    load_or_compute_model_probs,
    load_probs_csv,
    probs_to_labels,
    validate_and_normalize_probs,
    weighted_average_probs,
)
from scripts.train_bilstm import (
    BiLSTMClassifier,
    TextDataset,
    build_bilstm_tokenizer,
    collate_batch,
    parse_args as bilstm_parse_args,
    predict_probs_loader as bilstm_predict_probs_loader,
    resolve_out_key as bilstm_resolve_out_key,
)
from scripts.train_transformer import (
    MODEL_ALIASES,
    build_scheduler,
    compute_ce_loss,
    parse_args as transformer_parse_args,
    resolve_out_key as transformer_resolve_out_key,
)
from src.cross_script_eval import LABELS, PROB_COLS, load_splits_and_triplets, save_model_outputs
from src.normalization import normalize_text, normalize_texts

ROOT = Path(__file__).resolve().parents[1]


class TestNormalization(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text("   \t\n  "), "")
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(normalize_text(float("nan")), "")

    def test_nfkc_and_repeated_chars(self) -> None:
        self.assertEqual(normalize_text("ramrooo"), "ramro")
        self.assertEqual(normalize_text("baaaad   sooo   good"), "bad so good")
        # 2-char sequences like chha, aaja, good must be preserved
        self.assertEqual(normalize_text("chha aaja good"), "chha aaja good")
        # NFKC fullwidth normalization + repeat collapse
        self.assertEqual(normalize_text("ｒａｍｒｏｏｏ"), "ramro")
        # Case preservation by default vs lowercase=True
        self.assertEqual(normalize_text("Ramrooo"), "Ramro")
        self.assertEqual(normalize_text("Ramrooo", lowercase=True), "ramro")
        self.assertEqual(normalize_texts(["ramrooo", "नेपाललल"]), ["ramro", "नेपाल"])

    def test_invalid_max_repeat(self) -> None:
        with self.assertRaises(ValueError):
            normalize_text("ramro", max_repeat=0)


class TestTrainTransformerTier2(unittest.TestCase):
    def test_syntax_and_cli_defaults_and_validation(self) -> None:
        py_compile.compile(str(ROOT / "scripts" / "train_transformer.py"), doraise=True)

        default_args = transformer_parse_args(["--model", "muril"])
        self.assertEqual(default_args.label_smoothing, 0.0)
        self.assertEqual(default_args.scheduler, "linear")
        self.assertFalse(default_args.normalize)
        self.assertEqual(default_args.epochs, 5)
        self.assertAlmostEqual(default_args.lr, 2e-5)

        tuned_args = transformer_parse_args(
            [
                "--model",
                "indicbertv2",
                "--epochs",
                "7",
                "--lr",
                "3e-5",
                "--label-smoothing",
                "0.08",
                "--scheduler",
                "cosine",
                "--normalize",
            ]
        )
        self.assertEqual(tuned_args.epochs, 7)
        self.assertAlmostEqual(tuned_args.lr, 3e-5)
        self.assertAlmostEqual(tuned_args.label_smoothing, 0.08)
        self.assertEqual(tuned_args.scheduler, "cosine")
        self.assertTrue(tuned_args.normalize)

        for bad_ls in ("-0.1", "1.0", "1.2"):
            with self.assertRaises(SystemExit):
                transformer_parse_args(["--model", "muril", "--label-smoothing", bad_ls])

    def test_model_aliases_and_out_key(self) -> None:
        self.assertEqual(MODEL_ALIASES["xlmr-large"][1], "xlm-roberta-large")
        self.assertEqual(MODEL_ALIASES["indicbertv2"][1], "ai4bharat/IndicBERTv2-MLM-Sam-TLM")
        self.assertEqual(MODEL_ALIASES["nepberta"][1], "NepBERTa/NepBERTa")

        for alias in ("xlmr", "xlmr-large", "muril", "indicbertv2", "nepberta"):
            args = transformer_parse_args(["--model", alias])
            _, hf_name, out_key = transformer_resolve_out_key(args)
            self.assertEqual(hf_name, MODEL_ALIASES[alias][1])
            self.assertEqual(out_key, alias)

    def test_schedulers_and_label_smoothing_loss(self) -> None:
        param = torch.nn.Parameter(torch.ones(2, 2))
        opt_lin = torch.optim.AdamW([param], lr=1e-3)
        opt_cos = torch.optim.AdamW([param], lr=1e-3)
        sched_lin = build_scheduler(opt_lin, "linear", num_warmup_steps=2, num_training_steps=10)
        sched_cos = build_scheduler(opt_cos, "cosine", num_warmup_steps=2, num_training_steps=10)

        lrs_lin, lrs_cos = [], []
        for _ in range(10):
            lrs_lin.append(opt_lin.param_groups[0]["lr"])
            lrs_cos.append(opt_cos.param_groups[0]["lr"])
            opt_lin.step()
            opt_cos.step()
            sched_lin.step()
            sched_cos.step()

        self.assertAlmostEqual(lrs_lin[0], 0.0)
        self.assertAlmostEqual(lrs_lin[2], 1e-3)
        self.assertGreater(lrs_cos[5], lrs_lin[5])  # cosine decays slower mid-schedule
        self.assertGreater(lrs_lin[8], lrs_cos[8])  # cosine decays faster near end
        self.assertNotAlmostEqual(lrs_lin[7], lrs_cos[7])

        with self.assertRaises(ValueError):
            build_scheduler(opt_lin, "invalid", 1, 10)

        logits = torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float32)
        labels = torch.tensor([0, 1], dtype=torch.long)
        loss_0 = compute_ce_loss(logits, labels, label_smoothing=0.0)
        loss_smooth = compute_ce_loss(logits, labels, label_smoothing=0.1)
        self.assertGreater(float(loss_smooth), float(loss_0))
        loss_none = compute_ce_loss(logits, labels, label_smoothing=0.05, reduction="none")
        self.assertEqual(tuple(loss_none.shape), (2,))

    def test_save_model_outputs_with_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run1"
            val_df = pd.DataFrame(
                [
                    {"id": "v1", "group_id": "g1", "script": "devanagari", "text": "राम्रो", "sentiment": "positive"},
                    {"id": "v2", "group_id": "g2", "script": "romanized", "text": "naramro", "sentiment": "negative"},
                ]
            )
            test_df = val_df.copy()
            trip_df = pd.DataFrame(
                [
                    {"group_id": "t1", "script": "devanagari", "text": "राम्रो", "sentiment": "positive"},
                    {"group_id": "t1", "script": "romanized", "text": "ramro", "sentiment": "positive"},
                    {"group_id": "t1", "script": "code_mixed", "text": "ramro छ", "sentiment": "positive"},
                ]
            )
            val_probs = np.array([[0.1, 0.1, 0.8], [0.8, 0.1, 0.1]])
            trip_probs = np.array([[0.1, 0.1, 0.8], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]])
            save_model_outputs(
                out_dir,
                "TestModel",
                {"model": "TestModel"},
                val_df,
                ["positive", "negative"],
                test_df,
                ["positive", "negative"],
                trip_df,
                ["positive", "positive", "positive"],
                val_probs=val_probs,
                test_probs=val_probs,
                triplets_probs=trip_probs,
            )
            for fname in ("probs_val.csv", "probs_test.csv", "probs_triplets.csv"):
                self.assertTrue((out_dir / fname).exists())
                df_p = pd.read_csv(out_dir / fname)
                self.assertTrue(set(PROB_COLS).issubset(df_p.columns))


class TestBiLSTMTier2(unittest.TestCase):
    def test_cli_and_out_key_preserves_baseline(self) -> None:
        py_compile.compile(str(ROOT / "scripts" / "train_bilstm.py"), doraise=True)
        args_default = bilstm_parse_args([])
        self.assertEqual(args_default.tokenizer, "bpe")
        self.assertFalse(args_default.no_normalize)
        self.assertEqual(bilstm_resolve_out_key(args_default), "bilstm_bpe")

        args_legacy = bilstm_parse_args(["--tokenizer", "word", "--no-normalize"])
        self.assertEqual(bilstm_resolve_out_key(args_legacy), "bilstm")

        args_custom = bilstm_parse_args(["--run-name", "exp1"])
        self.assertEqual(bilstm_resolve_out_key(args_custom), "bilstm_exp1")

    def test_bpe_and_char_ngram_tokenizers_and_forward_pass(self) -> None:
        texts = [
            "नेपाल राम्रो छ",
            "nepal ramro chha",
            "yo movie ramrooo chha",
            "naramro lagyo malai",
            "यो काम धेरै राम्रो भयो",
        ] * 5
        for mode in ("bpe", "char_ngram", "word"):
            tok = build_bilstm_tokenizer(texts, mode=mode, vocab_size=200, min_freq=1, normalize=True)
            ids_clean = tok.encode("ramro", max_len=32)
            ids_noisy = tok.encode("ramrooo", max_len=32)
            self.assertEqual(ids_clean, ids_noisy)
            self.assertGreater(len(ids_clean), 0)

        tok_bpe = build_bilstm_tokenizer(texts, mode="bpe", vocab_size=200, min_freq=1, normalize=True)
        ds = TextDataset(texts[:4], [2, 2, 2, 0], tok_bpe, max_len=32)
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_batch)
        model = BiLSTMClassifier(vocab_size=tok_bpe.vocab_size, embed_dim=16, hidden_dim=16)
        preds, probs = bilstm_predict_probs_loader(model, loader, torch.device("cpu"))
        self.assertEqual(len(preds), 4)
        self.assertEqual(probs.shape, (4, 3))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))

        with tempfile.TemporaryDirectory() as tmp:
            bpe_dir = Path(tmp) / "bpe_ckpt"
            tok_bpe.save(bpe_dir)
            self.assertTrue((bpe_dir / "tokenizer.json").exists())

            ng_dir = Path(tmp) / "ng_ckpt"
            tok_ng = build_bilstm_tokenizer(texts, mode="char_ngram", vocab_size=200, min_freq=1)
            tok_ng.save(ng_dir)
            self.assertTrue((ng_dir / "vocab.json").exists())

    def test_real_data_oov_drops_sharply(self) -> None:
        train_df, val_df, _, trip_df = load_splits_and_triplets(ROOT, verify_frozen=True)
        train_texts = train_df["text"].astype(str).tolist()
        val_dev = val_df[val_df["script"] == "devanagari"]["text"].astype(str).tolist()
        val_rom = val_df[val_df["script"] == "romanized"]["text"].astype(str).tolist()
        trip_dev = trip_df[trip_df["script"] == "devanagari"]["text"].astype(str).tolist()

        tok_word = build_bilstm_tokenizer(train_texts, mode="word", vocab_size=30000, min_freq=2, normalize=False)
        tok_bpe = build_bilstm_tokenizer(train_texts, mode="bpe", vocab_size=8000, min_freq=2, normalize=True)
        tok_ng = build_bilstm_tokenizer(train_texts, mode="char_ngram", vocab_size=8000, min_freq=2, ngram_n=3, normalize=True)

        self.assertEqual(tok_bpe.compute_oov_rate(val_dev), 0.0)
        self.assertEqual(tok_bpe.compute_oov_rate(trip_dev), 0.0)
        self.assertGreater(tok_word.compute_oov_rate(val_dev), 0.0)

        oov_word_rom = tok_word.compute_oov_rate(val_rom)
        oov_bpe_rom = tok_bpe.compute_oov_rate(val_rom)
        oov_ng_rom = tok_ng.compute_oov_rate(val_rom)
        self.assertGreater(oov_word_rom, 0.10)
        self.assertLess(oov_bpe_rom, 0.005)
        self.assertLess(oov_ng_rom, 0.02)


class TestEnsembleModels(unittest.TestCase):
    def _make_synthetic_splits(self):
        val_df = pd.DataFrame(
            [
                {"id": "v1", "group_id": "g1", "script": "devanagari", "text": "राम्रो", "sentiment": "positive"},
                {"id": "v2", "group_id": "g2", "script": "romanized", "text": "naramro", "sentiment": "negative"},
                {"id": "v3", "group_id": "g3", "script": "code_mixed", "text": "thikai छ", "sentiment": "neutral"},
                {"id": "v4", "group_id": "g4", "script": "devanagari", "text": "खुसी", "sentiment": "positive"},
            ]
        )
        test_df = val_df.copy()
        test_df["id"] = ["t1", "t2", "t3", "t4"]
        trip_df = pd.DataFrame(
            [
                {"group_id": "tr1", "script": "devanagari", "text": "राम्रो", "sentiment": "positive"},
                {"group_id": "tr1", "script": "romanized", "text": "ramro", "sentiment": "positive"},
                {"group_id": "tr1", "script": "code_mixed", "text": "ramro छ", "sentiment": "positive"},
            ]
        )
        return val_df, test_df, trip_df

    def test_validation_weighting_strategies(self) -> None:
        val_df, _, _ = self._make_synthetic_splits()
        # Model A: 100% accurate on val
        p_a = np.array(
            [
                [0.05, 0.05, 0.90],
                [0.90, 0.05, 0.05],
                [0.05, 0.90, 0.05],
                [0.05, 0.05, 0.90],
            ]
        )
        # Model B: 50% accurate on val
        p_b = np.array(
            [
                [0.80, 0.10, 0.10],
                [0.10, 0.80, 0.10],
                [0.05, 0.90, 0.05],
                [0.05, 0.05, 0.90],
            ]
        )

        w_uni, f1s = compute_validation_weights(val_df, [p_a, p_b], weighting="uniform")
        self.assertTrue(np.allclose(w_uni, [0.5, 0.5]))
        self.assertGreater(f1s[0], f1s[1])

        for scheme in ("val_f1", "softmax_val_f1", "grid_search"):
            w, _ = compute_validation_weights(val_df, [p_a, p_b], weighting=scheme, grid_samples=200)
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
            self.assertTrue((w >= 0).all())
            self.assertGreater(w[0], w[1])

        blended = weighted_average_probs([p_a, p_b], [0.8, 0.2])
        self.assertEqual(probs_to_labels(blended), ["positive", "negative", "neutral", "positive"])

    def test_prob_validation_and_csv_alignment(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(np.array([[0.5, 0.5]]))  # wrong cols
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(np.array([[np.nan, 0.5, 0.5]]))
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(np.array([[-0.1, 0.6, 0.5]]))
        with self.assertRaises(ValueError):
            validate_and_normalize_probs(np.array([[0.0, 0.0, 0.0]]))

        val_df, test_df, trip_df = self._make_synthetic_splits()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, probs_val in [
                ("m1", np.array([[0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])),
                ("m2", np.array([[0.2, 0.2, 0.6], [0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.2, 0.1, 0.7]])),
            ]:
                save_model_outputs(
                    root / "results/dl" / key,
                    key,
                    {"model": key},
                    val_df,
                    probs_to_labels(probs_val),
                    test_df,
                    probs_to_labels(probs_val),
                    trip_df,
                    ["positive", "positive", "positive"],
                    val_probs=probs_val,
                    test_probs=probs_val,
                    triplets_probs=np.array([[0.1, 0.1, 0.8], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]]),
                )

            vp, tp, trp = load_or_compute_model_probs("m1", val_df, test_df, trip_df, root=root)
            self.assertEqual(vp.shape, (4, 3))
            self.assertEqual(tp.shape, (4, 3))
            self.assertEqual(trp.shape, (3, 3))

            # Misaligned IDs must raise ValueError
            bad_val = val_df.iloc[::-1].reset_index(drop=True)
            with self.assertRaises(ValueError):
                load_probs_csv(root / "results/dl/m1/probs_val.csv", bad_val)

    def test_compute_and_cache_probs_from_hf_checkpoint(self) -> None:
        val_df, test_df, trip_df = self._make_synthetic_splits()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir = root / "checkpoints" / "tiny_hf"
            ckpt_dir.mkdir(parents=True)
            res_dir = root / "results/dl" / "tiny_hf"
            res_dir.mkdir(parents=True)
            (res_dir / "config.json").write_text(
                json.dumps({"model": "TinyHF", "max_len": 16, "normalize": True}),
                encoding="utf-8",
            )

            vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "ramro": 4, "naramro": 5, "छ": 6}
            tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            ft = BertTokenizerFast(
                tokenizer_object=tok,
                unk_token="[UNK]",
                pad_token="[PAD]",
                cls_token="[CLS]",
                sep_token="[SEP]",
            )
            ft.save_pretrained(ckpt_dir)
            cfg = BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                num_labels=3,
            )
            BertForSequenceClassification(cfg).save_pretrained(ckpt_dir)

            vp, tp, trp = load_or_compute_model_probs(
                "tiny_hf",
                val_df,
                test_df,
                trip_df,
                root=root,
                batch_size=2,
                save_missing_probs=True,
            )
            self.assertEqual(vp.shape, (len(val_df), 3))
            self.assertEqual(tp.shape, (len(test_df), 3))
            self.assertEqual(trp.shape, (len(trip_df), 3))
            self.assertTrue(np.allclose(vp.sum(axis=1), 1.0, atol=1e-5))
            for fname in ("probs_val.csv", "probs_test.csv", "probs_triplets.csv"):
                self.assertTrue((res_dir / fname).exists())


if __name__ == "__main__":
    unittest.main()
