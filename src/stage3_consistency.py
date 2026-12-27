# -*- coding: utf-8 -*-
"""Stage 3 train-only three-view JS consistency helpers.

Stage 3 consumes the separate Stage 2 train-only artifacts
(``train_stage2_augmented.csv`` and ``train_stage2_pairs.csv``) and builds
three aligned views for every Devanagari/Romanized pair:

1. the Devanagari source text;
2. the paired Romanized text (real or synthetic from Stage 2);
3. a train-only stochastic Romanized transliteration variant (from the Stage 2
   augmented table when available, otherwise generated deterministically).

The three views share one sentiment label.  Consistency is enforced with the
generalized Jensen--Shannon divergence across all three predicted
distributions.  Validation/test splits and the frozen 68 triplets are never
used for building records; lambda selection uses validation metrics only.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import torch
import torch.nn.functional as F

from src.cross_script_eval import LABELS, sha256_file
from src.split_utils import normalize_text
from src.transliteration import transliterate_devanagari_to_roman

DEFAULT_SEED = 42
VIEW_COUNT = 3
# Validation-only tuning grid for lambda in S3.
STAGE3_LAMBDA_GRID = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
LAMBDA_MIN = 0.1
LAMBDA_MAX = 2.0

AUGMENTED_REQUIRED_COLUMNS = [
    "id",
    "group_id",
    "text",
    "sentiment",
    "script",
    "source",
    "aug_type",
    "parent_id",
    "variant_index",
]
PAIR_REQUIRED_COLUMNS = [
    "pair_id",
    "group_id",
    "source_row_id",
    "text",
    "pair_text",
    "sentiment",
    "pair_type",
]

STAGE2_AUGMENTED_PATH = Path("data/stage2/processed/train_stage2_augmented.csv")
STAGE2_PAIRS_PATH = Path("data/stage2/processed/train_stage2_pairs.csv")
FROZEN_TRIPLETS_PATH = Path("data/controlled/cross_script_triplets_final.csv")
FROZEN_RECORD_PATH = Path("data/controlled/FROZEN.json")


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _validate_lambda(consistency_lambda: float) -> float:
    lam = float(consistency_lambda)
    if not (LAMBDA_MIN <= lam <= LAMBDA_MAX):
        raise ValueError(
            f"consistency_lambda must be in [{LAMBDA_MIN}, {LAMBDA_MAX}], got {lam}"
        )
    return lam


def load_stage3_inputs(
    root: Path | str,
    augmented_path: Path | str | None = None,
    pairs_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Stage 2 train-only augmented rows and consistency pairs."""
    root = Path(root)
    aug_path = Path(augmented_path) if augmented_path is not None else root / STAGE2_AUGMENTED_PATH
    pair_path = Path(pairs_path) if pairs_path is not None else root / STAGE2_PAIRS_PATH
    if not aug_path.exists():
        raise FileNotFoundError(f"Missing Stage 2 augmented table: {aug_path}")
    if not pair_path.exists():
        raise FileNotFoundError(f"Missing Stage 2 pair table: {pair_path}")
    augmented = pd.read_csv(aug_path)
    pairs = pd.read_csv(pair_path)
    return augmented, pairs


def _load_eval_reference_texts(root: Path) -> list[str]:
    texts: list[str] = []
    for rel in (
        "data/splits/validation.csv",
        "data/splits/test.csv",
        "data/controlled/cross_script_source.csv",
        FROZEN_TRIPLETS_PATH,
    ):
        path = root / rel
        if path.exists():
            df = pd.read_csv(path)
            if "text" in df.columns:
                texts.extend(df["text"].fillna("").astype(str).tolist())
    triplets = root / FROZEN_TRIPLETS_PATH
    if triplets.exists():
        df = pd.read_csv(triplets)
        for col in ("devanagari", "romanized", "code_mixed"):
            if col in df.columns:
                texts.extend(df[col].fillna("").astype(str).tolist())
    return texts


def validate_stage3_training_inputs(
    root: Path | str,
    augmented_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
) -> dict[str, bool]:
    """Check Stage 2 artifacts, provenance alignment and eval leakage isolation."""
    root = Path(root)
    frozen_path = root / FROZEN_RECORD_PATH
    frozen_ok = False
    if frozen_path.exists() and (root / FROZEN_TRIPLETS_PATH).exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen_ok = sha256_file(root / FROZEN_TRIPLETS_PATH) == frozen.get("sha256")

    aug_cols = set(AUGMENTED_REQUIRED_COLUMNS).issubset(augmented_df.columns)
    pair_cols = set(PAIR_REQUIRED_COLUMNS).issubset(pairs_df.columns)

    aug_has = lambda col: col in augmented_df.columns
    pair_has = lambda col: col in pairs_df.columns

    aug_labels_ok = bool(aug_has("sentiment") and augmented_df["sentiment"].isin(LABELS).all())
    pair_labels_ok = bool(pair_has("sentiment") and pairs_df["sentiment"].isin(LABELS).all())
    aug_ids_unique = bool(aug_has("id") and not augmented_df["id"].astype(str).duplicated().any())
    pair_ids_unique = bool(
        pair_has("pair_id") and not pairs_df["pair_id"].astype(str).duplicated().any()
    )
    aug_texts_nonempty = bool(
        aug_has("text")
        and (augmented_df["text"].fillna("").astype(str).str.strip() != "").all()
    )
    pair_texts_nonempty = bool(
        pair_has("text")
        and pair_has("pair_text")
        and (pairs_df["text"].fillna("").astype(str).str.strip() != "").all()
        and (pairs_df["pair_text"].fillna("").astype(str).str.strip() != "").all()
    )

    aug_id_set = set(augmented_df["id"].astype(str)) if aug_has("id") else set()
    pair_source_ids_known = bool(
        pair_has("source_row_id")
        and pairs_df["source_row_id"].astype(str).isin(aug_id_set).all()
    )
    pair_labels_match_source = False
    if pair_has("source_row_id") and aug_has("id") and aug_has("sentiment") and pair_has("sentiment"):
        label_map = augmented_df.assign(id=augmented_df["id"].astype(str)).drop_duplicates("id").set_index("id")["sentiment"]
        mapped = pairs_df["source_row_id"].astype(str).map(label_map)
        pair_labels_match_source = bool(
            mapped.notna().all() and (mapped.to_numpy() == pairs_df["sentiment"].astype(str).to_numpy()).all()
        )

    eval_norm = {normalize_text(t) for t in _load_eval_reference_texts(root) if str(t).strip()}
    eval_norm.discard("")
    aug_texts = (
        augmented_df["text"].fillna("").astype(str).map(normalize_text).tolist()
        if aug_has("text")
        else []
    )
    pair_texts: list[str] = []
    if pair_has("text"):
        pair_texts.extend(pairs_df["text"].fillna("").astype(str).map(normalize_text).tolist())
    if pair_has("pair_text"):
        pair_texts.extend(pairs_df["pair_text"].fillna("").astype(str).map(normalize_text).tolist())
    no_eval_exact_overlap = bool(
        not any(t in eval_norm for t in aug_texts + pair_texts if t)
    )

    return {
        "frozen_triplets_hash_ok": bool(frozen_ok),
        "augmented_columns_present": bool(aug_cols),
        "pairs_columns_present": bool(pair_cols),
        "augmented_labels_valid": aug_labels_ok,
        "pairs_labels_valid": pair_labels_ok,
        "augmented_ids_unique": aug_ids_unique,
        "pairs_ids_unique": pair_ids_unique,
        "augmented_texts_nonempty": aug_texts_nonempty,
        "pairs_texts_nonempty": pair_texts_nonempty,
        "pair_source_ids_known": pair_source_ids_known,
        "pair_labels_match_source": pair_labels_match_source,
        "no_exact_eval_or_triplet_overlap": no_eval_exact_overlap,
    }


def build_three_view_records(
    augmented_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build paired three-view records plus unpaired augmented rows.

    Returns ``(records, stats)``.  Each record has keys ``record_id``,
    ``group_id``, ``source_row_id``, ``text``, ``pair_text``, ``third_text``,
    ``views`` (list of three texts; unpaired records use one view),
    ``has_triplet``, ``sentiment``, ``pair_type``, ``source``,
    ``source_group``, ``original_language`` and ``third_view_origin``.

    Paired records replace their source Devanagari row, the chosen augmented
    transliteration variant and (when an exact match exists) the paired
    Romanized row in the unpaired pool, avoiding duplicate CE examples.
    """
    missing_aug = [c for c in AUGMENTED_REQUIRED_COLUMNS if c not in augmented_df.columns]
    missing_pairs = [c for c in PAIR_REQUIRED_COLUMNS if c not in pairs_df.columns]
    if missing_aug:
        raise ValueError(f"Stage 2 augmented table missing columns: {missing_aug}")
    if missing_pairs:
        raise ValueError(f"Stage 2 pair table missing columns: {missing_pairs}")

    aug = augmented_df.copy()
    pairs = pairs_df.copy()
    aug["id_str"] = aug["id"].astype(str)
    aug["parent_id_str"] = aug["parent_id"].astype(str)
    pairs["pair_id_str"] = pairs["pair_id"].astype(str)
    pairs["source_row_id_str"] = pairs["source_row_id"].astype(str)

    # Augmented transliteration variants keyed by their parent real row.
    translit_by_parent: dict[str, list[tuple[int, str, str]]] = {}
    translit_rows = aug[aug["aug_type"].astype(str) == "translit_stochastic"].copy()
    translit_rows["variant_int"] = (
        pd.to_numeric(translit_rows["variant_index"], errors="coerce").fillna(0).astype(int)
    )
    for row in translit_rows.sort_values(
        ["parent_id_str", "variant_int", "id_str"], kind="mergesort"
    ).itertuples(index=False):
        translit_by_parent.setdefault(str(row.parent_id_str), []).append(
            (int(row.variant_int), str(row.id_str), _as_text(row.text))
        )

    # Exact augmented-row lookup for removing paired Romanized rows from the
    # unpaired pool when they match (group_id, text, sentiment).
    exact_lookup: dict[tuple[str, str, str], list[str]] = {}
    if {"group_id", "text", "sentiment"}.issubset(aug.columns):
        for row in aug.itertuples(index=False):
            key = (str(row.group_id), _as_text(row.text), str(row.sentiment))
            exact_lookup.setdefault(key, []).append(str(row.id_str))

    records: list[dict[str, Any]] = []
    used_aug_ids: set[str] = set()
    pair_stats: dict[str, int] = {}
    source_stats: dict[str, int] = {}
    origin_counts = {"augmented_translit": 0, "generated_translit": 0}
    conflicting = 0
    source_labels = aug.drop_duplicates("id_str").set_index("id_str")["sentiment"].to_dict()

    for idx, row in enumerate(pairs.itertuples(index=False)):
        pair_id = str(row.pair_id_str)
        source_id = str(row.source_row_id_str)
        dev = _as_text(row.text)
        pair_text = _as_text(row.pair_text)
        sentiment = str(row.sentiment)
        if not dev.strip() or not pair_text.strip():
            raise ValueError(f"Empty text in Stage 2 pair {pair_id}")
        if sentiment not in LABELS:
            raise ValueError(f"Invalid sentiment in Stage 2 pair {pair_id}: {sentiment}")

        # Confirm source row label consistency when the source is present.
        if source_id in source_labels and str(source_labels[source_id]) != sentiment:
            conflicting += 1
            raise ValueError(
                f"Pair {pair_id} label {sentiment!r} disagrees with source row {source_id}"
            )

        third_text = ""
        third_origin = "generated_translit"
        candidates = [
            (tid, text)
            for _, tid, text in translit_by_parent.get(source_id, [])
            if text.strip() and text != dev
        ]
        # Prefer a variant distinct from the paired Romanized text.
        chosen = next((item for item in candidates if item[1] != pair_text), None)
        if chosen is None and candidates:
            chosen = candidates[0]
        if chosen is not None:
            third_text = chosen[1]
            used_aug_ids.add(chosen[0])
            third_origin = "augmented_translit"
        else:
            rng = random.Random(int(seed) + idx)
            third_text = transliterate_devanagari_to_roman(dev, rng=rng)
            if not third_text.strip() or third_text == dev:
                third_text = transliterate_devanagari_to_roman(dev, rng=None)
            if not third_text.strip():
                third_text = pair_text
        origin_counts[third_origin] = origin_counts.get(third_origin, 0) + 1

        used_aug_ids.add(source_id)
        # Remove one exact paired Romanized row from the unpaired pool.
        key = (str(row.group_id), pair_text, sentiment)
        for candidate_id in exact_lookup.get(key, []):
            if candidate_id not in used_aug_ids:
                used_aug_ids.add(candidate_id)
                break

        record = {
            "record_id": pair_id,
            "group_id": str(row.group_id),
            "source_row_id": source_id,
            "text": dev,
            "pair_text": pair_text,
            "third_text": third_text,
            "views": [dev, pair_text, third_text],
            "has_triplet": True,
            "sentiment": sentiment,
            "pair_type": str(row.pair_type),
            "source": _as_text(row.source) if "source" in pairs.columns else "",
            "source_group": _as_text(getattr(row, "source_group", "")),
            "original_language": _as_text(getattr(row, "original_language", "")),
            "third_view_origin": third_origin,
        }
        records.append(record)
        pair_type = record["pair_type"]
        pair_stats[pair_type] = pair_stats.get(pair_type, 0) + 1
        source_stats[record["source"]] = source_stats.get(record["source"], 0) + 1

    unpaired_rows = aug[~aug["id_str"].isin(used_aug_ids)]
    for row in unpaired_rows.itertuples(index=False):
        text = _as_text(row.text)
        sentiment = str(row.sentiment)
        if not text.strip() or sentiment not in LABELS:
            continue
        records.append(
            {
                "record_id": str(row.id_str),
                "group_id": str(row.group_id),
                "source_row_id": str(row.id_str),
                "text": text,
                "pair_text": "",
                "third_text": "",
                "views": [text],
                "has_triplet": False,
                "sentiment": sentiment,
                "pair_type": "unpaired",
                "source": _as_text(row.source),
                "source_group": _as_text(getattr(row, "source_group", "")),
                "original_language": _as_text(getattr(row, "original_language", "")),
                "third_view_origin": "",
            }
        )

    paired_records = sum(1 for r in records if r["has_triplet"])
    unpaired_records = len(records) - paired_records
    stats = {
        "paired_records": int(paired_records),
        "unpaired_records": int(unpaired_records),
        "total_records": int(len(records)),
        "total_view_examples": int(paired_records * VIEW_COUNT + unpaired_records),
        "pairs_by_type": {str(k): int(v) for k, v in sorted(pair_stats.items())},
        "paired_by_source": {str(k): int(v) for k, v in sorted(source_stats.items())},
        "third_view_origin": {k: int(v) for k, v in origin_counts.items()},
        "used_augmented_rows": int(len(used_aug_ids)),
        "conflicting_pair_source_labels": int(conflicting),
        "seed": int(seed),
    }
    return records, stats


def js_divergence_multi(
    logits_list: Iterable[torch.Tensor], eps: float = 1e-8
) -> torch.Tensor:
    """Generalized Jensen--Shannon divergence across K logits tensors.

    Returns per-example divergence in nats, bounded by ``log(K)``.  For three
    views this is ``1/3 * sum_i KL(p_i || mean(p))``.
    """
    logits = list(logits_list)
    if len(logits) < 2:
        raise ValueError("js_divergence_multi requires at least two logits tensors")
    ref_shape = logits[0].shape
    for item in logits:
        if item.shape != ref_shape:
            raise ValueError("All logits tensors must have the same shape")
    probs = [torch.softmax(item.float(), dim=-1).clamp_min(eps) for item in logits]
    mean_prob = torch.stack(probs, dim=0).mean(dim=0)
    kl_sum = torch.zeros(ref_shape[:-1], dtype=torch.float32, device=logits[0].device)
    for p in probs:
        kl_sum = kl_sum + (p * (p.log() - mean_prob.log())).sum(dim=-1)
    return kl_sum / float(len(probs))


def js_divergence_three_views(
    logits_a: torch.Tensor, logits_b: torch.Tensor, logits_c: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Three-way generalized JS divergence for (Devanagari, pair, variant)."""
    return js_divergence_multi([logits_a, logits_b, logits_c], eps=eps)


def three_view_consistency_loss(
    view_logits: Iterable[torch.Tensor],
    labels: torch.Tensor,
    consistency_lambda: float = 1.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """CE on every view plus lambda times three-way JS consistency.

    Assumes all views share the same labels and each tensor has shape
    ``(batch, num_classes)``.  Matches the S3 training objective on paired
    batches.
    """
    logits = list(view_logits)
    if len(logits) != VIEW_COUNT:
        raise ValueError(f"Expected {VIEW_COUNT} view logits, got {len(logits)}")
    lam = float(consistency_lambda)
    if lam < 0:
        raise ValueError("consistency_lambda must be non-negative")
    batch_size = int(labels.size(0))
    ce_sum = torch.zeros((), dtype=torch.float32, device=logits[0].device)
    for item in logits:
        ce = F.cross_entropy(
            item, labels, reduction="none", label_smoothing=label_smoothing
        )
        ce_sum = ce_sum + ce.sum()
    js = js_divergence_three_views(logits[0], logits[1], logits[2])
    return (ce_sum + lam * js.sum()) / float(max(batch_size, 1))


def summarize_validation_lambda_results(
    results_dir: Path | str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a validation-only lambda comparison table and choose the best run.

    Reads ``config.json`` and only the ``validation`` block of ``metrics.json``;
    test/triplet metrics are intentionally ignored for lambda selection.
    """
    results_dir = Path(results_dir)
    rows: list[dict[str, Any]] = []
    if results_dir.exists():
        for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
            config_path = run_dir / "config.json"
            metrics_path = run_dir / "metrics.json"
            if not config_path.exists() or not metrics_path.exists():
                continue
            config = json.loads(config_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            val = metrics.get("validation", {})
            if not val:
                continue
            row: dict[str, Any] = {
                "run_key": run_dir.name,
                "model": config.get("model", metrics.get("model", "")),
                "consistency_lambda": float(config.get("consistency_lambda", 0.0)),
                "seed": int(config.get("seed", 0)),
                "val_accuracy": float(val.get("accuracy", 0.0)),
                "val_macro_f1": float(val.get("macro_f1", 0.0)),
            }
            per_script = val.get("per_script", {}) or {}
            for script_name in sorted(per_script):
                row[f"val_{script_name}_macro_f1"] = float(
                    per_script[script_name].get("macro_f1", 0.0)
                )
            per_class = val.get("per_class", {}) or {}
            for label_name in LABELS:
                row[f"val_{label_name}_f1"] = float(
                    (per_class.get(label_name, {}) or {}).get("f1", 0.0)
                )
            rows.append(row)

    columns = [
        "run_key",
        "model",
        "consistency_lambda",
        "seed",
        "val_accuracy",
        "val_macro_f1",
    ]
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=columns), {}
    extra = sorted(c for c in table.columns if c not in columns)
    table = table.reindex(columns=columns + extra)
    table = table.sort_values(
        ["val_macro_f1", "val_accuracy", "consistency_lambda", "run_key"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    best = {
        str(key): (value.item() if hasattr(value, "item") else value)
        for key, value in table.iloc[0].to_dict().items()
    }
    return table, best
