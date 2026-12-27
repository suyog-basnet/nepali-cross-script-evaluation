# -*- coding: utf-8 -*-
"""Stage 2 data helpers: real Romanized/code-mixed data and train-only augmentation.

This module is deliberately separate from the baseline split/rebuild pipeline.
It never modifies ``data/splits/`` or ``data/controlled/``.  It:

1. Standardises external real Nepali sources (NepEMO, Nepal Border sentiment,
   and an optional weak product-review source) into one schema;
2. sanitises URLs/emails/usernames/mentions, removes conflicting/duplicate
   rows and rejects exact/near-duplicate leakage against validation, test and
   the frozen controlled triplet source pool;
3. builds train-only Romanized spelling-variant augmentation and multi-variant
   stochastic Devanagari->Romanized augmentation;
4. exports real (Devanagari, Romanized) train pairs and synthetic pairs for
   Stage 3 consistency training.

All functions are deterministic for a fixed seed and preserve the original
sentiment label of every source row and augmented variant.
"""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.cross_script_eval import sha256_file
from src.split_utils import (
    LABELS,
    NEAR_DUPLICATE_THRESHOLD,
    max_cosine_similarity,
    normalize_text,
)
from src.transliteration import (
    DEVANAGARI_RE,
    transliterate_devanagari_to_roman,
)

DEFAULT_SEED = 42
DEFAULT_TRANSLIT_VARIANTS = 2
DEFAULT_SPELLING_TOKEN_PROB = 0.5

# NepEMO numeric sentiment codes documented in the paper/repository:
# 0 = Neutral, 1 = Positive, 2 = Negative.
NEPEMO_LABEL_MAP = {0: "neutral", 1: "positive", 2: "negative"}

SOURCE_PRIORITY = {
    "nepemo": 0,
    "unicorn_gold": 1,
    "unicorn_silver": 2,
    "kaggle_erabhash": 3,
}

# Dataset-family grouping used for provenance / split isolation auditing.
SOURCE_GROUP = {
    "nepemo": "nepemo",
    "unicorn_gold": "unicorn",
    "unicorn_silver": "unicorn",
    "kaggle_erabhash": "kaggle_erabhash",
    "original_train": "original_train",
}

SOURCE_INFO = {
    "nepemo": {
        "name": "NepEMO",
        "url": "https://github.com/tejshahi/Nepali-Reddit-NepEMO-/blob/main/labeled_dataset.csv",
        "canonical_url": "https://github.com/Sameer67/Nepali-Reddit-NepEMO-",
        "license": "Research and academic use only (no commercial use without permission)",
        "citation": "Sitoula et al. (2025), NepEMO, arXiv:2512.22823",
        "label_quality": "manual",
        "default_include": True,
        "notes": (
            "4,462 Reddit posts; 961 non-English/code-mixed rows. We retain only "
            "rows whose Language metadata is non-empty and not 'English'."
        ),
    },
    "unicorn_gold": {
        "name": "Nepal Border Sentiment Dataset - manually reviewed subset",
        "url": "https://huggingface.co/datasets/unicorn-s/nepal-border-sentiment-dataset",
        "license": "MIT",
        "citation": "unicorn-s, Nepal Border Sentiment Dataset (Hugging Face)",
        "label_quality": "manual_single_annotator",
        "default_include": True,
        "notes": (
            "300 manually verified YouTube comments (single annotator), 3-class "
            "sentiment, topical (2026 Nepal-India border discussion)."
        ),
    },
    "unicorn_silver": {
        "name": "Nepal Border Sentiment Dataset - silver subset",
        "url": "https://huggingface.co/datasets/unicorn-s/nepal-border-sentiment-dataset",
        "license": "MIT",
        "citation": "unicorn-s, Nepal Border Sentiment Dataset (Hugging Face)",
        "label_quality": "silver_auto",
        "default_include": False,
        "notes": (
            "Auto-labelled with cardiffnlp/twitter-xlm-roberta-base-sentiment; "
            "excluded from the default training bundle because agreement with "
            "the manually reviewed subset is only ~63%."
        ),
    },
    "kaggle_erabhash": {
        "name": "Romanized Nepali Sentiment Analysis Dataset (Kaggle)",
        "url": "https://www.kaggle.com/datasets/erabhash/romanized-nepali-sentiment-analysis-dataset",
        "license": "CC BY 4.0",
        "citation": "erabhash, Romanized Nepali Sentiment Analysis Dataset (Kaggle)",
        "label_quality": "weak",
        "default_include": False,
        "notes": (
            "Distributed as augmented_sentiment_data.csv (37,809 rows, 4,085 "
            "unique texts, mostly English product reviews). We keep only unique "
            "rows with Nepali cues and exclude them from the default bundle; "
            "available as an optional weak-label ablation source."
        ),
    },
}

EXTERNAL_COLUMNS = [
    "id",
    "group_id",
    "text",
    "sentiment",
    "script",
    "source",
    "source_group",
    "source_id",
    "label_quality",
    "default_include",
    "original_language",
    "original_script",
]

TRAIN_BUNDLE_COLUMNS = [
    "id",
    "group_id",
    "text",
    "sentiment",
    "script",
    "source",
    "source_group",
    "source_id",
    "label_quality",
    "default_include",
    "original_language",
    "original_script",
    "is_augmented",
    "aug_type",
    "base_id",
    "parent_id",
    "variant_index",
    "seed",
]

PAIR_COLUMNS = [
    "pair_id",
    "group_id",
    "source_row_id",
    "text",
    "pair_text",
    "sentiment",
    "pair_type",
    "source",
    "source_group",
    "original_language",
]

# Cues for the optional weak product-review source.  The first block mirrors
# the project's existing heuristic NEP list; the second block adds common
# Nepali words seen in Romanized product reviews.
ROMANIZED_NEPALI_CUES = frozenset(
    """
    ko ka ki ma lai le ho hoo hun hunx huncha hunu hola hai xa cha chha xan chan
    chhan chu xu xau ra ani yo tyo ke k ta nai pani ni kasto kasari kina kati
    hami timi tapai tapaiko hajur mero timro tero uha uni haru haruko garna
    garnu garxa garcha gare bhayo vayo bhanera vanera bhane vane vaneko gareko
    dherai ramro naya aja aaja aba aile ahile pachi paxi sabai ho hoina haina
    yati yeti jasto yasto testo yesto dai bhai didi bahini baini aama buwa
    nagarnu hera herna hernu lagyo lagxa raixa thiyo xaina chaina bhako vako
    vayeko bho vo vai bhanda vanda dekhi sanga man parcha parxa paryo
    ekdam ekdum dami babal layo raixw xaa xain chains chainchaa hunxa garne
    pathako pathaeko pathaideko aayo aayena aaye aayexa aayaxa diyeko malai
    maile tapain thorai mitho naramro thik thikai sasto mahango paisa wasul
    hajurharu hajurharule kina kasari kaha kata bujh bujhe sakin sakyo milena
    milyo raixan garyo garda gardai garera gari gar bujhnu bhanne bhaneko
    """.split()
)

# English/loanword tokens that occur in (or are one spelling rule away from)
# the transliterated Devanagari vocabulary.  They are never used as spelling-
# variant sources or targets, so English/international words inside Romanized
# or code-mixed rows are not corrupted (e.g. good->gud, video->bideo).
# Generated as the intersection of the train+external Devanagari closure with
# the Google 10k English list, sklearn ENGLISH_STOP_WORDS and prepare_triplets
# ENG list.
COMMON_ENGLISH_GUARD = frozenset(
    """
    a aa ab ae age ago ai aj aka ala ali am ana anna anne anti anyone april
    are ata ati au avi aye ba bad bag bali ban banana band bangladesh banner
    bar bare base bat be ben bhutan bi bid big bike bin bo bras british bro
    but ch chad chain chains chan chaos char chat chi china da dale dam dan
    das dash dat data de den des dev di die diy do don dos drama du dubai dui
    eu fa fail fan far fat foto fri ga gain gate gem global got gun guru ha
    halo ham hans has hat he her here hi hide hindu hit ho hon hop hu ie isa
    islam ja jam jan jane jar jay je jo jon josh jun k ka kai karma kate katie
    ken kinda king ko la lan lane las lat lay le len leu li lid lie limit line
    lo log long lot lu ma mag mai male mam man mar mat mate mayor me med men
    mi milan mile min mini mo mom mon mu mud mug muslim mustang na nam name
    nasa nav ne nepal ni no novel nu om oman pa pad pakistan pal pan par para
    parking pas pat path paul pay pet photo pi plan po pod portal pray printed
    ra raid ram ran rat ray re red regular ri rip rod ru rug run sa sad said
    sake same san sans santa sara sas sat saudi say se ser set ship shit si
    signal sin sip sir sit skip so sofa song sri star su sudan sun ta tab tank
    tar tba te tel than they thin thing this thomas ti tim tin to top tray tu
    two uganda uni usa va van var vat ve vi vid viral visa wa wan wanted was
    waste we web wi win wishes wu x xi ya ye yen yes yo yu
    """.split()
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+")
REDDIT_USER_RE = re.compile(r"(?<!\w)u/[A-Za-z0-9_-]+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
# Phone numbers / order IDs: runs of 9+ digits (URLs are removed first).
LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{9,}(?!\d)")
WHITESPACE_RE = re.compile(r"\s+")

# Single-step Romanized Nepali spelling rules: (pattern, replacement choices).
SPELLING_RULES: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"chh"), ["ch", "x"]),
    (re.compile(r"x"), ["chh", "ch"]),
    (re.compile(r"aa"), ["a"]),
    (re.compile(r"ee"), ["i"]),
    (re.compile(r"oo"), ["u"]),
    (re.compile(r"sh"), ["s"]),
    (re.compile(r"ph"), ["f"]),
    (re.compile(r"bh"), ["v"]),
    (re.compile(r"(?<!b)v(?!h)"), ["b", "w"]),
    (re.compile(r"w"), ["v", "b"]),
]


def sanitize_external_text(text: object) -> str:
    """Lightly sanitise external web text while preserving Nepali content.

    Removes URLs, emails, Reddit ``u/`` references, ``@`` handles, markdown
    bold markers and long digit runs (9+ digits, e.g. phone/order IDs);
    converts literal escaped newlines to spaces; collapses whitespace.  Emojis
    and Devanagari marks are preserved.
    """
    if text is None:
        return ""
    if isinstance(text, float) and np.isnan(text):
        return ""
    t = html.unescape(str(text))
    t = t.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = REDDIT_USER_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = LONG_DIGIT_RE.sub(" ", t)
    t = t.replace("**", " ")
    t = WHITESPACE_RE.sub(" ", t).strip()
    return t


def detect_script(text: object) -> str:
    """Return devanagari, romanized, code_mixed, or other."""
    t = str(text)
    has_dev = bool(DEVANAGARI_RE.search(t))
    has_latin = bool(re.search(r"[A-Za-z]", t))
    if has_dev and has_latin:
        return "code_mixed"
    if has_dev:
        return "devanagari"
    if has_latin:
        return "romanized"
    return "other"


def _make_external_frame(
    *,
    source: str,
    source_ids: Iterable[str],
    texts: Iterable[object],
    sentiments: Iterable[object],
    label_quality: str,
    default_include: bool,
    original_language: Iterable[object] | None = None,
) -> pd.DataFrame:
    raw_texts = ["" if (t is None or (isinstance(t, float) and np.isnan(t))) else str(t) for t in texts]
    texts = [sanitize_external_text(t) for t in raw_texts]
    sentiments = [str(s).strip().lower() for s in sentiments]
    source_ids = [str(x) for x in source_ids]
    if original_language is None:
        language = [""] * len(texts)
    else:
        language = [
            "" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v).strip()
            for v in original_language
        ]
    frame = pd.DataFrame(
        {
            "source": source,
            "source_group": SOURCE_GROUP[source],
            "source_id": source_ids,
            "text": texts,
            "sentiment": sentiments,
            "script": [detect_script(t) for t in texts],
            "label_quality": label_quality,
            "default_include": bool(default_include),
            "original_language": language,
            "original_script": [detect_script(t) for t in raw_texts],
        }
    )
    return frame


def load_nepemo_rows(raw_dir: Path) -> pd.DataFrame:
    """Load the non-English/code-mixed rows of NepEMO."""
    path = Path(raw_dir) / "nepemo" / "labeled_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing NepEMO raw file: {path}")
    df = pd.read_csv(path)
    required = {"post_id", "title", "selftext", "Language", "Sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"NepEMO file missing columns: {sorted(missing)}")

    language = df["Language"].fillna("").astype(str).str.strip()
    keep = (language != "") & (language.str.lower() != "english")
    df = df.loc[keep].copy()
    df["_language"] = language.loc[keep].to_numpy()

    text = (
        df["title"].fillna("").astype(str).str.strip()
        + " "
        + df["selftext"].fillna("").astype(str).str.strip()
    )
    labels = df["Sentiment"].map(NEPEMO_LABEL_MAP)
    if labels.isna().any():
        bad = sorted(set(df.loc[labels.isna(), "Sentiment"].tolist()))
        raise ValueError(f"Unexpected NepEMO Sentiment values: {bad}")

    frame = _make_external_frame(
        source="nepemo",
        source_ids=[f"post_{x}" for x in df["post_id"].astype(str)],
        texts=text,
        sentiments=labels,
        label_quality="manual",
        default_include=True,
        original_language=df["_language"],
    )
    return frame


def load_unicorn_rows(raw_dir: Path) -> pd.DataFrame:
    """Load the manually reviewed (gold) and auto-labelled (silver) subsets."""
    raw_dir = Path(raw_dir)
    gold_path = raw_dir / "unicorn_comments_manual_review.csv"
    silver_path = raw_dir / "unicorn_nepal_comments_labelled.csv"
    for path in (gold_path, silver_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing Nepal Border raw file: {path}")

    gold = pd.read_csv(gold_path)
    silver = pd.read_csv(silver_path)
    for name, df in (("gold", gold), ("silver", silver)):
        missing = {"comment", "sentiment"} - set(df.columns)
        if missing:
            raise ValueError(f"Unicorn {name} file missing columns: {sorted(missing)}")

    gold_frame = _make_external_frame(
        source="unicorn_gold",
        source_ids=[f"row{i}" for i in range(len(gold))],
        texts=gold["comment"],
        sentiments=gold["sentiment"],
        label_quality="manual_single_annotator",
        default_include=True,
    )
    silver_frame = _make_external_frame(
        source="unicorn_silver",
        source_ids=[f"row{i}" for i in range(len(silver))],
        texts=silver["comment"],
        sentiments=silver["sentiment"],
        label_quality="silver_auto",
        default_include=False,
    )
    return pd.concat([gold_frame, silver_frame], ignore_index=True)


def load_kaggle_rows(raw_dir: Path) -> pd.DataFrame:
    """Load the optional weak Kaggle product-review source (Nepali cues only)."""
    path = Path(raw_dir) / "kaggle" / "augmented_sentiment_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Kaggle raw file: {path}")
    df = pd.read_csv(path)
    missing = {"review_content", "sentiment"} - set(df.columns)
    if missing:
        raise ValueError(f"Kaggle file missing columns: {sorted(missing)}")
    df = df.copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df = df[df["sentiment"].isin(LABELS)].copy()
    texts = df["review_content"].map(sanitize_external_text)
    # Require at least one Romanized Nepali cue token to exclude the large
    # majority of English-only product reviews in this file.
    keep = texts.map(
        lambda t: any(
            w in ROMANIZED_NEPALI_CUES for w in re.findall(r"[a-z]+", t.lower())
        )
    )
    df = df.loc[keep].copy()
    frame = _make_external_frame(
        source="kaggle_erabhash",
        source_ids=[f"row{i}" for i in df.index],
        texts=texts.loc[keep],
        sentiments=df["sentiment"],
        label_quality="weak",
        default_include=False,
    )
    return frame


def load_external_sources(raw_dir: Path) -> pd.DataFrame:
    """Load and standardise all external real data sources."""
    parts = [load_nepemo_rows(raw_dir), load_unicorn_rows(raw_dir), load_kaggle_rows(raw_dir)]
    frame = pd.concat(parts, ignore_index=True)
    # Preserve deterministic source priority order for reproducible filtering.
    frame["_priority"] = frame["source"].map(SOURCE_PRIORITY).astype(int)
    frame["_row_order"] = np.arange(len(frame), dtype=int)
    return frame


def _exclusions_frame(
    rows: pd.DataFrame,
    reason: str,
    max_eval_cos: pd.Series | None = None,
    max_train_cos: pd.Series | None = None,
) -> pd.DataFrame:
    cols = [
        "source",
        "source_group",
        "source_id",
        "text",
        "sentiment",
        "script",
        "label_quality",
        "default_include",
        "original_language",
        "original_script",
    ]
    out = rows.reindex(columns=cols).copy()
    out["reason"] = reason
    out["max_eval_cosine"] = (
        max_eval_cos.reindex(rows.index).to_numpy() if max_eval_cos is not None else np.nan
    )
    out["max_train_cosine"] = (
        max_train_cos.reindex(rows.index).to_numpy() if max_train_cos is not None else np.nan
    )
    return out


def filter_and_deduplicate_external(
    external: pd.DataFrame,
    eval_reference_texts: Iterable[object],
    train_reference_texts: Iterable[object] | None = None,
    near_threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean, deduplicate and leakage-filter standardised external rows.

    Priority order for duplicate normalised texts is NepEMO > Unicorn gold >
    Unicorn silver > Kaggle weak.  At the highest-priority source tier,
    identical normalised texts with conflicting labels are dropped entirely.
    """
    df = external.copy().reset_index(drop=True)
    if "_priority" not in df.columns:
        df["_priority"] = df["source"].map(SOURCE_PRIORITY).astype(int)
    if "_row_order" not in df.columns:
        df["_row_order"] = np.arange(len(df), dtype=int)
    df["_norm"] = df["text"].map(normalize_text)

    exclusion_parts: list[pd.DataFrame] = []
    kept = df.copy()

    # 1) Basic validity filters.
    invalid_reasons = (
        (~kept["sentiment"].isin(LABELS), "invalid_sentiment_label"),
        (kept["text"].astype(str).str.strip() == "", "empty_text"),
        (kept["script"] == "other", "no_letters_or_devanagari"),
        (kept["_norm"].str.len() < 2, "short_text_after_normalization"),
    )
    drop_mask = pd.Series(False, index=kept.index)
    for mask, reason in invalid_reasons:
        sub_mask = mask & ~drop_mask
        if sub_mask.any():
            exclusion_parts.append(_exclusions_frame(kept.loc[sub_mask], reason))
            drop_mask |= sub_mask
    kept = kept.loc[~drop_mask].copy()

    # 2) Internal dedup with source priority and conflict handling.
    kept = kept.sort_values(["_priority", "_row_order"], kind="mergesort")
    keep_indices: list[int] = []
    drop_reasons: dict[int, str] = {}
    for _, group in kept.groupby("_norm", sort=False):
        top_prio = int(group["_priority"].min())
        top = group[group["_priority"] == top_prio]
        if top["sentiment"].nunique() > 1:
            reason = "conflicting_labels_same_source_priority"
            for idx in group.index:
                drop_reasons[idx] = reason
            continue
        keep_idx = int(top.index[0])
        keep_indices.append(keep_idx)
        for idx in group.index:
            if int(idx) != keep_idx:
                drop_reasons[int(idx)] = (
                    f"duplicate_normalized_text_of_{group.loc[keep_idx, 'source']}"
                )
    drop_rows = kept.loc[kept.index.isin(drop_reasons.keys())].copy()
    if len(drop_rows):
        drop_rows["_reason"] = drop_rows.index.map(drop_reasons)
        for reason, group in drop_rows.groupby("_reason", sort=True):
            exclusion_parts.append(_exclusions_frame(group, str(reason)))
    kept = kept.loc[keep_indices].sort_values("_row_order", kind="mergesort").copy()

    # 3) Exact overlap with validation/test/controlled reference texts.
    eval_ref_list = [str(t) for t in eval_reference_texts]
    eval_norm = {normalize_text(t) for t in eval_ref_list}
    exact_eval = kept["_norm"].isin(eval_norm)
    if exact_eval.any():
        exclusion_parts.append(
            _exclusions_frame(kept.loc[exact_eval], "exact_overlap_eval_or_controlled")
        )
        kept = kept.loc[~exact_eval].copy()

    # 4) Near-duplicate leakage against validation/test/controlled references.
    max_cos = max_cosine_similarity(kept["text"].tolist(), eval_ref_list)
    kept["max_eval_cosine"] = np.asarray(max_cos, dtype=float)
    near_eval = kept["max_eval_cosine"] >= float(near_threshold)
    if near_eval.any():
        exclusion_parts.append(
            _exclusions_frame(
                kept.loc[near_eval],
                "near_duplicate_eval_or_controlled",
                max_eval_cos=kept.loc[near_eval, "max_eval_cosine"],
            )
        )
        kept = kept.loc[~near_eval].copy()

    # 5) Exact and near-duplicate overlap with existing train (redundancy).
    if train_reference_texts is not None:
        train_ref_list = [str(t) for t in train_reference_texts]
        train_norm = {normalize_text(t) for t in train_ref_list}
        exact_train = kept["_norm"].isin(train_norm)
        if exact_train.any():
            exclusion_parts.append(
                _exclusions_frame(kept.loc[exact_train], "exact_overlap_existing_train")
            )
            kept = kept.loc[~exact_train].copy()

        max_train_cos = max_cosine_similarity(kept["text"].tolist(), train_ref_list)
        kept["max_train_cosine"] = np.asarray(max_train_cos, dtype=float)
        near_train = kept["max_train_cosine"] >= float(near_threshold)
        if near_train.any():
            exclusion_parts.append(
                _exclusions_frame(
                    kept.loc[near_train],
                    "near_duplicate_existing_train",
                    max_train_cos=kept.loc[near_train, "max_train_cosine"],
                )
            )
            kept = kept.loc[~near_train].copy()
    else:
        kept["max_train_cosine"] = 0.0

    kept = kept.sort_values("_row_order", kind="mergesort").copy()
    kept["id"] = "ext_" + kept["source"].astype(str) + "_" + kept["source_id"].astype(str)
    kept["group_id"] = kept["id"]
    if kept["id"].duplicated().any():
        bad = kept.loc[kept["id"].duplicated(), "id"].head(5).tolist()
        raise ValueError(f"Duplicate external IDs after filtering: {bad}")

    exclusions = (
        pd.concat(exclusion_parts, ignore_index=True)
        if exclusion_parts
        else pd.DataFrame(
            columns=[
                "source",
                "source_group",
                "source_id",
                "text",
                "sentiment",
                "script",
                "label_quality",
                "default_include",
                "original_language",
                "original_script",
                "reason",
                "max_eval_cosine",
                "max_train_cosine",
            ]
        )
    )

    stats: dict[str, Any] = {
        "raw_rows_by_source": {
            str(k): int(v) for k, v in df["source"].value_counts().sort_index().items()
        },
        "kept_rows_by_source": {
            str(k): int(v) for k, v in kept["source"].value_counts().sort_index().items()
        },
        "kept_rows_by_source_script": {
            f"{source}|{script}": int(count)
            for (source, script), count in kept.groupby(["source", "script"])
            .size()
            .sort_index()
            .items()
        },
        "excluded_rows_by_reason": {
            str(k): int(v) for k, v in exclusions["reason"].value_counts().sort_index().items()
        },
        "excluded_rows_by_source": {
            str(k): int(v)
            for k, v in exclusions["source"].value_counts().sort_index().items()
        },
        "near_duplicate_threshold": float(near_threshold),
        "near_duplicate_max_cosine": (
            float(kept["max_eval_cosine"].max()) if len(kept) else 0.0
        ),
        "near_duplicate_max_train_cosine": (
            float(kept["max_train_cosine"].max()) if len(kept) else 0.0
        ),
    }
    output_columns = EXTERNAL_COLUMNS + ["max_eval_cosine", "max_train_cosine"]
    return kept.reindex(columns=output_columns).reset_index(drop=True), exclusions.reset_index(drop=True), stats


def _rule_variants(token: str) -> set[str]:
    """One-step Romanized Nepali spelling variants for a lowercase token."""
    token = token.lower()
    out: set[str] = set()
    for pattern, replacements in SPELLING_RULES:
        for match in pattern.finditer(token):
            for replacement in replacements:
                candidate = token[: match.start()] + replacement + token[match.end():]
                if candidate != token:
                    out.add(candidate)
    return out


def build_spelling_lexicon(
    devanagari_texts: Iterable[object],
    extra_cues: Iterable[str] = ROMANIZED_NEPALI_CUES,
    guard_tokens: Iterable[str] = COMMON_ENGLISH_GUARD,
) -> tuple[set[str], set[str]]:
    """Build (canonical_tokens, accepted_variant_tokens) from Devanagari.

    Only tokens observed in deterministic transliterations of Devanagari rows
    (or the curated Nepali cue list) are eligible.  Tokens in the English
    guard are removed so common English/loanword tokens are never altered.
    """
    guard = {str(w).lower() for w in guard_tokens}
    canonical: set[str] = set()
    for text in devanagari_texts:
        roman = transliterate_devanagari_to_roman(str(text))
        for token in re.findall(r"[A-Za-z]+", roman.lower()):
            if len(token) >= 2:
                canonical.add(token)
    cues = {str(w).lower() for w in extra_cues if len(str(w)) >= 2}
    canonical |= cues
    canonical -= guard

    accepted = set(canonical)
    for token in list(canonical):
        accepted |= _rule_variants(token)
    accepted -= guard
    return canonical, accepted


def build_spelling_variant_map(
    devanagari_texts: Iterable[object],
    extra_cues: Iterable[str] = ROMANIZED_NEPALI_CUES,
    guard_tokens: Iterable[str] = COMMON_ENGLISH_GUARD,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Return {token: sorted_non_English_variants} plus lexicon statistics."""
    guard = {str(w).lower() for w in guard_tokens}
    canonical, accepted = build_spelling_lexicon(
        devanagari_texts, extra_cues=extra_cues, guard_tokens=guard
    )
    variant_map: dict[str, list[str]] = {}
    for token in sorted(accepted):
        candidates = sorted(
            v for v in _rule_variants(token) if v not in guard and v != token
        )
        if candidates:
            variant_map[token] = candidates
    stats = {
        "canonical_tokens": int(len(canonical)),
        "accepted_tokens": int(len(accepted)),
        "tokens_with_variants": int(len(variant_map)),
    }
    return variant_map, stats


def romanized_spelling_variant(
    text: object,
    rng: random.Random,
    variant_map: dict[str, list[str]],
    token_prob: float = DEFAULT_SPELLING_TOKEN_PROB,
) -> tuple[str, int]:
    """Return a spelling-variant string and the number of changed tokens.

    Alphabetic tokens are replaced independently with probability
    ``token_prob`` by one plausible Nepali spelling variant.  Tokens absent
    from ``variant_map`` (including English words) are untouched.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "", 0
    parts = re.split(r"([A-Za-z]+)", str(text))
    out: list[str] = []
    changes = 0
    for part in parts:
        if part and re.fullmatch(r"[A-Za-z]+", part):
            low = part.lower()
            if (
                len(low) >= 2
                and low in variant_map
                and rng.random() < float(token_prob)
            ):
                new = rng.choice(variant_map[low])
                if part.isupper():
                    new = new.upper()
                elif part[0].isupper():
                    new = new.capitalize()
                if new != part:
                    changes += 1
                part = new
            out.append(part)
        else:
            out.append(part)
    return "".join(out), changes


def attach_train_metadata(
    train_df: pd.DataFrame,
    external_df: pd.DataFrame,
    include_weak: bool = False,
) -> pd.DataFrame:
    """Build the real (no augmentation) Stage 2 train table.

    Existing train rows are kept first, followed by external rows selected by
    ``default_include`` (or all kept external rows when ``include_weak=True``).
    No row from validation/test/controlled data is ever added here.
    """
    base = train_df[["id", "group_id", "text", "sentiment", "script"]].copy()
    base["source"] = "original_train"
    base["source_group"] = SOURCE_GROUP["original_train"]
    base["source_id"] = base["id"].astype(str)
    base["label_quality"] = "original"
    base["default_include"] = True
    base["original_language"] = ""
    base["original_script"] = base["script"].astype(str)
    base["is_augmented"] = False
    base["aug_type"] = "original"
    base["base_id"] = base["id"].astype(str)
    base["parent_id"] = base["id"].astype(str)
    base["variant_index"] = 0
    base["seed"] = -1

    ext = external_df.copy()
    if not include_weak:
        ext = ext[ext["default_include"].astype(bool)].copy()
    ext = ext.reindex(columns=EXTERNAL_COLUMNS).copy()
    ext["is_augmented"] = False
    ext["aug_type"] = "external_real"
    ext["base_id"] = ext["id"].astype(str)
    ext["parent_id"] = ext["id"].astype(str)
    ext["variant_index"] = 0
    ext["seed"] = -1

    combined = pd.concat(
        [
            base.reindex(columns=TRAIN_BUNDLE_COLUMNS),
            ext.reindex(columns=TRAIN_BUNDLE_COLUMNS),
        ],
        ignore_index=True,
    )
    combined["default_include"] = combined["default_include"].astype(bool)
    combined["is_augmented"] = combined["is_augmented"].astype(bool)
    combined["variant_index"] = combined["variant_index"].astype(int)
    combined["seed"] = combined["seed"].astype(int)
    if combined["id"].duplicated().any():
        bad = combined.loc[combined["id"].duplicated(), "id"].head(5).tolist()
        raise ValueError(f"Duplicate ids in Stage 2 train table: {bad}")
    return combined


def build_translit_augmented_stage2_df(
    train_real_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    num_variants: int = DEFAULT_TRANSLIT_VARIANTS,
) -> pd.DataFrame:
    """Stochastic Devanagari->Romanized variants of all train Devanagari rows."""
    if num_variants <= 0:
        return train_real_df.iloc[0:0].reindex(columns=TRAIN_BUNDLE_COLUMNS).copy()
    texts = train_real_df["text"].fillna("").astype(str)
    mask = (
        (train_real_df["script"].astype(str) == "devanagari")
        & texts.str.contains(DEVANAGARI_RE, na=False)
        & (texts.str.strip().str.len() > 0)
    )
    base = train_real_df.loc[mask].copy()
    if base.empty:
        return base.reindex(columns=TRAIN_BUNDLE_COLUMNS)

    frames: list[pd.DataFrame] = []
    for variant in range(num_variants):
        rng = random.Random(seed + variant)
        sub = base.copy()
        sub["text"] = [
            transliterate_devanagari_to_roman(t, rng=rng)
            for t in sub["text"].astype(str)
        ]
        sub["script"] = "romanized"
        sub["id"] = sub["id"].astype(str) + f"__translit_{variant}"
        sub["is_augmented"] = True
        sub["aug_type"] = "translit_stochastic"
        sub["base_id"] = base["id"].astype(str).to_numpy()
        sub["parent_id"] = base["id"].astype(str).to_numpy()
        sub["variant_index"] = variant
        sub["seed"] = int(seed + variant)
        frames.append(sub)
    return pd.concat(frames, ignore_index=True).reindex(columns=TRAIN_BUNDLE_COLUMNS)


def build_spelling_augmented_stage2_df(
    train_real_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    token_prob: float = DEFAULT_SPELLING_TOKEN_PROB,
    num_variants: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Spelling-variant augmentation of real Romanized/code-mixed train rows."""
    if num_variants <= 0:
        return (
            train_real_df.iloc[0:0].reindex(columns=TRAIN_BUNDLE_COLUMNS).copy(),
            {"attempted_rows": 0, "changed_rows": 0, "variants": 0},
        )
    dev_texts = train_real_df.loc[
        train_real_df["script"].astype(str) == "devanagari",
        "text",
    ].astype(str)
    variant_map, lexicon_stats = build_spelling_variant_map(dev_texts.tolist())

    texts = train_real_df["text"].fillna("").astype(str)
    mask = (
        train_real_df["script"].astype(str).isin(["romanized", "code_mixed"])
        & texts.str.contains(r"[A-Za-z]", regex=True, na=False)
        & (texts.str.strip().str.len() > 0)
    )
    base = train_real_df.loc[mask].copy()
    rng = random.Random(seed)
    frames: list[pd.DataFrame] = []
    changed_rows = 0
    for variant in range(num_variants):
        if variant > 0:
            rng = random.Random(seed + variant)
        for row in base.itertuples(index=False):
            variant_text, changes = romanized_spelling_variant(
                getattr(row, "text"), rng, variant_map, token_prob=token_prob
            )
            if changes <= 0:
                continue
            row_dict = row._asdict()
            row_dict["text"] = variant_text
            row_dict["id"] = f"{getattr(row, 'id')}__spell_{variant}"
            row_dict["is_augmented"] = True
            row_dict["aug_type"] = "spelling_variant"
            row_dict["base_id"] = str(getattr(row, "id"))
            row_dict["parent_id"] = str(getattr(row, "id"))
            row_dict["variant_index"] = variant
            row_dict["seed"] = int(seed + variant)
            frames.append(pd.DataFrame([row_dict]))
            changed_rows += 1
    if frames:
        out = pd.concat(frames, ignore_index=True).reindex(columns=TRAIN_BUNDLE_COLUMNS)
    else:
        out = base.iloc[0:0].reindex(columns=TRAIN_BUNDLE_COLUMNS)
    stats = {
        "attempted_rows": int(len(base) * num_variants),
        "changed_rows": int(changed_rows),
        "variants": int(num_variants),
        "token_prob": float(token_prob),
        **lexicon_stats,
    }
    return out, stats


def build_stage2_train_bundles(
    train_df: pd.DataFrame,
    external_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    num_translit_variants: int = DEFAULT_TRANSLIT_VARIANTS,
    spelling_token_prob: float = DEFAULT_SPELLING_TOKEN_PROB,
    spelling_num_variants: int = 1,
    include_weak: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return (train_real_df, train_augmented_df, augmentation_stats)."""
    train_real = attach_train_metadata(
        train_df, external_df, include_weak=include_weak
    )
    translit_df = build_translit_augmented_stage2_df(
        train_real, seed=seed, num_variants=num_translit_variants
    )
    spelling_df, spelling_stats = build_spelling_augmented_stage2_df(
        train_real,
        seed=seed,
        token_prob=spelling_token_prob,
        num_variants=spelling_num_variants,
    )
    augmented = pd.concat([train_real, translit_df, spelling_df], ignore_index=True)
    augmented = augmented.reindex(columns=TRAIN_BUNDLE_COLUMNS)
    augmented["default_include"] = augmented["default_include"].astype(bool)
    augmented["is_augmented"] = augmented["is_augmented"].astype(bool)
    augmented["variant_index"] = augmented["variant_index"].astype(int)
    augmented["seed"] = augmented["seed"].astype(int)
    if augmented["id"].duplicated().any():
        bad = augmented.loc[augmented["id"].duplicated(), "id"].head(5).tolist()
        raise ValueError(f"Duplicate ids in Stage 2 augmented train table: {bad}")
    stats = {
        "train_real_rows": int(len(train_real)),
        "base_train_rows": int((train_real["aug_type"] == "original").sum()),
        "external_real_rows": int((train_real["aug_type"] == "external_real").sum()),
        "translit_rows": int(len(translit_df)),
        "spelling_rows": int(len(spelling_df)),
        "augmented_total_rows": int(len(augmented)),
        "translit_stats": {
            "num_variants": int(num_translit_variants),
            "seed": int(seed),
        },
        "spelling_stats": spelling_stats,
        "counts_by_aug_type": {
            str(k): int(v)
            for k, v in augmented["aug_type"].value_counts().sort_index().items()
        },
        "counts_by_source": {
            str(k): int(v) for k, v in augmented["source"].value_counts().sort_index().items()
        },
        "counts_by_script": {
            str(k): int(v) for k, v in augmented["script"].value_counts().sort_index().items()
        },
    }
    return train_real, augmented, stats


def build_pair_table(
    train_real_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build real (Devanagari, Romanized) pairs and synthetic translit pairs.

    Real pairs are rows sharing a train ``group_id`` with one Devanagari row
    and one Romanized row and the same sentiment label.  Every remaining train
    Devanagari row gets a stochastic synthetic transliteration pair.
    """
    rows: list[dict[str, Any]] = []
    used_dev_ids: set[str] = set()
    real_pairs = 0
    conflicting_groups = 0

    for group_id, group in train_real_df.groupby("group_id", sort=False):
        dev = group[group["script"].astype(str) == "devanagari"]
        rom = group[group["script"].astype(str) == "romanized"]
        if len(dev) == 0 or len(rom) == 0:
            continue
        if dev["sentiment"].nunique() != 1 or rom["sentiment"].nunique() != 1:
            conflicting_groups += 1
            continue
        dev_row = dev.iloc[0]
        rom_row = rom.iloc[0]
        if str(dev_row["sentiment"]) != str(rom_row["sentiment"]):
            conflicting_groups += 1
            continue
        used_dev_ids.add(str(dev_row["id"]))
        rows.append(
            {
                "pair_id": f"{dev_row['id']}__pair_real",
                "group_id": str(group_id),
                "source_row_id": str(dev_row["id"]),
                "text": str(dev_row["text"]),
                "pair_text": str(rom_row["text"]),
                "sentiment": str(dev_row["sentiment"]),
                "pair_type": "real_pair",
                "source": str(dev_row["source"]),
                "source_group": str(dev_row["source_group"]),
                "original_language": str(dev_row["original_language"]),
            }
        )
        real_pairs += 1

    rng = random.Random(seed)
    dev_rows = train_real_df[
        (train_real_df["script"].astype(str) == "devanagari")
        & train_real_df["text"].fillna("").astype(str).str.contains(DEVANAGARI_RE, na=False)
    ]
    synthetic_pairs = 0
    for row in dev_rows.itertuples(index=False):
        if str(getattr(row, "id")) in used_dev_ids:
            continue
        text = str(getattr(row, "text"))
        pair_text = transliterate_devanagari_to_roman(text, rng=rng)
        rows.append(
            {
                "pair_id": f"{getattr(row, 'id')}__pair_synth",
                "group_id": str(getattr(row, "group_id")),
                "source_row_id": str(getattr(row, "id")),
                "text": text,
                "pair_text": pair_text,
                "sentiment": str(getattr(row, "sentiment")),
                "pair_type": "synthetic_translit",
                "source": str(getattr(row, "source")),
                "source_group": str(getattr(row, "source_group")),
                "original_language": str(getattr(row, "original_language")),
            }
        )
        synthetic_pairs += 1

    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    if pairs.empty:
        pairs = pd.DataFrame(columns=PAIR_COLUMNS)
    if pairs["pair_id"].duplicated().any():
        raise ValueError("Duplicate pair IDs in Stage 2 pair table")
    stats = {
        "real_pairs": int(real_pairs),
        "synthetic_pairs": int(synthetic_pairs),
        "total_pairs": int(len(pairs)),
        "conflicting_pair_groups_skipped": int(conflicting_groups),
        "pairs_by_type": {
            str(k): int(v) for k, v in pairs["pair_type"].value_counts().sort_index().items()
        },
        "pairs_by_source": {
            str(k): int(v) for k, v in pairs["source"].value_counts().sort_index().items()
        },
        "pairs_by_sentiment": {
            str(k): int(v) for k, v in pairs["sentiment"].value_counts().sort_index().items()
        },
    }
    return pairs, stats


def _file_hash(path: Path) -> str:
    return sha256_file(path)


def load_reference_texts(root: Path) -> tuple[list[str], list[str]]:
    """Return (eval_reference_texts, train_reference_texts)."""
    root = Path(root)
    val = pd.read_csv(root / "data/splits/validation.csv")
    test = pd.read_csv(root / "data/splits/test.csv")
    source = pd.read_csv(root / "data/controlled/cross_script_source.csv")
    triplets = pd.read_csv(root / "data/controlled/cross_script_triplets_final.csv")
    train = pd.read_csv(root / "data/splits/train.csv")
    eval_refs = (
        val["text"].astype(str).tolist()
        + test["text"].astype(str).tolist()
        + source["text"].astype(str).tolist()
        + triplets["text"].astype(str).tolist()
    )
    return eval_refs, train["text"].astype(str).tolist()


def validate_stage2_artifacts(
    root: Path,
    external: pd.DataFrame,
    train_real: pd.DataFrame,
    train_augmented: pd.DataFrame,
    pairs: pd.DataFrame,
    eval_reference_texts: list[str],
) -> dict[str, bool]:
    """Run structural/leakage assertions used by the builder and tests."""
    root = Path(root)
    frozen = json.loads((root / "data/controlled/FROZEN.json").read_text(encoding="utf-8"))
    frozen_ok = _file_hash(root / "data/controlled/cross_script_triplets_final.csv") == frozen["sha256"]
    eval_norm = {normalize_text(t) for t in eval_reference_texts}
    external_required = EXTERNAL_COLUMNS + ["max_eval_cosine", "max_train_cosine"]
    train_required = set(TRAIN_BUNDLE_COLUMNS) | {"parent_id", "seed"}
    pair_required = set(PAIR_COLUMNS)
    augmented_rows = train_augmented.loc[train_augmented["is_augmented"]]
    merged = augmented_rows.merge(
        train_real[["id", "sentiment"]].rename(
            columns={"id": "parent_id", "sentiment": "base_sentiment"}
        ),
        on="parent_id",
        how="left",
    )
    checks = {
        "frozen_triplets_hash_ok": bool(frozen_ok),
        "external_metadata_columns_present": bool(
            set(external_required).issubset(external.columns)
        ),
        "external_labels_valid": bool(external["sentiment"].isin(LABELS).all()),
        "external_scripts_valid": bool(
            external["script"].isin(["devanagari", "romanized", "code_mixed"]).all()
        ),
        "external_sources_valid": bool(
            external["source_group"].notna().all() and external["original_script"].notna().all()
        ),
        "external_ids_unique": bool(not external["id"].duplicated().any()),
        "external_no_exact_eval_overlap": bool(
            not external["text"].map(normalize_text).isin(eval_norm).any()
        ),
        "external_no_near_duplicate_eval": bool(
            (external["max_eval_cosine"].astype(float) < NEAR_DUPLICATE_THRESHOLD).all()
        ),
        "external_no_near_duplicate_train": bool(
            (external["max_train_cosine"].astype(float) < NEAR_DUPLICATE_THRESHOLD).all()
        ),
        "train_real_ids_unique": bool(not train_real["id"].duplicated().any()),
        "train_real_labels_valid": bool(train_real["sentiment"].isin(LABELS).all()),
        "train_real_scripts_valid": bool(
            train_real["script"].isin(["devanagari", "romanized", "code_mixed"]).all()
        ),
        "train_augmented_ids_unique": bool(not train_augmented["id"].duplicated().any()),
        "train_augmented_labels_valid": bool(train_augmented["sentiment"].isin(LABELS).all()),
        "train_augmented_provenance_columns_present": bool(
            set(train_required).issubset(train_augmented.columns)
        ),
        "augmented_parent_ids_valid": bool(
            len(merged) == len(augmented_rows)
            and merged["base_sentiment"].notna().all()
            and (train_augmented["base_id"].astype(str) == train_augmented["parent_id"].astype(str)).all()
        ),
        "augmented_seeds_valid": bool(
            (augmented_rows["seed"].astype(int) >= 0).all()
            and (train_augmented.loc[~train_augmented["is_augmented"], "seed"].astype(int) == -1).all()
        ),
        "augmented_labels_match_base": bool(
            merged.assign(ok=lambda d: d["sentiment"] == d["base_sentiment"])["ok"].all()
        ),
        "pairs_metadata_columns_present": bool(set(pair_required).issubset(pairs.columns)),
        "pairs_labels_valid": bool(pairs["sentiment"].isin(LABELS).all()),
        "pairs_texts_nonempty": bool(
            (pairs["text"].astype(str).str.strip() != "").all()
            and (pairs["pair_text"].astype(str).str.strip() != "").all()
        ),
        "pairs_ids_unique": bool(not pairs["pair_id"].duplicated().any()),
    }
    return checks


def _csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def _raw_manifest(root: Path) -> dict[str, Any]:
    root = Path(root)
    raw = root / "data/stage2/raw"
    files = {
        "nepemo": [
            raw / "nepemo" / "labeled_dataset.csv",
            raw / "nepemo" / "README_tejshahi.md",
        ],
        "unicorn": [
            raw / "unicorn_comments_manual_review.csv",
            raw / "unicorn_nepal_comments_labelled.csv",
            raw / "unicorn_nepal_border_comments.csv",
            raw / "unicorn_README.md",
        ],
        "kaggle_erabhash": [raw / "kaggle" / "augmented_sentiment_data.csv"],
    }
    records = []
    for source, paths in files.items():
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"Missing raw file for manifest: {path}")
            records.append(
                {
                    "source": source,
                    "path": str(path.relative_to(root)),
                    "sha256": _file_hash(path),
                    "bytes": int(path.stat().st_size),
                }
            )
    return {
        "retrieved": "2026-12-27",
        "sources": SOURCE_INFO,
        "raw_files": records,
        "excluded_candidate_sources": [
            {
                "name": "nirajpahari/nepali-english-cs-sentiment",
                "url": "https://github.com/nirajpahari/nepali-english-cs-sentiment",
                "license": "MIT",
                "reason": "Overlaps existing merged_code_mixed_sentiment corpus (all 10,702 rows match existing train/eval).",
            },
            {
                "name": "anynomousresearch/Data",
                "url": "https://github.com/anynomousresearch/Data",
                "reason": "Overlaps existing Romanized/Devanagari transliteration pairs (1,518 rows match existing corpus).",
            },
            {
                "name": "NEmoSen",
                "url": "https://github.com/Nabin68/NEmoSen-Nepali-Emotion-Sentiment-Corpus-",
                "reason": "Accessible on request only (not downloadable); not incorporated.",
            },
        ],
    }


def _build_source_summary(
    external: pd.DataFrame,
    exclusions: pd.DataFrame,
    external_stats: dict[str, Any],
) -> pd.DataFrame:
    """Per-source counts, script/label distributions and exclusion reasons."""
    loaded = external_stats.get("raw_rows_by_source", {})
    rows: list[dict[str, Any]] = []
    for source in sorted(SOURCE_INFO):
        ext_s = external[external["source"].astype(str) == source]
        exc_s = exclusions[exclusions["source"].astype(str) == source]
        reason_counts = exc_s["reason"].value_counts().sort_index()
        default_s = ext_s[ext_s["default_include"].astype(bool)]
        row: dict[str, Any] = {
            "source": source,
            "source_group": SOURCE_GROUP[source],
            "license": SOURCE_INFO[source]["license"],
            "label_quality": SOURCE_INFO[source]["label_quality"],
            "default_include": bool(SOURCE_INFO[source]["default_include"]),
            "rows_loaded": int(loaded.get(source, 0)),
            "kept_rows": int(len(ext_s)),
            "excluded_rows": int(len(exc_s)),
            "romanized": int((ext_s["script"] == "romanized").sum()),
            "code_mixed": int((ext_s["script"] == "code_mixed").sum()),
            "devanagari": int((ext_s["script"] == "devanagari").sum()),
            "negative": int((ext_s["sentiment"] == "negative").sum()),
            "neutral": int((ext_s["sentiment"] == "neutral").sum()),
            "positive": int((ext_s["sentiment"] == "positive").sum()),
            "default_include_rows": int(len(default_s)),
            "default_negative": int((default_s["sentiment"] == "negative").sum()),
            "default_neutral": int((default_s["sentiment"] == "neutral").sum()),
            "default_positive": int((default_s["sentiment"] == "positive").sum()),
            "exclusion_reasons": "; ".join(
                f"{reason}:{int(count)}" for reason, count in reason_counts.items()
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def write_stage2_outputs(
    root: Path,
    external: pd.DataFrame,
    exclusions: pd.DataFrame,
    train_real: pd.DataFrame,
    train_augmented: pd.DataFrame,
    pairs: pd.DataFrame,
    external_stats: dict[str, Any],
    augmentation_stats: dict[str, Any],
    pair_stats: dict[str, Any],
) -> dict[str, Any]:
    """Write processed artifacts and summary/manifest; return summary dict."""
    root = Path(root)
    processed = root / "data/stage2/processed"
    processed.mkdir(parents=True, exist_ok=True)

    source_summary = _build_source_summary(external, exclusions, external_stats)
    files = {
        "external_real_train.csv": external,
        "external_exclusions.csv": exclusions,
        "stage2_source_summary.csv": source_summary,
        "train_stage2_real.csv": train_real,
        "train_stage2_augmented.csv": train_augmented,
        "train_stage2_pairs.csv": pairs,
    }
    for name, frame in files.items():
        _csv(frame, processed / name)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    _csv(source_summary, reports / "stage2_source_summary.csv")

    manifest = _raw_manifest(root)
    manifest_path = processed / "raw_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    eval_refs, _ = load_reference_texts(root)
    checks = validate_stage2_artifacts(
        root, external, train_real, train_augmented, pairs, eval_refs
    )
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise ValueError(f"Stage 2 integrity checks failed: {failed}")

    frozen = json.loads((root / "data/controlled/FROZEN.json").read_text(encoding="utf-8"))
    summary = {
        "stage": "S2",
        "seed": DEFAULT_SEED,
        "frozen_triplets": {
            "path": "data/controlled/cross_script_triplets_final.csv",
            "sha256": _file_hash(root / "data/controlled/cross_script_triplets_final.csv"),
            "expected_sha256": frozen["sha256"],
            "rows": int(len(pd.read_csv(root / "data/controlled/cross_script_triplets_final.csv"))),
        },
        "existing_split_hashes": {
            name: _file_hash(root / f"data/splits/{name}.csv")
            for name in ("train", "validation", "test")
        },
        "sources": SOURCE_INFO,
        "external": external_stats
        | {
            "kept_rows": int(len(external)),
            "default_include_rows": int(external["default_include"].astype(bool).sum()),
            "sentiment_counts": {
                str(k): int(v) for k, v in external["sentiment"].value_counts().sort_index().items()
            },
            "script_counts": {
                str(k): int(v) for k, v in external["script"].value_counts().sort_index().items()
            },
            "quality_counts": {
                str(k): int(v)
                for k, v in external["label_quality"].value_counts().sort_index().items()
            },
            "default_include_counts_by_source": {
                str(k): int(v)
                for k, v in external[external["default_include"].astype(bool)]
                .groupby("source")
                .size()
                .sort_index()
                .items()
            },
            "default_include_sentiment": {
                str(k): int(v)
                for k, v in external.loc[external["default_include"].astype(bool), "sentiment"]
                .value_counts()
                .sort_index()
                .items()
            },
            "excluded_rows": int(len(exclusions)),
        },
        "augmentation": augmentation_stats,
        "pairs": pair_stats,
        "integrity_checks": checks,
        "output_files": {
            name: {
                "sha256": _file_hash(processed / name),
                "rows": int(len(frame)),
            }
            for name, frame in files.items()
        },
        "raw_manifest": "data/stage2/processed/raw_manifest.json",
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    summary_path = processed / "stage2_summary.json"
    summary_path.write_text(summary_text, encoding="utf-8")
    # Keep small tracked copies alongside existing split/dataset summaries.
    (reports / "stage2_summary.json").write_text(summary_text, encoding="utf-8")
    return summary
