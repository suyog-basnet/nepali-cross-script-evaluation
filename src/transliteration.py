# -*- coding: utf-8 -*-
"""
Devanagari -> Romanized Nepali transliteration and train-only augmentation helpers.

Used for:
1. Clean Devanagari -> Romanized transliteration augmentation on train.csv `nepsee` rows.
2. Building (Devanagari, Romanized) pairs for cross-script consistency regularization.

Never modifies validation.csv, test.csv, or data/controlled/cross_script_triplets_final.csv.
"""
from __future__ import annotations

import random
import re
from typing import Any

import pandas as pd

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
WORD_SPLIT_RE = re.compile(r"([\u0900-\u097F]+)")

VIRAMA = "\u094d"
NUKTA = "\u093c"
ANUSVARA = "\u0902"
CHANDRABINDU = "\u0901"
VISARGA = "\u0903"

INDEPENDENT_VOWELS: dict[str, tuple[str, list[tuple[str, float]]]] = {
    "\u0905": ("a", [("a", 1.0)]),
    "\u0906": ("aa", [("aa", 0.7), ("a", 0.3)]),
    "\u0907": ("i", [("i", 1.0)]),
    "\u0908": ("i", [("i", 0.75), ("ee", 0.25)]),
    "\u0909": ("u", [("u", 1.0)]),
    "\u090a": ("u", [("u", 0.75), ("oo", 0.25)]),
    "\u090b": ("ri", [("ri", 1.0)]),
    "\u090d": ("e", [("e", 1.0)]),
    "\u090e": ("e", [("e", 1.0)]),
    "\u090f": ("e", [("e", 1.0)]),
    "\u0910": ("ai", [("ai", 1.0)]),
    "\u0911": ("o", [("o", 1.0)]),
    "\u0912": ("o", [("o", 1.0)]),
    "\u0913": ("o", [("o", 1.0)]),
    "\u0914": ("au", [("au", 1.0)]),
}

MATRAS: dict[str, tuple[str, list[tuple[str, float]]]] = {
    "\u093e": ("a", [("a", 0.7), ("aa", 0.3)]),
    "\u093f": ("i", [("i", 1.0)]),
    "\u0940": ("i", [("i", 0.8), ("ee", 0.2)]),
    "\u0941": ("u", [("u", 1.0)]),
    "\u0942": ("u", [("u", 0.8), ("oo", 0.2)]),
    "\u0943": ("ri", [("ri", 1.0)]),
    "\u0945": ("e", [("e", 1.0)]),
    "\u0946": ("e", [("e", 1.0)]),
    "\u0947": ("e", [("e", 1.0)]),
    "\u0948": ("ai", [("ai", 1.0)]),
    "\u0949": ("o", [("o", 1.0)]),
    "\u094a": ("o", [("o", 1.0)]),
    "\u094b": ("o", [("o", 1.0)]),
    "\u094c": ("au", [("au", 1.0)]),
}

CONSONANTS: dict[str, tuple[str, list[tuple[str, float]]]] = {
    "\u0915": ("k", [("k", 1.0)]),
    "\u0916": ("kh", [("kh", 1.0)]),
    "\u0917": ("g", [("g", 1.0)]),
    "\u0918": ("gh", [("gh", 1.0)]),
    "\u0919": ("ng", [("ng", 1.0)]),
    "\u091a": ("ch", [("ch", 1.0)]),
    "\u091b": ("chh", [("chh", 0.6), ("x", 0.3), ("ch", 0.1)]),
    "\u091c": ("j", [("j", 1.0)]),
    "\u091d": ("jh", [("jh", 1.0)]),
    "\u091e": ("n", [("n", 1.0)]),
    "\u091f": ("t", [("t", 1.0)]),
    "\u0920": ("th", [("th", 1.0)]),
    "\u0921": ("d", [("d", 1.0)]),
    "\u0922": ("dh", [("dh", 1.0)]),
    "\u0923": ("n", [("n", 1.0)]),
    "\u0924": ("t", [("t", 1.0)]),
    "\u0925": ("th", [("th", 1.0)]),
    "\u0926": ("d", [("d", 1.0)]),
    "\u0927": ("dh", [("dh", 1.0)]),
    "\u0928": ("n", [("n", 1.0)]),
    "\u092a": ("p", [("p", 1.0)]),
    "\u092b": ("ph", [("ph", 0.65), ("f", 0.35)]),
    "\u092c": ("b", [("b", 1.0)]),
    "\u092d": ("bh", [("bh", 0.65), ("v", 0.35)]),
    "\u092e": ("m", [("m", 1.0)]),
    "\u092f": ("y", [("y", 1.0)]),
    "\u0930": ("r", [("r", 1.0)]),
    "\u0931": ("r", [("r", 1.0)]),
    "\u0932": ("l", [("l", 1.0)]),
    "\u0933": ("l", [("l", 1.0)]),
    "\u0935": ("w", [("w", 0.55), ("b", 0.25), ("v", 0.20)]),
    "\u0936": ("sh", [("sh", 0.75), ("s", 0.25)]),
    "\u0937": ("sh", [("sh", 0.75), ("s", 0.25)]),
    "\u0938": ("s", [("s", 1.0)]),
    "\u0939": ("h", [("h", 1.0)]),
}

NUKTA_OVERRIDES: dict[str, str] = {
    "\u091c": "z",  # ज़
    "\u092b": "f",  # फ़
    "\u0915": "q",  # क़
    "\u0916": "kh",
    "\u0917": "gh",
    "\u0921": "d",
    "\u0922": "dh",
}

LABIAL_CONSONANTS = {"\u092a", "\u092b", "\u092c", "\u092d", "\u092e"}

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _pick(
    canonical: str,
    variants: list[tuple[str, float]],
    rng: random.Random | None,
) -> str:
    if rng is None or len(variants) == 1:
        return canonical
    r = rng.random()
    cum = 0.0
    for form, prob in variants:
        cum += prob
        if r <= cum:
            return form
    return variants[-1][0]


def _transliterate_devanagari_word(word: str, rng: random.Random | None = None) -> str:
    """Transliterate a single contiguous Devanagari token to Romanized Nepali."""
    # Check if word is purely Devanagari digits/punctuation/signs
    if not any(
        ch in CONSONANTS or ch in INDEPENDENT_VOWELS
        for ch in word
    ):
        out = word.translate(DEVANAGARI_DIGITS)
        out = (
            out.replace("\u0964", ".")
            .replace("\u0965", ".")
            .replace("\u0970", ".")
            .replace("\u0950", "om")
            .replace("\u093d", "")
            .replace(VISARGA, "")
            .replace(ANUSVARA, "n")
            .replace(CHANDRABINDU, "n")
        )
        return out

    # Strip trailing danda if attached
    suffix = ""
    while word and word[-1] in ("\u0964", "\u0965"):
        suffix = "." + suffix
        word = word[:-1]

    chars = list(word)
    n = len(chars)

    # Count consonants to identify single-consonant words (e.g. छ, र, त, न, म)
    num_consonants = sum(1 for c in chars if c in CONSONANTS)
    # Check common Nepali endings where final inherent 'a' is pronounced (e.g. छैन, होइन, भएन, गरेन, माननीय)
    keep_final_a_ending = word.endswith(
        ("\u0948\u0928", "\u090f\u0928", "\u0907\u0928", "\u0940\u092f")
    )  # ैन, एन, इन, ीय

    out: list[str] = []
    i = 0
    while i < n:
        ch = chars[i]

        # Digits or punctuation inside token
        if "\u0966" <= ch <= "\u096f":
            out.append(ch.translate(DEVANAGARI_DIGITS))
            i += 1
            continue
        if ch in ("\u0964", "\u0965", "\u0970"):
            out.append(".")
            i += 1
            continue

        # Independent vowels
        if ch in INDEPENDENT_VOWELS:
            canon, vars_ = INDEPENDENT_VOWELS[ch]
            out.append(_pick(canon, vars_, rng))
            i += 1
            continue

        # Anusvara (ं)
        if ch == ANUSVARA:
            next_ch = chars[i + 1] if i + 1 < n else ""
            out.append("m" if next_ch in LABIAL_CONSONANTS else "n")
            i += 1
            continue

        # Chandrabindu (ँ)
        if ch == CHANDRABINDU:
            out.append(_pick("n", [("n", 0.65), ("", 0.35)], rng))
            i += 1
            continue

        # Visarga (ः)
        if ch == VISARGA:
            out.append("h")
            i += 1
            continue

        # Consonants
        if ch in CONSONANTS:
            # Special Nepali conjunct: ज्ञ (ज + ् + ञ) -> gy
            if (
                ch == "\u091c"
                and i + 2 < n
                and chars[i + 1] == VIRAMA
                and chars[i + 2] == "\u091e"
            ):
                cons_str = "gy"
                i += 3
            # Special conjunct: क्ष (क + ् + ष) -> ksh / chh
            elif (
                ch == "\u0915"
                and i + 2 < n
                and chars[i + 1] == VIRAMA
                and chars[i + 2] == "\u0937"
            ):
                cons_str = _pick("ksh", [("ksh", 0.85), ("chh", 0.15)], rng)
                i += 3
            else:
                canon, vars_ = CONSONANTS[ch]
                if ch == "\u0935" and i > 0 and chars[i - 1] == VIRAMA:
                    # Post-consonantal व (e.g. स्वास्थ्य, विश्व, द्वारा) is w/v, never b
                    cons_str = _pick("w", [("w", 0.75), ("v", 0.25)], rng)
                else:
                    cons_str = _pick(canon, vars_, rng)
                i += 1
                if i < n and chars[i] == NUKTA:
                    cons_str = NUKTA_OVERRIDES.get(ch, cons_str)
                    i += 1

            out.append(cons_str)

            # Determine vowel following this consonant
            if i < n and chars[i] == VIRAMA:
                # Virama suppresses inherent 'a'
                i += 1
            elif i < n and chars[i] in MATRAS:
                m_canon, m_vars = MATRAS[chars[i]]
                out.append(_pick(m_canon, m_vars, rng))
                i += 1
            else:
                # Inherent 'a' logic:
                # Check if at end of word (or only followed by anusvara/chandrabindu at end)
                at_word_end = i >= n
                # Also if followed only by trailing nasal at word end, e.g. छौं or मँ
                if not at_word_end and i == n - 1 and chars[i] in (ANUSVARA, CHANDRABINDU):
                    at_word_end = True

                if not at_word_end:
                    out.append("a")
                else:
                    # Keep word-final 'a' for:
                    # 1. Single-consonant words (छ, र, त, न, म)
                    # 2. Final consonant after virama conjunct (गर्न, राष्ट्र, पत्र, जन्म, अन्त)
                    # 3. Words ending in ैन / एन (छैन, होइन, भएन)
                    preceded_by_virama = (i >= 2 and chars[i - 2] == VIRAMA)
                    if num_consonants == 1 or preceded_by_virama or keep_final_a_ending:
                        out.append("a")
            continue

        # Any other Devanagari codepoint (e.g. avagraha, om, stray matra)
        if ch == "\u0950":
            out.append("om")
        elif ch in MATRAS:
            m_canon, m_vars = MATRAS[ch]
            out.append(_pick(m_canon, m_vars, rng))
        i += 1

    return "".join(out) + suffix


def transliterate_devanagari_to_roman(
    text: str,
    rng: random.Random | None = None,
) -> str:
    """
    Transliterate a Nepali Devanagari sentence into Romanized Nepali.

    If `rng` is provided, applies realistic Nepali Romanized spelling variants
    (e.g., chha/xa, bh/v, aa/a, i/ee, u/oo, ph/f, sh/s).
    If `rng` is None, produces deterministic canonical Romanized Nepali.
    """
    if text is None or pd.isna(text) or not str(text):
        return ""
    parts = WORD_SPLIT_RE.split(str(text))
    result: list[str] = []
    for part in parts:
        if not part:
            continue
        if DEVANAGARI_RE.search(part):
            result.append(_transliterate_devanagari_word(part, rng=rng))
        else:
            result.append(part)
    # Normalize multiple spaces if any, preserve single spaces
    return "".join(result).strip()


def select_clean_nepsee_devanagari_mask(df: pd.DataFrame) -> pd.Series:
    """
    Return boolean mask for clean `nepsee` Devanagari rows in train.csv.
    Explicitly excludes `romanized_pair_*`, `code_mixed_*`, and non-Devanagari rows.
    """
    is_nepsee = df["id"].astype(str).str.startswith("nepsee_")
    is_dev = df["script"].astype(str) == "devanagari"
    texts = df["text"].fillna("").astype(str).str.strip()
    has_dev = texts.str.contains(DEVANAGARI_RE, na=False)
    non_empty = texts.str.len() > 0
    return is_nepsee & is_dev & has_dev & non_empty


def build_translit_augmented_train_df(
    train_df: pd.DataFrame,
    seed: int = 42,
    num_variants: int = 1,
) -> pd.DataFrame:
    """
    Create train-only Romanized augmentation rows from clean `nepsee` Devanagari rows.
    Returns a new DataFrame concatenating `train_df` and the transliterated rows.
    """
    if num_variants <= 0:
        return train_df.copy()

    mask = select_clean_nepsee_devanagari_mask(train_df)
    clean_nepsee = train_df.loc[mask].copy()
    if clean_nepsee.empty:
        return train_df.copy()

    aug_frames: list[pd.DataFrame] = []
    for v in range(num_variants):
        rng = random.Random(seed + v)
        sub = clean_nepsee.copy()
        sub["text"] = [
            transliterate_devanagari_to_roman(t, rng=rng)
            for t in sub["text"].astype(str)
        ]
        sub["script"] = "romanized"
        sub["id"] = sub["id"].astype(str) + f"__translit_{v}"
        aug_frames.append(sub)

    return pd.concat([train_df, *aug_frames], ignore_index=True)


def build_consistency_training_records(
    train_df: pd.DataFrame,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Build training records for cross-script consistency regularization.

    - Clean `nepsee` Devanagari rows -> paired records:
      {"text": dev_text, "pair_text": rom_text, "sentiment": label, "has_pair": True}
    - All other rows in `train_df` (including `romanized_*` and `code_*`) -> unpaired records:
      {"text": text, "pair_text": "", "sentiment": label, "has_pair": False}
    """
    mask = select_clean_nepsee_devanagari_mask(train_df)
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for text, sentiment, is_clean in zip(
        train_df["text"].fillna("").astype(str),
        train_df["sentiment"].astype(str),
        mask.tolist(),
    ):
        if is_clean:
            rom_text = transliterate_devanagari_to_roman(text, rng=rng)
            records.append(
                {
                    "text": text,
                    "pair_text": rom_text,
                    "sentiment": sentiment,
                    "has_pair": True,
                }
            )
        else:
            records.append(
                {
                    "text": text,
                    "pair_text": "",
                    "sentiment": sentiment,
                    "has_pair": False,
                }
            )
    return records
