# -*- coding: utf-8 -*-
"""
Light text normalization utilities for Nepali cross-script sentiment analysis.

Applies Unicode NFKC normalization and collapses 3+ consecutive repeated
characters (e.g., "ramrooo" -> "ramro") while preserving valid 2-character
sequences (e.g., "chha", "aaja", "good").
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Iterable

_REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}", flags=re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(
    text: Any,
    *,
    lowercase: bool = False,
    collapse_repeats: bool = True,
    max_repeat: int = 1,
) -> str:
    """Apply light NFKC + repeated-character normalization to a single text."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""

    s = unicodedata.normalize("NFKC", str(text))
    if collapse_repeats:
        if max_repeat < 1:
            raise ValueError(f"max_repeat must be >= 1, got {max_repeat}")
        s = _REPEATED_CHAR_RE.sub(r"\1" * max_repeat, s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    if lowercase:
        s = s.lower()
    return s


def normalize_texts(
    texts: Iterable[Any],
    *,
    lowercase: bool = False,
    collapse_repeats: bool = True,
    max_repeat: int = 1,
) -> list[str]:
    """Normalize an iterable of texts."""
    return [
        normalize_text(
            t,
            lowercase=lowercase,
            collapse_repeats=collapse_repeats,
            max_repeat=max_repeat,
        )
        for t in texts
    ]
