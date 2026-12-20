# -*- coding: utf-8 -*-
"""Shared helpers for source-aware dataset splitting and leakage checks.

A NepSee tweet is the unit of independence for NepSee rows, even when it was
split into several sentence-level rows.  Romanized/Devanagari transliteration
pairs are also one unit.  ``group_id`` additionally links exact-duplicate rows
from the connected-component merge in ``notebooks/01_data_preparation.ipynb``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import unicodedata

import numpy as np
import pandas as pd

LABELS = ["negative", "neutral", "positive"]
SCRIPTS = ["devanagari", "romanized", "code_mixed"]
NEAR_DUPLICATE_THRESHOLD = 0.85


def normalize_text(text: object) -> str:
    """Normalise text for duplicate checks while retaining Devanagari marks.

    Python's ``\\w`` drops combining vowel signs and virama, which can make
    distinct Devanagari strings look identical.  Keep Unicode letter, mark and
    number categories instead.
    """
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "LMN")


def load_tweet_map(raw_nepsee_path: Path | str) -> dict[str, str]:
    """Return ``{"nepsee_<item_id>": <tweet_id>}`` from the raw NepSee file."""
    df = pd.read_csv(raw_nepsee_path, dtype=str, keep_default_na=False)
    missing = {"item_id", "tweet_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{raw_nepsee_path} is missing columns: {sorted(missing)}")

    mapping: dict[str, str] = {}
    for item_id, tweet_id in zip(df["item_id"], df["tweet_id"]):
        item_id = str(item_id).strip()
        tweet_id = str(tweet_id).strip()
        if not item_id or not tweet_id:
            raise ValueError(f"{raw_nepsee_path}: blank item_id or tweet_id")
        key = f"nepsee_{item_id}"
        if key in mapping and mapping[key] != tweet_id:
            raise ValueError(f"Conflicting tweet_id for {key}")
        mapping[key] = tweet_id
    return mapping


def source_identity(row_id: object, tweet_map: dict[str, str]) -> str:
    """Return the original-source identity for a dataset row ID.

    - NepSee: one identity per original tweet (all sentences share it).
    - Romanized dataset: one identity per Devanagari/Romanized pair.
    - Code-mixed dataset: one identity per source row.
    """
    rid = str(row_id).strip()
    if rid.startswith("nepsee_"):
        if rid not in tweet_map:
            raise ValueError(f"No tweet_id found for {rid}")
        return f"tweet:{tweet_map[rid]}"
    if rid.startswith("romanized_dev_"):
        suffix = rid[len("romanized_dev_"):]
        if not suffix:
            raise ValueError(f"Invalid romanized row ID: {rid}")
        return f"pair:{suffix}"
    if rid.startswith("romanized_"):
        suffix = rid[len("romanized_"):]
        if not suffix:
            raise ValueError(f"Invalid romanized row ID: {rid}")
        return f"pair:{suffix}"
    if rid.startswith("code_mixed_"):
        suffix = rid[len("code_mixed_"):]
        if not suffix:
            raise ValueError(f"Invalid code-mixed row ID: {rid}")
        return f"code:{suffix}"
    raise ValueError(f"Unrecognised row ID: {rid}")


def identity_kind(identity: str) -> str:
    """Return the prefix of a source identity (``tweet``, ``pair`` or ``code``)."""
    return str(identity).split(":", 1)[0]


def derive_clusters(
    row_ids: Iterable[object],
    group_ids: Iterable[object],
    tweet_map: dict[str, str],
) -> pd.Series:
    """Build connected split clusters.

    Rows are linked if they share a merged ``group_id`` or the same source
    identity (tweet, transliteration pair, or code-mixed source row).  The
    canonical cluster name is the lexicographically smallest source identity
    in the component, so it is deterministic.
    """
    ids = [str(x) for x in row_ids]
    gids = [str(x) for x in group_ids]
    if len(ids) != len(gids):
        raise ValueError("row_ids and group_ids must have the same length")

    sids = [source_identity(rid, tweet_map) for rid in ids]
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for gid, sid in zip(gids, sids):
        union(f"g:{gid}", f"s:{sid}")

    components: dict[str, set[str]] = {}
    for sid in sids:
        components.setdefault(find(f"s:{sid}"), set()).add(sid)

    canonical = {root: min(members) for root, members in components.items()}
    result = [canonical[find(f"s:{sid}")] for sid in sids]
    index = row_ids.index if isinstance(row_ids, pd.Series) else None
    return pd.Series(result, index=index, name="cluster_id", dtype="object")


def max_cosine_similarity(
    candidate_texts: Iterable[object],
    reference_texts: Iterable[object],
    batch_size: int = 512,
) -> np.ndarray:
    """Return each candidate's maximum char 3-5-gram TF-IDF cosine to references."""
    candidates = [str(t) for t in candidate_texts]
    references = [str(t) for t in reference_texts]
    if not candidates:
        return np.zeros(0, dtype=float)
    if not references:
        return np.zeros(len(candidates), dtype=float)

    from sklearn.feature_extraction.text import TfidfVectorizer

    def clean(texts: list[str]) -> list[str]:
        return [unicodedata.normalize("NFKC", t).lower() for t in texts]

    cand_clean, ref_clean = clean(candidates), clean(references)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vectorizer.fit(ref_clean + cand_clean)
    ref_matrix = vectorizer.transform(ref_clean)

    max_sim = np.zeros(len(cand_clean), dtype=float)
    for start in range(0, len(cand_clean), batch_size):
        batch = cand_clean[start:start + batch_size]
        cand_matrix = vectorizer.transform(batch)
        sims = (cand_matrix @ ref_matrix.T).toarray()
        max_sim[start:start + len(batch)] = sims.max(axis=1)
    return max_sim
