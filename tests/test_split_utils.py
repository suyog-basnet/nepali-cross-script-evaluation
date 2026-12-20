import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.split_utils import (  # noqa: E402
    derive_clusters,
    load_tweet_map,
    max_cosine_similarity,
    normalize_text,
    source_identity,
)


def test_normalize_text_keeps_devanagari_marks_and_ignores_case_punctuation():
    assert normalize_text("कि") != normalize_text("का")
    assert normalize_text("  नमस्ते,  संसार! ") == normalize_text("नमस्ते संसार")
    assert normalize_text("Ramro!") == normalize_text("ramro")


def test_load_tweet_map_and_source_identity(tmp_path):
    raw = tmp_path / "nepsee.csv"
    pd.DataFrame(
        {
            "item_id": ["111:0", "111:1", "222:0"],
            "tweet_id": ["111", "111", "222"],
        }
    ).to_csv(raw, index=False)
    tweet_map = load_tweet_map(raw)
    assert tweet_map == {"nepsee_111:0": "111", "nepsee_111:1": "111", "nepsee_222:0": "222"}
    assert source_identity("nepsee_111:0", tweet_map) == "tweet:111"
    assert source_identity("nepsee_111:1", tweet_map) == "tweet:111"
    assert source_identity("romanized_7", tweet_map) == "pair:7"
    assert source_identity("romanized_dev_7", tweet_map) == "pair:7"
    assert source_identity("code_mixed_9", tweet_map) == "code:9"
    with pytest.raises(ValueError):
        source_identity("nepsee_999:0", tweet_map)
    with pytest.raises(ValueError):
        source_identity("unknown_1", tweet_map)


def test_derive_clusters_keeps_tweets_pairs_and_merged_groups_together():
    tweet_map = {"nepsee_1:0": "1", "nepsee_1:1": "1", "nepsee_2:0": "2"}
    ids = [
        "nepsee_1:0",
        "nepsee_1:1",
        "nepsee_2:0",
        "romanized_7",
        "romanized_dev_7",
        "code_mixed_9",
        "code_mixed_10",
    ]
    groups = [
        "merged_nepsee_1:0",
        "merged_nepsee_1:1",
        "merged_nepsee_2:0",
        "merged_romanized_pair_7",
        "merged_romanized_pair_7",
        "merged_code_mixed_9",
        "merged_code_mixed_10",
    ]
    clusters = derive_clusters(pd.Series(ids), pd.Series(groups), tweet_map)
    assert clusters.iloc[0] == clusters.iloc[1] == "tweet:1"
    assert clusters.iloc[2] == "tweet:2"
    assert clusters.iloc[3] == clusters.iloc[4] == "pair:7"
    assert clusters.iloc[5] == "code:9"
    # Same merged group links two different source identities.
    linked = derive_clusters(
        pd.Series(["code_mixed_9", "romanized_7"]),
        pd.Series(["merged_shared", "merged_shared"]),
        tweet_map,
    )
    assert linked.iloc[0] == linked.iloc[1] == "code:9"


def test_max_cosine_similarity_flags_near_duplicate():
    refs = ["आज मार्च ८ अन्तर्राष्ट्रिय महिला दिवस ।", "aaba 1 lakh ko cake katnu"]
    cands = ["आज मार्च ८ अन्तर्राष्ट्रिय महिला दिवस", "totally unrelated sentence"]
    sims = max_cosine_similarity(cands, refs)
    assert sims[0] >= 0.85
    assert sims[1] < 0.5
    assert max_cosine_similarity([], refs).shape == (0,)
    assert np.allclose(max_cosine_similarity(cands, []), 0.0)
