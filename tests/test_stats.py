import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stats import (bootstrap_ci, consistency_flags, load_triplet_predictions,  # noqa: E402
                       mcnemar_exact)


def _write(tmp_path, rows):
    p = tmp_path / "pred.csv"
    pd.DataFrame(rows, columns=["group_id", "script", "true_sentiment",
                                "predicted_sentiment"]).to_csv(p, index=False)
    return p


def _group(g, true, d, r, c):
    return [(g, "devanagari", true, d), (g, "romanized", true, r), (g, "code_mixed", true, c)]


def test_consistency_cases(tmp_path):
    rows = (_group("a", "positive", "positive", "positive", "positive")      # consistent + correct
            + _group("b", "positive", "positive", "neutral", "positive")     # flip
            + _group("c", "positive", "negative", "negative", "negative"))   # consistent but wrong
    f = consistency_flags(load_triplet_predictions(_write(tmp_path, rows)))
    assert f.consistent.tolist() == [True, False, True]
    assert f.consistent_correct.tolist() == [True, False, False]


def test_incomplete_group_rejected(tmp_path):
    rows = _group("a", "positive", "positive", "positive", "positive")[:2]
    with pytest.raises(ValueError):
        load_triplet_predictions(_write(tmp_path, rows))


def test_bootstrap_constant_and_bounds():
    m, lo, hi = bootstrap_ci(np.ones(20))
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
    m, lo, hi = bootstrap_ci([1] * 48 + [0] * 20)
    assert lo <= m <= hi and abs(m - 48 / 68) < 1e-9


def test_bootstrap_reproducible():
    x = [1, 0, 1, 1, 0, 1, 0, 1]
    assert bootstrap_ci(x, seed=1) == bootstrap_ci(x, seed=1)


def test_mcnemar_known_values():
    # b=10, c=0 -> exact two-sided p = 2 * 0.5**10
    a = [1] * 10 + [1] * 5
    b = [0] * 10 + [1] * 5
    r = mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (10, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact([1, 0], [1, 0])["p_value"] == 1.0
    assert mcnemar_exact([1, 0, 1], [0, 1, 1])["p_value"] == 1.0  # b == c


def test_mcnemar_length_mismatch():
    with pytest.raises(ValueError):
        mcnemar_exact([1, 0], [1])


def test_holm_known_values():
    from src.stats import holm_adjust
    got = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert [round(x, 4) for x in got] == [0.03, 0.06, 0.06, 0.02]
    assert holm_adjust([0.9, 0.5]) == [1.0, 1.0]
