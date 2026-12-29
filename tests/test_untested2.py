"""UNTESTED-2: offline unit checks of the new statistics helpers (no lake, no cached data)."""
from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.untested2 import flow3s, fpt10


def test_roll_stats_trailing_excludes_current():
    x = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 100.0])
    mu, sd = flow3s.roll_stats(x, 3, 2)
    assert np.isnan(mu[0]) and np.isnan(mu[1])          # fewer than 2 valid before t
    assert mu[2] == 1.5                                  # x[0..1]
    assert mu[4] == 2.5                                  # x[1..3], NaN skipped
    assert mu[5] == 4.0 and np.isclose(sd[5], np.std([3.0, 5.0], ddof=1))   # x[2..4]; the current 100 never enters


def test_logit_groups_recovers_group_shift():
    rng = np.random.default_rng(0)
    n = 40_000
    g = rng.integers(0, 4, n)
    off = rng.normal(-0.5, 0.5, n)
    true = np.array([0.0, -0.3, 0.2, 0.0])
    p = 1 / (1 + np.exp(-(off + true[g])))
    y = (rng.random(n) < p).astype(float)
    day = np.arange(n) // 200
    r = fpt10.logit_groups(y, g, off, day)
    assert np.allclose(r["beta"], true, atol=0.06)
    s = fpt10.summarise(r["beta"], r["var"])
    assert s["pivot_4h"]["holm_p"] < 0.01 and s["round"]["holm_p"] < 0.01 and s["pivot_1h"]["p"] > 0.01


def test_part_split_at_dec_3():
    ms = np.array([int(flow3s.PART_B.timestamp() * 1000) - 3000, int(flow3s.PART_B.timestamp() * 1000)])
    assert list(flow3s.part_of(ms)) == ["A", "B"]


def test_usable_mid_requires_book_cov():
    d = pl.DataFrame({"mid": [1.0, 2.0, None, 4.0], "book_cov": [0.6, 0.4, 0.9, None]})
    m = flow3s.usable_mid(d)
    assert m[0] == 1.0 and np.isnan(m[1]) and np.isnan(m[2]) and np.isnan(m[3])
