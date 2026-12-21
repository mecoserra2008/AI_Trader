"""XTA walker parity: the next-open walker equals trend_sleeves.walk when every open equals the previous close."""

import numpy as np

from ai_trader.agent.trend_sleeves import walk
from ai_trader.research.xta import holm, walk_next_open


def _path(seed: int, n: int = 1500):
    rng = np.random.default_rng(seed)
    r = rng.standard_t(4, n) * 0.01 + 0.0004 * np.sin(np.arange(n) / 90)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]                                   # open = previous close (no overnight gap)
    hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    z = np.convolve(r, np.ones(40) / 40, mode="full")[:n] / 0.0016
    s = np.clip(np.tanh(z), -1, 1)
    sig = np.full(n, 0.01)
    return o, hi, lo, c, s, sig


def test_next_open_equals_close_walk_without_gaps():
    for seed in range(5):
        o, hi, lo, c, s, sig = _path(seed)
        n = len(c)
        cms = np.arange(n, dtype=np.int64) * 86_400_000 + 23 * 3_600_000      # close of bar t
        # path bar i opens inside (close_{i-1}, close_i): walk() checks it for a position decided at close i-1
        path = {"ts": cms - 3_600_000, "o": o, "h": hi, "l": lo, "c": c}
        w = walk(cms, c, s, sig, path)
        v = walk_next_open(o, hi, lo, s, sig)
        a = [(t["side"], round(t["entry"], 9), round(t["exit"], 9), t["why"]) for t in w["trades"]]
        b = [(t["side"], round(t["entry"], 9), round(t["exit"], 9), t["why"]) for t in v["trades"]]
        assert a == b, (seed, len(a), len(b))
        assert len(a) > 10


def test_holm():
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(h["a"] - 0.03) < 1e-12 and abs(h["c"] - 0.06) < 1e-12 and abs(h["b"] - 0.06) < 1e-12
