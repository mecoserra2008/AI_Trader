"""COMPB unit tests on synthetic data (no repo data needed)."""

import numpy as np
import pandas as pd

from ai_trader.research.compb import listing as L
from ai_trader.research.compb import prem as P
from ai_trader.research.compb import xvf as X


def test_streak_flip_up_and_down():
    x = pd.Series([-1, -1, -1, 1, 1, -1, 1], index=pd.date_range("2024-01-01", periods=7))
    up = P.streak_flip(x, 3, up=True)
    assert list(up.index[up]) == [pd.Timestamp("2024-01-04")]
    up1 = P.streak_flip(x, 1, up=True)
    assert list(up1.index[up1]) == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-07")]
    dn = P.streak_flip(x, 2, up=False)
    assert list(dn.index[dn]) == [pd.Timestamp("2024-01-06")]


def test_take_one_position_at_a_time():
    d = pd.Timestamp("2024-01-01")
    sig = [(d, 1), (d + pd.Timedelta(days=2), 1), (d + pd.Timedelta(days=10), -1)]
    tr = P.take(sig, 7)
    assert [(e - d).days for e, _, _ in tr] == [1, 11]
    assert tr[1][2] == -1


def test_book_costs_and_episode():
    idx = pd.date_range("2024-01-01", periods=10)
    Px = pd.Series(100.0 * 1.01 ** np.arange(10), index=idx)
    F = pd.Series(0.0, index=idx)
    d, ev = P.book([(idx[1], idx[4], 1)], Px, F)
    assert abs(ev["ret"].iloc[0] - (1.01 ** 3 - 1 - P.COST)) < 1e-12
    assert abs(d.sum() - (3 * 0.01 - P.COST)) < 1e-9


def test_xvf_simulate_enters_and_exits():
    n = 10
    si = {"s_raw": np.array([0.0, 5e-4, 5e-4, 1e-4]), "je": np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3]),
          "elig": np.ones(n, bool), "gross": np.full(n, 1e-5), "fd": np.full(n, 1e-5), "px": np.zeros(n)}
    sim = X.simulate(si, 4e-4, 1, 0.0)
    assert sim["trades"][0][:2] == (1, 6)          # enter when |s| >= theta, exit when s < theta / 2
    assert sim["q"][1] == 1 and sim["q"][6] == 0


def test_listing_static_mtm_sums_to_episode():
    day = L.DAY
    ts = np.arange(0, 3 * day, L.FIVE, dtype=np.int64)
    n = len(ts)
    cl = np.linspace(100, 70, n)
    op = np.r_[100.0, cl[:-1]]
    tv = np.full(n, 1e6)
    e = L.event_path(ts, op, cl, tv, np.zeros(0, np.int64), np.zeros(0), 0, 2, side=-1)
    assert abs(e["daily"].sum() - e["ret"]) < 1e-9
    assert e["gross"] > 0


def test_holdout_guard_caps_supports_without_is_pass():
    from ai_trader.research.compb import common as C

    assert C.guard(["inconclusive", "supports"]) == ["inconclusive", "inconclusive"]
    assert C.guard(["contradicts", "supports"]) == ["contradicts", "inconclusive"]
    assert C.guard(["supports", "supports"]) == ["supports", "supports"]
    assert C.guard(["inconclusive", "contradicts"]) == ["inconclusive", "contradicts"]
    d_is = {"n": 100, "mean": 0.0, "t": 0.01, "p_one": 0.5, "p_neg": 0.5}
    d_ho = {"n": 40, "mean": 0.01, "t": 3.0, "p_one": 0.001, "p_neg": 0.999}
    assert C.verdict_trade(d_is, d_ho) == ("inconclusive", "inconclusive")
    s = {"IS": {"n": 200, "mean": -1e-5, "nw_t": -0.1, "p_one": 0.54}, "HO": {"n": 100, "mean": 1e-3, "nw_t": 3.0, "p_one": 0.002}}
    assert C.verdict_3a(s) == ["inconclusive", "inconclusive"]
