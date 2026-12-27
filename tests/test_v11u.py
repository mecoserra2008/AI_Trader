"""V11U (offline, synthetic data): the fast V11 engine equals the TRENDSR engine, universes act only through the mask,
duplicates behave as copies, a market leaving the universe is closed, and every point-in-time input ignores data on or
after its decision day (registered ae39979)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.trendsr import engine as E
from ai_trader.research.v11u import common as C
from ai_trader.research.v11u import fastv11 as F
from ai_trader.research.v11u import universes as U

CFG = E.Cfg(sleeves=("trend",), min_sessions=300)


def _frames(k=6, n=1500, seed=0, start="2001-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    frames, meta = {}, {}
    for i in range(k):
        r = rng.standard_t(5, n) * 0.01 + 0.0003 * np.sin(np.arange(n) / (60 + 15 * i))
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.002, n))
        f = pd.DataFrame({"close": c, "open": o, "adj": c, "carry": np.nan, "roll": False, "rollcost": False,
                          "volume": rng.integers(1000, 5000, n).astype(float)}, index=idx)
        nm = f"M{i}"
        frames[nm] = f
        meta[nm] = {"mult": 50.0, "ccy": "USD", "cls": "A" if i < 3 else "B", "tier": "F", "cost_side": (0.25 * 50, 2.5)}
    return frames, meta


def _exact(frames, meta):
    P = E.build_panel(frames, meta, CFG)
    s = E.simulate(P, CFG)
    return pd.Series(s["net"], index=s["dates"]).iloc[s["t0"]:]


def test_fast_engine_equals_trendsr_engine_full_universe():
    fr, meta = _frames()
    pre = F.precompute(fr, meta, None, None, CFG)
    got = F.run(pre, U.fixed(list(fr)))["net"]
    ref = _exact(fr, meta)
    j = pd.concat([got, ref], axis=1, join="inner")
    assert len(j) == len(ref) and len(j) > 300
    assert float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()) < 1e-12


def test_fixed_subset_equals_engine_on_the_subset_alone():
    fr, meta = _frames()
    pre = F.precompute(fr, meta, None, None, CFG)
    sub = ["M0", "M2", "M3", "M5"]
    got = F.run(pre, U.fixed(sub))["net"]
    ref = _exact({k: fr[k] for k in sub}, {k: meta[k] for k in sub})
    j = pd.concat([got, ref], axis=1, join="inner")
    assert float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()) < 1e-12


def test_duplicate_is_a_copy():
    fr, meta = _frames(k=4)
    pre = F.precompute(fr, meta, None, None, CFG)
    got = F.run(pre, {2001: {"M0": 2, "M1": 1, "M2": 1, "M3": 1}})["net"]
    fr2 = dict(fr)
    meta2 = dict(meta)
    fr2["M0b"] = fr["M0"].copy()
    meta2["M0b"] = dict(meta["M0"])
    ref = _exact(fr2, meta2)
    j = pd.concat([got, ref], axis=1, join="inner")
    assert j.corr().iloc[0, 1] > 0.999
    assert abs(C.sharpe252(j.iloc[:, 0]) - C.sharpe252(j.iloc[:, 1])) < 0.02


def test_universe_exit_closes_the_position_and_outsiders_hold_nothing():
    fr, meta = _frames(n=1800)
    pre = F.precompute(fr, meta, None, None, CFG)
    names = list(fr)
    sets = {2001: names, 2005: [n for n in names if n != "M1"], 2006: names}
    r = F.run(pre, sets, keep_inst=True)
    N = r["N"]
    k = pre.names.index("M1")
    yr = pre.dates.year.to_numpy()
    assert np.abs(N[yr == 2005, k]).max() == 0
    assert np.abs(N[yr == 2004, k]).max() > 0 and np.abs(N[yr == 2006, k]).max() > 0
    r2 = F.run(pre, U.fixed([n for n in names if n != "M4"]), keep_inst=True)
    assert np.abs(r2["N"][:, pre.names.index("M4")]).max() == 0


def test_liquidity_uses_only_sessions_before_1_jan():
    idx = pd.bdate_range("2003-01-01", "2006-12-31")
    s = pd.Series(1e8, index=idx)
    L0 = C.liquidity_table({"X": s}, years=(2005, 2006))
    s2 = s.copy()
    s2.loc["2005-01-01":] = 1e12                       # on / after the decision day: no effect on L(2005)
    L1 = C.liquidity_table({"X": s2}, years=(2005, 2006))
    assert L1.at[2005, "X"] == L0.at[2005, "X"] and L1.at[2006, "X"] != L0.at[2006, "X"]
    s3 = s.copy()
    s3.loc["2004-01-01":"2004-12-31"] = np.nan          # no positive volume in the window -> carried from 2004's L
    L3 = C.liquidity_table({"X": s3}, years=(2004, 2005, 2006))
    assert L3.at[2005, "X"] == L3.at[2004, "X"]


class _Cx(U.Ctx):
    def __init__(self):
        idx = pd.bdate_range("2000-01-03", "2006-12-29")
        fr = {n: pd.DataFrame(index=idx) for n in ("P1", "F1", "F2", "F3", "F4", "YM")}
        meta = {"P1": {"cls": "Equity", "tier": "S"}, "F1": {"cls": "Equity", "tier": "F"}, "F2": {"cls": "Equity", "tier": "F"},
                "F3": {"cls": "Ags", "tier": "F"}, "F4": {"cls": "Ags", "tier": "F"}, "YM": {"cls": "Equity", "tier": "F"}}
        L = pd.DataFrame({"F1": 100e6, "F2": 10e6, "F3": 60e6, "F4": np.nan, "YM": 500e6}, index=list(range(2001, 2008)))
        super().__init__(fr, meta, L, pd.DataFrame(index=list(range(2001, 2008))), years=range(2001, 2008))


def test_rules_floor_proxies_and_t23_sizes():
    cx = _Cx()
    s = U.pit_liq(cx, 50e6)[2005]
    assert set(s) == {"P1", "F1", "F3", "YM"}                 # proxy always in; F2 below the floor; F4 unknown L
    t = U.liq_t23(cx)[2005]
    assert set(t) == {"P1", "YM", "F1", "F3"}                 # Equity: ceil(2/3 x 3) = 2 of F1 F2 YM by L; Ags: 1 of F3
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = U.rand_t23(cx, rng)[2005]
        assert "P1" in r and len(r) == 4
        b = U.boot(cx, rng)[2005]
        assert sum(b.values()) == 5                           # official = all but YM
    o = U.oracle_t23(cx, {"F2": 9.0, "F1": 1.0, "F3": 0.5})[2005]
    assert set(o) == {"P1", "F2", "F1", "F3"}                 # YM ranks last (not in the official run)


def test_set_at_and_year_mask():
    fr, meta = _frames(k=3)
    pre = F.precompute(fr, meta, None, None, CFG)
    Cm = F.year_mask(pre, {2002: ["M0"], 2004: {"M1": 2}})
    yr = pre.dates.year.to_numpy()
    k0, k1 = pre.names.index("M0"), pre.names.index("M1")
    assert (Cm[yr == 2001, k0] == 1).all() and (Cm[yr == 2003, k1] == 0).all() and (Cm[yr == 2004, k1] == 2).all()
    assert U.set_at({2002: ["a"], 2004: ["b"]}, 2003) == ["a"] and U.set_at({2002: ["a"]}, 2000) == ["a"]
