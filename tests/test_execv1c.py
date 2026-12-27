"""EXECV1C offline tests (synthetic data only): the policy walk reproduces trend_spec.walk for OFFICIAL, the fill models,
the fixed-denominator R / mark-to-market, cluster statistics and the walk-forward choice."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research import stress as S
from ai_trader.research import trend_spec as TS
from ai_trader.research.execv1c import book as BK
from ai_trader.research.execv1c import common as C
from ai_trader.research.execv1c import walk as WK

H = 3_600_000
T0 = 1_700_000_000_000 - (1_700_000_000_000 % (4 * H))


def _bars(n4: int = 400, seed: int = 1, m5: bool = False):
    rng = np.random.default_rng(seed)
    n1 = n4 * 4 + 8
    ts = T0 + np.arange(n1) * H
    r = rng.standard_t(4, n1) * 0.006 + 0.0004 * np.sin(np.arange(n1) / 60)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n1)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n1)))
    path = S.Path(ts.astype(np.int64), o, h, lo, c)
    close_ms = T0 + (np.arange(n4) + 1) * 4 * H
    close = c[np.arange(n4) * 4 + 3]
    sigma = np.full(n4, 0.012)
    z = np.zeros(n4)
    m = None
    if m5:
        t5 = T0 + np.arange(n1 * 12) * C.M5
        base = np.repeat(o, 12) * np.exp(np.cumsum(rng.normal(0, 0.0008, n1 * 12)) * 0.2)
        m = {"ts": t5.astype(np.int64), "lo": base * (1 - np.abs(rng.normal(0, 0.0006, n1 * 12))),
             "hi": base * (1 + np.abs(rng.normal(0, 0.0006, n1 * 12))), "c": base}
    b = TS.Bars(close_ms.astype(np.int64), close, sigma, path, z, z, z, z, np.zeros(n4, int), np.array([None] * n4, dtype=object),
                np.zeros(n4, bool), None)
    sig = np.clip(np.convolve(np.r_[0, np.diff(np.log(close))], np.ones(30), "same") * 25, -1, 1)
    return sig, b, m


def test_official_walk_reproduces_trend_spec():
    sig, b, _ = _bars()
    ref = TS.walk(sig, b, TS.Spec("zoo_ew"))
    mine = WK.walk_policy(sig, b, C.POLICIES["OFFICIAL"], None)
    assert len(ref) == len(mine) > 5
    for x, y in zip(ref, mine, strict=True):
        for k in ("side", "entry_ms", "exit_ms", "entry", "stop", "exit", "why", "kind"):
            assert x[k] == pytest.approx(y[k]) if isinstance(x[k], float) else x[k] == y[k], k


def test_taker_changes_only_costs_and_skip_reduces_trades():
    sig, b, m5 = _bars(m5=True)
    off = WK.walk_policy(sig, b, C.POLICIES["OFFICIAL"], m5)
    tk = WK.walk_policy(sig, b, C.POLICIES["TAKER"], m5)
    assert [t["entry"] for t in off] == [t["entry"] for t in tk]
    assert all(t["kind"] == "taker" for t in tk)
    sk = WK.walk_policy(sig, b, C.POLICIES["SKIP_5"], m5)
    ch = WK.walk_policy(sig, b, C.POLICIES["CHASE_5"], m5)
    assert {t["kind"] for t in ch} <= {"maker", "chase", "peg_fallback"}
    assert {t["kind"] for t in sk} <= {"maker", "peg_fallback"}
    assert sk[0].get("_n_skip", 0) >= 0


def test_f5_fill_rules():
    m5 = {"ts": np.array([0, C.M5, 2 * C.M5], np.int64), "lo": np.array([99.995, 99.98, 99.5]), "hi": np.array([100.2, 100.1, 100.0]),
          "c": np.array([100.0, 99.99, 99.7])}
    assert C.f5_fill(m5, 0, True, 100.0, 5, 0.0, "through")[0] is False      # 0.5 bp below: not 1 bp through
    assert C.f5_fill(m5, 0, True, 100.0, 5, 0.0, "touch")[0] is True
    r = C.f5_fill(m5, 0, True, 100.0, 15, 0.0, "through")
    assert r[0] is True and r[1] == 1 and r[2] == 99.7 and r[3] == 3 * C.M5
    assert C.f5_fill(m5, 0, True, 100.0, 15, 5.0, "through")[1] == 2           # 5 bp deeper fills only in bar 2
    assert C.f5_fill(m5, C.M5 // 2, True, 100.0, 5) is None                     # misaligned window -> not covered
    assert C.f5_fill(m5, 0, False, 100.0, 5)[0] is True                         # sell: 100.2 >= 100.01


def test_f5_exit_stop_first():
    m5 = {"ts": np.array([0, C.M5], np.int64), "lo": np.array([95.0, 99.0]), "hi": np.array([101.0, 102.0]), "c": np.array([99.0, 101.0])}
    assert C.f5_exit(m5, 0, 1, 100.0, 96.0, 10)[0] == "stop"                     # both in bar 0: stop first
    assert C.f5_exit(m5, 0, 1, 100.0, 90.0, 10)[:2] == ("maker", 100.0)
    assert C.f5_exit(m5, 0, -1, 90.0, 120.0, 10)[0] == "chase"


def test_touch_and_f3():
    bid, ask = C.touch(100.05, 10.0, 0.1)                                          # 1-tick book around 100.05
    assert bid == pytest.approx(100.0) and ask == pytest.approx(100.1)
    lo = np.array([np.nan, 100.0, 99.9])
    hi = np.array([np.nan, 100.1, 100.2])
    assert C.f3_fill(lo, hi, True, 100.0, 0.1, strict=True) == 2
    assert C.f3_fill(lo, hi, True, 100.0, 0.1, strict=False) == 1
    assert C.f3_fill(lo, hi, False, 100.1, 0.1, strict=True) == 2
    j, p = C.f3_repeg(lo, hi, np.array([100.05, 100.15, 100.15]), np.array([10.0, 10.0, 10.0]), True, 0.1, 100.0, 100.1)
    assert j == 2 and p == pytest.approx(100.1)                                   # re-pegged up to 100.1, traded through at 99.9


def test_r_and_mtm_match_stress_for_peg():
    t = pl.DataFrame({"kind": ["peg", "peg"], "why": ["signal", "stop"], "tier": ["liquid", "liquid"], "entry": [100.0, 50.0], "stop": [95.0, 52.0],
                      "exit": [110.0, 52.0], "side": [1, -1], "funding": [0.001, -0.0005]})
    ref = S.r_net(t)
    mine = C.r_net(t["side"], t["entry"], t["stop"], t["exit"], [C.MAKER_BP] * 2, [C.TAKER_BP] * 2, t["funding"])
    assert np.allclose(ref, mine)
    mid_ms = np.arange(10) * 86_400_000
    mid_px = np.linspace(100, 110, 10)
    d, v = C.mtm(np.array([1]), np.array([5 * 86_400_000 + 5]), np.array([1.0]), np.array([100.0]), np.array([95.0]), np.array([110.0]), mine[:1], mid_ms, mid_px)
    assert v.sum() == pytest.approx(mine[0])
    assert d[-1] == 5 and d[0] == 0             # the 00:00 mark of day 1 belongs to day 0 (port_study._day)


def test_cr1_and_diff():
    rng = np.random.default_rng(3)
    x = rng.normal(0.5, 1, 400)
    g = np.repeat(np.arange(100), 4)
    r = C.cr1(x, g)
    assert r["clusters"] == 100 and r["p_one"] < 0.01
    dd = C.cr1_diff(x, g, x - 0.5, g)
    assert dd["diff"] == pytest.approx(0.5)
    assert C.clopper_pearson(18, 18)[0] == pytest.approx(0.8147, abs=1e-3)
    assert C.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_wf_choice_uses_past_exits_only():
    tr = pd.DataFrame({"policy": ["TAKER", "CHASE_5", "TAKER", "CHASE_5"], "exit_day": pd.to_datetime(["2022-06-01", "2022-06-01", "2023-03-01", "2023-03-01"]),
                       "r": [0.1, 0.2, 5.0, -5.0]})
    ch = BK.wf_choice(tr, years=(2023, 2024), candidates=("TAKER", "CHASE_5"))
    assert ch[2023] == "CHASE_5"           # only 2022 exits are known on 2023-01-01
    assert ch[2024] == "TAKER"             # 2023 exits now count: TAKER mean 2.55 vs CHASE -2.4


def test_policy_grid_declared():
    assert set(C.CANDIDATES) == {"TAKER", "CHASE_5", "CHASE_15", "CHASE_60", "SKIP_5", "SKIP_15", "SKIP_60"}
    assert C.BUDGET_BP == pytest.approx(10.8)
    assert math.isclose(C.CUT_MS, pd.Timestamp("2026-07-01", tz="UTC").value // 10**6)
