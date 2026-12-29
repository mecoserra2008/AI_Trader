"""COSTAUD (offline): live-rule ports, cost primitives, the stop-trigger search, the peg simulator and the inference helpers."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.costaud import common as C
from ai_trader.research.costaud import measure as M


def test_tier_for_matches_the_rust_unit_test():
    # crates/at-risk/src/live.rs tiers_from_rank_and_turnover
    cases = [((1, 5e9, 0.1), 0), ((10, 5e8, 1.0), 0), ((11, 5e8, 1.0), 1), ((3, 5e9, 8.0), 1), ((5, 1e6, 0.5), -1),
             ((200, 4e6, 20.0), 2), ((200, 1e5, 1.0), -1), ((200, 4e6, 80.0), -1)]
    for (r, t, s), want in cases:
        assert int(C.tier_for(r, t, s)) == want, (r, t, s)
    assert int(C.tier_for(np.nan, 5e9, 1.0)) == 2            # unknown rank: only the rank-free tier can hold
    assert int(C.tier_for(3, np.nan, 1.0)) == -1


def test_live_cost_formulas():
    assert C.exit_bps("crypto") == 7.5 and C.exit_bps("tradfi") == 4.75
    # max_loss: q (|e - s| + e (2.0 + 1.3) / 1e4 + s (5.5 + 25) / 1e4)
    got = C.max_loss_usd(1.0, 100.0, 97.0, "crypto", 25.0)
    assert math.isclose(got, 3.0 + 100 * 3.3e-4 + 97 * 30.5e-4)


def test_taker_slip_and_walk():
    assert np.allclose(C.walk_bp(100.0, 10_000.0), 0.125)
    assert np.isnan(C.walk_bp(100.0, 0.0))
    # no mid move: buy and sell both pay half spread + walk
    b = C.taker_slip(100.0, 100.0, 4.0, 0.1, +1)
    s = C.taker_slip(100.0, 100.0, 4.0, 0.1, -1)
    assert np.isclose(b, 2.1) and np.isclose(s, 2.1)
    # a mid move cancels in the two-sided mean
    b = C.taker_slip(100.0, 100.05, 4.0, 0.0, +1)
    s = C.taker_slip(100.0, 100.05, 4.0, 0.0, -1)
    assert np.isclose(0.5 * (b + s), 2.0)


def test_touch_arrays_match_execv1c():
    from ai_trader.research.execv1c.common import touch

    rng = np.random.default_rng(1)
    for _ in range(200):
        mid, sp, tick = rng.uniform(0.5, 200), rng.uniform(0, 30), rng.choice([0.0001, 0.001, 0.01, 0.1])
        b, a = C.touch_arrays(mid, sp, tick)
        b2, a2 = touch(mid, sp, tick)
        assert np.isclose(b, b2) and np.isclose(a, a2)


def _brute_first(x, start, lv, below, h):
    for j in range(start, min(start + h, len(x))):
        if (below and x[j] <= lv) or ((not below) and x[j] >= lv):
            return j
    return -1


def test_first_hit_equals_brute_force():
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=5000)).astype(np.float32)
    tmin = C.sparse_table(x, 13, "min")
    tmax = C.sparse_table(x, 13, "max")
    st = rng.integers(0, 4999, size=300)
    lv = x[st] + rng.normal(scale=10, size=300).astype(np.float32)
    for below, tbl in ((True, tmin), (False, tmax)):
        got = C.first_hit(tbl, st, lv, below, 3000)
        want = [_brute_first(x, s, v, below, 3000) for s, v in zip(st, lv, strict=True)]
        assert list(got) == want


def test_next_gap_start():
    pres = np.ones(100, bool)
    pres[20:25] = False          # short gap (5): not a gap
    pres[50:70] = False          # long gap (20)
    g = C.next_gap_start(pres, 10)
    assert g[0] == 50 and g[49] == 50 and g[50] == 50 and g[71] == 100


def test_sigma_uses_only_past_returns():
    mid = np.exp(np.cumsum(np.r_[0.0, np.full(2999, 1e-4)]))
    use = np.ones(3000, bool)
    s = M.sigma_1h(mid, use)
    assert np.isnan(s[500]) and np.isclose(s[2000], 1.0 * math.sqrt(1200), rtol=1e-6)
    mid2 = mid.copy()
    mid2[2001:] *= 1.5            # a future jump never changes sigma at 2000
    assert np.isclose(M.sigma_1h(mid2, use)[2000], s[2000])


def _arrays(mid, lo, hi, spread):
    n = len(mid)
    return {"mid": mid, "low": lo, "high": hi, "spread_bps": spread, "db25": np.full(n, 1e6), "da25": np.full(n, 1e6),
            "span": np.full(n, 100.0), "book_cov": np.ones(n), "ms": np.arange(n) * 3000, "present": np.ones(n, bool),
            "usable": np.ones(n, bool)}


def test_peg_matches_execv1c_repeg():
    from ai_trader.research.execv1c.common import f3_repeg, touch

    rng = np.random.default_rng(3)
    n = 1200
    mid = 100 * np.exp(np.cumsum(rng.normal(scale=2e-4, size=n)))
    spread = rng.uniform(1, 6, size=n)
    lo = mid * np.exp(-rng.uniform(0, 6e-4, size=n))
    hi = mid * np.exp(rng.uniform(0, 6e-4, size=n))
    a = _arrays(mid, lo, hi, spread)
    dec = np.array([10, 200, 500])
    tick = np.full(3, 0.01)
    P = M.peg_rows(a, dec, tick, np.full(3, 100.0), counts=False, fee_gap=3.5)
    for row in P.iter_rows(named=True):
        i, side = row["i"], row["side"]
        b0, a0 = touch(mid[i], spread[i], 0.01)
        # f3_repeg's candle j uses mid / spread at window index j - 1: pass the arrays shifted to start at candle i + 1
        j, px = f3_repeg(lo[i + 1:i + 1 + C.PEG_WINDOW_C], hi[i + 1:i + 1 + C.PEG_WINDOW_C],
                         np.r_[mid[i + 1:i + C.PEG_WINDOW_C], np.nan], np.r_[spread[i + 1:i + C.PEG_WINDOW_C], np.nan],
                         side > 0, 0.01, b0, a0)
        # f3_repeg's candle j uses the touch of window candle j - 1, i.e. global candle i + j: same as peg_rows
        assert row["filled"] == (j >= 0)
        if j >= 0:
            assert row["w"] == j
            assert np.isclose(row["slip_fill"], side * 1e4 * math.log(px / mid[i]))


def test_stop_rows_trigger_and_slip():
    n = 4000
    mid = np.full(n, 100.0)
    mid[3000:] = 99.0                                  # a 100 bp drop at candle 3000
    lo, hi = mid.copy(), mid.copy()
    a = _arrays(mid, lo, hi, np.full(n, 2.0))
    sig = np.full(1, 50.0)                             # 1 sigma = 50 bp -> k = 1 level at 99.50
    S = M.stop_rows(a, np.array([1500]), sig, np.full(1, 100.0), counts=False)
    r = S.filter((pl.col("side") == 1) & (pl.col("k") == 1.0)).row(0, named=True)
    assert r["j"] == 3000 and r["f"] == 3001
    lv = 100 * math.exp(-50 / 1e4)
    px = 99.0 * math.exp(-(1.0 + 12.5 * 100 / 1e6) / 1e4)
    assert np.isclose(r["slip"], 1e4 * math.log(lv / px))
    assert S.filter((pl.col("side") == 1) & (pl.col("k") == 4.0))["j"][0] == -1   # 200 bp never reached


def test_cluster2_and_holm():
    rng = np.random.default_rng(0)
    y = rng.normal(2.5, 1.0, size=2000)
    g1 = rng.integers(0, 40, size=2000)
    g2 = rng.integers(0, 30, size=2000)
    r = C.t_test(C.cluster2_mean(y, g1, g2), 2.0)
    assert r["p_gt"] < 1e-6 and r["df"] == 29
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h == {"a": 0.02, "b": 0.04, "c": None}
    assert C.overall("supports", "supports") == "supports" and C.overall("supports", "contradicts") == "contradicts"


def test_boot_quantile_and_p():
    x = np.r_[np.zeros(990), np.full(10, 100.0)]
    g = np.arange(1000) % 50
    r = C.boot_quantile(x, g, 0.99, reps=200)
    assert r["point"] == pytest.approx(np.quantile(x, 0.99))
    pg, pl_ = C.boot_p(r["draws"], 1e9)
    assert pl_ < 0.01 and pg > 0.99


def test_guard_refuses_lake_and_config(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "config" / "fees.yaml")
