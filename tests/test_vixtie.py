"""Offline tests for VIXTIE (no data files read)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.btcnq2 import stats as S2
from ai_trader.research.vixtie import common as C
from ai_trader.research.vixtie import data as D
from ai_trader.research.vixtie import later as LT
from ai_trader.research.vixtie import stats as S


def test_masked_slope_equals_btcnq2_hc1():
    rng = np.random.default_rng(0)
    x = rng.standard_t(4, 500)
    y = 0.4 * x + rng.standard_normal(500)
    b, se, n = S.slope_m(x, y, np.ones(500, bool))
    b2, se2 = S2.slope_hc(x, y)
    assert abs(b[0] - b2[0]) < 1e-12 and abs(se[0] - se2[0]) < 1e-12 and n[0] == 500
    y2 = y.copy()
    y2[:50] = np.nan
    b3, _, n3 = S.slope_m(x, y2, np.ones(500, bool))
    assert n3[0] == 450 and abs(b3[0] - S2.slope_hc(x[50:], y[50:])[0][0]) < 1e-12


def test_split_detects_planted_state_effect_and_pool_is_inverse_variance():
    rng = np.random.default_rng(1)
    T = 6000
    x = rng.standard_normal(T)
    st = np.where(rng.random(T) < 0.5, "hi", "lo").astype(object)
    y = (0.3 + 0.2 * (st == "hi")) * x + rng.standard_normal(T)
    c = S.one(S.split(x, y, st, np.ones(T, bool)))
    assert 0.12 < c["diff"] < 0.28 and c["t"] > 3
    a = {"diff": np.array([0.1]), "se": np.array([0.1])}
    b = {"diff": np.array([0.3]), "se": np.array([0.2])}
    p = S.pool([a, b])
    assert abs(p["diff"][0] - (0.1 / 0.01 + 0.3 / 0.04) / (1 / 0.01 + 1 / 0.04)) < 1e-12


def test_pooled_contrast_immune_to_era_beta_levels():
    """Constant but era-varying betas with different state mixes: the naive pooled fit is biased, the stratified pool is not."""
    rng = np.random.default_rng(2)
    n = 4000
    x = rng.standard_normal(2 * n)
    era1 = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    st = np.where(era1, np.where(rng.random(2 * n) < 0.2, "hi", "lo"), np.where(rng.random(2 * n) < 0.8, "hi", "lo")).astype(object)
    y = np.where(era1, 0.6, 0.2) * x + rng.standard_normal(2 * n)
    c1, c3 = S.split(x, y, st, era1), S.split(x, y, st, ~era1)
    pooled = S.pool([c1, c3])
    naive = S.split(x, y, st, np.ones(2 * n, bool))
    assert abs(pooled["t"][0]) < 2.5 and naive["t"][0] < -5


def test_tercile_state_is_point_in_time():
    vd = np.array([f"2020-{m:02d}-{d:02d}" for m in range(1, 13) for d in (5, 15, 25)])
    vc = np.arange(len(vd), dtype=float)
    st = D.tercile_state(vd, vc, np.array([vd[20], vd[21]], dtype=object), win=9)
    assert st[0] == "hi"                                       # row 19 against rows 10..18
    vc2 = vc.copy()
    vc2[20:] = -100.0                                          # rows on / after the ref cannot change the state
    assert D.tercile_state(vd, vc2, np.array([vd[20]], dtype=object), win=9)[0] == "hi"
    assert list(D.prev_ref(np.array(["a", "b", "c"], dtype=object))) == ["", "a", "b"]


def test_fwd_beta_and_log_rv_match_loops():
    rng = np.random.default_rng(3)
    T = 120
    b = rng.standard_normal(T)
    a = 0.5 * b + rng.standard_normal(T)
    a[[7, 40]] = np.nan
    fb = S.fwd_beta(a, b, 20, 15)
    for s in (0, 10, 30, 90):
        w = slice(s + 1, s + 21)
        m = np.isfinite(a[w])
        assert abs(fb[s] - np.polyfit(b[w][m], a[w][m], 1)[0]) < 1e-10
    assert np.isnan(fb[T - 20:]).all()
    lr = D.log_rv(a, 20, 15)
    for s in (25, 60):
        w = a[s - 19:s + 1]
        w = w[np.isfinite(w)]
        assert abs(lr[s] - np.log(np.mean(w * w))) < 1e-12


def test_expanding_forecast_uses_only_complete_targets():
    rng = np.random.default_rng(4)
    T = 800
    F = rng.standard_normal(T)
    y = 0.5 * F + rng.standard_normal(T)
    o = np.array([400, 600])
    f1 = S.expanding_forecast(F, y, o, h=20, nmin=100)
    y2 = y.copy()
    y2[381:] += 100.0                                           # targets not complete at origin 400 (s + 20 > 400)
    f2 = S.expanding_forecast(F, y2, o, h=20, nmin=100)
    assert abs(f1[0] - f2[0]) < 1e-9 and abs(f1[1] - f2[1]) > 1.0
    m, t = S.nw_mean_t(np.r_[np.ones(50), -np.ones(50)] + 0.1, 3)
    assert abs(m - 0.1) < 1e-12 and np.isfinite(t)


def test_world_raw_flip_is_centred_and_zconst_moves_with_ratio():
    rng = np.random.default_rng(5)
    T = 3000
    rb = rng.standard_normal(T) * 0.01
    ra = rng.standard_normal(T) * 0.03
    Vr = {"od": np.arange(700000, 700000 + T), "ra": ra, "rb": rb, "sa": np.full(T, 0.03), "sb": np.full(T, 0.01), "za": ra / 0.03, "zb": rb / 0.01}
    st = np.where(rng.random(T) < 0.5, "hi", "lo").astype(object)
    Y = S.world_raw(Vr, "flip", np.full(T, 0.9), list(range(50)), 7)
    d = S.split(rb, Y, st, np.ones(T, bool))["diff"]
    assert abs(np.mean(d)) < 0.1
    Yz = S.world_raw(Vr, "zconst", np.full(T, 0.9), list(range(10)), 7)
    assert abs(np.mean(S.split(rb, Yz, st, np.ones(T, bool))["diff"])) < 0.2


def test_guard_and_later_refusals():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(SystemExit):
        LT.read_alt(force_date="2027-06-01")
    with pytest.raises(SystemExit):
        LT.read_btc1h(force_date="2027-07-01")
    assert C.era_of("2021-05-05") == "E1" and C.era_of("2024-08-01") == "E3" and C.era_of(C.CUT) is None
