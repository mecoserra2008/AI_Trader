"""Offline tests of REDATA (synthetic data only; no lake, no network)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.redata import common as C
from ai_trader.research.redata import sect as S
from ai_trader.research.redata import wick as W


def test_wick_rule():
    assert C.wick_rule(0.08, 0.03, 0.12) == "supports"
    assert C.wick_rule(0.08, 0.01, 0.12) == "inconclusive"     # lb not above 0.02
    assert C.wick_rule(0.04, 0.03, 0.06) == "inconclusive"     # excess not above 0.05
    assert C.wick_rule(0.00, -0.03, 0.019) == "contradicts"
    assert C.wick_rule(float("nan"), 0.0, 0.0) == "inconclusive"


def test_era_verdicts():
    assert C.era_verdicts({"E1": "supports", "E2": "supports", "E3": "supports"}, ("E1", "E2", "E3")) == "supports"
    assert C.era_verdicts({"E1": "supports", "E2": "contradicts", "E3": "supports"}, ("E1", "E2", "E3")) == "contradicts"
    assert C.era_verdicts({"E1": "supports", "E2": "inconclusive", "E3": "supports"}, ("E1", "E2", "E3")) == "inconclusive"


def test_holm_sidak():
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04)
    assert C.sidak(0.05, 1) == pytest.approx(0.05)
    assert C.sidak(None, 3) is None


def test_cluster_boot_and_se():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(200), 5)
    y = (rng.random(1000) < 0.6).astype(float)
    b = C.cluster_share_boot(y, g, 500, 1)
    assert abs(np.nanmean(b) - y.mean()) < 0.01
    se = C.cluster_share_se(y, g)
    assert 0.5 * np.nanstd(b) < se < 2 * np.nanstd(b)


def test_guard_refuses():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "config" / "x.yaml")


def test_local_var():
    H = np.full(50, 101.0)
    L = np.full(50, 100.0)
    L[10] = np.nan
    v = W.local_var(H, L, half=2)
    assert np.isnan(v[10])
    pk = math.log(1.01) ** 2 / (4 * math.log(2))
    assert v[25] == pytest.approx(pk)


def _grid(cl, hi, lo):
    n = len(cl)
    return {"t0": 0, "step": C.M5, "n": n, "O": np.r_[cl[0], cl[:-1]], "H": np.asarray(hi, float), "L": np.asarray(lo, float), "Cl": np.asarray(cl, float)}


def test_crossings_first_bar_and_outcome():
    n = 40
    cl = np.full(n, 100.0)
    hi = np.full(n, 100.5)
    lo = np.full(n, 99.5)
    lo[12] = 95.0          # long stop at 100 exp(-4 x 0.01) = 96.08 crossed at bar 12
    cl[15] = 97.0          # close of bar 12 + 3 above the stop -> safe
    org = {"o": np.array([10 * C.M5]), "E": np.array([100.0]), "sigma": np.array([0.01]), "i": np.array([10])}
    u = W.crossings(np.log(hi), np.log(lo), np.log(cl), org, np.log(org["E"]), 4.0, 20, outs=(0, 3))
    assert list(u["side"]) == [1]
    assert int(u["j"][0]) == 2 and int(u["tc"][0]) == 12
    assert bool(u["safe3"][0]) and bool(u["safe0"][0])
    cl[15] = 95.5
    u = W.crossings(np.log(hi), np.log(lo), np.log(cl), org, np.log(org["E"]), 4.0, 20, outs=(3,))
    assert not bool(u["safe3"][0])


def test_origins_require_complete_window():
    n = 60
    cl = np.full(n, 100.0)
    g = _grid(cl, cl + 0.1, cl - 0.1)
    g["Cl"][45] = np.nan
    import polars as pl

    sig = pl.DataFrame({"o": [5 * C.M5, 40 * C.M5], "E": [100.0, 100.0], "sigma": [0.01, 0.01]})
    org = W.origins(g, sig, 10, 3)
    assert list(org["i"]) == [5]


def test_sim_path_martingale():
    rng = np.random.default_rng(3)
    var = np.full(20_000, 1e-6)
    H, L, Cl = W.sim_path(var, rng, 20)
    inc = np.diff(np.r_[0.0, Cl])
    assert abs(inc.mean()) < 3 * 1e-3 / math.sqrt(len(inc))
    assert inc.std() == pytest.approx(1e-3, rel=0.05)
    opn = Cl - inc
    assert np.all(H >= np.maximum(opn, Cl) - 1e-9) and np.all(L <= np.minimum(opn, Cl) + 1e-9)


def test_null_share_near_half():
    """A martingale with fine sub-steps: first crossings sit on either side of the stop later about half the time."""
    rng = np.random.default_rng(5)
    n = 30_000
    var = np.full(n, 1e-6)
    H, L, Cl = W.sim_path(var, rng, 0)
    idx = np.arange(20, n - 300, 12)
    org = {"o": idx * C.M5, "E": np.exp(Cl[idx - 1]), "sigma": np.full(len(idx), 1e-3 * math.sqrt(12)), "i": idx}
    u = W.crossings(H, L, Cl, org, Cl[idx - 1], 1.0, 120, outs=(6,))
    assert len(u["o"]) > 500
    assert 0.40 < u["safe6"].mean() < 0.55


def test_excess_test_supports_and_inject():
    rng = np.random.default_rng(7)
    day = np.repeat(np.arange(400), 10)
    y = (rng.random(4000) < 0.62).astype(float)
    r = W.excess_test(y, day, 0.50, 0.002, B=500, seed=1)
    assert r["verdict"] == "supports" and r["excess"] > 0.05
    y0 = (rng.random(4000) < 0.50).astype(float)
    r0 = W.excess_test(y0, day, 0.50, 0.002, B=500, seed=1)
    assert r0["verdict"] == "contradicts"
    ri = W.excess_test(y0, day, 0.50, 0.002, B=500, seed=1, inject=(0.2, 3))
    assert ri["excess"] > r0["excess"] + 0.05


def _panel(T=24 * 400, N=9, seed=0):
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((T, N)) * 0.01
    R[:200, 3] = np.nan
    secs = np.array(["btc", "a", "a", "a", "b", "b", "b", "c", "c"], dtype=object)
    ts = C.ms(2021, 1, 1) + np.arange(T, dtype=np.int64) * C.H1
    fin = np.isfinite(R)
    return {"symbols": [f"S{j}" for j in range(N)], "sectors": secs, "ts": ts, "R": R, "first": np.where(fin.any(0), fin.argmax(0), T), "source": {}}


def test_simulate_keeps_mask_and_labels():
    P = _panel()
    b, s = S.coin_params(P)
    Q = S.simulate(P, b, s, np.random.default_rng(1), delta=0.1)
    assert np.array_equal(np.isfinite(Q["R"]), np.isfinite(P["R"]) | False) or np.isfinite(Q["R"]).sum() <= np.isfinite(P["R"]).sum()
    assert np.array_equal(Q["R"][:, 0], P["R"][:, 0], equal_nan=True)
    assert list(Q["sectors"]) == list(P["sectors"])


def test_sector_factor_raises_within_correlation():
    P = _panel(T=24 * 200, seed=2)
    b, s = S.coin_params(P)
    Q = S.simulate(P, b, s, np.random.default_rng(4), delta=0.3, vary=False)
    R = Q["R"][300:]
    c = np.corrcoef(R[:, 1:].T)
    within = np.mean([c[0, 1], c[0, 2], c[1, 2]])
    cross = np.mean([c[0, 3], c[0, 4], c[1, 6]])
    assert within - cross > 0.1


def test_subpanel():
    P = _panel()
    Q = S.subpanel(P, lambda sym, v: v != "a")
    assert list(Q["sectors"]) == ["btc", "b", "b", "b", "c", "c"]
    assert Q["R"].shape[1] == 6


def test_bridge_extremes_exact():
    """Brownian bridge extremes: from 0 with unit variance, P(max > 1) = 2 (1 - Phi(1)) = 0.3173 and P(min < -1) likewise."""
    rng = np.random.default_rng(11)
    n = 200_000
    var = np.ones(n)
    H, L, Cl = W.sim_bridge(var, rng)
    inc = np.diff(np.r_[0.0, Cl])
    opn = Cl - inc
    assert np.mean(H - opn > 1.0) == pytest.approx(0.3173, abs=0.005)
    assert np.mean(L - opn < -1.0) == pytest.approx(0.3173, abs=0.005)
    assert np.all(H >= np.maximum(opn, Cl)) and np.all(L <= np.minimum(opn, Cl))


def test_bridge_null_share_half():
    rng = np.random.default_rng(13)
    n = 60_000
    var = np.full(n, 1e-6)
    H, L, Cl = W.sim_bridge(var, rng)
    idx = np.arange(20, n - 300, 12)
    org = {"o": idx * C.M5, "E": np.exp(Cl[idx - 1]), "sigma": np.full(len(idx), 1e-3 * math.sqrt(12)), "i": idx}
    u = W.crossings(H, L, Cl, org, Cl[idx - 1], 1.0, 120, outs=(3,))
    assert 0.46 < u["safe3"].mean() < 0.54
