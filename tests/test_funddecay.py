"""Offline tests for FUNDDECAY (src/ai_trader/research/funddecay): the decay sum, the populations, the refit, the paired
cluster bootstrap, the timestamp eligibility, the verdict rules and the later reads' date gates. No data files are read."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import xs as XS
from ai_trader.research.funddecay import common as C
from ai_trader.research.funddecay import later as L
from ai_trader.research.funddecay import run as R


def test_decay_sum_equals_desk():
    rng = np.random.default_rng(1)
    for _ in range(200):
        last, mu = rng.normal(0, 1e-3), rng.normal(0, 3e-4)
        iv = float(rng.choice([1.0, 2.0, 4.0, 8.0]))
        phi = float(rng.uniform(0.01, 0.99))
        for h in (24.0, 168.0):
            a = XS.decay_cost(last, mu, iv, h, phi)
            b = C.decay_sum([last], [mu], [iv], h, phi)[0]
            assert abs(a - b) <= 1e-12 * max(1.0, abs(a))
    assert XS.FUNDING_PHI_8H == C.PHI_DESK


def test_scored_set_and_population():
    last = np.array([1e-3, 1e-3, -1e-3, -1e-3, 1e-4])
    mu = np.array([1e-4, -1e-4, -1e-4, 1e-4, 1e-3])
    iv = np.full(5, 8.0)
    ins = C.in_scored_set(last, mu, iv)
    assert list(ins) == [True, False, True, False, True]
    s = np.sign(last)
    for p in C.PHI_GRID:
        e = s * C.decay_sum(last, mu, iv, 24.0, p)
        assert (e[ins] > 0).all()
    e085 = s * C.decay_sum(last, mu, iv, 24.0, 0.85)
    e01 = s * C.decay_sum(last, mu, iv, 24.0, 0.01)
    pop = C.in_pop(e085, e01)
    assert pop[0] and not pop[1]


def test_log_ratio_and_nae():
    y = C.log_ratio(np.array([1.0, -1.0, 0.0]), np.array([2.0, 1.0, 1.0]))
    assert y[0] == pytest.approx(math.log(0.5)) and np.isneginf(y[1]) and np.isneginf(y[2])
    n = C.nae(np.array([3e-3]), np.array([2e-3]), np.array([1e-3]), np.array([8.0]))
    assert n[0] == pytest.approx(1 / 3)


def test_cluster_boot_matches_concatenation():
    rng = np.random.default_rng(2)
    v = rng.normal(size=40)
    v[:5] = -np.inf
    w = rng.normal(size=40)
    g = rng.integers(0, 7, 40)
    med, mean = C.cluster_boot([v], g, B=25, seed=9, means=[w])
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    r = np.random.default_rng(9)
    for b in range(25):
        k = r.integers(0, G, G)
        cv = np.concatenate([v[inv == c] for c in k])
        cw = np.concatenate([w[inv == c] for c in k])
        m = np.median(cv)
        assert (m == med[b, 0]) or (np.isinf(m) and np.isinf(med[b, 0]))
        assert mean[b, 0] == pytest.approx(cw.mean(), abs=1e-12)


def _panel(phi: float, n: int = 6000, seed: int = 3, recv: float = 0.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], n)
    last = s * np.exp(rng.normal(np.log(5e-4), 0.5, n))
    mu = s * np.abs(last) * rng.uniform(0.05, 0.3, n)
    iv = np.full(n, 4.0)
    e = s * C.decay_sum(last, mu, iv, 24.0, phi)
    real = e * np.exp(rng.normal(0, 0.4, n))
    flip = rng.random(n) < recv
    real[flip] = -np.abs(real[flip])
    return pl.DataFrame({"symbol": (np.arange(n) % 50).astype(str), "t": C.ms(2025, 3, 1) + (np.arange(n) // 50) * C.DAY, "last": last,
                         "mean_90": mu, "interval_h": iv, "real24": s * real})


def test_fit_recovers_phi_and_edges():
    for true in (0.4, 0.7):
        f = R.fit(_panel(true))
        assert abs(f["phi"] - true) <= 0.03 and f["edge"] is False
    f = R.fit(_panel(0.4, recv=0.2))
    y = R.y_at(_panel(0.4, recv=0.2), f["phi"])
    assert abs(np.median(y)) < 0.03
    assert C.fit_phi(-np.ones(40), np.full(40, 1e-3), np.full(40, 1e-4), np.full(40, 8.0))["phi"] is None


def test_osa_rules():
    P = _panel(0.5, recv=0.05)
    ok = R.osa_segment(P, 0.5, False, 11, B=300)
    assert ok["part"]["pass"] and not ok["part"]["contra"]
    bad = R.osa_segment(P, 0.85, False, 12, B=300)
    assert not bad["part"]["pass"] and bad["part"]["contra"] and bad["part"]["side"] == "below"
    edge = R.osa_segment(P, 0.5, True, 11, B=300)
    assert not edge["part"]["pass"]
    small = R.osa_segment(P.head(20), 0.5, False, 11, B=50)
    assert not small["part"]["pass"] and not small["part"]["contra"]


def test_dbt_part_and_std():
    assert C.dbt_part({"n": 100, "median": -0.5, "p_reg": 0.01, "ci90": [-0.7, -0.3], "p_companion": 0.01})["pass"]
    c = C.dbt_part({"n": 100, "median": -0.05, "p_reg": 0.9, "ci90": [-0.2, 0.1], "p_companion": 0.9})
    assert c["contra"] and not c["pass"]
    assert not C.dbt_part({"n": 10, "median": -0.5, "p_reg": 0.01, "ci90": [-0.7, -0.3]})["pass"]
    assert C.std_verdict(True, False, True, False) == ("supports", "supports", "supports")
    assert C.std_verdict(True, False, False, False) == ("supports", "inconclusive", "inconclusive")
    assert C.std_verdict(False, False, True, False)[1] == "inconclusive"
    assert C.std_verdict(True, False, False, True)[2] == "contradicts"


def test_eligibility_ts_matches_fread():
    from ai_trader.research.readaud import fread as F

    ts = np.r_[np.arange(0, 200 * C.DAY, 8 * C.H1), 200 * C.DAY + np.arange(0, 60 * C.DAY, 4 * C.H1)].astype(np.int64)
    ts = np.delete(ts, [500, 701])
    r = np.random.default_rng(4).normal(1e-4, 1e-4, len(ts))
    o = F.origins(ts)
    a = F.origin_features(ts, r, o, realised=True)
    b = C.eligibility_ts(ts, o)
    for k in ("switch", "n7_exp", "n7_act", "n24_act", "interval_h"):
        assert np.array_equal(np.nan_to_num(a[k], nan=-9), np.nan_to_num(b[k], nan=-9))


def test_segments_and_windows():
    seg = C.segment(np.array([C.ms(2025, 2, 28), C.ms(2025, 3, 1), C.IS_LAST, C.IS_LAST + C.DAY, C.CUT, C.HO_LAST, C.HO_LAST + C.DAY]))
    assert list(seg) == ["", "IS", "IS", "", "HO", "HO", ""]
    assert C.IS_LAST + C.WEEK <= C.CUT and C.HO_LAST + C.WEEK < C.FP_CUT
    assert list(L.refit_l_segment(np.array([C.ms(2027, 1, 3), C.ms(2027, 1, 4), C.ms(2027, 6, 23), C.ms(2027, 6, 24)]))) == ["", "HO", "HO", ""]


def test_power_helpers():
    assert C.power_band(0.0, 0.02) > 0.99
    assert C.power_band(-0.3, 0.02) < 0.01
    assert C.power_one_sided(0.1, 0.02) > 0.99


def test_later_reads_refuse_early_and_guard():
    with pytest.raises(SystemExit):
        L.refit_l(now_ms=C.ms(2027, 6, 30))
    with pytest.raises(SystemExit):
        L.dbt_l(now_ms=C.ms(2027, 7, 7))
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
