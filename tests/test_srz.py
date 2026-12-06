"""SRZ: zone builder (point in time), clustering, prior tests, 1m hold / break resolution, the distance-only reference and the
clustered logistic (research/hypotheses_pending/SRZ.yaml)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.srz import zones as Z
from ai_trader.research.srz import outcomes as O
from ai_trader.research.srz import fit as F

HOUR = 3_600_000_000


def _walk(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.003, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.003, n)))
    v = rng.uniform(1, 10, n)
    return o, h, lo, c, v


def test_cluster_gap_width_and_sides():
    c0, s = 0.0, 0.01
    lv = [Z.Level(0.002, 0.002, "sw1h", 1), Z.Level(0.004, 0.004, "pdh", 2), Z.Level(0.0065, 0.0065, "rnd_minor", None),  # chain
          Z.Level(0.02, 0.02, "poc24", 3),  # gap 1.35 sig -> new zone
          Z.Level(-0.003, -0.003, "dopen", 4), Z.Level(-0.0045, -0.0045, "val24", 5)]
    zs = Z.cluster(lv, c0, s)
    up, dn = zs[1], zs[-1]
    assert len(up) == 2 and len(dn) == 1
    assert up[0].confluence == 3 and math.isclose(up[0].near, 0.002) and math.isclose(up[0].far, 0.0065)
    assert math.isclose(dn[0].near, -0.003) and math.isclose(dn[0].far, -0.0045) and dn[0].confluence == 2
    # width cap: a long chain of 0.2-sigma steps stops at 1 sigma
    chain = [Z.Level(0.001 + 0.002 * i, 0.001 + 0.002 * i, "sw1h", 0) for i in range(10)]
    zc = Z.cluster(chain, 0.0, 0.01)[1]
    assert all((z.hi - z.lo) <= 0.01 + 1e-12 for z in zc) and len(zc) >= 2
    f = Z.zone_features(up[0], 10, c0, s, np.full(11, np.nan), np.full(11, np.nan))
    assert f["conf"] == 3 and f["groups"] == (1 << 0) | (1 << 1) | (1 << 5) and f["age_h"] == 9.0


def test_prior_tests_counts_episodes():
    H = np.array([1, 2, 5, 5, 2, 5, 1, 5.0])
    L = H - 0.5
    assert Z.prior_tests(H, L, 7, 4.8, 5.2, 8) == 3
    assert Z.prior_tests(H, L, 7, 4.8, 5.2, 2) == 1  # only hours 6..7


def test_round_levels_match_geometry():
    from ai_trader.desk.geometry import round_levels

    for p in (93_456.7, 0.5123, 2.0, 3_210.0):
        g = round_levels(p)
        mine = Z.round_levels(p)
        want = {(f"rnd_{k}", v[x]) for k, v in g.items() for x in ("below", "above")}
        assert {(k, round(v, 8)) for k, v in mine} == {(k, round(v, 8)) for k, v in want}


@pytest.mark.parametrize("legs", [False, True])
def test_iterate_is_point_in_time(legs):
    o, h, lo, c, v = _walk(900, 1)
    t0 = 1_700_000_000 // 3600 * HOUR
    gs = [300, 500, 777]
    a = {g: lv for g, lv in Z.iterate(t0, o, h, lo, c, v, gs, legs=legs)}
    # scramble everything after each g: the levels at g must not change
    for g in gs:
        o2, h2, lo2, c2, v2 = (x.copy() for x in (o, h, lo, c, v))
        rng = np.random.default_rng(g)
        sl = slice(g + 1, None)
        c2[sl] *= np.exp(rng.normal(0, 0.05, len(c2[sl])))
        h2[sl], lo2[sl] = c2[sl] * 1.05, c2[sl] * 0.95
        o2[sl] = c2[sl]
        v2[sl] = 1e6
        b = dict(Z.iterate(t0, o2, h2, lo2, c2, v2, [g], legs=legs))
        key = lambda L: sorted((x.kind, round(x.lo, 12), round(x.hi, 12), x.known_g) for x in L)  # noqa: E731
        assert key(a[g]) == key(b[g])


def test_swings_unswept_until_traded_through():
    n = 60
    h = np.full(n, 100.0)
    h[20] = 110.0  # a clear 1h swing high
    lo = h - 1
    o = c = h - 0.5
    v = np.ones(n)
    t0 = 1_700_000_000 // 3600 * HOUR
    got = dict(Z.iterate(t0, o, h, lo, c, v, [22, 23, 40], legs=False))
    has = {g: any(x.kind == "sw1h" and math.isclose(x.lo, math.log(110.0)) for x in lv) for g, lv in got.items()}
    assert has == {22: False, 23: True, 40: True}  # known when bar i + 3 closes
    h2 = h.copy()
    h2[30] = 111.0
    got2 = dict(Z.iterate(t0, o, h2, lo, c, v, [40], legs=False))
    assert not any(x.kind == "sw1h" and math.isclose(x.lo, math.log(110.0)) for x in got2[40])


def test_resolve_hold_break_censor():
    n = 200
    t0 = 0
    base = np.log(100.0)
    lh = np.full(n, base)
    ll = np.full(n, base - 0.001)
    s = 0.01
    near, far = base + 0.005, base + 0.006  # resistance zone 0.5..0.6 sigma above
    # event A (hour 0): touch at minute 3, then back down 1 sigma below near at minute 10 -> HOLD
    lh[3] = near + 0.0001
    ll[10] = near - s - 0.0001
    # event B (hour 1 = minute 60): touch at 62, break at 70
    lh[62] = near
    lh[70] = far + s + 0.0001
    # event C (hour 2 = minute 120): touch and hold hit inside the touch minute -> censored
    lh[121] = near + 0.0002
    ll[121] = near - s - 0.001
    ev_hours = np.array([0, 60, 120]) * 60_000_000
    r = O.resolve(t0, lh, ll, ev_hours, np.array([1, 1, 1]), np.full(3, near), np.full(3, far), np.full(3, s))
    assert r["code"].tolist() == [O.HOLD, O.BREAK, O.CENS_TOUCHMIN]
    assert r["tmin"].tolist() == [3, 2, 1]
    # support side mirrors: price touches from above, then breaks below
    lh2, ll2 = np.full(n, base + 0.001), np.full(n, base)
    nr, fr = base - 0.005, base - 0.006
    ll2[5] = nr
    ll2[9] = fr - s - 0.0001
    r2 = O.resolve(0, lh2, ll2, np.array([0]), np.array([-1]), np.array([nr]), np.array([fr]), np.array([s]))
    assert r2["code"].tolist() == [O.BREAK]


def test_rcs_linear_tails():
    k = F.DIST_KNOTS
    x = np.linspace(k[-1] + 0.1, k[-1] + 2, 20)
    B = F.rcs(x, k)
    second = np.diff(B, 2, axis=0)
    assert np.allclose(second, 0, atol=1e-10)


def test_p_base_matches_glm_on_grid():
    rng = np.random.default_rng(0)
    n = 50
    Pg = rng.uniform(0.05, 0.9, (n, 30)).astype(np.float32)
    Pg = -np.sort(-Pg.reshape(n, 3, 5, 2), axis=2).reshape(n, 30)  # monotone in k
    nu, cc = np.full((n, 3), 3.7), np.full((n, 3), 0.75)
    idx = np.arange(n)
    for hi, h in enumerate((1, 4, 24)):
        for ki, k in enumerate(F.KGRID):
            for si, side in enumerate((1, -1)):
                p = F.p_base(Pg, nu, cc, idx, np.full(n, side), h, np.full(n, k))
                assert np.allclose(p, Pg[:, hi * 10 + ki * 2 + si], atol=1e-5)
    p_mid = F.p_base(Pg, nu, cc, idx, np.ones(n), 4, np.full(n, 1.25))
    lo_, hi_ = Pg[:, 10 + 2 * 2], Pg[:, 10 + 1 * 2]
    assert np.all((p_mid <= hi_ + 0.03) & (p_mid >= lo_ - 0.03))  # AT shape between grid points (near-linear in logit)


def test_logit_cluster_recovers_coefficients():
    rng = np.random.default_rng(3)
    n = 20_000
    X = rng.normal(size=(n, 2))
    off = rng.normal(0, 0.3, n)
    eta = 0.2 + 0.5 * X[:, 0] - 0.3 * X[:, 1] + off
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    r = F.logit_cluster(X, y, off, np.arange(n) // 20, ["a", "b"])
    assert abs(r["coef"]["a"] - 0.5) < 0.06 and abs(r["coef"]["b"] + 0.3) < 0.06 and abs(r["coef"]["const"] - 0.2) < 0.06
    assert r["clusters"] == n // 20


def test_tost_weekend_logic():
    fit = {"coef": {"conf": 0.1, "first": 0.1, "vol_high": -0.1, "speed": -0.1, "weekend": 0.01},
           "se": {"conf": 0.05, "first": 0.05, "vol_high": 0.05, "speed": 0.05, "weekend": 0.05},
           "z": {"conf": 2.0, "first": 2.0, "vol_high": -2.0, "speed": -2.0, "weekend": 0.2}}
    t = F.hold_tests(fit)
    assert t["H-SRZ-8"]["p"] < 0.001 and t["H-SRZ-4"]["p"] < 0.05 and t["H-SRZ-6"]["p"] < 0.05
    fit["coef"]["weekend"] = 0.5
    assert F.hold_tests(fit)["H-SRZ-8"]["p"] > 0.5 and F.hold_tests(fit)["H-SRZ-8"]["p_contra"] < 0.001
