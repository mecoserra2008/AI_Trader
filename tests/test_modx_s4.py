"""MODX stage 4 (geometry x reflexivity) building blocks on synthetic data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.modx import s4_analyse as A
from ai_trader.research.modx import s4_events as E
from ai_trader.research.modx import s4_flow as F


def _msar_path(T=6000, seed=3):
    rng = np.random.default_rng(seed)
    A_ = np.array([[0.99, 0.01], [0.02, 0.98]])
    S = np.zeros(T, int)
    for t in range(1, T):
        S[t] = rng.choice(2, p=A_[S[t - 1]])
    phi = np.array([0.0, 0.7])
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = phi[S[t]] * y[t - 1] + rng.standard_t(6) * 0.5
    return y, S


def test_msar_t_recovers_switching_persistence():
    y, S = _msar_path()
    m = F.MSAR(2, "t", n_starts=3, seed=1).fit(y)
    assert abs(m.phi[0] - 0.0) < 0.1 and abs(m.phi[1] - 0.7) < 0.1
    filt, mix = m.run(y)
    assert np.mean((filt[:, 1] > 0.5) == (S == 1)) > 0.8
    # predictive at t uses only y_<t: changing the future leaves earlier filtered states unchanged
    y2 = y.copy()
    y2[4000:] += 5
    f2, _ = m.run(y2)
    assert np.allclose(f2[:4000], filt[:4000])


def test_constant_ar_is_k1_msar():
    y, _ = _msar_path(3000)
    m = F.MSAR(1, "g").fit(y)
    ols = np.polyfit(y[:-1], y[1:], 1)[0]
    assert abs(m.phi[0] - ols) < 0.02


def test_kim_ar_equals_kalman_when_regimes_identical():
    rng = np.random.default_rng(0)
    T = 400
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = 0.6 * f[t - 1] + rng.normal() * 0.5
    y = f + rng.normal(size=T) * 0.7
    th = np.array([[0.0, np.arctanh(0.6 / 0.99), np.arctanh(0.6 / 0.99), math.log(0.49), math.log(0.25), math.log(0.25), 2.0, 2.0]])
    ll_kim = F.kim_ar_filter(th, y)[0]
    # scalar Kalman filter of the same AR(1) + noise model
    a, P, ll = 0.0, 0.25 / (1 - 0.36), 0.0
    for t in range(T):
        ap, Pp = 0.6 * a, 0.36 * P + 0.25
        Fv = Pp + 0.49
        v = y[t] - ap
        ll += -0.5 * (math.log(2 * math.pi) + math.log(Fv) + v * v / Fv)
        K = Pp / Fv
        a, P = ap + K * v, Pp * (1 - K)
    assert abs(ll_kim - ll) < 1e-6


def test_tvar_tracks_a_coefficient_break():
    rng = np.random.default_rng(5)
    T = 6000
    phi = np.where(np.arange(T) < 3000, 0.0, 0.6)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = phi[t] * y[t - 1] + rng.normal()
    m = F.TVAR("fixed", 1e-4).fit(y)
    ph, _ = m.run(y)
    assert np.mean(ph[500:2900]) < 0.2 and np.mean(ph[3500:]) > 0.4


def test_deseason_uses_training_only():
    bar = np.arange(0, 3000 * F.BAR_MS, F.BAR_MS, dtype=np.int64)
    h = F.how(bar)
    x = np.sin(h / 168 * 2 * np.pi) + np.random.default_rng(1).normal(0, 0.1, len(bar))
    tr = np.arange(2000)
    xt, _ = F.deseason(x, h, tr)
    x2 = x.copy()
    x2[2000:] += 10
    xt2, _ = F.deseason(x2, h, tr)
    assert np.allclose(xt[:2000], xt2[:2000]) and abs(np.nanmean(xt[:2000])) < 0.05


def test_resolve_grid_orders_hold_and_break():
    # resistance at log 0.0 (w = 0), s = 0.01; path: touch at minute 5, then down 0.006 (hold for k = 0.5), then up 0.03
    N = 3000
    lh = np.full(N, -0.02)
    ll = np.full(N, -0.03)
    lh[5], ll[5] = 0.0005, -0.001
    for i in range(6, 20):
        lh[i], ll[i] = -0.002, -0.0065          # 0.65 s back: hold at k = 0.5 only
    for i in range(20, 40):
        lh[i], ll[i] = 0.035, 0.03              # 3.5 s beyond: break for every m
    lh[40:], ll[40:] = 0.036, 0.034
    r = E.resolve_grid(0, lh, ll, np.array([0]), np.array([1]), np.array([0.0]), np.array([0.0]), np.array([0.01]))
    assert r["tmin"][0] == 5
    assert r["code_0.5_1.0"][0] == E.HOLD and r["code_1.0_1.0"][0] == E.BREAK and r["code_2.0_0.5"][0] == E.BREAK
    assert abs(r["c4"][0] - 3.6) < 1e-6


def test_contrast_matches_cell_means():
    rng = np.random.default_rng(2)
    n = 5000
    cell = rng.integers(0, 4, n)
    e = rng.normal(0, 1, n) + np.where(cell == 0, -0.2, 0.0)
    day = rng.integers(0, 400, n)
    r = A.contrast(e, cell, day, 4, A.PRIMARY_C)
    assert abs(r["est"] - (e[cell == 0].mean() - e[cell == 3].mean())) < 1e-12
    assert r["p_lt0"] < 0.01


def test_logit_offset_matches_glm():
    import statsmodels.api as sm

    rng = np.random.default_rng(4)
    n = 4000
    X = np.c_[np.ones(n), rng.normal(size=(n, 2))]
    off = rng.normal(0, 0.5, n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ [0.2, -0.5, 0.3] + off)))).astype(float)
    b = A.fit_logit_offset(X, y, off, C=1e8)
    g = sm.GLM(y, X, family=sm.families.Binomial(), offset=off).fit().params
    assert np.allclose(b, g, atol=2e-3)


def test_ordered_logit_recovers():
    rng = np.random.default_rng(6)
    n = 20000
    X = rng.normal(size=(n, 2))
    eta = X @ [0.8, -0.4]
    u = rng.logistic(size=n)
    yo = np.digitize(eta + u, [-0.5, 1.0])
    par = A.fit_ordered(X, yo)
    assert np.allclose(par[:2], [0.8, -0.4], atol=0.05)
    assert abs(par[2] - (-0.5)) < 0.05 and abs(par[2] + math.exp(par[3]) - 1.0) < 0.05
    P = A.predict_ordered(X, par)
    assert np.allclose(P.sum(1), 1.0)


def test_fold_mapping():
    t = np.array([E._ms(2021, 6), E._ms(2022, 6), E._ms(2025, 12), E._ms(2026, 6), E._ms(2026, 7)])
    assert list(E.fold_of(t)) == ["wf0", "wf0", "wf3", "wf4", "holdout"]


@pytest.mark.parametrize("bad", ["SPY", "SPYUSDT"])
def test_universe_excludes_spy(bad):
    assert bad not in E.D.CRYPTO


def test_logit_cluster_matches_statsmodels_cluster():
    import statsmodels.api as sm

    rng = np.random.default_rng(8)
    n = 3000
    X = np.c_[np.ones(n), rng.normal(size=(n, 2))]
    off = rng.normal(0, 0.3, n)
    g = rng.integers(0, 150, n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ [0.1, 0.4, -0.2] + off)))).astype(float)
    b, se = A.logit_cluster(X, y, off, g)
    r = sm.GLM(y, X, family=sm.families.Binomial(), offset=off).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert np.allclose(b, r.params, atol=1e-6) and np.allclose(se, r.bse, rtol=1e-3)
