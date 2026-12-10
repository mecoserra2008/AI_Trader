"""SPREADSB: lagged rolling PCA has no look-ahead, the VIF filter drops only collinear factors, the model forecasts and the
Markov-switching filter are causal, Bai-Ng picks the true factor count on a clean panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.spreadsb import factors as FX
from ai_trader.research.spreadsb import models as MD


def _panel(n=6000, m=5, k=2, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((n, k))
    L = rng.standard_normal((k, m))
    R = 0.001 * (f @ (L + np.sign(L)) + noise * rng.standard_normal((n, m)))
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    return R, idx


def test_rolling_pca_no_lookahead():
    R, idx = _panel()
    names = [f"s{i}" for i in range(R.shape[1])]
    base = FX.rolling_pca(R, idx, names, W=500)
    t0 = 3000
    R2 = R.copy()
    R2[t0:] = R2[t0:] * 5 + 0.01  # change everything from t0 on
    pert = FX.rolling_pca(R2, idx, names, W=500)
    ok = np.isfinite(base.raw[:t0])
    assert np.allclose(base.raw[:t0][ok], pert.raw[:t0][ok])
    # the regressor of bar t0 is the raw score of t0 - 1: unchanged too
    okl = np.isfinite(base.lagged[: t0 + 1])
    assert np.allclose(base.lagged[: t0 + 1][okl], pert.lagged[: t0 + 1][okl])
    # and it is exactly the previous bar's raw score
    assert np.allclose(np.nan_to_num(base.lagged[1:]), np.nan_to_num(base.raw[:-1]))


def test_refit_uses_only_past_bars():
    R, idx = _panel()
    names = [f"s{i}" for i in range(R.shape[1])]
    base = FX.rolling_pca(R, idx, names, W=500)
    b = base.refits[3]["bar"]
    R2 = R.copy()
    R2[b] += 0.05  # the refit bar itself must not enter its own loadings
    pert = FX.rolling_pca(R2, idx, names, W=500)
    assert np.allclose(np.array(base.refits[3]["loadings"]), np.array(pert.refits[3]["loadings"]))


def test_alignment_sign_and_order():
    rng = np.random.default_rng(1)
    Lp = np.linalg.qr(rng.standard_normal((4, 3)))[0].T  # 3 x 4 orthonormal rows
    L = np.vstack([-Lp[2], Lp[0], -Lp[1]])
    al = FX.align(L, list("abcd"), Lp, list("abcd"))
    assert np.allclose(al, Lp)


def test_vif_filter_drops_collinear_factor_only():
    rng = np.random.default_rng(2)
    n = 4000
    core = rng.standard_normal((n, 3))
    f_ok = rng.standard_normal(n)
    f_bad = core[:, 0] * 0.98 + 0.05 * rng.standard_normal(n)  # collinear with a core column
    X = np.column_stack([core, f_ok, f_bad])
    keep, log = FX.vif_filter(X, droppable=[3, 4])
    assert 4 not in keep and 3 in keep and all(c in keep for c in (0, 1, 2))
    assert max(log["vif_after"]) < 5
    v = FX.vif(rng.standard_normal((n, 4)))
    assert np.all(np.abs(v - 1) < 0.05)


def test_vif_never_drops_core():
    rng = np.random.default_rng(3)
    n = 2000
    a = rng.standard_normal(n)
    X = np.column_stack([a, a + 0.01 * rng.standard_normal(n), rng.standard_normal(n)])
    keep, log = FX.vif_filter(X, droppable=[2])
    assert keep == [0, 1, 2] and log["max_vif_core"] > 5


def test_bai_ng_recovers_k():
    R, _ = _panel(n=3000, m=40, k=2, seed=4, noise=0.3)  # IC_p2 needs a clear eigen-gap; small-N over-selection is reported
    k, ics = FX.bai_ng_k(R)
    assert k == 2


def _legs(n=3000, seed=5):
    rng = np.random.default_rng(seed)
    uB = np.cumsum(0.001 * rng.standard_normal(n))
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = 0.9 * z[t - 1] + 0.0005 * rng.standard_normal()
    uA = uB + z
    pa, pb = np.exp(uA), np.exp(uB)
    one = np.ones(n)
    return E.Legs(uA, uB, np.r_[np.nan, np.diff(uA)], np.r_[np.nan, np.diff(uB)], one, one.copy(), pa, pb)


def test_forecasts_are_causal():
    L = _legs()
    n = len(L.uA)
    live = np.ones(n, bool)
    train = np.zeros(n, bool)
    train[:2000] = True
    F = np.random.default_rng(6).standard_normal((n, 2)) * 1e-3
    Flag = np.vstack([np.full((1, 2), np.nan), F[:-1]])
    m = MD.fit_linear(L, live, train, 1.0, F=Flag)
    f1 = MD.forecast_linear(m, L, [12], F)[12]
    t0 = 2500
    L2 = _legs()
    L2.uA[t0:] += 0.05
    L2.duA[t0:] = np.r_[np.nan, np.diff(L2.uA)][t0:]
    F2 = F.copy()
    F2[t0:] += 1.0
    f2 = MD.forecast_linear(m, L2, [12], F2)[12]
    assert np.allclose(f1[0][:t0], f2[0][:t0], equal_nan=True)
    tv = MD.fit_linear(L, live, train, 1.0, gamma=0.0005)
    a1 = MD.forecast_iter(tv, L, [12])[12][0]
    a2 = MD.forecast_iter(tv, L2, [12])[12][0]
    assert np.allclose(a1[:t0], a2[:t0], equal_nan=True)


def test_ms_filter_is_causal():
    L = _legs(n=2500)
    n = len(L.uA)
    live = np.ones(n, bool)
    train = np.zeros(n, bool)
    train[:1500] = True
    m = MD.fit_ms(L, live, train, 1.0, 1, iters=5)
    f1, _ = MD.ms_filter_all(m, L, live)
    L2 = _legs(n=2500)
    L2.uA[2000:] += 0.03
    L2.duA[2000:] = np.r_[np.nan, np.diff(L2.uA)][2000:]
    f2, _ = MD.ms_filter_all(m, L2, live)
    assert np.allclose(f1[:2000], f2[:2000])


def test_linear_forecast_matches_ecmdtw():
    L = _legs()
    n = len(L.uA)
    live = np.ones(n, bool)
    train = np.zeros(n, bool)
    train[:2000] = True
    m = MD.fit_linear(L, live, train, 1.0)
    ref = E.fit_vecm(L, live, train, 1.0)
    assert m.p == ref.p
    fa = MD.forecast_linear(m, L, [24])[24][0]
    ra = E.forecast(ref, L, E.zseries(L, 1.0, ref.mu), [24])[24][0]
    assert np.allclose(fa, ra, equal_nan=True, atol=1e-12)
