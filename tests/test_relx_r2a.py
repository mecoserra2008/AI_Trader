"""Unit tests for the RELX-R2a helpers (relx_r2a_stats, relx_r2a_data pure functions)."""

import numpy as np

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S


def _ar1(n, phi, rng):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_lns_acf_and_pacf_on_ar1():
    rng = np.random.default_rng(0)
    x = _ar1(20_000, 0.3, rng)
    rho, t, n = S.lns_acf(x, 5)
    assert abs(rho[0] - 0.3) < 0.03 and t[0] > 10
    pac = S.pacf_dl(rho)
    assert abs(pac[0] - rho[0]) < 1e-12 and abs(pac[1]) < 0.03


def test_lns_acf_nan_pairs_and_vr_iid():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(10_000)
    x[::7] = np.nan
    rho, t, n = S.lns_acf(x, 2)
    assert abs(rho[0]) < 0.05 and n[0] < 10_000
    vr, z = S.vr_lomac(rng.standard_normal(20_000), 4)
    assert abs(vr - 1) < 0.05 and abs(z) < 3


def test_re_meta_and_batch():
    est = np.array([0.1, 0.1, 0.1])
    se = np.array([0.05, 0.05, 0.05])
    m = S.re_meta(est, se)
    assert abs(m["mu"] - 0.1) < 1e-12 and m["tau2"] == 0
    zb = S.re_z_batch(est[None, :], se)
    assert abs(zb[0] - m["z"]) < 1e-9


def test_holm_by():
    p = np.array([0.01, 0.04, 0.03])
    h = S.holm(p)
    assert np.allclose(h, [0.03, 0.06, 0.06])
    assert np.all(S.by_adjust(p) >= p)
    assert np.allclose(S.holm_m([0.01], 6), [0.06])


def test_panel_ols_matches_ols():
    rng = np.random.default_rng(2)
    n = 3000
    X = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = X @ np.array([0.5, 2.0]) + rng.standard_normal(n)
    ols = S.PanelOLS2W(2, 100)
    ols.add(X, y)
    b = ols.solve()
    ols.add2(X, y, rng.integers(0, 100, n), rng.integers(0, 30, n))
    r = ols.result()
    assert np.allclose(b, np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.all(r["se"] > 0)


def test_dm_hln_direction():
    rng = np.random.default_rng(3)
    d = 0.2 + rng.standard_normal(500)
    assert S.dm_hln(d, 1)["p"] < 0.01
    assert S.dm_hln(-d, 1)["p"] > 0.99


def test_onatski_tucker_jt():
    rng = np.random.default_rng(4)
    T, N = 2000, 40
    F = rng.standard_normal((T, 3)) * np.array([3, 2, 1.5])
    L = rng.standard_normal((N, 3))
    X = F @ L.T + rng.standard_normal((T, N))
    eig = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    assert S.onatski(eig, 8) == 3
    a = rng.standard_normal(10)
    assert abs(S.tucker(a, -a) - 1) < 1e-12
    z, p = S.jonckheere([np.arange(10), np.arange(10) + 5, np.arange(10) + 10])
    assert p < 0.001


def test_data_helpers():
    ts = np.array([0, 60, 120, 240]) * 1000
    r = R.log_ret(ts, np.array([1.0, 2.0, 4.0, 8.0]), 60_000)
    assert np.isnan(r[0]) and abs(r[1] - np.log(2)) < 1e-12 and np.isnan(r[3])
    rng = np.random.default_rng(5)
    x = rng.standard_normal(500) * 0.01
    s = R.ewma_sig(x)
    assert np.isnan(s[0]) and np.all(np.isfinite(s[40:])) and 0.005 < s[-1] < 0.02
    rk = R.trailing_rank(np.arange(20.0), 5, 3)
    assert rk[10] == 1.0 and np.isnan(rk[0])
    assert R.asof(np.array([10, 20]), np.array([1.0, 2.0]), np.array([5, 10, 25]))[1] == 1.0


def test_kalman_constant_beta():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(3000)
    y = 1.5 * x + 0.5 * rng.standard_normal(3000)
    g = S.kalman_beta_grid(y, x, np.array([1e-8, 1e-2]), np.array([0.25, 0.25]))
    assert g["ll"][0] > g["ll"][1]
    assert abs(float(g["pred_b"][-1, 0]) - 1.5) < 0.05


def test_cross_quantilogram_and_boot():
    rng = np.random.default_rng(7)
    b = rng.standard_normal(5000)
    a = np.r_[0.0, b[:-1]] + 0.5 * rng.standard_normal(5000)
    rho = S.cross_quantilogram(a, b, np.quantile(a, 0.05), np.quantile(b, 0.05), 0.05, 1)
    assert rho > 0.2
    idx = S.stationary_boot_idx_fast(1000, 24, rng)
    assert idx.min() >= 0 and idx.max() < 1000


def test_module_helpers():
    from ai_trader.research import relx_r2a_brk as B
    from ai_trader.research import relx_r2a_oi as O
    from ai_trader.research import relx_r2a_spread as SP

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    fs = O.roll_sum(a, 2)
    assert fs[0] == 5.0 and np.isnan(fs[-1])
    mx = B.roll_max(np.array([1.0, 3.0, 2.0, 5.0, 4.0]), 2)
    assert np.isnan(mx[1]) and mx[2] == 3.0 and mx[4] == 5.0
    rng = np.random.default_rng(8)
    s = _ar1(5000, 0.9, rng)
    b, hl = SP.ar1_hl(s)
    assert abs(b + 0.1) < 0.03 and 4 < hl < 10
    assert SP.ar1_hl(np.cumsum(rng.standard_normal(5000)))[1] > 50
    h = np.cumsum(rng.standard_normal(300)) + 100
    ad, atr = B.adx(h + 1, h - 1, h, 14)
    assert np.isfinite(ad[-1]) and 0 <= ad[-1] <= 100 and atr[-1] > 0
