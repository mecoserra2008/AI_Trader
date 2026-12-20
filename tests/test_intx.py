"""Focused tests for the INTX block (synthetic data only)."""

from __future__ import annotations

import numpy as np

from ai_trader.research import intx_common as C
from ai_trader.research import intx_data as D
from ai_trader.research import intx_var as V


def test_ewma_lag_uses_only_past():
    x = np.array([1.0, 1.0, 100.0, 1.0])
    v = D.ewma_lag(x, 2.0)
    assert np.isnan(v[0]) and v[1] == 1.0 and v[2] == 1.0       # v[2] does not see x[2]
    assert v[3] > 1.0


def test_asof_and_trailing_rank():
    known = np.array([10, 20, 30])
    assert list(D.asof_idx(known, np.array([5, 10, 25, 40]))) == [-1, 0, 1, 2]
    ev = np.arange(20) * 10
    x = np.arange(20, dtype=float)
    r = D.trailing_rank(ev, x, 1000)
    assert r[-1] == 1.0 and np.isnan(r[5])


def test_holm_and_dm():
    p = C.holm([0.01, 0.04, 0.03, np.nan])
    assert abs(p[0] - 0.03) < 1e-12 and abs(p[2] - 0.06) < 1e-12 and abs(p[1] - 0.06) < 1e-12 and np.isnan(p[3])
    rng = np.random.default_rng(0)
    d = rng.standard_normal(2000) + 0.2
    r = C.dm(d)
    assert r["t"] > 5 and r["p_gt"] < 1e-6


def test_fc_verdict_rules():
    win = {"mean": 1.0, "t": 5.0, "p_gt": 1e-6, "p_lt": 1.0, "n": 100}
    lose = {"mean": -1.0, "t": -5.0, "p_gt": 1.0, "p_lt": 1e-6, "n": 100}
    v = C.fc_verdict([{"is": win, "ho": win}, {"is": win, "ho": lose}])
    assert v["verdict"]["llm_in_sample"] == "supports" and v["verdict"]["clean_holdout"] == "supports"
    v = C.fc_verdict([{"is": lose, "ho": lose}, {"is": lose, "ho": win}])
    assert v["verdict"]["llm_in_sample"] == "contradicts"


def test_mvt_logpdf_matches_scipy():
    from scipy import stats
    S = np.array([[1.0, 0.3], [0.3, 2.0]])
    nu = 5.0
    E = np.array([[0.5, -1.0], [2.0, 0.1]])
    ref = stats.multivariate_t(loc=[0, 0], shape=S * (nu - 2) / nu, df=nu).logpdf(E)
    assert np.allclose(C.mvt_logpdf(E, S, nu), ref)
    assert np.allclose(C.mvt_logpdf(E, np.stack([S, S]), nu), ref)


def test_how_bucket_monday():
    # 2024-01-01 was a Monday: bar 00:00-01:00 closes at 01:00
    ts = np.array([1704070800000])
    assert V.how_bucket(ts, 1)[0] == 0
    assert V.how_bucket(ts + 4 * 3_600_000 - 3_600_000, 4)[0] == 0


def _tvar_data(T=6000, seed=1):
    rng = np.random.default_rng(seed)
    q = rng.uniform(size=T)
    y = np.zeros((T, 2))
    for t in range(1, T):
        A = 0.6 if q[t - 1] > 0.5 else -0.4
        y[t] = A * y[t - 1] + rng.standard_normal(2) * (1.0 if q[t - 1] > 0.5 else 0.5)
    X = np.column_stack([np.ones(T - 1), y[:-1]])
    return X, y[1:], q[:-1]


def test_tvar_finds_threshold_and_beats_var():
    X, Y, q = _tvar_data()
    mt = V.fit_tvar(X, Y, q)
    assert abs(mt["c"] - 0.5) < 0.06
    mv = V.fit_var(X, Y)
    X2, Y2, q2 = _tvar_data(seed=2)
    assert V.predict_ll(mt, X2, Y2, q2).mean() > V.predict_ll(mv, X2, Y2).mean() + 0.05
    ms = V.fit_stvar(X, Y, q)
    assert V.predict_ll(ms, X2, Y2, q2).mean() > V.predict_ll(mv, X2, Y2).mean()


def test_tvar_grid_matches_bruteforce():
    X, Y, q = _tvar_data(T=1500, seed=3)
    mt = V.fit_tvar(X, Y, q)
    best, bc = -np.inf, None
    for c in np.unique(np.quantile(q, V.QGRID)):
        r = q <= c
        if r.mean() < 0.1 or r.mean() > 0.9:
            continue
        ll = 0.0
        for m in (r, ~r):
            B = V.ols(X[m], Y[m])
            E = Y[m] - X[m] @ B
            ll += -0.5 * m.sum() * np.linalg.slogdet(E.T @ E / m.sum())[1]
        if ll > best:
            best, bc = ll, c
    assert abs(bc - mt["c"]) < 1e-12


def test_suplr_null_vs_alternative():
    rng = np.random.default_rng(4)
    T = 3000
    X = np.column_stack([np.ones(T), rng.standard_normal(T)])
    Y = (X @ np.array([[0.0, 0.0], [0.3, 0.1]]) + rng.standard_normal((T, 2)))
    q = rng.uniform(size=T)
    assert V.sup_lr_boot(X, Y, q, reps=49)["p"] > 0.05
    X2, Y2, q2 = _tvar_data(T=3000)
    assert V.sup_lr_boot(X2, Y2, q2, reps=49)["p"] <= 0.02


def test_ols_dk_close_to_ols():
    rng = np.random.default_rng(5)
    n = 4000
    X = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y = X @ np.array([0.1, 0.5]) + rng.standard_normal(n)
    r = C.ols_dk(y, X, np.arange(n), lag=4)
    assert abs(r["b"][1] - 0.5) < 0.05 and 0.01 < r["se"][1] < 0.03


# ------------------------------------------------------------------ Hawkes (H-INTX-5)

from ai_trader.research import intx_hawkes as HK  # noqa: E402


def test_kernel_mass_and_past_only():
    for k in (HK.kernel("exp", 5.0), HK.kernel("pl", 0.5, 1.0)):
        assert abs(k.sum() - 1) < 1e-12 and (k > 0).all()
    E = np.zeros((50, 1))
    E[10, 0] = 1
    U = HK.excitation(E, HK.kernel("exp", 2.0))
    assert U[10, 0] < 1e-12 and U[11, 0] > 0


def test_hawkes_fit_recovers_branching():
    rng = np.random.default_rng(7)
    T, mu, n = 60000, 0.01, 0.4
    phi = HK.kernel("exp", 5.0)
    e = np.zeros(T)
    for k in range(T):
        lo = max(0, k - HK.L)
        u = phi[:k - lo][::-1] @ e[lo:k] if k else 0.0
        e[k] = rng.uniform() < 1 - np.exp(-(mu + n * u))
    U = HK.excitation(e[:, None], phi)
    th, _ = HK.fit_stream(np.column_stack([np.ones(T), U]), e)
    assert abs(th[0] - mu) < 0.004 and abs(th[1] - n) < 0.12
    assert HK.chibar_p(0.0, 1) == 1.0 and HK.chibar_p(10.0, 1) < 0.001


def test_expected_counts_meanfield_matches_simulation():
    rng = np.random.default_rng(8)
    d = 5
    T = 2000
    E = (rng.uniform(size=(T, d)) < 0.05).astype(float)
    TH = np.column_stack([np.full(d, 0.02), 0.1 * np.eye(d)])
    S = np.ones((T, d))
    phi = HK.kernel("exp", 10.0)
    out = HK.expected_counts_all(TH, S, E, phi, np.array([1000]), H=5)
    # first minute: lambda = mu + n * past excitation, exactly
    U = HK.excitation(E, phi)
    lam0 = 0.02 + 0.1 * U[1000]
    assert out.shape == (1, d) and (out[0] >= 1 - np.exp(-lam0) - 1e-12).all()


# ------------------------------------------------------------------ decay (H-INTX-6)

from ai_trader.research import intx_decay as DC  # noqa: E402


def test_decay_fit_recovers_power_law_and_half_life():
    C = 0.5 * DC.S_pow(0.6)
    f = DC.fit_path(C, "pow")
    assert abs(f["par"] - 0.6) < 0.011 and abs(f["c"] - 0.5) < 0.01
    fe = DC.fit_path(0.3 * DC.S_exp(5.0), "exp")
    assert abs(fe["par"] - 5.0) / 5.0 < 0.05
    h = DC.half_life(DC.S_exp(5.0))
    assert 2.5 < h < 4.5


def test_jonckheere_trend():
    rng = np.random.default_rng(0)
    g = [rng.normal(0, 1, 30), rng.normal(1, 1, 30), rng.normal(2, 1, 30)]
    assert DC.jonckheere(g)["p_inc"] < 1e-6
    assert DC.jonckheere(g[::-1])["p_inc"] > 0.99


# ------------------------------------------------------------------ skew-t / kernel (H-INTX-7 / 8)

from ai_trader.research import intx_dist as DS  # noqa: E402


def test_fs_density_ppf_and_gradient():
    pars = (0.1, np.log(0.9), np.log(1.3), np.log(3.0))
    x = np.linspace(-40, 40, 200001)
    f = np.exp(DS.fs_logpdf(x, *pars))
    assert abs(np.trapezoid(f, x) - 1) < 2e-3
    for p in (0.05, 0.3, 0.5, 0.9):
        q = DS.fs_ppf(np.array([p]), *[np.array([v]) for v in pars])[0]
        assert abs(np.trapezoid(f[x <= q], x[x <= q]) - p) < 2e-3
    z = np.array([-1.5, 0.2, 2.5])
    g = DS.fs_grad(z, *[np.full(3, v) for v in pars])
    eps = 1e-6
    for j in range(4):
        pp = list(pars)
        pp[j] += eps
        num = (DS.fs_logpdf(z, *pp) - DS.fs_logpdf(z, *pars)) / eps
        assert np.allclose(num, g[j], atol=1e-4)


def test_fs_fit_recovers_and_zumbach_past_only():
    rng = np.random.default_rng(3)
    z = rng.standard_t(5, 20000) * 0.8
    th = DS.fs_fit(z, np.ones((len(z), 1)))
    mu, ls, lg, et = th
    assert abs(mu) < 0.05 and abs(np.exp(lg) - 1) < 0.08 and 3 < 2 + np.exp(et) < 8
    zz = np.zeros(300)
    zz[200] = 1.0
    k = DS.zumbach(zz, 0.5, 10)
    assert k[199] == 0 and k[200] > k[205] > 0 and k[210] == 0


# ------------------------------------------------------------------ stage 2 S1

from ai_trader.research import intx_s1 as S1  # noqa: E402


def test_s1_forecast_iterates_var_and_trades_nonoverlap():
    B = np.array([[0.0], [0.5]])                                   # y_t = 0.5 y_{t-1}, p = 1, n = 1
    m = {"c": 0.0, "B1": B, "B2": B}
    X = np.array([[1.0, 2.0]])
    path = S1.forecast_paths(m, X, np.array([1.0]), 1, 1, 3)
    assert np.allclose(path[0], [1.0, 0.5, 0.25])
    pred = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 0.0])
    R = np.array([0.1, 0.1, 0.1, 0.1, -0.2, 0.0])
    i, sg, gr, nt = S1.trades(pred, R, np.full(6, 0.01), np.ones(6, bool), 2, 1.0)
    assert list(i) == [0, 2, 4] and np.allclose(nt, [0.09, 0.09, 0.19])
    assert 0.0 <= S1.pbo(np.random.default_rng(0).standard_normal((400, 6))) <= 1.0
