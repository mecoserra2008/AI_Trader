"""Tests for the MACROSP block: FRED-MD transforms / factors, direct forecasts, derived measures, spatial weights,
Moran's I, spatial panel ML (SAR / SEM / SDM with two-way FE), LeSage-Pace effects, point-in-time vintages."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import macrosp_data as dt
from ai_trader.research import macrosp_national as nat
from ai_trader.research import macrosp_spatial as sp


# ---------------------------------------------------------------------- FRED-MD transforms and factors


def test_tcodes():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    assert np.allclose(dt.tcode(x, 1), x)
    assert np.allclose(dt.tcode(x, 2)[1:], [1, 2, 4]) and np.isnan(dt.tcode(x, 2)[0])
    assert np.allclose(dt.tcode(x, 5)[1:], math.log(2))
    assert np.allclose(dt.tcode(x, 6)[2:], 0.0)
    assert np.allclose(dt.tcode(x, 3)[2:], [1, 2])
    assert np.allclose(dt.tcode(x, 7)[2:], [0.0, 0.0])


def test_em_pca_and_bai_ng_recover_two_factors():
    rng = np.random.default_rng(0)
    T, N = 300, 60
    F = rng.standard_normal((T, 2))
    L = rng.choice([-1.0, 1.0], (N, 2)) * rng.uniform(1, 2, (N, 2))  # homogeneous noise share (Bai-Ng assumption)
    X = F @ L.T + 0.3 * rng.standard_normal((T, N))
    X[rng.random(X.shape) < 0.05] = np.nan  # missing values
    Fh, _, Z = dt.em_pca(X, 2)
    # factors span the true space: regress each true factor on the estimates
    for j in range(2):
        b, *_ = np.linalg.lstsq(Fh, F[:, j], rcond=None)
        r2 = 1 - np.var(F[:, j] - Fh @ b) / np.var(F[:, j])
        assert r2 > 0.95
    # IC on observed cells only (the EM-filled cells would bias the choice toward r_max)
    assert dt.bai_ng_icp2_em(X, 8) == 2
    Xc = F @ L.T + 0.3 * rng.standard_normal((T, N))
    Xc = (Xc - Xc.mean(0)) / Xc.std(0)
    assert dt.bai_ng_icp2(Xc, 8) == 2


def test_md_known_is_after_the_vintage_month():
    v = dt.mi(date(2026, 11, 1))
    assert dt.md_known(v) == datetime(2026, 12, 7, tzinfo=UTC)


# ---------------------------------------------------------------------- national helpers


def test_direct_design_targets_are_future_sums():
    pi = np.arange(10, dtype=float)
    y, X, x0 = nat.direct_design(pi, h=3, p=2)
    # first row t = 1: y = pi[2] + pi[3] + pi[4]; X = [1, pi_1, pi_0]
    assert y[0] == 2 + 3 + 4 and list(X[0]) == [1, 1, 0]
    assert list(x0) == [1, 9, 8]
    assert X.shape[0] == len(pi) - 3 - 1  # rows t = 1 .. n-1-h
    # the last training row never uses data beyond the sample
    assert y[-1] == pi[-3:].sum()


def test_direct_forecast_ar1():
    rng = np.random.default_rng(1)
    n, phi, mu = 600, 0.6, 0.2
    pi = np.zeros(n)
    for t in range(1, n):
        pi[t] = mu * (1 - phi) + phi * pi[t - 1] + 0.05 * rng.standard_normal()
    f = nat.direct_forecast(pi, hmax=3)
    x = pi[-1]
    want = [sum(mu + phi ** j * (x - mu) for j in range(1, h + 1)) for h in (1, 2, 3)]
    assert np.allclose(f, want, atol=0.03)


def test_derived_constant_inflation():
    m = 0.25  # log x100 per month
    ell = {k: 100.0 + m * k for k in range(0, 40)}
    c = m * np.arange(1, 13)
    d = nat.derived(ell, 39, c)
    want_yoy = 100 * (math.exp(12 * m / 100) - 1)
    assert np.allclose(d["yoy"], want_yoy)
    assert np.allclose(d["mom"], 100 * (math.exp(m / 100) - 1))
    assert np.allclose(d["ann3"], want_yoy) and np.allclose(d["ann6"], want_yoy)


def test_ao_and_holm():
    pi = np.r_[np.zeros(12), np.full(12, 0.2)]
    assert np.allclose(nat.ao_forecast(pi, 3), [0.2, 0.4, 0.6])
    h = nat.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert math.isclose(h["a"], 0.03) and math.isclose(h["c"], 0.06) and math.isclose(h["b"], 0.06) and math.isnan(h["d"])


# ---------------------------------------------------------------------- point-in-time vintages


def test_frame_vintages_revision_not_visible_before_vintage():
    ts = lambda d: datetime(*d, tzinfo=UTC)  # noqa: E731
    df = pl.DataFrame({"series_id": ["XXUR"] * 3, "event_ts": [ts((2020, 1, 1)), ts((2020, 1, 1)), ts((2020, 2, 1))],
                       "value": [5.0, 5.3, 6.0], "known_ts": [ts((2020, 2, 20)), ts((2020, 3, 20)), ts((2020, 3, 20))]})
    V = dt.FrameVintages(df.with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")), pl.col("known_ts").cast(pl.Datetime("ms", "UTC"))))
    o, v, _ = V.asof("XXUR", ts((2020, 3, 1)))
    assert list(v) == [5.0] and len(o) == 1
    o, v, _ = V.asof("XXUR", ts((2020, 3, 21)))
    assert list(v) == [5.3, 6.0]


# ---------------------------------------------------------------------- weights and Moran


def test_weights_and_moran():
    A = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)
    W = sp.row_standardise(A)
    assert np.allclose(W.sum(1), 1)
    x = np.array([1.0, 2.0, 3.0, 4.0])
    # smooth gradient on a line: positive autocorrelation
    assert sp.moran_i(x, W) > 0
    assert sp.moran_i(np.array([1.0, -1.0, 1.0, -1.0]), W) < 0
    lat = np.array([0.0, 0.0, 0.0, 10.0])
    lon = np.array([0.0, 1.0, 2.0, 0.0])
    K = sp.knn_weights(lat, lon, 1)
    assert K[0, 1] == 1 and K[2, 1] == 1 and K.sum() == 4


def test_moran_matches_esda():
    esda = pytest.importorskip("esda")
    from libpysal.weights import lat2W
    w = lat2W(5, 5)
    w.transform = "r"
    W = w.full()[0]
    rng = np.random.default_rng(3)
    x = rng.standard_normal(25) + np.repeat(np.arange(5), 5) * 0.8
    m = esda.Moran(x, w, permutations=0)
    assert math.isclose(sp.moran_i(x, W), m.I, rel_tol=1e-10)
    i0, p = sp.moran_perm(x, W, 499)
    assert i0 > 0 and p < 0.05


# ---------------------------------------------------------------------- spatial panel ML


def _grid_w(n: int) -> np.ndarray:
    A = np.zeros((n * n, n * n))
    for i in range(n):
        for j in range(n):
            k = i * n + j
            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < n:
                    A[k, a * n + b] = 1
    return sp.row_standardise(A)


def _sim(model: str, rho: float, beta: float, theta: float = 0.0, T: int = 60, seed: int = 5):
    rng = np.random.default_rng(seed)
    W = _grid_w(5)
    N = len(W)
    mu, tau = rng.standard_normal(N), rng.standard_normal(T)
    X = rng.standard_normal((T, N, 1))
    Ainv = np.linalg.inv(np.eye(N) - rho * W)
    y = np.zeros((T, N))
    for t in range(T):
        e = 0.5 * rng.standard_normal(N)
        xb = X[t, :, 0] * beta + theta * (W @ X[t, :, 0]) + mu + tau[t]
        y[t] = Ainv @ (xb + e) if model in ("sar", "sdm") else xb + Ainv @ e
    return y, X, W


def test_sar_recovers_parameters():
    y, X, W = _sim("sar", 0.5, 1.0)
    f = sp.spatial_panel_ml(y, X, W, "sar")
    assert abs(f["rho"] - 0.5) < 0.08 and abs(f["beta"][0] - 1.0) < 0.08


def test_sem_recovers_parameters():
    y, X, W = _sim("sem", 0.6, -0.7)
    f = sp.spatial_panel_ml(y, X, W, "sem")
    assert abs(f["lam"] - 0.6) < 0.1 and abs(f["beta"][0] + 0.7) < 0.08


def test_sdm_nests_and_effects():
    y, X, W = _sim("sdm", 0.4, 1.0, theta=0.5)
    fits = {m: sp.spatial_panel_ml(y, X, W, m) for m in ("ols", "sar", "sem", "sdm")}
    assert fits["sdm"]["loglik"] >= fits["sar"]["loglik"] - 1e-6
    assert fits["sar"]["loglik"] >= fits["ols"]["loglik"] - 1e-6
    f = fits["sdm"]
    assert abs(f["theta"][0] - 0.5) < 0.15
    e = sp.effects(f, W)
    # total effect of SDM = (beta + theta) / (1 - rho) for row-standardised W
    assert math.isclose(e["total"][0], (f["beta"][0] + f["theta"][0]) / (1 - f["rho"]), rel_tol=1e-8)
    e0 = sp.effects({"model": "ols", "beta": np.array([2.0])}, W)
    assert math.isclose(e0["direct"][0], 2.0) and abs(e0["indirect"][0]) < 1e-12


def test_demean2_removes_both_effects():
    rng = np.random.default_rng(2)
    y = rng.standard_normal((1, 7)) + rng.standard_normal((9, 1))
    assert np.allclose(sp.demean2(y), 0)


def test_spreg_cross_check():
    spreg = pytest.importorskip("spreg")
    from libpysal.weights import full2W
    y, X, W = _sim("sar", 0.5, 1.0, T=40)
    A = (W > 0).astype(float)
    w = full2W(A)
    w.transform = "r"
    yt = y - y.mean(1, keepdims=True)
    Xt = X[:, :, 0] - X[:, :, 0].mean(1, keepdims=True)
    s = spreg.Panel_FE_Lag(yt.reshape(-1, 1), Xt.reshape(-1, 1), w)  # long format: rows 0..N-1 = period 0
    f = sp.spatial_panel_ml(y, X, W, "sar")
    assert abs(float(s.rho) - f["rho"]) < 0.02 and abs(float(np.ravel(s.betas)[0]) - f["beta"][0]) < 0.02


def test_star_forecast_shapes_and_rw():
    rng = np.random.default_rng(4)
    U = 5 + np.cumsum(0.05 * rng.standard_normal((200, 6)), 0)
    A = np.ones((6, 6)) - np.eye(6)
    out = sp.star_forecast(U, sp.row_standardise(A), 3)
    assert set(out) == {"RW", "PANEL", "STAR", "ARi"}
    assert all(v.shape == (6,) for v in out.values()) and np.all(out["RW"] == 0)


# ---------------------------------------------------------------------- MACROSP_b / _c helpers

from ai_trader.research import macrosp_decomp as dc  # noqa: E402


def test_onatski_and_blocks():
    rng = np.random.default_rng(7)
    T, N = 400, 40
    F = rng.standard_normal((T, 2))
    L = np.zeros((N, 2))
    L[:20, 0] = rng.uniform(1, 2, 20)
    L[20:, 1] = rng.uniform(1, 2, 20)
    Z = F @ L.T + 0.5 * rng.standard_normal((T, N))
    Z = (Z - Z.mean(0)) / Z.std(0)
    assert dc.onatski(Z, 8) == 2
    BF, lab, _ = dc.block_factors(Z, 2)
    assert len(set(lab[:20])) == 1 and len(set(lab[20:])) == 1 and lab[0] != lab[-1]
    c = np.corrcoef(np.c_[BF, F], rowvar=False)[:2, 2:]
    assert np.abs(c).max(axis=1).min() > 0.95
    assert dc.vif(BF).max() < 2 and dc.cond_number(Z) > dc.cond_number(BF)


def test_targeted_t_finds_the_predictor():
    rng = np.random.default_rng(8)
    n = 300
    A = np.c_[np.ones(n), rng.standard_normal(n)]
    X = rng.standard_normal((n, 10))
    y = A @ [0.1, 0.5] + 0.8 * X[:, 3] + 0.3 * rng.standard_normal(n)
    t = dc.targeted_t(y, X, A)
    assert np.argmax(np.abs(t)) == 3 and abs(t[3]) > 10 and np.abs(np.delete(t, 3)).max() < 4


def test_realtime_cycle_is_one_sided():
    rng = np.random.default_rng(9)
    u = 5 + np.cumsum(0.1 * rng.standard_normal(300)) + np.sin(np.arange(300) * 2 * np.pi / 48)
    c1 = dc.realtime_cycle(u, start=150)
    u2 = u.copy()
    u2[250:] += 5.0  # change the future
    c2 = dc.realtime_cycle(u2, start=150)
    assert np.allclose(c1[:250], c2[:250], equal_nan=True)
    ph = dc.cycle_phase(c1)
    assert np.nanmax(np.abs(ph)) <= np.pi


def test_ellipse_and_cross_spectrum_lead():
    t = np.arange(600)
    x = np.sin(2 * np.pi * t / 48)
    y = np.sin(2 * np.pi * (t - 6) / 48)  # y lags x by 6 months
    e = dc.ellipse_fit(x, y)
    assert 0 < e["eccentricity"] < 1 and abs(e["corr"]) > 0.5
    cs = dc.cross_spectrum(x + 0.01 * np.random.default_rng(1).standard_normal(600), y, band=(36, 60), nperseg=240)
    assert cs["band_coherence"] > 0.9 and abs(abs(cs["band_lead_months"]) - 6) < 1.5


def test_panel_lm_detects_spatial_lag():
    y0, X, W = _sim("sar", 0.6, 1.0, T=60)
    r = dc.panel_lm(y0, X, W)
    assert r["p_lag"] < 0.01
    y1, X1, W1 = _sim("sar", 0.0, 1.0, T=60, seed=11)
    assert dc.panel_lm(y1, X1, W1)["p_lag"] > 0.01


def test_transformer_shapes():
    torch = pytest.importorskip("torch")
    from ai_trader.research import macrosp_transformer as tr
    for arch in ("TRF", "FTRF"):
        net = tr.make_model(arch, 12)
        out = net(torch.zeros(3, tr.LOOK, 12), torch.tensor([0, 1, 3]))
        assert tuple(out.shape) == (3, len(tr.HS))
