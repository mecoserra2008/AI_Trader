"""BOOKX: selection is point in time, allocators are well formed, statistics behave."""

import numpy as np
import pandas as pd

from ai_trader.research.bookx import book as B


def _toy(seed: int = 0, n_days: int = 2400, k: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n_days, freq="D")
    drift = np.linspace(0.0, 0.002, k)
    W = pd.DataFrame(rng.standard_normal((n_days, k)) * 0.01 + drift, index=idx, columns=[f"S{i}" for i in range(k)])
    meta = pd.DataFrame({"family": ["F1", "F1", "F2", "F2", "F3", "F3"], "scope": ["pooled", "asset"] * 3,
                         "calendar": ["crypto"] * k, "asset": ["x"] * k}, index=W.columns)
    return W, meta


def test_selection_ignores_future():
    W, meta = _toy()
    tau = pd.Timestamp("2023-01-01")
    a = B.Data(W, meta)
    W2 = W.copy()
    W2.loc[tau:] = -W2.loc[tau:] * 50            # wreck everything after tau
    b = B.Data(W2, meta)
    for rule in ("R15", "R15s", "R05"):
        assert B.select(a, tau, rule, "ALL") == B.select(b, tau, rule, "ALL")
    wa = B.weights(a, B.select(a, tau, "R15", "ALL"), "HRP", tau)
    wb = B.weights(b, B.select(b, tau, "R15", "ALL"), "HRP", tau)
    pd.testing.assert_series_equal(wa, wb)


def test_vol_scale_is_lagged():
    W, meta = _toy()
    V1 = B.vol_scale(W, B.kind_of(meta))
    W2 = W.copy()
    W2.iloc[-1] = 5.0                             # a shock on the last day must not change that day's leverage
    V2 = B.vol_scale(W2, B.kind_of(meta))
    lev1 = (V1 / W).iloc[-1]
    lev2 = (V2 / W2).iloc[-1]
    np.testing.assert_allclose(lev1.to_numpy(), lev2.to_numpy())


def test_allocators_sum_to_one_and_nonnegative():
    W, meta = _toy()
    D = B.Data(W, meta)
    tau = pd.Timestamp("2024-01-01")
    sel = list(W.columns)
    for a in ("ERF", "ER", "HRP", "MVLW"):
        w = B.weights(D, sel, a, tau)
        assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()
    erf = B.weights(D, sel, "ERF", tau)
    assert np.allclose(erf.groupby(meta["family"]).sum().to_numpy(), 1 / 3)


def test_ledoit_wolf_psd_and_nw():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 30))
    S = B.ledoit_wolf(X)
    assert np.linalg.eigvalsh(S).min() > 0
    x = rng.standard_normal(5000) * 0.01 + 0.001
    assert B.nw_t(x) > 3
    assert B.p_one(B.nw_t(x), len(x)) < 0.01


def test_run_wf_oos_only_and_shapes():
    W, meta = _toy()
    D = B.Data(W, meta)
    old = B.OOS0, B.END
    try:
        B.OOS0, B.END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-06-30")
        r = B.run_wf(D, "ERF", "R15", "A", "ALL")
        assert r["vt"].index.min() >= B.OOS0 and r["vt"].index.max() <= B.END
        assert r["vt"].index.is_unique
    finally:
        B.OOS0, B.END = old
