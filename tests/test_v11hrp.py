"""V11HRP offline tests (synthetic; no data)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from ai_trader.research import trb_core as TB
from ai_trader.research.v11hrp import common as C


def _corr(k: int, rng) -> np.ndarray:
    X = rng.standard_normal((400, k)) + rng.standard_normal((400, 1)) * 0.5
    return np.corrcoef(X.T)


def test_hrp_single_equals_trb_and_ward_sums_to_one():
    rng = np.random.default_rng(1)
    for k in (3, 7, 12):
        R = _corr(k, rng)
        assert np.allclose(C.w_hrp(R, "single"), TB.w_hrp(R), atol=1e-14)
        assert np.allclose(C.bisect(R, C.tree_order(R, "single")), TB.w_hrp(R), atol=1e-14)
        w = C.w_hrp(R, "ward")
        assert abs(w.sum() - 1) < 1e-12 and (w > 0).all()


def test_hrp_gives_small_cluster_more_budget_per_market():
    k = 8
    R = np.eye(k)
    R[2:, 2:] = 0.8
    R[:2, :2] = np.where(np.eye(2) == 1, 1.0, 0.8)
    np.fill_diagonal(R, 1.0)
    w = C.w_hrp(R)
    assert w[:2].mean() > w[2:].mean()


def _pre(T=400, K=4, seed=3):
    rng = np.random.default_rng(seed)
    ret = rng.standard_normal((T, K)) * 0.01
    ret[::7, 1] = np.nan
    iu, ju = np.triu_indices(K, k=1)
    return SimpleNamespace(ret=ret, dates=pd.bdate_range("2020-01-01", periods=T), corr=np.full((T, len(iu)), 0.3), iu=iu, ju=ju)


def test_trailing_corr_point_in_time_and_psd():
    pre = _pre()
    cols = np.arange(4)
    for kind in ("daily", "weekly"):
        R = C.trailing_corr(pre, 300, cols, kind)
        keep = pre.ret[301:].copy()
        pre.ret[301:] = 99.0
        R2 = C.trailing_corr(pre, 300, cols, kind)
        pre.ret[301:] = keep
        assert np.allclose(R, R2)
        assert np.linalg.eigvalsh(R).min() > -1e-9 and np.allclose(np.diag(R), 1.0)


def test_weekly_sums_match_pandas():
    pre = _pre()
    S = C.weekly_sums(pre, 299, np.array([0, 1]))
    lo = 299 - C.WIN + 1
    df = pd.DataFrame(pre.ret[lo:300, :2], index=pre.dates[lo:300])
    ref = df.groupby(df.index.to_period("W-FRI")).sum(min_count=1).to_numpy()
    assert np.allclose(S, ref, equal_nan=True)


def test_daily_weights_sum_and_entrants():
    T, K = 60, 4
    uni = np.ones((T, K), bool)
    uni[:30, 3] = False                                  # market 3 enters mid-way, between origins 0 and 40
    vecs = [(0, np.arange(3), np.array([0.5, 0.3, 0.2])), (40, np.arange(4), np.array([0.4, 0.3, 0.2, 0.1]))]
    W = C.daily_weights(SimpleNamespace(), uni, vecs)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert np.all(W[~uni] == 0)
    assert np.allclose(W[10, :3], [0.5, 0.3, 0.2])
    assert abs(W[35, 3] - 0.25 / (1.0 + 0.25)) < 1e-12   # entrant at 1/n, then renormalised
    assert np.allclose(W[50], [0.4, 0.3, 0.2, 0.1])


def test_bootstrap_identical_pair_is_zero_and_index_range():
    rng = np.random.default_rng(5)
    idx = C.sb_weeks(50, 200, 5.0, rng)
    assert idx.shape == (200, 50) and idx.min() >= 0 and idx.max() < 50
    x = pd.Series(rng.standard_normal(500) * 0.01, index=pd.bdate_range("2012-01-02", periods=500))
    j = C.pair_frame(x, x)
    Mw, _ = C.week_moments(j)
    assert np.allclose(C.boot_d(Mw, idx), 0.0)


def test_lines_and_verdicts():
    ln = C.lines_of({"a": np.linspace(-1, 1, 101), "b": np.linspace(-2, 0.5, 101)})
    assert abs(ln["lo"] - np.quantile(np.linspace(-2, 0.5, 101), 0.05)) < 1e-12
    assert abs(ln["hi"] - np.quantile(np.linspace(-1, 1, 101), 0.95)) < 1e-12
    lines = {c: {"lo": -0.2, "hi": 0.1} for c in C.CELLS}
    cells = {c: {"D": 0.15} for c in C.CELLS}
    assert C.verdict_is(cells, lines) == "supports"
    cells["P2"]["D"] = -0.3
    assert C.verdict_is(cells, lines) == "inconclusive"
    cells = {c: {"D": -0.25} for c in C.CELLS}
    assert C.verdict_is(cells, lines) == "contradicts"
    assert C.verdict_ho("inconclusive", {"HO": {"D": 0.5}}, lines) == "inconclusive"
    assert C.verdict_ho("supports", {"HO": {"D": 0.5}}, lines) == "supports"
