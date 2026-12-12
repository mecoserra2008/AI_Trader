"""Tests for block WKMMX (centre-shift simulator, fair-value features, Fourier slope, HY lead-lag, order rebuild,
clustered OLS, forward clock)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmmf_sim as sim
from ai_trader.research import wkmmx_common as xc
from ai_trader.research import wkmmx_forward as fwd
from ai_trader.research import wkmmx_fourier as xf
from ai_trader.research import wkmmx_fv as fv
from ai_trader.research import wkmmx_orders as xo
from ai_trader.research import wkmmx_sim as xs


def _book(C, H=None, L=None, sig=5e-4, tick=0.01, lot=1.0):
    T, N = C.shape
    H = C if H is None else H
    L = C if L is None else L
    return wr.Book([f"S{j}USDT" for j in range(N)], pd.date_range("2026-08-01", periods=T, freq="1min"), C.copy(), H, L, C,
                   np.full(N, sig), np.full(N, C[0, 0]), np.full(N, lot), np.full(N, tick), np.full(N, 1e-4), np.zeros(N),
                   np.full(N, 2.75e-4), ["us_stock"] * N)


def _rw(T=600, N=3, seed=0, vol=6e-4):
    rng = np.random.default_rng(seed)
    C = np.round(10 * np.exp(np.cumsum(rng.standard_normal((T, N)) * vol, axis=0)), 2)
    H = np.round(C * np.exp(np.abs(rng.standard_normal((T, N))) * vol), 2)
    L = np.round(C * np.exp(-np.abs(rng.standard_normal((T, N))) * vol), 2)
    return C, np.maximum(H, C), np.minimum(L, C)


def test_center_zero_shift_matches_simulate_mm():
    C, H, L = _rw()
    bk = _book(C, H, L)
    for kb, ka in ((3.0, 3.0), (np.array([1.0, 2.0, 4.0]), np.array([4.0, 0.5, 2.0]))):
        a = xs.simulate_center(bk, kb, ka)
        b = sim.simulate_mm(bk, kb, ka)
        z = xs.simulate_center(bk, kb, ka, np.zeros_like(C))
        assert np.allclose(a["net"], b["net"]) and np.allclose(a["fills"], b["fills"])
        assert np.allclose(z["net"], b["net"])
        g = np.zeros_like(C, bool)
        g[100:300] = True
        assert np.allclose(xs.simulate_center(bk, kb, ka, gate_bid=g, gate_ask=g)["net"],
                           sim.simulate_mm(bk, kb, ka, gate_bid=g, gate_ask=g)["net"])


def test_positive_shift_moves_quotes_up():
    C, H, L = _rw(seed=3)
    bk = _book(C, H, L)
    up = xs.simulate_center(bk, 2.0, 2.0, np.full_like(C, 4 * 5e-4))
    dn = xs.simulate_center(bk, 2.0, 2.0, np.full_like(C, -4 * 5e-4))
    assert up["buys"].sum() >= dn["buys"].sum()
    assert up["sells"].sum() <= dn["sells"].sum()


def test_sub_book_keeps_columns():
    C, H, L = _rw(N=4)
    bk = _book(C, H, L)
    sb = xs.sub_book(bk, ["S1USDT", "S3USDT"])
    assert sb.syms == ["S1USDT", "S3USDT"] and np.allclose(sb.C, C[:, [1, 3]])


def test_trailing_mean_point_in_time():
    x = np.arange(100, dtype=float)
    m = fv.trailing_mean(x, 10)
    assert np.isnan(m[8]) and m[9] == np.mean(x[:10]) and m[50] == np.mean(x[41:51])
    y = x.copy()
    y[60:] += 1000                                   # a future change cannot move earlier values
    assert np.allclose(fv.trailing_mean(y, 10)[:60], m[:60], equal_nan=True)


def test_link_features_lagged_leader():
    rng = np.random.default_rng(1)
    lead = np.cumsum(rng.standard_normal(3000)) * 1e-4
    targ = np.r_[np.zeros(3), lead[:-3]]             # target copies the leader with a 3-minute lag
    f = fv.link_features(np.exp(targ) * 100, [np.exp(lead) * 50], np.array([1.0]))
    t = np.arange(100, 2900)
    fut = targ[t + 3] - targ[t]
    assert np.corrcoef(f["l"][t] - f["o"][t], fut)[0, 1] > 0.3


def test_beta_recovers_leverage():
    rng = np.random.default_rng(2)
    frs = [date(2026, 8, 7), date(2026, 8, 14), date(2026, 8, 21)]
    hist = {}
    for f in frs:
        r = rng.standard_normal(2700) * 3e-4
        lead = 100 * np.exp(np.cumsum(r))
        targ = 50 * np.exp(np.cumsum(3 * r + rng.standard_normal(2700) * 1e-5))
        hist[f] = {"A": targ, "B": lead}
    b = fv.beta_for(frs[-1], "A", ("B",), hist, frs)
    assert b is not None and abs(b[0] - 3) < 0.1
    assert fv.beta_for(frs[1], "A", ("B",), hist, frs) is None       # needs >= 2 previous weekends


def test_fourier_slope_pure_cycle_and_no_lookahead():
    t = np.arange(1200)
    C = (100 * np.exp(1e-3 * np.sin(2 * np.pi * t / 45)))[:, None]
    s, per = xf.fourier_slope(C, 240)
    k = np.arange(240, 1200)
    assert np.corrcoef(s[k, 0], np.cos(2 * np.pi * k / 45))[0, 1] > 0.99 and np.all(per[k, 0] == 45)
    C2 = C.copy()
    C2[700:] *= 1.05
    s2, _ = xf.fourier_slope(C2, 240)
    assert np.allclose(np.nan_to_num(s2[:700]), np.nan_to_num(s[:700]))


def test_hy_corr_detects_lead():
    rng = np.random.default_rng(4)
    tb = np.sort(rng.choice(np.arange(0, 3_600_000_000, 1000), 4000, replace=False)).astype(np.int64)
    xb = np.cumsum(rng.standard_normal(len(tb))) * 1e-4
    lag = 5_000_000                                   # A follows B by 5 s
    ta = np.sort(rng.choice(np.arange(lag, 3_600_000_000, 1000), 3000, replace=False)).astype(np.int64)
    xa = np.interp(ta - lag, tb, xb) + rng.standard_normal(len(ta)) * 1e-6
    c0 = fv.hy_corr(ta, xa, tb, xb)
    c5 = fv.hy_corr(ta, xa, tb + lag, xb)
    assert c5 > c0 and c5 > 0.8


def test_order_rebuild_groups_same_timestamp_and_side():
    tk = pd.DataFrame({"ts_us": [1, 1, 1, 2, 2, 3, 3], "side": [1, 1, -1, -1, -1, 1, 1],
                       "qty": [1.0, 2, 1, 1, 1, 1, 1], "price": [10, 10.1, 10, 9.9, 9.8, 10, 10], "usd": [10, 20.2, 10, 9.9, 9.8, 10, 10]})
    od = xo.rebuild(tk)
    assert list(od.side) == [1, -1, -1, 1] and list(od.n_fills) == [2, 1, 2, 2]
    assert np.isclose(od.usd.iloc[0], 30.2) and np.isclose(od.usd.sum(), tk.usd.sum())


def test_cl_ols_matches_statsmodels():
    import statsmodels.api as sm
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(12), 50)
    x = rng.standard_normal((600, 2))
    y = 0.3 * x[:, 0] - 0.1 * x[:, 1] + rng.standard_normal(600) + np.repeat(rng.standard_normal(12), 50)
    r = xc.cl_ols(y, x, g)
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert np.allclose(r["coef"], ref.params) and np.allclose(r["se"], ref.bse)


def test_suff_ols_matches_cl_ols():
    rng = np.random.default_rng(6)
    stats, ys, ss, gs = [], [], [], []
    for k in range(10):
        s = rng.uniform(-1, 1, 300)
        y = 0.05 * s + rng.standard_normal(300)
        stats.append({"n": 300, "s": s.sum(), "y": y.sum(), "ss": s @ s, "sy": s @ y})
        ys.append(y)
        ss.append(s)
        gs.append(np.full(300, k))
    a = xf.suff_ols(stats)
    b = xc.cl_ols(np.concatenate(ys), np.concatenate(ss), np.concatenate(gs))
    assert np.isclose(a["slope"], b["coef"][1]) and np.isclose(a["se"], b["se"][1])


def test_forward_clock_2027_and_guard():
    tt = fwd.times(date(2027, 1, 1), "us_stock")
    assert tt["t_c"] == pd.Timestamp("2026-12-31 21:00", tz="UTC")       # Jan 1 holiday -> Thursday close
    assert tt["te"] - tt["ws"] == pd.Timedelta(hours=45)
    _s, e = fwd.window(date(2027, 1, 15), 12)
    assert e.day == 19                                                    # MLK Monday -> Tuesday 16:00 UTC
    assert fwd.wq_slice(date(2026, 12, 11)).stop - fwd.wq_slice(date(2026, 12, 11)).start == 45 * 60
    try:
        fwd.main(["eval", "--since", "2026-12-04"])
        raise AssertionError("historical weekends must be refused")
    except SystemExit as e:
        assert "2026-12-11" in str(e)


def test_spy_refused():
    from ai_trader.research import wkmmx_data as xd
    assert xd.refuse_spy(["SPYUSDT", "BTCUSDT", "spyxUSDT"]) == ["BTCUSDT"]
    assert all("SPY" not in s for s in fv.ALL_SYMS)