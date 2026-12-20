"""XSEQ unit tests: XS-RSI on ln(P_i / index), week ends, decile ties, decile L/S turnover, the S1 book machinery."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from ai_trader.research.xseq_book import build_book
from ai_trader.research.xseq_features import week_ends, wilder_rsi
from ai_trader.research.xseq_stats import deciles, ls_series


def _rsi_ref(x: np.ndarray, n: int = 14) -> np.ndarray:
    """Plain-loop Wilder RSI (alpha = 1 / n, seeded with the first change)."""
    out = np.full(len(x), np.nan)
    ag = al = None
    for t, v in enumerate(x):
        if not np.isfinite(v):
            continue
        g, lo = max(v, 0.0), max(-v, 0.0)
        if ag is None:
            ag, al, cnt = g, lo, 1
        else:
            ag = (1 - 1 / n) * ag + g / n
            al = (1 - 1 / n) * al + lo / n
            cnt += 1
        if cnt >= n:
            out[t] = 100 * ag / (ag + al) if ag + al > 0 else 50.0
    return out


def test_xs_rsi_on_log_ratio_to_index() -> None:
    rng = np.random.default_rng(0)
    T = 300
    li = np.cumsum(rng.normal(0, 0.01, T))                     # ln index
    lp = li + np.cumsum(rng.normal(0.0005, 0.012, T))          # ln stock
    dx = np.diff(lp - li)[:, None]
    got = wilder_rsi(dx)[:, 0]
    ref = _rsi_ref(dx[:, 0])
    ok = np.isfinite(ref)
    assert np.isnan(got[:13]).all() and ok[13:].all()
    np.testing.assert_allclose(got[ok], ref[ok], rtol=1e-5)
    # relative strength only: a common market factor added to both legs leaves the XS-RSI unchanged
    common = np.cumsum(rng.normal(0, 0.03, T))
    got2 = wilder_rsi(np.diff((lp + common) - (li + common))[:, None])[:, 0]
    np.testing.assert_allclose(got2[ok], got[ok], rtol=1e-5)
    # a stock that tracks the index exactly sits at 50; one that beats it every day goes to 100
    flat = wilder_rsi(np.zeros((40, 1)))[:, 0]
    assert np.allclose(flat[13:], 50.0)
    up = wilder_rsi(np.full((40, 1), 0.01))[:, 0]
    assert np.allclose(up[13:], 100.0)


def test_rsi_skips_missing_changes() -> None:
    x = np.full((30, 2), 0.01)
    x[5, 0] = np.nan                                              # a missing day does not reset the state
    r = wilder_rsi(x)
    assert np.isnan(r[13, 0]) and np.isfinite(r[14, 0]) and np.isfinite(r[13, 1])


def test_week_ends() -> None:
    days = np.array(["2026-11-30", "2026-12-01", "2026-12-04", "2026-12-07", "2026-12-11", "2026-12-14"], dtype="datetime64[D]")
    assert week_ends(days) == [2, 4]                              # Fri 12-04 and Fri 12-11; the last week is incomplete


def test_deciles_ties_share_bucket() -> None:
    x = np.repeat(np.arange(10.0), 10)
    b = deciles(x)
    for v in range(10):
        assert len(set(b[x == v])) == 1
    assert b.min() == 1 and b.max() == 10


def test_ls_series_turnover_and_cost() -> None:
    n = 200
    sids = [f"S{i}" for i in range(n)]
    rows = []
    for D in (date(2020, 1, 31), date(2020, 2, 28)):
        for i, s in enumerate(sids):
            rows.append({"D": D, "seg": "llm_in_sample", "security_id": s, "sig": float(i), "r_fwd": 0.0, "mcap": 1.0})
    s = ls_series(pl.DataFrame(rows), "sig", "ew", cost=5e-4)
    assert s.height == 2
    assert s["to_L"][0] == 1.0 and s["to_S"][0] == 1.0             # entry
    assert abs(s["to_L"][1]) < 1e-12 and abs(s["to_S"][1]) < 1e-12  # same names, zero returns -> no trade
    assert abs(s["net"][0] - (-2 * 5e-4)) < 1e-12


def test_book_flat_prices_costs_and_carry() -> None:
    nd, ns = 30, 21                                               # 20 names + QQQ (last column)
    days = np.datetime64("2020-01-01", "D") + np.arange(nd).astype("timedelta64[D]")
    lo = np.zeros((nd, ns))
    sids = [f"S{i}" for i in range(20)]
    col = {s: i for i, s in enumerate(sids)}
    rows = pl.DataFrame({"d_i": [5] * 20, "security_id": sids, "sig": np.arange(20.0), "beta_q": [1.0] * 20,
                         "bybit": [f"P{i}USDT" for i in range(20)]})
    cost = {f"P{i}USDT": {"half_spread_bp": 2.0} for i in range(20)} | {"QQQUSDT": {"half_spread_bp": 1.0}}
    bk = build_book(rows, "sig", 1, [5, 15], lo, col, 20, days, cost, fund={}, launch={})
    assert np.allclose(bk["gross"], 0.0)
    # entry: gross 1.0 at taker 5.5 bp + 2 bp half-spread; beta-neutral book -> no hedge trade
    assert abs(bk["cost"][7] - 1.0 * (5.5e-4 + 2e-4)) < 1e-12
    # no funding prints -> 10 %/yr on the 0.5 long notional per calendar day, shorts receive nothing
    assert abs(bk["funding"][8] + 0.5 * 0.10 / 365) < 1e-12
    assert bk["active"][7:17].all() and not bk["active"][:6].any()


def test_ridge_gcv_matches_closed_form() -> None:
    from ai_trader.research.xseq_stats import ridge_gcv

    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 7))
    y = X @ rng.normal(size=7) * 0.2 + rng.normal(size=400)
    b, b0, a = ridge_gcv(X, y, alphas=(10.0,))
    Xc, yc = X - X.mean(0), y - y.mean()
    ref = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(7), Xc.T @ yc)
    np.testing.assert_allclose(b, ref, rtol=1e-10)
    assert abs(b0 - (y.mean() - X.mean(0) @ ref)) < 1e-10 and a == 10.0
