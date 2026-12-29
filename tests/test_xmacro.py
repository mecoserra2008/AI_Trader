"""XMACRO tests (offline, synthetic data; no lake or network access)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D
from ai_trader.research.xmacro import later, xmac1


def test_garman_klass_and_qlike():
    gk = C.garman_klass([100.0], [102.0], [99.0], [101.0])[0]
    exp = 0.5 * math.log(102 / 99) ** 2 - (2 * math.log(2) - 1) * math.log(101 / 100) ** 2
    assert gk == pytest.approx(exp)
    assert C.garman_klass([100.0], [100.0], [100.0], [100.0])[0] == C.GK_FLOOR
    assert C.qlike(2.0, 2.0) == pytest.approx(0.0)
    assert C.qlike(1.0, 2.0) > 0 and C.qlike(2.0, 1.0) > 0


def test_dm_lag0_is_plain_t_and_hln():
    rng = np.random.default_rng(1)
    d = rng.normal(-0.1, 1.0, 400)
    r = C.dm_test(d, 0)
    t_plain = d.mean() / (d.std(ddof=0) / math.sqrt(len(d)))
    assert r["t"] == pytest.approx(t_plain)
    h = 1
    assert r["t_hln"] == pytest.approx(t_plain * math.sqrt((400 + 1 - 2 * h + h * (h - 1) / 400) / 400))
    assert r["p_lt"] + r["p_gt"] == pytest.approx(1.0)


def test_dk_slope_matches_statsmodels_hac_single_unit():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(2)
    n = 300
    c1 = rng.normal(size=n)
    x = rng.normal(size=n)
    e = np.convolve(rng.normal(size=n + 2), [1, 0.5, 0.3], "valid")
    y = 0.3 + 0.8 * c1 + 0.2 * x + e
    df = pd.DataFrame({"y": y, "c1": c1, "x": x, "u": "a", "t": np.arange(n)})
    r = C.dk_slope(df, "y", ["c1"], "x", "u", "t", 3)
    fit = sm.OLS(y, np.column_stack([np.ones(n), c1, x])).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
    assert r["slope"] == pytest.approx(fit.params[2])
    assert r["se"] == pytest.approx(fit.bse[2], rel=1e-8)


def test_dk_slope_two_units_sums_scores_by_time():
    rng = np.random.default_rng(3)
    rows = []
    for t in range(200):
        z = rng.normal()
        for u in ("a", "b"):
            c = rng.normal()
            x = rng.normal()
            rows.append({"t": t, "u": u, "c": c, "x": x, "y": (1 if u == "a" else -1) + 0.5 * c + 0.3 * x + rng.normal() + z})
    r = C.dk_slope(pd.DataFrame(rows), "y", ["c"], "x", "u", "t", 2)
    assert r["dates"] == 200 and r["rows"] == 400
    assert abs(r["slope"] - 0.3) < 0.25 and r["se"] > 0 and -1 < r["partial_r"] < 1


def test_verdict_rules_and_multiple_testing():
    assert C.seg_verdict(0.1, 0.01, 0.99) == "supports"
    assert C.seg_verdict(-0.1, 0.99, 0.01) == "contradicts"
    assert C.seg_verdict(0.1, 0.2, 0.8) == "inconclusive"
    assert C.combine("supports", "supports") == "supports"
    assert C.combine("supports", "inconclusive") == "inconclusive"
    assert C.combine("contradicts", "contradicts") == "contradicts"
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    b = C.bh({"a": 0.01, "b": 0.04, "c": 0.03})
    assert b["a"] == pytest.approx(0.03) and b["b"] == pytest.approx(0.04)
    assert C.sidak(0.001, 1000) == pytest.approx(1 - 0.999 ** 1000)


def test_mcs_eliminates_a_clearly_worse_model():
    rng = np.random.default_rng(4)
    n = 300
    g = rng.normal(1.0, 0.2, n)
    L = pd.DataFrame({"good": g, "good2": g + rng.normal(0.0, 0.01, n), "bad": rng.normal(1.5, 0.2, n)})
    r = C.mcs(L, alpha=0.10, block=2.0, reps=300, seed=1)
    assert "bad" not in r["set"] and {"good", "good2"} <= set(r["set"])


def test_expanding_forecasts_use_only_closed_targets():
    rng = np.random.default_rng(5)
    n = 120
    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["y"] = 0.5 * df["x"] + rng.normal(scale=0.1, size=n)
    df["t"] = np.arange(n) * 10
    avail = df["t"].to_numpy() + 15          # each target closes 1.5 steps after its origin
    F = C.expanding_forecasts(df, {"m": ["x"]}, "y", avail, 30)
    j = 80
    tr = np.flatnonzero(avail <= df["t"].iloc[j])
    assert tr.max() == j - 2                  # the previous row's target is still open
    X = np.column_stack([np.ones(len(tr)), df["x"].to_numpy()[tr]])
    f, _, _ = C.fit_forecast(X, df["y"].to_numpy()[tr], np.array([1.0, df["x"].iloc[j]]))
    assert F["m"].iloc[j] == pytest.approx(f)
    assert np.isnan(F["m"].iloc[10])


def _grid(close: np.ndarray, h0_ts: pd.Timestamp) -> D.Grid:
    h0 = int(h0_ts.value // 10**6) // C.HOUR_MS
    n = len(close)
    r = np.full(n, np.nan)
    r[1:] = np.log(close[1:] / close[:-1])
    ok = np.isfinite(r)
    known = (np.arange(n) + h0) * float(C.HOUR_MS) + 2000.0
    known[~np.isfinite(close)] = np.nan
    return D.Grid("X", h0, close, known, np.cumsum(np.where(ok, r * r, 0.0)), np.cumsum(ok.astype(np.int64)))


def test_grid_rv_window_and_completeness():
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    close = 100 * np.exp(np.cumsum(np.full(200, 0.01)))
    g = _grid(close, t0)
    a = int(t0.value // 10**6) + 10 * C.HOUR_MS
    assert g.rv(a, a + 48 * C.HOUR_MS) == pytest.approx(48 * 0.01 ** 2)
    close2 = close.copy()
    close2[20:30] = np.nan                     # 10 missing closes -> 11 missing returns in the window
    g2 = _grid(close2, t0)
    assert np.isnan(g2.rv(a, a + 48 * C.HOUR_MS))


def test_crypto_weekend_window_is_fri21_to_sun21():
    fri = pd.Timestamp("2024-01-05")
    t0 = pd.Timestamp("2024-01-05 00:00", tz="UTC")
    rets = np.zeros(120)
    rets[21 + 1: 21 + 49] = 0.02               # the 48 returns closing Fri 22:00 .. Sun 21:00
    rets[21 + 49] = 0.5                         # the return closing Sun 22:00 must be excluded
    close = 100 * np.exp(np.cumsum(rets))
    g = _grid(close, t0)
    cw = xmac1.crypto_weekends(pd.DatetimeIndex([fri]), {"BTCUSDT": g, "ETHUSDT": g})
    assert cw.loc[fri, "lcw"] == pytest.approx(math.log(48 * 0.02 ** 2))
    assert cw.loc[fri, "absr"] == pytest.approx(48 * 0.02)
    assert cw.loc[fri, "lcw22"] == pytest.approx(math.log(48 * 0.02 ** 2 + 0.25))


def test_weekend_holiday_rule_drops_missing_vix_monday():
    days = pd.bdate_range("2023-11-01", "2024-01-31")
    daily = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1}, index=days)
    daily["gk"] = C.garman_klass(daily["open"], daily["high"], daily["low"], daily["close"])
    vix = pd.DataFrame({"close": 15.0}, index=days)
    vix["known_ts"] = (vix.index + pd.Timedelta(hours=21)).tz_localize("UTC")
    hol = pd.Timestamp("2024-01-15")           # MLK Monday: no VIX print
    vix9 = vix.drop(index=hol)
    fr = days[days.day_of_week == 4]
    cw = pd.DataFrame({"lcw": -6.0, "lcw22": -6.0, "lcw_btc": -6.0, "absr": 0.01, "n_assets": 2, "max_known_ms": 0.0}, index=fr)
    t = xmac1.weekend_table("ES", cw, vix9, vix, daily=daily)
    assert hol not in set(t["m"]) and pd.Timestamp("2024-01-22") in set(t["m"])
    assert (t["m"] - t["f"]).dt.days.eq(3).all()


def test_nfci_changes_point_in_time():
    k1, k2 = pd.Timestamp("2020-01-09", tz="UTC"), pd.Timestamp("2020-01-16", tz="UTC")
    e = [pd.Timestamp("2019-12-27", tz="UTC"), pd.Timestamp("2020-01-03", tz="UTC"), pd.Timestamp("2020-01-10", tz="UTC")]
    rows = pd.DataFrame([
        {"event_ts": e[0], "value": -0.5, "vintage": "a", "known_ts": k1},
        {"event_ts": e[1], "value": -0.4, "vintage": "a", "known_ts": k1},
        {"event_ts": e[1], "value": -0.3, "vintage": "b", "known_ts": k2},   # revised in the next vintage
        {"event_ts": e[2], "value": -0.1, "vintage": "b", "known_ts": k2},
    ]).sort_values(["event_ts", "known_ts"])
    ch = D.nfci_changes(rows).set_index("K")
    assert ch.loc[k1, "dnfci"] == pytest.approx(-0.4 - -0.5)
    assert ch.loc[k2, "dnfci"] == pytest.approx(-0.1 - -0.3)     # within the latest vintage
    assert (ch["max_known"] <= ch.index).all()


def test_later_read_refuses_before_date():
    with pytest.raises(SystemExit):
        later.read(today=date(2027, 6, 1))
    assert later.READ_ON_OR_AFTER == date(2028, 3, 6) and later.N_WEEKENDS == 52


def test_guard_refuses_lake_writes():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
