"""TFLONG offline tests: calendar, row classes, bootstrap, the G / M / max-min rules, stop windows, and end-to-end runs of
run.ongap / run.wkgap / stops on synthetic values (no file of the lake or of data/ is read)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research.tflong import common as C
from ai_trader.research.tflong import data as DA
from ai_trader.research.tflong import run as RU
from ai_trader.research.tflong import stats as ST
from ai_trader.research.tflong import stops as SP


def test_calendar_rules():
    h = C.HOLIDAYS
    for d in ("2001-09-11", "2001-09-14", "2004-06-11", "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09",
              "2022-06-20", "2027-06-18", "2021-12-24", "2027-12-24", "2005-01-17", "2008-03-21"):
        assert d in h, d
    for d in ("2010-12-31", "2021-12-31", "2021-06-18", "2016-12-23"):
        assert d not in h, d
    from ai_trader.features.seasonality import NYSE_HOLIDAYS

    assert {x for x in h if "2020" <= x[:4] <= "2027"} == {d.isoformat() for d in NYSE_HOLIDAYS}
    assert "2024-11-29" in C.EARLY and "2024-07-03" in C.EARLY and "2026-07-03" not in C.EARLY


def test_classify():
    assert DA.classify(None, "2024-03-06") == "first"
    assert DA.classify("2024-03-05", "2024-03-06") == "weekday"
    assert DA.classify("2024-03-01", "2024-03-04") == "monday"
    assert DA.classify("2024-01-12", "2024-01-16") == "post_holiday"
    assert DA.classify("2001-09-10", "2001-09-17") == "post_holiday"
    assert DA.classify("2024-03-01", "2024-03-05") == "hole"
    assert DA.seg_of("2005-05-05") == "A" and DA.seg_of("2020-01-02") == "B" and DA.seg_of("2026-01-05") == "gap"
    assert DA.seg_of("2026-08-03") == "HO" and DA.seg_of("2027-03-01") == "later"


def test_stationary_idx():
    rng = np.random.default_rng(0)
    idx = C.stationary_idx(5000, rng, block=5.0)
    assert idx.min() >= 0 and idx.max() < 5000
    runs = 1 + np.sum(np.diff(idx) % 5000 != 1)
    assert 4.0 < 5000 / runs < 6.2
    w = C.stationary_counts(50, 10, 1)
    assert w.shape == (10, 50) and np.allclose(w.sum(axis=1), 50)


def test_g_test_and_rule():
    rng = np.random.default_rng(3)
    n = 800
    oc = rng.standard_normal((n, 2))
    g = rng.standard_normal((n, 2)) * math.sqrt(3.0 / 6.5)
    r = ST.g_test(g ** 2, oc ** 2, n_boot=300, seed=1)
    assert 2.4 < r["G"] < 3.7 and r["verdict"] == "supports"
    g = rng.standard_normal((n, 2)) * math.sqrt(0.5 / 6.5)
    r = ST.g_test(g ** 2, oc ** 2, n_boot=300, seed=1)
    assert r["verdict"] == "contradicts"
    assert ST.g_test(g[:10] ** 2, oc[:10] ** 2)["verdict"] == "inconclusive"


def test_m_test():
    rng = np.random.default_rng(4)
    weeks = np.repeat(np.arange(400), 5)
    kind = np.tile(np.array(["monday", "weekday", "weekday", "weekday", "weekday"], dtype=object), 400)
    sd = np.where(kind == "monday", math.sqrt(2.5), 1.0)
    A = ((rng.standard_normal(len(kind)) * sd) ** 2)[:, None]
    N = np.ones_like(A)
    T = ST.week_totals(A, N, kind, weeks)
    r = ST.m_test(T, n_boot=300, seed=2)
    assert 2.0 < r["M"] < 3.1 and r["verdict"] == "supports"
    A = (rng.standard_normal(len(kind)) ** 2)[:, None]
    r = ST.m_test(ST.week_totals(A, N, kind, weeks), n_boot=300, seed=2)
    assert r["verdict"] in ("contradicts", "inconclusive") and r["M"] < 1.25


def test_windows_and_hits():
    t = np.array([0, 1, 2, 3, 6, 7, 8]) * C.H1
    idx, v = ST.windows(t, 2, C.H1, False)
    assert v.tolist() == [True, True, True, False, True, True, False]
    entry = np.full(7, 100.0)
    hi = np.array([100.5, 101.0, 100.2, 100, 100, 100, 100])
    lo = np.array([99.9, 99.0, 99.95, 100, 100, 100, 100])
    ok, hl, hs = ST.hits(entry, hi, lo, idx, v, np.full(7, 0.009))
    assert hl[0] and hs[0] and not hl[2]
    f = {h: 1.0 for h in range(24) if h != 17}
    sf = SP.slot_factors(f)
    assert abs(np.mean(list(sf.values())) - 1) < 1e-12 and sf[0] > sf[1] > sf[6]


def test_maxmin():
    rng = np.random.default_rng(5)
    days = np.repeat(np.arange(200).astype(str), 30)
    b = np.tile(np.array(["a", "b", "c"]), 2000)
    y = (rng.random(len(b)) < 0.2).astype(float)
    r = ST.maxmin_test(ST.bucket_totals(days, b, y, ["a", "b", "c"]), n_boot=300, seed=1)
    assert r["ratio"] < 1.3 and r["verdict"] == "supports"
    y = (rng.random(len(b)) < np.where(b == "a", 0.6, 0.1)).astype(float)
    r = ST.maxmin_test(ST.bucket_totals(days, b, y, ["a", "b", "c"]), n_boot=300, seed=1)
    assert r["verdict"] == "contradicts"


# ---------------------------------------------------------------------------------------------- synthetic end-to-end
def _fake_rows(sym: str, src: str = "cotx") -> pl.DataFrame:
    rng = np.random.default_rng(abs(hash((sym, src))) % (1 << 31))
    days = C.nyse_days("2000-01-03", "2026-12-22")
    n = len(days)
    oc = rng.standard_normal(n) * 0.01
    g = rng.standard_normal(n) * 0.01 * math.sqrt(2.0 / 6.5)
    kinds = [DA.classify(days[i - 1] if i else None, days[i]) for i in range(n)]
    return pl.DataFrame({"sym": [sym] * n, "ds": days, "open": np.ones(n), "close": np.ones(n), "g": g, "oc": oc, "kind": kinds,
                         "bad": np.zeros(n, bool), "stale": np.zeros(n, bool), "oc0": np.zeros(n, bool), "early": [x in C.EARLY for x in days],
                         "week": [C.iso_week(x) for x in days], "seg": [DA.seg_of(x) for x in days], "n_extra_rows": np.zeros(n, np.int64)})


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    out = tmp_path / "data" / "research" / "tflong"
    monkeypatch.setattr(C, "OUT", out)
    monkeypatch.setattr(C, "CAP", out / "append")
    monkeypatch.setattr(C, "N_BOOT", 200)
    monkeypatch.setattr(DA, "rows", _fake_rows)
    return out


def test_ongap_wkgap_synthetic(sandbox):
    r = RU.ongap()
    assert r["llm_in_sample"]["verdict"] == "supports"
    assert 1.6 < r["segments"]["A"]["G"] < 2.4 and r["segments"]["A"]["allowance"]["k3_H4"] > 1
    w = RU.wkgap()
    assert w["llm_in_sample"]["verdict"] in ("contradicts", "inconclusive")
    assert (sandbox / "res_ongap.json").exists() and (sandbox / "res_wkgap.json").exists()


def _fake_fut(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 5, 3, 22, tzinfo=UTC)          # Sunday 18:00 ET
    ts = []
    t = t0
    while t < datetime(2026, 9, 1, tzinfo=UTC):
        et = t.astimezone(C.NY)
        wd, hr = et.isoweekday(), et.hour
        closed = (wd == 5 and hr >= 17) or wd == 6 or (wd == 7 and hr < 18) or hr == 17
        if not closed:
            ts.append(int(t.timestamp() * 1000))
        t += timedelta(hours=1)
    ts = np.array(ts, np.int64)
    n = len(ts)
    r = rng.standard_normal(n) * 0.002
    c = 5000 * np.exp(np.cumsum(r))
    o = np.r_[5000, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.standard_normal(n)) * 0.0005)
    lo = np.minimum(o, c) * (1 - np.abs(rng.standard_normal(n)) * 0.0005)
    et = [datetime.fromtimestamp(x / 1000, UTC).astimezone(C.NY) for x in ts]
    ds = [e.date().isoformat() for e in et]
    ses = np.array(["us_cash" if (C.nyse_day(d) and (e.hour * 60 + e.minute + 30) >= 570 and e.hour < 16) else "extended" for e, d in zip(et, ds, strict=True)])
    return pl.DataFrame({"t": ts, "open": o, "high": h, "low": lo, "close": c, "r": np.log(c / o), "sig": np.full(n, 0.002), "ses": ses,
                         "et_hour": [e.hour for e in et], "ds": ds, "td": ds, "seg": np.where(ts < C.ms_of("2026-07-01"), "IS", "HO"),
                         "scored": np.ones(n, bool), "after_gap": np.zeros(n, bool)})


def _fake_etf(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    days = C.nyse_days("2026-03-02", "2026-09-01")
    n = 7 * len(days)
    r = rng.standard_normal(n) * 0.003
    c = 500 * np.exp(np.cumsum(r))
    o = np.r_[500, c[:-1]]
    return pl.DataFrame({"k": np.arange(n), "ds": np.repeat(days, 7), "slot": np.tile(np.arange(7), len(days)), "t": np.arange(n),
                         "open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995, "close": c, "sig": np.full(n, 0.003),
                         "seg": np.where(np.repeat(days, 7) < "2026-07-01", "IS", "HO")})


def test_stops_synthetic(monkeypatch, sandbox):
    fp = {"ES_F": _fake_fut(1), "NQ_F": _fake_fut(2)}
    eg = {s: _fake_etf(i) for i, s in enumerate(SP.ETF_ALL)}
    monkeypatch.setattr(C, "FACT_IS", ("2026-05-01", "2026-07-01"))
    fac = SP.factors(fp)
    assert abs(np.mean(list(fac["slot"].values())) - 1) < 1e-12
    r = SP.tfwin(fp, eg, fac, "HO", "winsum", n_boot=100)
    assert r["futures"]["ratio"] is not None and r["etf"]["ratio"] is not None
    ht = SP.hit_tables(fp, eg, fac)
    cell = ht["futures|k3|H4|nospan|HO"]
    assert cell["refused_share"] > 0 and cell["placed"] < cell["origins"]
    assert ht["etf_ivv_qqq|k3|H1|none|IS"]["mean_d_sig"] == pytest.approx(3.0)
    we = SP.wknd_exact(fp, "2026-05-01", "2026-09-01")
    assert we["k3|H4"]["weekends_x_instruments"] > 20 and we["k3|H4"]["widen_factor"]["W7"] > 1


def test_wknd_daily_synthetic(monkeypatch):
    from ai_trader.research.wkcarry import fut as WF

    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2006-01-02", "2010-12-31")
    c = 50 * np.exp(np.cumsum(rng.standard_normal(len(idx)) * 0.01))
    d = pd.DataFrame({"open": np.r_[50, c[:-1]] * np.exp(rng.standard_normal(len(idx)) * 0.003), "close": c}, index=idx)
    d["high"] = d[["open", "close"]].max(axis=1) * 1.004
    d["low"] = d[["open", "close"]].min(axis=1) * 0.996
    prev = pd.Series(d.index, index=d.index).shift(1)
    step = (pd.Series(d.index, index=d.index) - prev).dt.days
    d["kind"] = np.where((step == 3) & (d.index.day_of_week == 0), "weekend", np.where(step == 1, "weekday", "holiday"))
    d["gap"] = np.log(d.open / d.close.shift(1))
    d["r"] = np.log(d.close / d.close.shift(1))
    d["excl"] = False
    monkeypatch.setattr(WF, "market_frame", lambda code, cands=None: d)
    monkeypatch.setattr(WF, "build_parts", lambda codes, lo, hi, cands=None, screen=True: ({"CL": {"weekend": d[d.kind == "weekend"]}}, {"CL": []}))
    r = SP.wknd_daily(["CL"], "2006-01-01", "2011-01-01")
    assert r["weekends"] > 100
    cell = r["cells"]["k2|H1"]
    assert cell["none_gap_through"] >= cell["widen_W7_gap_through"]
    assert "none_monday_hit" in r["cells"]["k3|H24"]


def test_guard(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    _ = date
