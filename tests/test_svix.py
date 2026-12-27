"""SVIX / MKOUT unit tests (offline, synthetic data only)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research.svix import extract as EX
from ai_trader.research.svix import forward as FW
from ai_trader.research.svix import signals as SG
from ai_trader.research.svix import trades as TR

D = date(2025, 3, 10)
A8 = SG.ms(D, 8)
EXP = SG.ms(date(2025, 4, 25), 8)


def _book(sig_rows: list[dict], ex_rows: list[dict], deliv: dict | None = None) -> TR.Book:
    b = object.__new__(TR.Book)
    b.coin = "BTC"
    base = {"day": D, "instrument": "BTC-25APR25-60000-C", "expiry": date(2025, 4, 25), "exp_ms": EXP, "strike": 60000.0, "cp": "C",
            "tau": 0.12, "F": 50000.0, "iv_mark": 0.5, "iv_svi": 0.48, "vega": 7000.0, "last_mark": 0.01, "last_index": 50000.0,
            "basis": 0.0, "h0": 2.0, "z": 2.0, "q": -1, "rep": True, "r": 0.02, "model_net_bp": 1.0}
    b.sig = pl.DataFrame([{**base, **r} for r in sig_rows]).with_columns(pl.col("q").cast(pl.Int8))
    b.ex = pl.DataFrame(ex_rows).with_columns(pl.col("side").cast(pl.Int8)) if ex_rows else pl.DataFrame(
        schema={"instrument": pl.String, "side": pl.Int8, "ts": pl.Int64, "price": pl.Float64, "mark": pl.Float64, "iv": pl.Float64, "index": pl.Float64,
                "amount": pl.Float64, "exp_ms": pl.Int64, "K": pl.Float64, "cp": pl.Int8, "day": pl.Date, "off": pl.Int32})
    b.last = pl.DataFrame(schema={"instrument": pl.String, "ts": pl.Int64, "mark": pl.Float64, "index": pl.Float64, "day": pl.Date})
    b.deliv = deliv or {}
    b.sm = {}
    return b


def _ex(day: date, side: int, ts: int, price: float, index: float = 50000.0, mark: float | None = None) -> dict:
    return {"instrument": "BTC-25APR25-60000-C", "side": side, "ts": ts, "price": price, "mark": mark if mark is not None else price, "iv": 50.0,
            "index": index, "amount": 1.0, "exp_ms": EXP, "K": 60000.0, "cp": 1, "day": day, "off": 5_000}


def test_short_trade_real_prints_pnl():
    d1 = date(2025, 3, 11)
    b = _book([{}], [_ex(D, -1, A8 + 600_000, 0.0100, mark=0.0101), _ex(D, +1, A8 + 700_000, 0.0105),
                      _ex(d1, +1, A8 + SG.DAY_MS + 900_000, 0.0080), _ex(d1, -1, A8 + SG.DAY_MS + 100_000, 0.0070)])
    t = b.run(TR.Var())
    r = t.row(0, named=True)
    assert r["filled"] and r["exit"] == "regular"
    # short 1 call: sold at the side -1 print 0.0100, bought back at the side +1 print 0.0080, index flat -> +100 USD gross
    assert r["gross_bp"] == pytest.approx(100 / 50000 * 1e4)
    hc = 2e-4 * abs(r["delta0"]) * 100000
    assert r["net_bp"] == pytest.approx((100 - 15 - 15 - hc) / 50000 * 1e4)
    assert r["cross0_bp"] == pytest.approx(-1 * (0.0100 - 0.0101) * 1e4)          # sold 1 bp below the mark: cost +1 bp
    assert r["h0_bp"] == pytest.approx(2.0 / 50000 * 1e4)


def test_entry_window_and_side():
    b = _book([{}], [_ex(D, +1, A8 + 60_000, 0.0105), _ex(D, -1, A8 + 61 * 60_000 + 6_000, 0.0100)])
    t = b.run(TR.Var(W=60))
    assert not t["filled"][0]                     # only a wrong-side print inside W; own-side print after W
    t2 = b.run(TR.Var(W=240))
    assert t2["filled"][0]


def test_settlement_exit_and_fee_cap():
    exp1 = SG.ms(date(2025, 3, 11), 8)
    sig = [{"exp_ms": exp1, "expiry": date(2025, 3, 11), "q": 1, "strike": 49000.0, "instrument": "BTC-11MAR25-49000-C"}]
    e = _ex(D, +1, A8 + 300_000, 0.03)
    e.update(instrument="BTC-11MAR25-49000-C", exp_ms=exp1, K=49000.0)
    b = _book(sig, [e], deliv={date(2025, 3, 11): 51000.0})
    r = b.run(TR.Var()).row(0, named=True)
    assert r["exit"] == "settle"
    intrinsic = 2000.0
    opt = intrinsic - 0.03 * 50000
    fee0 = min(15.0, 0.125 * 0.03 * 50000)
    fee1 = min(1.5e-4 * 51000, 0.125 * intrinsic)
    hedge = -r["delta0"] * 1000.0
    hc = 2e-4 * abs(r["delta0"]) * (50000 + 51000)
    assert r["net_bp"] == pytest.approx((opt + hedge - fee0 - fee1 - hc) / 50000 * 1e4)


def test_daily_pooling_and_clustered():
    a = pl.DataFrame({"eday": [D, D, date(2025, 3, 12)], "net_bp": [1.0, 3.0, 5.0], "coin": ["BTC"] * 3})
    e = pl.DataFrame({"eday": [D], "net_bp": [10.0], "coin": ["ETH"]})
    x, days = TR.daily([a, e])
    assert days == [D, date(2025, 3, 12)]
    assert x[0] == pytest.approx((2.0 + 10.0) / 2) and x[1] == pytest.approx(5.0)
    c = TR.clustered([a, e])
    assert c["IS"]["n"] == 4          # fewer than 5 trades: no SE


def test_hour_rows_aggregation():
    x = pl.DataFrame({"ts": [SG.ms(D, 7) + 1000, SG.ms(D, 7) + 5000, SG.ms(D, 8) + 1], "instrument": ["I"] * 3, "exp_ms": [EXP] * 3, "K": [60000.0] * 3,
                      "cp": [1, 1, 1], "price": [0.01, 0.012, 0.02], "mark": [0.011, 0.0115, 0.02], "iv": [50.0, 51.0, 52.0],
                      "index": [50000.0, 50100.0, 50200.0], "side": [1, -1, 1], "amount": [1.0, 3.0, 1.0]})
    r = SG.hour_rows(x, D, 7).row(0, named=True)
    assert r["n"] == 2 and r["last_mark"] == 0.0115 and r["last_index"] == 50100.0 and r["cp"] == "C"
    assert r["vwap"] == pytest.approx((0.01 + 3 * 0.012) / 4)


def test_markout_signs():
    t0 = SG.ms(D, 12)
    x = pl.DataFrame({"ts": [t0, t0 + 120_000], "instrument": ["I", "I"], "exp_ms": [EXP] * 2, "K": [50000.0] * 2, "cp": [1, 1],
                      "price": [0.0510, 0.0500], "mark": [0.0500, 0.0500], "iv": [50.0, 50.0], "index": [50000.0, 50000.0], "side": [1, -1],
                      "amount": [1.0, 1.0]})
    agg, _ = EX.markouts(D, x, pl.DataFrame(), np.array([0]), np.array([5], np.int8), float("nan"))
    g = agg.filter(pl.col("h") == "1m")
    # print 1: taker buy 1e-3 coin above the mark -> passive half-spread +10 bp; next print same mark and index -> move 0
    assert g["s_es"].sum() == pytest.approx(10.0)
    assert g["n"].sum() == 1
    assert g["s_fee"].sum() == pytest.approx(3.0)
    assert g["s_mk"].sum() == pytest.approx(7.0)


def test_forward_entry_quote_rules():
    tob = pd.DataFrame({"instrument": ["X", "X"], "snap_ts": [pd.Timestamp("2026-12-28 08:01", tz="UTC"), pd.Timestamp("2026-12-28 08:02", tz="UTC")],
                        "bid_price": [0.010, 0.011], "bid_amount": [5.0, 5.0], "ask_price": [0.012, 0.013], "ask_amount": [0.5, 9.0],
                        "index_price": [50000.0, 50000.0], "underlying_price": [50100.0, 50100.0], "mark_iv": [50.0, 50.0], "mark_price": [0.011, 0.012]})
    sell = FW._entry(tob, {"instrument": "X", "q": -1})
    assert sell["status"] == "open" and sell["P0"] == 0.010
    buy = FW._entry(tob, {"instrument": "X", "q": 1})
    assert buy["status"] == "skipped_size"          # first snapshot's ask has < 1 contract
    none = FW._entry(tob.iloc[0:0], {"instrument": "X", "q": 1})
    assert none["status"] == "no_quote"


def test_forward_beta_month_fallback(monkeypatch):
    monkeypatch.setattr(FW.CO, "model", lambda: {"BTC": {"2026-11": {}, "2026-12": {}}})
    assert FW.beta_month("BTC", date(2026, 12, 30)) == date(2026, 12, 30)
    assert FW.beta_month("BTC", date(2027, 3, 2)) == date(2026, 12, 1)


def test_var_names_unique():
    names = {TR.Var(W=w, k=k).name() for w in (15, 60, 240) for k in (0.75, 1.0, 1.5, 2.0)}
    assert len(names) == 12
    assert TR.Var(shift=5).name().endswith("_L5") and TR.Var(flip=True).name().endswith("_flip")
    _ = datetime.now(UTC)
