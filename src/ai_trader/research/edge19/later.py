"""EDGE19 IP-1 later reads (frozen at the premise commit; registered before any 2027 data).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge19.later venue | stop

OVL-VENUE-SWITCH-L: the parent's rule and cell on calendar 2027. CME rows from data/research/trendsr/forward/raw/BTC_F.parquet (the
trendsr_fwd loop's daily refresh of yfinance BTC=F), the lake's Bybit BTCUSDT 1h LAST bars and funding as of the read time; panel,
decisions, savings and costs exactly as venue.build; intervals and cost events dated in [2027-01-01, 2028-01-01); one clean_holdout
cell (month bootstrap 10,000, seed SEED + 901, and CR1 t). Refuses before 2028-01-10. Inconclusive (data-failed) when the CME file's
last row is before 2027-12-20 or fewer than 150 intervals exist; inconclusive (no test possible) when the rule holds no CME month.

OVL-STOP44-WS16-L: spec A on the lake's Bybit universe-L bars (frames as of 2027-07-06 00:00 UTC, the 4h stop sigma forced to
robust_bc as STOPBN; 1h paths from 2026-06-01), walked at stop_k_ 4.0 and 4.4; entries in [2027-01-04, 2027-06-28); D and the block
label-swap randomisation test at 30-day blocks (10,000 swaps, seed SEED + 902). Refuses before 2027-07-13. Inconclusive
(data-failed) when fewer than 100 trades per arm exist or BTCUSDT has no 1h bar opening on or after 2027-07-05.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

V_READ_ON = datetime(2028, 1, 10, tzinfo=UTC)
S_READ_ON = datetime(2027, 7, 13, tzinfo=UTC)
S_AS_OF = datetime(2027, 7, 6, tzinfo=UTC)
S_WIN = (int(datetime(2027, 1, 4, tzinfo=UTC).timestamp() * 1000), int(datetime(2027, 6, 28, tzinfo=UTC).timestamp() * 1000))
S_BLOCK = 30
PINS = ("ai_trader.research.edge19.common", "ai_trader.research.edge19.venue", "ai_trader.research.edge19.stop",
        "ai_trader.research.edge19.later", "ai_trader.research.futcarry.data", "ai_trader.research.futcarry.common", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def read_venue(now: datetime | None = None, record: bool = False) -> dict:
    import polars as pl

    from ai_trader.research.futcarry import common as FC
    from ai_trader.research.futcarry import data as FD

    from . import venue as V

    now = now or datetime.now(UTC)
    if now < V_READ_ON:
        raise SystemExit(f"OVL-VENUE-SWITCH-L reads on or after {V_READ_ON:%Y-%m-%d}")
    c = FD.cme(FC.BTC_F_FWD)
    lk = FD._lake()
    b = lk.bars(FC.PERP, "1h", now).select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").cast(pl.Float64)).unique("ts", keep="last").sort("ts")
    bars = (b["ts"].to_numpy().astype(np.int64) + FC.H1, b["close"].to_numpy())
    f = lk.read_asof("funding", now, symbols=[FC.PERP], filters={"venue": "bybit"}).select("event_ts", "rate").unique("event_ts", keep="last").sort("event_ts")
    ft, fr = f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f["rate"].cast(pl.Float64).to_numpy()
    I = {"panel": FD.panel((15, 0), bars=bars, cme_df=c), "ft": ft, "fr": fr}
    bb = V.build(I)
    ds_iv = I["panel"]["ds"].to_numpy()[bb["iv"]["i"]]
    m = (ds_iv >= C.V_LATER[0]) & (ds_iv < C.V_LATER[1])
    ds_c = V.ds_of_ms(bb["cost_t"]) if len(bb["cost_t"]) else np.zeros(0, dtype=object)
    mc = (ds_c >= C.V_LATER[0]) & (ds_c < C.V_LATER[1]) if len(ds_c) else np.zeros(0, bool)
    _, num, den = C.v_month_sums(bb["saving"][m], bb["iv"]["e"][m], bb["iv"]["t1"][m], bb["cost_t"][mc], bb["cost_c"][mc])
    dm = (bb["dec"]["ds"] >= C.V_LATER[0]) & (bb["dec"]["ds"] < C.V_LATER[1])
    cme_months = int(bb["state"][dm].sum())
    last = str(c["date"].max())
    ok = bool(last >= "2027-12-20" and m.sum() >= 150)
    cell = C.v_cell(num, den, C.SEED + 901) if (ok and cme_months > 0) else {"pass": False, "contra": False, "months": int(len(num))}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": "OVL-VENUE-SWITCH-L", "last_cme_row": last, "data_ok": ok, "cme_months": cme_months, "cell": cell, "verdict": v, "pins": pins()}
    if record:
        C.record("OVL-VENUE-SWITCH-L", "clean_holdout", v, {**cell, "data_ok": ok, "cme_months": cme_months, "last_cme_row": last}, note="EDGE19 later read (edge19.later.read_venue)")
    return out


def bybit_stream(as_of: datetime = S_AS_OF) -> dict:
    """killmon.stopcap.load_stream_per_symbol's pipeline with the frame instant as_of (lake Bybit universe-L, robust_bc stop sigma)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame
    from ai_trader.risk import sigma as SG
    from ai_trader.storage.lake import Lake

    lk = Lake()
    out = {"symbols": [], "data": {}, "last_1h": {}}
    for s in TS.UNIVERSE_L:
        b1 = lk.read_asof("bars", as_of, symbols=[s], start=datetime(2026, 6, 1, tzinfo=UTC), filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        if b1.height == 0:
            continue
        tok = SG._FORCE_RBC.set(True)
        try:
            f4 = market_frame(s, "4h", as_of, funding=False, oi=False, lake=lk)
        finally:
            SG._FORCE_RBC.reset(tok)
        if f4.height == 0:
            continue
        sg = TS.signals_from_frame(s, f4, as_of)
        if not sg.warm:
            continue
        out["symbols"].append(s)
        out["last_1h"][s] = int(b1["event_ts"].max().timestamp() * 1000)
        out["data"][s] = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sg.s["zoo_ew"], "path": TS._path_from_bars(b1)}
    return out


def read_stop(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    from . import stop as S

    now = now or datetime.now(UTC)
    if now < S_READ_ON:
        raise SystemExit(f"OVL-STOP44-WS16-L reads on or after {S_READ_ON:%Y-%m-%d}")
    st = bybit_stream()
    costs = TS._costs()
    a0, a1 = S.walk_arm(st, C.S_K0, costs), S.walk_arm(st, C.S_K1, costs)
    m0 = (a0["entry_ms"] >= S_WIN[0]) & (a0["entry_ms"] < S_WIN[1])
    m1 = (a1["entry_ms"] >= S_WIN[0]) & (a1["entry_ms"] < S_WIN[1])
    P = C.paired_day_sums(C.day_index(a0["entry_ms"][m0]), a0["R"][m0], C.day_index(a1["entry_ms"][m1]), a1["R"][m1])
    M = C.block_sums(P, C.block_ids(P["day"], S_BLOCK, S_WIN[0] // C.DAY))
    btc_ok = st["last_1h"].get("BTCUSDT", 0) >= int(datetime(2027, 7, 5, tzinfo=UTC).timestamp() * 1000)
    ok = bool(m0.sum() >= 100 and m1.sum() >= 100 and btc_ok)
    cell = C.flip_test(M, np.random.default_rng(C.SEED + 902)) if ok else {"pass": False, "contra": False}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": "OVL-STOP44-WS16-L", "data_ok": ok, "n0": int(m0.sum()), "n1": int(m1.sum()), "symbols": st["symbols"], "cell": cell, "verdict": v, "pins": pins()}
    if record:
        C.record("OVL-STOP44-WS16-L", "clean_holdout", v, {**cell, "data_ok": ok, "n0": out["n0"], "n1": out["n1"]}, note="EDGE19 later read (edge19.later.read_stop)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"venue": read_venue, "stop": read_stop}[part]())
