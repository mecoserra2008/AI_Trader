"""MEC-CMEPERP-CARRY-L (frozen at the premise commit): the parent's statistic on calendar 2027.

Panel as the parent's (15:00 CT, Bybit 1h LAST close, roll across the CME last trading day, D-CME-ROLL's validity rule), with
the CME rows from data/research/trendsr/forward/raw/BTC_F.parquet (the trendsr_fwd loop's daily refresh of the same yfinance
BTC=F series) and the lake's Bybit BTCUSDT 1h bars and funding as of the read time. Intervals whose end falls in [2027-01-01,
2028-01-01); one clean_holdout cell (month-cluster bootstrap 10,000 draws, seed SEED + 901). Refuses before 2028-01-10.
Inconclusive (data-failed) when the CME file's last row is before 2027-12-20 or fewer than 150 intervals exist.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import data as D


def read(now_ms: int | None = None, record: bool = False) -> dict:
    now = datetime.fromtimestamp(now_ms / 1000, UTC) if now_ms is not None else datetime.now(UTC)
    if now < datetime.fromisoformat(C.LATER_READ).replace(tzinfo=UTC):
        raise SystemExit(f"MEC-CMEPERP-CARRY-L reads on or after {C.LATER_READ}")
    import polars as pl

    c = D.cme(C.BTC_F_FWD)
    lk = D._lake()
    step = C.H1
    b = lk.bars(C.PERP, "1h", now).select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").cast(pl.Float64)).unique("ts", keep="last").sort("ts")
    bars = (b["ts"].to_numpy().astype(np.int64) + step, b["close"].to_numpy())
    f = lk.read_asof("funding", now, symbols=[C.PERP], filters={"venue": "bybit"}).select("event_ts", "rate").unique("event_ts", keep="last").sort("event_ts")
    ft, fr = f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f["rate"].cast(pl.Float64).to_numpy()
    p = D.panel((15, 0), bars=bars, cme_df=c)
    t = p["t"].to_numpy()
    iv = C.carry_intervals(t, p["x"].to_numpy(), D.contract_id(p["E"].to_list()), p["valid"].to_numpy(), ft, fr)
    ds = p["ds"].to_numpy()[iv["i"]]
    m = (ds >= C.LATER[0]) & (ds < C.LATER[1])
    last = str(c["date"].max())
    ok = bool(last >= "2027-12-20" and m.sum() >= 150)
    cell = C.cell(iv["c"][m], iv["e"][m], iv["t1"][m], C.SEED + 901) if ok else {"pass": False, "contra": False, "n": int(m.sum())}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": "MEC-CMEPERP-CARRY-L", "last_cme_row": last, "data_ok": ok, "cell": cell, "verdict": v}
    if record:
        C.record("MEC-CMEPERP-CARRY-L", "clean_holdout", v, {**cell, "data_ok": ok, "last_cme_row": last}, note="FUTCARRY later read (futcarry.later.read)")
    return out
