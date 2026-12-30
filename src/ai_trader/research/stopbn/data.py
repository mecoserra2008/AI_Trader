"""STOPBN streams: WS16 spec A (trend_zoo_ew) signals on Binance 4h bars and Binance 1h paths, one symbol at a time.

bn_stream() returns GATEAUD's stream layout ({"symbols", "data": {sym: close_ms, close, sigma, s, path}}) for universe L
(agent.trend_sleeves.UNIVERSE_L) on Binance USD-M:
  1h bars   vovrep.data.bn_bars(sym, screen=True): casclong/bn1h main file + bn1h_refresh bars after its last bar, bars opening
            before 2026-12-28, filler runs of >= 3 h removed (frozen reader; refresh files supersede by extension only).
  4h frame  cryeq.cap._Stand (read-only Lake stand-in: complete 4h bars on 00/04/.. UTC from those 1h bars) ->
            research.frame.market_frame(sym, '4h', AS_OF, funding=False, oi=False), the stop sigma forced to robust_bc (the
            spec in force at AS_OF; forcing it keeps the Bybit 5m HAR store out of a Binance frame).
  signals   agent.trend_sleeves.signals_from_frame (zoo_ew, stop sigma = sigma_risk_next); the signal is masked (NaN -> no
            entry) on the first lookback_bars() closes, so no entry is taken before the zoo is warm.
  paths     agent.trend_sleeves._path_from_bars on the same 1h bars.
Caveats (disclosed): bn1h is survivor-selected (perps listed at the relx download), 3 of the 23 universe-L perps (TRX, ATOM,
ETC) are absent, filler bars are removed (4h bars with a removed hour are dropped, so a few 4h gaps exist), Binance 4h closes
use the same boundaries as Bybit's.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C


def bn_bars_1h(sym: str) -> tuple[pl.DataFrame, dict]:
    """ts (open, ms), o, h, l, c, v, turnover from the frozen bn1h reader (screened)."""
    from ai_trader.research.vovrep.data import bn_bars

    raw, info = bn_bars(sym, screen=True)
    if raw.height == 0:
        return pl.DataFrame(), info
    b1 = raw.select(pl.col("ts").cast(pl.Int64), pl.col("open").cast(pl.Float64).alias("o"), pl.col("high").cast(pl.Float64).alias("h"),
                    pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"),
                    (pl.col("qv").cast(pl.Float64).fill_null(0.0) / pl.col("close").cast(pl.Float64)).alias("v"),
                    pl.col("qv").cast(pl.Float64).fill_null(0.0).alias("turnover")).sort("ts").unique("ts", keep="last").sort("ts")
    return b1, info


def frame_4h(sym: str, b1: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.research.cryeq.cap import _Stand
    from ai_trader.research.frame import market_frame
    from ai_trader.risk import sigma as SG

    st = _Stand(b1)
    tok = SG._FORCE_RBC.set(True)
    try:
        return market_frame(sym, "4h", C.AS_OF, funding=False, oi=False, lake=st)
    finally:
        SG._FORCE_RBC.reset(tok)


def path_1h(b1: pl.DataFrame) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    tz = pl.Datetime("ms", "UTC")
    b = b1.select(pl.col("ts").cast(tz).alias("event_ts"), pl.col("o").alias("open"), pl.col("h").alias("high"), pl.col("l").alias("low"),
                  pl.col("c").alias("close"))
    return TS._path_from_bars(b)


def bn_stream(symbols: list[str] | None = None, keep_frames: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    out: dict = {"symbols": [], "data": {}, "info": {}, "frames": {}}
    lb = TS.lookback_bars()
    for s in symbols or list(TS.UNIVERSE_L):
        if not (C.ROOT / "data" / "research" / "casclong" / "bn1h" / f"{s}.parquet").exists():
            out["info"][s] = {"absent": True}
            continue
        b1, info = bn_bars_1h(s)
        if b1.height == 0:
            out["info"][s] = {"absent": True}
            continue
        f4 = frame_4h(s, b1)
        sg = TS.signals_from_frame(s, f4, C.AS_OF)
        if not sg.warm:
            out["info"][s] = {**info, "warm": False}
            continue
        sv = np.asarray(sg.s["zoo_ew"], float).copy()
        sv[:lb] = np.nan
        out["symbols"].append(s)
        out["data"][s] = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": path_1h(b1),
                          "first_warm_ms": int(sg.close_ms[lb]) if len(sg.close_ms) > lb else None}
        out["info"][s] = {**info, "warm": True, "bars_4h": int(f4.height), "first_warm": C.iso(out["data"][s]["first_warm_ms"]),
                          "data_max_ts": sg.data_max_ts}
        if keep_frames:
            out["frames"][s] = f4.select("close_ts", "close")
        del b1, f4
    return out
