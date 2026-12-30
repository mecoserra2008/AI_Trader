"""MEC-STOPCAP-BN-L (IP-1 later read of MEC-STOPCAP-BN; frozen here, read on or after 2027-07-13 00:00 UTC).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stopbn.later read

Design (unchanged from MEC-STOPCAP-BN): universe L on Binance USD-M, 1h bars = bn1h main + refresh files as on disk at the
read (stresscorr.data.read_bn1h, filler runs removed by stresscorr.data.valid_bars), bars opening before 2027-07-06; the same
stand-in / market_frame / signals pipeline as stopbn.data (frames as of 2027-07-06 00:00 UTC). stopbn.core.era_replay from
2027-01-04 00:00 UTC (flat, 4.0 prior) to Monday 2027-06-28 00:00 UTC ('exit', floor 0.05); the cap at 2027-06-28 and the
entry-day bootstrap (B 2,000, seed SEED + 901). Supports iff lb90 > 4.0; contradicts iff ub90 < 4.0; inconclusive otherwise,
or data-failed when BTCUSDT has no bar opening on or after 2027-07-05 or fewer than 30 winners exist. Refuses before READ_ON.
Needs a user-approved refresh of the Binance 1m klines / bn1h through 2027-07-05 (no download is made by this code).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import core as K

WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
DATA_END = C.ms(2027, 7, 6)
READ_AS_OF = datetime(2027, 7, 6, tzinfo=UTC)
READ_ON = datetime(2027, 7, 13, tzinfo=UTC)
LAST_REQUIRED = C.ms(2027, 7, 5)
MIN_WIN = 30


def stream_until(end_ms: int = DATA_END, as_of: datetime = READ_AS_OF) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.cryeq.cap import _Stand
    from ai_trader.research.frame import market_frame
    from ai_trader.research.stresscorr.data import read_bn1h, valid_bars
    from ai_trader.risk import sigma as SG

    from . import data as D

    out: dict = {"symbols": [], "data": {}, "last_ms": {}}
    lb = TS.lookback_bars()
    for s in TS.UNIVERSE_L:
        if not (C.ROOT / "data" / "research" / "casclong" / "bn1h" / f"{s}.parquet").exists():
            continue
        raw, _ = read_bn1h(s)
        raw = raw.filter(pl.col("ts") < end_ms)
        if raw.height == 0:
            continue
        raw = raw.filter(pl.Series(valid_bars(raw)))
        out["last_ms"][s] = int(raw["ts"].max())
        b1 = raw.select(pl.col("ts").cast(pl.Int64), pl.col("open").cast(pl.Float64).alias("o"), pl.col("high").cast(pl.Float64).alias("h"),
                        pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"),
                        (pl.col("qv").cast(pl.Float64).fill_null(0.0) / pl.col("close").cast(pl.Float64)).alias("v"),
                        pl.col("qv").cast(pl.Float64).fill_null(0.0).alias("turnover")).sort("ts").unique("ts", keep="last").sort("ts")
        tok = SG._FORCE_RBC.set(True)
        try:
            f4 = market_frame(s, "4h", as_of, funding=False, oi=False, lake=_Stand(b1))
        finally:
            SG._FORCE_RBC.reset(tok)
        sg = TS.signals_from_frame(s, f4, as_of)
        if not sg.warm:
            continue
        sv = np.asarray(sg.s["zoo_ew"], float).copy()
        sv[:lb] = np.nan
        out["symbols"].append(s)
        out["data"][s] = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": D.path_1h(b1)}
    return out


def read() -> dict:
    if datetime.now(UTC) < READ_ON:
        raise SystemExit(f"MEC-STOPCAP-BN-L: refuses before {READ_ON.isoformat()}")
    st = stream_until()
    res: dict = {"id": "MEC-STOPCAP-BN-L", "symbols": st["symbols"], "window": [C.iso(WIN[0]), C.iso(WIN[1])]}
    if st["last_ms"].get("BTCUSDT", 0) < LAST_REQUIRED:
        res |= {"verdict": "inconclusive", "data_failed": "BTCUSDT bars end before 2027-07-05"}
        C.save("later_read.json", res)
        return res
    rp = K.era_replay(st, WIN[0], WIN[1], "exit", C.FLOOR)
    w = rp["final"]["winners"]
    bt = K.boot_days(np.asarray([x["mae_sigma"] for x in w], float), np.asarray([x["entry_ms"] for x in w], np.int64), C.FLOOR, seed=C.SEED + 901)
    v = K.era_verdict(bt)
    res |= {"boot": bt, "path_cap": rp["path"][-1]["cap"], "monday": C.iso(rp["final"]["monday_ms"]),
            "verdict": "inconclusive" if bt["n"] < MIN_WIN else ("supports" if v["pass"] else "contradicts" if v["contra"] else "inconclusive"),
            "data_failed": f"fewer than {MIN_WIN} winners" if bt["n"] < MIN_WIN else None}
    C.save("later_read.json", res)
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["read"]:
        print(read())
