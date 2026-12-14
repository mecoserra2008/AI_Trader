"""VOLTF data: point-in-time bars for the vol-forecast gate study (block VOLTF, research/hypotheses_pending/VOLTF.yaml).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_data build [--symbols ...]

Universe L (23 crypto perps): 5 m last-price bars from the Bybit public-kline research cache
(data/research/bos/bars/5m, 2022-01-01 .. 2026-11-15 17:55) extended to AS_OF with 5 m bars aggregated from the lake's
flow_3s candles (Lake.read_asof, known_ts <= AS_OF). Each symbol is put on a regular 5 m grid (missing bars stay NaN and
are flagged). 1 h / 4 h rule frames come from research.frame.market_frame (Lake, burn-in, sigma_risk_next).
Universe T (TradFi perps): lake 1 h / 4 h frames only.
Funding (settlement index), open interest (4 h, known_ts) and BTC DVOL (alt_series, known_ts) are read point in time.
Outputs: data/research/voltf/bars/<SYM>_5m.parquet, <SYM>_1h.parquet, <SYM>_4h.parquet, aux/*.parquet.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "voltf"
BARS = OUT / "bars"
AUX = OUT / "aux"
AS_OF = datetime(2026, 12, 13, 21, 0, tzinfo=UTC)
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
START = datetime(2022, 1, 1, tzinfo=UTC)
CACHE_END = datetime(2026, 11, 15, 18, 0, tzinfo=UTC)   # first 5 m bar open NOT in the kline cache
FIVE = 300_000
UNIVERSE_L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
              "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()
D8 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "XRPUSDT", "DOGEUSDT")
UNIVERSE_T = ("PAXGUSDT XAUTUSDT XAUUSDT XAGUSDT CLUSDT BZUSDT TSLAUSDT INTCUSDT GOOGLUSDT AAPLUSDT MSTRUSDT NVDAUSDT "
              "MUUSDT QQQUSDT SOXLUSDT").split()


def refuse_spy(symbols: list[str]) -> list[str]:
    bad = [s for s in symbols if s.upper().startswith("SPY")]
    if bad:
        raise ValueError(f"SPYUSDT is excluded from VOLTF: {bad}")
    return symbols


def segment(ts_ms: np.ndarray) -> np.ndarray:
    """0 = llm_in_sample, 1 = clean_holdout (by decision / entry time)."""
    return (np.asarray(ts_ms) >= int(CUTOFF.timestamp() * 1000)).astype(np.int8)


def group_of(sym: str) -> str:
    if sym in UNIVERSE_T:
        return "T"
    return "D8" if sym in D8 else "ALT"


# ====================================================================== 5 m bars (L)
def _cache_5m(sym: str) -> pl.DataFrame:
    fs = sorted((ROOT / "data" / "research" / "bos" / "bars" / "5m").glob(f"{sym}_20*.parquet"))
    if not fs:
        return pl.DataFrame()
    return (pl.concat([pl.read_parquet(f).select("event_ts", "open", "high", "low", "close") for f in fs], how="vertical_relaxed")
            .unique("event_ts", keep="last").filter((pl.col("event_ts") >= START) & (pl.col("event_ts") < CACHE_END)))


def _flow_5m(sym: str, start: datetime, lake=None) -> pl.DataFrame:
    """5 m OHLC from the lake's 3 s candles (linear), knowable at AS_OF; a 5 m bar is kept only if it closed by AS_OF."""
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    try:
        f = lake.read_asof("flow_3s", AS_OF, symbols=[sym], start=start, end=AS_OF, filters={"category": "linear"},
                           columns=["event_ts", "open", "high", "low", "close"])
    except Exception:  # noqa: BLE001 - no flow table for the symbol
        return pl.DataFrame()
    if f.height == 0:
        return pl.DataFrame()
    g = (f.filter(pl.col("close") > 0).sort("event_ts").with_columns(pl.col("event_ts").dt.truncate("5m").alias("b"))
         .group_by("b").agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.len().alias("n"))
         .filter((pl.col("b") + timedelta(minutes=5) <= AS_OF) & (pl.col("n") >= 20))      # >= 1 min of 3 s candles
         .rename({"b": "event_ts"}).sort("event_ts"))
    return g.select("event_ts", "open", "high", "low", "close")


def build_5m(sym: str, lake=None) -> dict:
    a = _cache_5m(sym)
    if a.height == 0:
        return {"symbol": sym, "skipped": "no cache"}
    b = _flow_5m(sym, CACHE_END, lake)
    d = pl.concat([a, b], how="vertical_relaxed") if b.height else a
    d = d.unique("event_ts", keep="first").sort("event_ts")
    d = d.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                 & (pl.col("low") <= pl.min_horizontal("open", "close")))
    # listing burn-in as research.frame.market_frame (first bar marks the listing)
    first = d["event_ts"].min()
    burn = 30 if first.year >= 2023 and first > START + timedelta(days=1) else (14 if first > START + timedelta(days=1) else 0)
    d = d.filter(pl.col("event_ts") >= first + timedelta(days=burn))
    BARS.mkdir(parents=True, exist_ok=True)
    d.write_parquet(BARS / f"{sym}_5m.parquet")
    return {"symbol": sym, "rows": d.height, "first": str(d["event_ts"].min()), "last": str(d["event_ts"].max()), "flow_rows": b.height}


def grid_5m(sym: str, t0_ms: int, n: int) -> dict[str, np.ndarray]:
    """The symbol's 5 m bars on the common regular grid [t0, t0 + n*5m): arrays of length n, NaN where missing."""
    d = pl.read_parquet(BARS / f"{sym}_5m.parquet")
    ms = d["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    idx = (ms - t0_ms) // FIVE
    ok = (idx >= 0) & (idx < n) & ((ms - t0_ms) % FIVE == 0)
    out = {}
    for k in ("open", "high", "low", "close"):
        x = np.full(n, np.nan)
        x[idx[ok]] = d[k].to_numpy()[ok]
        out[k] = x
    return out


def common_grid() -> tuple[int, int]:
    t0 = int(START.timestamp() * 1000)
    n = int((int(AS_OF.timestamp() * 1000) - t0) // FIVE)
    return t0, n


# ====================================================================== rule frames
def build_frames(sym: str, lake=None) -> dict:
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    out = {}
    for fq in ("1h", "4h"):
        f = market_frame(sym, fq, AS_OF, lake=lake, funding=False, oi=False)
        if f.height == 0:
            continue
        f = f.select("event_ts", "close_ts", "open", "high", "low", "close", "ret", "sigma_next", "sigma_risk_next", "turnover")
        f.write_parquet(BARS / f"{sym}_{fq}.parquet")
        out[fq] = f.height
    return out


def build_aux(symbols: list[str], lake=None) -> dict:
    """Funding settlements, 4 h open interest (with known_ts) and BTC/ETH DVOL (known_ts), point in time at AS_OF."""
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    AUX.mkdir(parents=True, exist_ok=True)
    fu = lake.read_asof("funding", AS_OF, symbols=symbols, filters={"venue": "bybit"}, columns=["symbol", "event_ts", "rate", "known_ts"])
    fu.write_parquet(AUX / "funding.parquet")
    oi = lake.read_asof("open_interest", AS_OF, symbols=symbols, filters={"venue": "bybit", "interval": "4h"},
                        columns=["symbol", "event_ts", "open_interest", "known_ts"])
    oi.write_parquet(AUX / "oi.parquet")
    dv = lake.read_asof("alt_series", AS_OF, symbols=["BTC", "ETH"], filters={"series_id": "dvol_close"},
                        columns=["entity", "event_ts", "value", "known_ts"])
    dv.write_parquet(AUX / "dvol.parquet")
    return {"funding": fu.height, "oi": oi.height, "dvol": dv.height}


def funding_index(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """(settlement ms, cumulative rate with a leading 0) as stress.funding_index."""
    f = pl.read_parquet(AUX / "funding.parquet").filter(pl.col("symbol") == sym).unique("event_ts", keep="last").sort("event_ts")
    ts = f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    return ts, np.concatenate([[0.0], np.cumsum(np.nan_to_num(f["rate"].cast(pl.Float64).to_numpy()))])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--symbols", nargs="*")
    a = ap.parse_args(argv)
    from ai_trader.storage.lake import Lake

    lake = Lake()
    L = refuse_spy(a.symbols or UNIVERSE_L)
    T = refuse_spy([s for s in (a.symbols or UNIVERSE_T) if s in UNIVERSE_T])
    log = {}
    for s in L:
        if s in UNIVERSE_T:
            continue
        log[s] = build_5m(s, lake)
        log[s]["frames"] = build_frames(s, lake)
        print(json.dumps(log[s], default=str), flush=True)
    for s in T:
        log[s] = {"frames": build_frames(s, lake)}
        print(s, log[s], flush=True)
    log["_aux"] = build_aux(list(UNIVERSE_L) + list(UNIVERSE_T), lake)
    (OUT / "data_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
