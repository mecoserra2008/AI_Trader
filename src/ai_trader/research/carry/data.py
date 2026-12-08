"""CARRY data: Bybit PUBLIC v5 market data (no keys, <= 5 req/s) and the hourly panel the simulator runs on.

    uv run python -m ai_trader.research.carry.data fetch-spot     # spot 1h klines for universe L -> raw/spot_1h/<SYM>.parquet

Sources
  backtest  perp 1h bars (price_type last), funding and open interest 4h from the lake (Lake.read_asof, point in time);
            spot 1h klines from the public endpoint (the lake holds no spot bars), cached under data/research/carry/raw.
  forward   everything from the public endpoints (forward.py keeps its own cache), so the paper runner does not depend on
            lake ingestion.

Point in time: a 1h bar is identified by its open time; it is known at open + 1h. A funding row is known at its settlement
time. Open interest snapshots are known at their timestamp.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "carry"
RAW = OUT / "raw"
BASE = "https://api.bybit.com"
UA = {"User-Agent": "AI_Trader-research/0.1 (public market data)"}
H_MS, DAY_MS = 3_600_000, 86_400_000
MIN_GAP_S = 0.21  # <= 5 requests per second

UNIVERSE = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
            "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()
FORBIDDEN = {"SPYUSDT"}
SPOT_FROM = datetime(2021, 1, 1, tzinfo=UTC)

_last = [0.0]
_lock = threading.Lock()


def _pace() -> None:
    """Global pacing across threads: request starts are >= MIN_GAP_S apart (<= 5 req/s)."""
    with _lock:
        gap = MIN_GAP_S - (time.time() - _last[0])
        if gap > 0:
            time.sleep(gap)
        _last[0] = time.time()


def _get(path: str, params: dict) -> dict:
    """GET a public v5 endpoint, paced at <= 5 req/s, retried on rate limits / network errors."""
    if params.get("symbol") in FORBIDDEN:
        raise ValueError("SPYUSDT is excluded from every CARRY request")
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    for k in range(6):
        _pace()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                js = json.loads(r.read().decode())
            if js.get("retCode") == 0:
                return js["result"]
            if js.get("retCode") in (10006, 10016):  # rate limit / server busy
                time.sleep(2 + 2 * k)
                continue
            raise RuntimeError(f"{url}: {js.get('retCode')} {js.get('retMsg')}")
        except (OSError, ValueError) as e:  # noqa: PERF203
            if k == 5:
                raise RuntimeError(f"failed {url}: {e}") from e
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"failed {url}")


KCOLS = ["ts", "open", "high", "low", "close", "volume", "turnover"]


def klines(category: str, sym: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Closed-or-forming 1h bars with open time in [start_ms, end_ms). Bybit returns newest first, <= 1000 per call."""
    rows: list[list] = []
    cur = start_ms
    while cur < end_ms:
        stop = min(cur + 1000 * H_MS, end_ms) - 1
        res = _get("/v5/market/kline", {"category": category, "symbol": sym, "interval": "60", "start": cur, "end": stop, "limit": 1000})
        rows += res.get("list", [])
        cur += 1000 * H_MS
    if not rows:
        return pl.DataFrame(schema={c: (pl.Int64 if c == "ts" else pl.Float64) for c in KCOLS})
    d = pl.DataFrame([[int(r[0]), *map(float, r[1:7])] for r in rows], schema=KCOLS, orient="row")
    return d.unique("ts", keep="last").filter((pl.col("ts") >= start_ms) & (pl.col("ts") < end_ms)).sort("ts")


def funding_history(sym: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Realised funding (ts = settlement time, rate) in [start_ms, end_ms], paging backwards (<= 200 per call)."""
    out: list[tuple[int, float]] = []
    end = end_ms
    while end > start_ms:
        res = _get("/v5/market/funding/history", {"category": "linear", "symbol": sym, "startTime": start_ms, "endTime": end, "limit": 200})
        lst = res.get("list", [])
        if not lst:
            break
        out += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in lst]
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if len(lst) < 200 or oldest <= start_ms:
            break
        end = oldest - 1
    if not out:
        return pl.DataFrame(schema={"ts": pl.Int64, "rate": pl.Float64})
    return pl.DataFrame(out, schema=["ts", "rate"], orient="row").unique("ts").sort("ts")


def open_interest(sym: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Open interest 4h snapshots (ts, oi in base units) in [start_ms, end_ms]."""
    out: list[tuple[int, float]] = []
    cursor = None
    for _ in range(200):
        p = {"category": "linear", "symbol": sym, "intervalTime": "4h", "startTime": start_ms, "endTime": end_ms, "limit": 200}
        if cursor:
            p["cursor"] = cursor
        res = _get("/v5/market/open-interest", p)
        lst = res.get("list", [])
        out += [(int(x["timestamp"]), float(x["openInterest"])) for x in lst]
        cursor = res.get("nextPageCursor")
        if not lst or not cursor:
            break
    if not out:
        return pl.DataFrame(schema={"ts": pl.Int64, "oi": pl.Float64})
    return pl.DataFrame(out, schema=["ts", "oi"], orient="row").unique("ts").sort("ts")


def tickers(category: str) -> dict[str, dict]:
    return {x["symbol"]: x for x in _get("/v5/market/tickers", {"category": category}).get("list", []) if x["symbol"] not in FORBIDDEN}


# ====================================================================== spot cache (backtest)


def spot_path(sym: str) -> Path:
    return RAW / "spot_1h" / f"{sym}.parquet"


def fetch_spot(syms: list[str] | None = None, end: datetime | None = None, log=print, workers: int = 4) -> dict[str, int]:
    """Incremental: fetch spot 1h klines from SPOT_FROM (or the cached tail) to `end` (default now, floored to the hour).
    Symbols run in a small thread pool (network latency bound); the global pacer keeps <= 5 req/s."""
    from concurrent.futures import ThreadPoolExecutor

    end = end or datetime.now(UTC)
    end_ms = int(end.timestamp() * 1000) // H_MS * H_MS

    def one(s: str) -> tuple[str, int]:
        p = spot_path(s)
        p.parent.mkdir(parents=True, exist_ok=True)
        old = pl.read_parquet(p) if p.is_file() else None
        start = int(old["ts"].max()) + H_MS if old is not None and old.height else int(SPOT_FROM.timestamp() * 1000)
        new = klines("spot", s, start, end_ms)
        d = pl.concat([old, new]) if old is not None else new
        d = d.unique("ts", keep="last").sort("ts")
        d.write_parquet(p, compression="zstd")
        log(f"{s}: +{new.height} -> {d.height} bars, first {datetime.fromtimestamp(d['ts'].min() / 1000, UTC) if d.height else None}")
        return s, d.height

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(one, syms or UNIVERSE))


# ====================================================================== the hourly panel


@dataclass
class Panel:
    """Aligned hourly arrays (T hours x K names). Row h = the 1h bar opening at t0 + h; its close is known at t0 + h + 1."""
    syms: list[str]
    t0: int  # ms, open time of row 0
    perp_c: np.ndarray  # forward-filled closes (marking)
    perp_h: np.ndarray
    perp_turn: np.ndarray
    spot_c: np.ndarray
    spot_turn: np.ndarray
    fund: dict[str, tuple[np.ndarray, np.ndarray]]  # sym -> (settlement ms, rate)
    oi: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # sym -> (ms, oi)
    perp_age: np.ndarray | None = None  # hours since the last real bar (entries need <= FRESH_H)
    spot_age: np.ndarray | None = None
    spot_first: dict[str, int] = field(default_factory=dict)
    perp_first: dict[str, int] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.perp_c.shape[0]

    def row_of(self, ms: int) -> int:
        return int((ms - self.t0) // H_MS)

    def ms_of(self, row: int) -> int:
        return self.t0 + row * H_MS


def _grid(frames: dict[str, pl.DataFrame], t0: int, T: int, col: str) -> np.ndarray:
    """(T, K) array of `col` on the hour grid (NaN where a name has no bar)."""
    K = len(frames)
    A = np.full((T, K), np.nan)
    for j, d in enumerate(frames.values()):
        if d is None or not d.height:
            continue
        r = ((d["ts"].to_numpy() - t0) // H_MS).astype(np.int64)
        ok = (r >= 0) & (r < T)
        A[r[ok], j] = d[col].to_numpy().astype(float)[ok]
    return A


def ffill_age(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward-filled copy of A and the age in hours of each value (0 = a real bar; large before the first bar)."""
    T, K = A.shape
    idx = np.where(np.isfinite(A), np.arange(T)[:, None], -1)
    idx = np.maximum.accumulate(idx, axis=0)
    F = np.where(idx >= 0, A[np.maximum(idx, 0), np.arange(K)[None, :]], np.nan)
    age = np.where(idx >= 0, np.arange(T)[:, None] - idx, 10**9)
    return F, age


def assemble(perp: dict[str, pl.DataFrame], spot: dict[str, pl.DataFrame], fund: dict[str, pl.DataFrame],
             oi: dict[str, pl.DataFrame] | None, end_ms: int, t0: int | None = None) -> Panel:
    """perp / spot: sym -> (ts, high, close, turnover) closed 1h bars; fund: sym -> (ts, rate); oi: sym -> (ts, oi)."""
    syms = list(perp)
    firsts = [int(d["ts"].min()) for d in perp.values() if d is not None and d.height]
    t0 = t0 if t0 is not None else min(firsts) // H_MS * H_MS
    T = int((end_ms - t0) // H_MS)
    spot = {s: spot.get(s) for s in syms}
    P = Panel(syms=syms, t0=t0,
              perp_c=_grid(perp, t0, T, "close"), perp_h=_grid(perp, t0, T, "high"), perp_turn=_grid(perp, t0, T, "turnover"),
              spot_c=_grid(spot, t0, T, "close"), spot_turn=_grid(spot, t0, T, "turnover"),
              fund={s: (fund[s]["ts"].to_numpy().astype(np.int64), fund[s]["rate"].to_numpy().astype(float)) for s in syms if s in fund},
              oi={s: (oi[s]["ts"].to_numpy().astype(np.int64), oi[s]["oi"].to_numpy().astype(float)) for s in syms if oi and s in oi},
              spot_first={s: int(d["ts"].min()) for s, d in spot.items() if d is not None and d.height},
              perp_first={s: int(d["ts"].min()) for s, d in perp.items() if d is not None and d.height})
    P.perp_c, P.perp_age = ffill_age(P.perp_c)
    P.spot_c, P.spot_age = ffill_age(P.spot_c)
    # the perp high is missing on a filled hour: fall back to the close (no intrabar information)
    P.perp_h = np.where(np.isfinite(P.perp_h), P.perp_h, P.perp_c)
    P.perp_turn = np.nan_to_num(P.perp_turn)
    P.spot_turn = np.nan_to_num(P.spot_turn)
    return P


def lake_panel(as_of: datetime, syms: list[str] | None = None) -> Panel:
    """Backtest panel: lake perp bars, funding and OI (point in time at as_of) + the cached public spot klines."""
    from ai_trader.research import port_study as PS
    from ai_trader.storage.lake import Lake

    PS._cap_duckdb()
    lake = Lake()
    syms = syms or UNIVERSE
    as_ms = int(as_of.timestamp() * 1000)
    perp, spot = {}, {}
    for s in syms:
        b = lake.bars(s, "1h", as_of).filter(pl.col("close_ts") <= as_of).sort("event_ts")
        perp[s] = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "high", "close", "turnover").unique("ts", keep="last").sort("ts")
        p = spot_path(s)
        if p.is_file():
            sp = pl.read_parquet(p).filter(pl.col("ts") + H_MS <= as_ms)
            spot[s] = sp.select("ts", "high", "close", "turnover")
    f = lake.read_asof("funding", as_of, symbols=syms, filters={"venue": "bybit"}).select("symbol", "event_ts", "rate")
    fund = {s: (f.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
                .select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("rate").cast(pl.Float64))) for s in syms}
    o = lake.read_asof("open_interest", as_of, symbols=syms, filters={"venue": "bybit", "interval": "4h"}).select("symbol", "event_ts", "open_interest")
    oi = {s: (o.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
              .select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("open_interest").cast(pl.Float64).alias("oi"))) for s in syms}
    return assemble(perp, spot, fund, oi, as_ms // H_MS * H_MS)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="carry.data")
    ap.add_argument("cmd", choices=["fetch-spot"])
    ap.add_argument("--end", default=None)
    a = ap.parse_args(argv)
    end = datetime.fromisoformat(a.end).astimezone(UTC) if a.end else None
    fetch_spot(end=end, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    sys.exit(main())
