"""DCXT Part B: BlackBull CFD ticks (cTrader export) -> session-aware mid-price bars with real bid/ask spread statistics.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_ticks status            -> which symbols are complete
    ... build NAS100 [--force]                                                               -> data/research/dcxt/bars/NAS100/<tf>.parquet
    ... extract NAS100 --file "<extract.csv>"     (headerless date,time,bid,ask; read in place, never modified)

Input: data/raw/blackbull_ticks/<SYMBOL>/<yyyyMMdd>.csv, header time_utc,bid,ask (UTC, ms), written by the user's read-only
cBot (scripts/ctrader/TickExporter.cs). Registered rules (research/hypotheses_pending/DCXT.yaml):
  * a file modified < 2 min ago is never read (still being written); a symbol is complete when nothing changed for 10 min;
  * duplicate (time, bid, ask) rows are dropped (the exporter appends on re-runs); crossed or non-positive quotes dropped;
  * a session gap = no tick for > 15 min; every in-session UTC minute gets a 1m mid bar (a minute without ticks carries the
    last mid, volume 0); 5m / 15m / 1h / 4h are UTC-aligned buckets kept only if every minute is in session (bars never
    span a gap);
  * per bar: hs_fill = relative half-spread of the bar's first quote (what a market order sent at the previous close meets),
    hs_med / hs_p90 = median / p90 half-spread (per-minute exact; higher timeframes: median of minute medians, p90 of
    minute p90s), spread_med_bp / spread_p90_bp (full spread, bp) for reporting; comm6 = $3 per lot per side / (contract
    size x price) for the C6 commission variant (assumed sizes below).
Low memory: one daily file at a time -> per-minute aggregates; ticks are never held for more than one day.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
TICKS = ROOT / "data" / "raw" / "blackbull_ticks"
OUT = ROOT / "data" / "research" / "dcxt"
BARS = OUT / "bars"
MIN_AGE_S = 120            # never read a file younger than this
QUIET_S = 600              # a symbol is complete when nothing changed for this long
GAP_MS = 15 * 60_000       # session gap
M1 = 60_000
TFS = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}
TURN_SENTINEL = 1e12       # CFDs have no turnover; the engine's liquidity gates are not applied to them
NY = ZoneInfo("America/New_York")
# assumed contract sizes (units of the underlying per standard lot) for the C6 commission variant ($6 per lot round turn)
CONTRACT = {"NAS100": 1.0, "US500": 1.0, "SPX500": 1.0, "USTEC.F": 1.0, "US500.F": 1.0, "GER30": 1.0, "GER40": 1.0, "XAUUSD": 100.0,
            "XAGUSD": 5000.0, "USOIL.F": 100.0, "UKBRENT.F": 100.0, "WTI": 100.0, "BRENT": 100.0}
COMM_SIDE_USD = 3.0
SWAP_BP_NIGHT = 2.0        # conservative overnight swap, per side per calendar night, longs and shorts alike
# Bybit TradFi perp counterparts for the venue comparison (SPY never used; SPXL is a 3x levered proxy, flagged)
PERP_OF = {"NAS100": "QQQUSDT", "USTEC.F": "QQQUSDT", "XAUUSD": "XAUUSDT", "XAGUSD": "XAGUSDT", "USOIL.F": "CLUSDT", "WTI": "CLUSDT",
           "UKBRENT.F": "BZUSDT", "BRENT": "BZUSDT", "US500": "SPXLUSDT", "SPX500": "SPXLUSDT", "US500.F": "SPXLUSDT"}


# ------------------------------------------------------------------ file status


def files(sym: str) -> list[Path]:
    d = TICKS / sym
    return sorted(d.glob("*.csv")) if d.is_dir() else []


def status() -> dict[str, dict]:
    now = time.time()
    out = {}
    if not TICKS.is_dir():
        return out
    for d in sorted(p for p in TICKS.iterdir() if p.is_dir()):
        fs = files(d.name)
        if not fs:
            continue
        mt = [f.stat().st_mtime for f in fs]
        out[d.name] = {"files": len(fs), "first": fs[0].stem, "last": fs[-1].stem, "mb": round(sum(f.stat().st_size for f in fs) / 2**20, 1),
                       "quiet_s": round(now - max(mt)), "complete": now - max(mt) >= QUIET_S}
    return out


def readable(sym: str) -> list[Path]:
    now = time.time()
    return [f for f in files(sym) if now - f.stat().st_mtime >= MIN_AGE_S]


# ------------------------------------------------------------------ ticks -> per-minute aggregates


def read_day(path: Path) -> pl.DataFrame:
    """One daily tick file -> clean ticks (t ms, bid, ask), deduplicated and sorted."""
    d = pl.read_csv(path, schema={"time_utc": pl.Utf8, "bid": pl.Float64, "ask": pl.Float64}, ignore_errors=True, truncate_ragged_lines=True)
    d = d.filter(pl.col("time_utc") != "time_utc").drop_nulls()
    d = d.with_columns(pl.col("time_utc").str.to_datetime("%Y-%m-%dT%H:%M:%S%.3f", time_zone="UTC", strict=False).dt.epoch("ms").alias("t"))
    d = d.drop_nulls("t").select("t", "bid", "ask").unique(maintain_order=True)
    return d.filter((pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid"))).sort("t", maintain_order=True)


def minute_agg(ticks: pl.DataFrame) -> pl.DataFrame:
    t = ticks.with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
    t = t.with_columns(((pl.col("ask") - pl.col("bid")) / (2 * pl.col("mid"))).alias("hs"), (pl.col("t") // M1 * M1).alias("ts"))
    return t.group_by("ts", maintain_order=True).agg(
        pl.col("mid").first().alias("open"), pl.col("mid").max().alias("high"), pl.col("mid").min().alias("low"),
        pl.col("mid").last().alias("close"), pl.len().alias("n"), pl.col("t").first().alias("t_first"), pl.col("t").last().alias("t_last"),
        pl.col("hs").first().alias("hs_first"), pl.col("hs").last().alias("hs_last"), pl.col("hs").median().alias("hs_med"),
        pl.col("hs").quantile(0.9, "nearest").alias("hs_p90"))


def minutes(sym: str) -> tuple[pl.DataFrame, dict]:
    parts, info = [], {"files": 0, "ticks": 0, "dupes": 0}
    for f in readable(sym):
        raw = pl.read_csv(f, schema={"time_utc": pl.Utf8, "bid": pl.Float64, "ask": pl.Float64}, ignore_errors=True,
                          truncate_ragged_lines=True).height
        d = read_day(f)
        info["files"] += 1
        info["ticks"] += d.height
        info["dupes"] += max(raw - d.height, 0)
        if d.height:
            parts.append(minute_agg(d))
    if not parts:
        return pl.DataFrame(), info
    m = pl.concat(parts).sort("ts")
    # a minute split across two files (should not happen with UTC day files) -> merge
    if m["ts"].n_unique() != m.height:
        m = m.group_by("ts", maintain_order=True).agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                                                      pl.col("n").sum(), pl.col("t_first").min(), pl.col("t_last").max(), pl.col("hs_first").first(),
                                                      pl.col("hs_last").last(), pl.col("hs_med").median(), pl.col("hs_p90").max())
    return m, info


# ------------------------------------------------------------------ sessions and bars


def session_minutes(m: pl.DataFrame) -> pl.DataFrame:
    """Fill every in-session minute; minutes inside a > 15 min tick gap are out of session (absent)."""
    ts = m["ts"].to_numpy()
    tf, tl = m["t_first"].to_numpy(), m["t_last"].to_numpy()
    gap_after = np.r_[tf[1:] - tl[:-1] > GAP_MS, True]           # True: a session break follows this tick-minute
    sess_id = np.r_[0, np.cumsum(gap_after[:-1])]
    rows_ts, src = [], []
    for k in range(len(ts)):
        rows_ts.append(ts[k])
        src.append(k)
        if not gap_after[k]:
            nxt = ts[k + 1]
            fill = np.arange(ts[k] + M1, nxt, M1)
            rows_ts.extend(fill.tolist())
            src.extend([-(k + 1)] * len(fill))                   # carried from minute k
    rows_ts = np.array(rows_ts, dtype=np.int64)
    src = np.array(src)
    real = src >= 0
    k = np.where(real, src, -src - 1)
    c = m["close"].to_numpy()
    out = pl.DataFrame({
        "ts": rows_ts,
        "open": np.where(real, m["open"].to_numpy()[k], c[k]), "high": np.where(real, m["high"].to_numpy()[k], c[k]),
        "low": np.where(real, m["low"].to_numpy()[k], c[k]), "close": c[k],
        "volume": np.where(real, m["n"].to_numpy()[k], 0).astype(np.float64),
        "hs_fill": np.where(real, m["hs_first"].to_numpy()[k], m["hs_last"].to_numpy()[k]),
        "hs_med": np.where(real, m["hs_med"].to_numpy()[k], m["hs_last"].to_numpy()[k]),
        "hs_p90": np.where(real, m["hs_p90"].to_numpy()[k], m["hs_last"].to_numpy()[k]),
        "sess": sess_id[k].astype(np.int64)})
    return out


def aggregate(m1: pl.DataFrame, k: int) -> pl.DataFrame:
    if k == 1:
        return m1
    bm = k * M1
    g = m1.with_columns((pl.col("ts") // bm * bm).alias("b")).group_by("b", maintain_order=True).agg(
        pl.len().alias("nmin"), pl.col("sess").n_unique().alias("ns"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
        pl.col("close").last(), pl.col("volume").sum(), pl.col("hs_fill").first(), pl.col("hs_med").median(),
        pl.col("hs_p90").quantile(0.9, "nearest"), pl.col("sess").first())
    g = g.filter((pl.col("nmin") == k) & (pl.col("ns") == 1))       # complete and inside one session
    return g.rename({"b": "ts"}).drop("nmin", "ns").sort("ts")


def finish(b: pl.DataFrame, sym: str) -> pl.DataFrame:
    cs = CONTRACT.get(sym, 1.0)
    return b.with_columns(pl.lit(TURN_SENTINEL).alias("turnover"), (COMM_SIDE_USD / (cs * pl.col("close"))).alias("comm6"),
                          (2e4 * pl.col("hs_med")).alias("spread_med_bp"), (2e4 * pl.col("hs_p90")).alias("spread_p90_bp")).select(
        "ts", "open", "high", "low", "close", "volume", "turnover", "hs_fill", "hs_med", "hs_p90", "comm6", "spread_med_bp", "spread_p90_bp", "sess")


def rollovers(t0: int, t1: int) -> pl.DataFrame:
    """Daily 17:00 ET rollovers between t0 and t1 with the conservative swap (fraction), x nights to the next trading day."""
    d = datetime.fromtimestamp(t0 / 1000, UTC).date() - timedelta(days=1)
    end = datetime.fromtimestamp(t1 / 1000, UTC).date() + timedelta(days=1)
    ts, rate = [], []
    while d <= end:
        if d.weekday() < 5:
            nights = 3 if d.weekday() == 4 else 1
            ts.append(int(datetime.combine(d, dtime(17, 0), NY).astimezone(UTC).timestamp() * 1000))
            rate.append(SWAP_BP_NIGHT * nights * 1e-4)
        d += timedelta(days=1)
    return pl.DataFrame({"ts": ts, "rate": rate}, schema={"ts": pl.Int64, "rate": pl.Float64})


def ingest_extract(path: Path, sym: str, batch_rows: int = 1_000_000) -> dict:
    """A single headerless cTrader extract 'date,time,bid,ask' (UTC; e.g. 2023-05-03,12:37:45.327,13145,13146.5), read in
    place in batches (never modified) -> per-minute aggregates -> the same bars as `build`. Adjacent duplicate rows are
    dropped (a re-run appends ranges, so duplicates are adjacent when time is monotonic; backward time steps are counted)."""
    lf = pl.scan_csv(path, has_header=False, new_columns=["date", "time", "bid", "ask"],
                     schema_overrides={"date": pl.Utf8, "time": pl.Utf8, "bid": pl.Float64, "ask": pl.Float64})
    parts, info, prev, tick = [], {"files": 1, "rows": 0, "ticks": 0, "dupes": 0, "bad": 0, "backward": 0}, None, None
    for bs in [lf.collect_batches(chunk_size=batch_rows, maintain_order=True)]:
        for b in bs:
            info["rows"] += b.height
            d = b.with_columns((pl.col("date") + "T" + pl.col("time")).str.to_datetime("%Y-%m-%dT%H:%M:%S%.3f", time_zone="UTC", strict=False)
                               .dt.epoch("ms").alias("t")).select("t", "bid", "ask").drop_nulls()
            t = d["t"]
            info["backward"] += int((t.diff() < 0).sum()) + int(prev is not None and d.height > 0 and t[0] < prev[0])
            same = (t == t.shift(1)) & (d["bid"] == d["bid"].shift(1)) & (d["ask"] == d["ask"].shift(1))
            if prev is not None and d.height:
                same = same.fill_null(t[0] == prev[0] and d["bid"][0] == prev[1] and d["ask"][0] == prev[2])
            same = same.fill_null(False)
            n0 = d.height
            d = d.filter(~same)
            info["dupes"] += n0 - d.height
            ok = (pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid"))
            info["bad"] += d.filter(~ok).height
            d = d.filter(ok).sort("t", maintain_order=True)
            if d.height == 0:
                continue
            if tick is None:
                v = np.unique(np.round(d["bid"].to_numpy()[:200_000], 6))
                dv = np.diff(v)
                tick = float(np.min(dv[dv > 1e-9])) if np.any(dv > 1e-9) else 1e-8
            prev = (d["t"][-1], d["bid"][-1], d["ask"][-1])
            info["ticks"] += d.height
            parts.append(minute_agg(d))
    m = pl.concat(parts).sort("ts")
    if m["ts"].n_unique() != m.height:           # minutes split across batches -> merge (median of the parts' medians, max of p90s)
        m = m.group_by("ts", maintain_order=True).agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                                                      pl.col("n").sum(), pl.col("t_first").min(), pl.col("t_last").max(), pl.col("hs_first").first(),
                                                      pl.col("hs_last").last(), pl.col("hs_med").median(), pl.col("hs_p90").max())
    days = m.select((pl.col("ts") // 86_400_000).unique().sort())["ts"].to_numpy()
    st = path.stat()
    sig = [f"{path.name}:{st.st_size}:{int(st.st_mtime)}"]
    f = lambda d: datetime.fromtimestamp(int(d) * 86_400, UTC).strftime("%Y%m%d")
    return build_from_minutes(sym, m, {**info, "source": str(path.name), "tick": tick}, sig, len(days), f(days[0]), f(days[-1]))


def build(sym: str, force: bool = False) -> dict:
    out = BARS / sym
    meta_p = out / "meta.json"
    fs = readable(sym)
    sig = [f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in fs]
    if meta_p.exists() and not force:
        old = json.loads(meta_p.read_text(encoding="utf-8"))
        if old.get("sig") == sig:
            return old
    m, info = minutes(sym)
    if m.height == 0:
        return {"symbol": sym, "error": "no ticks"}
    tick_days = sorted({f.stem for f in fs})
    return build_from_minutes(sym, m, info, sig, len(tick_days), tick_days[0], tick_days[-1])


def build_from_minutes(sym: str, m: pl.DataFrame, info: dict, sig: list[str], n_days: int, first_day: str, last_day: str) -> dict:
    out = BARS / sym
    meta_p = out / "meta.json"
    m1 = session_minutes(m)
    out.mkdir(parents=True, exist_ok=True)
    m.write_parquet(out / "minutes_raw.parquet")
    meta = {"symbol": sym, "sig": sig, **info, "first_tick": int(m["t_first"].min()), "last_tick": int(m["t_last"].max()),
            "tick_minutes": m.height, "session_minutes": m1.height, "sessions": int(m1["sess"].n_unique()), "bars": {},
            "spread_bp": {}, "contract": CONTRACT.get(sym, 1.0), "contract_assumed": sym not in CONTRACT}
    meta["tick_days"] = n_days
    meta["first_day"], meta["last_day"] = first_day, last_day
    for tf, k in TFS.items():
        b = finish(aggregate(m1, k), sym)
        b.write_parquet(out / f"{tf}.parquet")
        meta["bars"][tf] = b.height
        if tf == "1m":
            live = b.filter(pl.col("volume") > 0)
            sp = live["spread_med_bp"].to_numpy()
            meta["spread_bp"] = {"median": float(np.median(sp)), "p90_of_minute_medians": float(np.percentile(sp, 90)),
                                 "median_of_minute_p90": float(np.median(live["spread_p90_bp"].to_numpy())),
                                 "fill_median": float(np.median(2e4 * live["hs_fill"].to_numpy())),
                                 "by_hour_utc": {int(h): float(v) for h, v in live.with_columns(((pl.col("ts") // 3_600_000) % 24).alias("h")).group_by("h").agg(
                                     pl.col("spread_med_bp").median()).sort("h").iter_rows()}}
    rollovers(meta["first_tick"], meta["last_tick"]).write_parquet(out / "swap.parquet")
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "build", "extract"])
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--file", help="extract: a headerless date,time,bid,ask CSV (read in place)")
    a = ap.parse_args()
    if a.cmd == "status":
        print(json.dumps(status(), indent=1))
        return
    if a.cmd == "extract":
        m = ingest_extract(Path(a.file), a.symbols[0])
        print(json.dumps({k: v for k, v in m.items() if k != "sig"}))
        return
    for s in a.symbols:
        m = build(s, a.force)
        print(json.dumps({k: v for k, v in m.items() if k != "sig"}))


if __name__ == "__main__":
    main()
