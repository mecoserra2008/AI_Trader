"""TRX data: 4h / 1d bars, membership, execution costs and carry for the three TRX universes (block TRX, registered 2bddfde).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_data spread          -> USDJPY / AUDUSD spread models (dcxt_cache)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_data build C 4h      -> data/research/trx/bars/C_4h.parquet

Universes (registration clarification):
  C  2021-01-01 .. 2024-12-31 the 23 lake trend majors (survivors, flagged); from 2025-01-01 the symbol-days with a DCX PIT tier
     code 1-3. Bars: lake bybit last 4h / 1d for the majors, ALTWK 15m klines aggregated (complete bars only) for the others.
     Cost per unit turnover = taker 5.5 bp + 0.5 exp(6.21 - 0.309 ln turnover24h) bp; funding per settlement held.
  F  11 BlackBull CFDs on New York time (day 17:00 -> 17:00 NY, 4h buckets ending NY 21/01/05/09/13/17); per bucket the highest
     priority source {t1 minute mids, m1, m5, m15, m30, h1} with >= 50 % of the best source's covered minutes; 1d = the day's
     4h composite, or the broker D1 bar on days without intraday bars. Costs: DCXT Part C hour-of-week half-spread + 0.5 bp
     slippage + C6 commission (C0 variant stored), swap 2 bp per 17:00 NY rollover (x3 Fridays).
  P  DCXT TT1-TT2 symbol-days, 5m klines -> UTC 4h / 1d (>= 90 % of the 5m rows), cost 2.75 + 2 bp + 0.5 exp(7.283 - 0.386 ln
     turnover24h) bp, DCXT funding.
Every bar row: sym, ts (open, ms), cts (close, ms), open, high, low, close, turnover, member, cost (fraction per unit of turnover
for an execution at this bar's open), cost_c0 (F: without commission), fund (sum of funding rates settled in [ts, cts)), swap
(swap fraction charged per unit |lev| held through this bar), gap (a hole > 5 days precedes this bar). SPY never used.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A

ROOT = A.ROOT
OUT = ROOT / "data" / "research" / "trx"
BARS = OUT / "bars"
AS_OF_MS = int(datetime(2026, 12, 18, 21, 0, tzinfo=UTC).timestamp() * 1000)
CUTOFF_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
START_MS = int(datetime(2021, 1, 1, tzinfo=UTC).timestamp() * 1000)
PIT_MS = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000)
HOUR, DAY = 3_600_000, 86_400_000
TF_MS = {"4h": 4 * HOUR, "1d": DAY}
HOLE_MS = 5 * DAY
MAJORS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT", "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
F_SYMS = ("XAUUSD", "XAGUSD", "USOIL.F", "UKBRENT.F", "EURUSD", "USDJPY", "AUDUSD", "NAS100", "SPX500", "US500", "GER30")
CACHE = ROOT / "data" / "raw" / "blackbull_cache"
DCXT_CACHE = ROOT / "data" / "research" / "dcxt" / "cache"
T1_SYMS = ("EURUSD", "NAS100", "SPX500", "XAUUSD")
F_SOURCES = (("t1", 1), ("m1", 1), ("m5", 5), ("m15", 15), ("m30", 30), ("h1", 60))
# spread model per F symbol: a fitted DCXT Part C model file, another symbol's model, or a flat full spread (assumed, flagged)
SPREAD_SRC = {"XAUUSD": "XAUUSD", "EURUSD": "EURUSD", "NAS100": "NAS100", "SPX500": "SPX500", "US500": "SPX500",
              "USOIL.F": "USOIL.F", "UKBRENT.F": "UKBRENT.F", "USDJPY": "USDJPY", "AUDUSD": "AUDUSD", "XAGUSD": 8.0, "GER30": 2.0}
CONTRACT = {"NAS100": 1.0, "SPX500": 1.0, "US500": 1.0, "GER30": 1.0, "XAUUSD": 100.0, "XAGUSD": 5000.0, "USOIL.F": 100.0,
            "UKBRENT.F": 100.0, "EURUSD": 100_000.0, "AUDUSD": 100_000.0, "USDJPY": 100_000.0}
USD_BASE = {"USDJPY"}                 # notional already in USD: commission = 3 / contract
COMM_SIDE_USD = 3.0
CFD_SLIP = 0.5e-4
SWAP_NIGHT = 2.0e-4
C_TAKER, C_HS = 5.5e-4, (6.21, -0.309)
P_TAKER, P_SLIP, P_HS = 2.75e-4, 2.0e-4, (7.283155002824874, -0.38596917872365527)
COLS = ["sym", "ts", "cts", "open", "high", "low", "close", "turnover", "member", "cost", "cost_c0", "fund", "swap", "gap"]


def refuse_spy(syms) -> list[str]:
    bad = [s for s in syms if "SPY" in str(s).upper()]
    if bad:
        raise ValueError(f"SPY / SPYUSDT is never used: {bad}")
    return list(syms)


def segment(ts_ms) -> np.ndarray:
    """0 = llm_in_sample, 1 = clean_holdout."""
    return (np.asarray(ts_ms) >= CUTOFF_MS).astype(np.int8)


def half_spread(turn24: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return 0.5 * np.exp(ab[0] + ab[1] * np.log(np.maximum(np.nan_to_num(turn24, nan=1.0), 1.0))) * 1e-4


# ------------------------------------------------------------------ generic helpers


def agg_fixed(d: pl.DataFrame, step: int, src_ms: int) -> pl.DataFrame:
    """Aggregate (ts, o, h, l, c, turnover) rows of length src_ms into complete UTC bars of length step."""
    need = step // src_ms
    g = (d.with_columns((pl.col("ts") // step * step).alias("b")).group_by("b").agg(
        pl.len().alias("n"), pl.col("open").sort_by("ts").first(), pl.col("high").max(), pl.col("low").min(),
        pl.col("close").sort_by("ts").last(), pl.col("turnover").sum()).sort("b"))
    return g.filter(pl.col("n") >= need).rename({"b": "ts"}).drop("n")


def _turn24(ts: np.ndarray, cts: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """turnover of the 24 h ending at the PREVIOUS bar's close (known before this bar's open)."""
    c = np.r_[0.0, np.cumsum(np.nan_to_num(turn))]
    j = np.searchsorted(cts, cts - DAY, side="right")            # bars with close > close - 24h
    tot = c[1:] - c[j]                                            # 24 h ending at this bar's close
    return np.r_[np.nan, tot[:-1]]


def _sum_events(ts: np.ndarray, cts: np.ndarray, ev_ts: np.ndarray, ev_v: np.ndarray) -> np.ndarray:
    """Sum of event values with event time in [ts_i, cts_i)."""
    if len(ev_ts) == 0:
        return np.zeros(len(ts))
    o = np.argsort(ev_ts)
    ev_ts, ev_v = ev_ts[o], ev_v[o]
    c = np.r_[0.0, np.cumsum(ev_v)]
    a = np.searchsorted(ev_ts, ts, side="left")
    b = np.searchsorted(ev_ts, cts, side="left")
    return c[b] - c[a]


def _gap(ts: np.ndarray, cts: np.ndarray) -> np.ndarray:
    return np.r_[False, ts[1:] - cts[:-1] > HOLE_MS]


# ------------------------------------------------------------------ C


_CON: duckdb.DuckDBPyConnection | None = None


def con() -> duckdb.DuckDBPyConnection:
    global _CON
    if _CON is None:
        _CON = duckdb.connect()
        _CON.sql("set memory_limit='200MB'; set threads=1; set preserve_insertion_order=false")
    return _CON


def _lake_bars(sym: str, tf: str) -> pl.DataFrame:
    q = (f"select epoch_ms(event_ts) ts, epoch_ms(close_ts) cts, open, high, low, close, turnover from read_parquet("
         f"'{(ROOT / 'data/lake/bars/venue=bybit/price_type=last').as_posix()}/freq={tf}/*/*.parquet', hive_partitioning=1, "
         f"union_by_name=1) where symbol = '{sym}' and epoch_ms(close_ts) <= {AS_OF_MS} and epoch_ms(known_ts) <= {AS_OF_MS} order by ts")
    d = pl.from_arrow(con().sql(q).arrow()).unique("ts", keep="last").sort("ts")
    return d.filter((pl.col("cts") - pl.col("ts")) == TF_MS[tf]).drop("cts")


def _lake_funding(sym: str) -> pl.DataFrame:
    q = (f"select epoch_ms(event_ts) ts, rate from read_parquet('{(ROOT / 'data/lake/funding').as_posix()}/**/*.parquet', "
         f"hive_partitioning=1, union_by_name=1) where symbol = '{sym}' and epoch_ms(known_ts) <= {AS_OF_MS}")
    return pl.from_arrow(con().sql(q).arrow()).unique("ts").sort("ts")


def c_symbols() -> tuple[list[str], np.ndarray, np.ndarray, int]:
    z = np.load(ROOT / "data" / "research" / "dcx" / "tiers.npz")
    names = [str(s) for s in z["symbols"]]
    codes = z["codes"]
    ever = [s for i, s in enumerate(names) if ((codes[i] >= 1) & (codes[i] <= 3)).any()]
    syms = sorted(set(MAJORS) | set(ever))
    return refuse_spy(syms), codes, np.array(names), int(z["day0_ms"])


def build_c(tf: str, sink=None) -> pl.DataFrame | None:
    """sink(frame) receives one symbol frame at a time (streamed write: the C 4h panel does not fit a 500 MB cap twice)."""
    syms, codes, names, day0 = c_symbols()
    step = TF_MS[tf]
    out = []
    for s in syms:
        if s in MAJORS:
            b = _lake_bars(s, tf)
            f = _lake_funding(s)
        else:
            p = A.RAW / "k15" / f"{s}.parquet"
            if not p.exists():
                continue
            k = pl.read_parquet(p).select("ts", "open", "high", "low", "close", "turnover")
            k = k.filter(pl.col("ts") + 900_000 <= AS_OF_MS)
            if k.height == 0:
                continue
            b = agg_fixed(k, step, 900_000)
            fp = A.RAW / "funding" / f"{s}.parquet"
            f = pl.read_parquet(fp) if fp.exists() else pl.DataFrame({"ts": [], "rate": []}, schema={"ts": pl.Int64, "rate": pl.Float64})
        b = b.filter(pl.col("ts") + step <= AS_OF_MS)
        if b.height < 10:
            continue
        ts = b["ts"].to_numpy().astype(np.int64)
        cts = ts + step
        day = (ts - day0) // DAY
        if s in names:
            row = codes[int(np.flatnonzero(names == s)[0])]
            ok = (day >= 0) & (day < len(row))
            code = np.zeros(len(ts), dtype=np.uint8)
            code[ok] = row[day[ok]]
        else:
            code = np.zeros(len(ts), dtype=np.uint8)
        pit = (code >= 1) & (code <= 3)
        member = np.where(ts < PIT_MS, (s in MAJORS) & (ts >= START_MS), pit & (ts >= PIT_MS))
        t24 = _turn24(ts, cts, b["turnover"].to_numpy())
        cost = C_TAKER + half_spread(t24, C_HS)
        fund = _sum_events(ts, cts, f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy())
        fr = pl.DataFrame({"sym": s, "ts": ts, "cts": cts, "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"],
                           "turnover": b["turnover"], "member": member, "cost": cost, "cost_c0": cost, "fund": fund,
                           "swap": np.zeros(len(ts)), "gap": _gap(ts, cts)}).select(COLS)
        if sink is None:
            out.append(fr)
        else:
            sink(fr)
    return pl.concat(out) if sink is None else None


# ------------------------------------------------------------------ P


def build_p(tf: str) -> pl.DataFrame:
    from ai_trader.research import dcxt_data as D

    z = np.load(D.OUT / "tiers.npz")
    names = [str(s) for s in z["symbols"]]
    codes, day0 = z["codes"], int(z["day0_ms"])
    step = TF_MS[tf]
    out = []
    for i, s in enumerate(names):
        if not ((codes[i] >= 1) & (codes[i] <= 2)).any() or "SPY" in s:
            continue
        p = D.RAW / "k5" / f"{s}.parquet"
        if not p.exists() or p.stat().st_size == 0:
            continue
        k = pl.read_parquet(p).select("ts", "open", "high", "low", "close", "turnover").filter(pl.col("ts") + 300_000 <= AS_OF_MS)
        need = int(0.9 * step / 300_000)
        b = (k.with_columns((pl.col("ts") // step * step).alias("b")).group_by("b").agg(
            pl.len().alias("n"), pl.col("open").sort_by("ts").first(), pl.col("high").max(), pl.col("low").min(),
            pl.col("close").sort_by("ts").last(), pl.col("turnover").sum()).sort("b").filter(pl.col("n") >= need)
             .rename({"b": "ts"}).drop("n"))
        b = b.filter(pl.col("ts") + step <= AS_OF_MS)
        if b.height < 10:
            continue
        ts = b["ts"].to_numpy().astype(np.int64)
        cts = ts + step
        day = (ts - day0) // DAY
        ok = (day >= 0) & (day < codes.shape[1])
        code = np.zeros(len(ts), dtype=np.uint8)
        code[ok] = codes[i][day[ok]]
        member = (code >= 1) & (code <= 2)
        t24 = _turn24(ts, cts, b["turnover"].to_numpy())
        cost = P_TAKER + P_SLIP + half_spread(t24, P_HS)
        fp = D.RAW / "funding" / f"{s}.parquet"
        f = pl.read_parquet(fp) if fp.exists() else pl.DataFrame({"ts": [], "rate": []}, schema={"ts": pl.Int64, "rate": pl.Float64})
        fund = _sum_events(ts, cts, f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy())
        out.append(pl.DataFrame({"sym": s, "ts": ts, "cts": cts, "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"],
                                 "turnover": b["turnover"], "member": member, "cost": cost, "cost_c0": cost, "fund": fund,
                                 "swap": np.zeros(len(ts)), "gap": _gap(ts, cts)}))
    return pl.concat(out).select(COLS)


# ------------------------------------------------------------------ F


def ny_key(ts_ms: np.ndarray, width_h: int) -> tuple[np.ndarray, np.ndarray]:
    """(day index, bucket index) of a UTC ms timestamp on New York time, day starting 17:00 NY; width 4 (buckets) or 24."""
    s = pl.Series("t", ts_ms).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    loc = s.dt.replace_time_zone(None).dt.epoch("ms").to_numpy().astype(np.int64) - 17 * HOUR
    day = loc // DAY
    b = (loc - day * DAY) // (width_h * HOUR)
    return day, b


def ny_close_utc(day: np.ndarray, bucket: np.ndarray, width_h: int) -> np.ndarray:
    """UTC ms of the END of NY-time bucket (day, bucket)."""
    loc = day * DAY + 17 * HOUR + (bucket + 1) * width_h * HOUR
    s = pl.Series("t", loc).cast(pl.Datetime("ms")).dt.replace_time_zone("America/New_York", ambiguous="earliest", non_existent="null")
    out = s.dt.convert_time_zone("UTC").dt.epoch("ms").to_numpy()
    return np.asarray(out, dtype=np.float64)


def _src_frame(sym: str, src: str) -> pl.DataFrame | None:
    if src == "t1":
        if sym not in T1_SYMS:
            return None
        p = DCXT_CACHE / "minutes" / f"{sym}_t1.parquet"
        if not p.exists():
            return None
        return pl.read_parquet(p, columns=["ts", "open", "high", "low", "close"])
    p = CACHE / sym / f"{src}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p, columns=["time_utc", "open", "high", "low", "close"]).with_columns(pl.col("time_utc").dt.epoch("ms").alias("ts"))
    return (d.select("ts", "open", "high", "low", "close").unique("ts", keep="first").sort("ts")
            .filter((pl.col("low") > 0) & (pl.col("high") >= pl.col("low"))))


def f_composite_4h(sym: str) -> tuple[pl.DataFrame, dict]:
    parts = []
    for pri, (src, mins) in enumerate(F_SOURCES):
        d = _src_frame(sym, src)
        if d is None or d.height == 0:
            continue
        ts = d["ts"].to_numpy().astype(np.int64)
        day, b = ny_key(ts, 4)
        g = (d.with_columns(pl.Series("key", day * 6 + b)).group_by("key").agg(
            pl.col("open").sort_by("ts").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").sort_by("ts").last(),
            (pl.len() * mins).alias("cov")).with_columns(pl.lit(pri).alias("pri")))
        parts.append(g)
    a = pl.concat(parts)
    best = a.group_by("key").agg(pl.col("cov").max().alias("cmax"))
    a = a.join(best, on="key").filter(pl.col("cov") >= 0.5 * pl.col("cmax")).sort("key", "pri").unique("key", keep="first").sort("key")
    key = a["key"].to_numpy()
    day, b = key // 6, key % 6
    cts = ny_close_utc(day, b, 4)
    ok = np.isfinite(cts)
    a = a.filter(pl.Series(ok))
    cts = cts[ok].astype(np.int64)
    out = a.with_columns(pl.Series("cts", cts), (pl.Series("cts", cts) - 4 * HOUR).alias("ts"), pl.Series("day", day[ok]))
    use = {F_SOURCES[k][0]: int((a["pri"] == k).sum()) for k in range(len(F_SOURCES))}
    return out.select("ts", "cts", "day", "open", "high", "low", "close", "pri"), use


def f_daily(sym: str, c4: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    d = (c4.group_by("day").agg(pl.col("open").sort_by("ts").first(), pl.col("high").max(), pl.col("low").min(),
                                pl.col("close").sort_by("ts").last()).sort("day"))
    p = CACHE / sym / "D1.parquet"
    n_d1 = 0
    if p.exists():
        d1 = pl.read_parquet(p, columns=["time_utc", "open", "high", "low", "close"]).with_columns(pl.col("time_utc").dt.epoch("ms").alias("ts"))
        dd, _ = ny_key(d1["ts"].to_numpy().astype(np.int64) + 1 * HOUR, 24)          # D1 opens at 17:00 NY: +1 h is inside its own day
        d1 = d1.with_columns(pl.Series("day", dd)).select("day", "open", "high", "low", "close").unique("day", keep="first")
        d1 = d1.filter(~pl.col("day").is_in(d["day"].implode()) & (pl.col("low") > 0))
        n_d1 = d1.height
        d = pl.concat([d, d1]).sort("day")
    day = d["day"].to_numpy()
    cts = ny_close_utc(day, np.zeros(len(day), dtype=np.int64), 24)
    ok = np.isfinite(cts)
    d = d.filter(pl.Series(ok))
    cts = cts[ok].astype(np.int64)
    return d.with_columns(pl.Series("cts", cts), (pl.Series("cts", cts) - DAY).alias("ts")), n_d1


def spread_cells(sym: str) -> np.ndarray:
    """168 NY hour-of-week half-spreads (hs_med)."""
    src = SPREAD_SRC[sym]
    if isinstance(src, float):
        return np.full(168, src * 0.5e-4)
    m = json.loads((DCXT_CACHE / "spread" / f"{src}.json").read_text(encoding="utf-8"))
    return np.asarray(m["cells"]["hs_med"], dtype=float)


def rollover_ts(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.research import dcxt_ticks as K

    r = K.rollovers(lo, hi)
    return r["ts"].to_numpy().astype(np.int64), r["rate"].to_numpy() / K.SWAP_BP_NIGHT * SWAP_NIGHT * 1e4


def build_f(tf: str) -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.dcxt_cache import how_ny

    out, info = [], {}
    for s in F_SYMS:
        c4, use = f_composite_4h(s)
        n_d1 = 0
        if tf == "4h":
            b = c4
        else:
            b, n_d1 = f_daily(s, c4)
        b = b.sort("ts")
        ts = b["ts"].to_numpy().astype(np.int64)
        cts = b["cts"].to_numpy().astype(np.int64)
        cells = spread_cells(s)
        hs = cells[how_ny(ts)]
        op = b["open"].to_numpy()
        comm = COMM_SIDE_USD / CONTRACT[s] if s in USD_BASE else COMM_SIDE_USD / (CONTRACT[s] * op)
        cost_c0 = hs + CFD_SLIP
        r_ts, r_rate = rollover_ts(int(ts.min()), int(cts.max()))
        swap = _sum_events(ts + 1, cts + 1, r_ts, r_rate)            # rollovers in (ts, cts]: held through the bar ending at 17:00
        member = ts >= START_MS
        out.append(pl.DataFrame({"sym": s, "ts": ts, "cts": cts, "open": op, "high": b["high"], "low": b["low"], "close": b["close"],
                                 "turnover": np.full(len(ts), np.nan), "member": member, "cost": cost_c0 + comm, "cost_c0": cost_c0,
                                 "fund": np.zeros(len(ts)), "swap": swap, "gap": _gap(ts, cts)}))
        info[s] = {"bars": len(ts), "first": int(ts.min()), "last": int(cts.max()), "sources_4h": use, "d1_days": n_d1,
                   "holes": int(_gap(ts, cts).sum()), "ho_bars": int((ts >= CUTOFF_MS).sum()), "spread_src": str(SPREAD_SRC[s]),
                   "median_full_spread_bp": float(2e4 * np.median(hs)), "median_comm_bp": float(1e4 * np.median(comm))}
    return pl.concat(out).select(COLS), info


# ------------------------------------------------------------------ driver


def build(cls: str, tf: str) -> Path:
    info = {}
    BARS.mkdir(parents=True, exist_ok=True)
    p = BARS / f"{cls}_{tf}.parquet"
    if cls == "C":
        import pyarrow.parquet as pq

        st = {"w": None, "rows": 0, "syms": 0, "is": 0, "ho": 0, "msyms": 0}

        def sink(fr: pl.DataFrame) -> None:
            refuse_spy([fr["sym"][0]])
            t = fr.with_columns(pl.col("sym").cast(pl.Utf8), pl.col("turnover").cast(pl.Float64)).to_arrow()
            if st["w"] is None:
                st["w"] = pq.ParquetWriter(p, t.schema)
            st["w"].write_table(t)
            sg, mem = segment(fr["ts"].to_numpy()), fr["member"].to_numpy()
            st["rows"] += fr.height
            st["syms"] += 1
            st["is"] += int((mem & (sg == 0)).sum())
            st["ho"] += int((mem & (sg == 1)).sum())
            st["msyms"] += int(mem.any())

        build_c(tf, sink)
        st["w"].close()
        summ = {"cls": cls, "tf": tf, "rows": st["rows"], "symbols": st["syms"], "member_bars_is": st["is"], "member_bars_ho": st["ho"],
                "symbols_member": st["msyms"], "per_symbol": {}}
        (BARS / f"{cls}_{tf}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        print(json.dumps(summ))
        return p
    if cls == "P":
        d = build_p(tf)
    else:
        d, info = build_f(tf)
    refuse_spy(d["sym"].unique().to_list())
    d = d.sort("sym", "ts")
    d.write_parquet(p)
    seg = segment(d["ts"].to_numpy())
    mem = d["member"].to_numpy()
    summ = {"cls": cls, "tf": tf, "rows": d.height, "symbols": d["sym"].n_unique(), "member_bars_is": int((mem & (seg == 0)).sum()),
            "member_bars_ho": int((mem & (seg == 1)).sum()), "symbols_member": int(d.filter(pl.col("member"))["sym"].n_unique()), "per_symbol": info}
    (BARS / f"{cls}_{tf}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "per_symbol"}))
    return p


def sym_frames(path: Path, columns: list[str] | None = None):
    """Yield (sym, frame) from a parquet file sorted by sym, one row group at a time (bounded memory)."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    buf, cur = [], None
    for i in range(f.metadata.num_row_groups):
        t = pl.from_arrow(f.read_row_group(i, columns=columns))
        for (s,), g in t.group_by("sym", maintain_order=True):
            if cur is not None and s != cur:
                yield cur, pl.concat(buf)
                buf = []
            cur = s
            buf.append(g)
    if buf:
        yield cur, pl.concat(buf)


def load_bars(cls: str, tf: str) -> pl.DataFrame:
    return pl.read_parquet(BARS / f"{cls}_{tf}.parquet")


def fit_spreads() -> None:
    from ai_trader.research import dcxt_cache as DC

    for s in ("USDJPY", "AUDUSD"):
        if not (DCXT_CACHE / "minutes" / f"{s}_t1.parquet").exists():
            DC.t1_minutes(s)
        m = DC.fit_spread(s)
        print(s, m.get("is_median_full_bp"), m.get("fit_minutes"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "spread"])
    ap.add_argument("cls", nargs="?", choices=["C", "F", "P"])
    ap.add_argument("tf", nargs="?", choices=["4h", "1d"])
    a = ap.parse_args()
    if a.cmd == "spread":
        fit_spreads()
    else:
        build(a.cls, a.tf)


if __name__ == "__main__":
    main()
