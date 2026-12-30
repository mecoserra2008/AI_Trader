"""TFALLOW data (frozen at the premise commit). Read-only.

Perp bars: Bybit linear last-price 1h bars from the lake (Lake.read_asof('bars', as_of), venue bybit, freq 1h), optionally
preceded by the eq/klines 1h file (data/research/eq/klines/1h/<SYM>.parquet: bars opening before the lake's first bar only).
A bar is stamped at its open (UTC hour grid); the perp price at ET clock time T is the close of the bar opening at T - 1 h
(D-TFPERP-ALIGN: open = previous close on every bar, so this equals the open of the bar opening at T).

ETF rows (one NYSE trading day): 'ext1d' = data/raw/ext/<SYM>_1d.parquet raw official open / close (QQQ: the registered
source; TFLONG's D-ETFOPEN-QA: the raw daily open is the 09:30 open); 'ext1h' = the 09:30 ET bar's open and the last bar's
close (15:30 ET, 12:30 ET on early closes) of data/raw/ext/<SYM>_1h.parquet (QQQ arm, NVDA); 'cotx' = tflong.data.read_daily
(dividend-adjusted OHLC; IWM / TLT arms: the adjusted gap differs from the raw one on ex-dividend days).

Panel row (ETF day d, previous ETF row p): kind = tflong.data.classify(p, d) ('weekday', 'monday', 'post_holiday'; 'hole' /
'first' unused); g = ln(open_d / close_p); oc = ln(close_d / open_d); x = ln(P(d 09:00 ET) / P(close of p)), the perp's move
over the closed session up to 09:00 ET (close of p = 16:00 ET, 13:00 ET on early closes); n_win / n_flat = the perp bars in
that window and how many have high == low; exdiv = d is an ex-dividend date of the ETF (QQQ from the raw / adjusted factor
step, tflong.data.ex_div_steps; other ETFs: not identified, disclosed).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C


# ============================================================================ perp bars
def lake_bars(sym: str, as_of_ms: int = C.AS_OF) -> pl.DataFrame:
    """t (ms, bar open), o, h, l, c, known (ms) from the lake (point in time at as_of)."""
    from ai_trader.storage.lake import Lake

    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    d = Lake().read_asof("bars", datetime.fromtimestamp(as_of_ms / 1000, UTC), symbols=[sym],
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "open", "high", "low", "close", "known_ts"])
    if not d.height:
        return pl.DataFrame(schema={"t": pl.Int64, "o": pl.Float64, "h": pl.Float64, "l": pl.Float64, "c": pl.Float64, "known": pl.Int64})
    return d.select(pl.col("event_ts").dt.epoch("ms").cast(pl.Int64).alias("t"), pl.col("open").cast(pl.Float64).alias("o"),
                    pl.col("high").cast(pl.Float64).alias("h"), pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"),
                    pl.col("known_ts").dt.epoch("ms").cast(pl.Int64).alias("known")).unique("t", keep="last").sort("t")


def eqk_bars(sym: str) -> pl.DataFrame:
    """The eq/klines 1h file (float32 prices cast to float64); t = bar open (ms)."""
    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    p = C.EQK / f"{sym}.parquet"
    if not p.is_file():
        return pl.DataFrame(schema={"t": pl.Int64, "o": pl.Float64, "h": pl.Float64, "l": pl.Float64, "c": pl.Float64})
    d = pl.read_parquet(p)
    return d.select(pl.col("t").cast(pl.Int64), pl.col("o").cast(pl.Float64), pl.col("h").cast(pl.Float64), pl.col("l").cast(pl.Float64),
                    pl.col("c").cast(pl.Float64)).unique("t", keep="last").sort("t")


def perp_bars(sym: str, as_of_ms: int = C.AS_OF, with_eqk: bool = True) -> pl.DataFrame:
    """Lake bars, preceded (with_eqk) by eq/klines bars opening before the lake's first bar. Column src = 'lake' / 'eqk'."""
    lk = lake_bars(sym, as_of_ms).select("t", "o", "h", "l", "c").with_columns(pl.lit("lake").alias("src"))
    if not with_eqk:
        return lk
    ek = eqk_bars(sym)
    first = lk["t"].min() if lk.height else None
    if first is not None:
        ek = ek.filter(pl.col("t") < first)
    ek = ek.filter(pl.col("t") <= as_of_ms - C.H1)
    return pl.concat([ek.with_columns(pl.lit("eqk").alias("src")), lk]).sort("t")


class PerpClock:
    """Perp prices at ET clock times: close of the bar opening at T - 1 h (None when that bar is missing)."""

    def __init__(self, bars: pl.DataFrame):
        self.t = bars["t"].to_numpy().astype(np.int64)
        self.c = bars["c"].to_numpy().astype(float)
        self.flat = (bars["h"].to_numpy() == bars["l"].to_numpy())
        self.pos = {int(t): i for i, t in enumerate(self.t)}

    def at(self, when_ms: int) -> float | None:
        i = self.pos.get(int(when_ms) - C.H1)
        return None if i is None else float(self.c[i])

    def window(self, lo_ms: int, hi_ms: int) -> tuple[int, int]:
        """(bars, flat bars) among bars opening in [lo, hi)."""
        a, b = np.searchsorted(self.t, lo_ms), np.searchsorted(self.t, hi_ms)
        return int(b - a), int(self.flat[a:b].sum())


# ============================================================================ ETF rows
def etf_daily(sym: str, src: str) -> pl.DataFrame:
    """ds, open, close for NYSE days (sorted; non-NYSE rows dropped)."""
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD

    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    if src == "ext1d":
        d = pl.read_parquet(C.EXT / f"{sym}_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("open").cast(pl.Float64),
                                                                pl.col("close").cast(pl.Float64))
    elif src == "cotx":
        d = TD.read_daily(sym, "cotx").select("ds", "open", "close")
    elif src == "ext1h":
        h = pl.read_parquet(C.EXT / f"{sym}_1h.parquet").with_columns(pl.col("ts").dt.convert_time_zone("America/New_York").alias("et"))
        h = h.with_columns(pl.col("et").dt.strftime("%Y-%m-%d").alias("ds"), (pl.col("et").dt.hour().cast(pl.Int32) * 60 + pl.col("et").dt.minute().cast(pl.Int32)).alias("hm")).sort("ts")
        first = h.filter(pl.col("hm") == 9 * 60 + 30).select("ds", pl.col("open").cast(pl.Float64))
        last = h.group_by("ds").agg(pl.col("close").last().cast(pl.Float64), pl.col("hm").max().alias("last_hm"))
        d = first.join(last, on="ds", how="inner")
        ok = [bool(r["last_hm"] == (12 * 60 + 30 if r["ds"] in TC.EARLY else 15 * 60 + 30)) for r in d.iter_rows(named=True)]
        d = d.filter(pl.Series(ok, dtype=pl.Boolean)).select("ds", "open", "close")
    else:
        raise ValueError(src)
    d = d.filter(pl.col("close").is_finite() & (pl.col("close") > 0) & pl.col("open").is_finite() & (pl.col("open") > 0))
    d = d.unique("ds", keep="last").sort("ds")
    return d.filter(pl.Series([TC.nyse_day(x) for x in d["ds"].to_list()], dtype=pl.Boolean))


def exdiv_dates(sym: str) -> set[str]:
    """Ex-dividend dates: steps of ln(adjusted close / raw close) above 1e-4 (tflong.data.ex_div_steps; needs ext <SYM>_1d)."""
    from ai_trader.research.tflong import data as TD

    if not (C.EXT / f"{sym}_1d.parquet").is_file():
        return set()
    j = TD.ex_div_steps(sym)
    return set(j.filter(pl.col("dlf").abs() > 1e-4)["ds"].to_list())


def panel(etf: str, perp: str, src: str, lo: str, hi: str, as_of_ms: int = C.AS_OF, bars: pl.DataFrame | None = None,
          with_eqk: bool = True) -> pl.DataFrame:
    """One row per ETF day d in [lo, hi) with a previous row (see the module docstring)."""
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD

    e = etf_daily(etf, src)
    ds_all, o_all, c_all = e["ds"].to_list(), e["open"].to_numpy(), e["close"].to_numpy()
    b = bars if bars is not None else perp_bars(perp, as_of_ms, with_eqk)
    clk = PerpClock(b)
    exd = exdiv_dates(etf)
    rows = []
    for i in range(1, len(ds_all)):
        d, p = ds_all[i], ds_all[i - 1]
        if not (lo <= d < hi):
            continue
        kind = TD.classify(p, d)
        hh, mm = C.close_hm(p)
        t0, t1 = C.et_ms(p, hh, mm), C.et_ms(d, *C.PERP_TO)
        p0, p1 = clk.at(t0), clk.at(t1)
        nw, nf = clk.window(t0, t1)
        x = math.log(p1 / p0) if (p0 and p1 and p0 > 0 and p1 > 0) else float("nan")
        rows.append({"etf": etf, "perp": perp, "src": src, "ds": d, "prev": p, "kind": kind, "g": math.log(o_all[i] / c_all[i - 1]),
                     "oc": math.log(c_all[i] / o_all[i]), "x": x, "t0": t0, "t1": t1, "n_win": nw, "n_flat": nf,
                     "n_expect": int((t1 - t0) // C.H1), "exdiv": d in exd, "early_prev": p in TC.EARLY, "early": d in TC.EARLY})
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows)


def usable(P: pl.DataFrame, kinds=("weekday",), exdiv: bool = False) -> pl.DataFrame:
    """Rows of the given kinds with finite g, x, oc and a complete perp window; ex-dividend days out unless exdiv."""
    if not P.height:
        return P
    m = pl.col("kind").is_in(list(kinds)) & pl.col("g").is_finite() & pl.col("x").is_finite() & pl.col("oc").is_finite() & (pl.col("n_win") == pl.col("n_expect"))
    if not exdiv:
        m = m & ~pl.col("exdiv")
    return P.filter(m)


def seg_rows(P: pl.DataFrame, lo: str, hi: str) -> pl.DataFrame:
    return P.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi)) if P.height else P


# ============================================================================ pre-open (09:00-09:30 ET) moves: perp / futures only
def flow_preopen(sym: str = "QQQUSDT", days: list[str] | None = None) -> pl.DataFrame:
    """Per ET date with flow_3s candles: the perp's last 3 s close at or before 09:00 ET and before 09:30 ET (candle start <=
    09:29:57), with the staleness (s) of each; u3 = ln(P_0929:57 / P_0900). Perp only (no ETF value is read)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='500MB'")
    g = (C.FLOW / "date=*" / "*.parquet").as_posix()
    q = f"""SELECT epoch_ms(event_ts) AS t, close FROM read_parquet('{g}', hive_partitioning = true, union_by_name = true)
            WHERE symbol = ? AND (hour(event_ts AT TIME ZONE 'UTC') BETWEEN 12 AND 14) ORDER BY t"""
    r = con.execute(q, [sym]).fetchnumpy()
    con.close()
    if not len(r["t"]):
        return pl.DataFrame()
    t, c = np.asarray(r["t"]).astype(np.int64), np.asarray(r["close"]).astype(float)
    eds = sorted({C.et_date(int(x)) for x in t}) if days is None else days
    out = []
    for ds in eds:
        a0, a1 = C.et_ms(ds, 9, 0), C.et_ms(ds, 9, 30) - 3000
        i0, i1 = np.searchsorted(t, a0, "right") - 1, np.searchsorted(t, a1, "right") - 1
        if i0 < 0 or i1 < 0 or t[i0] < a0 - 15 * C.MIN or t[i1] < a1 - 15 * C.MIN:
            continue
        out.append({"ds": ds, "p0900": c[i0], "p0930m": c[i1], "stale0900_s": (a0 - t[i0]) / 1000, "stale0930_s": (a1 - t[i1]) / 1000,
                    "u3": math.log(c[i1] / c[i0])})
    return pl.DataFrame(out) if out else pl.DataFrame()


def nq_preopen(sym: str = "NQ_F") -> pl.DataFrame:
    """Per NYSE day d (previous NYSE day p) inside the ext 5m span: x_f = ln(F(d 09:00) / F(p close)), u_f = ln(F(d 09:30) /
    F(d 09:00)); F(T) = close of the 5m bar opening T - 5 min. Futures only (no ETF value is read)."""
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD

    f = pl.read_parquet(C.EXT / f"{sym}_5m.parquet").select(pl.col("ts").dt.epoch("ms").cast(pl.Int64).alias("t"), pl.col("close").cast(pl.Float64))
    pos = {int(t): float(c) for t, c in zip(f["t"].to_list(), f["close"].to_list(), strict=True)}
    lo, hi = C.et_date(int(f["t"].min())), C.et_date(int(f["t"].max()))
    days = TC.nyse_days(lo, C.add_days(hi, 1))
    out = []
    for i in range(1, len(days)):
        d, p = days[i], days[i - 1]
        kind = TD.classify(p, d)
        F0 = pos.get(C.et_ms(p, *C.close_hm(p)) - 5 * C.MIN)
        F1 = pos.get(C.et_ms(d, 9, 0) - 5 * C.MIN)
        F2 = pos.get(C.et_ms(d, 9, 30) - 5 * C.MIN)
        if F0 and F1 and F2:
            out.append({"ds": d, "kind": kind, "x_f": math.log(F1 / F0), "u_f": math.log(F2 / F1)})
    return pl.DataFrame(out) if out else pl.DataFrame()


# ============================================================================ OSA-GTRAIL-ETF day arrays
def gt_days() -> dict:
    """TFLONG's used rows of IVV / QQQ / DIA / IWM (cotx adjusted; bad and stale opens out), 2000-01-01 .. 2026-12-21: per NYSE
    day a = sum of g^2 and b = sum of oc^2 over the ETFs used that day (tflong.data.day_matrix)."""
    from ai_trader.research.tflong import data as TD

    tabs = TD.equity_tables(syms=C.GT_ETFS)
    M = TD.day_matrix(tabs, "2000-01-01", "2026-12-22")
    return {"days": M["days"], "a": M["A"].sum(axis=1), "b": M["B"].sum(axis=1), "n": M["N"].sum(axis=1)}


def gt_quarters(days: np.ndarray, lo: str, hi: str, trail: int = C.GT_TRAIL, min_days: int = C.GT_MIN_DAYS_Q) -> list[dict]:
    """Quarters whose first calendar day is in [lo, hi): day index ranges of the quarter, the trailing window (the `trail`
    used days before its first day) and the expanding window (every used day before it). Quarters with fewer than min_days
    days, or fewer than `trail` days before them, are dropped."""
    ds = np.asarray(days).astype(str)
    out = []
    qs = sorted({C.quarter_of(x) for x in ds})
    for qq in qs:
        q0 = C.quarter_start(qq)
        if not (lo <= q0 < hi):
            continue
        i0 = int(np.searchsorted(ds, q0))
        nxt = f"{int(qq[:4]) + (qq[-1] == '4')}-{(3 * (int(qq[-1]) % 4)) + 1:02d}-01"
        i1 = int(np.searchsorted(ds, nxt))
        if i1 - i0 < min_days or i0 < trail:
            continue
        out.append({"q": qq, "i0": i0, "i1": i1, "t0": i0 - trail, "n_days": i1 - i0})
    return out
