"""LIQCOST data layer: prints (LIQGATE's dedupe), the coverage rule, R-FLOW-2 cluster minutes, and the three unit tables:
stop events labelled in / out / unknown (MEC-LQ-STOPSLIP), peg rows labelled post / other / unknown (MEC-LQ-PEGCOST), and
liquidation prints joined to the 3 s mid (MEC-LQPX). Read-only inputs; derived files go to data/research/liqcost/.
"""

from __future__ import annotations

import gc
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

LIQF = "liq_prints.parquet"
CLUS = "clusters.parquet"
STOPF = "stop_units.parquet"
PEGF = "peg_units.parquet"
PXF = "px_units.parquet"


def _duck(mb: int = 600):
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute(f"SET memory_limit='{mb}MB'")
    con.execute("SET TimeZone='UTC'")
    return con


# ============================================================================ prints (LIQGATE's build_liq, own copy)
def raw_count() -> int:
    con = _duck()
    g = (C.LIQ / "**" / "*.parquet").as_posix()
    n = con.execute(f"""SELECT count(*) FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
                        WHERE epoch_ms(event_ts) >= {C.LIQ_START} AND epoch_ms(event_ts) < {C.AS_OF}
                        AND epoch_ms(known_ts) <= {C.AS_OF}""").fetchone()[0]
    con.close()
    return int(n)


def build_liq(force: bool = False) -> str:
    """Lake prints with event_ts in [LIQ_START, AS_OF), known_ts <= AS_OF; one row per (symbol, ts, side, price, size), the
    earliest known revision (liqgate.data.build_liq). Columns symbol, ts, side, price, size, k, usd."""
    p = C.out(LIQF)
    if p.is_file() and not force:
        return str(p)
    con = _duck()
    g = (C.LIQ / "**" / "*.parquet").as_posix()
    q = f"""SELECT symbol, epoch_ms(event_ts)::BIGINT ts, side, price, size, epoch_ms(known_ts)::BIGINT k
            FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
            WHERE epoch_ms(event_ts) >= {C.LIQ_START} AND epoch_ms(event_ts) < {C.AS_OF} AND epoch_ms(known_ts) <= {C.AS_OF}"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    d = (d.sort("k").unique(["symbol", "ts", "side", "price", "size"], keep="first")
         .with_columns((pl.col("price") * pl.col("size")).alias("usd")).sort("symbol", "ts"))
    d.write_parquet(p)
    return str(p)


def liq_prints() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / LIQF)


def covered_hours(liq: pl.DataFrame) -> np.ndarray:
    return np.sort((liq["ts"] // C.H1 * C.H1).unique().to_numpy().astype(np.int64))


# ============================================================================ flow_1m minutes (LIQGATE's slim cache)
def flow_minutes_all() -> pl.DataFrame:
    """(symbol, minute) of every flow_1m row with a positive close in [LIQ_START, AS_OF) (LIQGATE's flow1m_slim)."""
    t0, t1 = C.LIQ_START // C.MIN, C.AS_OF // C.MIN
    return (pl.scan_parquet(C.LIQGATE / "flow1m_slim.parquet")
            .filter(pl.col("close").is_not_null() & (pl.col("close") > 0) & (pl.col("minute") >= t0) & (pl.col("minute") < t1))
            .select(pl.col("symbol").cast(pl.Categorical), "minute").collect())


def covered_by_symbol(fm: pl.DataFrame, hours: np.ndarray) -> dict[str, np.ndarray]:
    """COVERAGE RULE: per symbol, its covered minutes (sorted)."""
    out = {}
    hs = set(int(h) for h in hours)
    hs_arr = np.array(sorted(hs), np.int64)
    for (s,), g in fm.group_by(["symbol"]):
        m = np.sort(g["minute"].to_numpy().astype(np.int64))
        out[str(s)] = m[np.isin(m * C.MIN // C.H1 * C.H1, hs_arr)]
    return out


# ============================================================================ R-FLOW-2 cluster minutes (recomputed)
def build_clusters(cov: dict[str, np.ndarray], liq: pl.DataFrame, force: bool = False) -> str:
    """Per symbol with flow_1m and prints: R-FLOW-2 cluster minutes on covered minutes (liqgate.data.cluster_minutes ->
    live.gates.liquidation_flags), with the minute's long / short liquidation USD."""
    from ai_trader.research.liqgate.data import cluster_minutes

    p = C.out(CLUS)
    if p.is_file() and not force:
        return str(p)
    t0, t1 = C.LIQ_START // C.MIN, C.AS_OF // C.MIN
    syms = sorted(set(cov) & set(liq["symbol"].unique().to_list()))
    lm = (liq.with_columns((pl.col("ts") // C.MIN).alias("minute")).group_by("symbol", "minute")
          .agg(pl.len().alias("n"), pl.col("usd").sum().alias("usd"),
               pl.col("usd").filter(pl.col("side") == "long").sum().alias("usd_long"),
               pl.col("usd").filter(pl.col("side") == "short").sum().alias("usd_short")))
    rows = []
    for i, s in enumerate(syms):
        cl = cluster_minutes(s, liq.filter(pl.col("symbol") == s), cov[s], t0, t1)
        if len(cl):
            d = pl.DataFrame({"symbol": [s] * len(cl), "minute": cl}).join(lm.filter(pl.col("symbol") == s).drop("symbol"), on="minute", how="left")
            rows.append(d)
        if i % 40 == 0:
            C.log("clusters", i, s, len(cl))
    o = pl.concat(rows) if rows else pl.DataFrame(schema={"symbol": pl.Utf8, "minute": pl.Int64})
    o.write_parquet(p)
    return str(p)


def clusters() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / CLUS)


def cluster_dict(cl: pl.DataFrame) -> dict[str, np.ndarray]:
    return {str(s): np.sort(g["minute"].to_numpy().astype(np.int64)) for (s,), g in cl.group_by(["symbol"])}


# ============================================================================ MEC-LQ-STOPSLIP units
def stop_units(cov: dict, cld: dict, force: bool = False) -> str:
    """STOPTAPE's crypto event sample (events_slim.parquet; reproduced from MSTAPE in the premise) with the trigger minute
    m = t_trig // 1 min and lab = window_label([m - 5, m]): 'in' (an own-coin cluster minute in it), 'out' (no cluster minute
    and every minute covered), 'unknown'. Also the placebo labels with cluster minutes shifted by +/- 3 days (premise pilot)."""
    p = C.out(STOPF)
    if p.is_file() and not force:
        return str(p)
    E = pl.read_parquet(C.STOPTAPE / "events_slim.parquet").filter(~pl.col("symbol").is_in(list(C.REFUSED)))
    parts = []
    for (s,), g in E.group_by(["symbol"]):
        s = str(s)
        m = (g["t_trig"].to_numpy() // C.MIN).astype(np.int64)
        cv = cov.get(s, np.zeros(0, np.int64))
        cl = cld.get(s, np.zeros(0, np.int64))
        lab = C.window_label(m - C.STOP_WIN, m, cl, cv)
        pl_p = C.window_label(m - C.STOP_WIN, m, cl + 3 * 1440, cv)
        pl_m = C.window_label(m - C.STOP_WIN, m, cl - 3 * 1440, cv)
        parts.append(g.with_columns(pl.Series("tmin", m), pl.Series("lab", lab), pl.Series("lab_pp", pl_p), pl.Series("lab_pm", pl_m),
                                    pl.Series("trig_covered", np.isin(m, cv))))
    U = pl.concat(parts).sort("symbol", "t_trig")
    U.write_parquet(p, compression="zstd")
    return str(p)


# ============================================================================ MEC-LQ-PEGCOST units
def _load(kind: str, cols: list[str] | None = None) -> pl.DataFrame:
    fs = sorted((C.MEAS / kind).glob("*.parquet"))
    out = []
    for f in fs:
        if f.stem in C.REFUSED:
            continue
        sc = pl.read_parquet_schema(f)
        cc = [c for c in (cols or list(sc)) if c in sc]
        out.append(pl.read_parquet(f, columns=cc))
    return pl.concat(out, how="diagonal_relaxed")


def peg_units(cov: dict, cld: dict, cl: pl.DataFrame, force: bool = False) -> str:
    """COSTAUD's peg rows (meas/full/peg) joined to the decision (taker file: t, tier, cls), crypto only, tier >= 0, finite
    cost; tm = t // 1 min (t is the decision candle close, a multiple of 15 min); lab = window_label([tm - 60, tm - 1]):
    'post' (an own-coin cluster minute ended within the 60 min before t), 'other' (none and every minute covered),
    'unknown'. dom = the dominant liquidation side ('long' / 'short') of the latest cluster minute in the window."""
    p = C.out(PEGF)
    if p.is_file() and not force:
        return str(p)
    P = _load("peg", ["symbol", "i", "side", "filled", "w", "cost", "slip_fill", "chase"])
    T = _load("taker", ["symbol", "i", "t", "tier", "cls"]).unique(["symbol", "i"], keep="first")
    P = P.join(T, on=["symbol", "i"], how="left")
    P = P.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0) & pl.col("cost").is_not_nan() & pl.col("cost").is_not_null())
    dom_tab = cl.with_columns(pl.when(pl.col("usd_long").fill_null(0) >= pl.col("usd_short").fill_null(0)).then(pl.lit("long"))
                              .otherwise(pl.lit("short")).alias("dom"))
    parts = []
    for (s,), g in P.group_by(["symbol"]):
        s = str(s)
        tm = (g["t"].to_numpy() // C.MIN).astype(np.int64)
        cv = cov.get(s, np.zeros(0, np.int64))
        c = cld.get(s, np.zeros(0, np.int64))
        lab = C.window_label(tm - C.PEG_AFTER, tm - 1, c, cv)
        lab_pp = C.window_label(tm - C.PEG_AFTER, tm - 1, c + 3 * 1440, cv)
        lab_pm = C.window_label(tm - C.PEG_AFTER, tm - 1, c - 3 * 1440, cv)
        # latest cluster minute <= tm - 1 (for the dominant side; only meaningful where lab == 'in')
        k = np.searchsorted(c, tm - 1, "right") - 1
        last = np.where(k >= 0, c[np.maximum(k, 0)], -1) if len(c) else np.full(len(tm), -1, np.int64)
        lab = np.where(lab == "in", "post", np.where(lab == "out", "other", "unknown"))
        lab_pp = np.where(lab_pp == "in", "post", np.where(lab_pp == "out", "other", "unknown"))
        lab_pm = np.where(lab_pm == "in", "post", np.where(lab_pm == "out", "other", "unknown"))
        parts.append(g.with_columns(pl.Series("tm", tm), pl.Series("lab", lab), pl.Series("lab_pp", lab_pp), pl.Series("lab_pm", lab_pm),
                                    pl.Series("last_cl", last.astype(np.int64))))
    U = pl.concat(parts)
    U = U.join(dom_tab.select("symbol", pl.col("minute").alias("last_cl"), "dom"), on=["symbol", "last_cl"], how="left")
    U = U.with_columns(pl.Series("part", C.part_of(U["t"].to_numpy())), (pl.col("t") // C.DAY).alias("day"),
                       ((pl.col("t") // C.H1) % 24).alias("hour"))
    U.write_parquet(p, compression="zstd")
    return str(p)


# ============================================================================ MEC-LQPX units
def _c3_day(day: str, syms: list[str], ms_needed: np.ndarray | None = None) -> pl.DataFrame | None:
    """One c3 day for `syms` (optionally only the candles with open ms in ms_needed), streamed in pyarrow batches."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    f = C.C3 / f"{day}.parquet"
    if not f.exists():
        return None
    keep = pa.array(syms)
    keep_ms = pa.array(np.unique(np.asarray(ms_needed, np.int64))) if ms_needed is not None else None
    parts = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=200_000, columns=["symbol", "ms", "mid", "low", "high", "spread_bps", "book_cov"]):
        m = pc.is_in(b.column("symbol"), value_set=keep)
        if keep_ms is not None:
            m = pc.and_(m, pc.is_in(b.column("ms"), value_set=keep_ms))
        b = b.filter(m)
        if b.num_rows:
            parts.append(pl.from_arrow(b))
    if not parts:
        return None
    return pl.concat(parts).unique(["symbol", "ms"], keep="last")


def px_join_day(pr: pl.DataFrame, c3: pl.DataFrame) -> pl.DataFrame:
    """Prints of one day joined to the 3 s candle that closed at or before the print (pre: open = floor(ts / 3 s) * 3 s -
    3 s) and to the candle containing it (post: open = floor(ts / 3 s) * 3 s). A candle is usable iff mid > 0 and book_cov
    >= 0.5 (COSTAUD's rule without the spread clause). o_pre / o_post = 1e4 ln(price / mid); o = the conservative one;
    in_range = price within the containing candle's traded [low, high]."""
    c = c3.with_columns(((pl.col("mid") > 0) & (pl.col("book_cov") >= 0.5)).fill_null(False).alias("ok"))
    d = pr.with_columns((pl.col("ts") // C.S3 * C.S3).alias("ms_c"))
    d = d.with_columns((pl.col("ms_c") - C.S3).alias("ms_p"))
    d = d.join(c.select("symbol", pl.col("ms").alias("ms_p"), pl.col("mid").alias("mid_pre"), pl.col("ok").alias("ok_pre"),
                        pl.col("spread_bps").alias("spread_pre")), on=["symbol", "ms_p"], how="left")
    d = d.join(c.select("symbol", pl.col("ms").alias("ms_c"), pl.col("mid").alias("mid_post"), pl.col("ok").alias("ok_post"),
                        "low", "high"), on=["symbol", "ms_c"], how="left")
    lg = (d["side"] == "long").to_numpy()
    mp = np.where(d["ok_pre"].fill_null(False).to_numpy(), d["mid_pre"].fill_null(np.nan).to_numpy(), np.nan)
    mq = np.where(d["ok_post"].fill_null(False).to_numpy(), d["mid_post"].fill_null(np.nan).to_numpy(), np.nan)
    o_pre = C.offset_bp(d["price"].to_numpy(), mp)
    o_post = C.offset_bp(d["price"].to_numpy(), mq)
    o = C.conservative_offset(o_pre, o_post, lg)
    px = d["price"].to_numpy()
    lo = d["low"].fill_null(np.nan).to_numpy()
    hi = d["high"].fill_null(np.nan).to_numpy()
    inr = np.where(np.isfinite(lo) & np.isfinite(hi), (px >= lo * (1 - 1e-9)) & (px <= hi * (1 + 1e-9)), False)
    has_tr = np.isfinite(lo) & np.isfinite(hi)
    return d.select("symbol", "ts", "side", "price", "size", "usd").with_columns(
        pl.Series("o_pre", o_pre), pl.Series("o_post", o_post), pl.Series("o", o), pl.Series("in_range", inr),
        pl.Series("has_trade", has_tr), d["spread_pre"].alias("spread_pre"))


def px_units(liq: pl.DataFrame, days: list[str] | None = None, symbols: list[str] | None = None, force: bool = False,
             name: str = PXF) -> str:
    """Every deduplicated print (SPYUSDT refused) of [LIQ_START, AS_OF) joined to the c3 cache per UTC day."""
    p = C.out(name)
    if p.is_file() and not force:
        return str(p)
    L = liq.filter(~pl.col("symbol").is_in(list(C.REFUSED)))
    if symbols:
        L = L.filter(pl.col("symbol").is_in(symbols))
    L = L.with_columns((pl.col("ts") // C.DAY).alias("dayi"))
    out = []
    for (di,), g in sorted(L.group_by(["dayi"]), key=lambda x: x[0][0]):
        day = datetime.fromtimestamp(int(di) * 86400, UTC).strftime("%Y-%m-%d")
        if days and day not in days:
            continue
        mc = (g["ts"].to_numpy() // C.S3) * C.S3
        c3 = _c3_day(day, sorted(g["symbol"].unique().to_list()), np.concatenate([mc, mc - C.S3]))
        if c3 is None:
            out.append(g.select("symbol", "ts", "side", "price", "size", "usd").with_columns(
                *[pl.lit(None, pl.Float64).alias(c) for c in ("o_pre", "o_post", "o")], pl.lit(False).alias("in_range"),
                pl.lit(False).alias("has_trade"), pl.lit(None, pl.Float32).alias("spread_pre")))
            continue
        out.append(px_join_day(g, c3))
        del c3
        gc.collect()
        C.log("px day", day, g.height)
    U = pl.concat(out, how="vertical_relaxed")
    U = U.with_columns(pl.Series("part", C.part_of(U["ts"].to_numpy())), (pl.col("ts") // C.DAY).alias("day"))
    U.write_parquet(p, compression="zstd")
    return str(p)
