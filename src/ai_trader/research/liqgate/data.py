"""LIQGATE data layer: liquidation prints, the coverage rule, R-FLOW-2 cluster minutes, flow_1m minute closes and 5m jumps.

All reads are point in time at common.AS_OF (known_ts <= AS_OF) and read-only. Derived files go to data/research/liqgate/.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C

SLIM = "flow1m_slim.parquet"
LIQF = "liq_prints.parquet"
CLUS = "clusters.parquet"


def _duck(mb: int = 700):
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute(f"SET memory_limit='{mb}MB'")
    con.execute("SET TimeZone='UTC'")
    con.execute("SET preserve_insertion_order=false")
    return con


# ============================================================================ flow_1m (slim, one row per symbol-minute)
def build_slim(force: bool = False) -> str:
    """flow_1m -> (symbol, minute, close, notional), latest known row per (symbol, minute), known_ts <= AS_OF, sorted."""
    p = C.out(SLIM)
    if p.is_file() and not force:
        return str(p)
    con = _duck(900)
    g = (C.FLOW1M / "*" / "*.parquet").as_posix()
    tmp = C.out("tmp")
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    q = f"""COPY (
        SELECT symbol, "minute", close, notional FROM (
          SELECT symbol, (epoch_ms(event_ts) // 60000)::BIGINT AS "minute", close,
                 (coalesce(buy_notional, 0) + coalesce(sell_notional, 0))::DOUBLE notional,
                 row_number() OVER (PARTITION BY symbol, event_ts ORDER BY known_ts DESC) rn
          FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
          WHERE epoch_ms(known_ts) <= {C.AS_OF} AND epoch_ms(event_ts) < {C.AS_OF}) WHERE rn = 1
        ORDER BY symbol, "minute") TO '{p.as_posix()}' (FORMAT parquet, ROW_GROUP_SIZE 100000)"""
    con.execute(q)
    con.close()
    return str(p)


def flow_symbols() -> list[str]:
    return sorted(pl.scan_parquet(C.OUT / SLIM).select("symbol").unique().collect()["symbol"].to_list())


def flow_minutes(sym: str) -> pl.DataFrame:
    """(minute, close, notional) of one symbol; rows with a null close (no trade yet) are dropped."""
    return (pl.scan_parquet(C.OUT / SLIM).filter(pl.col("symbol") == sym).select("minute", "close", "notional")
            .filter(pl.col("close").is_not_null() & (pl.col("close") > 0)).collect().sort("minute"))


def alive_minutes_all() -> np.ndarray:
    """Minutes in which the collector wrote a flow_1m row for any symbol."""
    return np.sort(pl.scan_parquet(C.OUT / SLIM).select("minute").unique().collect()["minute"].to_numpy().astype(np.int64))


# ============================================================================ liquidation prints
def build_liq(force: bool = False) -> str:
    """Lake liquidation prints with event_ts in [LIQ_START, AS_OF) and known_ts <= AS_OF; one row per primary key (the
    earliest known revision). Columns symbol, ts, side, price, size, k (ms), usd."""
    p = C.out(LIQF)
    if p.is_file() and not force:
        return str(p)
    con = _duck(600)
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


def covered_hours(liq: pl.DataFrame | None = None) -> np.ndarray:
    """UTC hours (ms) with at least one liquidation print on any symbol."""
    liq = liq_prints() if liq is None else liq
    return np.sort((liq["ts"] // C.H1 * C.H1).unique().to_numpy().astype(np.int64))


def covered_mask(minutes: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """COVERAGE RULE part (b) for a set of minutes that already satisfy part (a)."""
    return np.isin((np.asarray(minutes, np.int64) * C.MIN) // C.H1 * C.H1, hours)


def as_gate_liq(d: pl.DataFrame) -> pl.DataFrame:
    """Prints in the shape gates.LiqCache.read returns."""
    return d.select(pl.lit("bybit").alias("venue"), "symbol",
                    pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"), "side", "price", "size")


# ============================================================================ R-FLOW-2 cluster minutes (the live detector)
def cluster_minutes(sym: str, liq_sym: pl.DataFrame, cov_min: np.ndarray, t0_min: int, t1_min: int) -> np.ndarray:
    """Cluster minutes of one symbol on [t0_min, t1_min) via gates.liquidation_flags (R-FLOW-2: notional > trailing 24h
    q99 with zeros included, >= 3 prints), with only the symbol's covered minutes alive (others unknown)."""
    if liq_sym.height == 0 or len(cov_min) == 0:
        return np.zeros(0, np.int64)
    fl = G.liquidation_flags(as_gate_liq(liq_sym), cov_min, t0_min, t1_min)
    f = fl.get(sym)
    if f is None:
        return np.zeros(0, np.int64)
    return (np.flatnonzero(f > 0) + t0_min).astype(np.int64)


def build_clusters(force: bool = False, symbols: list[str] | None = None) -> str:
    """Per symbol: cluster minutes (R-FLOW-2 on covered minutes) with the minute's print count and USD; plus per-symbol
    coverage counts (covered minutes, first / last flow minute). Writes clusters.parquet and coverage_by_symbol.parquet."""
    p = C.out(CLUS)
    if p.is_file() and not force:
        return str(p)
    liq = liq_prints()
    hours = covered_hours(liq)
    t0, t1 = C.LIQ_START // C.MIN, C.AS_OF // C.MIN
    syms = symbols or sorted(set(flow_symbols()) & set(liq["symbol"].unique().to_list()))
    rows, cov = [], []
    lm = (liq.with_columns((pl.col("ts") // C.MIN).alias("minute")).group_by("symbol", "minute")
          .agg(pl.len().alias("n"), pl.col("usd").sum().alias("usd")))
    for i, s in enumerate(syms):
        fm = flow_minutes(s)["minute"].to_numpy().astype(np.int64)
        fm = fm[(fm >= t0) & (fm < t1)]
        cm = fm[covered_mask(fm, hours)]
        cl = cluster_minutes(s, liq.filter(pl.col("symbol") == s), cm, t0, t1)
        cov.append({"symbol": s, "flow_minutes": int(len(fm)), "covered_minutes": int(len(cm)),
                    "first_minute": int(fm.min()) if len(fm) else None, "last_minute": int(fm.max()) if len(fm) else None,
                    "clusters": int(len(cl))})
        if len(cl):
            d = pl.DataFrame({"symbol": [s] * len(cl), "minute": cl}).join(lm.filter(pl.col("symbol") == s).drop("symbol"), on="minute", how="left")
            rows.append(d)
        if i % 25 == 0:
            C.log("clusters", i, s, len(cl))
    out = pl.concat(rows) if rows else pl.DataFrame(schema={"symbol": pl.Utf8, "minute": pl.Int64, "n": pl.UInt32, "usd": pl.Float64})
    out.write_parquet(p)
    pl.DataFrame(cov).write_parquet(C.out("coverage_by_symbol.parquet"))
    return str(p)


def clusters() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / CLUS)


def episodes(minutes: np.ndarray, gap: int = C.EP_GAP_MIN) -> list[tuple[int, int]]:
    """Cluster minutes within `gap` minutes merge into one episode (start, end), WS05 ws05_tails.episodes on minutes."""
    idx = np.sort(np.asarray(minutes, np.int64))
    if len(idx) == 0:
        return []
    out, a, b = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - b <= gap:
            b = i
        else:
            out.append((a, b))
            a = b = i
    out.append((a, b))
    return out


# ============================================================================ 5m jumps on flow_1m (the gate's definition)
def jump_bins(minute: np.ndarray, close: np.ndarray, name: str, n3: np.ndarray | None = None) -> pl.DataFrame:
    """Per 5m bin (open ms): y (Lee-Mykland 5m jump, |r / f| / sigma_bv > 4.3046), z_ok, log f, log sigma (spot bipower),
    mu (the gate's M4b baseline). flow_1m has no 3 s candle count: a present row counts as a valid minute (n3 = 20)
    unless n3 is given (the gate cache)."""
    from ai_trader.research.ws05_tails import Series, lm_detect

    minute = np.asarray(minute, np.int64)
    close = np.asarray(close, float)
    n3 = np.full(len(minute), 20, int) if n3 is None else np.asarray(n3, int)
    end_min = C.AS_OF // C.MIN - 1
    bt, r5 = G.five_minute(minute, close, n3, end_min)
    s = lm_detect(Series(f"{name}_flow5m", bt, r5, 288))
    ss = G.self_series(bt, r5, name)
    z_ok = np.isfinite(s.z)
    return pl.DataFrame({"bin_ms": bt.astype(np.int64), "y": ((s.jump) & z_ok).astype(np.float64), "z_ok": z_ok,
                         "lf": np.log(s.f), "ls": np.log(s.sig), "mu": ss["mu"]})


def gate_cache_minutes(symbols: list[str] | None = None) -> pl.DataFrame:
    """The live gate's own 1m cache (symbol, minute, close, n3), minutes < AS_OF (gateaud.d3.read_cache)."""
    from ai_trader.research.gateaud import d3

    m1 = d3.read_cache(hi_ms=C.AS_OF)
    return m1.filter(pl.col("symbol").is_in(symbols)) if symbols else m1


def btc_proxy_state() -> pl.DataFrame:
    """BTC's proxy state per 5m bin from the gate cache: ratio = M5 release multiplier + self / mu (no liquidation term:
    a proxy entry carries the coin's own liquidation term, not BTC's), elevated = ratio >= THRESHOLD, ok = finite."""
    from ai_trader.research.gateaud import d3

    m1 = gate_cache_minutes([G.PROXY])
    mn, cl, n3 = m1["minute"].to_numpy().astype(np.int64), m1["close"].to_numpy().astype(float), m1["n3"].to_numpy().astype(int)
    bt, r5 = G.five_minute(mn, cl, n3, C.AS_OF // C.MIN - 1)
    ss = G.self_series(bt, r5, G.PROXY)
    r0, r1 = G.release_marks(bt, d3.releases_ms())
    rel = np.exp(G.M5_RELEASE[0] * r0 + G.M5_RELEASE[1] * r1)
    mu = ss["mu"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rel + ss["self_abs"] / mu
    ok = np.isfinite(ratio) & np.isfinite(mu) & (mu > 0)
    return pl.DataFrame({"bin_ms": bt.astype(np.int64), "btc_ratio": ratio, "btc_ok": ok, "btc_el": ok & (ratio >= G.THRESHOLD)})
