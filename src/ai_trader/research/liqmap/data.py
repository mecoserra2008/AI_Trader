"""LIQMAP data layer: deduplicated liquidation prints, the coverage rule, flow_1m minute paths, the archived printed maps
(geometry.json) and tape cards (tape.json), lake OI and bars, the LQ2 cache and the LQ3 maps.

All reads are point in time at common.AS_OF (known_ts <= AS_OF) and read-only. Derived files go to data/research/liqmap/.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C

LIQF = "liq_prints.parquet"
FLOW = "flow1m_hl.parquet"
MAPS = "printed_maps.parquet"
TOKS = "printed_tokens.parquet"
TAPE = "tape_cards.parquet"
FLOW1M = C.ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear"


def _duck(mb: int = 700):
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute(f"SET memory_limit='{mb}MB'")
    con.execute("SET TimeZone='UTC'")
    con.execute("SET preserve_insertion_order=false")
    return con


# ============================================================================ liquidation prints (LIQGATE's dedupe)
def build_liq(force: bool = False) -> str:
    """liqgate.data.build_liq (frozen at a85cc69) run with its output directory pointed at data/research/liqmap/: lake
    prints with event_ts in [2026-11-08, AS_OF) and known_ts <= AS_OF, one row per (symbol, event_ts, side, price, size),
    the earliest known revision. Columns symbol, ts, side, price, size, k, usd."""
    from ai_trader.research.liqgate import common as LC
    from ai_trader.research.liqgate import data as LD

    assert LC.AS_OF == C.AS_OF and LC.LIQ_START == C.LIQ_START
    p = C.OUT / LIQF
    if p.is_file() and not force:
        return str(p)
    old = LC.OUT
    LC.OUT = C.OUT
    try:
        return LD.build_liq(force=True)
    finally:
        LC.OUT = old


def liq_prints() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / LIQF)


def raw_liq_rows() -> dict:
    """Raw lake row counts (repeated ingestions included) in the window and overall."""
    con = _duck(500)
    g = (C.ROOT / "data" / "lake" / "liquidations" / "venue=bybit" / "**" / "*.parquet").as_posix()
    q = f"""SELECT count(*) FILTER (WHERE epoch_ms(event_ts) >= {C.LIQ_START} AND epoch_ms(event_ts) < {C.AS_OF}
                                    AND epoch_ms(known_ts) <= {C.AS_OF}) w, count(*) a
            FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)"""
    w, a = con.sql(q).fetchall()[0]
    con.close()
    return {"rows_in_window": int(w), "rows_all": int(a)}


def covered_hours(liq: pl.DataFrame | None = None) -> np.ndarray:
    """UTC hours (ms) with at least one liquidation print on any symbol (COVERAGE RULE part b)."""
    liq = liq_prints() if liq is None else liq
    return np.sort((liq["ts"] // C.H1 * C.H1).unique().to_numpy().astype(np.int64))


# ============================================================================ flow_1m minute paths (high / low / close)
def build_flow(force: bool = False) -> str:
    """flow_1m -> (symbol, minute, high, low, close, notional), latest known row per (symbol, minute), known_ts <= AS_OF, every
    symbol. A row with null prices still marks the collector as up for that symbol (COVERAGE RULE part a)."""
    p = C.out(FLOW)
    if p.is_file() and not force:
        return str(p)
    con = _duck(800)
    tmp = C.out("tmp")
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    g = (FLOW1M / "*" / "*.parquet").as_posix()
    q = f"""COPY (
        SELECT symbol, "minute", high, low, close, notional FROM (
          SELECT symbol, (epoch_ms(event_ts) // 60000)::BIGINT AS "minute", high, low, close,
                 (coalesce(buy_notional, 0) + coalesce(sell_notional, 0))::DOUBLE notional,
                 row_number() OVER (PARTITION BY symbol, event_ts ORDER BY known_ts DESC) rn
          FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
          WHERE epoch_ms(known_ts) <= {C.AS_OF} AND epoch_ms(event_ts) < {C.AS_OF}) WHERE rn = 1
        ORDER BY symbol, "minute") TO '{p.as_posix()}' (FORMAT parquet, ROW_GROUP_SIZE 100000)"""
    con.execute(q)
    con.close()
    return str(p)


def flow_symbols() -> list[str]:
    return sorted(pl.scan_parquet(C.OUT / FLOW).select("symbol").unique().collect()["symbol"].to_list())


def flow_minutes(sym: str) -> pl.DataFrame:
    """(minute, high, low, close, notional) of one symbol, every row (prices may be null)."""
    return pl.scan_parquet(C.OUT / FLOW).filter(pl.col("symbol") == sym).select("minute", "high", "low", "close", "notional").collect().sort("minute")


def covered_minutes(fm: pl.DataFrame, hours: np.ndarray) -> np.ndarray:
    """The symbol's covered minutes: a flow_1m row AND >= 1 print on any symbol in the UTC hour."""
    m = fm["minute"].to_numpy().astype(np.int64)
    return m[np.isin((m * C.MIN) // C.H1 * C.H1, hours)]


def alive_minutes_any() -> np.ndarray:
    return np.sort(pl.scan_parquet(C.OUT / FLOW).select("minute").unique().collect()["minute"].to_numpy().astype(np.int64))


# ============================================================================ archived desk snapshots
def snapshot_dirs() -> list[Path]:
    """research/desk/<date>/<HHMM>/ directories with a geometry.json, in time order."""
    out = []
    for d in sorted(C.DESK.glob("20??-??-??")):
        for s in sorted(d.iterdir()):
            if s.is_dir() and len(s.name) == 4 and s.name.isdigit() and (s / "geometry.json").is_file():
                out.append(s)
    return out


def _as_of_ms(g: dict) -> int:
    return int(datetime.fromisoformat(g["as_of"]).timestamp() * 1000)


def build_maps(force: bool = False) -> str:
    """Every printed liq_map bin in the archive: one row per (snapshot, symbol, side, rank) with the printed price (bin
    centre), est_usd, dist_pct and the token's snapshot price; plus one row per (snapshot, token) with status and totals."""
    p = C.out(MAPS)
    if p.is_file() and not force:
        return str(p)
    rows, toks = [], []
    for s in snapshot_dirs():
        try:
            g = json.loads((s / "geometry.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        a = _as_of_ms(g)
        for t in g.get("tokens", []):
            lm = t.get("liq_map") or {}
            tot = lm.get("total_est_usd") or {}
            toks.append({"snap": a, "dir": f"{s.parent.name}/{s.name}", "symbol": t.get("symbol"), "price": t.get("price"),
                         "status": lm.get("status"), "tot_long": tot.get("long_below"), "tot_short": tot.get("short_above")})
            if lm.get("status") != "ok":
                continue
            for side, key in (("long", "long_liq_below"), ("short", "short_liq_above")):
                for r, c in enumerate(lm.get(key, [])):
                    rows.append({"snap": a, "symbol": t["symbol"], "price": float(t["price"]), "side": side, "rank": r,
                                 "center": float(c["price"]), "est": float(c["est_usd"]), "dist_pct": c.get("dist_pct")})
    pl.DataFrame(rows).sort("snap", "symbol", "side", "rank").write_parquet(p)
    pl.DataFrame(toks, infer_schema_length=None).sort("snap", "symbol").write_parquet(C.out(TOKS))
    return str(p)


def maps() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / MAPS)


def tokens() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / TOKS)


def build_tape(force: bool = False) -> str:
    """The tape card's liquidation block per (snapshot, symbol): status, cluster_60m fired, threshold and fired minutes."""
    p = C.out(TAPE)
    if p.is_file() and not force:
        return str(p)
    rows = []
    for s in snapshot_dirs():
        f = s / "tape.json"
        if not f.is_file():
            continue
        try:
            g = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        a = _as_of_ms(g)
        for t in g.get("tokens", []):
            lq = t.get("liq") or {}
            cl = lq.get("cluster_60m")
            rows.append({"snap": a, "symbol": t.get("symbol"), "status": lq.get("status"),
                         "has_cluster_field": cl is not None, "fired": bool(cl.get("fired")) if cl else False,
                         "thr": float(cl.get("threshold_usd")) if cl and cl.get("threshold_usd") is not None else None,
                         "n_min": len(cl.get("minutes", [])) if cl else 0})
    pl.DataFrame(rows, infer_schema_length=None).sort("snap", "symbol").write_parquet(p)
    return str(p)


def tape() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / TAPE)


# ============================================================================ lake OI / bars, LQ2 cache, LQ3 maps
def oi(interval: str, symbols: list[str] | None = None, start_ms: int | None = None) -> pl.DataFrame:
    """Lake open_interest (latest known row per (symbol, event_ts), known_ts <= AS_OF): symbol, t (ms), oi, k (ms)."""
    con = _duck(500)
    g = (C.ROOT / "data" / "lake" / "open_interest" / "venue=bybit" / f"interval={interval}" / "**" / "*.parquet").as_posix()
    w = f"epoch_ms(known_ts) <= {C.AS_OF}" + (f" AND epoch_ms(event_ts) >= {start_ms}" if start_ms else "")
    if symbols:
        w += " AND symbol IN (" + ",".join(f"'{s}'" for s in symbols) + ")"
    q = f"""SELECT symbol, t, oi, k FROM (
              SELECT symbol, epoch_ms(event_ts)::BIGINT t, open_interest oi, epoch_ms(known_ts)::BIGINT k,
                     row_number() OVER (PARTITION BY symbol, event_ts ORDER BY known_ts DESC) rn
              FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true) WHERE {w}) WHERE rn = 1 ORDER BY symbol, t"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    return d


def bars(freq: str, symbols: list[str] | None = None, start_ms: int | None = None) -> pl.DataFrame:
    """Lake Bybit last-price bars (latest known per (symbol, event_ts), known_ts <= AS_OF): symbol, t, open, high, low, close."""
    con = _duck(500)
    g = (C.ROOT / "data" / "lake" / "bars" / "**" / "*.parquet").as_posix()
    w = f"venue = 'bybit' AND price_type = 'last' AND freq = '{freq}' AND epoch_ms(known_ts) <= {C.AS_OF}"
    if start_ms:
        w += f" AND epoch_ms(event_ts) >= {start_ms}"
    if symbols:
        w += " AND symbol IN (" + ",".join(f"'{s}'" for s in symbols) + ")"
    q = f"""SELECT symbol, t, open, high, low, close FROM (
              SELECT symbol, epoch_ms(event_ts)::BIGINT t, open, high, low, close,
                     row_number() OVER (PARTITION BY symbol, event_ts ORDER BY known_ts DESC) rn
              FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true) WHERE {w}) WHERE rn = 1 ORDER BY symbol, t"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    return d


def lq2_cache(sym: str) -> pl.DataFrame | None:
    """The LQ2 REST cache (1h OHLC + OI, to 2026-12-09 14:00) of one symbol, or None."""
    f = C.LQ2 / "cache" / f"{sym}.npz"
    if not f.is_file():
        return None
    z = np.load(f)
    return pl.DataFrame({k: z[k] for k in ("ts", "open", "high", "low", "close", "oi")}).sort("ts")


def lq3_maps() -> dict[str, dict]:
    """The two LQ3 map directories: name -> {as_of ms, symbols {sym: per-symbol map}}."""
    out = {}
    for name in ("site", "site_lq3"):
        d = C.LQ2 / name
        ix = json.loads((d / "index.json").read_text(encoding="utf-8"))
        syms = {}
        for f in sorted((d / "data").glob("*.json")):
            m = json.loads(f.read_text(encoding="utf-8"))
            syms[m["symbol"]] = m
        out[name] = {"as_of": int(ix["as_of"]), "symbols": syms}
    return out


if __name__ == "__main__":
    import sys

    for what in sys.argv[1:] or ["liq", "flow", "maps", "tape"]:
        f = {"liq": build_liq, "flow": build_flow, "maps": build_maps, "tape": build_tape}[what]
        C.log(what, f(force=True))
