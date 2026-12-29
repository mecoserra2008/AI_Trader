"""LQFOLLOW data layer: frozen inputs (LQ2 cache copy, LQ2 site MMR snapshots), LIQMAP's frozen derived files (checked by
sha256), the printed maps, the point-in-time instrument table and the replay sources.

Everything is read-only and point in time at common.AS_OF; derived files go to data/research/lqfollow/.
"""

from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import polars as pl

from . import common as C

INPUTS = C.OUT / "inputs"
MANIFEST = "inputs/manifest.json"
MMR_TABLE = "inputs/lq2_site_mmr.json"
INSTR = "instruments_pit.parquet"
MAPS = "printed_maps.parquet"
TOKS = "printed_tokens.parquet"
SITES = ("site", "site_lq3", "site_20261229")
# LIQMAP's frozen derived files (built at e2a8252's code, AS_OF 2026-12-29 00:00 UTC); sha256 pinned by the premise
LIQMAP_FILES = ("liq_prints.parquet", "flow1m_hl.parquet")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ============================================================================ frozen inputs
def freeze_inputs() -> dict:
    """Copy the LQ2 cache (data/research/lq2/cache/*.npz) and the per-symbol `mmr` / `max_lev` of every LQ2 site snapshot
    into data/research/lqfollow/inputs/ once, with sha256 (the LQ2 site refresh rewrites the cache in place). If the copy
    exists it is verified, never overwritten."""
    if C.exists(MANIFEST):
        man = C.load(MANIFEST)
        bad = [k for k, v in man["files"].items() if sha256(INPUTS / k) != v]
        if bad:
            raise SystemExit(f"LQFOLLOW: frozen inputs changed: {bad[:5]}")
        return man
    files = {}
    for f in sorted((C.LQ2 / "cache").glob("*.npz")):
        dst = C.guard(INPUTS / "cache" / f.name)
        shutil.copy2(f, dst)
        files[f"cache/{f.name}"] = sha256(dst)
    tab = {}
    for site in SITES:
        d = C.LQ2 / site
        ix = json.loads((d / "index.json").read_text(encoding="utf-8"))
        rows = {}
        for f in sorted((d / "data").glob("*.json")):
            m = json.loads(f.read_text(encoding="utf-8"))
            rows[m["symbol"]] = {"mmr": m.get("mmr"), "max_lev": m.get("max_lev")}
        tab[site] = {"as_of": int(ix["as_of"]), "built": int(ix["built"]), "symbols": rows}
    C.save(MMR_TABLE, tab)
    files["lq2_site_mmr.json"] = sha256(INPUTS / "lq2_site_mmr.json")
    lm = {f: sha256(C.LIQMAP_OUT / f) for f in LIQMAP_FILES}
    man = {"frozen_at": C.iso(int(__import__("time").time() * 1000)), "files": files, "liqmap_files_sha256": lm}
    C.save(MANIFEST, man)
    return man


def check_liqmap_files() -> dict:
    man = C.load(MANIFEST)
    return {f: sha256(C.LIQMAP_OUT / f) == man["liqmap_files_sha256"][f] for f in LIQMAP_FILES}


def cache(sym: str) -> pl.DataFrame | None:
    """The frozen LQ2 cache copy of one symbol (ts, open, high, low, close, oi), or None."""
    f = INPUTS / "cache" / f"{sym}.npz"
    if not f.is_file():
        return None
    z = np.load(f)
    return pl.DataFrame({k: z[k] for k in ("ts", "open", "high", "low", "close", "oi")}).sort("ts")


def site_mmr() -> dict:
    return C.load(MMR_TABLE)


def own_mmr(sym: str, snap_ms: int, tab: dict | None = None) -> tuple[float | None, str | None]:
    """The symbol's tier-1 MMR known at snap_ms: the `mmr` field of the latest LQ2 site snapshot BUILT at or before snap_ms
    that lists the symbol (lq2.py:86-89, Bybit's lowest risk tier at build time); (None, None) if none."""
    tab = site_mmr() if tab is None else tab
    best = None
    for site, v in tab.items():
        r = v["symbols"].get(sym)
        if r is None or r.get("mmr") is None or v["built"] > snap_ms:
            continue
        if best is None or v["built"] > best[2]:
            best = (float(r["mmr"]), site, v["built"])
    return (best[0], best[1]) if best else (None, None)


# ============================================================================ LIQMAP's frozen derived files
def liq_prints() -> pl.DataFrame:
    """LIQMAP's deduplicated prints (symbol, ts, side, price, size, k, usd), event_ts in [11-08, AS_OF)."""
    return pl.read_parquet(C.LIQMAP_OUT / "liq_prints.parquet")


def flow_symbols() -> list[str]:
    return sorted(pl.scan_parquet(C.LIQMAP_OUT / "flow1m_hl.parquet").select("symbol").unique().collect()["symbol"].to_list())


def flow_minutes(sym: str) -> pl.DataFrame:
    return (pl.scan_parquet(C.LIQMAP_OUT / "flow1m_hl.parquet").filter(pl.col("symbol") == sym)
            .select("minute", "high", "low", "close", "notional").collect().sort("minute"))


def covered_hours(liq: pl.DataFrame | None = None) -> np.ndarray:
    """LIQGATE's coverage rule part b: UTC hours with >= 1 print on any symbol."""
    liq = liq_prints() if liq is None else liq
    return np.sort((liq["ts"] // C.H1 * C.H1).unique().to_numpy().astype(np.int64))


def covered_minutes(fm: pl.DataFrame, hours: np.ndarray) -> np.ndarray:
    m = fm["minute"].to_numpy().astype(np.int64)
    return m[np.isin((m * C.MIN) // C.H1 * C.H1, hours)]


# ============================================================================ printed maps (liqmap.data.build_maps, redirected)
def build_maps(force: bool = False) -> None:
    """liqmap.data.build_maps (frozen at e2a8252) run with its output directory pointed at data/research/lqfollow/."""
    from ai_trader.research.liqmap import common as LC
    from ai_trader.research.liqmap import data as LD

    if C.exists(MAPS) and C.exists(TOKS) and not force:
        return
    old = LC.OUT
    LC.OUT = C.OUT
    try:
        LD.build_maps(force=True)
    finally:
        LC.OUT = old


def maps() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / MAPS)


def tokens() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / TOKS)


# ============================================================================ instruments (point in time)
def build_instruments(force: bool = False) -> pl.DataFrame:
    """Every linear instrument row known by AS_OF: (symbol, known_ms, max_leverage, symbol_type), sorted."""
    if C.exists(INSTR) and not force:
        return pl.read_parquet(C.OUT / INSTR)
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='400MB'")
    con.execute("SET TimeZone='UTC'")
    g = (C.ROOT / "data" / "lake" / "instruments" / "venue=bybit" / "*.parquet").as_posix()
    q = f"""SELECT symbol, epoch_ms(known_ts)::BIGINT known_ms, max_leverage, symbol_type
            FROM read_parquet('{g}', union_by_name=true)
            WHERE category = 'linear' AND epoch_ms(known_ts) <= {C.AS_OF} ORDER BY symbol, known_ms"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    d.write_parquet(C.out(INSTR))
    return d


def max_leverage_at(ins: pl.DataFrame, sym: str, snap_ms: int) -> float | None:
    """max_leverage of the latest instrument row of `sym` known at or before snap_ms."""
    g = ins.filter((pl.col("symbol") == sym) & (pl.col("known_ms") <= snap_ms))
    if g.height == 0:
        return None
    v = g["max_leverage"][-1]
    return None if v is None else float(v)


# ============================================================================ replay sources (LIQMAP's cal.source_for rule)
def btc_source() -> pl.DataFrame:
    """BTCUSDT 1h bars joined to the lake's 1h OI (liqmap.cal.btc_source, read-only)."""
    from ai_trader.research.liqmap import cal

    return cal.btc_source()


def full_source(sym: str, btc: pl.DataFrame | None) -> pl.DataFrame | None:
    """The whole replay source of a symbol: BTC from the lake; other symbols from the frozen LQ2 cache copy with its OI
    convention undone (cache oi[t] = lake oi[t + 1 h] / 2; LIQMAP premise, D-LQ2-CACHE). liq_map itself keeps only bars
    closed at the snapshot and OI known by it."""
    if sym == "BTCUSDT":
        return btc
    src = cache(sym)
    if src is None or src.height == 0:
        return None
    o2 = src.select((pl.col("ts") + C.H1).alias("ts"), (pl.col("oi") * 2.0).alias("oi"))
    return src.drop("oi").join(o2, on="ts", how="full", coalesce=True).sort("ts")


def cache_last(sym: str) -> int | None:
    src = cache(sym)
    return None if src is None or src.height == 0 else int(src["ts"][-1])


def replayable(sym: str, snap_ms: int, last: int | None, cache_end: int | None = None) -> bool:
    """liqmap.cal.source_for's rule: BTC always (lake); another symbol iff the snapshot is at most 2 h after the cache's
    last bar (or `cache_end`, if given, to reproduce LIQMAP's pre-refresh horizon)."""
    if sym == "BTCUSDT":
        return True
    if last is None:
        return False
    lim = last if cache_end is None else min(last, cache_end)
    return snap_ms <= lim + 2 * C.H1
