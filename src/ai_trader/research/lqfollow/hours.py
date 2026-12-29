"""LQFOLLOW hour rows and placebo matching: REP-LQ4F's event-minus-placebo d (research/readaud/lq4f.py) under LIQMAP's
coverage and dedupe (as liqmap.decay applied it), for each replayed map version.

HOURS (frozen): for a symbol with flow_1m, every UTC hour h with h + 1 h <= AS_OF whose 60 minutes are all covered
(LIQGATE's coverage rule: a flow_1m row AND >= 1 print on any symbol in the hour); open / high / low from the flow_1m
minute path (liqmap.decay.hourly_from_flow: open = the previous minute's close, else the first close).
MAP OF AN HOUR (REP-LQ4F map_for): the latest printed snapshot of the symbol with status ok and as_of <= h, at most 60 min
old. The hour is used only if that snapshot was replayed and its flat replay equals the printed bins (flat_exact); it is
never filled from an older snapshot.
EVENT (REP-LQ4F): long iff some top-3 long bin centre p < open and low <= p exp(step / 2); short iff some short centre
p > open and high >= p exp(-step / 2). Excursion ln(open / low) (long) or ln(high / open) (short); rows with excursion <
0.001 dropped.
PLACEBO (REP-LQ4F): within (comparison, version, symbol, side, part), the non-event hour of the same sample nearest in
ln excursion (caliper 0.25), with replacement; the pool is sorted by hour so ties go to the earliest hour.
OUTCOME (run only): Y = ln(1 + same-side deduplicated liquidation USD with event_ts in [h, h + 1 h) / 1000); d = Y(event)
- Y(placebo).
COMPARISON SAMPLES: an arm compares version v with flat on the hours whose snapshot gives v a different map input
(own / proxy: mmr != 0.005; own_cap: mmr != 0.005 or a leverage layer capped). Both versions are matched inside the same
sample, so a symbol whose margin equals the flat 0.5 % (max_leverage 100, own MMR 0.005) never dilutes a comparison.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C
from . import data as D

HOURS = "hour_rows.parquet"
ARMS = {"own": "own", "proxy": "proxy", "own_cap": "own_cap"}   # comparison name -> version compared with flat


def changed_flags(pairs: pl.DataFrame) -> pl.DataFrame:
    """Per (symbol, snap): does each version's input differ from the flat map's (mmr 0.005, leverage 10 / 25 / 50)?"""
    eps = 1e-12
    flat_lev = ",".join(f"{x:g}" for x in C.LEVERAGE)
    return pairs.with_columns(
        ((pl.col("mmr_own") - C.FLAT_MMR).abs() > eps).fill_null(False).alias("chg_own"),
        ((pl.col("mmr_proxy") - C.FLAT_MMR).abs() > eps).fill_null(False).alias("chg_proxy"),
        (((pl.col("mmr_own_cap") - C.FLAT_MMR).abs() > eps) | (pl.col("lev_own_cap") != flat_lev)).fill_null(False).alias("chg_own_cap"))


def lev_group(ml) -> str:
    if ml is None or not np.isfinite(ml):
        return "unknown"
    return f"{int(ml)}x"


def symbol_rows(sym: str, snaps_ok: np.ndarray, pairs_sym: pl.DataFrame, bins_sym: pl.DataFrame, hb: pl.DataFrame) -> tuple[list[dict], dict]:
    """Rows (version, h, side, event, exc, snap) for one symbol, plus skip counts."""
    pr = {r["snap"]: r for r in pairs_sym.iter_rows(named=True)}
    bm: dict[tuple[str, int], tuple[list[float], list[float]]] = {}
    for (ver, snap), g in bins_sym.group_by(["version", "snap"]):
        lo = g.filter(pl.col("side") == "long")["center"].to_list()
        sh = g.filter(pl.col("side") == "short")["center"].to_list()
        bm[(ver, int(snap))] = (lo, sh)
    rows, skip = [], {"no_map": 0, "not_replayed": 0, "flat_mismatch": 0, "uncovered": 0, "used": 0}
    half = math.exp(C.STEP / 2)
    for h, o, hi, lo, ncov in zip(hb["h"].to_list(), hb["open"].to_list(), hb["high"].to_list(), hb["low"].to_list(),
                                  hb["ncov"].to_list(), strict=True):
        if h + C.H1 > C.AS_OF:
            continue
        i = int(np.searchsorted(snaps_ok, h, "right")) - 1
        if i < 0 or h - int(snaps_ok[i]) > C.MAP_MAX_AGE_MS:
            skip["no_map"] += 1
            continue
        snap = int(snaps_ok[i])
        p = pr.get(snap)
        if p is None:
            skip["not_replayed"] += 1
            continue
        if not p.get("flat_exact"):
            skip["flat_mismatch"] += 1
            continue
        if o is None or hi is None or lo is None or not (o > 0 and lo > 0 and hi > 0) or ncov < 60:
            skip["uncovered"] += 1
            continue
        skip["used"] += 1
        exc_l, exc_s = math.log(o / lo), math.log(hi / o)
        base = {"symbol": sym, "h": int(h), "snap": snap, "max_leverage": p["max_leverage"], "mmr_own": p["mmr_own"],
                "chg_own": p["chg_own"], "chg_proxy": p["chg_proxy"], "chg_own_cap": p["chg_own_cap"]}
        for ver in C.VERSIONS:
            if p.get(f"mmr_{ver}") is None:
                continue
            longs, shorts = bm.get((ver, snap), ([], []))
            rows.append({**base, "version": ver, "side": "long", "event": any(c < o and lo <= c * half for c in longs), "exc": exc_l})
            rows.append({**base, "version": ver, "side": "short", "event": any(c > o and hi >= c / half for c in shorts), "exc": exc_s})
    return rows, skip


def build(force: bool = False) -> tuple[pl.DataFrame, dict]:
    if C.exists(HOURS) and C.exists("hour_skips.json") and not force:
        return pl.read_parquet(C.OUT / HOURS), C.load("hour_skips.json")
    from ai_trader.research.liqmap.decay import hourly_from_flow

    from . import maps as M

    B, P = M.build()
    P = changed_flags(P)
    tk = D.tokens().filter((pl.col("status") == "ok") & (pl.col("snap") < C.AS_OF))
    hours = D.covered_hours()
    fsyms = set(D.flow_symbols())
    rows, skips = [], {}
    for sym in sorted(set(P["symbol"].unique().to_list()) & fsyms):
        snaps_ok = np.sort(tk.filter(pl.col("symbol") == sym)["snap"].to_numpy().astype(np.int64))
        fm = D.flow_minutes(sym)
        hb = hourly_from_flow(fm, D.covered_minutes(fm, hours))
        ps = P.filter(pl.col("symbol") == sym)
        hb = hb.filter((pl.col("h") >= int(ps["snap"].min())) & (pl.col("h") <= int(ps["snap"].max()) + C.MAP_MAX_AGE_MS))
        r, sk = symbol_rows(sym, snaps_ok, ps, B.filter(pl.col("symbol") == sym), hb)
        rows += r
        skips[sym] = sk
        C.log("hours", sym, len(rows), sk)
    df = pl.DataFrame(rows, infer_schema_length=None).filter(pl.col("exc") >= C.MIN_EXC)
    df = df.with_columns(pl.Series("part", C.part_of(df["snap"].to_numpy())), (pl.col("h") // C.DAY).alias("day"),
                         pl.col("exc").log().alias("le"), pl.col("max_leverage").map_elements(lev_group, return_dtype=pl.Utf8).alias("lev_group"))
    df = df.filter(pl.col("part") != "")
    df.write_parquet(C.out(HOURS))
    C.save("hour_skips.json", skips)
    return df, skips


def sample(df: pl.DataFrame, arm: str) -> pl.DataFrame:
    """The comparison sample of an arm: rows of version `arm` and flat on hours where `arm`'s input differs from flat."""
    v = ARMS[arm]
    return df.filter(pl.col(f"chg_{arm}") & pl.col("version").is_in([v, "flat"]))


def match(df: pl.DataFrame) -> pl.DataFrame:
    """Placebo match within (version, symbol, side, part) of one comparison sample. Outcome-free: uses ln excursion only.
    Returns one row per matched event with the event hour h, the placebo hour hp and the match distance."""
    out = []
    for (ver, sym, side, part), g in df.group_by(["version", "symbol", "side", "part"]):
        ev, pc = g.filter(pl.col("event")), g.filter(~pl.col("event")).sort("h")
        if ev.height == 0 or pc.height == 0:
            continue
        pe, ph = pc["le"].to_numpy(), pc["h"].to_numpy()
        for le, h, day, lg in zip(ev["le"].to_list(), ev["h"].to_list(), ev["day"].to_list(), ev["lev_group"].to_list(), strict=True):
            j = int(np.argmin(np.abs(pe - le)))
            if abs(pe[j] - le) > C.CALIPER:
                continue
            out.append({"version": ver, "symbol": sym, "side": side, "part": part, "h": int(h), "hp": int(ph[j]), "day": int(day),
                        "lev_group": lg, "dist": float(abs(pe[j] - le))})
    if not out:
        return pl.DataFrame(schema={"version": pl.Utf8, "symbol": pl.Utf8, "side": pl.Utf8, "part": pl.Utf8, "h": pl.Int64, "hp": pl.Int64,
                                    "day": pl.Int64, "lev_group": pl.Utf8, "dist": pl.Float64})
    return pl.DataFrame(out).sort("version", "symbol", "side", "h")


def discordance(m: pl.DataFrame, v: str) -> dict:
    """Outcome-free overlap of two versions' matched events in one sample, per part: events in v only, flat only, both;
    shared events whose placebo hour differs."""
    res = {}
    for part in ("A", "B"):
        a = m.filter((pl.col("version") == v) & (pl.col("part") == part)).select("symbol", "side", "h", pl.col("hp").alias("hp1"))
        b = m.filter((pl.col("version") == "flat") & (pl.col("part") == part)).select("symbol", "side", "h", pl.col("hp").alias("hp0"))
        j = a.join(b, on=["symbol", "side", "h"], how="full", coalesce=True)
        both = j.filter(pl.col("hp1").is_not_null() & pl.col("hp0").is_not_null())
        res[part] = {"n_v": a.height, "n_flat": b.height, "only_v": int(j["hp0"].is_null().sum()), "only_flat": int(j["hp1"].is_null().sum()),
                     "both": both.height, "both_diff_placebo": int((both["hp1"] != both["hp0"]).sum()),
                     "days": int(m.filter(pl.col("part") == part)["day"].n_unique())}
    return res


# ============================================================================ outcomes (run only)
def y_table(liq: pl.DataFrame | None = None) -> pl.DataFrame:
    liq = D.liq_prints() if liq is None else liq
    y = liq.with_columns((pl.col("ts") // C.H1 * C.H1).alias("h")).group_by(["symbol", "h", "side"]).agg(pl.col("usd").sum())
    return y.with_columns((pl.col("usd") / 1000).log1p().alias("Y"))


def attach_d(m: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """d = Y(symbol, h, side) - Y(symbol, hp, side); hours without a print have Y = 0."""
    ye = y.select("symbol", "h", "side", pl.col("Y").alias("Ye"), pl.col("usd").alias("usd_e"))
    yp = y.select("symbol", pl.col("h").alias("hp"), "side", pl.col("Y").alias("Yp"), pl.col("usd").alias("usd_p"))
    out = m.join(ye, on=["symbol", "h", "side"], how="left").join(yp, on=["symbol", "hp", "side"], how="left")
    out = out.with_columns(pl.col("Ye").fill_null(0.0), pl.col("Yp").fill_null(0.0), pl.col("usd_e").fill_null(0.0), pl.col("usd_p").fill_null(0.0))
    return out.with_columns((pl.col("Ye") - pl.col("Yp")).alias("d"))
