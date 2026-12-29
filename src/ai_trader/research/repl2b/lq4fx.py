"""H-REP-LQ4F-X: replication of H-REP-LQ4F on the printed liq_map symbols READAUD could not test (no lake 1h bars).

READAUD's matched design, unchanged: an event hour trades into a bin of the map printed in force (geometry.json liq_map,
snapshot at most 60 min old); its placebo is a same-symbol, same-side hour that trades into none, nearest in ln excursion
(caliper 0.25); outcome Y = ln(1 + same-side recorded liquidation USD / 1000); d = Y_event - Y_placebo. readaud.lq4f.hour_rows
and map_for are reused; the hourly OHLC comes from lake flow_1m trade prices (open = first trade of the hour, high / low over
the hour's trades) because these symbols have no lake 1h bars. Only hours whose six 10-minute slots each hold a recorded
liquidation print (any symbol) count (READAUD's coverage rule).
"""

from __future__ import annotations

import json
import math
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.repl2b import common as C

T0 = C.utc(2026, 12, 9, 12)            # READAUD's window start (the all-symbol liquidation stream; premise count)
T1 = C.utc(2026, 12, 29)               # flow_1m's last complete linear day is 2026-12-28
SPLIT = None                            # set in the registration from the premise count (each half >= 100 events)
AS_OF = C.utc(2026, 12, 29, 9, 0)
CALIPER = 0.25
MIN_EXC = 0.001
SLOT_MS = 10 * 60_000
B_BOOT = 4000


def lake():
    from ai_trader.research.readaud import common as RC

    return RC.lake()


def load_maps(t0, t1) -> dict[str, list[tuple[int, list[float], list[float]]]]:
    """readaud.lq4f.load_maps with explicit bounds: symbol -> [(as_of ms, long bin prices, short bin prices)]."""
    from ai_trader.research.readaud import common as RC

    out: dict[str, list] = {}
    for s in RC.snapshot_dirs(t0 - timedelta(hours=2), t1):
        p = s / "geometry.json"
        if not p.is_file():
            continue
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        a = RC.ms(RC.datetime.fromisoformat(g["as_of"]))
        for t in g.get("tokens", []):
            lm = t.get("liq_map") or {}
            if lm.get("status") != "ok":
                continue
            lo = [float(c["price"]) for c in lm.get("long_liq_below", []) if c.get("price")]
            sh = [float(c["price"]) for c in lm.get("short_liq_above", []) if c.get("price")]
            out.setdefault(t["symbol"], []).append((a, lo, sh))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


def lake_bar_symbols(t0, t1) -> set[str]:
    from ai_trader.research.readaud import common as RC

    b = RC.lake_bars("last", None, t0, end=t1, as_of=AS_OF)
    return set(b["symbol"].unique().to_list())


def flow_hours(symbols: list[str], t0, t1) -> pl.DataFrame:
    """Hourly trade OHLC from lake flow_1m (read_asof at AS_OF): symbol, event_ts (hour open), open, high, low, n_min."""
    lk = lake()
    parts = []
    for i in range(0, len(symbols), 20):
        d = lk.read_asof("flow_1m", AS_OF, symbols=symbols[i:i + 20], start=t0, end=t1, filters={"venue": "bybit", "category": "linear"},
                         columns=["symbol", "event_ts", "open", "high", "low", "known_ts"])
        if d.height:
            parts.append(d)
    if not parts:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "event_ts": pl.Datetime("ms", "UTC"), "open": pl.Float64, "high": pl.Float64, "low": pl.Float64})
    d = pl.concat(parts, how="vertical_relaxed").filter(pl.col("open").is_not_null()).sort(["symbol", "event_ts"])
    return (d.with_columns(pl.col("event_ts").dt.truncate("1h").alias("h"))
             .group_by(["symbol", "h"]).agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.len().alias("n_min"))
             .rename({"h": "event_ts"}).sort(["symbol", "event_ts"]))


def covered_hours(t0, t1) -> tuple[set[int], dict]:
    lq = lake().read_asof("liquidations", AS_OF, start=t0, end=t1, filters={"venue": "bybit"}, columns=["event_ts"])
    t = lq["event_ts"].dt.epoch("ms").to_numpy()
    slots = np.unique(t // SLOT_MS)
    hours: dict[int, int] = {}
    for sl in slots:
        h = int(sl * SLOT_MS // C.H1 * C.H1)
        hours[h] = hours.get(h, 0) + 1
    cov = {h for h, n in hours.items() if n == 6}
    return cov, {"hours": int((int(t1.timestamp() * 1000) - int(t0.timestamp() * 1000)) // C.H1), "covered": len(cov)}


def universe(t0=T0, t1=T1) -> dict:
    maps = load_maps(t0, t1)
    with_bars = lake_bar_symbols(t0, t1)
    cand = sorted(s for s in maps if s not in with_bars)
    return {"maps": maps, "map_symbols": sorted(maps), "with_lake_bars": sorted(set(maps) & with_bars), "candidates": cand}


def rows(t0=T0, t1=T1) -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.readaud import lq4f as RL

    u = universe(t0, t1)
    bars = flow_hours(u["candidates"], t0, t1)
    rr = RL.hour_rows(u["maps"], bars)
    cov, cinfo = covered_hours(t0, t1)
    df = pl.DataFrame(rr) if rr else pl.DataFrame(schema={"symbol": pl.Utf8, "h": pl.Int64, "side": pl.Utf8, "event": pl.Boolean, "exc": pl.Float64})
    df = df.with_columns(pl.col("h").is_in(list(cov)).alias("cov"))
    info = {"map_symbols": len(u["map_symbols"]), "with_lake_bars": len(u["with_lake_bars"]), "candidates": len(u["candidates"]),
            "candidates_with_flow_1m": int(bars["symbol"].n_unique()) if bars.height else 0, "coverage": cinfo}
    return df, info


def counts(t0=T0, t1=T1) -> dict:
    df, info = rows(t0, t1)
    ok = df.filter(pl.col("cov") & (pl.col("exc") >= MIN_EXC))
    ev = ok.filter(pl.col("event"))
    days = ev.with_columns((pl.col("h") // C.DAY).alias("d")).group_by("d").len().sort("d")
    info.update({"rows": df.height, "event_rows_covered": ev.height, "event_symbols": ev["symbol"].n_unique(),
                 "event_rows_by_side": ev.group_by("side").len().sort("side").to_dicts(),
                 "events_per_day": {C.iso(int(d) * C.DAY)[:10]: int(n) for d, n in days.iter_rows()},
                 "placebo_pool_rows": int((~ok["event"]).sum())})
    return info


def match(df: pl.DataFrame, lq: pl.DataFrame) -> pl.DataFrame:
    """READAUD's matching (readaud.lq4f.study), returned per matched event."""
    y = (lq.with_columns((pl.col("event_ts").dt.epoch("ms") // C.H1 * C.H1).alias("h"), (pl.col("price") * pl.col("size")).alias("usd"))
           .group_by(["symbol", "h", "side"]).agg(pl.col("usd").sum()))
    df = df.join(y, on=["symbol", "h", "side"], how="left").with_columns(pl.col("usd").fill_null(0.0))
    df = df.with_columns((pl.col("usd") / 1000).log1p().alias("Y"), pl.col("exc").log().alias("le"))
    out = []
    for (sym, side), g in df.group_by(["symbol", "side"]):
        ev = g.filter(pl.col("event"))
        pl_ = g.filter(~pl.col("event"))
        if ev.height == 0 or pl_.height == 0:
            continue
        pe, py, pu = pl_["le"].to_numpy(), pl_["Y"].to_numpy(), pl_["usd"].to_numpy()
        for le, Y, h, usd in zip(ev["le"].to_list(), ev["Y"].to_list(), ev["h"].to_list(), ev["usd"].to_list(), strict=True):
            j = int(np.argmin(np.abs(pe - le)))
            if abs(pe[j] - le) > CALIPER:
                continue
            out.append({"symbol": sym, "side": side, "h": h, "d": Y - py[j], "usd_e": usd, "usd_p": float(pu[j]), "dist": float(abs(pe[j] - le))})
    return pl.DataFrame(out)


def half_stats(d: np.ndarray, day: np.ndarray, B: int = B_BOOT) -> dict:
    from scipy.stats import t as tdist

    from ai_trader.research.readaud import common as RC

    if len(d) < 30:
        return {"n": int(len(d)), "mean": float(d.mean()) if len(d) else None, "p_reg": None, "p_opp": None}
    draws = RC.boot_mean(d, day, B=B)
    ud, inv = np.unique(day, return_inverse=True)
    sday = np.bincount(inv, weights=d - d.mean())
    G = len(ud)
    se = math.sqrt(G / (G - 1) * np.sum(sday ** 2)) / len(d) if G > 1 else float("nan")
    t = d.mean() / se if se > 0 else float("nan")
    return {"n": int(len(d)), "days": int(G), "mean": float(d.mean()), "median": float(np.median(d)), "share_positive": float((d > 0).mean()),
            "lb95": float(np.quantile(draws, 0.05)), "ub95": float(np.quantile(draws, 0.95)),
            "p_reg": RC.p_ge(draws, 0.0), "p_opp": RC.p_le(draws, 0.0),
            "se_cluster": se, "t_cluster": t, "p_analytic": float(tdist.sf(t, G - 1)) if G > 1 and np.isfinite(t) else None}


def study(split_ms: int, t0=T0, t1=T1) -> dict:
    df, info = rows(t0, t1)
    df = df.filter(pl.col("cov") & (pl.col("exc") >= MIN_EXC))
    syms = sorted(df["symbol"].unique().to_list())
    lq = lake().read_asof("liquidations", AS_OF, symbols=syms, start=t0, end=t1, filters={"venue": "bybit"},
                          columns=["symbol", "event_ts", "side", "price", "size"])
    m = match(df, lq)
    res = {"info": info, "events_considered": int(df["event"].sum()), "matched": m.height, "split": C.iso(split_ms)}
    if m.height:
        m.write_parquet(C.out("lq4fx_matched.parquet"))
        for nm, cond in (("A", pl.col("h") < split_ms), ("B", pl.col("h") >= split_ms)):
            x = m.filter(cond)
            res[nm] = half_stats(x["d"].to_numpy(), (x["h"] // C.DAY).to_numpy())
            res[nm]["usd_ratio"] = float(x["usd_e"].sum() / max(x["usd_p"].sum(), 1e-9)) if x.height else None
            res[nm]["symbols"] = x["symbol"].n_unique()
        res["pooled"] = half_stats(m["d"].to_numpy(), (m["h"] // C.DAY).to_numpy())
        res["match_dist_median"] = float(m["dist"].median())
    C.save("res_lq4fx.json", res)
    return res
