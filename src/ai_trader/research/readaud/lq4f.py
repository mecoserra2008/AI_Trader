"""H-REP-LQ4F: replication of H-LQ2-4b on hours after LQ3's test window, on the map the desk actually prints.

The map is the desk's own estimated liquidation map (desk/geometry.py liq_map: 7 days of 1h OI rises, 50 / 50 sides,
leverage 10 / 25 / 50x equal weights, mmr 0.5 %, top 3 bins per side), read from the recorded geometry.json snapshots
(point in time by construction; the REST OI it was built from is not on disk, so it cannot be rebuilt). An event hour
trades through a printed cluster bin; its placebo is a same-symbol, same-side hour that trades through none, nearest in
ln excursion (caliper 0.25). Outcome ln(1 + same-side recorded liquidation USD / 1000).
"""

from __future__ import annotations

import json
import math
import sys
from bisect import bisect_right

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C

T0 = C.utc(2026, 12, 9, 12)
T1 = C.utc(2026, 12, 29)
SPLIT = C.utc(2026, 12, 19, 6)
STEP = math.log1p(0.0025)
MAP_MAX_AGE_MS = 60 * 60_000
MIN_EXC = 0.001
CALIPER = 0.25
SLOT_MS = 10 * 60_000


def load_maps() -> dict[str, list[tuple[int, list[float], list[float]]]]:
    """symbol -> time-sorted [(as_of ms, long cluster prices, short cluster prices)] from geometry.json in [T0 - 1 h, T1)."""
    out: dict[str, list] = {}
    for s in C.snapshot_dirs(T0 - C.timedelta(hours=2), T1):
        p = s / "geometry.json"
        if not p.is_file():
            continue
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        a = C.ms(C.datetime.fromisoformat(g["as_of"]))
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


def map_for(maps: list, h_ms: int):
    i = bisect_right([m[0] for m in maps], h_ms) - 1
    if i < 0 or h_ms - maps[i][0] > MAP_MAX_AGE_MS:
        return None
    return maps[i]


def hour_rows(maps: dict, bars: pl.DataFrame) -> list[dict]:
    """One row per (symbol, hour, side) with a map: event flag, excursion."""
    rows = []
    for (sym,), g in bars.group_by(["symbol"]):
        mp = maps.get(sym)
        if not mp:
            continue
        for h, o, hi, lo in zip(g["event_ts"].dt.epoch("ms").to_list(), g["open"].to_list(), g["high"].to_list(), g["low"].to_list(), strict=True):
            m = map_for(mp, h)
            if m is None or not (o > 0 and lo > 0):
                continue
            longs, shorts = m[1], m[2]
            ev_l = any(p < o and lo <= p * math.exp(STEP / 2) for p in longs)
            ev_s = any(p > o and hi >= p * math.exp(-STEP / 2) for p in shorts)
            rows.append({"symbol": sym, "h": h, "side": "long", "event": ev_l, "exc": math.log(o / lo)})
            rows.append({"symbol": sym, "h": h, "side": "short", "event": ev_s, "exc": math.log(hi / o)})
    return rows


def covered_hours() -> tuple[set[int], dict]:
    """Hours in [T0, T1) whose six 10-minute slots each hold >= 1 recorded liquidation print (any symbol): stream up."""
    lq = C.lake().read_asof("liquidations", C.LAKE_AS_OF, start=T0, end=T1, filters={"venue": "bybit"}, columns=["event_ts"])
    t = lq["event_ts"].dt.epoch("ms").to_numpy()
    slots = np.unique(t // SLOT_MS)
    hours = {}
    for sl in slots:
        hours[int(sl * SLOT_MS // C.H1 * C.H1)] = hours.get(int(sl * SLOT_MS // C.H1 * C.H1), 0) + 1
    cov = {h for h, n in hours.items() if n == 6}
    n_all = int((C.ms(T1) - C.ms(T0)) // C.H1)
    return cov, {"hours": n_all, "covered": len(cov)}


def _bars(symbols: list[str]) -> pl.DataFrame:
    return C.lake_bars("last", symbols, T0, end=T1)


def counts() -> dict:
    maps = load_maps()
    bars = _bars(sorted(maps))
    rows = hour_rows(maps, bars)
    cov, cinfo = covered_hours()
    df = pl.DataFrame(rows)
    df = df.with_columns(pl.col("h").is_in(list(cov)).alias("cov"))
    ok = df.filter(pl.col("cov") & (pl.col("exc") >= MIN_EXC))
    return {"map_symbols": len(maps), "map_symbols_with_lake_bars": bars["symbol"].n_unique(), "rows": df.height,
            "coverage": cinfo, "event_rows_covered": int(ok["event"].sum()),
            "event_rows_by_side": ok.filter(pl.col("event")).group_by("side").len().to_dicts(),
            "event_rows_by_half": ok.filter(pl.col("event")).with_columns((pl.col("h") < C.ms(SPLIT)).alias("first_half")).group_by("first_half").len().to_dicts(),
            "placebo_pool_rows": int((~ok["event"]).sum())}


def study(B: int = 4000) -> dict:
    maps = load_maps()
    bars = _bars(sorted(maps))
    rows = hour_rows(maps, bars)
    cov, cinfo = covered_hours()
    df = pl.DataFrame(rows).filter(pl.col("h").is_in(list(cov)) & (pl.col("exc") >= MIN_EXC))
    lq = C.lake().read_asof("liquidations", C.LAKE_AS_OF, symbols=sorted(maps), start=T0, end=T1, filters={"venue": "bybit"},
                            columns=["symbol", "event_ts", "side", "price", "size"])
    y = (lq.with_columns((pl.col("event_ts").dt.epoch("ms") // C.H1 * C.H1).alias("h"), (pl.col("price") * pl.col("size")).alias("usd"))
           .group_by(["symbol", "h", "side"]).agg(pl.col("usd").sum()))
    df = df.join(y, on=["symbol", "h", "side"], how="left").with_columns(pl.col("usd").fill_null(0.0))
    df = df.with_columns((pl.col("usd") / 1000).log1p().alias("Y"), pl.col("exc").log().alias("le"))
    diffs, days, half, ue, up, dist = [], [], [], [], [], []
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
            diffs.append(Y - py[j])
            days.append(h // C.DAY)
            half.append(h < C.ms(SPLIT))
            ue.append(usd)
            up.append(pu[j])
            dist.append(abs(pe[j] - le))
    d, dy, hf = np.array(diffs), np.array(days), np.array(half)
    res = {"coverage": cinfo, "events_considered": int(df["event"].sum()), "matched": int(len(d))}
    if len(d) < 30:
        res["verdict_input"] = "too few (< 30 matched events)"
        C.save("lq4f.json", res)
        return res
    draws = C.boot_mean(d, dy, B=B)
    res.update({"mean": float(d.mean()), "median": float(np.median(d)), "share_positive": float((d > 0).mean()),
                "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
                "p_reg": C.p_ge(draws, 0.0), "p_opp": C.p_le(draws, 0.0), "days": int(len(np.unique(dy))),
                "usd_ratio_event_over_placebo": float(np.sum(ue) / max(np.sum(up), 1e-9)),
                "halves": {"first": {"n": int(hf.sum()), "mean": float(d[hf].mean()) if hf.any() else None},
                           "second": {"n": int((~hf).sum()), "mean": float(d[~hf].mean()) if (~hf).any() else None}},
                "match_dist_median": float(np.median(dist))})
    C.save("lq4f.json", res)
    return res


if __name__ == "__main__":
    print(study() if "study" in sys.argv else counts())
