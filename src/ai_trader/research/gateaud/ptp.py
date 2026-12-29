"""AUD-PTP: the driftless first-passage p_tp the live desk uses (desk/contract.py p_tp_driftless; agent/session.py
p_first: b / (a + b) in log space) against realised first passage on lake 1h last-price bars (premise step: the lake's
5m last bars hold BTCUSDT only, to 2026-09-27, so the registered resolution is 1h; BTC 5m is a descriptive check).

Origins: daily 00:00 UTC, both sides, universe L. Entry = close of the bar ending at the origin. Bracket in log space:
stop d = k x sigma_4h (robust_bc forecast for the 4h bar opening at the origin), target m x d, so p_tp = 1 / (1 + m).
Outcome y = 1 if the target is reached first on bar highs / lows, worst-case ordering (stop first when both fall in one
bar); a path with neither after 8 weeks gets y = p_tp (execution.gate's rule for open simulations).
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from .nu import L, zs


FREQ = "1h"
BAR_MS = {"1h": C.H1, "5m": 5 * C.MIN}


def bars5(sym: str, as_of: datetime = C.AS_OF, freq: str = FREQ) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", as_of, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": freq},
                         columns=["event_ts", "high", "low", "close"])
    b = b.filter((pl.col("low") > 0) & (pl.col("high") >= pl.col("low"))).sort("event_ts")
    return b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts"))


def coverage(freq: str = FREQ) -> dict:
    out = {}
    bm = BAR_MS[freq]
    for s in L:
        b = bars5(s, freq=freq)
        if b.height == 0:
            out[s] = None
            continue
        ts = b["ts"].to_numpy()
        gaps = int((np.diff(ts) > bm).sum())
        out[s] = {"first": C.iso(int(ts[0])), "last": C.iso(int(ts[-1])), "bars": int(len(ts)), "gaps": gaps,
                  "origins_IS": int(sum(1 for o in range(C.PTP_IS[0], C.PTP_IS[1], C.DAY) if ts[0] <= o - bm)),
                  "origins_HO": int(sum(1 for o in range(C.PTP_HO[0], C.PTP_HO[1], C.DAY) if ts[0] <= o - bm and o + C.PTP_HOLD <= ts[-1] + bm))}
    return out


def outcomes(sym: str, lo: int, hi: int, *, hold: int = C.PTP_HOLD, freq: str = FREQ) -> pl.DataFrame:
    """y per (origin, side, k, m) for one symbol, origins in [lo, hi) whose full 8-week window is in the data."""
    bm = BAR_MS[freq]
    b = bars5(sym, freq=freq)
    if b.height == 0:
        return pl.DataFrame()
    ts, hi_, lo_, cl = (b[c].to_numpy() for c in ("ts", "high", "low", "close"))
    z = zs(sym, "4h")
    rows = []
    for o in range(lo, hi, C.DAY):
        k4 = int(np.searchsorted(z["ev"], o, side="left"))
        if k4 >= len(z["ev"]) or z["ev"][k4] != o or not np.isfinite(z["sig"][k4]) or z["sig"][k4] <= 0:
            continue
        sig = float(z["sig"][k4])
        i0 = int(np.searchsorted(ts, o - bm))
        if i0 >= len(ts) or ts[i0] != o - bm or o + hold > ts[-1] + bm:
            continue
        e = float(cl[i0])
        i1 = int(np.searchsorted(ts, o + hold))
        if i1 <= i0 + 1:
            continue
        up = np.maximum.accumulate(np.log(hi_[i0 + 1:i1] / e))
        dn = np.minimum.accumulate(np.log(lo_[i0 + 1:i1] / e))
        n = len(up)
        for k in C.PTP_K:
            d = k * sig
            for m in C.PTP_M:
                p = 1.0 / (1.0 + m)
                # long: target +m d on highs, stop -d on lows; short: target -m d on lows, stop +d on highs
                for side, it, ist in ((1, int(np.searchsorted(up, m * d, "left")), int(np.searchsorted(-dn, d, "left"))),
                                      (-1, int(np.searchsorted(-dn, m * d, "left")), int(np.searchsorted(up, d, "left")))):
                    if it >= n and ist >= n:
                        y, res = p, "open"
                    elif it < ist:
                        y, res = 1.0, "target"
                    elif it == ist:
                        y, res = 0.0, "tie"        # both in one bar: worst case, stop first
                    else:
                        y, res = 0.0, "stop"
                    rows.append((o, side, k, m, p, y, res))
    if not rows:
        return pl.DataFrame()
    df = pl.DataFrame(rows, schema=["origin", "side", "k", "m", "p", "y", "res"], orient="row")
    return df.with_columns(pl.lit(sym).alias("symbol"))


def panel(lo: int, hi: int, symbols: list[str] = L, freq: str = FREQ) -> pl.DataFrame:
    parts = [outcomes(s, lo, hi, freq=freq) for s in symbols]
    parts = [p for p in parts if p.height]
    return pl.concat(parts) if parts else pl.DataFrame()


def stat(df: pl.DataFrame) -> dict:
    """Pooled primary: equal-weight mean over the 9 cells of mean(y - p); NW SE on the daily series (lag 60 days, the
    8-week overlap). Per cell: mean, NW SE, one-sided p in the observed direction beyond the band, Holm over 9 cells."""
    if df.height == 0:
        return {"n": 0, "mean": None, "p": 1.0, "pass": False, "fail": False}
    d = df.with_columns((pl.col("y") - pl.col("p")).alias("e"))
    cell = d.group_by("origin", "k", "m").agg(pl.col("e").mean().alias("e")).sort("origin")
    daily = cell.group_by("origin").agg(pl.col("e").mean().alias("e"), pl.len().alias("cells")).filter(pl.col("cells") == 9).sort("origin")
    x = daily["e"].to_numpy()
    mean = float(x.mean())
    se = C.nw_se_mean(x, C.PTP_NW_LAG)
    b = C.PTP_BAND

    def pval(mu: float, s: float) -> tuple[float, str]:
        p_hi = C.norm_sf((mu - b) / s)          # H1 mean > +0.02
        p_lo = C.norm_sf((-b - mu) / s)         # H1 mean < -0.02
        return (p_hi, "over") if p_hi <= p_lo else (p_lo, "under")

    p, direc = pval(mean, se)
    cells = {}
    for (k, m), g in d.group_by("k", "m"):
        gd = g.group_by("origin").agg(pl.col("e").mean()).sort("origin")["e"].to_numpy()
        mu, s = float(gd.mean()), C.nw_se_mean(gd, C.PTP_NW_LAG)
        pc, dc = pval(mu, s)
        cells[f"k{k:g}_m{m:g}"] = {"mean": mu, "se": s, "p": pc, "direction": dc, "n_obs": int(g.height),
                                   "share_open": float((g["res"] == "open").mean()), "share_tie": float((g["res"] == "tie").mean()),
                                   "hit": float((g["res"] == "target").mean()), "p_tp": float(g["p"][0])}
    hc = C.holm({k: v["p"] for k, v in cells.items()})
    for k in cells:
        cells[k]["p_holm"] = hc[k]
    by_side = {("long" if s[0] == 1 else "short"): float(g["e"].mean()) for s, g in d.group_by("side")}
    return {"n_obs": int(df.height), "days": int(len(x)), "symbols": int(df["symbol"].n_unique()), "mean": mean, "se": se,
            "ci90": [mean - 1.645 * se, mean + 1.645 * se], "p": p, "direction": direc,
            "inside_band": bool(mean - 1.645 * se >= -b and mean + 1.645 * se <= b), "share_open": float((df["res"] == "open").mean()),
            "share_tie": float((df["res"] == "tie").mean()), "mean_best_case_ties": float((d["e"] + pl.Series((df["res"] == "tie").cast(pl.Float64))).mean()),
            "by_side": by_side, "cells": cells}


def origin_dt(t: int) -> datetime:
    return datetime.fromtimestamp(t / 1000, UTC)
