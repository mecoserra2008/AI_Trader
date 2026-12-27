"""CASCLONG D-CASCLONG-P (recorded liquidations): Bybit L20 recorded liquidation prints (2026-11-08 .. 2026-12-20, the
CASCADE recent window) around S0 cascade bars, and 'print events' (top 1 % of 4h bars by one-sided recorded liquidation
USD / OI notional, pooled window quantile: descriptive only) with their 24 h z_long.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.casclong.liqs   # -> data/research/casclong/liqs.json
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl

from ai_trader.research.casclong import common as C
from ai_trader.research.casclong import data as D
from ai_trader.research.casclong import study as S

REC = D.ROOT / "data" / "research" / "cascade" / "recent"
H, DAY, BAR = D.H, D.DAY, D.BAR


def frame(sym: str) -> pl.DataFrame:
    r = pl.read_parquet(REC / f"{sym}.parquet").with_columns(pl.col("hour").dt.epoch("ms").alias("hms"))
    r = r.with_columns(((pl.col("hms") // BAR + 1) * BAR).alias("close_ms"))
    b = r.group_by("close_ms").agg(pl.col("liq_long_usd").sum(), pl.col("liq_short_usd").sum(), pl.col("traded_usd").sum(), pl.len().alias("nh"))
    p = S.l20_panel(sym)
    t = p["close_ms"].to_numpy()
    rb = p["r_bar"].to_numpy()
    lc = np.r_[0.0, np.cumsum(np.nan_to_num(rb[1:]))]
    fwd = np.full(len(t), np.nan)
    ok = np.zeros(len(t), bool)
    idx = np.arange(len(t) - 6)
    cs = np.r_[0, np.cumsum(~np.isfinite(rb))]
    ok[idx] = ((t[idx + 6] - t[idx]) == 6 * BAR) & ((cs[idx + 7] - cs[idx + 1]) == 0)
    fwd[idx] = lc[idx + 6] - lc[idx]
    fwd[~ok] = np.nan
    ev = (p["pct_doiP_90"].to_numpy() <= D.Q) & (np.abs(p["z_bar"].to_numpy()) >= D.K)
    q = pl.DataFrame({"close_ms": t, "z": fwd / (p["sigma4"].to_numpy() * math.sqrt(6)), "oi_usd": p["oi"].to_numpy() * p["c"].to_numpy(),
                      "ev": ev, "dir": np.sign(p["z_bar"].to_numpy())})
    x = b.filter(pl.col("nh") == 4).join(q, on="close_ms", how="inner").sort("close_ms")
    x = x.with_columns(pl.lit(sym).alias("sym"))
    # recorded liquidations over the next 24 h (the 6 following bars)
    for c in ("liq_long_usd", "liq_short_usd"):
        x = x.with_columns(pl.col(c).shift(-1).rolling_sum(6).shift(-5).alias(f"{c}_next24"))
    return x


def run() -> dict:
    x = pl.concat([frame(s) for s in D.L20], how="vertical_relaxed")
    x = x.with_columns((pl.max_horizontal("liq_long_usd", "liq_short_usd") / pl.col("oi_usd")).alias("share"),
                       pl.when(pl.col("liq_long_usd") >= pl.col("liq_short_usd")).then(-1).otherwise(1).alias("pdir"))
    out = {"bars": x.height, "window": [str(pl.from_epoch(pl.Series([x["close_ms"].min()]), time_unit="ms")[0]),
                                        str(pl.from_epoch(pl.Series([x["close_ms"].max()]), time_unit="ms")[0])]}
    tot = float(x["liq_long_usd"].sum() + x["liq_short_usd"].sum())
    e = x.filter(pl.col("ev"))
    out["s0_events_in_window"] = e.height
    out["s0_event_bar_liq_share_of_total"] = float((e["liq_long_usd"].sum() + e["liq_short_usd"].sum()) / tot) if tot else None
    for lab, sub in (("flush", e.filter(pl.col("dir") < 0)), ("squeeze", e.filter(pl.col("dir") > 0)), ("non_event", x.filter(~pl.col("ev")))):
        out[lab] = {"n": sub.height, "liq_long_over_oi_bp": float((sub["liq_long_usd"] / sub["oi_usd"]).mean() * 1e4) if sub.height else None,
                    "liq_short_over_oi_bp": float((sub["liq_short_usd"] / sub["oi_usd"]).mean() * 1e4) if sub.height else None,
                    "next24_long_over_oi_bp": float((sub["liq_long_usd_next24"] / sub["oi_usd"]).mean() * 1e4) if sub.height else None,
                    "next24_short_over_oi_bp": float((sub["liq_short_usd_next24"] / sub["oi_usd"]).mean() * 1e4) if sub.height else None,
                    "z_long_mean": float(sub["z"].drop_nans().mean()) if sub.height else None}
    thr = float(np.nanquantile(x["share"].to_numpy(), 0.99))
    pe = x.filter((pl.col("share") >= thr) & pl.col("z").is_not_nan())
    out["print_events"] = {"threshold_share_bp": thr * 1e4, "n": pe.height, "days": int((pe["close_ms"] // DAY).n_unique()) if pe.height else 0,
                           "flush": int((pe["pdir"] < 0).sum()), "squeeze": int((pe["pdir"] > 0).sum()),
                           "z_long": C.cluster_mean(pe["z"].to_numpy(), pe["close_ms"].to_numpy() // DAY),
                           "z_long_flush": C.cluster_mean(pe.filter(pl.col("pdir") < 0)["z"].to_numpy(), pe.filter(pl.col("pdir") < 0)["close_ms"].to_numpy() // DAY),
                           "z_long_squeeze": C.cluster_mean(pe.filter(pl.col("pdir") > 0)["z"].to_numpy(), pe.filter(pl.col("pdir") > 0)["close_ms"].to_numpy() // DAY),
                           "overlap_with_s0_events": int(pe["ev"].sum()),
                           "all_bars_z_long": float(x["z"].drop_nans().mean())}
    (D.OUT / "liqs.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=float))
