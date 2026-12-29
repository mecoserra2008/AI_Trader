"""H-S3, H-VC6, H-VC7: forward-only event studies from 2026-11-08 on the 23-symbol 1h universe (UNTESTED1 batch 1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.events
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research import evaluate as ev
from ai_trader.research import vector_study as vs
from ai_trader.research.frame import market_frame
from ai_trader.research.regimes import label
from ai_trader.research.untested1.common import AS_OF, FWD_FROM, nw_t, save_json

LOW = {"R1", "R4", "R7"}
HIGH = {"R2", "R3", "R5", "R6", "R8", "R9"}


def cluster(df: pl.DataFrame, col: str) -> dict:
    g = df.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan()).group_by("event_ts").agg(pl.col(col).mean()).sort("event_ts")
    t = nw_t(g[col].to_numpy(), int(np.floor(4 * (max(g.height, 1) / 100) ** (2 / 9))))  # evaluate.newey_west_t's automatic lag
    t["n_events"] = df.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan()).height
    t["n_clusters"] = g.height
    return t


def h_s3() -> dict:
    rows = []
    last_bar = None
    for sym in vs.UNIVERSE:
        f = market_frame(sym, "1h", AS_OF, flow=True)
        if f.height < 500:
            continue
        f = label(f, 1.0)
        last_bar = f["event_ts"].max() if last_bar is None else max(last_bar, f["event_ts"].max())
        evs = ev.shock_events(f, 4.0, 24)
        if evs.height == 0:
            continue
        fp = ev.forward_paths(f, [24]).with_columns(f["cell"].alias("cell"))
        sub = fp[evs["i"].to_list()].with_columns(evs["shock_sign"].alias("sign"), pl.lit(sym).alias("symbol"))
        rows.append(sub.filter(pl.col("event_ts") >= FWD_FROM))
    p = pl.concat(rows).with_columns((pl.col("fwd_z_24") * pl.col("sign")).alias("sz")).filter(pl.col("sz").is_not_null() & pl.col("sz").is_not_nan())
    low = p.filter(pl.col("cell").is_in(list(LOW)))
    high = p.filter(pl.col("cell").is_in(list(HIGH)))
    rl, rh = cluster(low, "sz"), cluster(high, "sz")
    by_cell = {c: {"n": int(g.height), "mean": float(g["sz"].mean())} for (c,), g in p.group_by(["cell"]) if c is not None}
    due = rl["n_events"] >= 30 and rh["n_events"] >= 30
    if not due:
        v = "not_due"
    elif rl["mean"] > 0 and rl["p_gt"] < 0.05 and rh["mean"] < 0 and rh["p_lt"] < 0.05:
        v = "supports"
    elif (rl["mean"] < 0 and rl["p_lt"] < 0.05) or (rh["mean"] > 0 and rh["p_gt"] < 0.05):
        v = "contradicts"
    else:
        v = "inconclusive"
    return {"low": rl, "normal_high": rh, "by_cell": by_cell, "n_events": p.height, "first": str(p["event_ts"].min()),
            "last": str(p["event_ts"].max()), "last_bar": str(last_bar), "verdict": v,
            "decisive_p": max(rl["p_gt"], rh["p_lt"])}


def h_vc() -> dict:
    panel = vs.event_panel(as_of=AS_OF)
    last_bar = None
    for sym in ("BTCUSDT",):
        last_bar = market_frame(sym, "1h", AS_OF, funding=False, oi=False)["event_ts"].max()
    fwd = panel.filter(pl.col("event_ts") >= FWD_FROM)
    # H-VC6
    thin = fwd.filter((pl.col("thin") == True) & pl.col("sz_24").is_not_nan())  # noqa: E712
    r6 = cluster(thin, "sz_24")
    if r6["n_events"] < 30:
        v6 = "not_due"
    elif r6["mean"] < 0 and r6["t"] < -2:
        v6 = "supports"
    elif r6["mean"] > 0 and r6["t"] > 2:
        v6 = "contradicts"
    else:
        v6 = "inconclusive"
    nonthin = cluster(fwd.filter((pl.col("thin") == False) & pl.col("sz_24").is_not_nan()), "sz_24")  # noqa: E712
    # H-VC7
    elig = fwd.filter(pl.col("event_ts") <= last_bar - timedelta(hours=168))
    res = elig.filter(pl.col("vc3").is_in(["reject", "break"])).with_columns((pl.col("vc3") == "break").cast(pl.Float64).alias("against"))
    k, n = int(res["against"].sum()), res.height
    pz = (k - 0.52 * n) / np.sqrt(n * 0.52 * 0.48) if n else float("nan")
    from scipy import stats
    p_gt = float(stats.binomtest(k, n, 0.52, alternative="greater").pvalue) if n else float("nan")
    p_lt = float(stats.binomtest(k, n, 0.52, alternative="less").pvalue) if n else float("nan")
    ct = cluster(res.with_columns(pl.col("against") - 0.52), "against")
    counts = {c: int((elig["vc3"] == c).sum()) for c in ("reject", "break", "unresolved", "no_touch", "no_data")}
    if n and k / n > 0.52 and pz > 2:
        v7 = "supports"
    elif n and k / n < 0.52 and pz < -2:
        v7 = "contradicts"
    else:
        v7 = "inconclusive"
    return {"H-VC6": {**r6, "non_thin_reference": nonthin, "verdict": v6, "decisive_p": r6["p_lt"],
                      "first": str(thin["event_ts"].min()), "last": str(thin["event_ts"].max())},
            "H-VC7": {"p_against": k / n if n else float("nan"), "k": k, "n": n, "binom_z_vs_052": float(pz), "p_gt_exact": p_gt,
                      "p_lt_exact": p_lt, "cluster_t": ct["t"], "n_clusters": ct["n_clusters"], "counts": counts,
                      "eligible_last": str(last_bar - timedelta(hours=168)), "verdict": v7, "decisive_p": p_gt},
            "vector_events_fwd": fwd.height, "last_bar": str(last_bar)}


def run() -> dict:
    out = {"as_of": AS_OF, "H-S3": h_s3()}
    out.update(h_vc())
    save_json("events_results.json", out)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
