"""Descriptive and EXPLORATORY (post hoc, no verdict) diagnostics for the LIFE report.

- H-LIFE-1 registered forecasts by calendar year (AUC, mean log-loss difference): descriptive.
- POST HOC: the FULL model refitted walk-forward with C = 1.0 (the baseline's CV choice) instead of its own CV choice
  (1e-4): shows whether the IS failure comes from the penalty fixed on a 10-event CV window. Not a test, not recorded.
- POST HOC (descriptive): notice-to-delisting lag and post-notice turnover ratio over [notice, delisting] for all by1h
  events (H-LIFE-6's registered window starts at day 3, after most delistings).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.diag -> data/research/life/diag.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.life import common as C
from ai_trader.research.life import life1 as L1

BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"


def by_year(H: pd.DataFrame) -> dict:
    out = {}
    H = H.assign(y_=pd.to_datetime(H["t"], unit="ms").dt.year, d=H["ll_base"] - H["ll_full"])
    for yr, g in H[(H["t"] >= C.IS0) & (H["t"] <= C.HO1) & ~((H["t"] > C.IS1) & (H["t"] < C.HO0))].groupby("y_"):
        out[int(yr)] = {"rows": int(len(g)), "event_rows": int(g["y"].sum()), "auc_base": C.auc(g["y"], g["p_base"]),
                        "auc_full": C.auc(g["y"], g["p_full"]), "mean_d": float(g.groupby("t")["d"].mean().mean()),
                        "mean_p_full": float(g["p_full"].mean()), "mean_p_base": float(g["p_base"].mean()), "rate": float(g["y"].mean())}
    return out


def posthoc_c1(P: pd.DataFrame, cb: float) -> dict:
    H = L1.walk_forward(P, cb, 1.0, C.HO1)
    return {"llm_in_sample": {k: v for k, v in L1.evaluate(H, C.IS0, C.IS1, boot=False).items() if k in ("dm", "delong", "ll_base", "ll_full")},
            "clean_holdout": {k: v for k, v in L1.evaluate(H, C.HO0, C.HO1, boot=False).items() if k in ("dm", "delong", "ll_base", "ll_full")},
            "by_year": by_year(H)}


def lag_and_collapse() -> dict:
    N = pd.read_parquet(C.out("notices.parquet"))
    N = N[N["kind"] == "perp"]
    have = {p.stem for p in BY1H.glob("*.parquet")}
    rows = []
    for _, r in N.iterrows():
        if r["sym"] not in have:
            continue
        h = pl.read_parquet(BY1H / f"{r['sym']}.parquet", columns=["ts", "qv"]).sort("ts")
        ts, qv = h["ts"].to_numpy(), h["qv"].to_numpy().astype(float)
        a = ts[ts >= r["kt"]]
        if not len(a):
            continue
        g = np.where(np.diff(a) > 3 * C.DAY)[0]
        last = int(a[g[0]]) if len(g) else int(a[-1])
        if last > r["kt"] + 30 * C.DAY:
            continue
        pre = (ts >= r["kt"] - 30 * C.DAY) & (ts < r["kt"])
        post = (ts >= r["kt"]) & (ts <= last)
        if pre.sum() < 24 or post.sum() < 3 or np.median(qv[pre]) <= 0:
            continue
        rows.append({"lag_d": (last - r["kt"]) / C.DAY, "ratio_all_post": float(np.median(qv[post]) / np.median(qv[pre])),
                     "seg": "IS" if r["kt"] < C.CUT else "HO"})
    E = pd.DataFrame(rows)
    return {"n": int(len(E)), "lag_quantiles_d": E["lag_d"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict(),
            "share_within_3d": float((E["lag_d"] <= 3).mean()),
            "ratio_all_post_quantiles": E["ratio_all_post"].quantile([0.25, 0.5, 0.75]).to_dict(),
            "by_seg": E.groupby("seg")["ratio_all_post"].agg(["count", "median"]).to_dict("index")}


def run() -> dict:
    H = pd.read_parquet(C.out("hazards.parquet"))
    P = L1.load_panel()
    r1 = C.load("life1.json")
    res = {"by_year_registered": by_year(H), "posthoc_full_C1": posthoc_c1(P, r1["cv_base"]["C"]), "life6_lag": lag_and_collapse()}
    C.save("diag.json", res)
    return res


if __name__ == "__main__":
    print(json.dumps(C.jsonable(run()), indent=1, default=str)[:5000])
