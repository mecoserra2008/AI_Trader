"""Post-hoc sensitivities of REP-WICK-TF-X, written AFTER the registered result (not verdicts; report section 4).

(1) the truth window narrowed to the unit's own minute (cTrader excursion in minute i against its close at i - 1);
(2) the placebo LEVEL of the registered rule with the cTrader series shifted by +/- 1 day (the premise kept only SDs);
(3) units with x >= 40 bp. Writes data/research/xvtf/posthoc_wick.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1         --name xvtf -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvtf.posthoc
"""
import json, math
import numpy as np, polars as pl
from ai_trader.research.xvtf import common as C, data as D, premise as P
ov, un = C.load("premise_overlap.json"), C.load("premise_units.json")
by, bars = P._by_all(), P._bars_all()
U = pl.read_parquet(C.OUT / "res_wick_units.parquet")
out = {}
# (1) same-minute truth: y over minute i only, ref = cTrader close at i-1
rows = []
for p in P.PERPS:
    G = D.grid(p, ov["truth"][p], by)
    idx = {int(t): i for i, t in enumerate(G["t"])}
    for r in U.filter(pl.col("symbol") == p).iter_rows(named=True):
        i = idx[r["t"]]
        if not (G["cfresh"][i] and G["cfresh"][i - 1]):
            continue
        ref = G["ccl"][i - 1]
        y = math.log(G["chi"][i] / ref) if r["dir"] > 0 else math.log(ref / G["clo"][i])
        rows.append({"symbol": p, "x": r["x_bp"], "y1": 1e4 * y, "local1": 1e4 * y < r["x_bp"] / 3})
S = pl.DataFrame(rows)
out["same_minute"] = {"n": S.height, "share_local": float(S["local1"].mean()), "median_y_over_x": float((S["y1"] / S["x"]).median())}
# (2) placebo level: the registered unit rule with the cTrader series shifted +/- 1 day
for sh in C.PLACEBO_SHIFTS:
    W = P.wick_units(by, bars, ov["truth"], sh, un["wick"]["k_registered"]).filter(pl.col("truth"))
    out[f"placebo_{sh}"] = {"n": W.height, "share_local": float(W["local"].cast(pl.Float64).mean())}
# (3) larger units only
out["x_ge_40bp"] = {"n": U.filter(pl.col("x_bp") >= 40).height, "share_local": float(U.filter(pl.col("x_bp") >= 40)["local"].cast(pl.Float64).mean())}
C.save("posthoc_wick.json", out)
print(json.dumps(out, indent=1))
