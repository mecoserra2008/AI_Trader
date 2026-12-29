"""XVTF registered statistics (block XVTF in research/hypotheses.yaml). Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xvtf --"
    XVTF_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvtf.run [wick|rv4]

RB-1: refuses unless premise.gate() passes and every XVTF id is in the registry (XVTF_REGISTRY patches it in memory when
the working tree lags origin). The unit definitions, the truth per pair and K come from the committed premise outputs
(premise_overlap.json, premise_units.json). Writes res_<id>.json.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import premise as P

IDS = ("D-XVTF-0", "REP-WICK-TF-X", "REP-RV4-TF-X", "MEC-XT-LEAD", "REP-WICK-TF-X-L", "REP-RV4-TF-X-L")


def registry() -> dict:
    import yaml

    from ai_trader.research import hypotheses as H

    env = os.environ.get("XVTF_REGISTRY")
    if env:
        reg = yaml.safe_load(open(env, encoding="utf-8").read())["hypotheses"]
        H.registry = lambda: reg          # in-memory patch only; research/hypotheses.yaml is not touched
        return reg
    return H.registry()


def require() -> None:
    P.gate()
    reg = registry()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def _stamp() -> dict:
    return {"computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION, "as_of": C.iso(C.AS_OF)}


def _per(d: pl.DataFrame, col: str) -> dict:
    return {s: {"n": g.height, "mean": float(g[col].cast(pl.Float64).mean())} for (s,), g in d.group_by(["symbol"])}


# ============================================================================ REP-WICK-TF-X (primary)
def wick_parts(W: pl.DataFrame) -> dict:
    out = {}
    for j, q in enumerate(C.PARTS):
        w = W.filter(pl.col("part") == q)
        cell = C.share_cell(w["local"].cast(pl.Float64).to_numpy(), w["cl"].to_numpy(), w["day"].to_numpy(), C.SEED + j)
        cell["per_symbol"] = _per(w, "local") if w.height else {}
        out[q] = cell
    return out


def wick() -> dict:
    require()
    ov, un = C.load("premise_overlap.json"), C.load("premise_units.json")
    k = un["wick"]["k_registered"]
    by, bars = P._by_all(), P._bars_all()
    W = P.wick_units(by, bars, ov["truth"], 0, k)
    n_cand = W.height
    W = W.filter(pl.col("truth"))
    parts = wick_parts(W)
    ratio = (W["y_bp"] / W["x_bp"]).to_numpy() if W.height else np.array([])
    desc = {"k_registered": k, "units_candidates": n_cand, "units_with_truth": W.height,
            "median_x_bp": float(W["x_bp"].median()) if W.height else None,
            "median_y_over_x": float(np.median(ratio)) if len(ratio) else None,
            "share_cTrader_opposite": float(np.mean(ratio < 0)) if len(ratio) else None,
            "by_direction": {("up" if d > 0 else "down"): {"n": g.height, "share": float(g["local"].cast(pl.Float64).mean())}
                             for (d,), g in W.group_by(["dir"])} if W.height else {},
            "units_k_ge_1": {"n": W.filter(pl.col("k") >= 1).height,
                             "share": float(W.filter(pl.col("k") >= 1)["local"].cast(pl.Float64).mean()) if W.filter(pl.col("k") >= 1).height else None},
            "mark_arm": "void: the lake holds Bybit mark bars at 1h / 4h / 1d only (no 1m mark); META3 data gap 5"}
    dec = max(parts[q]["p"] for q in C.PARTS)
    dec_an = max(parts[q]["p_an"] for q in C.PARTS)
    r = {**_stamp(), "parts": parts, "decisive": dec, "decisive_analytic": dec_an, "descriptive": desc}
    C.save("res_wick.json", r)
    W.select("symbol", "t", "part", "cl", "x_bp", "sig_bp", "k", "dir", "y_bp", "local").write_parquet(C.out("res_wick_units.parquet"))
    return r


# ============================================================================ REP-RV4-TF-X (secondary)
def rv4() -> dict:
    require()
    ov = C.load("premise_overlap.json")
    by = P._by_all()
    R, dropped = P.rv4_units(by, ov["truth"])
    reg = R.filter(~pl.col("symbol").is_in(list(C.RV4_DESCRIPTIVE_ONLY)))
    parts = {}
    for j, q in enumerate(C.PARTS):
        x = reg.filter(pl.col("part") == q)
        cell = C.mean_cell(x["Rc"].to_numpy(), x["cl"].to_numpy(), x["day"].to_numpy(), C.SEED + 10 + j)
        cell["descriptive"] = {"mean_R_unclipped": float(x["R"].mean()) if x.height else None,
                               "median_R": float(x["R"].median()) if x.height else None,
                               "median_R_best": float(x["R_best"].median()) if x.height else None,
                               "median_abs_exc_bp": float(x["exc_bp"].abs().median()) if x.height else None,
                               "per_symbol": _per(x, "Rc") if x.height else {}}
        parts[q] = cell
    cl = R.filter(pl.col("symbol").is_in(list(C.RV4_DESCRIPTIVE_ONLY)))
    desc_cl = {q: {"n": cl.filter(pl.col("part") == q).height,
                   "mean_Rc": float(cl.filter(pl.col("part") == q)["Rc"].mean()) if cl.filter(pl.col("part") == q).height else None}
               for q in C.PARTS}
    dec = max(parts[q]["p"] for q in C.PARTS)
    dec_an = max(parts[q]["p_an"] for q in C.PARTS)
    r = {**_stamp(), "parts": parts, "decisive": dec, "decisive_analytic": dec_an, "dropped_no_b_at_plus60": dropped,
         "descriptive_CLUSDT": desc_cl}
    C.save("res_rv4.json", r)
    R.write_parquet(C.out("res_rv4_units.parquet"))
    return r


if __name__ == "__main__":
    for step in sys.argv[1:] or ("wick", "rv4"):
        res = globals()[step]()
        C.log(step, {q: {k: res["parts"][q].get(k) for k in ("n", "days", "gate_ok", "share", "lb95", "ub95", "p", "p_an", "pass", "fail")} for q in C.PARTS})
