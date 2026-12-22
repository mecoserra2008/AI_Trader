"""H-MODX-62 (registered a7e8232): sign-or-skip book on the 4h direction cells LINSVM-rz and XGB-raw, net of costs.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage2_econ extract   # slim copy of the 2 cells
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage2_econ run [--record]

Position s_t = sign(p_t - 0.5) if |p_t - 0.5| >= tau else 0, from the 4h close t to t+1; P&L s_t x (exp(r_{t+1}) - 1);
cost c per unit |s_t - s_{t-1}| per series; book = equal notional across the 8 series (USD 1M, 125k each) -> per-bar
return in % of capital = sum over series / 8. tau chosen per cell on llm_in_sample rows at c = 6.5 bp, then frozen.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage2_clf as C

CELLS = ("LINSVM-rz", "XGB-raw")
TAUS = (0.0, 0.005, 0.01, 0.02, 0.03)
C_BASE, C_PEG = 6.5e-4, 3.3e-4
N_TRIALS = 344 + 10
SLIM = D.OUT / "stage2" / "econ_cells.parquet"
BARS_PER_YEAR = 2190


def extract() -> None:
    parts = []
    for s in D.CRYPTO:
        p = C.OUT / f"{s}_4h_rows.parquet"
        parts.append(pl.scan_parquet(p).filter((pl.col("target") == "sign_next") & pl.col("cell").cast(pl.String).is_in(list(CELLS)))
                     .select(pl.col("sym").cast(pl.String), pl.col("cell").cast(pl.String), pl.col("segment").cast(pl.String),
                             pl.col("fold").cast(pl.String), pl.col("row").cast(pl.Int64), pl.col("label_ms").cast(pl.Int64), pl.col("p_cal").cast(pl.Float64)).collect())
    pl.concat(parts).write_parquet(SLIM)


def book(df: pl.DataFrame, tau: float, c: float) -> pl.DataFrame:
    """Per label time: book net / gross return (fraction of capital) and turnover."""
    out = []
    for s in df["sym"].unique().to_list():
        x = df.filter(pl.col("sym") == s).sort("row")
        d = D.load(s, "4h")
        fr = d["fwd_ret"].to_numpy()
        rows = x["row"].to_numpy()
        p = x["p_cal"].to_numpy().astype(float)
        pos = np.where(np.abs(p - 0.5) >= tau, np.sign(p - 0.5), 0.0)
        r = np.expm1(fr[rows])
        prev = np.r_[0.0, pos[:-1]]
        prev[np.r_[True, np.diff(rows) != 1]] = 0.0            # a gap in rows (fold edge / missing bar): flat before
        turn = np.abs(pos - prev)
        out.append(pl.DataFrame({"label_ms": x["label_ms"].to_numpy(), "segment": x["segment"].to_numpy(),
                                 "gross": pos * r / 8, "cost": turn * c / 8, "turn": turn / 8, "active": (pos != 0) / 8}))
    b = pl.concat(out).group_by("label_ms", "segment").agg(pl.col("gross").sum(), pl.col("cost").sum(), pl.col("turn").sum(), pl.col("active").sum())
    return b.with_columns((pl.col("gross") - pl.col("cost")).alias("net")).sort("label_ms")


def stats(b: pl.DataFrame) -> dict:
    x = b["net"].to_numpy()
    if len(x) < 20:
        return {"n": int(len(x))}
    t = H.hac_t(x)
    from scipy import stats as st

    wk = b.with_columns((pl.col("label_ms") // (7 * 86_400_000)).alias("w")).group_by("w").agg(pl.col("net").sum())["net"].to_numpy()
    sr = H.sharpe(x)
    return {"n": int(len(x)), "net_mean_bp": float(x.mean() * 1e4), "gross_mean_bp": float(b["gross"].mean() * 1e4),
            "cost_mean_bp": float(b["cost"].mean() * 1e4), "hac_t": t, "p_gt0": float(st.norm.sf(t)) if math.isfinite(t) else None,
            "sharpe_ann": sr * math.sqrt(BARS_PER_YEAR) if math.isfinite(sr) else None, "turnover_per_bar": float(b["turn"].mean()),
            "active_share": float(b["active"].mean()), "total_return_pct": float(x.sum() * 100), "worst_week_pct": float(wk.min() * 100),
            "sr_per_bar": sr}


def run(record: bool = False) -> dict:
    df = pl.read_parquet(SLIM)
    res = {"cells": {}}
    srs = []
    for cell in CELLS:
        x = df.filter(pl.col("cell") == cell)
        is_ = x.filter(pl.col("segment") == "llm_in_sample")
        sel = {tau: stats(book(is_, tau, C_BASE)) for tau in TAUS}
        tau = max(TAUS, key=lambda t_: sel[t_].get("net_mean_bp", -1e9))
        o = {"tau": tau, "selection_is": sel}
        for seg in ("llm_in_sample", "clean_holdout"):
            xs = x.filter(pl.col("segment") == seg)
            o[seg] = {"base": stats(book(xs, tau, C_BASE)), "peg": stats(book(xs, tau, C_PEG))}
        srs += [v.get("sr_per_bar") for v in sel.values() if v.get("sr_per_bar") is not None]
        res["cells"][cell] = o
    sr_var = float(np.var(srs)) if len(srs) > 1 else 0.0
    for cell in CELLS:
        o = res["cells"][cell]
        x = df.filter((pl.col("cell") == cell) & (pl.col("segment") == "llm_in_sample"))
        o["dsr_is"] = H.dsr(book(x, o["tau"], C_BASE)["net"].to_numpy(), N_TRIALS, sr_var)
    verdict = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        hp = H.holm({c: res["cells"][c][seg]["base"].get("p_gt0", 1.0) or 1.0 for c in CELLS})
        v = {}
        for c in CELLS:
            b, pg = res["cells"][c][seg]["base"], res["cells"][c][seg]["peg"]
            if hp[c] < 0.05 and b.get("net_mean_bp", -1) > 0 and pg.get("net_mean_bp", -1) > 0:
                v[c] = "supports"
            elif b.get("net_mean_bp", 0) < 0 and (1 - (b.get("p_gt0") or 0.5)) < 0.05:
                v[c] = "contradicts"
            else:
                v[c] = "inconclusive"
        verdict[seg] = {"cells": v, "holm": hp,
                        "hypothesis": "supports" if "supports" in v.values() else ("contradicts" if all(x == "contradicts" for x in v.values()) else "inconclusive")}
    res["verdict"] = verdict
    (D.OUT / "stage2" / "econ_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        for seg in ("llm_in_sample", "clean_holdout"):
            rec("H-MODX-62", seg, verdict[seg]["hypothesis"],
                {"per_cell": verdict[seg]["cells"], "holm": verdict[seg]["holm"],
                 "cells": {c: {"tau": res["cells"][c]["tau"], **res["cells"][c][seg]} for c in CELLS},
                 "tau_selection_is": {c: {str(k): v.get("net_mean_bp") for k, v in res["cells"][c]["selection_is"].items()} for c in CELLS},
                 "dsr_is": {c: res["cells"][c]["dsr_is"] for c in CELLS}, "capital_usd": 1_000_000, "n_trials": N_TRIALS},
                data="data/research/modx/stage2/econ_cells.parquet (stage-2 classifier OOS rows); series cache",
                note="sign-or-skip, cost 6.5 bp (3.3 bp sensitivity) per unit turnover; forward read pending at the registered schedule")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract()
    else:
        r = run(record="--record" in sys.argv)
        print(json.dumps({c: {"tau": v["tau"], "IS": v["llm_in_sample"]["base"], "HO": v["clean_holdout"]["base"],
                              "HO_peg": v["clean_holdout"]["peg"].get("net_mean_bp")} for c, v in r["cells"].items()}, indent=1, default=float))
        print(r["verdict"])
