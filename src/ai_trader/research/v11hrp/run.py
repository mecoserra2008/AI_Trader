"""OVL-V11-HRP run (frozen at the premise commit; executed only after registration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11hrp.run

Primary: HRP budgets (single linkage, trailing-252 correlation of W-FRI week sums, monthly origins) in V11's frozen engine vs
V11's 1/n budgets; D = net Sharpe(HRP) - net Sharpe(V11) per cell. Lines per cell = widest q05 / q95 over the premise's placebo
families (PERM / RTREE, raw and centred; fixed numbers in premise.json) and the centred stationary block bootstrap of the real
paired weeks (both skews; computed here). Verdicts: common.verdict_is / verdict_ho.
Arms (no verdict weight): Ward linkage; daily-return correlations; both streams at 2x costs; worst-5 % week; return, vol, drawdown,
cost drag; class budget shares; the bare Newey-West t of the vol-matched daily difference.
"""

from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C


def gate() -> dict:
    p = C.OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("V11HRP: premise.json missing (RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"V11HRP: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    if pr["registered"]["corr_kind"] != C.CORR_KIND:
        raise SystemExit("V11HRP: correlation input differs from the premise")
    return pr


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def hrp_stream(pre, M, SIG, uni, kind: str, method: str, cost_mult: float = 1.0):
    mats = C.origin_mats(pre, uni, kind)
    vecs = [(t, cols, C.w_hrp(R, method)) for t, cols, R in mats]
    W = C.daily_weights(pre, uni, vecs)
    return C.simulate_w(pre, M, SIG, W=W, cost_mult=cost_mult), W


def perf(x: pd.Series) -> dict:
    x = x.dropna()
    eq = np.cumprod(1 + x.to_numpy())
    wk = x.groupby(x.index.to_period("W-FRI")).sum()
    return {"n": int(len(x)), "sharpe": C.sharpe(x), "ann_ret": float(x.mean() * 252), "ann_vol": float(x.std(ddof=1) * math.sqrt(252)),
            "max_dd": float((1 - eq / np.maximum.accumulate(eq)).max()), "worst5_week": float(wk[wk <= wk.quantile(0.05)].mean())}


def cells_lines(s: pd.Series, off: pd.Series, pr: dict, seed: int) -> tuple[dict, dict]:
    dc = C.d_cells(s, off)
    bf = C.boot_family(s, off, seed=seed)
    lines = {}
    for c in C.CELLS:
        pl = pr["registered"]["placebo_lines"][c]
        v = np.r_[bf[c]["plus"], bf[c]["minus"]]
        lines[c] = {"lo": min(pl["lo"], C.q(v, 0.05)), "hi": max(pl["hi"], C.q(v, 0.95)), "placebo_lo": pl["lo"], "placebo_hi": pl["hi"],
                    "boot_lo": C.q(v, 0.05), "boot_hi": C.q(v, 0.95)}
    return dc, lines


def pvals(D: float, c: str, s: pd.Series, off: pd.Series, worlds, seed: int) -> dict:
    """One-sided p's, the most conservative over the families (raw and centred placebo worlds, both bootstrap skews)."""
    ci = C.CELLS.index(c)
    fams = []
    for k in ("perm", "rtree"):
        a = worlds[k][:, ci]
        fams += [a, a - np.median(a)]
    bf = C.boot_family(s, off, seed=seed)[c]
    fams += [bf["plus"], bf["minus"]]
    p_hi = max(float(np.mean(f >= D)) for f in fams)
    p_lo = max(float(np.mean(f <= D)) for f in fams)
    return {"p_hi": p_hi, "p_lo": p_lo}


def main() -> dict:
    t0 = time.time()
    pr = gate()
    pre, M = C.setup()
    SIG = F.signals(pre, M)
    uni = C.universe(pre, M, SIG)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    if sha16(off) != pr["registered"]["official_sha16"]:
        raise SystemExit("V11HRP: the official V11 stream changed since the premise (RB-1)")
    worlds = np.load(C.OUT / "premise_worlds.npz")
    s, W = hrp_stream(pre, M, SIG, uni, C.CORR_KIND, "single")
    dc, lines = cells_lines(s, off, pr, C.SEED + 101)
    v_is = C.verdict_is(dc, lines)
    v_ho = C.verdict_ho(v_is, dc, lines)
    res = {"version": C.VERSION, "ts": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "cells": dc, "lines": lines,
           "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho},
           "p": {c: pvals(dc[c]["D"], c, s, off, worlds, C.SEED + 101) for c in ("IS", "HO")}}
    j = C.pair_frame(s, off)
    res["corr_IS"] = float(np.corrcoef(j.a.loc[C.IS0:C.IS1], j.b.loc[C.IS0:C.IS1])[0, 1])
    res["perf"] = {nm: {c: perf(x[C.cell_rows(x.index, c)]) for c in C.CELLS} for nm, x in (("hrp", s), ("v11", off))}
    # cost drag (cost / NAV summed, per year of the engine's life) and the bare NW t (for the record; not a verdict rule)
    from ai_trader.research.trendsr import run as R

    x = j.loc[C.IS0:C.IS1]
    d = x.a * (x.b.std(ddof=1) / x.a.std(ddof=1)) - x.b
    res["bare_nw_t_volmatched_IS"] = R.nw_t(d.to_numpy())[0]
    res["ann_diff_volmatched_IS"] = float(d.mean() * 252)
    # class budget shares (time average over IS days)
    rows = (pre.dates >= C.IS0) & (pre.dates <= C.IS1)
    n = uni.sum(axis=1)
    W1 = np.where(uni, 1.0 / np.maximum(n, 1)[:, None], 0.0)
    res["class_budget_IS"] = {c: {"hrp": float(W[rows][:, pre.cls == c].sum(axis=1).mean()), "v11": float(W1[rows][:, pre.cls == c].sum(axis=1).mean())}
                              for c in sorted(set(pre.cls))}
    # ---------------------------------------------------------------- arms
    arms = {}
    for nm, kind, method, cm in (("ward", C.CORR_KIND, "ward", 1.0), ("daily_corr", "daily", "single", 1.0), ("cost_2x", C.CORR_KIND, "single", 2.0)):
        sa, _ = hrp_stream(pre, M, SIG, uni, kind, method, cm)
        ref = off if cm == 1.0 else C.simulate_w(pre, M, SIG, cost_mult=cm)
        dca, la = cells_lines(sa, ref, pr, C.SEED + 202)
        arms[nm] = {"cells": {c: dca[c] for c in C.CELLS}, "lines": la, "reading_is": C.verdict_is(dca, la), "reading_ho": C.verdict_ho(C.verdict_is(dca, la), dca, la)}
        C.log("arm", nm, {c: round(dca[c]["D"], 3) for c in C.CELLS})
    res["arms"] = arms
    res["elapsed_s"] = round(time.time() - t0)
    C.save("res.json", res)
    pd.DataFrame({"hrp": s, "v11": off}).to_parquet(C.guard(C.OUT / "streams.parquet"))
    C.log("cells", {c: (round(dc[c]["D"], 4), round(lines[c]["lo"], 3), round(lines[c]["hi"], 3)) for c in C.CELLS})
    C.log("verdicts", res["verdicts"], res["p"])
    return res


if __name__ == "__main__":
    main()
