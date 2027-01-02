"""OVL-V11-EQCAP run (frozen at the premise commit; executed only after registration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11cap.run

Primary: V11's frozen engine with the official equity class's total budget capped at 0.15 (excess pro rata over the other live
markets), the IDM on V11VT's held weekly correlation pairs, tau re-fitted (one scalar) so that P1's realised daily-sampled vol
equals V11's (premise target); D = net Sharpe(capped) - net Sharpe(V11) per cell (daily net returns, sqrt 252). Lines per cell =
widest q05 / q95 over the premise's placebo families (RCAP and RCLUS, raw and centred; fixed numbers in premise.json) and the real
pair's centred stationary week bootstrap (13-week blocks, 2,000 draws, both skews; computed here). Verdicts: v11hrp.common
verdict_is (supports iff D_IS > 0 and D_IS > hi_IS and every period's D >= its lo; contradicts iff D_IS < lo_IS) and verdict_ho.
Arms (no verdict weight): the cap with the engine's daily IDM (V11VT's bearing); the weekly IDM without the tau re-fit; caps 0.12
(HRP's equity budget) and 0.18; both streams at 2x costs; return, vol, max DD, worst-5 % week, class budgets, IDM, the bare NW t.
"""

from __future__ import annotations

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
        raise SystemExit("V11CAP: premise.json missing (RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"V11CAP: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    if pr["registered"]["cap"] != C.CAP:
        raise SystemExit("V11CAP: cap differs from the premise")
    return pr


def perf(x: pd.Series) -> dict:
    x = x.dropna()
    eq = np.cumprod(1 + x.to_numpy())
    wk = x.groupby(x.index.to_period("W-FRI")).sum()
    from ai_trader.research.v11hrp import common as H

    return {"n": int(len(x)), "sharpe": H.sharpe(x), "ann_ret": float(x.mean() * 252), "ann_vol": float(x.std(ddof=1) * math.sqrt(252)),
            "max_dd": float((1 - eq / np.maximum.accumulate(eq)).max()), "worst5_week": float(wk[wk <= wk.quantile(0.05)].mean())}


def cells_lines(s: pd.Series, ref: pd.Series, pr: dict, seed: int) -> tuple[dict, dict, dict]:
    from ai_trader.research.v11hrp import common as H

    dc = H.d_cells(s, ref)
    bf = H.boot_family(s, ref, seed=seed)
    lines = {}
    for c in C.CELLS:
        pl = pr["registered"]["placebo_lines"][c]
        v = np.r_[bf[c]["plus"], bf[c]["minus"]]
        lines[c] = {"lo": min(pl["lo"], C.q(v, 0.05)), "hi": max(pl["hi"], C.q(v, 0.95)), "placebo_lo": pl["lo"], "placebo_hi": pl["hi"],
                    "boot_lo": C.q(v, 0.05), "boot_hi": C.q(v, 0.95)}
    return dc, lines, bf


def pvals(D: float, c: str, bf: dict, worlds) -> dict:
    """One-sided p's, the most conservative over the families (raw and centred placebo worlds, both bootstrap skews)."""
    ci = C.CELLS.index(c)
    fams = []
    for k in ("rcap", "rclus"):
        a = worlds[f"{k}_D"][:, ci]
        fams += [a, a - np.median(a)]
    fams += [bf[c]["plus"], bf[c]["minus"]]
    return {"p_hi": max(float(np.mean(f >= D)) for f in fams), "p_lo": max(float(np.mean(f <= D)) for f in fams)}


def main() -> dict:
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.trendsr import run as R

    t0 = time.time()
    pr = gate()
    pre, M, SIG = C.base()
    uni = C.universe(pre, M, SIG)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    if C.sha16(off) != pr["registered"]["official_sha16"]:
        raise SystemExit("V11CAP: the official V11 stream changed since the premise (RB-1)")
    mem = C.eq_members(pre)
    if [pre.names[i] for i in np.flatnonzero(mem)] != pr["registered"]["equity_members"]:
        raise SystemExit("V11CAP: equity members differ from the premise")
    target = pr["registered"]["target_p1_vol"]
    wp = C.weekly_pairs(pre, uni)
    worlds = np.load(C.OUT / "premise_worlds.npz")
    s, m, W, idm = C.capped_stream(pre, M, SIG, uni, mem, C.CAP, wp, target)
    dc, lines, bf = cells_lines(s, off, pr, C.SEED + 101)
    v_is = H.verdict_is(dc, lines)
    v_ho = H.verdict_ho(v_is, dc, lines)
    res = {"version": C.VERSION, "ts": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "cells": dc, "lines": lines,
           "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "p": {c: pvals(dc[c]["D"], c, bf, worlds) for c in ("IS", "HO")},
           "tau_mult": m, "p1_vol": C.p1_vol(s), "target_p1_vol": target}
    C.log("primary", {c: round(dc[c]["D"], 4) for c in C.CELLS}, res["verdicts"], res["p"], round(m, 4))
    j = H.pair_frame(s, off)
    x = j.loc[C.IS0:C.IS1]
    res["corr_IS"] = float(np.corrcoef(x.a, x.b)[0, 1])
    res["perf"] = {nm: {c: perf(y[C.cell_mask(y.index, c)]) for c in C.CELLS} for nm, y in (("capped", s), ("v11", off))}
    d = x.a * (x.b.std(ddof=1) / x.a.std(ddof=1)) - x.b
    res["bare_nw_t_volmatched_IS"] = R.nw_t(d.to_numpy())[0]
    res["ann_diff_volmatched_IS"] = float(d.mean() * 252)
    rows = C.cell_mask(pre.dates, "IS")
    n = uni.sum(axis=1)
    W1 = np.where(uni, 1.0 / np.maximum(n, 1)[:, None], 0.0)
    res["class_budget_IS"] = {c: {"capped": float(W[rows][:, pre.cls == c].sum(axis=1).mean()), "v11": float(W1[rows][:, pre.cls == c].sum(axis=1).mean())}
                              for c in sorted(set(pre.cls))}
    idm0 = C.idm_of(pre, M, uni, W1)
    res["idm_IS"] = {"capped_weekly_q50": C.q(idm[rows], 0.5), "v11_daily_q50": C.q(idm0[rows], 0.5)}
    # per-class P&L share is not computed (sizes only); class-level Sharpe differences would be a post hoc dissection
    # ---------------------------------------------------------------- arms
    arms = {}
    specs = (("daily_idm", dict(weekly_idm=False)), ("no_refit", dict(refit_tau=False)), ("cap_0.12", dict(cap=0.12)),
             ("cap_0.18", dict(cap=0.18)), ("cost_2x", dict(cost_mult=2.0)))
    for nm, kw in specs:
        cap = kw.pop("cap", C.CAP)
        cm = kw.get("cost_mult", 1.0)
        ref = off if cm == 1.0 else C.simulate_c(pre, M, SIG, cost_mult=cm)
        tg = target if cm == 1.0 else C.p1_vol(ref)
        sa, ma, _, _ = C.capped_stream(pre, M, SIG, uni, mem, cap, wp, tg, **kw)
        dca, la, _ = cells_lines(sa, ref, pr, C.SEED + 202)
        ri = H.verdict_is(dca, la)
        arms[nm] = {"cells": dca, "lines": la, "tau_mult": ma, "reading_is": ri, "reading_ho": H.verdict_ho(ri, dca, la),
                    "perf_IS": perf(sa.loc[C.IS0:C.IS1])}
        C.log("arm", nm, {c: round(dca[c]["D"], 4) for c in C.CELLS}, round(ma, 4))
    res["arms"] = arms
    res["elapsed_s"] = round(time.time() - t0)
    C.save("res.json", res)
    pd.DataFrame({"capped": s, "v11": off}).to_parquet(C.guard(C.OUT / "streams.parquet"))
    C.log("cells", {c: (round(dc[c]["D"], 4), round(lines[c]["lo"], 3), round(lines[c]["hi"], 3)) for c in C.CELLS})
    C.log("verdicts", res["verdicts"], res["p"], res["elapsed_s"])
    return res


if __name__ == "__main__":
    main()
