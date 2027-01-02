"""TFFDIV run (frozen at the premise commit; refuses without the premise's all_pass, the code pins, the parent pins or the input
hashes, RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 \
        --name tffdiv -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffdiv.run

DIR-TFF-AMLF-NQ: mean net vol-standardised 4-week NQ_F return per active report of the rule (+1 when s = z156(asset managers'
net long share) - z156(leveraged funds' net long share) is in its trailing top decile, -1 in its bottom decile), entry at the
first NQ_F close after the TFF release, pooled IS (2010-01 .. 2026-06, exits before 2026-07-01) and per period (2010-18,
2019-22, 2023-26H1) against the premise's surrogate lines; HO (entries from 2026-07-01, exits before 2026-12-22) with its
lines. Arms (no verdict weight; NQ's lines shown for reference): ES (13874A / ES_F); leveraged funds alone (s = -z156 of their
net long share); 2- and 8-week holds; step quarters excluded (reports in [step, step + 91 days) of the reporting steps placed in
the surrogates); z156 reset at those steps; roll-week reports out; gross (before cost); long and short trades separately (the
drift share: NQ's average vol-adjusted drift is positive, COTX); non-overlapping phases (every 4th report).
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import stats as S


def cells(p: pd.DataFrame, lines: dict | None, h_weeks: int = C.H_WEEKS, col: str = "net") -> dict:
    sg = D.segments(p)
    I, H = sg["IS"], sg["HO"]
    out = S.cells(I[col].to_numpy(float), I.pos.to_numpy(float), I.seg.to_numpy(), lines, h_weeks)
    out["HO"] = S.cell(H[col].to_numpy(float), H.pos.to_numpy(float), h_weeks, (lines or {}).get("HO"))
    return out


def verdicts(cl: dict) -> dict:
    v_is = S.is_verdict(cl)
    return {"llm_in_sample": v_is, "clean_holdout": S.ho_verdict(v_is, cl["HO"])}


def sides(p: pd.DataFrame) -> dict:
    I = D.segments(p)["IS"]
    out = {}
    for name, m in (("long", I.pos > 0), ("short", I.pos < 0), ("flat_y_mean", I.pos == 0)):
        sub = I[m]
        if name == "flat_y_mean":
            out[name] = {"n": len(sub), "y_mean": float(sub.y.mean()) if len(sub) else None}
        else:
            out[name] = {"n": len(sub), "net_mean": float(sub.net.mean()) if len(sub) else None, "y_mean": float(sub.y.mean()) if len(sub) else None}
    out["all_reports_y_mean"] = float(I.y.mean())
    return out


def phases(p: pd.DataFrame, h_weeks: int = C.H_WEEKS) -> dict:
    I = D.segments(p)["IS"]
    ms, ns = [], []
    for ph in range(h_weeks):
        s = I.iloc[ph::h_weeks]
        c = S.cell(s.net.to_numpy(float), s.pos.to_numpy(float), 1)
        if c.get("m") is not None:
            ms.append(c["m"])
            ns.append(c["n"])
    return {"phases": len(ms), "m": ms, "n": ns, "note": "every 4th report (non-overlapping holds), lag-1 HAC"}


def main_run() -> dict:
    pr = C.gate()
    L = pr["lines"]
    steps = [date.fromisoformat(s) for s in pr["steps_placed"]]
    t = D.tff_weekly(C.CODE_NQ)
    Dd = D.daily(C.NQF)
    p = D.panel(t=t, Dd=Dd)
    cl = cells(p, L)
    V = verdicts(cl)
    rw = D.roll_week(list(t.report))
    sq = np.array([any(s <= r < s + timedelta(days=C.STEP_DROP_DAYS) for s in steps) for r in p.report])
    reset = [list(t.report).index(s) for s in steps]
    arms = {
        "es": cells(D.panel(code=C.CODE_ES, fut=C.ESF), L),
        "lf_alone": cells(D.panel(t=t, Dd=Dd, mode="lf"), L),
        "hold_2w": cells(D.panel(t=t, Dd=Dd, h_weeks=2), None, 2),
        "hold_8w": cells(D.panel(t=t, Dd=Dd, h_weeks=8), None, 8),
        "step_quarters_out": cells(p[~sq].reset_index(drop=True), L),
        "z_reset_at_steps": cells(D.panel(t=t, Dd=Dd, reset_idx=reset), L),
        "roll_weeks_out": cells(p[~rw[p.k.to_numpy(int)]].reset_index(drop=True), L),
        "gross": cells(p.assign(gross=np.where(p.pos != 0, p.pos * p.y, 0.0)), L, col="gross"),
        "sides": sides(p),
        "phases": phases(p),
    }
    null_m = C.load("null_pooled_m.json")
    po = cl["pooled"]
    sg = D.segments(p)
    res = {"cells": cl, "verdict": V, "lines": L, "arms": arms, "p_decisive_IS": S.p_cal(po.get("m"), null_m),
           "n": {k: c.get("n") for k, c in cl.items()}, "premise_all_pass": pr["all_pass"], "steps": [str(s) for s in steps],
           "ho_window": [str(sg["HO"].entry.min()), str(sg["HO"].entry.max())] if len(sg["HO"]) else None,
           "cost_mean_active": float(p[p.pos != 0].cost.mean())}
    C.save("res.json", res)
    return res


def multiplicity() -> dict:
    from ai_trader.research import ledger as LG

    r = C.load("res.json")
    pr = C.load("premise.json")
    fam = pr["family"]["ledger_family"]
    p = {"DIR-TFF-AMLF-NQ": r["p_decisive_IS"]}
    root = C.ledger_root()
    nt = {fam: LG.n_trials(fam, root=root), "PROGRAM": LG.n_trials("PROGRAM", root=root)}
    res = {"p_decisive_IS": p, "holm_programme": C.holm({k: v for k, v in p.items() if v is not None}), "n_trials": nt,
           "sidak_family": {k: C.sidak(v, nt[fam]) for k, v in p.items()}, "sidak_program": {k: C.sidak(v, nt["PROGRAM"]) for k, v in p.items()}}
    C.save("res_multiplicity.json", res)
    return res


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["run", "mult"]
    for k in parts:
        C.log("run", k)
        if k == "run":
            r = main_run()
            C.log(r["verdict"], {s: (c.get("n"), c.get("m"), c.get("t_hac")) for s, c in r["cells"].items()})
        elif k == "mult":
            C.log(multiplicity())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
