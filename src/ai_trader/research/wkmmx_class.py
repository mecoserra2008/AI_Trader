"""WKMMX (4): per-class gates for book D (H-WKMMX-13..18; frozen in WKMMX.yaml).

    uv run python -m ai_trader.research.wkmmx_class run -> data/research/wkmmx/class_ins.parquet, class_sel.json,
                                                         class_rep.parquet, class_fills.parquet

Classes: us_stock, etf, asia_equity, oil, metal (metal + metal_token), fx. Candidates per class: none; H_local (DFA, W = 240,
15 min updates, WKMM) >= q; bvc_vpin50_pct (WKMMF BVC VPIN percentile) >= q; volx (IMC EWMA vol ratio, WKMMF) >= q;
q in {0.5, 0.7} of the class's pooled llm_in_sample values over W_q decision minutes. Reduce-only on both sides while on.
The class's candidate with the highest in-sample mean net per symbol-weekend is frozen (none if < 3 in-sample weekends).
DPC = D with each class's own gate, one run on the full 97-book universe; DH (WKMM pooled theta 0.507) for reference.
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_hurst as wh
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmf_run as wrun
from ai_trader.research import wkmmx_common as xc
from ai_trader.research import wkmmx_sim as xs

OUT = xc.OUT
FILTERS = ("H", "bvc", "volx")
QS = (0.5, 0.7)
H_THETA = 0.507
CANDS = ("none", *(f"{f}_{q}" for f in FILTERS for q in QS))


def mats(fri: date, bk) -> dict[str, np.ndarray]:
    T, _N = bk.C.shape
    return {"H": wh.h_local(bk.C, 240), "bvc": wf.matrix(wf.load_flow(fri, "bvc"), "bvc_vpin50_pct", bk.syms, T),
            "volx": wrun.imc_filters(bk)["volx"]}


def classes_of(bk) -> np.ndarray:
    return np.array([xc.CLASS_OF.get(a, a) for a in bk.aclass])


def thresholds(c: dict) -> dict:
    acc: dict[tuple[str, str], list[np.ndarray]] = {}
    nwk: dict[str, set] = {}
    for fri in c["ins"]:
        bk = xc.book(c, fri)
        if bk is None:
            continue
        m = mats(fri, bk)
        cl = classes_of(bk)
        for k in xc.CLASSES:
            jj = np.nonzero(cl == k)[0]
            if not len(jj):
                continue
            nwk.setdefault(k, set()).add(fri)
            for f in FILTERS:
                v = m[f][:, jj].ravel()
                acc.setdefault((k, f), []).append(v[np.isfinite(v)][::5])
    th = {}
    for k in xc.CLASSES:
        th[k] = {"in_sample_weekends": len(nwk.get(k, ()))}
        for f in FILTERS:
            v = np.concatenate(acc.get((k, f), [np.zeros(0)]))
            for q in QS:
                th[k][f"{f}_{q}"] = float(np.quantile(v, q)) if len(v) else np.nan
    return th


def gate_matrix(m: dict, cl: np.ndarray, choice: dict[str, str], th: dict) -> np.ndarray | None:
    T = next(iter(m.values())).shape[0]
    G = np.zeros((T, len(cl)), bool)
    any_on = False
    for k in np.unique(cl):
        cand = choice.get(k, "none")
        if cand == "none":
            continue
        f, _q = cand.rsplit("_", 1)
        theta = th[k][cand]
        if not np.isfinite(theta):
            continue
        jj = np.nonzero(cl == k)[0]
        v = m[f][:, jj]
        G[:, jj] = np.where(np.isfinite(v), v, -np.inf) >= theta
        any_on = True
    return G if any_on else None


def run_plan(c: dict, frs: list[date], plan: dict[str, dict[str, str] | str], th: dict, keep_fills: bool = False):
    rows, fl = [], []
    for fri in frs:
        bk = xc.book(c, fri)
        if bk is None:
            continue
        m = mats(fri, bk)
        cl = classes_of(bk)
        kb, ka = xc.d_k(c, bk.aclass)
        for name, choice in plan.items():
            if choice == "DH":
                G = np.where(np.isfinite(m["H"]), m["H"], -np.inf) >= H_THETA
            else:
                G = gate_matrix(m, cl, choice, th)
            r = xs.simulate_center(bk, kb, ka, None, gate_bid=G, gate_ask=G)
            rr = xs.rows(bk, r, fri, name)
            for j, o in enumerate(rr):
                o["cls"] = cl[j]
                o["gate_on"] = float(G[:, j].mean()) if G is not None else 0.0
            rows += rr
            if keep_fills:
                ff = xs.fills(bk, r, fri, name)
                if len(ff):
                    ff["cls"] = cl[ff.j.values]
                    ff["H"] = m["H"][ff.m.values - 1, ff.j.values]
                    fl.append(ff[["fri", "segment", "strat", "symbol", "aclass", "cls", "side", "m", "mk1", "mk15", "mk60", "H"]])
        print(fri, flush=True)
    return pd.DataFrame(rows), (pd.concat(fl, ignore_index=True) if fl else pd.DataFrame())


def run(c: dict) -> dict:
    th = thresholds(c)
    plan = {cand: {k: cand for k in xc.CLASSES} for cand in CANDS}
    ins, _ = run_plan(c, c["ins"], plan, th)
    ins.to_parquet(OUT / "class_ins.parquet", index=False)
    choice, scores = {}, {}
    for k in xc.CLASSES:
        r = ins[ins.cls == k]
        sc = r.groupby("strat").net.mean()
        scores[k] = {n: float(sc.get(n, np.nan)) for n in CANDS}
        if th[k]["in_sample_weekends"] < 3 or not len(r):
            choice[k] = "none"
        else:
            choice[k] = max(CANDS, key=lambda n: sc.get(n, -np.inf))
    sel = {"thresholds": th, "scores": scores, "chosen": choice, "trials_per_class": len(CANDS)}
    (OUT / "class_sel.json").write_text(json.dumps(sel, indent=1, default=xc.js), encoding="utf-8")
    rep, fl = run_plan(c, c["frs"], {"D": {}, "DPC": choice, "DH": "DH"}, th, keep_fills=True)
    rep.to_parquet(OUT / "class_rep.parquet", index=False)
    fl.to_parquet(OUT / "class_fills.parquet", index=False)
    return sel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    sel = run(xc.ctx())
    print(json.dumps({"chosen": sel["chosen"], "scores": sel["scores"]}, indent=1, default=xc.js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())