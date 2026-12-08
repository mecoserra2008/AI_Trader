"""SPREADS2 study: every pair x model (S / C / E) x cost level over blocked K-fold, CPCV and (long pairs) the clean_holdout.

    python -m ai_trader.research.spreads2.study run [PID ...]   -> data/research/spreads2/pairs/<pid>.json
    python -m ai_trader.research.spreads2.study summarize       -> data/research/spreads2/summary.json, tables.md
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.spreads2 import core as C

MODELS = ("S", "C", "E")


def _days(p: C.Panel, mask: np.ndarray) -> np.ndarray:
    return np.unique(p.day[mask])


def _runs(p: C.Panel, e: np.ndarray, sig: np.ndarray, cells, mask: np.ndarray) -> list[dict]:
    segs = C.segments(mask)
    out = []
    for z, T in cells:
        acc = None
        for lo, hi in segs:
            r = C.run_rule(p, e, sig, z, T, lo, hi)
            if acc is None:
                acc = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
            else:
                for k in ("gross", "fa", "fb"):
                    acc[k] += r[k]
                acc["n"] += r["n"]
                acc["hold"] += r["hold"]
        out.append(acc)
    return out


def _evaluate(p, sig, cells, train, test, levels, keep_daily=False):
    """For each model and cost level: the training-best cell and its OOS metrics, plus every cell's IS / OOS Sharpe."""
    dtr, dte = _days(p, train), _days(p, test)
    res = {}
    for model in MODELS:
        m = C.fit_mean(p, model, train)
        e = p.d - m
        rtr, rte = _runs(p, e, sig, cells, train), _runs(p, e, sig, cells, test)
        res[model] = {}
        for lv, (ca, cb) in levels.items():
            is_sr = np.array([C.sharpe(C.net(r, ca, cb)[dtr]) for r in rtr])
            oos = [C.net(r, ca, cb)[dte] for r in rte]
            oos_sr = np.array([C.sharpe(x) for x in oos])
            b = int(np.argmax(is_sr))
            row = {"cell": b, "is_sr": is_sr.tolist(), "oos_sr": oos_sr.tolist(),
                   "oos": C.metrics(oos[b], rte[b]["n"], rte[b]["hold"]),
                   "oos_pnl_cells": [float(x.sum()) for x in oos]}
            if keep_daily:
                row["daily"] = oos[b].tolist()
            res[model][lv] = row
        res[model]["cells_gross"] = [float(r["gross"][dte].sum()) for r in rte]
        res[model]["cells_fills"] = [[float(r["fa"][dte].sum()), float(r["fb"][dte].sum())] for r in rte]
        res[model]["cells_n"] = [int(r["n"]) for r in rte]
        if keep_daily:
            res[model]["cells_daily_gross"] = [r["gross"][dte].tolist() for r in rte]
            res[model]["cells_daily_fa"] = [r["fa"][dte].tolist() for r in rte]
            res[model]["cells_daily_fb"] = [r["fb"][dte].tolist() for r in rte]
    return {"days": [str((p.idx[0].normalize() + pd.Timedelta(days=int(d))).date()) for d in dte], "models": res}


def run_pair(pid: str) -> dict:
    t0 = time.time()
    ps = C.BY_ID[pid]
    p = C.build(ps, end="2026-12-08")
    sig = C.robust_sigma(p.d)
    stops = C.FAMILY[ps.family]["stops"]
    cells = [(z, T) for z in C.Z for T in stops]
    emb = max(stops) + 2
    hist = (p.idx < C.CUT) if ps.long else np.ones(len(p.idx), bool)
    hist &= np.isfinite(p.d)
    nd = len(_days(p, hist))
    K = 6 if nd >= 60 else 4
    blocks = C.day_blocks(p.day[hist], K)
    K = len(blocks)
    levels = p.costs["levels"]
    out = {"pid": pid, "family": ps.family, "control": ps.control, "long": ps.long, "identity": ps.identity,
           "start": str(p.idx[0]), "end": str(p.idx[-1]), "hist_days": nd, "K": K, "emb_bars": emb,
           "cells": cells, "costs": p.costs, "thin": p.thin,
           "d_stats": {"mean_bp": float(np.nanmean(p.d) * 1e4), "sd_bp": float(np.nanstd(p.d) * 1e4),
                       "sigma_med_bp": float(np.nanmedian(sig) * 1e4)},
           "segment": "llm_in_sample" if ps.long else "exploratory_post_cutoff", "kfold": [], "cpcv": []}
    for scheme, splits in (("kfold", C.kfold_splits(K)), ("cpcv", C.cpcv_splits(K))):
        for sp in splits:
            train, test = C.split_masks(p, hist, blocks, sp, emb)
            ev = _evaluate(p, sig, cells, train, test, levels, keep_daily=(scheme == "kfold"))
            ev["test_blocks"] = list(sp)
            out[scheme].append(ev)
    if ps.long:
        train = hist.copy()
        train[-1:] = False
        cut_i = int(np.searchsorted(p.idx, C.CUT))
        train[max(0, cut_i - emb):] = False
        test = (p.idx >= C.CUT) & np.isfinite(p.d)
        out["holdout"] = _evaluate(p, sig, cells, train, test, levels, keep_daily=True)
    out["secs"] = round(time.time() - t0, 1)
    d = C.OUT / "pairs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pid}.json").write_text(json.dumps(out), encoding="utf-8")
    print(pid, "K", K, "days", nd, "secs", out["secs"], flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        for pid in (a[1:] or [p.pid for p in C.PAIRS]):
            run_pair(pid)
    elif a[:1] == ["summarize"]:
        from ai_trader.research.spreads2.summary import summarize
        summarize()
