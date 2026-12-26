"""CARRYX spot-hedged carry variants through the CARRY-F real-cost simulator (H-CARRYX-6/7, CARRYX_r1.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1800 --slots light --threads 1 \
        --name carryx_hedge -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.hedge --seg is   # or ho

Same data, simulator, costs, HAR forecast (expanding monthly refit) and universe as CARRY-F (lake as_of 2026-12-08, cached
public spot). What changes is fixed in the registration: leverage 1 (perp margin = notional, so no liquidation short of a
+99 % squeeze inside one hour), one slot per name (23), and the entry hurdle amortised over H days instead of 7:
  enter iff f x H / 365 > c_rt;  exit iff f <= 0 ('zero') or f x H / 365 < -c_rt ('neg').
Segments: llm_in_sample 2021-08-12 .. 2026-06-30 (the CARRY-F common start), clean_holdout 2026-07-01 .. 2026-12-07.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.carry import models as M
from ai_trader.research.carry import sim as SIM
from ai_trader.research.carry import study as ST
from ai_trader.research.carryx import audit as AU
from ai_trader.research.carryx import xs as X

EPOCH = date(1970, 1, 1)
IS0 = (date(2021, 8, 12) - EPOCH).days
CUT_D = (date(2026, 7, 1) - EPOCH).days
CELLS = {"H30_zero": (30, "zero"), "H30_neg": (30, "neg"), "H90_zero": (90, "zero"), "H90_neg": (90, "neg")}
PRIMARY = "H30_zero"


def gate(ser: dict, fc: dict, crt: dict, H: float, exit_rule: str) -> M.Gate:
    en, ex, sc = {}, {}, {}
    for s, S in ser.items():
        f, c = fc[s], crt[s]
        hold = f * H / 365.0
        en[s] = np.isfinite(hold) & np.isfinite(c) & (hold > c)
        ex[s] = (~np.isfinite(hold)) | ((f <= 0) if exit_rule == "zero" else (hold < -c))
        sc[s] = f
    return M.Gate(en, ex, sc, forecast=fc)


def stale(ser: dict, fc: dict, lag_days: int) -> dict:
    """Placebo forecast: the value known lag_days earlier (the last settlement at or before t - lag)."""
    out = {}
    for s, S in ser.items():
        i = np.searchsorted(S.ts, S.ts - lag_days * 86_400_000, side="right") - 1
        f = np.where(i >= 0, fc[s][np.clip(i, 0, None)], np.nan)
        out[s] = f
    return out


def masks(r: SIM.Result, seg: str) -> np.ndarray:
    return (r.days >= IS0) & (r.days < CUT_D) if seg == "IS" else (r.days >= CUT_D) & (r.days <= ST.LAST_D)


def summary(r: SIM.Result, segs, trace=None, P=None) -> dict:
    out = {}
    for sg in segs:
        m = masks(r, sg)
        eps = [e for e in r.info["episodes"] if (e["t_in"] // 86_400_000 < CUT_D) == (sg == "IS") and e["t_in"] // 86_400_000 >= IS0]
        out[sg] = {"net": X.stats(r.net[m], r.days[m]), "decomp": ST.decomposition(r, m), "time_in_market": float((r.n_held[m] > 0).mean()),
                   "mean_names": float(r.n_held[m].mean()), "entries": len(eps),
                   "liquidations": sum(1 for e in eps if e["reason"] == "liquidation"),
                   "median_hold_days": float(np.median([(e["t_out"] - e["t_in"]) / 86_400_000 for e in eps])) if eps else None,
                   "deployed_capital_mean": float(r.W[m].sum(axis=1).mean())}
    if trace is not None:
        Q = AU.holdings(P, trace)
        pn = AU.per_name(P, trace, Q)
        from scipy.stats import binomtest

        for sg, key in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
            if sg not in segs:
                continue
            tr = {s: v[key]["net"] for s, v in pn.items() if v[key]["entries"] > 0}
            k = sum(1 for v in tr.values() if v > 0)
            out[sg]["per_name"] = {"names": len(tr), "positive": k, "binom_p_one": float(binomtest(k, len(tr), 0.5, alternative="greater").pvalue) if tr else None,
                                   "nets": dict(sorted(tr.items(), key=lambda kv: kv[1]))}
    return out


def run(seg: str) -> dict:
    segs = ("IS",) if seg == "is" else ("IS", "HO")
    B = ST.build()
    P, ser, L = B["P"], B["ser"], B["L"]
    fc, _ = M.fit_forecasts(ser, "HAR")
    cfg = SIM.Config(slots=23, lev=1.0)
    crt = SIM.round_trip(P, L, ser, cfg)
    res = {"cells": {}}
    runs = {}
    for k, (H, ex) in CELLS.items():
        tr: list = []
        r = SIM.simulate(P, ser, gate(ser, fc, crt, H, ex), cfg, L, trace=tr if k == PRIMARY else None)
        runs[k] = r
        res["cells"][k] = summary(r, segs, tr if k == PRIMARY else None, P)
        print(k, {sg: (round(res["cells"][k][sg]["net"].get("sharpe", float("nan")), 2), res["cells"][k][sg]["entries"]) for sg in segs}, flush=True)
    H, ex = CELLS[PRIMARY]
    sens = {}
    cfg_m = SIM.Config(slots=23, lev=1.0, perp_maker=True)
    sens["maker_perp"] = summary(SIM.simulate(P, ser, gate(ser, fc, SIM.round_trip(P, L, ser, cfg_m), H, ex), cfg_m, L), segs)
    cfg2 = SIM.Config(slots=23, lev=2.0)
    sens["lev2"] = summary(SIM.simulate(P, ser, gate(ser, fc, SIM.round_trip(P, L, ser, cfg2), H, ex), cfg2, L), segs)
    sens["placebo_stale30"] = summary(SIM.simulate(P, ser, gate(ser, stale(ser, fc, 30), crt, H, ex), cfg, L), segs)
    sens["placebo_stale90"] = summary(SIM.simulate(P, ser, gate(ser, stale(ser, fc, 90), crt, H, ex), cfg, L), segs)
    res["sens"] = sens
    m = masks(runs[PRIMARY], "IS")
    from scipy.stats import kurtosis, skew

    x = runs[PRIMARY].net[m]
    srs = [runs[k].net[masks(runs[k], "IS")].mean() / runs[k].net[masks(runs[k], "IS")].std(ddof=1) for k in runs]
    res["dsr_IS"] = {"n_trials": X.N_TRIALS, "var_sr_day": float(np.var(srs, ddof=1)),
                     "dsr": X.dsr(x.mean() / x.std(ddof=1), len(x), X.N_TRIALS, float(np.var(srs, ddof=1)), float(skew(x)), float(kurtosis(x, fisher=False)))}
    avg = np.mean([runs[k].net for k in runs], axis=0)
    res["neighbourhood"] = {sg: {"positive_cells": sum(1 for k in runs if runs[k].net[masks(runs[k], sg)].mean() > 0), "cells": len(runs),
                                 "cell_average": X.stats(avg[masks(runs[PRIMARY], sg)])} for sg in segs}
    r = runs[PRIMARY]
    X.XOUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"day": r.days, "net": r.net, "funding": r.funding, "price": r.price, "costs": r.costs, "rebal": r.rebal, "liq": r.liq,
                  "n_held": r.n_held}).write_parquet(X.XOUT / f"hedge_primary_{seg}.parquet")
    (X.XOUT / f"hedge_results_{seg}.json").write_text(json.dumps(res, indent=1, default=X._js), encoding="utf-8")
    return res


def gate_persistent(ser: dict, crt: dict, H: float = 30.0) -> M.Gate:
    """Round 2 (H-CARRYX-11): entry and exit on persistent quantities with a band between them. m30 / m7 = mean annualised
    rate over the settlements in the trailing 30 / 7 days (known at t). Enter iff m30 x H / 365 > c_rt AND m7 > 0; exit iff
    m30 < 0 OR m7 x H / 365 < -c_rt (a sharp negative week). Score m30."""
    en, ex, sc = {}, {}, {}
    for s, S in ser.items():
        m30, m7, c = M.trailing_mean(S, 30 * 24), M.trailing_mean(S, 7 * 24), crt[s]
        warm = S.ts >= S.ts[0] + 30 * 86_400_000
        en[s] = warm & np.isfinite(c) & (m30 * H / 365.0 > c) & (m7 > 0)
        ex[s] = (~warm) | (m30 < 0) | (m7 * H / 365.0 < -np.nan_to_num(c, nan=0.0))
        sc[s] = m30
    return M.Gate(en, ex, sc, forecast={s: M.trailing_mean(S, 30 * 24) for s, S in ser.items()})


def run2(seg: str) -> dict:
    segs = ("IS",) if seg == "is" else ("IS", "HO")
    B = ST.build()
    P, ser, L = B["P"], B["ser"], B["L"]
    cfg = SIM.Config(slots=23, lev=1.0)
    crt = SIM.round_trip(P, L, ser, cfg)
    tr: list = []
    r = SIM.simulate(P, ser, gate_persistent(ser, crt), cfg, L, trace=tr)
    res = {"cell": "P30_band", "main": summary(r, segs, tr, P)}
    g = gate_persistent(ser, crt)
    sens = {}
    cfg_m = SIM.Config(slots=23, lev=1.0, perp_maker=True)
    sens["maker_perp"] = summary(SIM.simulate(P, ser, gate_persistent(ser, SIM.round_trip(P, L, ser, cfg_m)), cfg_m, L), segs)
    cfg2 = SIM.Config(slots=23, lev=2.0)
    sens["lev2"] = summary(SIM.simulate(P, ser, gate_persistent(ser, SIM.round_trip(P, L, ser, cfg2)), cfg2, L), segs)
    for lag in (30, 90):
        gs = M.Gate({s: _shift(S, g.entry[s], lag) for s, S in ser.items()},
                    {s: _shift(S, g.exit[s], lag, fill=True) for s, S in ser.items()}, g.score)
        sens[f"placebo_stale{lag}"] = summary(SIM.simulate(P, ser, gs, cfg, L), segs)
    res["sens"] = sens
    from scipy.stats import kurtosis, skew

    m = masks(r, "IS")
    x = r.net[m]
    res["dsr_IS"] = {"n_trials": 64, "dsr": X.dsr(x.mean() / x.std(ddof=1), len(x), 64, 1.2e-3, float(skew(x)), float(kurtosis(x, fisher=False))),
                     "note": "var_sr from the round-1 hedge cells"}
    pl.DataFrame({"day": r.days, "net": r.net, "funding": r.funding, "price": r.price, "costs": r.costs, "rebal": r.rebal, "liq": r.liq,
                  "n_held": r.n_held}).write_parquet(X.XOUT / f"hedge_p30_{seg}.parquet")
    (X.XOUT / f"hedge2_results_{seg}.json").write_text(json.dumps(res, indent=1, default=X._js), encoding="utf-8")
    return res


def _shift(S, flag: np.ndarray, lag_days: int, fill: bool = False) -> np.ndarray:
    """Placebo: the gate flag known lag_days earlier (stale entry / exit decisions)."""
    i = np.searchsorted(S.ts, S.ts - lag_days * 86_400_000, side="right") - 1
    return np.where(i >= 0, flag[np.clip(i, 0, None)], fill)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="carryx.hedge")
    ap.add_argument("--seg", default="is", choices=["is", "ho"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    run(a.seg) if a.round == 1 else run2(a.seg)
