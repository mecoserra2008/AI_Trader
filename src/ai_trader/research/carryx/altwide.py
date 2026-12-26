"""CARRYX round 3b: the H-CARRYX-11 spot-hedged sleeve on the wide alt universe (H-CARRYX-17..20, D-CARRYX-3; CARRYX_r3b.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name carryx_alt -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.altwide --seg is      # or ho

Universe W' = the ALTWK perps (data/research/altwk/raw: 15m klines -> 1h, funding) that list on Bybit spot today, minus the
23 CARRY-F names (tested in rounds 1-2); spot 1h from data/research/carryx/spot_1h (user-approved download 2026-12-26).
Survivorship: spot pairs delisted before the download are absent, so perps whose spot was delisted cannot be hedged and are
excluded (this biases the sleeve upwards: no spot-delisting blow-ups).
Sleeve: CARRY-F simulator and costs; leverage 1 (perp margin = notional); 30 slots ranked by m30; gate hedge.gate_persistent
with the hurdle amortised over H days (primary H 30, variant H 60); eligibility as CARRY-F (spot 30-day median turnover >= 1 M
USD, perp >= 5 M, listing seasoning); impact at a reference book capital of 100 k USD. Capacity (D-CARRYX-3): per held slot,
the book capital at which the slot's spot notional would equal 1 % of the name's 30-day median daily spot turnover.
Segments: llm_in_sample 2025-01-01 .. 2026-06-30, clean_holdout 2026-07-01 .. 2026-12-17.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.carry import data as D
from ai_trader.research.carry import models as M
from ai_trader.research.carry import sim as SIM
from ai_trader.research.carryx import audit as AU
from ai_trader.research.carryx import hedge as HG
from ai_trader.research.carryx import xs as X

SPOT = D.ROOT / "data" / "research" / "carryx" / "spot_1h"
ALTWK = D.ROOT / "data" / "research" / "altwk" / "raw"
END = datetime(2026, 12, 18, 0, tzinfo=UTC)
EPOCH = date(1970, 1, 1)
IS0 = (date(2025, 1, 1) - EPOCH).days
CUT_D = (date(2026, 7, 1) - EPOCH).days
LAST_D = (date(2026, 12, 17) - EPOCH).days
CELLS = {"H30": 30.0, "H60": 60.0}
PRIMARY = "H30"
SLOTS = 30
REF_CAPITAL = 100_000.0
N_TRIALS = 74


def universe() -> list[str]:
    spot = {os.path.basename(f)[:-8] for f in glob.glob(str(SPOT / "*.parquet"))}
    perp = {os.path.basename(f)[:-8] for f in glob.glob(str(ALTWK / "k15" / "*.parquet"))}
    return sorted((spot & perp) - set(D.UNIVERSE) - D.FORBIDDEN)


def _hourly(p) -> pl.DataFrame:
    d = pl.read_parquet(p, columns=["ts", "high", "close", "turnover"]).sort("ts")
    return (d.with_columns((pl.col("ts") // D.H_MS * D.H_MS).alias("h")).group_by("h", maintain_order=True)
            .agg(pl.col("high").max(), pl.col("close").last(), pl.col("turnover").sum(), pl.len().alias("n"))
            .filter(pl.col("n") == 4).rename({"h": "ts"}).drop("n"))


def panel() -> D.Panel:
    syms = universe()
    end_ms = int(END.timestamp() * 1000)
    perp, spot, fund = {}, {}, {}
    for s in syms:
        perp[s] = _hourly(ALTWK / "k15" / f"{s}.parquet").filter(pl.col("ts") + D.H_MS <= end_ms)
        spot[s] = pl.read_parquet(SPOT / f"{s}.parquet", columns=["ts", "high", "close", "turnover"]).filter(pl.col("ts") + D.H_MS <= end_ms).sort("ts")
        fund[s] = pl.read_parquet(ALTWK / "funding" / f"{s}.parquet").unique("ts").sort("ts").filter(pl.col("ts") <= end_ms)
    t0 = int(datetime(2024, 12, 1, tzinfo=UTC).timestamp() * 1000)
    return D.assemble(perp, spot, fund, None, end_ms, t0=t0)


def masks(r: SIM.Result, seg: str) -> np.ndarray:
    return (r.days >= IS0) & (r.days < CUT_D) if seg == "IS" else (r.days >= CUT_D) & (r.days <= LAST_D)


def capacity(P: D.Panel, L: SIM.Liquidity, r: SIM.Result, seg: str) -> dict:
    """Book capital at which a held slot's spot notional = 1 % of its 30-day median daily spot turnover (per held name-day)."""
    m = masks(r, seg)
    caps = []
    for k, d in enumerate(r.days):
        if not m[k]:
            continue
        held = np.nonzero(r.W[k] > 0)[0]
        di = int(d - L.d0)
        if di < 0 or di >= L.spot_med.shape[0]:
            continue
        for j in held:
            frac = r.W[k, j]                         # spot notional per unit of book capital
            if frac > 0 and np.isfinite(L.spot_med[di, j]):
                caps.append(0.01 * L.spot_med[di, j] / frac)
    c = np.array(caps)
    return {"name_days": int(len(c)), "book_capital_p10": float(np.quantile(c, 0.1)) if len(c) else None,
            "book_capital_median": float(np.median(c)) if len(c) else None, "book_capital_p01": float(np.quantile(c, 0.01)) if len(c) else None}


def squeeze_stress(P: D.Panel, r: SIM.Result, seg: str) -> dict:
    """Held name-hours whose 1h perp high exceeded the previous close by > 50 % / > 90 % (L 1 liquidates near +98 %)."""
    m = masks(r, seg)
    days = set(int(d) for d in r.days[m])
    held_days = {int(d): np.nonzero(r.W[k] > 0)[0] for k, d in enumerate(r.days) if int(d) in days}
    prev = np.vstack([P.perp_c[:1], P.perp_c[:-1]])
    jump = P.perp_h / prev - 1
    n50 = n90 = mx = 0
    for h in range(P.T):
        d = (P.t0 + h * D.H_MS) // D.DAY_MS
        js = held_days.get(int(d))
        if js is None or not len(js):
            continue
        x = jump[h, js]
        x = x[np.isfinite(x)]
        n50 += int((x > 0.5).sum())
        n90 += int((x > 0.9).sum())
        mx = max(mx, float(x.max()) if len(x) else 0.0)
    return {"held_hours_jump_gt50": n50, "held_hours_jump_gt90": n90, "max_1h_jump_held": mx}


def run(seg: str) -> dict:
    segs = ("IS",) if seg == "is" else ("IS", "HO")
    P = panel()
    ser = M.series(P)
    L = SIM.liquidity(P)
    res = {"universe": len(P.syms), "cells": {}, "sens": {}}
    runs = {}
    for k, H in CELLS.items():
        cfg = SIM.Config(slots=SLOTS, lev=1.0, ref_capital=REF_CAPITAL)
        crt = SIM.round_trip(P, L, ser, cfg)
        tr: list = []
        r = SIM.simulate(P, ser, HG.gate_persistent(ser, crt, H), cfg, L, trace=tr if k == PRIMARY else None)
        runs[k] = r
        summ = {}
        for sg in segs:
            mm = masks(r, sg)
            eps = [e for e in r.info["episodes"] if (e["t_in"] // 86_400_000 < CUT_D) == (sg == "IS") and e["t_in"] // 86_400_000 >= IS0]
            summ[sg] = {"net": X.stats(r.net[mm], r.days[mm]), "decomp": {kk: float(v) for kk, v in _decomp(r, mm).items()},
                        "time_in_market": float((r.n_held[mm] > 0).mean()), "mean_names": float(r.n_held[mm].mean()), "entries": len(eps),
                        "liquidations": sum(1 for e in eps if e["reason"] == "liquidation"),
                        "median_hold_days": float(np.median([(e["t_out"] - e["t_in"]) / 86_400_000 for e in eps])) if eps else None,
                        "deployed_spot_notional_mean": float(r.W[mm].sum(axis=1).mean())}
            if k == PRIMARY:
                summ[sg]["capacity"] = capacity(P, L, r, sg)
                summ[sg]["squeeze"] = squeeze_stress(P, r, sg)
        if k == PRIMARY:
            Q = AU.holdings(P, tr)
            pn = AU.per_name(P, tr, Q)
            from scipy.stats import binomtest

            for sg, key in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
                if sg in segs:
                    nets = {s: v[key]["net"] for s, v in pn.items() if v[key]["entries"] > 0}
                    kpos = sum(1 for v in nets.values() if v > 0)
                    summ[sg]["per_name"] = {"names": len(nets), "positive": kpos, "binom_p_one": float(binomtest(kpos, len(nets), 0.5, alternative="greater").pvalue) if nets else None,
                                            "worst5": sorted(nets.items(), key=lambda kv: kv[1])[:5], "best5": sorted(nets.items(), key=lambda kv: kv[1])[-5:]}
        res["cells"][k] = summ
        print(k, {sg: (round(summ[sg]["net"]["ann_ret"], 4), round(summ[sg]["net"].get("sharpe") or 0, 2), summ[sg]["entries"]) for sg in segs}, flush=True)
    H = CELLS[PRIMARY]
    for nm, cfg in (("maker_perp", SIM.Config(slots=SLOTS, lev=1.0, ref_capital=REF_CAPITAL, perp_maker=True)),
                    ("lev_half", SIM.Config(slots=SLOTS, lev=0.5, ref_capital=REF_CAPITAL)),
                    ("ref_capital_1m", SIM.Config(slots=SLOTS, lev=1.0, ref_capital=1_000_000.0))):
        r = SIM.simulate(P, ser, HG.gate_persistent(ser, SIM.round_trip(P, L, ser, cfg), H), cfg, L)
        res["sens"][nm] = {sg: {"net": X.stats(r.net[masks(r, sg)]), "liquidations": r.info["liquidations"]} for sg in segs}
    cfg = SIM.Config(slots=SLOTS, lev=1.0, ref_capital=REF_CAPITAL)
    crt = SIM.round_trip(P, L, ser, cfg)
    g = HG.gate_persistent(ser, crt, H)
    for lag in (30, 90):
        gs = M.Gate({s: HG._shift(S, g.entry[s], lag) for s, S in ser.items()}, {s: HG._shift(S, g.exit[s], lag, fill=True) for s, S in ser.items()}, g.score)
        r = SIM.simulate(P, ser, gs, cfg, L)
        res["sens"][f"placebo_stale{lag}"] = {sg: {"net": X.stats(r.net[masks(r, sg)])} for sg in segs}
    rf = _rf()
    for k, r in runs.items():
        exc = r.net - np.array([rf.get(int(d), 0.0) for d in r.days]) / 365
        for sg in segs:
            res["cells"][k][sg]["excess_over_tbill"] = X.stats(exc[masks(r, sg)])
    from scipy.stats import kurtosis, skew

    r = runs[PRIMARY]
    x = r.net[masks(r, "IS")]
    res["dsr_IS"] = {"n_trials": N_TRIALS, "dsr": X.dsr(x.mean() / x.std(ddof=1), len(x), N_TRIALS, 1.2e-3, float(skew(x)), float(kurtosis(x, fisher=False))),
                     "note": "var_sr from the round-1 hedge cells"}
    pl.DataFrame({"day": r.days, "net": r.net, "n_held": r.n_held}).write_parquet(X.XOUT / f"altwide_primary_{seg}.parquet")
    (X.XOUT / f"altwide_results_{seg}.json").write_text(json.dumps(res, indent=1, default=X._js), encoding="utf-8")
    return res


def _decomp(r: SIM.Result, m: np.ndarray) -> dict:
    f = 365.0 / max(int(m.sum()), 1)
    return {"funding": r.funding[m].sum() * f, "basis_price": r.price[m].sum() * f, "costs": -r.costs[m].sum() * f, "rebal": -r.rebal[m].sum() * f,
            "liq": -r.liq[m].sum() * f, "net": r.net[m].sum() * f}


def _rf() -> dict[int, float]:
    from ai_trader.research.carryx import basis as BS

    return BS.tbill()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="carryx.altwide")
    ap.add_argument("--seg", default="is", choices=["is", "ho"])
    run(ap.parse_args().seg)
