"""XBWB runner: per arm, the 18-variant grid (schedule x fill x check), hold-10d, backspread / ratio spread, arm variants
(SPX c = 0, ETH flat wings), E1 sizing grid (information), the BTC model-trust arm and a fee-free mid diagnostic.
Output: data/research/xbwb/runs/<arm>__<variant>.parquet (daily equity) + trades + risk json.

    python -m ai_trader.research.xbwb.run <arm> [<arm> ...]      arms: BTC ETH SPX BTCMODEL
"""

from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.xbwb import arms as A
from ai_trader.research.xbwb import engine as E
from ai_trader.research.xbwb.build_btc import OUT

RUNS = OUT / "runs"


def grid() -> list[E.Var]:
    out = []
    for sc in ("E1", "E2", "E3"):
        for f in (1.0, 0.5, 0.0):
            for ch in ("default", "alt"):
                out.append(E.Var(f"g_{sc}_f{f}_{ch}", sched=sc, fill=f, check=ch, budget=E.default_budget(sc)))
    return out


def extras() -> list[E.Var]:
    return [E.Var("hold10", tpstop=False), E.Var("backspread", struct="backspread", tpstop=False),
            E.Var("ratio", struct="ratio", tpstop=False),
            E.Var("size05", budget=0.05), E.Var("size20", budget=0.20), E.Var("size30", budget=0.30)]


class NoFee:
    """Diagnostic wrapper: zero fees (pair with fill = mid for the gross economics of the structure)."""

    def __init__(self, arm):
        self._a = arm

    def __getattr__(self, k):
        return getattr(self._a, k)

    def fee(self, mid, Spot):
        return np.zeros(np.shape(mid))


def save(arm_name: str, arm, v: E.Var, r: dict, risk: bool = False):
    RUNS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": arm.dates, "eq": r["eq"], "n_open": r["n_open"], "margin": r["margin"]}).write_parquet(
        RUNS / f"{arm_name}__{v.name}.parquet")
    if r["trades"]:
        tr = pl.DataFrame([{k: (str(x) if k in ("K", "iv") else x) for k, x in t.items()} for t in r["trades"]],
                          infer_schema_length=None)
        tr.write_parquet(RUNS / f"{arm_name}__{v.name}__trades.parquet")
    info = {"skipped": r["skipped"], "n_trades": len(r["trades"])}
    if risk:
        st = {str(g): {"worst": float(np.nanmin(x)) if np.isfinite(x).any() else None,
                       "median": float(np.nanmedian(x)) if np.isfinite(x).any() else None} for g, x in r["stress"].items()}
        cap = np.array(r["capacity"]) if r["capacity"] else np.array([])
        info.update({"stress": st, "margin_peak": float(np.nanmax(r["margin"])), "margin_mean_open": float(np.nanmean(r["margin"][r["n_open"] > 0]))
                     if (r["n_open"] > 0).any() else None,
                     "capacity_median_max_leg_share_of_day_volume": float(np.median(cap[np.isfinite(cap)])) if np.isfinite(cap).any() else None,
                     "capacity_share_inf": float(np.mean(~np.isfinite(cap))) if len(cap) else None})
    f = RUNS / "info.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    m[f"{arm_name}__{v.name}"] = info
    f.write_text(json.dumps(m, indent=1, default=str))
    print(arm_name, v.name, len(r["trades"]), r["skipped"], f"eq_end {r['eq'][-1]:.0f}", f"{time.time() - T0:.0f}s", flush=True)


EQ0 = {"SPX": 10_000_000.0}      # SPX: USD 10M so that E2's 1 % budgets buy >= 1 contract (disclosed deviation from 1M)


def sim(name, arm, v, **kw):
    return E.simulate(arm, v, equity0=EQ0.get(name, 1_000_000.0), **kw)


def run_arm(name: str):
    if name == "BTC":
        arm = A.DeribitArm("BTC")
    elif name == "ETH":
        arm = A.DeribitArm("ETH")
    elif name == "SPX":
        arm = A.SPXArm("half")
    elif name == "BTCMODEL":
        arm = A.DeribitArm("BTC", mode="model")
        for v in (E.Var("default"), E.Var("g_E1_f0.0_default", fill=0.0)):
            save(name, arm, v, sim(name, arm, v))
        return
    else:
        raise ValueError(name)
    save(name, arm, E.Var("default"), sim(name, arm, E.Var("default"), stress=True), risk=True)
    for v in grid() + extras():
        if v.name == "g_E1_f1.0_default":
            continue                                  # identical to 'default'
        r = sim(name, arm, v, stress=(v.name in ("backspread", "ratio")))
        save(name, arm, v, r, risk=(v.name in ("backspread", "ratio")))
        gc.collect()
    save(name, arm, E.Var("diag_nofee_mid", fill=0.0), sim(name, NoFee(arm), E.Var("diag_nofee_mid", fill=0.0)))
    if name == "SPX":
        a0 = A.SPXArm("zero")
        save(name, a0, E.Var("c0"), sim(name, a0, E.Var("c0")))
    if name == "ETH":
        a1 = A.DeribitArm("ETH", wings="flat")
        save(name, a1, E.Var("flatwings"), sim(name, a1, E.Var("flatwings")))


T0 = time.time()

if __name__ == "__main__":
    for a in sys.argv[1:]:
        run_arm(a)
        gc.collect()
