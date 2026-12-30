"""MEC-CMEPERP-CARRY run (frozen at the premise commit; refuses without the premise's all_pass, RB-1) and D-FUT-NEFF.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name futcarry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.futcarry.run [carry | neff | all]

Primary: on the registered panel (15:00 CT, Bybit 1h LAST close, roll across the CME last trading day, D-CME-ROLL's validity
rule), c = -(x_i - x_{i-1}) - Bybit funding settled in (t_{i-1}, t_i] on consecutive valid rows of one contract; per era the
annualised ratio of sums with the month-cluster bootstrap (10,000 draws) and the Newey-West companion; the registered verdict
rule (common.verdicts). Arms (no verdict weight): Deribit funding; the 5m price leg (to 2026-09-27); close-outside rows dropped;
tau >= 7 days only (XFUND's exclusion); the trendsr forward copy of BTC=F; the components (CME roll-down -dx and funding) and a
per-year table; the break-even in R (10-day hold at a 5 % stop).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D

SEGS = ("E1", "E2", "GAP", "HO")
SEEDS = {"E1": 11, "E2": 12, "GAP": 13, "HO": 14}


def carry(p: pl.DataFrame, ft: np.ndarray, fr: np.ndarray, extra_mask=None, seed_off: int = 0, B: int = C.N_BOOT) -> dict:
    t = p["t"].to_numpy()
    x = p["x"].to_numpy()
    con = D.contract_id(p["E"].to_list())
    v = p["valid"].to_numpy() & (extra_mask if extra_mask is not None else True)
    iv = C.carry_intervals(t, x, con, v, ft, fr)
    ds = p["ds"].to_numpy()[iv["i"]]
    seg = np.array([C.era_of(z) for z in ds], dtype=object)
    cells, comp, years = {}, {}, {}
    for s in SEGS:
        m = seg == s
        cells[s] = C.cell(iv["c"][m], iv["e"][m], iv["t1"][m], C.SEED + SEEDS[s] + seed_off, B=B)
        comp[s] = {"cme_rolldown_ann": C.ann_rate(-iv["dx"][m], iv["e"][m]), "perp_funding_ann": C.ann_rate(iv["fund"][m], iv["e"][m])}
    yr = np.array([z[:4] for z in ds])
    for y in sorted(set(yr.tolist())):
        m = yr == y
        years[y] = {"n": int(m.sum()), "carry_ann": C.ann_rate(iv["c"][m], iv["e"][m]), "cme_rolldown_ann": C.ann_rate(-iv["dx"][m], iv["e"][m]),
                    "perp_funding_ann": C.ann_rate(iv["fund"][m], iv["e"][m])}
    return {"cells": cells, "components": comp, "years": years, "verdicts": C.verdicts(cells), "n_intervals": int(len(iv["c"]))}


def arms(c, b1, ft, fr) -> dict:
    out = {}
    dt, dv = D.funding_deribit()
    p = D.panel((15, 0), bars=b1, cme_df=c)
    out["deribit_funding"] = carry(p, dt, dv, seed_off=100, B=2000)
    b5 = D.perp_bars("5m")
    out["price_5m"] = carry(D.panel((15, 0), bars=b5, cme_df=c), ft, fr, seed_off=200, B=2000)
    out["drop_close_outside"] = carry(D.panel((15, 0), bars=b1, cme_df=c, drop_close_outside=True), ft, fr, seed_off=300, B=2000)
    out["tau_ge_7"] = carry(p, ft, fr, extra_mask=p["tau"].to_numpy() >= 7.0, seed_off=400, B=2000)
    cf = D.cme(C.BTC_F_FWD)
    out["btc_f_forward_copy"] = carry(D.panel((15, 0), bars=b1, cme_df=cf), ft, fr, seed_off=500, B=2000)
    return out


def main_carry() -> dict:
    pr = C.gate()
    c = D.cme()
    b1 = D.perp_bars("1h")
    ft, fr = D.funding_bybit()
    p = D.panel((15, 0), bars=b1, cme_df=c)
    res = carry(p, ft, fr)
    res["arms"] = arms(c, b1, ft, fr)
    hold, stop = 10.0, 0.05
    res["breakeven"] = {s: {"pct_notional_10d": (res["cells"][s]["mean"] or 0) * hold / 365 * 100,
                            "R_at_5pct_stop": (res["cells"][s]["mean"] or 0) * hold / 365 / stop} for s in SEGS if res["cells"][s].get("mean") is not None}
    res["premise_all_pass"] = pr["all_pass"]
    C.save("res_carry.json", res)
    return res


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["carry", "neff"]
    for k in parts:
        C.log("run", k)
        if k == "carry":
            r = main_carry()
            C.log(r["verdicts"], {s: (r["cells"][s].get("mean"), r["cells"][s].get("lb90"), r["cells"][s].get("ub90")) for s in SEGS})
        elif k == "neff":
            from . import neff as N

            C.gate()
            N.run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
