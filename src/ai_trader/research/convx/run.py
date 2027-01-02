"""MEC-CONVX-COST run (frozen at the premise commit; refuses before the premise passes, RB-1): the two break-even fits per cell on
the premise's weekly series, Delta = BE_straddle - BE_trend against the registered lines (premise.json "lines", BTC7: the fixed rule of premise.fix), the
verdict, and the arms (no verdict weight; each arm's lines recomputed by the same four families on its own weeks).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.convx.run
"""

from __future__ import annotations

from datetime import date

import numpy as np

from . import common as C
from . import premise as P


def fit_cell(x, Pt, Ps) -> dict:
    f = C.fit_pair(x[None], Pt[None], Ps[None])
    ct, cs = f["ct"][0], f["cs"][0]
    return {"n": int(len(x)), "delta": float(f["delta"][0]), "be_t": float(f["be_t"][0]), "be_s": float(f["be_s"][0]),
            "trend": {"a": float(ct[0]), "b": float(ct[1]), "d": float(ct[2])}, "straddle": {"a": float(cs[0]), "b": float(cs[1])},
            "mean_Pt": float(np.mean(Pt)), "mean_Ps": float(np.mean(Ps)), "mean_x2": float(np.mean(x * x))}


def arm(L: dict, rng, key_t: str = "Pt", key_P: str = "s_P", drop_flat: bool = False, R_all=None, cells=C.CELLS) -> dict:
    out = {}
    for c in cells:
        x, Pt, Ps, m = P.cell_arrays(L, c, key_P=key_P, key_t=key_t, drop_flat=drop_flat)
        if len(x) < 12:
            continue
        r = fit_cell(x, Pt, Ps)
        ln = C.family_lines(x, Pt, Ps, rng, k_shift=500, k_boot=1000, k_plant=1000, R=None if R_all is None else R_all[:, m])
        fl = C.fixed_lines(ln["fam"])
        r.update({"hi": fl["hi"], "lo": fl["lo"], "hi_all4": ln["hi"], "lo_all4": ln["lo"], "fam": ln["fam"]})
        out[c] = r
    return out


def main() -> dict:
    pr = C.gate()
    legs = P.load_legs()
    L = legs["BTC7"]
    lines = pr["lines"]["BTC7"]
    cells = {}
    for c in C.CELLS:
        x, Pt, Ps, m = P.cell_arrays(L, c)
        r = fit_cell(x, Pt, Ps)
        r.update({"hi": lines[c]["hi"], "lo": lines[c]["lo"], "fam": lines[c]["fam"], "b_t": r["trend"]["b"], "b_line": lines[c]["b_line"]})
        cells[c] = r
    v = C.verdict(cells)
    rng = np.random.default_rng(C.SEED + 7)
    cz = np.load(P.BETATR / "closes.npz", allow_pickle=False)
    syms = [str(s) for s in cz["syms"]]

    def R_for(key):
        coin = key[:3]
        tr = legs["TR" + coin]
        Fs = [date.fromisoformat(str(f)) for f in legs[key]["F"]]
        return C.random_entry_legs(cz["CL"][syms.index(coin + "USDT")], tr["entry_ms"], tr["exit_ms"], tr["sf"], tr["cost_r"], Fs, 500, rng)

    R7 = R_for("BTC7")
    arms = {
        "flat_weeks_excluded": arm(L, rng, drop_flat=True),
        "marks_no_fees": arm(L, rng, key_P="s_P_nofee", R_all=R7),
        "marks_plus_half_spread": arm(L, rng, key_P="s_P_spread", R_all=R7),
        "grid_0000_fri_thu_days": arm(L, rng, key_t="Pt00", R_all=R7),
        "side_long_trades_only": arm(L, rng, key_t="Pt_long"),
        "side_short_trades_only": arm(L, rng, key_t="Pt_short"),
        "straddle_14d": arm(legs["BTC14"], rng),
        "eth_7d": arm(legs["ETH7"], rng, R_all=R_for("ETH7"), cells=("IS", "E3", "HO")),
    }
    # break-even in R per week at the straddle's notional (descriptive)
    u = C.in_cell(L["cell"], "IS") & L["s_usable"]
    prem_frac = float(np.median((L["s_prem_c"][u] + L["s_prem_p"][u]) / L["s_S0"][u]))
    sf_med = float(np.median(legs["TRBTC"]["sf"]))
    ntl = {"median_premium_frac_of_S0": prem_frac, "median_stop_frac_btc": sf_med,
           "trend_a_R_per_week": cells["IS"]["trend"]["a"],
           "straddle_a_in_R_at_1R_notional": cells["IS"]["straddle"]["a"] * prem_frac / sf_med,
           "note": "straddle intercept per unit premium x premium / S0 = P&L per unit notional; / stop fraction = R of a spec A position of the same notional"}
    # side-conditioned straddle weeks: weeks the leg is net long / short / flat at W's start (descriptive means)
    res = {"cells": cells, "verdict": v, "arms": arms, "notional": ntl, "premise_power": pr["power"]}
    C.save("res.json", res)
    C.log("[run]", {c: (round(cells[c]["delta"], 3), round(cells[c]["be_t"], 3), round(cells[c]["be_s"], 3), round(cells[c]["hi"], 3),
                        round(cells[c]["lo"], 3)) for c in C.CELLS}, v)
    for k, a in arms.items():
        C.log("[arm]", k, {c: (round(r["delta"], 3), round(r["be_t"], 3), round(r["be_s"], 3), round(r["hi"], 3), round(r["lo"], 3)) for c, r in a.items()})
    return res


if __name__ == "__main__":
    main()
