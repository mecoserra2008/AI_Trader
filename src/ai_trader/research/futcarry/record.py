"""FUTCARRY record step (bookkeeping; the registered statistics are run.py's and neff.py's, frozen at the premise commit 164aa2c).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futcarry.record [posthoc | record]

posthoc  Labelled post hoc descriptives (no verdict weight), data/research/futcarry/post_hoc.json:
         (1) MEC-CMEPERP-CARRY's E1 without each calendar year (2020 / 2021 / 2022) and E2 without each year;
         (2) the iid t(4) participation-ratio ceiling at the shapes of D-FUT-NEFF's daily and VIX-state cells (a property of the
             (units, days) shape only), so that the state split is read against its own ceiling.
record   Four ids through ai_trader.research.hypotheses.record (origin's registry patched in memory; each written line captured):
         D-FUTCARRY-P pooled, D-CME-ROLL pooled, MEC-CMEPERP-CARRY llm_in_sample / clean_holdout, D-FUT-NEFF pooled.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import data as D

DATA = ("data/research/futcarry/res_carry.json; data/research/futcarry/res_neff.json; data/research/futcarry/premise*.json; "
        "data/research/futcarry/post_hoc.json; research/reports/futcarry_2026-12-30.md")
COMMITS = {"premise_commit": "164aa2c", "registered_commit": "b75cba4", "ledger_commit": "1c4f3dc"}


def posthoc() -> dict:
    out: dict = {"label": "post hoc, labelled, no verdict weight"}
    c, b1 = D.cme(), D.perp_bars("1h")
    ft, fr = D.funding_bybit()
    p = D.panel((15, 0), bars=b1, cme_df=c)
    iv = C.carry_intervals(p["t"].to_numpy(), p["x"].to_numpy(), D.contract_id(p["E"].to_list()), p["valid"].to_numpy(), ft, fr)
    ds = p["ds"].to_numpy()[iv["i"]]
    seg = np.array([C.era_of(z) for z in ds], dtype=object)
    yr = np.array([z[:4] for z in ds])
    loyo = {}
    for era, years in (("E1", ("2020", "2021", "2022")), ("E2", ("2023", "2024", "2025"))):
        for y in years:
            m = (seg == era) & (yr != y)
            loyo[f"{era}_without_{y}"] = C.cell(iv["c"][m], iv["e"][m], iv["t1"][m], C.SEED + 700 + int(y), B=2000)
    out["leave_one_year_out"] = loyo
    r = C.load("res_neff.json")
    rng = np.random.default_rng(C.SEED + 800)
    ceil = {}
    for sec in ("daily", "vix"):
        for k, v in r[sec].items():
            n, T = v.get("units", 0), v.get("obs", 0)
            if n < 3 or T < 40:
                ceil[f"{sec}|{k}"] = None
                continue
            vals = [C.eig_neff(np.corrcoef(rng.standard_t(4, size=(T, n)), rowvar=False))["participation_ratio"] for _ in range(60)]
            ceil[f"{sec}|{k}"] = float(np.mean(vals))
    out["iid_pr_ceiling"] = ceil
    C.save("post_hoc.json", out)
    return out


def record() -> list:
    pr = C.load("premise.json")
    pa, pb, pc, pd_ = (C.load(f"premise_{k}.json") for k in "abcd")
    rc = C.load("res_carry.json")
    rn = C.load("res_neff.json")
    ph = C.load("post_hoc.json")
    reg = C.origin_registry()
    nF, nP = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    rows = []
    base = {**COMMITS, "family": "DESKAUD", "ledger_family": C.ledger_family("DESKAUD")}
    # D-FUTCARRY-P
    m = {**base, "descriptive": True, "result": "descriptive", "checks": pr["checks"], "all_pass": pr["all_pass"],
         "inventory": pa["inventory"], "counts": pa["counts"], "rb1": {"pilot": pb["pilot"], "xfund": pb["xfund"]["rebuilt"],
         "v1ccost": pb["v1ccost"], "dbtfund_f8": pb["dbtfund_f8"], "bookx_fam": {"pr": pb["bookx_fam"]["eig_ideation14"]["participation_ratio"],
         "entropy": pb["bookx_fam"]["eig_ideation14"]["entropy_neff"], "onc": pb["bookx_fam"]["onc_n_eff"]}, "trendsr_v0": pb["trendsr_v0"]},
         "ps1d": {"exact_convergence": pc["exact_convergence"], "monthly_funding_sd": pc["monthly_funding_sd"], "power": pc["power"]["phi0.8_funding_sd"],
                  "later_power": pc["later_power"]}}
    rows.append(C.record("D-FUTCARRY-P", "pooled", "inconclusive", m, registry=reg, data=DATA,
                         note="FUTCARRY D-FUTCARRY-P: descriptive (21 / 21 premise checks pass; RB-1 exact incl. XFUND D-XFUND-4; CME BTC on disk = continuous front month only)"))
    # D-CME-ROLL
    m = {**base, "descriptive": True, "result": "descriptive", "minute_best": pa["minute"]["best"], "minute_second": pa["minute"]["second"],
         "minute_ratio": pa["minute"]["ratio_second_to_best"], "identity_1h_5m": pa["identity_1h_5m"], "per_k": pa["roll"]["per_k"],
         "big_argmax_k_dist": pa["roll"]["big_argmax_k_dist"], "n_big": pa["roll"]["n_big"], "qa": {k: v for k, v in pa["qa"].items() if not k.endswith("_dates")},
         "exclusions": pa["exclusions"],
         "reading": "close = 15:00 CT settlement; continuous series = front contract on every row but the last trading day, whose close is the final settlement (16:00 London); LTD rows and the intraday last row invalid; intervals across a roll dropped"}
    rows.append(C.record("D-CME-ROLL", "pooled", "inconclusive", m, registry=reg, data=DATA,
                         note="FUTCARRY D-CME-ROLL: descriptive (settle 15:00 CT, robust sd 17.6 bp vs 27.3 at 14:55; 62 of 65 large jumps at k = 0 / +1 around the last trading day)"))
    # MEC-CMEPERP-CARRY
    cells, v = rc["cells"], rc["verdicts"]
    p_is = max(cells["E1"]["p_boot_gt_thresh"], cells["E2"]["p_boot_gt_thresh"])
    p_ho = cells["HO"]["p_boot_gt_thresh"]
    arms = {a: {"verdicts": x["verdicts"], "means": {s: x["cells"][s].get("mean") for s in x["cells"]},
                "lb90": {s: x["cells"][s].get("lb90") for s in x["cells"]}, "ub90": {s: x["cells"][s].get("ub90") for s in x["cells"]}} for a, x in rc["arms"].items()}
    common = {**base, "kind": "mechanical", "prior": reg["MEC-CMEPERP-CARRY"]["prior"], "seen": "pooled sign and size seen through XFUND D-XFUND-4 (reproduced in the premise)",
              "components": rc["components"], "years": rc["years"], "arms": arms, "breakeven": rc["breakeven"], "gap_cell": cells["GAP"],
              "post_hoc_leave_one_year_out": {k: {"mean": x.get("mean"), "lb90": x.get("lb90"), "ub90": x.get("ub90")} for k, x in ph["leave_one_year_out"].items()},
              "n_trials": {"FORECAST": nF, "PROGRAM": nP}, "rule": "pass iff C > 0.02 and bootstrap lb90 > 0 and CR1-t lb90 > 0; contra iff both ub90 < 0"}
    m_is = {**common, "cells": {"E1": cells["E1"], "E2": cells["E2"]}, "decisive_p": p_is, "holm": p_is,
            "sidak_FORECAST": C.sidak(p_is, nF), "sidak_PROGRAM": C.sidak(p_is, nP)}
    rows.append(C.record("MEC-CMEPERP-CARRY", "llm_in_sample", v["llm_in_sample"], m_is, registry=reg, data=DATA,
                         note=(f"FUTCARRY MEC-CMEPERP-CARRY IS {v['llm_in_sample']}: E1 C {cells['E1']['mean']*100:+.2f} %/yr "
                               f"[{cells['E1']['lb90']*100:+.2f}, {cells['E1']['ub90']*100:+.2f}] (CME leg cheaper; 2021 funding), "
                               f"E2 {cells['E2']['mean']*100:+.2f} [{cells['E2']['lb90']*100:+.2f}, {cells['E2']['ub90']*100:+.2f}]")))
    m_ho = {**common, "cells": {"HO": cells["HO"]}, "decisive_p": p_ho, "sidak_FORECAST": C.sidak(p_ho, nF), "sidak_PROGRAM": C.sidak(p_ho, nP)}
    rows.append(C.record("MEC-CMEPERP-CARRY", "clean_holdout", v["clean_holdout"], m_ho, registry=reg, data=DATA,
                         note=(f"FUTCARRY MEC-CMEPERP-CARRY HO {v['clean_holdout']}: C {cells['HO']['mean']*100:+.2f} %/yr "
                               f"[{cells['HO']['lb90']*100:+.2f}, {cells['HO']['ub90']*100:+.2f}] on 111 intervals / 6 months; later read MEC-CMEPERP-CARRY-L (2027)")))
    # D-FUT-NEFF
    key = {k: {f: rn["weekly"][k].get(f) for f in ("units", "obs", "participation_ratio", "entropy_neff", "avg_corr_neff", "top_eig_share", "onc_n_eff")}
           for k in rn["weekly"]}
    ceil_w = {k: pd_["cells"][k].get("iid_pr_ceiling_mean") for k in pd_["cells"]}
    m = {**base, "descriptive": True, "result": "descriptive", "weekly": key, "iid_ceiling_weekly": ceil_w, "daily": rn["daily"], "vix": rn["vix"],
         "iid_ceiling_daily_vix_post_hoc": ph["iid_pr_ceiling"], "vix_state_days": pd_["vix_state_days"],
         "not_estimable": ["inst|NHO|backwardation", "volret|NHO|backwardation", "class|NHO|backwardation (10 days < 40-day pair rule: every pair set to 0)"]}
    rows.append(C.record("D-FUT-NEFF", "pooled", "inconclusive", m, registry=reg, data=DATA,
                         note=(f"FUTCARRY D-FUT-NEFF: descriptive (weekly participation ratio of the V0 instrument P&L streams "
                               f"{rn['weekly']['inst|N1']['participation_ratio']:.1f} / {rn['weekly']['inst|N2']['participation_ratio']:.1f} / "
                               f"{rn['weekly']['inst|NHO']['participation_ratio']:.1f} of 40 / 45 / 46 in N1 / N2 / NHO; raw vol-scaled returns "
                               f"{rn['weekly']['volret|N1']['participation_ratio']:.1f} / {rn['weekly']['volret|N2']['participation_ratio']:.1f})")))
    return rows


def main(argv: list[str]) -> int:
    for k in argv or ["posthoc", "record"]:
        C.log(k)
        r = {"posthoc": posthoc, "record": record}[k]()
        if k == "record":
            C.log(len(r), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
