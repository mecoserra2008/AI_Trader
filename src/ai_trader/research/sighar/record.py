"""SIGHAR record step (bookkeeping; the registered statistics are run.py's, frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sighar.record '{"premise": "...", ...}'

Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
D-SIGHAR-P pooled (descriptive), OSA-HAR1D-BYNEW and OSA-SIGFAC-AGE llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import sys

from ai_trader.research.sighar import common as C

DATA = ("data/research/sighar/res.json; data/research/sighar/premise.json; data/research/sighar/premise_a.json; data/research/sighar/premise_b.json; "
        "data/research/sighar/premise_c.json; research/reports/sighar_2026-12-30.md")
KEEP = ("n", "coins", "days", "coins_per_day_mean", "n_dropped_rv0", "ql_h", "ql_a", "rel", "rel_ci95", "se_rel", "zbar", "se_z", "ub95", "dbar", "lb95_d",
        "p_sup", "pass", "contra")


def _cell(c: dict) -> dict:
    return {k: c[k] for k in KEEP if k in c}


def _f(c: dict) -> str:
    if "rel" not in c:
        return "n/a"
    v = "passes" if c["pass"] else ("contradicts" if c["contra"] else "neither")
    return f"{c['rel']:+.4f} (95 % [{c['rel_ci95'][0]:+.4f}, {c['rel_ci95'][1]:+.4f}]; ub95(z) {c['ub95']:+.5f}; {c['days']} days, {c['coins']} coins; {v})"


def main(commits: dict) -> list[dict]:
    pr, pa, pb, pc = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    r = C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-SIGHAR-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "rb1_signat": {"reproduced": pa["reproduced"], "diff": pa["diff"]}, "counts": pr["counts"], "units_ge_2000_bars": pb["units_ge_2000_bars"],
        "universe": pb["universe"], "vol_block_check": {"n": pb["vol_block_check"]["n"], "equal": pb["vol_block_check"]["equal"]},
        "lake_btc_check": pb["lake_btc_check"], "calibration": pc["calibration_bn_E3"], "power": pc["power"], "later_read": pr["later_read"]},
        note="SIGHAR premise outputs (descriptive): RB-1 SIGNAT's HAR arms reproduced exactly; by1h-new design counts; market_state HAR print reproduced; PS-1(d) real-noise null and IP-1 power.",
        data=DATA, registry=reg)]
    P, V, M, A = r["primary"], r["verdict"], r["multiplicity"], r["arms"]
    g = lambda k, s: f"{A[k]['cells'][s]['rel']:+.3f}" if "rel" in A[k]["cells"][s] else "n/a"  # noqa: E731
    note = (f"QLIKE(house HAR-1d as market_state prints it) / QLIKE(corrected house 1.33 x 24 sigma_1h^2) - 1 on next-day RV24, 00:00 UTC origins, "
            f"Bybit by1h coins with no bn1h file: IS 2025-26H1 {_f(P['IS'])}; HO {_f(P['HO'])}; har_unavailable dropped {r['har_unavailable_dropped']}. "
            f"Arms (rel IS / HO): GK HAR {g('gk_har_vs_house_c', 'IS')} / {g('gk_har_vs_house_c', 'HO')}; r24^2 target {g('target_r24sq', 'IS')} / {g('target_r24sq', 'HO')}; "
            f"overlap control {g('overlap_control', 'IS')} / {g('overlap_control', 'HO')}; short fits {g('short_fit_only', 'IS')} / {g('short_fit_only', 'HO')}; "
            f"young {g('young_lt365', 'IS')} / {g('young_lt365', 'HO')}; old {g('old_ge365', 'IS')} / {g('old_ge365', 'HO')}. One regime (by1h starts 2024-12-01).")
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        rows.append(C.record("OSA-HAR1D-BYNEW", seg, V[seg], {
            **base, "kind": "own structural vs alternative", "prior": C.PRIOR["OSA-HAR1D-BYNEW"], "family": "DESKAUD", "ledger_family": M["ledger_family"],
            "n_trials": {"FORECAST": M["n_FORECAST"], "PROGRAM": M["n_PROGRAM"]}, "holm": M[key]["holm"]["OSA-HAR1D-BYNEW"],
            "sidak_FORECAST": M[key]["sidak_FORECAST"]["OSA-HAR1D-BYNEW"], "sidak_PROGRAM": M[key]["sidak_PROGRAM"]["OSA-HAR1D-BYNEW"],
            "segment_verdicts": {"llm_in_sample": V["llm_in_sample"], "clean_holdout": V["clean_holdout"]}, "cell": _cell(P[key]),
            "decisive_p": V["p_IS" if key == "IS" else "p_HO"], "har_unavailable_dropped": r["har_unavailable_dropped"][key],
            "arms": {k: {"verdict": a["verdict"], "cells": {s: _cell(c) for s, c in a["cells"].items()}} for k, a in A.items()},
            "descriptive": r["descriptive"], "premise_power": pc["power"], "one_regime": True}, note=note, data=DATA, registry=reg))
    G = r["age"]
    gv = G["verdict"]
    note_a = (f"QLIKE(age factor: 1.50 x 24 sigma_1h^2 if listed < 365 days at the origin, else 1.33) / QLIKE(single 1.33) - 1 on next-day RV24, 00:00 UTC: "
              f"bn1h E2 2023-24H1 {_f(G['cells']['E2'])}; E3 2024H2-26H1 {_f(G['cells']['E3'])}; by1h-new HO {_f(G['cells']['HO'])}. "
              f"Young shares E2 / E3 / HO {G['young_share']['E2']:.3f} / {G['young_share']['E3']:.3f} / {G['young_share']['HO']:.3f}.")
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        cells = {e: _cell(G["cells"][e]) for e in (("E2", "E3") if key == "IS" else ("HO",))}
        rows.append(C.record("OSA-SIGFAC-AGE", seg, gv[seg], {
            **base, "kind": "own structural vs alternative", "prior": C.PRIOR["OSA-SIGFAC-AGE"], "family": "DESKAUD", "ledger_family": M["ledger_family"],
            "n_trials": {"FORECAST": M["n_FORECAST"], "PROGRAM": M["n_PROGRAM"]}, "holm": M[key]["holm"]["OSA-SIGFAC-AGE"],
            "sidak_FORECAST": M[key]["sidak_FORECAST"]["OSA-SIGFAC-AGE"], "sidak_PROGRAM": M[key]["sidak_PROGRAM"]["OSA-SIGFAC-AGE"],
            "segment_verdicts": {"llm_in_sample": gv["llm_in_sample"], "clean_holdout": gv["clean_holdout"]}, "cells": cells,
            "decisive_p": gv["p_IS" if key == "IS" else "p_HO"], "young_share": G["young_share"],
            "arms": {k: _cell(c) for k, c in G["arms"].items()}}, note=note_a, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    import json

    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
