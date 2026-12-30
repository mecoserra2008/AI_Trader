"""SIGNAT record step (bookkeeping; the registered statistic is run.py's, frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.signat.record

Three rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
D-SIGNAT-P pooled (descriptive), OSA-SIG1D-NATIVE llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import sys

from ai_trader.research.signat import common as C

DATA = "data/research/signat/res.json; data/research/signat/premise.json; data/research/signat/premise_a.json; data/research/signat/premise_b.json; data/research/signat/premise_c.json; research/reports/signat_2026-12-30.md"
KEEP = ("n", "coins", "days", "coins_per_day_mean", "n_dropped_rv0", "ql_a", "ql_b", "rel", "rel_ci95", "zbar", "se_z", "ub95", "lb95", "p_ni", "pass", "contra")


def _cell(c: dict) -> dict:
    return {k: c[k] for k in KEEP if k in c}


def main(commits: dict) -> list[dict]:
    pr, pa, pb, pc = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    r = C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-SIGNAT-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "rb1_deskxr": {"reproduced": pa["reproduced"], "diff": pa["diff"]}, "provenance": pa["provenance"], "counts": pr["counts"],
        "alignment_bybit_btc": pb["alignment_bybit_btc"], "delta_inputs": {e: pb["counts"][e]["delta"] for e in C.SEGS},
        "sim": {e: {"params": pc["eras"][e]["params"], "scenarios": pc["eras"][e]["scenarios"], "shift_1pct": pc["eras"][e]["shift_1pct"]} for e in C.SEGS},
        "power": pc["power"]},
        note="SIGNAT premise outputs (descriptive): RB-1 DESKXR B reproduced exactly; factor provenance; 00:00 UTC alignment; counts per era; PS-1(d) null simulation and IP-1 power.",
        data=DATA, registry=reg)]
    P, V, M = r["primary"], r["verdict"], r["multiplicity"]
    f = lambda e: f"{P[e]['rel']:+.4f} (95 % [{P[e]['rel_ci95'][0]:+.4f}, {P[e]['rel_ci95'][1]:+.4f}]; ub95(z) {P[e]['ub95']:+.5f}; {'passes' if P[e]['pass'] else ('contradicts' if P[e]['contra'] else 'neither')})"  # noqa: E731
    A = r["arms"]
    g = lambda k, e: f"{A[k]['cells'][e]['rel']:+.3f}"  # noqa: E731
    note = (f"QLIKE(corrected house 1.33 x 24 sigma_1h^2) / QLIKE(native 1d robust_bc) - 1 on next-day RV24, 00:00 UTC origins, Binance bn1h: "
            f"E1 2021-22 {f('E1')}, E2 2023-24H1 {f('E2')}, E3 2024H2-26H1 {f('E3')}; HO {f('HO')}. "
            f"Arms (rel): factor 1.45 {g('factor_1.45', 'E1')} / {g('factor_1.45', 'E2')} / {g('factor_1.45', 'E3')} / HO {g('factor_1.45', 'HO')}; "
            f"uncorrected house {g('uncorrected_house', 'E1')} / {g('uncorrected_house', 'E2')} / {g('uncorrected_house', 'E3')} / HO {g('uncorrected_house', 'HO')}; "
            f"HAR vs native {g('har_vs_native', 'E1')} / {g('har_vs_native', 'E2')} / {g('har_vs_native', 'E3')} / HO {g('har_vs_native', 'HO')}.")
    for seg, v, extra in (("llm_in_sample", V["llm_in_sample"], {"eras": {e: _cell(P[e]) for e in C.IS_ERAS}, "decisive_p": V["decisive_p_IS"]}),
                          ("clean_holdout", V["clean_holdout"], {"HO": _cell(P["HO"]), "decisive_p": V["p_HO"]})):
        key = "IS" if seg == "llm_in_sample" else "HO"
        rows.append(C.record("OSA-SIG1D-NATIVE", seg, v, {
            **base, "kind": "own structural vs alternative", "prior": C.PRIOR["OSA-SIG1D-NATIVE"], "family": "DESKAUD", "ledger_family": M["ledger_family"],
            "n_trials": {"FORECAST": M["n_FORECAST"], "PROGRAM": M["n_PROGRAM"]}, "holm": M["holm_programme"][key], "sidak_FORECAST": M["sidak_FORECAST"][key],
            "sidak_PROGRAM": M["sidak_PROGRAM"][key], "segment_verdicts": {"llm_in_sample": V["llm_in_sample"], "clean_holdout": V["clean_holdout"]},
            "premise_power_equal": pc["power"], "arms": {k: {"verdict": a["verdict"], "cells": {e: _cell(c) for e, c in a["cells"].items()}} for k, a in A.items()},
            "descriptive": r["descriptive"], **extra}, note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    import json

    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
