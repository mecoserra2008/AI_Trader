"""EDGE18 record step (bookkeeping; the registered statistic is run.py's, frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge18.record '{"premise": "...", ...}'

Three rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
D-WICKFADE-P pooled (descriptive), MNT-WICKFADE-BTC llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import sys

from ai_trader.research.edge18 import common as C

DATA = ("data/research/edge18/res.json; data/research/edge18/premise.json; data/research/edge18/premise_a.json; data/research/edge18/premise_b.json; "
        "data/research/edge18/premise_c.json; research/reports/edge18_2026-12-30.md")
KEEP = ("n", "days", "mean_bp", "lb90", "ub90", "se_cluster", "p_boot", "median_bp", "hit_rate", "verdict")


def _cell(c: dict) -> dict:
    return {k: c[k] for k in KEEP if k in c}


def main(commits: dict) -> list[dict]:
    pr, pa, pb, pc = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    r = C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-WICKFADE-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(bool(v) for v in pr["checks"].values()), "checks": len(pr["checks"]),
        "rb1": pa["checks"], "grid": pa["grid"], "tick_table": pb["tick_table"], "fees": {k: pb["fees"][k] for k in ("crypto", "dated_schedule", "git_history")},
        "fills_k4": pb["fills_k4"], "counts": pr["counts"], "null": pr["null"], "power": pr["power"]},
        note=("EDGE18 premise outputs (descriptive): D-WICK-PATH grid and MEC-WICK-XR units / shares / martingale means rebuilt exactly; tick 0.5 to 2023-01, "
              "0.1 from 2023-02; one fee schedule (2.0 / 5.5 bp); fills = 99.75-100 % of crossings; martingale null loses the fee (-7.9 / -6.9 / -7.3 / -7.6 bp); "
              "power at +5 bp 0.83 / 0.78 / 0.97, HO 0.57."),
        data=DATA, registry=reg)]
    P, V, M, A = r["primary"], r["verdict"], r["multiplicity"], r["arms"]

    def f(e):
        c = P[e]
        return f"{c['mean_bp']:+.2f} bp (90 % [{c['lb90']:+.2f}, {c['ub90']:+.2f}]; n {c['n']:,}, {c['days']} days; {c['verdict']})"

    def g(k):
        return " / ".join(f"{A[k][e]['mean_bp']:+.2f}" for e in C.SEGS)

    note = (f"Mean net P&L per fill (bp), resting limit 1 tick beyond the k 4 stop, 1-tick trade-through fill, taker exit at fill bar + 3, maker 2.0 / taker 5.5 bp, "
            f"Bybit BTCUSDT 5m: E1 2020-04 .. 2022 {f('E1')}, E2 2023-24 {f('E2')}, E3 2025-26H1 {f('E3')}; HO 2026-07 .. 09-27 {f('HO')}. "
            f"Arms E1 / E2 / E3 / HO: gross {g('gross_h3')}; BUY {g('long_h3')}; SELL {g('short_h3')}; exit +5 min {g('exit_h1')}; +30 min {g('exit_h6')}; "
            f"fill-bar close {g('exit_h0')}; touch fills {g('touch_fill_h3')}; k 2.5 {g('k25_h3')}.")
    for seg, v, extra in (("llm_in_sample", V["llm_in_sample"], {"eras": {e: _cell(P[e]) for e in C.IS_ERAS}, "decisive_p": V["decisive_p_IS"]}),
                          ("clean_holdout", V["clean_holdout"], {"HO": _cell(P["HO"]), "decisive_p": V["p_HO"]})):
        key = "IS" if seg == "llm_in_sample" else "HO"
        rows.append(C.record("MNT-WICKFADE-BTC", seg, v, {
            **base, "kind": "monetisation", "prior": C.PRIOR["MNT-WICKFADE-BTC"], "family": C.FAMILY["MNT-WICKFADE-BTC"], "ledger_family": M["ledger_family"],
            "n_trials": {M["ledger_family"]: M["n_family"], "PROGRAM": M["n_PROGRAM"]}, "holm": M["holm_programme"][key], "sidak_family": M["sidak_family"][key],
            "sidak_PROGRAM": M["sidak_PROGRAM"][key], "segment_verdicts": {"llm_in_sample": V["llm_in_sample"], "clean_holdout": V["clean_holdout"]},
            "premise_power": pr["power"], "arms": {k: {e: _cell(c) for e, c in a.items()} for k, a in A.items()}, "tier3a": bool(r["tier3a"]),
            "tier3a_eligible": True, **extra}, note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    import json

    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
