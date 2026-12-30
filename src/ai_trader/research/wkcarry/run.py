"""REP-SUNGAP-FUT run (block WKCARRY in research/hypotheses.yaml; code frozen at the premise commit). RB-1: refuses to start
unless data/research/wkcarry/premise.json has all_pass.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name wkcarry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.wkcarry.run

Segments: llm_in_sample = era A (Mondays 2005-01-01 .. 2015-12-31) and era B (2016-01-01 .. 2025-06-30, truncated at the
D-FUTOPEN-QA proxy break); the clean holdout 2026-07-01 .. 12-22 is void by the premise (the Monday-row open is not the Sunday
18:00 ET reopen on yfinance after 2025-06), so its row is inconclusive with run false. Era rule (fut.era_stat): passes iff the
pooled W >= 4, its week-cluster lb95 > 4, p < 0.05 and the pooled net W - W_wd >= 3; fails iff ub95(W) < 4 or ub95(net) < 3.
llm_in_sample supports iff both eras pass, contradicts iff either fails, else inconclusive; decisive p = the larger era p.
"""

from __future__ import annotations

import sys

from ai_trader.research.wkcarry import common as C
from ai_trader.research.wkcarry import fut as F


def run() -> dict:
    C.gate()
    cands = F.missed_candidates()
    eras = {}
    for k, (e, (lo, hi)) in enumerate(C.ERAS.items()):
        parts, flags = F.build_parts(C.PRIMARY_MARKETS, lo, hi, cands)
        eras[e] = F.era_stat(parts, seed=C.SEED + 10 * k) | {"window": [lo, hi], "flagged_years": flags}
    vA, vB = eras["A"]["verdict"], eras["B"]["verdict"]
    v = "supports" if (vA == "supports" and vB == "supports") else ("contradicts" if "contradicts" in (vA, vB) else "inconclusive")
    ps = [eras[e].get("p") for e in eras]
    dec = max(ps) if all(p is not None for p in ps) else None
    ps_an = [eras[e].get("p_an") for e in eras]
    dec_an = max(ps_an) if all(p is not None for p in ps_an) else None
    arms = {}
    for name, codes in C.ARMS.items():
        arms[name] = {}
        for k, (e, (lo, hi)) in enumerate(C.ERAS.items()):
            parts, flags = F.build_parts(codes, lo, hi, cands)
            s = F.era_stat(parts, seed=C.SEED + 100 + 10 * k, min_markets=3)
            arms[name][e] = {x: s.get(x) for x in ("W", "lb95", "ub95", "p", "net", "net_lb95", "net_ub95", "W_wd", "verdict", "eligible", "per_market", "weeks")}
    arms["primary_no_open_screen"] = {}
    for k, (e, (lo, hi)) in enumerate(C.ERAS.items()):
        parts, _ = F.build_parts(C.PRIMARY_MARKETS, lo, hi, cands, screen=False)
        s = F.era_stat(parts, seed=C.SEED + 200 + 10 * k)
        arms["primary_no_open_screen"][e] = {x: s.get(x) for x in ("W", "lb95", "ub95", "p", "net", "net_lb95", "net_ub95", "W_wd", "verdict", "eligible")}
    parts, _ = F.build_parts(C.PRIMARY_MARKETS, C.PROXY_BREAK, "2026-12-23", cands, screen=False)
    s = F.era_stat(parts, seed=C.SEED + 300, min_weekends=20, n_boot=500)
    arms["post_break_invalid_proxy"] = {"window": [C.PROXY_BREAK, "2026-12-23"], "note": "the Monday-row open is NOT the Sunday reopen here (D-FUTOPEN-QA); diagnostic only"} | {
        x: s.get(x) for x in ("W", "lb95", "ub95", "net", "W_wd", "eligible")}
    arms["es_nq_1h_exact"] = {code: {"IS_2024-08_2026-06": F.es_nq_exact(code, "2024-08-01", "2026-07-01"), "HO_2026-07_12": F.es_nq_exact(code, "2026-07-01", "2026-12-23")}
                              for code in ("ES", "NQ")}
    hol = {}
    for e in eras:
        pm = eras[e]["per_market"]
        hv = [v2["W_holiday"] for v2 in pm.values() if v2.get("eligible") and v2.get("W_holiday") is not None]
        hol[e] = {"mean_W_holiday": (sum(hv) / len(hv)) if hv else None, "per_market": {c: v2.get("W_holiday") for c, v2 in pm.items()},
                  "gaps": {c: v2.get("holiday_gaps") for c, v2 in pm.items()}}
    arms["post_holiday"] = hol
    res = {"eras": eras, "llm_in_sample": {"verdict": v, "decisive_p": dec, "decisive_p_analytic": dec_an},
           "clean_holdout": {"verdict": "inconclusive", "run": False, "window": list(C.HO),
                             "why": "void by the premise: on yfinance the Monday-row open is not the Sunday 18:00 ET reopen after 2025-06 (D-FUTOPEN-QA)"},
           "arms": arms}
    C.save("res_fut.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(r["llm_in_sample"], {e: (x.get("W"), x.get("lb95"), x.get("net"), x["verdict"]) for e, x in r["eras"].items()})
    _ = sys.argv
