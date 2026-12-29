"""PKTAUD verdicts, multiple testing, harsh readings and result rows (block rule as registered in 804e41c).

    PKTAUD_LEDGER_ROOT=<copy of origin's research/ ledger files> PYTHONIOENCODING=utf-8 \
        .venv/Scripts/python.exe -m ai_trader.research.pktaud.record verdicts|record <registration commit> <premise commit>

AUD-ER-MEAS is the primary (raw; llm_in_sample and clean_holdout rows). AUD-PAPERFILL and AUD-PAPERSLIP are Holm-adjusted over
their decisive bootstrap p; a secondary supports only if it passes its own rule and its Holm-adjusted p < 0.05; it
contradicts if its fail condition holds. D-PKTAUD-0 and the 8 exact checks write one pooled descriptive row each (verdict
'inconclusive' as the placeholder; the outcome in metrics.result). record() patches the registry in memory to origin's.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ai_trader.research.pktaud import common as C

SEG_NOTE_PF = "clean-only window (2026-11-08 .. 12-28) with an internal Part A (November) / Part B (December) split; not an LLM-cutoff holdout of an IS result"


def verdicts() -> dict:
    er, pf = C.load("res_er.json"), C.load("res_pf.json")
    dec = {h: pf[h]["decisive_p"] for h in C.SECONDARIES_ALL}
    dec_an = {h: pf[h]["decisive_p_analytic"] for h in C.SECONDARIES_ALL}
    hb, hba = C.holm(dec), C.holm(dec_an)
    out = {"AUD-ER-MEAS": {"verdict": er["verdict"], "segments": er["segments"], "pass": er["pass"], "fail": er["fail"], "decisive_p": er["decisive_p"],
                           "decisive_p_analytic": er["decisive_p_analytic"], "block_holm": None}}
    for h in C.SECONDARIES_ALL:
        r = pf[h]
        ok = hb[h] is not None and hb[h] < 0.05
        v = "supports" if (r["pass"] and ok) else "contradicts" if r["fail"] else "inconclusive"
        out[h] = {"verdict": v, "pass": r["pass"], "fail": r["fail"], "parts": r["parts"], "decisive_p": r["decisive_p"],
                  "decisive_p_analytic": r["decisive_p_analytic"], "block_holm": hb[h], "block_holm_analytic": hba[h]}
    env = os.environ.get("PKTAUD_LEDGER_ROOT")
    root = Path(env) if env else None
    from ai_trader.research.ledger import family_of, n_trials

    fam = family_of(C.FAMILY, root=root)
    nt = {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}
    for o in out.values():
        o["ledger_family"] = fam
        o["sidak"] = {"family": C.sidak(o["decisive_p"], nt[fam]), "program": C.sidak(o["decisive_p"], nt["PROGRAM"]),
                      "family_analytic": C.sidak(o["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(o["decisive_p_analytic"], nt["PROGRAM"])}
    return {"ids": out, "n_trials": nt, "ledger_root": str(root) if root else "working tree", "holm": hb, "holm_analytic": hba}


def _slim_er(er: dict) -> dict:
    keep = ("n", "G", "mean", "se_cr1", "boot_sd", "lo5", "hi95", "p_upper", "p_lower", "p", "p_analytic", "pass", "fail", "mean_R_engine", "mean_R_meas",
            "by_tier", "by_exit", "n_override", "max_abs_delta")
    return {"cells": {k: {kk: v.get(kk) for kk in keep} for k, v in er["cells"].items()}, "margin": er["margin"],
            "prior_net_r_shift": er["prior_net_r_shift"], "stop_share": er["stop_share"]}


def _slim_pf(pf: dict, key: str) -> dict:
    parts = {}
    for p in ("A", "B"):
        x = pf["parts"][p]
        parts[p] = {"test": x[key], "stale": x["stale"], "stale_abs_median": x["stale_abs_median"], "sim_cost": x["sim_cost"], "paper_cost": x["paper_cost"],
                    "fill_rate_15min": x["fill_rate_15min"], "by_tier": x["by_tier"]}
    return {"parts": parts, "n_units": pf["n_units"], "n_used": pf["n_used"], "exclusions": pf["exclusions"], "margin": pf["margin"],
            "actual_fills": pf["actual_fills"]}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family": C.FAMILY, "run": True}
    er = C.load("res_er.json")
    o = V["ids"]["AUD-ER-MEAS"]
    m = common | {"ledger_family": o["ledger_family"], "verdict_rule": {"pass": o["pass"], "fail": o["fail"], "segments": o["segments"], "overall": o["verdict"]},
                  "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "sidak": o["sidak"], "results": _slim_er(er)}
    for seg, name in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        cells = {k: {kk: er["cells"][k][kk] for kk in ("n", "G", "mean", "lo5", "hi95", "p", "p_analytic")} for k in er["cells"] if k.endswith(seg)}
        C.record("AUD-ER-MEAS", name, o["segments"][seg], m | {"segment_cells": cells},
                 note=f"PKTAUD AUD-ER-MEAS {seg}: {o['segments'][seg]} (overall {o['verdict']}); TOST |mean Delta| < 0.02 R per spec",
                 data="data/research/pktaud/res_er.json", registry=reg)
    pf = C.load("res_pf.json")
    for h, key in (("AUD-PAPERFILL", "paperfill"), ("AUD-PAPERSLIP", "paperslip")):
        o = V["ids"][h]
        m = common | {"ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("pass", "fail", "parts")}, "decisive_p": o["decisive_p"],
                      "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"], "block_holm_analytic": o["block_holm_analytic"],
                      "sidak": o["sidak"], "segment_note": SEG_NOTE_PF, "results": _slim_pf(pf, key)}
        C.record(h, "clean_holdout", o["verdict"], m, note=f"PKTAUD {h}: {o['verdict']} (own rule pass {o['pass']}, Holm p {o['block_holm']:.3g})",
                 data="data/research/pktaud/res_pf.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-PKTAUD-0", "pooled", "inconclusive",
             common | {"descriptive": True, "all_pass": pr["all_pass"], "gating": pr["gating"], "tier_proxy_agreement": pr["tier_proxy"]["agreement"],
                       "counts": {"er": pr["counts"]["er"]["by_spec_seg"], "pf_units": pr["counts"]["pf"]["units"], "pf_by_part": pr["counts"]["pf"]["by_part"]},
                       "packets_reproduced": [r["session"] for r in pr["packets"]["rows"] if r["match"]]},
             note="PKTAUD reproductions, comparators, counts and metric sanity (descriptive placeholder verdict)", data="data/research/pktaud/premise.json",
             registry=reg)
    ck = C.load("checks.json")
    for h in C.D_IDS:
        r = ck[h]
        res = r.get("result")
        slim = {k: v for k, v in r.items() if k not in ("rules", "rows", "examples", "take_rows", "crossing", "journaled_illiquid")}
        if h == "D-PK8-4":
            slim["rules"] = [{k: x[k] for k in ("id", "assets", "horizon", "relevance", "reason", "names_trend_4h_stop_or_sizing_term")} for x in r["rules"]]
        if h == "D-ER-2":
            slim["rows"] = [{k: x[k] for k in ("symbol", "tier", "journaled", "reproduced", "repro_ok", "measured")} for x in r["rows"]]
        C.record(h, "pooled", "inconclusive", common | {"descriptive": True, "result": res, "bug": r.get("bug"), "population_sessions": ck["population_sessions"],
                                                       "current_rules_rev": ck["current_rules_rev"], **{"check": slim}},
                 note=f"PKTAUD {h}: {res}", data="data/research/pktaud/checks.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
