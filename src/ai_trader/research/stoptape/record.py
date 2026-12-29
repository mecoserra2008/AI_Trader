"""STOPTAPE verdicts, multiple testing, harsh readings, result rows (block rule as registered).

    STOPTAPE_LEDGER_ROOT=<copy of origin's research/ files> PYTHONIOENCODING=utf-8 \
        .venv/Scripts/python.exe -m ai_trader.research.stoptape.record verdicts|record <registration commit> <premise commit>

AUD-STOPB-MID is the primary (raw). AUD-STOPB-IL, AUD-STOPB-TRADFI, MEC-3SCAL, MEC-STOPK and MEC-STOPLAT are Holm-adjusted
over their decisive bootstrap p; a secondary supports only if it passes its own rule and its Holm-adjusted p < 0.05; it
contradicts if its fail condition holds. One clean_holdout row per id (clean-only window, internal Part A / Part B split);
D-STOPTAPE-0 records one pooled descriptive row.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ai_trader.research.stoptape import common as C

FAMILY = "DESKAUD"
SECONDARIES = ("AUD-STOPB-IL", "AUD-STOPB-TRADFI", "MEC-3SCAL", "MEC-STOPK", "MEC-STOPLAT")
FILES = {"AUD-STOPB-MID": "res_mid.json", "AUD-STOPB-IL": "res_il.json", "AUD-STOPB-TRADFI": "res_tradfi.json",
         "MEC-3SCAL": "res_scal.json", "MEC-STOPK": "res_stopk.json", "MEC-STOPLAT": "res_stoplat.json"}
SEG_NOTE = "clean-only window (2026-11-09 .. 12-28) with an internal Part A (November) / Part B (December) split; not an LLM-cutoff holdout of an IS result"


def verdicts() -> dict:
    R = {h: C.load(f) for h, f in FILES.items()}
    dec = {h: R[h]["decisive_p"] for h in SECONDARIES}
    dec_an = {h: R[h]["decisive_p_analytic"] for h in SECONDARIES}
    hb, hba = C.holm(dec), C.holm(dec_an)
    out = {}
    m = R["AUD-STOPB-MID"]
    out["AUD-STOPB-MID"] = {"verdict": m["verdict"], "parts": {p: m["parts"][p]["verdict"] for p in C.PARTS},
                            "parts_analytic": {p: m["parts"][p]["verdict_analytic"] for p in C.PARTS},
                            "decisive_p": m["decisive_p"], "decisive_p_analytic": m["decisive_p_analytic"], "block_holm": None,
                            "rule": m["rule"], "rule_analytic": m["rule_analytic"], "rule_pooled_36d_sensitivity": m["rule_pooled_36d_sensitivity"]}
    for h in SECONDARIES:
        r = R[h]
        ok = hb[h] is not None and hb[h] < 0.05
        v = "supports" if (r["pass"] and ok) else "contradicts" if r["fail"] else "inconclusive"
        out[h] = {"verdict": v, "pass": r["pass"], "fail": r["fail"], "decisive_p": r["decisive_p"], "decisive_p_analytic": r["decisive_p_analytic"],
                  "block_holm": hb[h], "block_holm_analytic": hba[h]}
    env = os.environ.get("STOPTAPE_LEDGER_ROOT")
    root = Path(env) if env else None
    from ai_trader.research.ledger import family_of, n_trials

    fam = family_of(FAMILY, root=root)
    nt = {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}
    for h, o in out.items():
        o["ledger_family"] = fam
        o["sidak"] = {"family": C.sidak(o["decisive_p"], nt[fam]), "program": C.sidak(o["decisive_p"], nt["PROGRAM"]),
                      "family_analytic": C.sidak(o["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(o["decisive_p_analytic"], nt["PROGRAM"])}
    return {"ids": out, "n_trials": nt, "ledger_root": str(root) if root else "working tree", "holm": hb, "holm_analytic": hba}


def _slim(h: str, r: dict) -> dict:
    """The per-id metrics written to the result row (the full results stay in data/research/stoptape/res_*.json)."""
    if h in ("AUD-STOPB-MID", "AUD-STOPB-IL"):
        keep = ("n", "days", "point", "lo5", "hi95", "boot_sd", "p_gt", "p_lt", "p_gt_analytic", "p_lt_analytic", "woodruff", "desc",
                "drop_worst_day", "components_p99", "share_px_q_nan")
        parts = {p: {k: r["parts"][p].get(k) for k in keep} for p in C.PARTS}
        mark = {p: {"cross": r["mark"][p]["cross"], "coins": r["mark"][p]["coins"],
                    "lower": {k: r["mark"][p]["lower"].get(k) for k in ("n", "point", "lo5", "hi95")},
                    "upper": {k: r["mark"][p]["upper"].get(k) for k in ("n", "point", "lo5", "hi95")}} for p in C.PARTS}
        return {"parts": parts, "mark_bracket": mark, "pooled_36d": {k: r["pooled_36d"].get(k) for k in ("n", "point", "lo5", "hi95")},
                "rule": r["rule"], "rule_analytic": r["rule_analytic"], "rule_pooled_36d_sensitivity": r["rule_pooled_36d_sensitivity"],
                "by_k_p99": {k: v.get("p99") for k, v in r["by_k"].items()}}
    if h == "MEC-3SCAL":
        return {"cells": r["cells"], "pooled": r["pooled"], "by_k": r["by_k"]}
    if h == "AUD-STOPB-TRADFI":
        return {"tiers": {t: {p: {k: v[p].get(k) for k in ("n", "symbols", "point", "lo5", "hi95", "p_gt", "p_lt", "p_gt_analytic", "p_lt_analytic")}
                              for p in C.PARTS} for t, v in r["tiers"].items()},
                "tier_verdicts": r["tier_verdicts"], "decisive_holm_within": r["decisive_holm_within"],
                "by_session_p99": {s: {t: x.get("p99") for t, x in v.items()} for s, v in r["by_session"].items()},
                "off_hours_by_stype_p99": {k: v.get("p99") for k, v in r["off_hours_by_stype"].items()}}
    return {"tiers": r["tiers"], **{k: r[k] for k in ("tier_verdicts", "decisive_holm_within") if k in r}}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family": FAMILY,
              "segment_note": SEG_NOTE, "run": True}
    for h, o in V["ids"].items():
        r = C.load(FILES[h])
        m = common | {"ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("pass", "fail", "parts", "parts_analytic")},
                      "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o.get("block_holm"),
                      "block_holm_analytic": o.get("block_holm_analytic"), "sidak": o["sidak"], "results": _slim(h, r)}
        note = f"STOPTAPE {h}: {o['verdict']}"
        if h == "AUD-STOPB-MID":
            rule = o["rule"]
            note += f"; pre-fixed budget rule -> {'above the grid (> 60 bp)' if rule['above_grid'] else str(rule['budget']) + ' bp'}"
        C.record(h, "clean_holdout", o["verdict"], m, note=note, data=f"data/research/stoptape/{FILES[h]}")
    pr = C.load("premise.json")
    C.record("D-STOPTAPE-0", "pooled", "inconclusive",
             common | {"descriptive": True, "all_pass": pr["all_pass"], "comparators_ok": pr["comparators"]["config_ok"] and pr["comparators"]["max_loss_ok"],
                       "costaud_3s_reproduced": pr["costaud_3s"]["pass"], "ws10_reproduced": pr["ws10_liquid"]["pass"],
                       "event_set_equal": pr["event_set"]["pass"], "trigger_timing_ok": pr["trigger_timing"]["pass"], "sanity_ok": pr["sanity"]["pass"],
                       "exclusions": pr["counts"]["exclusions"]},
             note="STOPTAPE reproductions, comparators, counts and metric sanity (descriptive placeholder verdict)",
             data="data/research/stoptape/premise.json")


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
