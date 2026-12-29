"""OLDREAD verdicts, multiple testing, harsh readings, result rows.

    OLDREAD_LEDGER_ROOT=<copy of origin's research/ files> PYTHONIOENCODING=utf-8 \
        .venv/Scripts/python.exe -m ai_trader.research.oldread.record verdicts|record <registration commit> <premise commit>

Block verdict rule (registered): AUD-WKM is the primary (raw; arm Holm inside). OLD-VOL1-NW, REP-XS2-BN and OLD-VOL3-HL are
Holm-adjusted over their decisive p (the larger of the segments' p, after any arm Holm); a secondary supports only if it passes
its rule and its block-Holm-adjusted decisive p < 0.05. Two-segment ids by repl2b.common.two_seg; clean-only ids
(OLD-VOL1-NW, OLD-VOL3-HL) record one clean_holdout row: supports iff pass, contradicts iff fail.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ai_trader.research.oldread import common as C

FAMILY = {"AUD-WKM": "DESKAUD", "OLD-VOL1-NW": "calendar", "REP-XS2-BN": "xs_network", "OLD-VOL3-HL": "vol", "D-OLDREAD-0": "DESKAUD"}
SECONDARIES = ("OLD-VOL1-NW", "REP-XS2-BN", "OLD-VOL3-HL")
CLEAN_ONLY = ("OLD-VOL1-NW", "OLD-VOL3-HL")


def v_wkm(R: dict) -> dict:
    seg = {}
    for s in ("IS", "HO"):
        by, bn = R["bybit"][s], R["binance"][s]
        h = C.holm({"bybit": by["rule"]["p"], "binance": bn["rule"]["p"]})
        ha = C.holm({"bybit": by["rule"]["p_analytic"], "binance": bn["rule"]["p_analytic"]})
        passed = bool(by["rule"]["pass"] and (h.get("bybit") or 1) < 0.05 and (bn["stat"].get("B") or -1) > 0)
        seg[s] = {"pass": passed, "fail": bool(by["rule"]["fail"]), "p": h.get("bybit"), "p_analytic": ha.get("bybit"), "holm": h, "holm_analytic": ha,
                  "overstates_bybit": by["rule"].get("overstates"), "overstates_binance": bn["rule"].get("overstates")}
    return seg


def v_vol1(R: dict) -> dict:
    by, bn = R["bybit"]["rule"], R["binance"]["rule"]
    h = C.holm({"bybit": by["p"], "binance": bn["p"]})
    return {"HO": {"pass": bool(by["pass"] and (h.get("bybit") or 1) < 0.05), "fail": bool(by["fail"]), "p": h.get("bybit"), "p_analytic": h.get("bybit"),
                   "holm": h, "binance": {"pass_holm": bool(bn["pass"] and (h.get("binance") or 1) < 0.05), "fail": bn["fail"]}}}


def v_xs2(R: dict) -> dict:
    return {s: {"pass": R[s]["rule"]["pass"], "fail": R[s]["rule"]["fail"], "p": R[s]["rule"]["p"], "p_analytic": R[s]["rule"]["p_analytic"],
                "p_boot": R[s]["rule"]["p_boot"]} for s in ("IS", "HO")}


def v_vol3(R: dict) -> dict:
    r, a, b = R["rule"], R["part_A"], R["part_B"]
    halves = bool(a.get("half_life") is not None and a["half_life"] < 6 and b.get("half_life") is not None and b["half_life"] < 6)
    return {"HO": {"pass": bool(r["pass"] and halves), "fail": r["fail"], "p": r["p"], "p_analytic": r["p_analytic"], "halves_below_6": halves}}


def verdicts() -> dict:
    R = {k: C.load(f"res_{k}.json") for k in ("wkm", "vol1", "xs2", "vol3")}
    V = {"AUD-WKM": v_wkm(R["wkm"]), "OLD-VOL1-NW": v_vol1(R["vol1"]), "REP-XS2-BN": v_xs2(R["xs2"]), "OLD-VOL3-HL": v_vol3(R["vol3"])}
    dec = {h: max((V[h][s]["p"] if V[h][s]["p"] is not None else 1.0) for s in V[h]) for h in SECONDARIES}
    dec_an = {h: max((V[h][s]["p_analytic"] if V[h][s]["p_analytic"] is not None else 1.0) for s in V[h]) for h in SECONDARIES}
    hb, hba = C.holm(dec), C.holm(dec_an)
    out = {}
    for h, seg in V.items():
        prim = h == "AUD-WKM"
        ok = prim or (hb[h] is not None and hb[h] < 0.05)
        if h in CLEAN_ONLY:
            s = seg["HO"]
            v = "supports" if (s["pass"] and ok) else "contradicts" if s["fail"] else "inconclusive"
            o = {"HO": v, "overall": v}
        else:
            vi, vh, vo = C.two_seg(seg["IS"]["pass"] and ok, seg["IS"]["fail"], seg["HO"]["pass"] and ok, seg["HO"]["fail"])
            o = {"IS": vi, "HO": vh, "overall": vo}
        o.update({"seg": seg, "decisive_p": max((seg[s]["p"] or 1) for s in seg), "decisive_p_analytic": max((seg[s]["p_analytic"] or 1) for s in seg),
                  "block_holm": None if prim else hb[h], "block_holm_analytic": None if prim else hba[h]})
        out[h] = o
    env = os.environ.get("OLDREAD_LEDGER_ROOT")
    root = Path(env) if env else None
    from ai_trader.research.ledger import family_of, n_trials

    n_p = n_trials("PROGRAM", root=root)
    nt = {"PROGRAM": n_p}
    for h, o in out.items():
        fam = family_of(FAMILY[h], root=root)
        nt[fam] = n_trials(fam, root=root)
        o["ledger_family"] = fam
        o["sidak"] = {"family": C.sidak(o["decisive_p"], nt[fam]), "program": C.sidak(o["decisive_p"], n_p),
                      "family_analytic": C.sidak(o["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(o["decisive_p_analytic"], n_p)}
    return {"ids": out, "n_trials": nt, "ledger_root": str(root) if root else "working tree"}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = {k: C.load(f"res_{k}.json") for k in ("wkm", "vol1", "xs2", "vol3")}
    key = {"AUD-WKM": "wkm", "OLD-VOL1-NW": "vol1", "REP-XS2-BN": "xs2", "OLD-VOL3-HL": "vol3"}
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"]}
    for h, o in V["ids"].items():
        r = R[key[h]]
        segs = ("HO",) if h in CLEAN_ONLY else ("IS", "HO")
        for s in segs:
            if h == "AUD-WKM":
                arms = {a: r[a][s] for a in ("bybit", "binance")}
            elif h == "REP-XS2-BN":
                arms = r[s] | {"symbols": r["symbols"]}
            else:
                arms = r
            m = common | {"family": FAMILY[h], "ledger_family": o["ledger_family"], "seg_rule": o["seg"][s], "arms": arms, "decisive_p": o["decisive_p"],
                          "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"], "block_holm_analytic": o["block_holm_analytic"],
                          "sidak": o["sidak"], "overall": o["overall"]}
            if h in CLEAN_ONLY:
                m["segment_note"] = "clean-only window with an internal Part A / Part B split (not an LLM-cutoff holdout of an IS result)"
            C.record(h, C.SEG_NAMES[s], o[s], m, note=f"OLDREAD {h} {s}: {o[s]} (overall {o['overall']})", data=f"data/research/oldread/res_{key[h]}.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("repro", "pit")}
    C.record("D-OLDREAD-0", "pooled", "inconclusive",
             common | {"family": "DESKAUD", "repro_checks": pr["repro"]["checks"], "repro_all_pass": pr["repro"]["all_pass"], "pit_sizes": pr["pit"]["sizes"],
                       "pit_all_pass": pr["pit"]["all_pass"], "descriptive": True},
             note="OLDREAD reproductions and PIT checks (descriptive placeholder verdict)", data="data/research/oldread/premise_*.json")


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        V = verdicts()
        C.save("verdicts.json", V)
        for h, o in V["ids"].items():
            C.log(h, o.get("IS"), o["HO"], o["overall"], "dec p", o["decisive_p"], "an", o["decisive_p_analytic"], "holm", o["block_holm"])
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
