"""MARKSTOP verdicts and result rows (block MARKSTOP, research/hypotheses_pending/MARKSTOP.yaml).

Primary AUD-TRIG-NET, per geometry g in {4s4h, 1s1h, 2s1h} (conservative bracket, all 25 coins): decisive p_g = max over the
two parts of the day-cluster bootstrap p of mean Delta > 0; Holm over the three geometries. A part passes iff its p < 0.05
and the geometry's Holm-adjusted p < 0.05; fails iff its opposite-direction p < 0.05. Per geometry: two_seg. Overall:
supports iff all three geometries support; contradicts iff all three contradict; else inconclusive (geometry labels in
the metrics).
Secondaries (Holm over the decisive p of MEC-MARKLAG, REP-WICK-1M, MEC-RPI-TRIG, MEC-MARKTRADFI; MEC-MAE-MARK is gated and does
not run): a part passes iff its registered p < 0.05, the id's extra condition holds and the Holm-adjusted decisive p < 0.05;
fails iff its opposite-direction p < 0.05; a data-short part is inconclusive. two_seg per id.

    MARKSTOP_LEDGER_ROOT=<copy of origin> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.markstop.record verdicts|record <reg> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ai_trader.research.markstop import common as C

GEOMS = ("4s4h", "1s1h", "2s1h")
SECONDARIES = ("MEC-MARKLAG", "REP-WICK-1M", "MEC-RPI-TRIG", "MEC-MARKTRADFI")
FAMILY_LABEL = "DESKAUD"


def _seg(r: dict, extra: bool = True) -> dict:
    if not r or r.get("data_short") or r.get("p_reg") is None:
        return {"p": 1.0, "p_an": 1.0, "pass": False, "fail": False, "short": True}
    return {"p": r["p_reg"], "p_an": r.get("p_analytic") if r.get("p_analytic") is not None else 1.0,
            "pass": bool(r["p_reg"] < 0.05 and extra), "fail": bool(r.get("p_opp") is not None and r["p_opp"] < 0.05), "short": False}


def decide(R: dict) -> dict:
    # primary
    pg = {g: {p: _seg(R["trig"][g][p]) for p in ("A", "B")} for g in GEOMS}
    dec_g = {g: max(v["p"] for v in d.values()) for g, d in pg.items()}
    an_g = {g: max(v["p_an"] for v in d.values()) for g, d in pg.items()}
    hg = C.holm(dec_g)
    gv = {}
    for g in GEOMS:
        ok = hg[g] is not None and hg[g] < 0.05
        a, b = pg[g]["A"], pg[g]["B"]
        va, vb, ov = C.two_seg(a["pass"] and ok, a["fail"], b["pass"] and ok, b["fail"])
        gv[g] = {"A": va, "B": vb, "overall": ov}
    ovs = [gv[g]["overall"] for g in GEOMS]
    prim = "supports" if all(v == "supports" for v in ovs) else "contradicts" if all(v == "contradicts" for v in ovs) else "inconclusive"
    # secondaries
    w = R["wick"]["crypto"]
    sp = {"MEC-MARKLAG": {p: _seg(R["lag"][p]) for p in ("A", "B")},
          "REP-WICK-1M": {p: _seg(w[p], extra=bool(not w[p].get("data_short") and w[p]["p_last_only"] >= 0.60)) for p in ("A", "B")},
          "MEC-RPI-TRIG": {p: _seg(R["rpi"][p]) for p in ("A", "B")},
          "MEC-MARKTRADFI": {p: _seg(R["tf"][p]) for p in ("A", "B")}}
    dec_s = {h: max(v["p"] for v in d.values()) for h, d in sp.items()}
    an_s = {h: max(v["p_an"] for v in d.values()) for h, d in sp.items()}
    hs = C.holm(dec_s)
    sv = {}
    for h in SECONDARIES:
        ok = hs[h] is not None and hs[h] < 0.05
        a, b = sp[h]["A"], sp[h]["B"]
        va, vb, ov = C.two_seg(a["pass"] and ok, a["fail"], b["pass"] and ok, b["fail"])
        sv[h] = {"A": va, "B": vb, "overall": ov}
    return {"primary": {"segments": pg, "decisive": dec_g, "analytic": an_g, "holm": hg, "geom_verdicts": gv, "overall": prim},
            "secondary": {"segments": sp, "decisive": dec_s, "analytic": an_s, "holm": hs, "verdicts": sv}}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide(C.load("results.json"))
    env = os.environ.get("MARKSTOP_LEDGER_ROOT")
    root = Path(env) if env else None
    fam = family_of(FAMILY_LABEL, root=root)
    nf, n_p = n_trials(fam, root=root), n_trials("PROGRAM", root=root)
    D["n_trials"] = {fam: nf, "PROGRAM": n_p}
    pr_dec = min(D["primary"]["decisive"].values())
    D["primary"]["sidak"] = {g: {"family": C.sidak(p, nf), "program": C.sidak(p, n_p),
                                 "analytic_family": C.sidak(D["primary"]["analytic"][g], nf), "analytic_program": C.sidak(D["primary"]["analytic"][g], n_p)}
                             for g, p in D["primary"]["decisive"].items()}
    D["primary"]["min_decisive"] = pr_dec
    D["secondary"]["sidak"] = {h: {"family": C.sidak(p, nf), "program": C.sidak(p, n_p),
                                   "analytic_family": C.sidak(D["secondary"]["analytic"][h], nf), "analytic_program": C.sidak(D["secondary"]["analytic"][h], n_p)}
                               for h, p in D["secondary"]["decisive"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    R = C.load("results.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("comparator", "repro", "proxy", "counts", "pilot", "sanity")}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family": FAMILY_LABEL,
              "split": "Part A = November (entries / events before 2026-12-01), Part B = December; clean-only internal split"}
    rows = [C.record("D-MARKSTOP-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "counts": {"trig_positions_total": pr["counts"]["counts"]["trig_positions_total"], "mae": pr["counts"]["counts"]["mae"],
                                 "rpi": {k: pr["counts"]["counts"]["rpi"][k] for k in ("events", "found", "rpi_total", "by_ctype_part")}}},
                     note="MARKSTOP step 0: comparator, reproductions (H-MEC-WICK, H-MEC-MARK exact), proxies, counts, pilots, sanity (descriptive)")]
    P = V["primary"]
    m = {**common, "geom_verdicts": P["geom_verdicts"], "decisive_p": P["decisive"], "holm_p": P["holm"], "analytic_p": P["analytic"],
         "sidak": P["sidak"], "parts": {g: {p: {k: R["trig"][g][p].get(k) for k in ("n", "days", "mean", "lo5", "hi95", "p_reg", "p_opp", "se_cr1",
                                                                                   "p_analytic", "p_reg_block3", "positions_valid", "stopped_any",
                                                                                   "stopped_ok", "share_stopped", "per_position_mean_c",
                                                                                   "tost_immaterial_c", "lenient", "decomp", "by_class", "excluded")}
                                             for p in ("A", "B")} for g in GEOMS},
         "statistic": "mean Delta = R(mark trigger, conservative fill) - R(last trigger) per stopped position, stop units"}
    rows.append(C.record("AUD-TRIG-NET", "clean_holdout", P["overall"], m,
                         note=f"MARKSTOP AUD-TRIG-NET: {P['overall']} (" + ", ".join(f"{g} {P['geom_verdicts'][g]['overall']}" for g in GEOMS) + ")"))
    S = V["secondary"]
    src = {"MEC-MARKLAG": R["lag"], "REP-WICK-1M": R["wick"], "MEC-RPI-TRIG": R["rpi"], "MEC-MARKTRADFI": R["tf"]}
    for h in SECONDARIES:
        v = S["verdicts"][h]
        mm = {**common, "part_verdicts": {"A": v["A"], "B": v["B"]}, "decisive_p": S["decisive"][h], "holm_p": S["holm"][h],
              "holm_set": S["holm"], "analytic_p": S["analytic"][h], "sidak": S["sidak"][h], "results": src[h]}
        rows.append(C.record(h, "clean_holdout", v["overall"], mm, note=f"MARKSTOP {h}: {v['overall']} (Part A {v['A']}, Part B {v['B']})"))
    mae = pr["counts"]["counts"]["mae"]
    rows.append(C.record("MEC-MAE-MARK", "clean_holdout", "inconclusive",
                         {**common, "run": False, "gated": True, "gate": "eligible winners per part >= 20",
                          "eligible_by_part": mae["eligible_by_part"], "trades": mae["trades"], "winners": mae["winners"]},
                         note=f"MARKSTOP MEC-MAE-MARK: not run (gate: {mae['eligible_by_part']['A']} / {mae['eligible_by_part']['B']} eligible winners per part, fewer than 20; registered as gated)"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1)[:6000])
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
