"""TFSESSX verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfsessx.record verdicts|record <registration commit> <premise commit>

Two-segment ids (REP-TFSESS-ES, REP-TFOPEN-ETF, REP-TF4H-ES, MEC-TFOPEN-SPAN): per segment the id's own rule gives pass /
fail; llm_in_sample supports iff IS passes, contradicts iff IS fails; clean_holdout supports iff IS supports and HO passes,
contradicts iff HO fails; overall supports iff both support, contradicts iff either contradicts (tfrisk.stats.two_part).
MEC-TFOPEN-SPAN: a segment passes iff both arms (futures, IVV / QQQ) pass, fails iff either arm fails.
OSA-TFSESS-XFER: one clean_holdout row (perp holdout), supports iff it passes, contradicts iff it fails.
Multiple testing: REP-TFSESS-ES (primary) at its raw decisive p; the secondaries REP-TFOPEN-ETF, REP-TF4H-ES and
OSA-TFSESS-XFER keep a supports verdict only if their Holm-adjusted decisive p (over the three) is below 0.05 (else
inconclusive unless they contradict); MEC-TFOPEN-SPAN (post hoc) on its raw p. Decisive p = the larger segment bootstrap p
(for the span id, the largest of its four arm-segment p); the analytic companion is reported beside it. Harsh readings:
Holm over all five ids and Sidak at ledger n_trials (FORECAST for the DESKAUD label, and PROGRAM; origin's ledger files).
"""

from __future__ import annotations

import sys

from . import common as C
from . import stats as ST

FILES = {"REP-TFSESS-ES": "res_tfsess.json", "REP-TF4H-ES": "res_tf4h.json", "REP-TFOPEN-ETF": "res_tfopen.json",
         "OSA-TFSESS-XFER": "res_xfer.json", "MEC-TFOPEN-SPAN": "res_span.json"}


def _seg_rule(h: str, R: dict, seg: str) -> dict:
    s = R["segments"][seg] if "segments" in R else None
    if h == "REP-TFSESS-ES":
        x = s["cash_pooled"]
        return {"pass": x["pass"], "fail": x["fail"], "p": x["p"], "p_an": x["p_an"], "stat": x["ratio"], "lb95": x["ratio_lb95"], "ub95": x["ratio_ub95"]}
    if h == "REP-TF4H-ES":
        x = s["cash2h"]
        return {"pass": x["pass"], "fail": x["fail"], "p": x["p"], "p_an": x["p_an"], "stat": x["ratio"], "lb95": x["ratio_lb95"], "ub95": x["ratio_ub95"]}
    if h == "REP-TFOPEN-ETF":
        x = s["primary"]
        return {"pass": x["pass"], "fail": x["fail"], "p": x["p"], "p_an": x["p_an"], "stat": x["G"], "lb95": x["G_lb95"], "ub95": x["G_ub95"],
                "G_symbol": x["G_symbol"]}
    if h == "MEC-TFOPEN-SPAN":
        a, b = s["futures"], s["etf"]
        ps = [v for v in (a.get("p"), b.get("p")) if v is not None]
        pa = [v for v in (a.get("p_an"), b.get("p_an")) if v is not None]
        return {"pass": bool(a.get("pass") and b.get("pass")), "fail": bool(a.get("fail") or b.get("fail")), "p": max(ps) if ps else None,
                "p_an": max(pa) if pa else None, "stat": {"futures": a.get("ratio"), "etf": b.get("ratio")},
                "lb95": {"futures": a.get("lb95"), "etf": b.get("lb95")}, "ub95": {"futures": a.get("ub95"), "etf": b.get("ub95")}}
    raise KeyError(h)


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = {h: C.load(f) for h, f in FILES.items()}
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    own, dec, dec_an, seg = {}, {}, {}, {}
    for h in R:
        if h == "OSA-TFSESS-XFER":
            x = R[h]["primary"]
            own[h] = {"overall": "supports" if x["pass"] else "contradicts" if x["fail"] else "inconclusive"}
            dec[h], dec_an[h] = x["p"], x["p_an"]
            continue
        a, b = _seg_rule(h, R[h], "IS"), _seg_rule(h, R[h], "HO")
        va, vb, ov = ST.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
        own[h] = {"IS": va, "HO": vb, "overall": ov}
        seg[h] = {"IS": a, "HO": b}
        ps = [v for v in (a["p"], b["p"]) if v is not None]
        pa = [v for v in (a["p_an"], b["p_an"]) if v is not None]
        dec[h] = max(ps) if ps else None
        dec_an[h] = max(pa) if pa else None
    hs = C.holm({h: dec[h] for h in C.SECONDARIES})
    hsa = C.holm({h: dec_an[h] for h in C.SECONDARIES})
    ha = C.holm(dec)
    haa = C.holm(dec_an)
    out = {}
    for h in R:
        o = dict(own[h])
        if h in C.SECONDARIES and o["overall"] == "supports" and not (hs[h] is not None and hs[h] < 0.05):
            o["overall_after_holm"] = "inconclusive"
            if "HO" in o:
                o["HO_after_holm"] = "inconclusive"
        else:
            o["overall_after_holm"] = o["overall"]
            if "HO" in o:
                o["HO_after_holm"] = o["HO"]
        out[h] = {"verdict": o, "segments": seg.get(h), "decisive_p": dec[h], "decisive_p_analytic": dec_an[h], "block_holm": hs.get(h),
                  "block_holm_analytic": hsa.get(h), "holm_all": ha.get(h), "holm_all_analytic": haa.get(h), "ledger_family": fam[h],
                  "prior": C.PRIOR[h],
                  "sidak": {"family": C.sidak(dec[h], nt[fam[h]]), "program": C.sidak(dec[h], nt["PROGRAM"]),
                            "family_analytic": C.sidak(dec_an[h], nt[fam[h]]), "program_analytic": C.sidak(dec_an[h], nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _note(h: str, v: dict, seg: str | None) -> str:
    if h == "OSA-TFSESS-XFER":
        return f"TFSESSX {h}: {v['verdict']['overall_after_holm']} (perp holdout, futures IS factors)"
    s = v["segments"][seg]
    return (f"TFSESSX {h} {seg}: {v['verdict'][seg if seg == 'IS' else 'HO_after_holm']} (statistic {s['stat']}, lb95 {s['lb95']}, ub95 {s['ub95']}, "
            f"p {s['p']}, analytic {s['p_an']}); overall {v['verdict']['overall_after_holm']}")


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    pr = C.load("premise.json")
    R = {h: C.load(f) for h, f in FILES.items()}
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_split": "llm_in_sample bar opens < 2026-07-01 00:00 UTC; clean_holdout 2026-07-01 .. 2026-12-22 (ext 1h fetched 2026-12-22 18:32 UTC)"}
    for h, v in V["ids"].items():
        base = common | {"family": C.FAMILY[h], "ledger_family": v["ledger_family"], "prior": v["prior"], "verdict_rule": v["verdict"],
                         "decisive_p": v["decisive_p"], "decisive_p_analytic": v["decisive_p_analytic"], "block_holm": v["block_holm"],
                         "block_holm_analytic": v["block_holm_analytic"], "holm_all": v["holm_all"], "holm_all_analytic": v["holm_all_analytic"],
                         "sidak": v["sidak"], "power_premise": pr["power"].get(h)}
        if h == "OSA-TFSESS-XFER":
            x = R[h]
            m = base | {"primary": x["primary"], "fut_factors_IS": x["fut_factors_IS"], "arm_janrep_perp_factors": x["arm_janrep_perp_factors"],
                        "bars": x["bars"], "symbols": x["symbols"]}
            C.record(h, "clean_holdout", v["verdict"]["overall_after_holm"], m, note=_note(h, v, None), data=f"data/research/tfsessx/{FILES[h]}", registry=reg)
            continue
        for seg, sname in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
            verdict = v["verdict"]["IS"] if seg == "IS" else v["verdict"]["HO_after_holm"]
            m = base | {"segment_rule": v["segments"][seg], "arms": R[h]["segments"][seg]}
            C.record(h, sname, verdict, m, note=_note(h, v, seg), data=f"data/research/tfsessx/{FILES[h]}", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "abcde"}
    C.record("D-TFSESSX-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "reproductions": {"tfsess": parts["a"]["tfsess"], "tf4h": parts["a"]["tf4h"], "house_sigma": parts["a"]["house_sigma"]},
                       "ext1h_qa": {"futures": {s: {k: v for k, v in r.items() if k != "defect_bars"} for s, r in parts["b"]["futures"].items()},
                                    "etf": parts["b"]["etf"]},
                       "counts": {k: v for k, v in parts["c"].items() if k != "checks"}, "power": pr["power"]},
             note="TFSESSX premise outputs: RB-1 reproductions (AUD-SIG-TFSESS, AUD-SIG-TF4H, house sigma), D-EXT1H-QA, counts, PS-1(d) null simulations, power (descriptive placeholder verdict)",
             data="data/research/tfsessx/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
