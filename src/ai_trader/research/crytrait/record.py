"""CRYTRAIT verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.crytrait.record verdicts|record <registration commit> <premise commit>

Per segment: TRT-WKND-COIN is the primary (its own rule, raw decisive p). TRT-VR-COIN supports in a segment only if it passes
its own rule and its Holm-adjusted decisive p (Holm over the block's two ids in that segment) is below 0.10; it contradicts if
its own contradiction condition holds. Holm on the analytic companions and Sidak at ledger n_trials (each id's ledger family
and PROGRAM, from origin's ledger files) are reported. Each id writes one row per segment (llm_in_sample, clean_holdout);
the claim is supported only if both segment rows support (docs/RESEARCH_PROTOCOL.md section 1). D-CRYTRAIT-0 writes one
pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.crytrait import common as C

FILES = {"TRT-WKND-COIN": "res_wknd.json", "TRT-VR-COIN": "res_vr.json"}


def _load_all() -> dict:
    return {h: C.load(f) for h, f in FILES.items()}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = _load_all()
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    out = {h: {"segments": {}} for h in R}
    for seg in C.SEGMENTS:
        P = {h: R[h]["segments"][seg]["primary"] for h in R}
        hs = C.holm({h: P[h].get("decisive_p") for h in R})
        hsa = C.holm({h: P[h].get("decisive_p_analytic") for h in R})
        for h, p in P.items():
            if h == C.PRIMARY:
                v = p.get("verdict", "inconclusive")
            else:
                v = "supports" if (p.get("pass_") and hs.get(h) is not None and hs[h] < C.LEVEL[h]) else "contradicts" if p.get("contra") else "inconclusive"
            out[h]["segments"][seg] = {
                "verdict": v, "own_rule": p.get("verdict"), "pass": p.get("pass_"), "contra": p.get("contra"), "rho": p.get("rho"), "n": p.get("n"),
                "decisive_p": p.get("decisive_p"), "decisive_p_analytic": p.get("decisive_p_analytic"), "p_perm": p.get("p_perm"),
                "block_holm": hs.get(h), "block_holm_analytic": hsa.get(h), "ledger_family": fam[h],
                "sidak": {"family": C.sidak(p.get("decisive_p"), nt[fam[h]]), "program": C.sidak(p.get("decisive_p"), nt["PROGRAM"]),
                          "family_analytic": C.sidak(p.get("decisive_p_analytic"), nt[fam[h]]), "program_analytic": C.sidak(p.get("decisive_p_analytic"), nt["PROGRAM"])}}
    for h in R:
        segv = [out[h]["segments"][s]["verdict"] for s in C.SEGMENTS]
        out[h]["claim"] = "supports" if all(v == "supports" for v in segv) else "contradicts" if "contradicts" in segv else "inconclusive"
    return {"ids": out, "n_trials": nt}


def _slim(t: dict) -> dict:
    return {k: t.get(k) for k in ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "verdict", "pass_", "contra",
                                  "decisive_p", "decisive_p_analytic", "note") if k in t}


def _arms(a: dict) -> dict:
    return {k: (_slim(v) | ({"symbols": len(v["symbols"])} if "symbols" in v else {}) if isinstance(v, dict) and "rho" in v else v) for k, v in a.items()}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True}
    for h in C.IDS:
        for seg in C.SEGMENTS:
            o = V["ids"][h]["segments"][seg]
            s = R[h]["segments"][seg]
            p = s["primary"]
            m = common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "claim_verdict_both_segments": V["ids"][h]["claim"],
                          "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra")}, "decisive_p": o["decisive_p"],
                          "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"], "block_holm_analytic": o["block_holm_analytic"],
                          "sidak": o["sidak"], "halves": s["halves"], "floors": s["floors"], "primary": _slim(p), "arms": _arms(s["arms"])}
            if h == "TRT-WKND-COIN":
                m["primary_statistic"] = R[h]["primary_col"]
            lb = (p.get("boot") or {}).get("p10")
            note = (f"CRYTRAIT {h} {seg}: {o['verdict']}; partial Spearman of the half-1 / half-2 residuals {p.get('rho') if p.get('rho') is None else round(p['rho'], 4)} "
                    f"(n {p.get('n')}, coin-bootstrap p10 {None if lb is None else round(lb, 4)}, decisive p {o['decisive_p']}, perm p {p.get('p_perm')})")
            C.record(h, seg, o["verdict"], m, note=note, data=f"data/research/crytrait/{FILES[h]}", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    d, e, f = parts["d"], parts["e"], parts["f"]
    C.record("D-CRYTRAIT-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "h_w1": parts["a"]["h_w1"], "sigbias": parts["b"]["sigbias"], "allperp_pit": parts["c"]["rebuilt"],
                       "types": d["types"], "counts": d["counts"], "floors": d["floors"], "wknd_primary": e["wknd_primary"], "ho_sd_ratio_t4": e["ho_sd_ratio_t4"],
                       "power": f["power"], "later_power": f["later_power"], "ip1": f["ip1_later_read_needed"]},
             note="CRYTRAIT premise outputs: RB-1 reproductions (H-W1 holdout, TRT-SIGBIAS, D-ALLPERP-PIT counts), panel QA and counts, floors from counts, synthetic metric checks, power (descriptive placeholder verdict)",
             data="data/research/crytrait/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
