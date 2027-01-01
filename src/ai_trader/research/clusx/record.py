"""CLUSX result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clusx.record <premise|unmap|alt|fut|venue> <registration> <premise commit>

premise / venue: descriptive rows (verdict inconclusive as a placeholder). unmap / alt / fut: llm_in_sample and clean_holdout
rows with Sidak at origin's ledger n_trials (family and PROGRAM) and the programme Holm over the tested ids' decisive p.
"""

from __future__ import annotations

import sys

from ai_trader.research.clusx import common as C

RES = {"MEC-CLUS-UNMAP": "res_unmap.json", "OSA-ALTBETA-CLAUSE": "res_alt.json", "MEC-FUTCLUS-BTC": "res_fut.json"}


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of(C.REG_FAMILY, root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def _holm(seg: str) -> dict:
    return C.holm({h: C.load(f)[seg]["decisive_p"] for h, f in RES.items() if C.exists(f)})


def premise(reg: str, prem: str) -> None:
    pr = C.load("premise.json")
    a, b, c, d, f = (C.load(f"premise_{k}.json") for k in "abcdf")
    strip_z = lambda sims: {k: {s: {kk: vv for kk, vv in x.items() if kk != "z"} for s, x in v.items()} for k, v in sims.items()}  # noqa: E731
    C.record("D-CLUSX-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.REG_FAMILY, "all_pass": pr["all_pass"],
              "checks": pr["checks"], "rb1": b["rb1"], "units": a["units"], "unmap_design": {s: {k: v for k, v in x.items() if k != "rows"} for s, x in a["unmap"].items()},
              "alt_design": {e: {k: v for k, v in x.items() if k not in ("m_alt", "target", "n")} for e, x in a["alt"].items()}, "btc_f_rows": a["btc_f_rows"],
              "ps1d_unmap": strip_z(c["sims"]), "ps1d_alt": strip_z(d["sims"]), "fut_chance": {k: f[k] for k in ("p0", "size_chance_25", "mean_size_chance", "x_needed")},
              "mult": pr["mult"], "power": pr["power"]},
             note="CLUSX premise: RB-1 (CLUSTR E3 D +0.170 and OSA-FUTCLUS-CAP F2 D +0.047 from frozen code; clusx.alt and cut_budget reproduce CLUSTR's sums / cuts), by1h / bn1h / futures design counts, PS-1(d) null / transient / persistent worlds and calibrated multipliers, the futures size-chance amendment (the donor-year chance is degenerate), IP-1 powers (descriptive placeholder verdict)",
             data="data/research/clusx/premise.json")


def tested(hid: str, reg: str, prem: str, note_is: str, note_ho: str) -> None:
    reg_ = C.origin_registry()
    fam, nt = _ledger()
    pr = C.load("premise.json")
    res = C.load(RES[hid])
    li, ho = res["llm_in_sample"], res["clean_holdout"]
    common = {"registered": reg, "premise_commit": prem, "ledger_family": fam, "n_trials": nt, "family": C.REG_FAMILY, "prior": C.PRIOR[hid],
              "power": pr["power"].get(hid), "mult": pr["mult"].get(hid)}
    hm_is, hm_ho = _holm("llm_in_sample"), _holm("clean_holdout")
    if hid == "MEC-FUTCLUS-BTC":
        m_is = {"X": res["X"], "n_origins": res["n_origins"], "p_size_chance": res["p_size_chance"], "size_chance": res["size_chance"], "X_ward": res["X_ward"],
                "rows": [{k: v for k, v in r.items() if k != "next_year"} for r in res["rows"]], "next_year_mean_eq_minus_rest": res["next_year_mean_eq_minus_rest"],
                "donor_p0": res["donor_p0"]}
        m_ho = {"holdout_2027_origin": res["holdout_2027_origin"]}
    else:
        segs = res["segments"]
        is_keys = ["IS"] if hid == "MEC-CLUS-UNMAP" else ["E1", "E2", "E3"]
        m_is = {"segments": {k: segs[k] for k in is_keys}, "arms": {k: res["arms"][k] for k in is_keys}}
        if hid == "MEC-CLUS-UNMAP":
            m_is["control"] = res["control"]["IS"]
        m_ho = {"segment": segs["HO"], "arms": res["arms"]["HO"]} | ({"control": res["control"]["HO"]} if hid == "MEC-CLUS-UNMAP" else {})
    C.record(hid, "llm_in_sample", li["verdict"], common | m_is | {"decisive_p": li["decisive_p"], "sidak": {k: C.sidak(li["decisive_p"], v) for k, v in nt.items()},
                                                              "holm_programme": hm_is.get(hid)}, note=note_is, data=f"data/research/clusx/{RES[hid]}", registry=reg_)
    C.record(hid, "clean_holdout", ho["verdict"], common | m_ho | {"decisive_p": ho["decisive_p"], "sidak": {k: C.sidak(ho["decisive_p"], v) for k, v in nt.items()},
                                                             "holm_programme": hm_ho.get(hid)}, note=note_ho, data=f"data/research/clusx/{RES[hid]}", registry=reg_)


def venue(reg: str, prem: str) -> None:
    v = C.load("res_venue.json")
    C.record("D-CLUS-VENUE", "pooled", "inconclusive", {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive",
                                                        "family": C.REG_FAMILY, "summary": v["summary"], "rows": v["rows"]},
             note="D-CLUS-VENUE: monthly adjusted Rand of by1h vs bn1h budget-matched clusters on the coins with both files (descriptive placeholder verdict)",
             data="data/research/clusx/res_venue.json")


if __name__ == "__main__":
    cmd, r, p = sys.argv[1:4]
    if cmd == "premise":
        premise(r, p)
    elif cmd == "venue":
        venue(r, p)
    else:
        tested({"unmap": "MEC-CLUS-UNMAP", "alt": "OSA-ALTBETA-CLAUSE", "fut": "MEC-FUTCLUS-BTC"}[cmd], r, p, sys.argv[4], sys.argv[5])
