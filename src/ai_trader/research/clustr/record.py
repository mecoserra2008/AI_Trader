"""CLUSTR result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clustr.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clustr.record crypto <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clustr.record fut <registration commit> <premise commit>

premise: the descriptive row D-CLUS-P (verdict inconclusive as a placeholder). crypto / fut: OSA-CLUS-SECT / OSA-FUTCLUS-CAP
(llm_in_sample = the two IS eras by the intersection rule; clean_holdout = HO), Sidak at the ledger n_trials of the family and
PROGRAM (origin's ledger files) and the programme Holm over the decisive p of the ids recorded so far.
"""

from __future__ import annotations

import sys

from ai_trader.research.clustr import common as C


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of(C.REG_FAMILY, root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    pr = C.load("premise.json")
    a, b, c, f = (C.load(f"premise_{k}.json") for k in "abcf")
    a_eras = {e: {k: v for k, v in x.items() if k != "rows"} for e, x in a["eras"].items()}
    c_s = {k: ({e: ({kk: vv for kk, vv in x.items() if kk != "z"} if isinstance(x, dict) else x) for e, x in v.items()} if isinstance(v, dict) and "E2" in v else v)
           for k, v in c.items() if k not in ("checks",)}
    f_s = {k: {e: ({kk: vv for kk, vv in x.items() if kk != "z"} if isinstance(x, dict) else x) for e, x in v.items()} for k, v in f["sims"].items()}
    C.record("D-CLUS-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "result": "descriptive", "family": C.REG_FAMILY,
              "all_pass": pr["all_pass"], "n_checks": pr["n_checks"], "checks": pr["checks"], "rb1": b["rep_sect_bn"], "units": a["units"],
              "crypto_eras": a_eras, "ps1d_crypto": c_s, "fut_quarters": f["quarters"], "fut_mean_within_pairs": f["mean_within_pairs"],
              "fut_median_ari_class": f["median_ari_class"], "fut_median_year_to_year_ari": f["median_year_to_year_ari"], "fut_k_sm": f["k_sm"],
              "fut_k_gap": f["k_gap"], "ps1d_fut": f_s, "mult": pr["mult"], "power": pr["power"]},
             note="CLUSTR premise outputs: REP-SECT-BN's Delta rebuilt exactly from REDATA's frozen code; crypto and futures counts; the budget-matched-cut amendment (average linkage at the ideation's fixed k gives one giant cluster plus singletons: 2.1-4.6x the labels' within pairs in crypto, about 3x the classes' in futures); PS-1(d) null / planted / drift worlds; calibrated multipliers; IP-1 powers (descriptive placeholder verdict)",
             data="data/research/clustr/premise.json", registry=reg)


def _holm() -> dict:
    """Programme Holm per segment over the two tested ids (decisive p as computed by run.py)."""
    rc, rf = C.load("res_crypto.json"), C.load("res_fut.json")
    return {"llm_in_sample": C.holm({"OSA-CLUS-SECT": rc["llm_in_sample"]["decisive_p"], "OSA-FUTCLUS-CAP": rf["llm_in_sample"]["decisive_p"]}),
            "clean_holdout": C.holm({"OSA-CLUS-SECT": rc["clean_holdout"]["decisive_p"], "OSA-FUTCLUS-CAP": rf["clean_holdout"]["decisive_p"]})}


def _rows(hid: str, res: dict, reg_commit: str, premise_commit: str, eras: tuple, is_keys: tuple, extra: dict, note_is: str, note_ho: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": C.REG_FAMILY,
              "prior": C.PRIOR[hid], "power": pr["power"][hid], "mult": pr["mult"][hid]}
    li, ho = res["llm_in_sample"], res["clean_holdout"]
    sid_is = {k: C.sidak(li["decisive_p"], v) for k, v in nt.items()}
    sid_ho = {k: C.sidak(ho["decisive_p"], v) for k, v in nt.items()}
    hm = _holm() if C.exists("res_crypto.json") and C.exists("res_fut.json") else {"llm_in_sample": {}, "clean_holdout": {}}
    segs = {e: {k: v for k, v in res["segments"][e].items()} for e in eras}
    C.record(hid, "llm_in_sample", li["verdict"],
             common | {"eras": {e: segs[e] for e in eras if e != "HO"}, "arms": {e: res["arms"][e] for e in eras if e != "HO"},
                       "deltas": {e: res["deltas"].get(e) for e in eras if e != "HO"}, "decisive_p": li["decisive_p"], "sidak": sid_is, "holm_programme": hm["llm_in_sample"].get(hid),
                       "tier3a": False, **extra},
             note=note_is, data=f"data/research/clustr/res_{'crypto' if hid == 'OSA-CLUS-SECT' else 'fut'}.json", registry=reg)
    C.record(hid, "clean_holdout", ho["verdict"],
             common | {"era": segs["HO"], "arms": res["arms"]["HO"], "deltas": res["deltas"].get("HO"), "decisive_p": ho["decisive_p"], "sidak": sid_ho, "holm_programme": hm["clean_holdout"].get(hid),
                       "tier3a": False},
             note=note_ho, data=f"data/research/clustr/res_{'crypto' if hid == 'OSA-CLUS-SECT' else 'fut'}.json", registry=reg)


def crypto(reg_commit: str, premise_commit: str, note_is: str, note_ho: str) -> None:
    res = C.load("res_crypto.json")
    _rows("OSA-CLUS-SECT", res, reg_commit, premise_commit, tuple(C.CLUS_ERAS), C.CLUS_IS, {"E1_reported": res["llm_in_sample"]["E1_reported"]},
          note_is, note_ho)


def fut(reg_commit: str, premise_commit: str, note_is: str, note_ho: str) -> None:
    res = C.load("res_fut.json")
    _rows("OSA-FUTCLUS-CAP", res, reg_commit, premise_commit, tuple(C.FUT_ERAS), C.FUT_IS,
          {"pca_share": {y["year"]: y.get("pca_share_pc1_3") for y in res["years"]}, "k_gap": [y.get("k_gap") for y in res["years"]]}, note_is, note_ho)


if __name__ == "__main__":
    cmd, reg_c, prem_c = sys.argv[1:4]
    if cmd == "premise":
        premise(reg_c, prem_c)
    elif cmd == "crypto":
        crypto(reg_c, prem_c, sys.argv[4], sys.argv[5])
    elif cmd == "fut":
        fut(reg_c, prem_c, sys.argv[4], sys.argv[5])
