"""DESKNUM result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.record results <registration commit> <premise commit>

premise: descriptive rows D-DESKNUM-P and D-XSREL-FIELD (verdict inconclusive as a placeholder).
results: AUD-XSREL-4H and AUD-FPRED-SNAP (clean_holdout; Part A / Part B internal split), with Sidak at ledger n_trials of
FORECAST and PROGRAM and the programme Holm as harsh readings (no p-value rule is registered for either id: the decisive
p is the one-sided bootstrap share described in the block). The later read AUD-XSREL-4H-L writes nothing today.
"""

from __future__ import annotations

import sys

from . import common as C


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of("DESKAUD", root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    P = {k: C.load(f"premise_{k}.json") for k in "abcdef"}
    pr = C.load("premise.json")
    b = P["b"]
    C.record("D-DESKNUM-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "DESKAUD", "all_pass": pr["all_pass"],
              "checks": pr["checks"], "extract": {k: v for k, v in P["a"].items() if k != "checks"},
              "funding_field": {k: v for k, v in P["c"].items() if k != "checks"}, "rb1_audit3": P["d"]["parts"],
              "band_null": {k: v for k, v in P["e"].items() if k not in ("checks", "weeks")},
              "funding_null": {k: v for k, v in P["f"].items() if k != "checks"}},
             note=("DESKNUM premise outputs: 826 desk slots (797 before the 12-30 cut, 22 snapshot days; the ideation's Part A had 3, so the "
                   "parts are the two 11-day halves), printed band = journal band on all rows, RB-1 AUDIT3 24h relative miss 0.297 / 0.240 "
                   "rebuilt exactly on its windows, band null (design effect about 30) power 0.00 for the both-parts rule on 11 days per "
                   "part -> IP-1 later read AUD-XSREL-4H-L; funding field and null (descriptive placeholder verdict)"),
             data="data/research/desknum/premise.json", registry=reg)
    C.record("D-XSREL-FIELD", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "DESKAUD",
              "registered_parts": b["registered_parts"], "ideation_parts": b["ideation_parts"], "band_coins": b["band_coins"],
              "printed_equals_journal": b["printed_equals_journal"], "age_consistent": b["age_consistent"],
              "W0_minus_S_hours_fresh": b["W0_minus_S_hours_fresh"], "band_width_bp": b["band_width_bp"], "overlap": b["overlap"],
              "aci_rule": b["aci_rule"], "rows_scorable_fresh": b["rows_scorable_fresh"], "deff_null": P["e"]["deff_calibrated"],
              "rb1_audit3": P["d"]["parts"]},
             note=("D-XSREL-FIELD: rel_4h_aci80_bp is xs v3's (not v4's) 4h ACI 80 % band, printed for 18-21 coins (the v3 universe-L tokens "
                   "in the desk universe) in every slot with a v3 line; slots per part 289 / 508, fresh band rows 4,514 / 5,185, stale "
                   "(> 120 min) 130 / 1,606; printed = journal on 11,435 / 11,435 rows; the slot's hour equals the line's forecast hour "
                   "on 93 % of fresh rows; consecutive 4h windows overlap (about 1.9 rows per distinct window, up to 8 rows share a "
                   "realised hour); null design effect about 30; RB-1 AUDIT3 0.297 / 0.240 exact (descriptive placeholder verdict)"),
             data="data/research/desknum/premise_b.json", registry=reg)


def _p_band(r: dict) -> float | None:
    """One-sided analytic p of 'miss outside [0.15, 0.25]' (TOST-style, CR1 day-cluster SE): max of the two one-sided p."""
    if r.get("m") is None or not r.get("se_cluster"):
        return None
    se = r["se_cluster"]
    return max(C.norm_sf((r["m"] - C.BAND[0]) / se), C.norm_sf((C.BAND[1] - r["m"]) / se))


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD",
              "snapshot_cut": C.iso(C.SNAP_CUT), "segment_note": "clean_holdout only (post-cutoff, one regime); Part A / Part B internal split"}
    B = C.load("res_band.json")
    F = C.load("res_fund.json")
    pe, pf = C.load("premise_e.json"), C.load("premise_f.json")
    pb = max(_p_band(B["primary"][p]) or 1.0 for p in "AB")
    pdf = F.get("decisive_p", 1.0)
    hol = C.holm({"AUD-XSREL-4H": pb, "AUD-FPRED-SNAP": pdf})
    bp, ba = B["primary"], B["arms"]
    C.record("AUD-XSREL-4H", "clean_holdout", B["verdict"],
             common | {"parts": bp, "part_labels": B["part_labels"], "decisive_p_tost_analytic": pb,
                       "sidak": {"family": C.sidak(pb, nt[fam]), "program": C.sidak(pb, nt["PROGRAM"])}, "programme_holm": hol.get("AUD-XSREL-4H"),
                       "arms": ba, "power_premise": {"both_parts_at_0.20": pe["power_at_0.20"], "both_parts_at_0.18": pe["power_at_0.18"],
                                                     "false_contradict_calibrated": pe["false_contradict_calibrated"]},
                       "seen_comparator": "SIGAUD (2026-12-29) rel 4h ACI80 miss on each line's own window 0.167 / 0.177 (A) and 0.188 (B)",
                       "prior": C.PRIOR["AUD-XSREL-4H"]},
             note=(f"DESKNUM AUD-XSREL-4H: {B['verdict']} (A {B['part_labels']['A']}, B {B['part_labels']['B']}); printed xs v3 relative 4h ACI80 band, "
                   f"miss A {bp['A']['m']:.3f} [{bp['A']['lb90']:.3f}, {bp['A']['ub90']:.3f}] ({bp['A']['n']} rows, {bp['A']['days']} days), "
                   f"B {bp['B']['m']:.3f} [{bp['B']['lb90']:.3f}, {bp['B']['ub90']:.3f}] ({bp['B']['n']}, {bp['B']['days']}); premise power 0.00 "
                   "(design effect about 30, 11 days per part) -> later read AUD-XSREL-4H-L"),
             data="data/research/desknum/res_band.json", registry=reg)
    fp, fa = F["primary"], F["arms"]
    C.record("AUD-FPRED-SNAP", "clean_holdout", F["verdict"],
             common | {"parts": fp, "part_labels": F["part_labels"], "rows": F["rows"], "informative": F["informative"], "triple_ties": F["triple_ties"],
                       "decisive_p_boot": pdf, "sidak": {"family": C.sidak(pdf, nt[fam]), "program": C.sidak(pdf, nt["PROGRAM"])},
                       "programme_holm": hol.get("AUD-FPRED-SNAP"), "arms": fa,
                       "power_premise": {"partial_w0.5": pf["power_partial_w0.5"], "false_support_copy": pf["false_support_copy"],
                                         "false_support_noise": pf["false_support_noise"]},
                       "prior": C.PRIOR["AUD-FPRED-SNAP"]},
             note=(f"DESKNUM AUD-FPRED-SNAP: {F['verdict']} (A {F['part_labels']['A']}, B {F['part_labels']['B']}); median |pred - next| / median "
                   f"|last - next| on informative rows A {fp['A']['R']:.3f} [{fp['A']['lb90']:.3f}, {fp['A']['ub90']:.3f}] ({fp['A']['n']} rows, "
                   f"{fp['A']['symbols']} symbols), B {fp['B']['R']:.3f} [{fp['B']['lb90']:.3f}, {fp['B']['ub90']:.3f}] ({fp['B']['n']}, {fp['B']['symbols']})"),
             data="data/research/desknum/res_fund.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
