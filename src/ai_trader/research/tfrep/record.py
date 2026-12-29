"""TFREP verdicts and result rows (block TFREP in research/hypotheses.yaml). Every id is clean_holdout only (post-cutoff, one
Nov-Dec regime) with an internal split: one clean_holdout row per id with the part verdicts in metrics, plus a pooled
descriptive row for D-TFREP-0.

Rules (registered):
- REP-AS1-TF: a part passes iff the corrected statistic's symbol-day bootstrap lb95 > 0 and p < 0.05; it fails iff ub95 <
  0.1 bp. tfrisk two-part rule (A supports iff it passes; B supports iff A supports and B passes; contradicts iff either
  part fails). Session arms (cash / off): Holm over the two arms' decisive p (max over parts); an arm supports iff both its
  parts pass and its Holm p < 0.05, contradicts iff a part fails.
- REP-WS05-10-TF: a part passes iff >= 60 eligible TradFi episodes and both arms (frozen cells; session-split cells) have
  lb95 > 1 and p < 0.05; it fails iff the gate holds and either arm has ub95 < 1.25. Two-part rule. A part below the gate
  is void (inconclusive) and the later read carries it.
- MEC-TFOPEN-SLIP: supports iff the pooled cell passes (lb95 > 1, R >= 2, p < 0.05, gate >= 100 open-window events on >= 10
  days) and R > 1 in both week-parity halves; contradicts iff the pooled ub95 < 1.25; else inconclusive. The [04:00, 04:05)
  window is a Holm arm with its own label.
- REP-LQPX-TF: liqcost's rule per part (long ub95 < -20 and short lb95 > +20 passes; long lb95 > -20 or short ub95 < +20
  fails); two-part rule.
- Harsh readings: Sidak at ledger.n_trials(<family>) and n_trials('PROGRAM') on the decisive and analytic p; programme
  Holm over the four ids' decisive p.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrep.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C

IDS = ("REP-AS1-TF", "REP-WS05-10-TF", "MEC-TFOPEN-SLIP", "REP-LQPX-TF")
FAMILY = {"REP-AS1-TF": "adverse_selection", "REP-WS05-10-TF": "jumps", "MEC-TFOPEN-SLIP": "DESKAUD", "REP-LQPX-TF": "DESKAUD"}
PREMISE = ("repro", "counts", "sanity", "power")


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def _p(x) -> float:
    return 1.0 if x is None else float(x)


def decide() -> dict:
    a1, ws, lq, sl = C.load("res_as1.json"), C.load("res_ws05.json"), C.load("res_lqpx.json"), C.load("res_slip.json")
    V, dec, an, extra = {}, {}, {}, {}
    # REP-AS1-TF
    pa, pb = a1["primary"]["A"], a1["primary"]["B"]
    V["REP-AS1-TF"] = dict(zip(("A", "B", "overall"), C.two_part(pa["pass"], pa["fail"], pb["pass"], pb["fail"]), strict=True))
    dec["REP-AS1-TF"] = max(_p(pa["p"]), _p(pb["p"]))
    an["REP-AS1-TF"] = max(_p(pa["p_an"]), _p(pb["p_an"]))
    arm_p = {arm: max(_p(a1["arms"][arm][q]["p"]) for q in "AB") for arm in ("cash", "off")}
    h = C.holm(arm_p)
    extra["REP-AS1-TF"] = {"arm_holm": h, "arm_labels": {
        arm: ("supports" if all(a1["arms"][arm][q]["pass"] for q in "AB") and h[arm] < 0.05
              else "contradicts" if any(a1["arms"][arm][q]["fail"] for q in "AB") else "inconclusive") for arm in ("cash", "off")}}
    # REP-WS05-10-TF
    wa, wb = ws["A"], ws["B"]
    V["REP-WS05-10-TF"] = dict(zip(("A", "B", "overall"), C.two_part(wa["pass"], wa["fail"], wb["pass"], wb["fail"]), strict=True))
    dec["REP-WS05-10-TF"] = max(_p(wa["p"]), _p(wb["p"]))
    an["REP-WS05-10-TF"] = max(_p(wa["p_an"]), _p(wb["p_an"]))
    extra["REP-WS05-10-TF"] = {"void_parts": [q for q in "AB" if not ws[q]["gate_ok"]]}
    # MEC-TFOPEN-SLIP
    o = sl["open"]
    halves_up = all(o[k].get("ratio") is not None and o[k]["ratio"] > 1 for k in ("week_even", "week_odd"))
    v = "supports" if (o["pooled"]["pass"] and halves_up) else ("contradicts" if o["pooled"]["fail"] else "inconclusive")
    V["MEC-TFOPEN-SLIP"] = {"A": v, "B": v, "overall": v}
    dec["MEC-TFOPEN-SLIP"] = _p(o["pooled"].get("p"))
    an["MEC-TFOPEN-SLIP"] = _p(o["pooled"].get("p_an"))
    pre = sl["pre"]["pooled"]
    hw = sl["holm_windows"]
    extra["MEC-TFOPEN-SLIP"] = {"halves_ratio_gt1": halves_up, "holm_windows": hw,
                                "pre_label": ("supports" if pre["pass"] and hw.get("pre", 1) < 0.05 else "contradicts" if pre["fail"] else "inconclusive")}
    # REP-LQPX-TF
    fz = lq["frozen"]["parts"]
    V["REP-LQPX-TF"] = dict(zip(("A", "B", "overall"), C.two_part(fz["A"]["pass"], fz["A"]["fail"], fz["B"]["pass"], fz["B"]["fail"]), strict=True))
    dec["REP-LQPX-TF"] = _p(lq["frozen"]["decisive"])
    an["REP-LQPX-TF"] = _p(lq["frozen"]["decisive_analytic"])
    return {"verdicts": V, "decisive": dec, "analytic": an, "extra": extra, "programme_holm": C.holm(dec), "programme_holm_analytic": C.holm(an)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fams = {h: family_of(FAMILY[h], root=root) for h in IDS}
    n = {f: n_trials(f, root=root) for f in set(fams.values())} | {"PROGRAM": n_trials("PROGRAM", root=root)}
    D["family_ledger"], D["n_trials"] = fams, n
    D["sidak"] = {h: {"family": C.sidak(p, n[fams[h]]), "program": C.sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, n[fams[h]]), "program": C.sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "programme_holm": V["programme_holm"],
              "programme_holm_analytic": V["programme_holm_analytic"],
              "segment_note": "clean_holdout only (post-cutoff, one Nov-Dec regime); internal parts, not an LLM-cutoff holdout"}
    rows = [C.record("D-TFREP-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "power": {k: v for k, v in pr["power"].items() if k != "checks"},
                      "overlap": {"ws05_share_of_np_primary": {q: pr["counts"]["ws05"][q]["share_of_np_primary_events"] for q in "AB"},
                                  "lqpx_share_of_mec_lqpx": pr["counts"]["lqpx_share_of_mec_lqpx_sample"]}},
                     note="TFREP step 0: premise checks pass (H-AS1, H-REP-WS05-10-NP, MEC-LQPX and STOPTAPE's TradFi arm reproduced); descriptive")]
    a1, ws, lq, sl = C.load("res_as1.json"), C.load("res_ws05.json"), C.load("res_lqpx.json"), C.load("res_slip.json")
    payload = {
        "REP-AS1-TF": {"part_A": a1["primary"]["A"], "part_B": a1["primary"]["B"], "arms": a1["arms"], "parent": a1["parent"],
                       "replica_vs_frozen": a1["replica_vs_frozen"], "horizons": a1["horizons"], "by_class_h30": a1["by_class_h30"]},
        "REP-WS05-10-TF": {"part_A": {k: ws["A"][k] for k in ("frozen", "session", "gate_episodes", "gate_ok", "pass", "fail", "p", "p_an")},
                           "part_B": {k: ws["B"][k] for k in ("frozen", "session", "gate_episodes", "gate_ok", "pass", "fail", "p", "p_an")},
                           "descriptive": {q: {k: ws[q][k] for k in ("by_symbol_frozen", "without_soxl_frozen", "without_soxl_session",
                                                                       "commodity_frozen", "stock_etf_frozen", "cash_windows_session",
                                                                       "off_windows_session")} for q in "AB"}},
        "MEC-TFOPEN-SLIP": {"open": sl["open"], "pre": sl["pre"], "holm_windows": sl["holm_windows"]},
        "REP-LQPX-TF": {"part_A": lq["frozen"]["parts"]["A"], "part_B": lq["frozen"]["parts"]["B"], "descriptive": lq["descriptive"]},
    }
    for h in IDS:
        v = V["verdicts"][h]
        m = {**common, "family": FAMILY[h], "family_ledger": V["family_ledger"][h], "overall": v["overall"], "part_A_verdict": v["A"],
             "part_B_verdict": v["B"], "decisive_p": V["decisive"][h], "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "extra": V["extra"].get(h), **payload[h]}
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"TFREP {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:5000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
