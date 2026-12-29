"""COSTSESS verdicts, multiple testing, harsh readings and result rows (block rule as registered in ca3f366).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.costsess.record verdicts|record <registration> <premise>

COST-SESS is the primary (its two arms Holm inside the id). AUD-PEGT is the only secondary (its two components Holm inside
the id; no Holm across ids). Reported: Holm over both ids and Sidak at ledger n_trials (each id's ledger family and PROGRAM,
from origin's ledger files), on the decisive and on the analytic p. Every sample is after the knowledge cutoff, so each id
writes one clean_holdout row (Part A / B inside the metrics); D-COSTSESS-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.costsess import common as C


def _load_all() -> dict:
    return {"COST-SESS": C.load("cost_sess.json"), "AUD-PEGT": C.load("aud_pegt.json")}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = _load_all()
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    s, p = R["COST-SESS"]["verdict"], R["AUD-PEGT"]["verdict"]
    dec = {"COST-SESS": s["p_decisive"], "AUD-PEGT": p["p_decisive"]}
    deca = {"COST-SESS": s["p_decisive_analytic"], "AUD-PEGT": p["p_decisive_analytic"]}
    ha, haa = C.holm(dec), C.holm(deca)
    out = {}
    for h, v in (("COST-SESS", s), ("AUD-PEGT", p)):
        out[h] = {"verdict": v["verdict"], "segments": v["part_verdicts"], "decisive_p": dec[h], "decisive_p_analytic": deca[h],
                  "holm_both_ids": ha[h], "holm_both_ids_analytic": haa[h], "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(dec[h], nt[fam[h]]), "program": C.sidak(dec[h], nt["PROGRAM"]),
                            "family_analytic": C.sidak(deca[h], nt[fam[h]]), "program_analytic": C.sidak(deca[h], nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


_KR = ("n", "rho", "p10", "p5", "p95", "p_le03", "pass", "contra")
_KM = ("n", "G_sym", "G_day", "mean", "lb95", "ub95", "boot_sd", "se_cgm", "df", "p_gt", "p_lt", "p_gt_analytic", "p_lt_analytic",
       "p_ne0_analytic", "pass", "contra")


def _slim_rule(r: dict) -> dict:
    return {k: r.get(k) for k in _KR} | {"fisher_p_gt": r["fisher"].get("p_gt"), "fisher_lb90": r["fisher"].get("lb90")}


def _slim_arm(a: dict) -> dict:
    o = {"min_n": a["min_n"], "p_dec": a["p_dec"], "p_dec_analytic": a["p_dec_analytic"], "rho_ok_both": a["rho_ok_both"], "contra": a["contra"]}
    for p in ("A", "B"):
        e = a["parts"][p]
        o[p] = {"rule": _slim_rule(e["rule"]), "units": e["units"], "decisions_s1": e["decisions_s1"], "decisions_s2": e["decisions_s2"],
                "level_ratio_s2_over_s1": e["level_ratio_s2_over_s1"], "day_boot": e["day_boot"], "medians": _slim_rule(e["medians"]),
                "top_gap": e["top_gap"]}
        for k in ("within_tier", "symbol_units"):
            if k in e:
                o[p][k] = _slim_rule(e[k])
        if "units_by_tier" in e:
            o[p]["units_by_tier"] = e["units_by_tier"]
    return o


def _slim_cmp(c: dict) -> dict:
    o = {p: {"pairs": c["parts"][p]["pairs"], "closes": c["parts"][p]["closes"], "levels": c["parts"][p]["levels"],
             "fill": {k: c["parts"][p]["fill"].get(k) for k in _KM}, "cost": {k: c["parts"][p]["cost"].get(k) for k in _KM}} for p in ("A", "B")}
    o["rule"] = c["rule"]
    o["time_to_fill_min"] = c.get("w_fill_minutes")
    return o


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all data after the cutoff; Part A (November) / Part B (December 1-28) internal split; one regime"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "segments": o["segments"], "decisive_p": o["decisive_p"],
                         "decisive_p_analytic": o["decisive_p_analytic"], "holm_both_ids": o["holm_both_ids"],
                         "holm_both_ids_analytic": o["holm_both_ids_analytic"], "sidak": o["sidak"]}

    s = R["COST-SESS"]
    v = V["ids"]["COST-SESS"]["verdict"]
    cr, tf = s["crypto"]["parts"], s["tradfi"]["parts"]
    C.record("COST-SESS", "clean_holdout", v, base("COST-SESS") | {
        "rule": s["verdict"], "crypto": _slim_arm(s["crypto"]), "tradfi": _slim_arm(s["tradfi"]), "min_tf": s["min_tf"],
        "arms": {"tradfi_closed_only": _slim_arm(s["arms"]["tradfi_closed_only"]), "tradfi_min100_partB": _slim_rule(s["arms"]["tradfi_min100"]["parts"]["B"]["rule"]),
                 "tradfi_four_way": s["arms"]["tradfi_four_way"], "tradfi_stop_legs": s["arms"]["tradfi_stop_legs"]}},
        note=(f"COSTSESS COST-SESS: {v}; crypto Asia vs US rho A {cr['A']['rule']['rho']:.3f} (p10 {cr['A']['rule']['p10']:.3f}, {cr['A']['units']} units), "
              f"B {cr['B']['rule']['rho']:.3f} (p10 {cr['B']['rule']['p10']:.3f}, {cr['B']['units']}); TradFi cash vs off-hours rho A {tf['A']['rule']['rho']:.3f} "
              f"(p10 {tf['A']['rule']['p10']:.3f}, {tf['A']['units']}), B {tf['B']['rule']['rho']:.3f} (p10 {tf['B']['rule']['p10']:.3f}, {tf['B']['units']}); "
              f"TradFi off-hours / cash level ratio (median over perps) A {tf['A']['level_ratio_s2_over_s1']['ratio']:.3f}, B {tf['B']['level_ratio_s2_over_s1']['ratio']:.3f}"),
        data="data/research/costsess/cost_sess.json", registry=reg)
    g = R["AUD-PEGT"]
    v = V["ids"]["AUD-PEGT"]["verdict"]
    pa, pb = g["post"]["parts"]["A"], g["post"]["parts"]["B"]
    C.record("AUD-PEGT", "clean_holdout", v, base("AUD-PEGT") | {
        "registered_anchor": "post (submitted.json decided_at)", "post": _slim_cmp(g["post"]), "post_lag_minutes": g.get("post_lag_minutes"),
        "arms": {k: _slim_cmp(g[k]) for k in ("asof", "m9", "m39", "m60")}, "per_coin_post": g["post"]["per_coin"]},
        note=(f"COSTSESS AUD-PEGT: {v}; at decided_at (median 13.2 min after the close) vs the close: fill lower by {pa['fill']['mean']:.4f} (A) / "
              f"{pb['fill']['mean']:.4f} (B) [bands {pa['fill']['lb95']:.4f}..{pa['fill']['ub95']:.4f} / {pb['fill']['lb95']:.4f}..{pb['fill']['ub95']:.4f}; bar 0.03], "
              f"cost higher by {pa['cost']['mean']:.3f} / {pb['cost']['mean']:.3f} bp [{pa['cost']['lb95']:.3f}..{pa['cost']['ub95']:.3f} / "
              f"{pb['cost']['lb95']:.3f}..{pb['cost']['ub95']:.3f}; bar 0.5]; pairs {pa['pairs']} / {pb['pairs']}"),
        data="data/research/costsess/aud_pegt.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-COSTSESS-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"],
                       "repro_costaud": {k: w["ok"] for k, w in pr["repro_costaud"]["items"].items()},
                       "repro_costtrt": {k: w["ok"] for k, w in pr["repro_costtrt"]["items"].items()},
                       "peg_close_rows": {"coins": len(pr["pegt"]["close_checks"]), "rows": sum(x["rows"] for x in pr["pegt"]["close_checks"])},
                       "posting_lag_post": pr["posting"]["lag_post_used"], "posting_lag_asof": pr["posting"]["lag_asof_used"],
                       "d_pkt_2_recorded_slot_hours_are_counts": pr["comparators"]["d_pkt_2_saved_recorded_slot_hours"],
                       "cost_sess_counts": {k: pr["cost_sess_counts"][k] for k in ("crypto_min100", "tradfi_min100", "tradfi_min30", "min_tf")},
                       "pegt_pairs": pr["pegt"]["pairs"], "pilot_lag4h": pr["pegt"]["pilot_lag4h"]},
             note="COSTSESS premise outputs: RB-1 reproductions (COSTAUD tables, H-TRT-PEG, COSTTRT tables and rho, 4h-close peg rows from c3), comparators, posting times (D-PKT-2's slot times are counts), sessions, counts, pilots (descriptive placeholder verdict)",
             data="data/research/costsess/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
