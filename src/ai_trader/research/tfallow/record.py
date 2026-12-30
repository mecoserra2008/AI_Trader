"""TFALLOW result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfallow.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfallow.record results <registration commit> <premise commit>

premise: descriptive rows D-TFALLOW-P and D-TFPERP-ALIGN (verdict inconclusive as a placeholder).
results: MEC-TFPERP-DISC (llm_in_sample = IS, clean_holdout = HO) and OSA-GTRAIL-ETF (llm_in_sample = eras A and B,
clean_holdout = the two 2026 H2 quarters, reported), with Sidak at ledger n_trials of FORECAST and PROGRAM (origin's ledger
files) and the programme Holm over the two decisive p as harsh readings. The later read writes nothing today.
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
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "data_quality"}
    C.record("D-TFALLOW-P", "pooled", "inconclusive",
             common | {"all_pass": pr["all_pass"], "n_checks": pr["n_checks"], "checks": pr["checks"], "rb1": {k: v for k, v in P["b"].items() if k != "checks"},
                       "counts": {k: v for k, v in P["c"].items() if k != "checks"}, "ceiling": P["d"]["ceiling"], "power": P["d"]["power"],
                       "gtrail_null": P["d"]["gtrail"], "gt_bias": P["d"]["gt_bias"], "n_pins": P["e"]["n_pins"], "inputs": pr["inputs"]},
             note="TFALLOW premise outputs: TFLONG G 2.260 / 4.340 / 4.884 rebuilt exactly (tflong code and own day arrays) and TFLONG's QQQ D-ETFOPEN-QA halves; counts; PS-1(d) on the real perp designs (calibrated design-null rule; the percentile bootstrap's boundary rates disclosed), the pre-open ceiling from NQ 5m and the perp's flow_3s, GTRAIL's constant-G design bias and step power; later-read pins (descriptive placeholder verdict)",
             data="data/research/tfallow/premise.json", registry=reg)
    a = P["a"]
    C.record("D-TFPERP-ALIGN", "pooled", "inconclusive",
             common | {"result": "descriptive", "checks": a["checks"], "bars": a["bars"], "dst": a["dst"], "etf": a["etf"], "calendar": a["calendar"],
                       "counts": a["counts"], "preopen_coverage": a["preopen_coverage"]},
             note="D-TFPERP-ALIGN: perp 1h bars on the UTC hour grid, continuous, open = previous close, known before the as_of; 16:00 ET = the bar opening 15:00 ET (19:00 / 20:00 UTC, us_cash), 09:00 ET = the close of the bar opening 08:00 ET (extended) across the 2026-11-01 DST switch; QQQ raw daily open = the 1h 09:30 open (TFLONG's halves reproduced); three QQQ ex-dividend Mondays; ext 1h drops the 2026-11-27 early close; eq/klines equal the lake on the overlap; IWM / TLT perps illiquid (flat bars)",
             data="data/research/tfallow/premise_a.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD"}
    R = {"MEC-TFPERP-DISC": C.load("res_disc.json"), "OSA-GTRAIL-ETF": C.load("res_gtrail.json")}
    hol = C.holm({h: r["llm_in_sample"]["decisive_p"] for h, r in R.items()})
    pw = C.load("premise_d.json")["power"]
    for hid, r in R.items():
        li = r["llm_in_sample"]
        p = li["decisive_p"]
        sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
        segs = r["segments"]
        if hid == "MEC-TFPERP-DISC":
            s, h = segs["IS"], segs["HO"]
            C.record(hid, "llm_in_sample", li["verdict"],
                     common | {"segment": s, "decisive_p": p, "sidak": sid, "programme_holm": hol.get(hid), "power_premise": pw["IS"], "prior": C.PRIOR[hid],
                               "arms": {k: v for k, v in r["arms"].items() if k in ("parts", "monday_rows", "qqq_1h_bars", "qqq_adjusted")}},
                     note=f"TFALLOW MEC-TFPERP-DISC llm_in_sample (2026-05-08 .. 06-30, {s['n']} rows): {li['verdict']}; b {s.get('b'):.3f}, R^2 {s.get('r2'):.3f} (pass needs {s['cal']['b_lo']:.3f} <= b <= {s['cal']['b_hi']:.3f} and R^2 >= {max(0.6, s['cal']['r2_pass']):.3f})",
                     data="data/research/tfallow/res_disc.json", registry=reg)
            hp = r["clean_holdout"]["decisive_p"]
            C.record(hid, "clean_holdout", r["clean_holdout"]["verdict"],
                     common | {"segment": h, "decisive_p": hp, "sidak": {"family": C.sidak(hp, nt[fam]), "program": C.sidak(hp, nt["PROGRAM"])},
                               "power_premise": pw["HO"], "prior": C.PRIOR[hid], "strict_both_support": r["strict_both_support"],
                               "arms": {k: v for k, v in r["arms"].items() if k not in ("parts",)}},
                     note=f"TFALLOW MEC-TFPERP-DISC clean_holdout (2026-07-01 .. 12-22, {h['n']} rows): {r['clean_holdout']['verdict']}; b {h.get('b'):.3f}, R^2 {h.get('r2'):.3f} (pass needs {h['cal']['b_lo']:.3f} <= b <= {h['cal']['b_hi']:.3f} and R^2 >= {max(0.6, h['cal']['r2_pass']):.3f}); residual G {h['residual']['G_res']:.2f} vs ETF G {h['residual']['G_etf']:.2f}",
                     data="data/research/tfallow/res_disc.json", registry=reg)
        else:
            a, b = segs["A"], segs["B"]

            def fmt(x):
                return f"mean ln(G_next / G_trail) {x['mean_e_trail']:+.3f} (90 % {x['ci90'][0]:+.3f} .. {x['ci90'][1]:+.3f}), MSLE {x['msle_trail']:.3f} vs expanding {x['msle_exp']:.3f}, p_DM {x['p_dm']:.3f}"

            C.record(hid, "llm_in_sample", li["verdict"],
                     common | {"segments": {"A": a, "B": b}, "gap_segment": segs.get("gap"), "decisive_p": p, "sidak": sid, "programme_holm": hol.get(hid),
                               "power_premise": {"A": pw["gtrail_step_A"], "B": pw["gtrail_step_B"]}, "prior": C.PRIOR[hid], "arms": r["arms"]},
                     note=f"TFALLOW OSA-GTRAIL-ETF llm_in_sample: {li['verdict']}; A ({a['n_q']} quarters) {a['verdict']}: {fmt(a)}; B ({b['n_q']}) {b['verdict']}: {fmt(b)}",
                     data="data/research/tfallow/res_gtrail.json", registry=reg)
            C.record(hid, "clean_holdout", "inconclusive",
                     common | {"segment": segs["HO"], "prior": C.PRIOR[hid], "why": "two holdout quarters, reported as registered"},
                     note=f"TFALLOW OSA-GTRAIL-ETF clean_holdout (2026Q3-Q4, reported): G_next {r['quarters']['HO']['G_next']}, G_trail {r['quarters']['HO']['G_trail']}, G_exp {r['quarters']['HO']['G_exp']}",
                     data="data/research/tfallow/res_gtrail.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
