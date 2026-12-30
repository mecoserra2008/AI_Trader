"""DISCX result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.discx.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.discx.record results <registration commit> <premise commit>

premise: the descriptive row D-DISCX-P (verdict inconclusive as a placeholder).
results: REP-TFDISC-ES, MEC-NQDISC-NVDA and MEC-TFDISC-MON-ES (llm_in_sample = Y1 and Y2, clean_holdout = HO), with Sidak at
ledger n_trials of FORECAST and PROGRAM (origin's ledger files) and the programme Holm over the three decisive IS p as harsh
readings. The later read writes nothing today.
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
    P = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    pr = C.load("premise.json")
    C.record("D-DISCX-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "DESKAUD", "all_pass": pr["all_pass"],
              "n_checks": pr["n_checks"], "checks": pr["checks"], "futures_qa": P["a"]["futures"], "dst": P["a"]["dst"], "etf": P["a"]["etf"],
              "halts": {k: {kk: vv for kk, vv in v.items() if kk != "short"} for k, v in P["a"]["halts"].items()}, "counts": P["a"]["counts"],
              "pooled": P["a"]["pooled"], "nvda_counts": P["a"]["nvda_counts"], "rb1": {"tfallow": P["b"]["tfallow"], "tfsessx": P["b"]["tfsessx"]},
              "ceiling": P["c"]["ceiling"], "rho_day": P["c"]["rho_day"], "power": P["c"]["power"], "p_success_null_L": P["c"]["p_success_null_L"],
              "later_days_expected": P["c"]["later_days_expected"], "n_pins": P["d"]["n_pins"], "inputs": pr["inputs"]},
             note="DISCX premise outputs: ES / NQ 1h QA equal to TFSESSX's (expiry weeks, defect dates, early closes), DST clocks, raw vs 1h ETF opens, ex-dividend dates, halts and counts; TFALLOW's QQQ / QQQUSDT b / R^2 / G_res rebuilt exactly; the 09:00-09:30 ET futures share and R^2 ceiling on ES / NQ 5m; PS-1(d) on the real designs (the percentile bootstrap's boundary rates disclosed; calibrated design-null rules registered); power; later-read pins (descriptive placeholder verdict)",
             data="data/research/discx/premise.json", registry=reg)


def _fmt_disc(s: dict) -> str:
    c = s.get("cal", {})
    return (f"b {s.get('b'):.3f}, R^2 {s.get('r2'):.3f} on {s.get('n_days')} days (pass needs {c.get('b_lo', float('nan')):.3f} <= b <= "
            f"{c.get('b_hi', float('nan')):.3f} and R^2 >= {max(0.7, c.get('r2_pass', 0.7)):.3f}); G_res {s['residual']['G_res']:.3f} vs G_etf {s['residual']['G_etf']:.2f}")


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD"}
    R = {"REP-TFDISC-ES": C.load("res_disc.json"), "MEC-NQDISC-NVDA": C.load("res_nvda.json"), "MEC-TFDISC-MON-ES": C.load("res_mon.json")}
    hol = C.holm({h: r["llm_in_sample"]["decisive_p"] for h, r in R.items()})
    pw = C.load("premise_c.json")["power"]
    pkey = {"REP-TFDISC-ES": "disc", "MEC-NQDISC-NVDA": "nvda", "MEC-TFDISC-MON-ES": "mon"}
    for hid, r in R.items():
        li, ho = r["llm_in_sample"], r["clean_holdout"]
        p, hp = li["decisive_p"], ho["decisive_p"]
        segs = r["segments"]
        if hid == "REP-TFDISC-ES":
            note_is = f"DISCX REP-TFDISC-ES llm_in_sample: {li['verdict']}; Y1 {segs['Y1']['verdict']}: {_fmt_disc(segs['Y1'])}; Y2 {segs['Y2']['verdict']}: {_fmt_disc(segs['Y2'])}"
            note_ho = f"DISCX REP-TFDISC-ES clean_holdout (2026-07-01 .. 12-21): {ho['verdict']}; {_fmt_disc(segs['HO'])}"
            arms_is = {k: v for k, v in r["arms"].items() if k in ("pair_IVV", "pair_QQQ", "etf_1h_source", "open_to_1030")}
            arms_ho = r["arms"]
        elif hid == "MEC-NQDISC-NVDA":
            def f(s):
                return f"G_res_idio {s.get('G'):.3f} (90 % {s.get('lb90', float('nan')):.3f} .. {s.get('ub90', float('nan')):.3f}) on {s.get('n_days')} days, raw gap G {s.get('G_etf_raw_gap'):.2f}"
            note_is = f"DISCX MEC-NQDISC-NVDA llm_in_sample: {li['verdict']}; Y1 {segs['Y1']['verdict']}: {f(segs['Y1'])}; Y2 {segs['Y2']['verdict']}: {f(segs['Y2'])}"
            note_ho = f"DISCX MEC-NQDISC-NVDA clean_holdout: {ho['verdict']}; {f(segs['HO'])}"
            arms_is = arms_ho = r["arms"]
        else:
            def f(s):
                c = s.get("cal", {})
                return (f"R^2 Mon {s['r2_mon']:.3f} vs Tue-Fri {s['r2_tf']:.3f}, D {s['D']:+.3f} on {s['n_mondays']} Mondays "
                        f"(pass needs D > {c.get('d_pass', float('nan')):+.3f})")
            note_is = f"DISCX MEC-TFDISC-MON-ES llm_in_sample: {li['verdict']}; Y1 {segs['Y1']['verdict']}: {f(segs['Y1'])}; Y2 {segs['Y2']['verdict']}: {f(segs['Y2'])}"
            note_ho = f"DISCX MEC-TFDISC-MON-ES clean_holdout: {ho['verdict']}; {f(segs['HO'])}"
            arms_is = arms_ho = r["arms"]
        C.record(hid, "llm_in_sample", li["verdict"],
                 common | {"segments": {"Y1": segs["Y1"], "Y2": segs["Y2"]}, "decisive_p": p, "sidak": {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])},
                           "programme_holm": hol.get(hid), "power_premise": {s: pw[pkey[hid]][s] for s in C.IS_SEGS}, "prior": C.PRIOR[hid], "arms": arms_is},
                 note=note_is, data=f"data/research/discx/res_{pkey[hid]}.json", registry=reg)
        C.record(hid, "clean_holdout", ho["verdict"],
                 common | {"segment": segs["HO"], "decisive_p": hp, "sidak": {"family": C.sidak(hp, nt[fam]), "program": C.sidak(hp, nt["PROGRAM"])},
                           "power_premise": pw[pkey[hid]]["HO"], "prior": C.PRIOR[hid], "arms": arms_ho},
                 note=note_ho, data=f"data/research/discx/res_{pkey[hid]}.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
