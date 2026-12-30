"""DESKXR result rows (block rules as registered in cc77f99).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskxr.record <registration commit> <premise commit>

D-DESKXR-0 (pooled, descriptive); REP-MRASIG-BN and AUD-STOPGAP-XR (llm_in_sample and clean_holdout rows). Holm over the
pair and Sidak at ledger n_trials of FORECAST and PROGRAM (origin's ledger files) are harsh readings, not the verdict. The two
later reads write nothing today.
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


def _holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def main(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    fam, nt = _ledger()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    common = {"registered": reg, "premise_commit": prem}
    C.record("D-DESKXR-0", "pooled", "inconclusive",
             common | {"descriptive": True, "family": "data_quality", "all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": pr["n_pins"],
                       "rb1_mrasig2": P["a"]["mrasig2"], "same_code": P["a"]["same_code"], "bn1h": P["b"]["bn1h"], "counts_primary": P["b"]["counts_primary"],
                       "stoptape_tables": P["c"]["stoptape_tables"], "stop_mean": P["c"]["stop_mean"], "stop_counts": P["c"]["stop_counts"],
                       "N1": P["d"]["N1"], "N2": P["d"]["N2"], "N4": P["d"]["N4"], "power": P["e"]},
             note="DESKXR premise outputs: MRA-SIG-2 rebuilt exactly (0.28886 / 0.30754), builder = market_frame, bn1h filler rule, STOPTAPE / PKTAUD tables, counts, nulls (robust_bc at flat variance B 0.111), power (descriptive placeholder)",
             data="data/research/deskxr/premise.json", registry=registry)
    M, S = C.load("res_mrasig.json"), C.load("res_stopgap.json")
    holm = _holm({"REP-MRASIG-BN": M["decisive_p"], "AUD-STOPGAP-XR": S["primary"]["decisive_p"]})
    holm_an = _holm({"REP-MRASIG-BN": M["decisive_p_analytic"], "AUD-STOPGAP-XR": S["primary"]["decisive_p_analytic"]})

    def harsh(hid, p, pa):
        return {"ledger_family": fam, "n_trials": nt, "holm_pair": holm[hid], "holm_pair_analytic": holm_an[hid],
                "sidak": {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"]),
                          "family_analytic": C.sidak(pa, nt[fam]), "program_analytic": C.sidak(pa, nt["PROGRAM"])}}

    v = M["verdict"]
    hm = harsh("REP-MRASIG-BN", M["decisive_p"], M["decisive_p_analytic"])
    arms = {k: ({s: {kk: x.get(kk) for kk in ("B", "ci90", "n", "symbols", "pass", "fail")} for s, x in a.items() if isinstance(x, dict) and "B" in x}
                if not k.startswith("hod") and k != "net_of_N2" else a) for k, a in M["arms"].items()}
    for k in ("hod_binance", "hod_bybit_same_code"):
        arms[k] = {s: {kk: x[kk] for kk in ("spread", "spread_p95", "argmax", "argmin", "p_wald", "pass", "fail", "b_hour")} for s, x in M["arms"][k].items()}
    for seg, lab in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        st = M["primary"][seg]
        C.record("REP-MRASIG-BN", lab, v["segments"][seg],
                 common | hm | {"overall": v["overall"], "segment_verdicts": v["segments"], "decisive_p": M["decisive_p"], "decisive_p_analytic": M["decisive_p_analytic"],
                                "stat": st, "arms": arms, "by_year": M["by_year"], "execution": M.get("execution"), "parent_bybit": C.MRASIG2_PUB[seg],
                                "N2_flat_variance_B": P["d"]["N2"]["B"]},
                 note=f"REP-MRASIG-BN {seg}: B {st['B']:.4f} (90 % [{st['ci90'][0]:.3f}, {st['ci90'][1]:.3f}]), n {st['n']}, {st['symbols']} coins, p {st['p']:.4g}; {v['segments'][seg]} (overall {v['overall']})",
                 data="data/research/deskxr/res_mrasig.json", registry=registry)
    pm = S["primary"]
    hs = harsh("AUD-STOPGAP-XR", pm["decisive_p"], pm["decisive_p_analytic"])
    ph = C.load("posthoc_open_vs_prevclose.json")
    annot = {"artefact": True, "proxy_degenerate": True,
             "why": "trend_sleeves.walk records a gap only when a 1h bar opens beyond the stop; on 24/7 crypto bars the open equals the previous close (157 of 1,060,345 contiguous lake 1h pairs differ, max 62 bp; 0 grid gaps), and the previous bar's low would have hit the stop first, so the bar-level gap share is structurally 0 (0 of 2,428 stop exits). The fail condition fired on a measurement that cannot see slippage; this is not evidence against the tape tail.",
             "posthoc_open_vs_prevclose": {k: ph[k] for k in ("totals", "max_bp_contig_all", "stop_exits", "stop_exits_gap_true")}}
    arms_s = {k: {"verdict_is": a["verdict_is"], "verdict_ho": a["verdict_ho"], "shares": {e: a["eras"][e]["share"] for e in a["eras"]}} for k, a in S["arms"].items()}
    for lab, key, eras in (("llm_in_sample", "verdict_is", ("E2122", "E2324", "E2526")), ("clean_holdout", "verdict_ho", ("HO",))):
        C.record("AUD-STOPGAP-XR", lab, pm[key],
                 common | hs | {"overall": pm["verdict_is"], "decisive_p": pm["decisive_p"], "decisive_p_analytic": pm["decisive_p_analytic"],
                                "eras": {e: pm["eras"][e] for e in eras}, "arms": arms_s, "annotation": annot},
                 note=f"AUD-STOPGAP-XR {lab}: 0 of {sum(pm['eras'][e]['n'] for e in eras)} mid stop exits fill beyond 35 bp at the 1h-bar level (no gap fill at all); {pm[key]} by the registered rule (ub95 0 < 1 %), ANNOTATED ARTEFACT: the 1h-bar gap proxy is structurally zero on 24/7 bars (open = previous close)",
                 data="data/research/deskxr/res_stopgap.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
