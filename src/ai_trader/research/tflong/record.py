"""TFLONG result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tflong.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tflong.record results <registration commit> <premise commit>

premise: descriptive rows D-TFLONG-P and D-ETFOPEN-QA (verdict inconclusive as a placeholder).
results: REP-ONGAP-ETF and MEC-WKGAP-ETF (llm_in_sample: both eras; clean_holdout: the 2026 H2 rule), OSA-TFWIN-FACT
(clean_holdout: futures arm), D-TFWIN-HIT and D-WKND-OPT (pooled, descriptive), with Sidak at ledger n_trials of FORECAST and
PROGRAM (origin's ledger files) reported as harsh readings. The two later reads write nothing today (tflong.later.record after
2027-07-06).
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
    common = {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "data_quality"}
    C.record("D-TFLONG-P", "pooled", "inconclusive",
             common | {"all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": pr["n_pins"], "rb1_tfopen_gap": P["a"]["tfopen_gap_alone"],
                       "rb1_tf4h": P["a"]["tf4h"], "later_universe_HO_2026": P["a"]["later_universe_HO_2026"], "calendar": P["c"]["calendar_vs_data"],
                       "segments": P["c"]["segments"], "null_G": P["d"]["G"], "null_M": P["d"]["M"], "tf4h_l_power": P["d"]["tf4h_l"],
                       "tfwin_power": P["d"]["tfwin"], "ongap_l_power": P["d"]["ONGAP_L_power_on_HO_design"]},
             note="TFLONG premise outputs: TFSESSX gap-alone 6.668 / 16.93 and SESSIG AUD-SIG-TF4H 2.77x / 1.94x rebuilt exactly (the latter also through the frozen later path), TFSESSX hit rates by hour rebuilt through tflong.stops, NYSE 2000-2027 calendar equal to the data and to features.seasonality, counts, PS-1(d) null simulations and power, later-read pins (descriptive placeholder verdict)",
             data="data/research/tflong/premise.json", registry=reg)
    b = P["b"]
    C.record("D-ETFOPEN-QA", "pooled", "inconclusive",
             common | {"result": "descriptive", "finding": b["finding"], "etf": b["etf"], "flags": b["flags"], "checks": {k: v for k, v in b["checks"].items()},
                       "premise": "explained (adjusted daily file vs raw intraday bars); no ETF open-convention break 2024-2026", "fix_class": "none needed (one definition throughout: adjusted OHLC)"},
             note="D-ETFOPEN-QA: cotx/raw is yfinance auto_adjust=True (O / H / L / C scaled by the dividend factor; close = ext adj_close), ext 1h is raw; the 0 / 729 mismatch is the factor (matches only after the last ex-dividend date). The raw IVV daily open is the 1h 09:30 open within 1 bp on 90-98 % of days in every half-year 2024-2026",
             data="data/research/tflong/premise_b.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt}
    for hid, fname, key in (("REP-ONGAP-ETF", "res_ongap.json", "G"), ("MEC-WKGAP-ETF", "res_wkgap.json", "M")):
        R = C.load(fname)
        li = R["llm_in_sample"]
        sid = {"family": C.sidak(li["decisive_p"], nt[fam]), "program": C.sidak(li["decisive_p"], nt["PROGRAM"]),
               "family_analytic": C.sidak(li["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(li["decisive_p_analytic"], nt["PROGRAM"])}
        seg = R["segments"]
        eras = {e: seg[e] for e in C.ERAS}
        C.record(hid, "llm_in_sample", li["verdict"],
                 common | {"family": C.FAMILY[hid], "decisive_p": li["decisive_p"], "decisive_p_analytic": li["decisive_p_analytic"], "sidak": sid,
                           "eras": eras, "arms": R.get("arms")},
                 note=(f"TFLONG {hid} llm_in_sample: {li['verdict']}; pooled {key} = {seg['A'][key]:.3f} (lb95 {seg['A']['lb95']:.3f}, ub95 {seg['A']['ub95']:.3f}) "
                       f"in 2000-2012 and {seg['B'][key]:.3f} (lb95 {seg['B']['lb95']:.3f}, ub95 {seg['B']['ub95']:.3f}) in 2013-2025H1"),
                 data=f"data/research/tflong/{fname}", registry=reg)
        ho = seg["HO"]
        C.record(hid, "clean_holdout", ho["verdict"], common | {"family": C.FAMILY[hid], "holdout": ho},
                 note=f"TFLONG {hid} clean_holdout (2026-07-01 .. 12-21): {ho['verdict']}; {key} = {ho[key]:.3f} (lb95 {ho['lb95']:.3f}, ub95 {ho['ub95']:.3f})",
                 data=f"data/research/tflong/{fname}", registry=reg)
    R = C.load("res_tfwin.json")
    f = R["HO_winsum"]["futures"]
    C.record("OSA-TFWIN-FACT", "clean_holdout", R["verdict"],
             common | {"family": C.FAMILY["OSA-TFWIN-FACT"], "post_hoc": True, "futures": f, "etf_reported": R["HO_winsum"]["etf"],
                       "unscaled_HO": R["HO_none"], "cash2_HO": R["HO_cash2"], "IS": {k: R[k] for k in ("IS_none", "IS_cash2", "IS_winsum")}, "factors": R["factors"]},
             note=f"TFLONG OSA-TFWIN-FACT clean_holdout (post hoc, prior 0.03): {R['verdict']}; ES / NQ HO max / min origin-bucket hit ratio {f['ratio']:.2f} (ub95 {f['ub95']:.2f}) with the window-sum allowance",
             data="data/research/tflong/res_tfwin.json", registry=reg)
    D = C.load("res_dtfwin.json")
    C.record("D-TFWIN-HIT", "pooled", "inconclusive", {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "DESKAUD",
                                                         "result": "descriptive", "cells": D["cells"], "factors": D["factors"]},
             note="TFLONG D-TFWIN-HIT: hit rates, stop distances and refused placements of the TradFi stop options (none, cash sqrt 2 window factor, window-sum allowance, no stop spanning 09:30) on ES / NQ and IVV / QQQ / NVDA / TQQQ, k 2 / 3 / 4, H 1 / 4 / 24 (descriptive)",
             data="data/research/tflong/res_dtfwin.json", registry=reg)
    W = C.load("res_dwknd.json")
    C.record("D-WKND-OPT", "pooled", "inconclusive", {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "DESKAUD",
                                                        "result": "descriptive", "es_nq_1h_exact": W["es_nq_1h_exact"], "daily": W["daily"]},
             note="TFLONG D-WKND-OPT: through-weekend stop hits and gap-throughs for no change, widen by sqrt(k^2 H + W) / (k sqrt H) at W 3 / 5 / 7, and flatten at Friday 17:00 ET (forgone move) on ES / NQ 1h weekends and commodity / equity-index futures daily 2005-2025H1 (descriptive)",
             data="data/research/tflong/res_dwknd.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
