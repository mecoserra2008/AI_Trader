"""INTX: record verdicts (research/hypotheses_results.jsonl) from the stage-1 / stage-2 result files.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_record [--dry]
"""

from __future__ import annotations

import argparse
from typing import Any

from ai_trader.research import intx_common as C
from ai_trader.research.hypotheses import record

REPORT = "research/reports/intx_2026-12-20.md"


def _slim_cell(c: dict) -> dict:
    keep = {}
    for k, v in c.items():
        if isinstance(v, dict) and {"mean", "t"} <= set(v):
            keep[k] = {kk: v[kk] for kk in ("mean", "t", "p_gt", "n") if kk in v}
        elif isinstance(v, (int, float, str)) or v is None:
            keep[k] = v
    return keep


def rows() -> list[tuple[str, str, str, dict[str, Any], str, str]]:
    out = []
    v = C.load_json("var_eval.json")
    for hid, key, note in (("H-INTX-1", "h1", "TVAR (2 regimes) - seasonal VAR, OOS multivariate-t log score per bar, pooled per timestamp within class; cells threshold var x TF x class"),
                           ("H-INTX-2", "h2", "STVAR - TVAR on the best H-INTX-1 transition variable (IS)")):
        r = v[key]
        m = {"cells": [_slim_cell(c) for c in r["cells"]],
             **{k: r[k] for k in ("is_win_holm", "is_lose_holm", "ho_positive", "ho_win_holm", "ho_lose_holm", "d7a_holdout_test_pass")}}
        if key == "h2":
            m["best_qvar"], m["is_gains"] = r["best_qvar"], r["is_gains"]
        else:
            m["suplr_p05"] = {k: f"{x['n_p05']}/{x['n']}" for k, x in v["suplr"].items()}
        for seg in C.SEGS:
            out.append((hid, seg, r["verdict"][seg], m, f"INTX {hid} ({REPORT}); {note}", "data/research/intx/var_eval.json"))
    lp = C.load_json("lp.json")
    m = {"cells": [{"tf": c["tf"], "regime": c["regime"], "h": c["h"],
                    "is": {k: c["is"].get(k) for k in ("b_int", "t", "p2", "n")} if c.get("is") else None,
                    "ho": {k: c["ho"].get(k) for k in ("b_int", "t", "p2", "n")} if c.get("ho") else None,
                    "holm_is": c.get("holm_is")} for c in lp["L"]["cells"]],
         "n_sig_is": lp["L"]["n_sig_is"], "n_sig_keep_sign_ho": lp["L"]["n_sig_keep_sign_ho"],
         "M_flow_cells_ho": [{"tf": c["tf"], "regime": c["regime"], "h": c["h"], "t": c["ho"].get("t"),
                              "holm": c.get("holm_ho")} for c in lp["M"]["cells"]]}
    for seg in C.SEGS:
        out.append(("H-INTX-3", seg, lp["L"]["verdict"][seg], m,
                    f"INTX H-INTX-3 ({REPORT}); Jorda LP of cumulative z on d log OI shock x regime, Driscoll-Kraay; "
                    "flow-shock cells (system M) are clean_holdout only and descriptive", "data/research/intx/lp.json"))
    tv = C.load_json("tvtp_eval.json")
    m = {"cells": [{"pair": c["pair"], "part": c["part"], **{k: _slim_cell({"x": c[k]})["x"] for k in
                    ("is_vs_ctp", "is_vs_svar", "ho_vs_ctp", "ho_vs_svar") if k in c}} for c in tv["cells"]],
         **{k: tv[k] for k in ("is_win_holm", "is_lose_holm", "ho_positive", "ho_win_holm", "ho_lose_holm")}}
    for seg in C.SEGS:
        out.append(("H-INTX-4", seg, tv["verdict"][seg], m,
                    f"INTX H-INTX-4 ({REPORT}); reviewed TVTPMSVAR vs constant-transition MS and seasonal VAR, 1h, "
                    "hour-of-week scaled y; cell p = max of the two DM p", "data/research/intx/tvtp_eval.json"))
    hk = C.load_json("hawkes.json")
    per = hk["symbols"]
    m = {"per_symbol": {s: {"a_long_to_short": per[s]["a_long_to_short"], "a_burst_to_liq_p": per[s]["a_burst_to_liq"]["p"],
                            "b_t": per[s]["b_dm"]["t"], "b_mean": per[s]["b_dm"]["mean"], "kernel_for_a": per[s]["kernel_for_a"],
                            "best_exp_hl": per[s]["best"]["exp"]["a"], "best_pl": [per[s]["best"]["pl"]["a"], per[s]["best"]["pl"]["c"]],
                            "spectral_radius": per[s]["spectral_radius"], "c_t": per[s]["c_dm"]["t"]} for s in per},
         "n_a_ok": hk["n_a_ok"], "n_b_ok": hk["n_b_ok"], "c_pooled": hk["c_pooled"]}
    out.append(("H-INTX-5", "clean_holdout", hk["verdict"]["clean_holdout"], m,
                f"INTX H-INTX-5 ({REPORT}); discretised 1-minute multivariate Hawkes, FIT first half / TEST second half of "
                "2026-11-09 .. 2026-12-19 (all clean_holdout)", "data/research/intx/hawkes.json"))
    out.append(("H-INTX-5", "llm_in_sample", "inconclusive", {"reason": "no in-sample data"},
                "Not run (data): flow_1m starts 2026-11-07 and liquidations 2026-11-08 (after the 2026-07-01 cutoff)", ""))
    dc = C.load_json("decay.json")
    m = {"classes": {c: {"n_events": x.get("n_events"), "is": x.get("is"), "ho": {k: x["ho"][k] for k in ("pow_vs_exp", "pow_vs_none", "cell")} if x.get("ho") else None,
                         "is_fit": {k: x["is_fit"][k] for k in ("pow", "exp")} if x.get("is_fit") else None}
                     for c, x in dc["classes"].items()},
         "jt": dc["jt"], "jt_holdout": dc["jt_holdout"], "is_win": dc["is_win"], "none_beaten": dc["none_beaten"],
         "ho_keep": dc["ho_keep"]}
    for seg in C.SEGS:
        out.append(("H-INTX-6", seg, dc["verdict"][seg], m,
                    f"INTX H-INTX-6 ({REPORT}); post-shock / post-news cumulative response, power law vs exponential vs none, "
                    "half-life ordering by Jonckheere-Terpstra on symbol x tier units", "data/research/intx/decay.json"))
    for hid, name, note in (("H-INTX-7", "h7", "kernel QR - RV-scaled skew-t, pinball per row pooled per timestamp; fc cells tau 0.05 / 0.95 x h x class"),
                            ("H-INTX-8", "h8", "skew-t distributional regression with funding x OI x sign interactions vs main effects and unconditional, log score"),
                            ("H-INTX-9", "h9", "compressed ridge with pairwise interactions vs main effects, squared error")):
        r = C.load_json(f"{name}.json")
        cells = r.get("fc_cells", r["cells"])
        m = {"cells": [_slim_cell(c) for c in cells],
             **{k: r[k] for k in ("is_win_holm", "is_lose_holm", "ho_positive", "ho_win_holm", "ho_lose_holm", "d7a_holdout_test_pass")}}
        for seg in C.SEGS:
            out.append((hid, seg, r["verdict"][seg], m, f"INTX {hid} ({REPORT}); {note}", f"data/research/intx/{name}.json"))
    t = C.load_json("h10.json")
    m = {tf: {"is_stat": t[tf]["is"]["stat_clayton"], "is_p_gt": t[tf]["is"].get("p_gt"), "is_t_copula": t[tf]["is"]["stat_t"],
              "ho_stat": t[tf]["ho"]["stat_clayton"], "ho_t_copula": t[tf]["ho"]["stat_t"]} for tf in ("1h", "4h")}
    m["verdict_by_tf"] = t["verdict_by_tf"]
    for seg in C.SEGS:
        out.append(("H-INTX-10", seg, t["verdict"][seg], m,
                    f"INTX H-INTX-10 ({REPORT}); mean over BTC-T2 pairs of Clayton lambda_L(falling market OI) - "
                    "lambda_L(rising), 1-day block bootstrap; overall verdict needs 1h and 4h to agree", "data/research/intx/h10.json"))
    w = C.load_json("h11.json")
    m = {"is_ex_btc": w["is"]["ex_btc"]["by_symbol"], "is_ex_btc_by_weekend": w["is"]["ex_btc"]["by_weekend"],
         "is_btc_only_by_weekend": w["is"].get("btc_only", {}).get("by_weekend"),
         "ho_all": w["ho"]["all"]["by_symbol"], "ho_all_by_weekend": w["ho"]["all"]["by_weekend"],
         "vol_is_ex_btc": w["is"].get("vol_ex_btc"), "vol_ho_all": w["ho"].get("vol_all")}
    for seg in C.SEGS:
        out.append(("H-INTX-11", seg, w["verdict"][seg], m,
                    f"INTX H-INTX-11 ({REPORT}); pooled OLS of Sun12-Mon00 on Sat00-Sun12 standardised block returns, "
                    "symbol-clustered (IS ex BTC: contaminated by the disclosed look); vol part reported separately",
                    "data/research/intx/h11.json"))
    s2 = C.load_json("stage2.json")
    for hid, r in s2.items():
        for seg in C.SEGS:
            out.append((hid, seg, r["verdict"][seg], r.get("metrics", {}), r["note"], r.get("data", "")))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    for hid, seg, verdict, metrics, note, data in rows():
        print(hid, seg, verdict)
        if not a.dry:
            record(hid, seg, verdict, metrics, note=note, data=data)


if __name__ == "__main__":
    main()
