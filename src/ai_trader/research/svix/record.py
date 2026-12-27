"""SVIX / MKOUT result rows (research/hypotheses_results.jsonl format): one IS and one HO row per tested id, carrying the block
verdict and the per-segment metrics. Writes data/research/svix/result_rows.jsonl; the caller appends the lines byte-exactly.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.svix.record
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.svix import signals as SG

DATA = "data/research/svix (signals_*, exec_*, mk_*, svix_results.json, mkout_results.json, svix_trades_primary.parquet); research/reports/svix_2026-12-27.md"
NOTE = "registered in block SVIX + MKOUT (draft research/hypotheses_pending/SVIX.yaml, registry commit 19df2c8) before any statistic"
U_SVIX = "net bp of underlying per 1-contract trade on real aggressor-side prints; daily series = per coin mean of the day's trades, pooled = mean over coins (trade days); NW lag 5 one-sided"
U_MK = "bp of underlying per print (passive side, UPPER BOUND); per coin-day print-weighted mean, pooled = mean over coins; NW lag 5"


def _seg(st: dict, s: str) -> dict:
    x = st.get(s, {})
    return {k: x.get(k) for k in ("n", "mean", "t", "p", "p_neg", "sharpe") if k in x}


def main() -> int:
    S = json.loads((SG.OUT / "svix_results.json").read_text(encoding="utf-8"))
    M = json.loads((SG.OUT / "mkout_results.json").read_text(encoding="utf-8"))
    ts = datetime.now(UTC).isoformat()
    rows = []

    def add(hid, verdict, is_m, ho_m, extra=None, units=U_SVIX):
        for s, m in (("llm_in_sample", is_m), ("clean_holdout", ho_m)):
            rows.append({"ts": ts, "id": hid, "segment": s, "verdict": verdict, "metrics": {**m, **(extra or {}), "units": units}, "data": DATA, "note": NOTE})

    dsr = {"dsr_N": S["n_trials"], "dsr_IS": S["DSR"]["IS"].get("dsr")}
    for hid, extra in (("H-SVIX-1", {"placebo_sign_p": S["placebo_sign"]["p"], "placebo_shift_p": S["placebo_shift"]["p"],
                                     "placebo_shift_mean_IS": S["placebo_shift"]["placebo_mean"], **dsr}),
                       ("H-SVIX-2", {"placebo_sign_p": S["H-SVIX-2"]["placebo_sign"]["p"], "placebo_shift_p": S["H-SVIX-2"]["placebo_shift_p"],
                                     "optw2_model_net_bp_same_trades": S["H-SVIX-2"]["model_net_bp_same_trades"], **dsr}),
                       ("H-SVIX-4", {"model_dependent": "free surface (SVI level) hedge assumed; theta / gamma carry not hedged", **dsr})):
        r = S[hid]
        add(hid, r["verdict"]["verdict"], {"daily": _seg(r["daily"], "IS"), "trade_level": r["trade_level"].get("IS"), "fill": r["fill"].get("IS")},
            {"daily": _seg(r["daily"], "HO"), "trade_level": r["trade_level"].get("HO"), "fill": r["fill"].get("HO")}, {**extra, "tier_3a": r["verdict"]["tier_3a"]})
    d3 = S["D-SVIX-3"]
    strip = lambda x: {k: v for k, v in (x or {}).items() if k not in ("buckets",)}
    add("D-SVIX-3", "inconclusive", strip(d3.get("IS")), strip(d3.get("HO")), {"descriptive": True, "unseen_signal_days": d3.get("unseen_signal_days")}, "bp of underlying per filled trade")
    b = S["H-SVIX-5"]
    p = b["primary_ncap1_wf"]
    add("H-SVIX-5", b["verdict"], {"wf_delta": p.get("delta_IS"), "sharpe_v1c": p.get("sharpe_v1c_IS"), "stream_ret": p.get("stream_ret_IS"), "on_share": p.get("on_share_IS")},
        {"wf_delta": p.get("delta_HO"), "sharpe_v1c": p.get("sharpe_v1c_HO"), "stream_ret": p.get("stream_ret_HO"), "on_share": p.get("on_share_HO")},
        {"gates": p.get("gates"), "corr": p.get("corr"), "corr_lower_tail": p.get("corr_lower_tail"),
         "static_ncap1_delta_IS": b["ncap1_static"].get("delta_IS"), "static_ncap1_delta_HO": b["ncap1_static"].get("delta_HO")},
        "Delta annualised Sharpe of v1c + stream (fixed notional N/CAP = 1) vs v1c, walk-forward gate; paired stationary bootstrap")
    g = S["H-SVIX-6"]
    add("H-SVIX-6", g["verdict"], {"same_sign": g["same_sign_IS"], "median_mean_bp": g["median_IS"], "primary_sign": g["primary_sign"]},
        {"same_sign": g["same_sign_HO"], "median_mean_bp": g["median_HO"]},
        {"grid": {k: {"IS": _seg(v, "IS"), "HO": _seg(v, "HO")} for k, v in g["grid"].items()},
         "reading": "the registered robustness rule is met for the primary's NEGATIVE sign: the loss is not an isolated cell"}, "daily mean net bp per cell (12 cells)")
    # MKOUT
    hd = M["headline"]
    add("H-MKOUT-1", M["H-MKOUT-1"]["verdict"], {h: _seg(hd[h]["net"], "IS") for h in hd}, {h: _seg(hd[h]["net"], "HO") for h in hd},
        {"zero_fee_IS": {h: hd[h]["zero_fee"]["IS"]["mean"] for h in hd}, "zero_fee_HO": {h: hd[h]["zero_fee"]["HO"]["mean"] for h in hd},
         "fee_IS": {h: hd[h]["fee"]["IS"]["mean"] for h in hd}, "coverage": {h: hd[h]["coverage"] for h in hd}, "label": M["label"], "fee_check": M["fee_check"]}, U_MK)
    z = M["H-MKOUT-2"]["stats"]
    add("H-MKOUT-2", M["H-MKOUT-2"]["verdict"], _seg(z, "IS"), _seg(z, "HO"), {"horizon": "1m", "label": M["label"]}, U_MK)
    z = M["H-MKOUT-3"]["stats"]
    add("H-MKOUT-3", M["H-MKOUT-3"]["verdict"], _seg(z, "IS"), _seg(z, "HO"), {"stat": "m_1d - m_1m, prints with both"}, U_MK)
    c = M["H-MKOUT-4"]
    best = sorted(c["cells"].items(), key=lambda kv: -(kv[1]["net"]["IS"]["mean"] or -99))[:3]
    add("H-MKOUT-4", c["verdict"], {"n_cells": len(c["cells"]), "n_cells_pos": c["n_cells_IS_pos"], "best3": {k: _seg(v["net"], "IS") for k, v in best}},
        {"best3": {k: _seg(v["net"], "HO") for k, v in best}}, {"winners": c["winners"], "horizon": "1h"}, U_MK)
    w = M["H-MKOUT-5"]["wls"]
    add("H-MKOUT-5", M["H-MKOUT-5"]["verdict"], w["IS"], w["HO"], {"model": "WLS of per (coin, day, vol state) 1h net markout on normal / high dummies, day-clustered"}, U_MK)
    z = M["H-MKOUT-6"]["stats"]
    add("H-MKOUT-6", M["H-MKOUT-6"]["verdict"], _seg(z, "IS"), _seg(z, "HO"), {"stat": "zero-fee 1h, top-quintile size minus rest"}, U_MK)
    t = M["D-MKOUT-7"]
    pick = lambda s: {k.split("|", 1)[1]: v for k, v in t.items() if k.startswith(s + "|") and (k.endswith("|all") or "|vol_" in k)}
    add("D-MKOUT-7", "inconclusive", pick("IS"), pick("HO"), {"descriptive": True, "full_table": "data/research/svix/mkout_results.json (D-MKOUT-7)", "label": M["label"]},
        "bp of underlying, print-weighted (and amount-weighted _aw)")
    out = SG.OUT / "result_rows.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")
    print(len(rows), "rows ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
