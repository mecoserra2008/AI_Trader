"""TRENDSR verdicts from data/research/trendsr/results.json -> research/hypotheses_results.jsonl (append-only).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendsr.record [--dry]

Writes the appended rows to data/research/trendsr/recorded_rows.jsonl as well (for the temp-index commit).
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.hypotheses import record
from ai_trader.research.trendsr.data import OUT

DATA = "data/research/trendsr/results.json"


def tmpl_is(p: dict, dsr: float | None = None) -> str:
    if p.get("p_pos", 1) < 0.05 and (dsr is None or dsr >= 0.95):
        return "supports"
    if p.get("p_neg", 1) < 0.05:
        return "contradicts"
    return "inconclusive"


def tmpl_ho(is_v: str, p: dict) -> str:
    if is_v == "supports" and p.get("p_pos", 1) < 0.05:
        return "supports"
    if p.get("p_neg", 1) < 0.05:
        return "contradicts"
    return "inconclusive"


def keep(p: dict) -> dict:
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in p.items()
            if k in ("n", "start", "end", "sharpe", "sharpe_log", "ann_ret", "ann_vol", "cagr", "cagr_total", "max_dd", "hac_t",
                     "p_pos", "p_neg", "skew", "sharpe_a", "sharpe_b", "diff", "se", "corr")}


def build(r: dict) -> list[tuple]:
    rows = []
    P = r["perf"]
    d0 = r["dsr_V0_IS"]
    v = tmpl_is(P["V0"]["IS"], d0["dsr"])
    rows.append(("H-TRENDSR-1", "llm_in_sample", v, {**keep(P["V0"]["IS"]), "dsr": round(d0["dsr"], 4), "sr0_ann": round(d0["sr0_ann"], 3),
                 "n_trials": 424, "pbo_grid": round(r["pbo"]["pbo"], 3), "decades": {k: keep(P["V0"][k]) for k in ("2000-2009", "2010-2019", "2020-2026H1")}},
                 "V0 (46 yfinance futures/proxies, cal rolls, 1 tick + USD 2.50/side, next open, USD 100m)"))
    rows.append(("H-TRENDSR-1", "clean_holdout", tmpl_ho(v, P["V0"]["HO"]), keep(P["V0"]["HO"]), "V0 HO 2026-07-01..2026-12-22"))
    for hid, b in (("H-TRENDSR-1b", "B1_longonly"), ("H-TRENDSR-1c", "B2_6040")):
        x = r["bench"][b]
        vi = "supports" if x["IS"]["diff"] > 0 and x["IS"]["p_pos"] < 0.05 else ("contradicts" if x["IS"]["diff"] < 0 and x["IS"]["p_neg"] < 0.05 else "inconclusive")
        vh = "supports" if vi == "supports" and x["HO"]["p_pos"] < 0.05 else ("contradicts" if x["HO"]["diff"] < 0 and x["HO"]["p_neg"] < 0.05 else "inconclusive")
        rows.append((hid, "llm_in_sample", vi, keep(x["IS"]), f"Sharpe(V0) - Sharpe({b}), stationary bootstrap block 20"))
        rows.append((hid, "clean_holdout", vh, keep(x["HO"]), f"Sharpe(V0) - Sharpe({b}) HO, block 10"))
    for hid, a, b in (("H-TRENDSR-2a", "V1_lb0.5", "V2_lb1.5"), ("H-TRENDSR-2b", "V3_cost1.5", "V4_cost2")):
        pa, pb = P[a]["IS"], P[b]["IS"]
        holm_ok = sorted([pa["p_pos"], pb["p_pos"]])
        sup = holm_ok[0] < 0.025 and holm_ok[1] < 0.05
        con = pa["p_neg"] < 0.05 or pb["p_neg"] < 0.05
        vi = "supports" if sup else ("contradicts" if con else "inconclusive")
        weak = a if pa["sharpe"] <= pb["sharpe"] else b
        rows.append((hid, "llm_in_sample", vi, {a: keep(pa), b: keep(pb)}, "Holm over the two variants"))
        rows.append((hid, "clean_holdout", tmpl_ho(vi, P[weak]["HO"]), {weak: keep(P[weak]["HO"])}, f"weaker IS variant {weak}"))
    dec = {k: P["V0"][k] for k in ("2000-2009", "2010-2019", "2020-2026H1")}
    ps = sorted(x["p_pos"] for x in dec.values())
    sup = ps[0] < 0.05 / 3 and ps[1] < 0.05 / 2 and ps[2] < 0.05
    con = any(x["p_neg"] < 0.05 for x in dec.values())
    rows.append(("H-TRENDSR-2c", "llm_in_sample", "supports" if sup else ("contradicts" if con else "inconclusive"),
                 {k: keep(x) for k, x in dec.items()}, "2000-2009 trades from 2005-01 (1280-session warm-up on 2000+ data); Holm over 3"))
    lc = r["live_compare"]
    rho, po = lc["pearson"], lc["ours"]
    v2d = "supports" if rho >= 0.5 and po["p_pos"] < 0.05 else ("contradicts" if rho < 0.2 or po["p_neg"] < 0.05 else "inconclusive")
    rows.append(("H-TRENDSR-2d", "pooled", v2d, {"pearson": round(rho, 3), "spearman": round(lc["spearman"], 3), "weekly_pearson": round(lc["weekly_pearson"], 3),
                 "ours": keep(po), "theirs": keep(lc["theirs"])}, "window 2026-01-05..2026-12-21 vs their published live_returns"))
    cr = r["crypto"]
    for hid, c in (("H-TRENDSR-3a", "X_1d_taker"), ("H-TRENDSR-3b", "X_4h_taker")):
        x = cr[c]
        vi = tmpl_is(x["IS"], x["dsr_IS"])
        mk = c.replace("taker", "maker")
        rows.append((hid, "llm_in_sample", vi, {**keep(x["IS"]), "dsr": round(x["dsr_IS"], 4), "maker": keep(cr[mk]["IS"])}, f"{c}; Sharpe on sqrt(365)"))
        rows.append((hid, "clean_holdout", tmpl_ho(vi, x["HO"]), {**keep(x["HO"]), "maker": keep(cr[mk]["HO"])}, c))
    e = r["etf"]["E1"]
    vi = tmpl_is(e["IS"], e["dsr_IS"])
    rows.append(("H-TRENDSR-3c", "llm_in_sample", vi, {**keep(e["IS"]), "dsr": round(e["dsr_IS"], 4), "cost1.5": keep(r["etf"]["E2_cost1.5"]["IS"])}, "40 XTA ETFs"))
    rows.append(("H-TRENDSR-3c", "clean_holdout", tmpl_ho(vi, e["HO"]), keep(e["HO"]), "40 XTA ETFs"))
    k = r["combine"]["K1"]
    vi = "supports" if k["IS"]["diff"] > 0 and k["IS"]["p_pos"] < 0.05 else ("contradicts" if k["IS"]["diff"] < 0 and k["IS"]["p_neg"] < 0.05 else "inconclusive")
    vh = "supports" if vi == "supports" and k["HO"]["p_pos"] < 0.05 else ("contradicts" if k["HO"]["diff"] < 0 and k["HO"]["p_neg"] < 0.05 else "inconclusive")
    rows.append(("H-TRENDSR-4", "llm_in_sample", vi, {"K1_vs_V0": keep(k["IS"]), "K2_hrp_vs_V0": keep(r["combine"]["K2_hrp"]["IS"]),
                 "K3_erc_vs_V0": keep(r["combine"]["K3_erc"]["IS"]), "corr_V0_X1": round(r["combine"]["corr_V0_X1"], 3)}, "common window 2022-11-29..2026-06-30"))
    rows.append(("H-TRENDSR-4", "clean_holdout", vh, {"K1_vs_V0": keep(k["HO"]), "K2_hrp_vs_V0": keep(r["combine"]["K2_hrp"]["HO"])}, "HO"))
    return rows


def main(dry: bool) -> None:
    r = json.loads((OUT / "results.json").read_text())
    rows = build(r)
    out = []
    for hid, seg, verdict, metrics, note in rows:
        print(hid, seg, verdict)
        if not dry:
            out.append(record(hid, seg, verdict, metrics, note=note, data=DATA))
    if not dry:
        with (OUT / "recorded_rows.jsonl").open("w", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row, default=float) + "\n")


if __name__ == "__main__":
    main("--dry" in sys.argv)
