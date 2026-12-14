"""VOLTF verdicts: the registered success rules of H-VOLTF-1..23 applied to data/research/voltf/eval.json.

`verdicts(ev)` returns {id: {segment: (verdict, metrics)}}; `record_all(ev)` appends them to
research/hypotheses_results.jsonl (run once, under `governor.py lock registry`).
"""

from __future__ import annotations

import math
from typing import Any

from scipy.stats import norm

from ai_trader.research.voltf_eval import holm

HS = ("30m", "1h", "4h", "24h")
FREQS = ("5m", "15m", "1h", "4h")
A = 0.05
DATA = "data/research/voltf/eval.json"


def _ok(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _seg3(is_v: str, ho_v: str, pooled: str) -> dict:
    return {"llm_in_sample": is_v, "clean_holdout": ho_v, "pooled": pooled}


def multi_h(rows_is: list[dict], rows_ho: list[dict], need: int) -> tuple[str, str, str, dict]:
    """DM rows (a better = diff < 0) over horizons; Holm in each segment; support needs `need` passes in both."""
    p_is = holm([r.get("p_less", float("nan")) for r in rows_is])
    p_ho = holm([r.get("p_less", float("nan")) for r in rows_ho])
    pass_is = sum(p < A for p in p_is)
    pass_ho = sum(p < A for p in p_ho)
    rev_is = sum(_ok(r.get("diff")) and r["diff"] > 0 for r in rows_is)
    rev_ho = sum(_ok(r.get("diff")) and r["diff"] > 0 for r in rows_ho)
    v_is = "supports" if pass_is >= need else ("contradicts" if rev_is >= need else "inconclusive")
    v_ho = "supports" if pass_ho >= need else ("contradicts" if rev_ho >= need else "inconclusive")
    pooled = "supports" if v_is == "supports" and v_ho == "supports" else ("contradicts" if rev_is >= need else "inconclusive")
    return v_is, v_ho, pooled, {"holm_is": p_is, "holm_ho": p_ho, "pass_is": pass_is, "pass_ho": pass_ho}


def per_unit(d_is: list[float], p_is_raw: list[float], d_ho: list[float], p_ho_raw: list[float], need: int,
             contra_p_is: list[float]) -> tuple[str, str, str, dict]:
    """Per bar/horizon: supports iff Holm(IS) < A and holdout d > 0 with raw p < A; contradicts iff d < 0 with p < A (IS)."""
    ph = holm(p_is_raw)
    sup = [ph[i] < A and _ok(d_ho[i]) and d_ho[i] > 0 and p_ho_raw[i] < A for i in range(len(ph))]
    con = [_ok(d_is[i]) and d_is[i] < 0 and contra_p_is[i] < A for i in range(len(ph))]
    is_sup = sum(p < A for p in ph)
    ho_sup = sum(_ok(d_ho[i]) and d_ho[i] > 0 and p_ho_raw[i] < A for i in range(len(ph)))
    ho_con = sum(_ok(d_ho[i]) and d_ho[i] < 0 for i in range(len(ph)))
    v_is = "supports" if is_sup >= need else ("contradicts" if sum(con) >= need else "inconclusive")
    v_ho = "supports" if ho_sup >= need else ("contradicts" if ho_con >= need else "inconclusive")
    pooled = "supports" if sum(sup) >= need else ("contradicts" if sum(con) >= need else "inconclusive")
    return v_is, v_ho, pooled, {"holm_is": ph, "unit_support": sup, "unit_contra": con}


def verdicts(ev: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    s1 = ev["stage1"]
    IS, HO = "llm_in_sample", "clean_holdout"

    def dmrows(key: str, seg: str, sub: str = "dm") -> list[dict]:
        return [s1[h][seg][sub][key] if h in s1 and seg in s1[h] else {} for h in HS]

    for hid, key in (("H-VOLTF-1", "M2_vs_M0"), ("H-VOLTF-2", "M3_vs_M2"), ("H-VOLTF-4", "M4_vs_M3")):
        a, b, c, m = multi_h(dmrows(key, IS), dmrows(key, HO), 3)
        m["dm_is"], m["dm_ho"] = dmrows(key, IS), dmrows(key, HO)
        out[hid] = {"v": _seg3(a, b, c), "m": m}
    g_is = [s1[h][IS]["garch_d8"][f"M2_vs_{s1[h]['garch_pick']}"] for h in HS]
    g_ho = [s1[h][HO]["garch_d8"][f"M2_vs_{s1[h]['garch_pick']}"] for h in HS]
    a, b, c, m = multi_h(g_is, g_ho, 3)
    m.update({"picks": [s1[h]["garch_pick"] for h in HS], "dm_is": g_is, "dm_ho": g_ho})
    out["H-VOLTF-3"] = {"v": _seg3(a, b, c), "m": m}

    # probability models: lower log loss = better; d = loss(new) - loss(old) < 0
    for hid, key, need in (("H-VOLTF-5", "P2_vs_P1", 2), ("H-VOLTF-6", "P1_vs_P0", 3)):
        ri = [s1[h][IS]["prob"][key] for h in HS]
        rh = [s1[h][HO]["prob"][key] for h in HS]
        # transform to "d > 0 is good"
        d_is = [-r.get("diff", float("nan")) for r in ri]
        d_ho = [-r.get("diff", float("nan")) for r in rh]
        p_is = [r.get("p_less", float("nan")) for r in ri]
        p_ho = [r.get("p_less", float("nan")) for r in rh]
        con_p = [1 - p if _ok(p) else float("nan") for p in p_is]
        a, b, c, m = per_unit(d_is, p_is, d_ho, p_ho, need, con_p)
        m.update({"is": ri, "ho": rh})
        out[hid] = {"v": _seg3(a, b, c), "m": m}

    G = ev["grid"]
    g4 = G["4h"]
    is_, ho = g4[IS]["U"], g4[HO]["U"]
    v_is = "supports" if is_["p_gt0"] < A else ("contradicts" if is_["p_lt0"] < A else "inconclusive")
    v_ho = "supports" if ho["p_gt0"] < A else ("contradicts" if ho["p_lt0"] < A else "inconclusive")
    out["H-VOLTF-7"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")),
                        "m": {"is": is_, "ho": ho}}
    sh = [(G[f][IS]["U"], G[f][HO]["U"]) for f in ("5m", "15m")]
    v_is = "supports" if all(a_["p_lt0"] < A for a_, _ in sh) else ("contradicts" if any(a_["p_gt0"] < A for a_, _ in sh) else "inconclusive")
    v_ho = "supports" if all(b_["p_lt0"] < A for _, b_ in sh) else ("contradicts" if any(b_["p_gt0"] < A for _, b_ in sh) else "inconclusive")
    out["H-VOLTF-8"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")),
                        "m": {"5m": sh[0], "15m": sh[1]}}

    def gate_block(rows_is: list[dict], rows_ho: list[dict], need: int, dkey: str = "diff") -> tuple[str, str, str, dict]:
        d_is = [r.get(dkey, float("nan")) for r in rows_is]
        d_ho = [r.get(dkey, float("nan")) for r in rows_ho]
        return per_unit(d_is, [r.get("p_gt0", float("nan")) for r in rows_is], d_ho, [r.get("p_gt0", float("nan")) for r in rows_ho], need,
                        [1 - r.get("p_gt0", float("nan")) if _ok(r.get("p_gt0")) else float("nan") for r in rows_is])

    ri = [G[f][IS]["cond_50"] for f in FREQS]
    rh = [G[f][HO]["cond_50"] for f in FREQS]
    a, b, c, m = gate_block(ri, rh, 2)
    m.update({"is": dict(zip(FREQS, ri, strict=True)), "ho": dict(zip(FREQS, rh, strict=True))})
    out["H-VOLTF-9"] = {"v": _seg3(a, b, c), "m": m}
    ri = [G[f][IS]["sr_G50_vs_U"] for f in FREQS]
    rh = [G[f][HO]["sr_G50_vs_U"] for f in FREQS]
    a, b, c, m = gate_block(ri, rh, 2, "diff_ann")
    m.update({"is": dict(zip(FREQS, ri, strict=True)), "ho": dict(zip(FREQS, rh, strict=True))})
    out["H-VOLTF-10"] = {"v": _seg3(a, b, c), "m": m}
    GT = ev.get("grid_T", {})
    if GT:
        fts = [f for f in ("1h", "4h") if f in GT]
        ri = [GT[f].get(IS, {}).get("cond_50", {}) for f in fts]
        rh = [GT[f].get(HO, {}).get("cond_50", {}) for f in fts]
        days_is = [GT[f].get(IS, {}).get("days", 0) for f in fts]
        a, b, c, m = gate_block(ri, rh, 1)
        if min(days_is or [0]) < 60:     # registered: in-sample inconclusive by construction (T 4h has no 24 h gate at all)
            a, c = "inconclusive", "inconclusive"
        m.update({"is": dict(zip(fts, ri, strict=True)), "ho": dict(zip(fts, rh, strict=True)), "days_is": days_is})
        out["H-VOLTF-11"] = {"v": _seg3(a, b, c), "m": m}

    sp = ev["spec"]
    rows = []
    for hid, sig, key in (("H-VOLTF-12", "zoo_ew", "G50"), ("H-VOLTF-13", "tsmom_30d", "G50"), ("H-VOLTF-14", "zoo_ew", "H50")):
        if key == "H50":
            ri, rh = sp[sig][IS]["sr_H50_vs_U"], sp[sig][HO]["sr_H50_vs_U"]
            rows.append((hid, ri.get("diff_ann"), ri.get("p_gt0"), rh.get("diff_ann"), rh.get("p_gt0"), {"is": ri, "ho": rh,
                         "mean_is": sp[sig][IS]["paired"]["H50"], "mean_ho": sp[sig][HO]["paired"]["H50"]}))
        else:
            ri, rh = sp[sig][IS]["paired"][key], sp[sig][HO]["paired"][key]
            pi = 1 - norm.cdf(ri["t"]) if _ok(ri.get("t")) else float("nan")
            ph = 1 - norm.cdf(rh["t"]) if _ok(rh.get("t")) else float("nan")
            rows.append((hid, ri["diff"], pi, rh["diff"], ph, {"is": ri, "ho": rh, "cond_is": sp[sig][IS]["cond_50"], "cond_ho": sp[sig][HO]["cond_50"]}))
    ph_ = holm([r[2] for r in rows])
    for (hid, di, pi, dh, phh, m), pH in zip(rows, ph_, strict=True):
        v_is = "supports" if pH < A else ("contradicts" if _ok(di) and di < 0 and _ok(pi) and (1 - pi) < A else "inconclusive")
        v_ho = "supports" if _ok(dh) and dh > 0 and _ok(phh) and phh < A else ("contradicts" if _ok(dh) and dh < 0 else "inconclusive")
        pooled = "supports" if v_is == "supports" and v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")
        m["holm_is"] = pH
        out[hid] = {"v": _seg3(v_is, v_ho, pooled), "m": m}

    br = ev["brk"]
    def brk_v(seg: str) -> tuple[str, dict]:
        d, g = br[seg]["G50_vs_U"], br[seg]["G50"]
        if d["p_gt0"] < A and g["p_gt0"] < A:
            return "supports", {"diff": d, "G50": g}
        if d["p_lt0"] < A:
            return "contradicts", {"diff": d, "G50": g}
        return "inconclusive", {"diff": d, "G50": g}
    a, ma = brk_v(IS)
    b, mb = brk_v(HO)
    out["H-VOLTF-15"] = {"v": _seg3(a, b, "supports" if a == b == "supports" else ("contradicts" if a == "contradicts" else "inconclusive")),
                         "m": {"is": ma, "ho": mb, "U_is": br[IS]["U"], "U_ho": br[HO]["U"]}}

    dv = ev["dvol"]
    ti = [dv[s][IS]["t_p"] for s in ("BTCUSDT", "ETHUSDT") if IS in dv[s]]
    th = [dv[s][HO]["t_p"] for s in ("BTCUSDT", "ETHUSDT") if HO in dv[s]]
    v_is = "supports" if len(ti) == 2 and all(1 - norm.cdf(t) < A for t in ti) else ("contradicts" if len(ti) == 2 and all(norm.cdf(t) < A for t in ti) else "inconclusive")
    z_h = sum(th) / math.sqrt(len(th)) if th else float("nan")
    v_ho = "supports" if _ok(z_h) and 1 - norm.cdf(z_h) < A else ("contradicts" if _ok(z_h) and z_h < 0 else "inconclusive")
    out["H-VOLTF-16"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")),
                         "m": {"dvol": dv, "stouffer_holdout": z_h}}

    va = ev["validation"]
    cp, best = va["cpcv"], va["best"]
    ok_is = cp["median"] > 0 and cp["n_pos"] >= 7
    v_ho = "supports" if best["holdout_p_gt0"] < A else ("contradicts" if best["holdout_sr_ann"] < 0 else "inconclusive")
    out["H-VOLTF-17"] = {"v": _seg3("supports" if ok_is else ("contradicts" if cp["median"] < 0 else "inconclusive"), v_ho,
                                    "supports" if ok_is and v_ho == "supports" else ("contradicts" if cp["median"] < 0 else "inconclusive")),
                         "m": {"cpcv": {k: v for k, v in cp.items() if k != "picks"}, "kfold": {k: v for k, v in va["kfold"].items() if k != "picks"},
                               "holdout_best": {k: best[k] for k in ("name", "holdout_sr_ann", "holdout_p_gt0")}}}
    pbo = va["pbo"]["pbo"]
    v = "supports" if pbo < 0.5 else "contradicts"
    out["H-VOLTF-18"] = {"v": {"llm_in_sample": v, "pooled": v}, "m": va["pbo"]}
    dsr = best["dsr_840"]["dsr"]
    v_is = "supports" if dsr > 0.95 else ("contradicts" if dsr < 0.5 else "inconclusive")
    out["H-VOLTF-19"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")),
                         "m": best}
    spa = va["spa"]
    v_is = "supports" if spa["p_spa"] < A else ("contradicts" if spa["p_spa"] > 0.5 else "inconclusive")
    hb = spa["holdout_best"]
    v_ho = "supports" if _ok(hb["p_gt0"]) and hb["p_gt0"] < A else ("contradicts" if _ok(hb["mean"]) and hb["mean"] < 0 else "inconclusive")
    out["H-VOLTF-20"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")), "m": spa}
    mf = va["meta_filter"]
    mi, mh = mf.get(IS, {}), mf.get(HO, {})
    if mi:
        ok = mi["p_random"] < A and mi["paired"]["p_gt0"] < A
        con = mi["sr_filtered_ann"] < mi["random_median_ann"]
        v_is = "supports" if ok else ("contradicts" if con else "inconclusive")
    else:
        v_is = "inconclusive"
    v_ho = "inconclusive"
    if mh:
        v_ho = "supports" if mh["paired"]["diff_ann"] > 0 and mh["paired"]["p_gt0"] < A else ("contradicts" if mh["paired"]["diff_ann"] < 0 else "inconclusive")
    out["H-VOLTF-21"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")),
                         "m": {"is": mi, "ho": mh}}
    stb = va["stability"]
    ok = stb["p_modal"] < A and stb["spearman_mean"] >= 0.3
    v = "supports" if ok else ("contradicts" if stb["spearman_mean"] <= 0 else "inconclusive")
    out["H-VOLTF-22"] = {"v": {"llm_in_sample": v, "pooled": v}, "m": stb}
    wf = va["wf"]
    ok_is = wf["p_gt0"] < A and wf["vs_ew"]["p_gt0"] < A
    v_is = "supports" if ok_is else ("contradicts" if wf["oos_sr_ann"] < 0 else "inconclusive")
    v_ho = "supports" if _ok(wf["holdout_p_gt0"]) and wf["holdout_p_gt0"] < A else ("contradicts" if wf["holdout_sr_ann"] < 0 else "inconclusive")
    out["H-VOLTF-23"] = {"v": _seg3(v_is, v_ho, "supports" if v_is == v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")),
                         "m": wf}
    return out


NOTES = {
    "H-VOLTF-2": "M3 carries a feature flaw found after the run: log(semivariance + 1e-14) is -32 when a 30 m / 1 h window has no up (or no down) 5 m move (~1.2% of 30 m windows), producing QLIKE outliers; verdict kept as registered (diary mistake entry).",
    "H-VOLTF-9": "Mechanism (exploratory): bars with p > 0.5 have ~25% lower sigma_bar (BTC 5m median 0.00091 vs 0.00122), so the fixed 10.8 bp cost is a larger share of R (0.23 vs 0.18 R); the gate selects quiet bars where costs bite harder.",
    "H-VOLTF-10": "MECHANICAL: G50 trades ~2/3 as often as U, and less trading of a losing stream is less negative. Control: the anti gate A50 beats U by MORE (5m IS +5.8 vs G50 +1.6 ann SR) and G50 - A50 is negative (5m t -7.1, 15m t -5.0); at 4h G50 - A50 = -0.0004 R (t -0.03). No gate information.",
    "H-VOLTF-17": "MECHANICAL: the universe mixes cost-dominated 5m-1h configs with 4h configs; every CPCV pick is a 4h config. 4h-only exploratory: CPCV median path SR +0.96 (9/9 > 0) mirrors the EW 4h grid (+0.78 ann SR), anchored WF OOS SR -0.20 vs EW +0.89.",
    "H-VOLTF-18": "MECHANICAL (see H-VOLTF-17): PBO 0.0 because 4h dominates 5m in every split. 4h-only exploratory PBO = 0.44.",
    "H-VOLTF-19": "DSR uses the cross-config Sharpe variance of a universe spanning -31 to +1.5 ann SR (SR0 34.8 ann); 4h-only exploratory DSR = 0.16 (N = 210), 0.007 (N = 3,202).",
    "H-VOLTF-20": "MECHANICAL: d = G50 - U daily sum R is positive wherever U loses because G50 trades less. 4h-only exploratory SPA p = 0.34 (RC 0.10); G50 vs A50 mean R difference is negative at 5m/15m and ~0 at 1h/4h.",
    "H-VOLTF-21": "MECHANICAL in-sample: the filter keeps the 4h configs (trade share 0.6%) against an EW dominated by 5m losers. 4h-only exploratory meta-filter HURTS: IS SR 1.18 vs 1.54 (random-filter p 0.94), holdout -0.30 vs +1.22.",
    "H-VOLTF-22": "MECHANICAL: lookback 100 wins almost every cell because it trades least (cost ranking), and cost ranks are stable year to year; this is not evidence of a stable trend edge.",
    "H-VOLTF-23": "Holdout pick 4h|ZLEMA_PMA_100|G50: SR +1.40 ann (p 0.26). 4h-only exploratory WF OOS SR -0.20.",
}


def record_all(ev: dict) -> list[dict]:
    from ai_trader.research.hypotheses import record

    rows = []
    for hid, d in verdicts(ev).items():
        note = "VOLTF 2026-12-13 (agent VOLTF); 3,202 trading configs counted. " + NOTES.get(hid, "")
        for seg, v in d["v"].items():
            rows.append(record(hid, seg, v, d["m"], note=note.strip(), data=DATA))
    return rows
