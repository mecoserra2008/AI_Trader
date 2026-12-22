"""COTX: verdicts per the registered rules (H-COTX-1..9), result rows, CSV tables for the report.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cotx_report tables
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py lock results -- \
        .venv/Scripts/python.exe -m ai_trader.research.cotx_report record
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ai_trader.research.cotx_books import REP
from ai_trader.research.cotx_data import HORIZONS, OUT
from ai_trader.research.cotx_stats import CLASSES, holm

N_COTX = 250
DATA = "data/research/cotx/ (stage1.json, stage2.json, stage3.json, panel.parquet)"


def load() -> tuple[dict, dict, dict]:
    s1 = json.loads((OUT / "stage1.json").read_text())
    s2 = json.loads((OUT / "stage2.json").read_text())
    s3 = json.loads((OUT / "stage3.json").read_text()) if (OUT / "stage3.json").exists() else {}
    return s1, s2, s3


def co(c: dict, f: str) -> dict:
    return (c or {}).get("coef", {}).get(f) or {}


def fmb_ho(feat: str, h: int) -> dict:
    """Small-T robust holdout check: per-date cross-sectional slopes, HAC mean, t with T-1 df."""
    p = pd.read_parquet(OUT / "panel.parquet")
    p = p[(p.cls != "crypto") & (p[f"seg{h}"] == "clean_holdout")].dropna(subset=[f"y{h}", feat])
    bs = [sm.OLS(g[f"y{h}"].to_numpy(), sm.add_constant(g[feat].to_numpy())).fit().params[1]
          for _, g in p.groupby("report") if len(g) >= 8 and g[feat].std() > 0]
    b = np.array(bs)
    if len(b) < 8:
        return {"T": int(len(b))}
    r = sm.OLS(b, np.ones(len(b))).fit(cov_type="HAC", cov_kwds={"maxlags": math.ceil(h / 5)})
    t = float(r.tvalues[0])
    return {"T": int(len(b)), "mean_slope": float(b.mean()), "t": t, "p_two": float(2 * stats.t.sf(abs(t), len(b) - 1)),
            "p_neg": float(stats.t.cdf(t, len(b) - 1)), "p_pos": float(stats.t.sf(t, len(b) - 1))}


def ho_date_t(name: str, h: int) -> dict:
    """Holdout test of a book: per-report-date mean R, HAC t (lag ceil(h/5)), t distribution with T-1 df."""
    t = pd.read_csv(REP / f"trades_{name}.csv").dropna(subset=["R"])
    t = t[t[f"seg{h}"] == "clean_holdout"]
    d = t.groupby("report").R.mean()
    if len(d) < 8:
        return {"T": int(len(d))}
    r = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": math.ceil(h / 5)})
    tt = float(r.tvalues[0])
    return {"T": int(len(d)), "n_trades": int(len(t)), "mean": float(d.mean()), "t": tt, "p_pos": float(stats.t.sf(tt, len(d) - 1))}


# ------------------------------------------------------------------------------------------------------------ tables
def class_map(s1: dict) -> pd.DataFrame:
    rows = []
    for feat in ("L", "D1", "D4", "X", "HL"):
        cells = [(c, h) for c in CLASSES for h in HORIZONS]
        ps = [co(s1["cells"][f"{feat}|h{h}|{c}"]["IS"], feat).get("p", 1.0) for c, h in cells]
        adj = holm(ps)
        for (c, h), p_, a in zip(cells, ps, adj):
            cc = s1["cells"][f"{feat}|h{h}|{c}"]
            e = co(cc["IS"], feat)
            rb = cc["IS"].get("robust", {})
            lab = "none"
            if a < 0.05:
                lab = "FOLLOW" if e["est"] > 0 else "FADE"
            elif p_ < 0.05:
                lab = "lean follow" if e["est"] > 0 else "lean fade"
            rows.append({"feature": feat, "class": c, "h": h, "slope_IS": e.get("est"), "t_IS": e.get("t"), "p_IS": p_, "p_holm28": a,
                         "huber_t": rb.get("huber", {}).get(feat, {}).get("t"), "lad_t": rb.get("lad", {}).get(feat, {}).get("t"),
                         "slope_WF2016": co(cc["WF_2016_2026H1"], feat).get("est"), "t_WF2016": co(cc["WF_2016_2026H1"], feat).get("t"),
                         "slope_2006_2015": co(cc["P1_2006_2015"], feat).get("est"), "t_2006_2015": co(cc["P1_2006_2015"], feat).get("t"),
                         "slope_HO": co(cc["HO"], feat).get("est"), "t_HO_DK": co(cc["HO"], feat).get("t"),
                         "n_IS": cc["IS"].get("n"), "n_HO": cc["HO"].get("n"), "label": lab})
    return pd.DataFrame(rows)


def inst_map(s1: dict) -> pd.DataFrame:
    rows = []
    for key, recs in s1["per_instrument"].items():
        feat, h = key.split("|")
        for r in recs:
            rows.append({"feature": feat, "h": int(h[1:]), **{k: r[k] for k in ("ticker", "cls", "b", "se", "t", "p", "b_eb", "w_eb", "n")}})
    d = pd.DataFrame(rows)
    d["p_holm_within_feature"] = np.nan
    for feat, g in d.groupby("feature"):
        d.loc[g.index, "p_holm_within_feature"] = holm(g.p.tolist())
    d["label"] = np.where(d.p_holm_within_feature < 0.05, np.where(d.b > 0, "FOLLOW", "FADE"),
                          np.where(d.p < 0.05, np.where(d.b > 0, "lean follow", "lean fade"), "none"))
    return d


def books_table(s2: dict) -> pd.DataFrame:
    rows = []
    for n, r in s2["books"].items():
        if n.startswith("_"):
            continue
        g = lambda seg, k: r.get(seg, {}).get(k)  # noqa: E731
        rows.append({"book": n, "n_IS": g("llm_in_sample", "n"), "meanR_IS": g("llm_in_sample", "mean_R"), "p_pos_IS": g("llm_in_sample", "p_pos"),
                     "meanR_WF": g("WF", "mean_R"), "p_pos_WF": g("WF", "p_pos"), "n_HO": g("clean_holdout", "n"),
                     "meanR_HO": g("clean_holdout", "mean_R"), "p_pos_HO": g("clean_holdout", "p_pos"),
                     "meanR_1.5x": g("S-1.5x", "mean_R"), "meanR_fri": g("S-fri", "mean_R"), "meanR_etf": g("V-etf", "mean_R"),
                     "sharpe_IS": r["daily_IS"].get("sharpe"), "hac_t_IS": r["daily_IS"].get("hac_t"), "sharpe_WF": r["daily_WF"].get("sharpe"),
                     "sharpe_HO": r["daily_HO"].get("sharpe"), "ann_vol_IS": r["daily_IS"].get("ann_vol"), "dsr": r.get("dsr", {}).get("dsr"),
                     "holm_p_pos_IS": r.get("holm_p_pos_IS"), "holm_p_neg_IS": r.get("holm_p_neg_IS")})
    return pd.DataFrame(rows)


def pairs_table(s2: dict) -> pd.DataFrame:
    P = s2["pairs"]
    rows = []
    for key, c in P["cells"].items():
        pr, h = key.split("|")
        row = {"pair": pr, "h": int(h[1:]), "n_IS": c["IS"].get("n"), "r2_IS": c["IS"].get("r2")}
        for ft in ("dL", "dD4", "value", "mom"):
            row[f"{ft}_est"] = co(c["IS"], ft).get("est")
            row[f"{ft}_t"] = co(c["IS"], ft).get("t")
            row[f"{ft}_t_WF"] = co(c.get("WF", {}), ft).get("t")
            row[f"{ft}_t_HO"] = co(c.get("HO", {}), ft).get("t")
            row[f"{ft}_huber_t"] = c["IS"].get("huber_t", {}).get(ft)
        row["dL_p_holm96"] = P["holm96"].get(f"{key}|dL", {}).get("p_holm")
        row["dD4_p_holm96"] = P["holm96"].get(f"{key}|dD4", {}).get("p_holm")
        b = P["books"].get(key, {})
        row["book_meanR_IS"] = b.get("llm_in_sample", {}).get("mean_R")
        row["book_meanR_WF"] = b.get("WF", {}).get("mean_R")
        row["book_p_pos_WF"] = b.get("WF", {}).get("p_pos")
        row["book_n_HO"] = b.get("clean_holdout", {}).get("n")
        row["book_meanR_HO"] = b.get("clean_holdout", {}).get("mean_R")
        row["book_dsr"] = b.get("dsr", {}).get("dsr")
        rows.append(row)
    return pd.DataFrame(rows)


def prob_table(s3: dict) -> pd.DataFrame:
    rows = []
    for part in ("H8", "H9"):
        for key, sc in s3.get(part, {}).items():
            for seg in ("WF", "HO"):
                r = sc.get(seg, {})
                for mk, v in r.items():
                    if isinstance(v, dict) and "rps" in v:
                        rows.append({"part": part, "spec": key, "seg": seg, "model": mk, "n": r.get("n"), "rps": v["rps"], "ref_rps": r.get("ref_rps"),
                                     "rps_skill": v["dm_rps"].get("skill"), "dm_t": v["dm_rps"].get("t"), "dm_p": v["dm_rps"].get("p_one_sided"),
                                     "log_gain": v["dm_log"].get("mean_gain"), "dm_log_t": v["dm_log"].get("t"),
                                     "ece_top": v.get("reliability_top", {}).get("ece"), "slope_top": v.get("reliability_top", {}).get("slope")})
                    if isinstance(v, dict) and "pinball" in v:
                        rows.append({"part": part, "spec": key, "seg": seg, "model": "qr", "n": r.get("n"), "pinball": v["pinball"],
                                     "ref_pinball": r.get("ref_pinball"), "pin_skill": v["dm"].get("skill"), "dm_t": v["dm"].get("t"),
                                     "dm_p": v["dm"].get("p_one_sided"), "coverage": json.dumps([round(x, 3) for x in v["coverage"]])})
                vs = sc.get("vs_OWN", {}).get(seg)
                if vs:
                    rows.append({"part": part, "spec": key, "seg": seg, "model": "vs_OWN ologit RPS", "dm_t": vs["ologit_rps_vs_OWN"].get("t"),
                                 "dm_p": vs["ologit_rps_vs_OWN"].get("p_one_sided"), "rps_skill": vs["ologit_rps_vs_OWN"].get("skill")})
                    rows.append({"part": part, "spec": key, "seg": seg, "model": "vs_OWN QR pinball", "dm_t": vs["qr_pinball_vs_OWN"].get("t"),
                                 "dm_p": vs["qr_pinball_vs_OWN"].get("p_one_sided"), "pin_skill": vs["qr_pinball_vs_OWN"].get("skill")})
    return pd.DataFrame(rows)


def tables() -> None:
    s1, s2, s3 = load()
    REP.mkdir(parents=True, exist_ok=True)
    class_map(s1).round(5).to_csv(REP / "class_map.csv", index=False)
    inst_map(s1).round(5).to_csv(REP / "instrument_slopes.csv", index=False)
    books_table(s2).round(5).to_csv(REP / "books_summary.csv", index=False)
    pairs_table(s2).round(5).to_csv(REP / "pairs_summary.csv", index=False)
    if s3:
        prob_table(s3).round(5).to_csv(REP / "prob_summary.csv", index=False)
    print("tables written to", REP)


# ------------------------------------------------------------------------------------------------------------ verdicts
def verdicts() -> list[tuple[str, str, str, dict, str]]:
    s1, s2, s3 = load()
    C = s1["cells"]
    out = []

    def pooled(feat, hs):
        res = {}
        for h in HORIZONS:
            c = C[f"{feat}|h{h}|all"]
            e = co(c["IS"], feat)
            rb = c["IS"].get("robust", {})
            res[h] = {"est": e.get("est"), "t": e.get("t"), "p": e.get("p"), "huber_t": rb.get("huber", {}).get(feat, {}).get("t"),
                      "lad_t": rb.get("lad", {}).get(feat, {}).get("t"), "n": c["IS"].get("n"), "T": c["IS"].get("T"),
                      "WF_est": co(c["WF_2016_2026H1"], feat).get("est"), "WF_t": co(c["WF_2016_2026H1"], feat).get("t"),
                      "P1_est": co(c["P1_2006_2015"], feat).get("est"), "P1_t": co(c["P1_2006_2015"], feat).get("t"),
                      "HO_est": co(c["HO"], feat).get("est"), "HO_t_DK": co(c["HO"], feat).get("t"), "HO_n": c["HO"].get("n")}
        adj = holm([res[h]["p"] for h in HORIZONS])
        for h, a in zip(HORIZONS, adj):
            res[h]["p_holm4"] = a
        return res

    cm = class_map(s1)
    lab = lambda feat: cm[cm.feature == feat][["class", "h", "slope_IS", "t_IS", "p_holm28", "label"]].round(4).to_dict(orient="records")  # noqa: E731

    # H-COTX-1
    r = pooled("L", HORIZONS)
    sup = any(r[h]["est"] > 0 and r[h]["p_holm4"] < 0.05 and (r[h]["huber_t"] or 0) > 0 and (r[h]["lad_t"] or 0) > 0 for h in (10, 21))
    con = any(r[h]["est"] < 0 and r[h]["p_holm4"] < 0.05 for h in (10, 21))
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    ho = {h: fmb_ho("L", h) for h in HORIZONS}
    hov = "supports" if any(r[h]["HO_est"] and r[h]["HO_est"] > 0 and ho[h].get("p_pos", 1) < 0.05 for h in (10, 21)) else "inconclusive"
    m = {"pooled": r, "class_map": lab("L"), "dk_lag_rule": "max(ceil(h/5)+1, floor(4(T/100)^(2/9)))", "n_trials": N_COTX}
    out.append(("H-COTX-1", "llm_in_sample", v, m, "pooled FE DK slope of y_h on L156 ~0 at every h; no class cell survives Holm(28)"))
    out.append(("H-COTX-1", "clean_holdout", hov, {"pooled_DK": {h: {k: r[h][k] for k in ("HO_est", "HO_t_DK", "HO_n")} for h in HORIZONS},
                                                  "fmb_small_T": ho, "n_trials": N_COTX},
                "HO ~20-24 weekly reports; DK with T~20 over-rejects, the per-date (Fama-MacBeth) t with T-1 df is the HO test used"))
    # H-COTX-2
    r1, r4 = pooled("D1", HORIZONS), pooled("D4", HORIZONS)
    cells = [(f, h, rr[h]) for f, rr in (("D1", r1), ("D4", r4)) for h in HORIZONS]
    adj = holm([c[2]["p"] for c in cells])
    sup = any(c[2]["est"] < 0 and a < 0.05 and c[1] <= 10 and (c[2]["huber_t"] or 0) < 0 and (c[2]["lad_t"] or 0) < 0 for c, a in zip(cells, adj))
    con = any(c[2]["est"] > 0 and a < 0.05 and c[1] <= 10 for c, a in zip(cells, adj))
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    holm8 = {f"{c[0]}|h{c[1]}": a for c, a in zip(cells, adj)}
    out.append(("H-COTX-2", "llm_in_sample", v, {"D1": r1, "D4": r4, "holm8": holm8, "class_map_D1": lab("D1"), "class_map_D4": lab("D4"),
                                                 "joint_L_D4": {k: s1["joint"][k]["IS"].get("coef") for k in s1["joint"] if k.startswith("L+D4|")},
                                                 "fri_entry_sensitivity": {k: s1["variants"][k]["S-fri"] for k in ("D1|h3|all", "D4|h3|all", "D4|h5|all")},
                                                 "n_trials": N_COTX},
                "changes do not reverse at the base (Monday-close) entry; with the look-ahead-borderline Friday-close entry D1/D4 h3 are -2.4/-2.0 t: the KRT reversal, if any, is over before a tradable entry"))
    ho = {f"{f}|h{h}": fmb_ho(f, h) for f in ("D1", "D4") for h in (3, 5, 10)}
    hov = "supports" if any(v_.get("mean_slope", 0) < 0 and v_.get("p_neg", 1) < 0.05 for v_ in ho.values()) else "inconclusive"
    out.append(("H-COTX-2", "clean_holdout", hov, {"fmb_small_T": ho, "pooled_DK": {f"D4|h{h}": {k: r4[h][k] for k in ("HO_est", "HO_t_DK", "HO_n")} for h in HORIZONS}, "n_trials": N_COTX}, ""))
    # H-COTX-3
    r = pooled("X", HORIZONS)
    sup = any(r[h]["est"] < 0 and r[h]["p_holm4"] < 0.05 and (r[h]["huber_t"] or 0) < 0 and (r[h]["lad_t"] or 0) < 0 for h in (10, 21))
    con = any(r[h]["est"] > 0 and r[h]["p_holm4"] < 0.05 for h in (10, 21))
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    out.append(("H-COTX-3", "llm_in_sample", v, {"pooled": r, "extremes_cond_means": s1["extremes"], "class_map": lab("X"), "n_trials": N_COTX},
                "COT-index extremes: IS slope slightly positive (not contrarian), n.s."))
    ho = {h: fmb_ho("X", h) for h in HORIZONS}
    hov = "supports" if any(r[h]["HO_est"] and r[h]["HO_est"] < 0 and ho[h].get("p_neg", 1) < 0.05 for h in (10, 21)) else "inconclusive"
    out.append(("H-COTX-3", "clean_holdout", hov, {"pooled_DK": {h: {k: r[h][k] for k in ("HO_est", "HO_t_DK", "HO_n")} for h in HORIZONS},
                                                  "fmb_small_T": ho, "n_trials": N_COTX},
                "DK HO t -2.75 (h10) / -1.77 (h21) do not survive the small-T per-date test (p 0.08 / 0.33): recorded inconclusive"))
    # H-COTX-4
    j = {h: s1["joint"][f"L+HL|h{h}"] for h in HORIZONS}
    rH = pooled("HL", HORIZONS)
    part = {h: co(j[h]["IS"], "HL") for h in HORIZONS}
    adj = holm([part[h]["p"] for h in HORIZONS])
    opp = all(np.sign(rH[h]["est"]) != np.sign(pooled("L", HORIZONS)[h]["est"]) for h in (10, 21))
    sup = any(a < 0.05 for h, a in zip(HORIZONS, adj) if h in (10, 21)) and opp
    con = all(abs(part[h]["t"]) < 1 for h in (10, 21))
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    out.append(("H-COTX-4", "llm_in_sample", v, {"simple_HL": rH, "partial_HL_in_L+HL": part, "holm4": dict(zip(HORIZONS, adj)),
                                                 "corr_L_HL": {h: j[h]["corr"] for h in (5, 21)}, "vif": {h: j[h]["vif"] for h in HORIZONS},
                                                 "class_map": lab("HL"), "n_trials": N_COTX},
                "hedger level is the mirror (simple slope opposite sign to L) but carries no partial information: |t| < 1 at h10 and h21"))
    out.append(("H-COTX-4", "clean_holdout", "inconclusive", {"partial_HL_HO_DK": {h: co(j[h]["HO"], "HL") for h in HORIZONS},
                                                              "fmb_small_T_HL": {h: fmb_ho("HL", h) for h in HORIZONS}, "n_trials": N_COTX},
                "HO partial HL slope is positive (opposite to the IS simple-slope direction); DK HO with T~20 unreliable"))
    # H-COTX-5
    het = s1["heterogeneity"]
    cells5 = ["L|h5", "L|h21", "D4|h5", "D4|h21"]
    pd_ = [het[c]["delta_p"] for c in cells5]
    adj = holm(pd_)
    sup = sum(a < 0.05 for a in adj) >= 2
    con = all(p_ > 0.10 for p_ in pd_)
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    out.append(("H-COTX-5", "llm_in_sample", v, {"heterogeneity": {c: het[c] for c in het}, "delta_holm4": dict(zip(cells5, adj)),
                                                 "intercept_fe": {k: {kk: vv for kk, vv in s1["intercept_fe"][k].items() if kk != "means"} for k in s1["intercept_fe"]},
                                                 "n_trials": N_COTX},
                "(a) no detectable slope heterogeneity (delta p 0.15-0.63); instrument INTERCEPTS (average vol-adjusted drift) differ (h21 chi2 p 0.002); slopes ~0 everywhere"))
    pe = s1["persistence"]["h21"]
    signs = [np.sign(pe["by_period_G_L"][k]["est"]) for k in ("P0_2000_2005", "P1_2006_2015", "P2_2016_2026H1")]
    vb = "supports" if (pe["wald_p"] >= 0.05 and len(set(signs)) == 1) else ("contradicts" if pe["wald_p"] < 0.05 else "inconclusive")
    out.append(("H-COTX-5", "pooled", vb, {"part": "b (decade persistence, legacy non-commercial L, h21)", "persistence": s1["persistence"], "n_trials": N_COTX},
                "Wald does not reject equality (p 0.37) but the sign flips in 2016-2026H1 (+0.032 / +0.026 / -0.004): neither 'persistent' nor 'unstable' -> inconclusive; the small pre-2016 follow slope has vanished"))
    out.append(("H-COTX-5", "clean_holdout", "inconclusive", {"note": "no verdict on (a)/(b) from ~20 reports, by construction (registered)"}, ""))
    # H-COTX-6
    B = s2["books"]
    prim = {k: B[k] for k in ("LEARNED-h5", "LEARNED-h21")}
    sup = any(b["WF"].get("mean_R", 0) > 0 and b["WF"].get("p_pos", 1) < 0.05 and b["daily_IS"].get("hac_t", 0) > 0 and b["dsr"].get("dsr", 0) >= 0.95
              and B["_pbo_grid_plus_learned"]["pbo"] < 0.5 and b["S-1.5x"].get("mean_R", 0) > 0 and b["S-fri"].get("mean_R", 0) > 0 for b in prim.values())
    con = any(b["WF"].get("mean_R", 0) < 0 and b["WF"].get("p_neg", 1) < 0.05 for b in prim.values())
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    grid_pass = [k for k, b in B.items() if not k.startswith("_") and not k.startswith("LEARNED") and (b.get("holm_p_pos_IS") or 1) < 0.05]
    slim = lambda b: {k: b[k] for k in ("llm_in_sample", "WF", "clean_holdout", "S-1.5x", "S-fri", "V-etf", "daily_IS", "daily_WF", "daily_HO", "dsr")}  # noqa: E731
    out.append(("H-COTX-6", "llm_in_sample", v, {"primary": {k: slim(b) for k, b in prim.items()}, "grid_books_passing_holm": grid_pass,
                                                 "grid": {k: {"IS_meanR": b["llm_in_sample"].get("mean_R"), "WF_meanR": b["WF"].get("mean_R"),
                                                              "HO_meanR": b["clean_holdout"].get("mean_R"), "sharpe_IS": b["daily_IS"].get("sharpe"),
                                                              "holm_p_pos": b.get("holm_p_pos_IS"), "holm_p_neg": b.get("holm_p_neg_IS")}
                                                          for k, b in B.items() if not k.startswith("_") and not k.startswith("LEARNED")},
                                                 "pbo_grid": B["_pbo_grid"], "pbo_grid_plus_learned": B["_pbo_grid_plus_learned"], "n_trials": N_COTX},
                "the walk-forward sign-learned book LOSES significantly in 2016-2026H1 (class signs learned pre-2016 flip); no grid book passes Holm; PBO 0.89"))
    hot = {k: ho_date_t(k, int(k.split("h")[-1])) for k in prim}
    hov = "supports" if any(x.get("mean", 0) > 0 and x.get("p_pos", 1) < 0.05 for x in hot.values()) else "inconclusive"
    out.append(("H-COTX-6", "clean_holdout", hov, {"primary_HO_date_test": hot, "primary_HO": {k: b["clean_holdout"] for k, b in prim.items()},
                                                  "primary_HO_daily": {k: b["daily_HO"] for k, b in prim.items()}, "n_trials": N_COTX},
                "HO = 2026-07..12 entries, tested on per-date mean R (HAC, T-1 df); the trade-level block bootstrap degenerates with ~20 dates (2 blocks of 10) and is not used for HO"))
    # H-COTX-7
    P = s2["pairs"]
    cell_sup = [k for k, v_ in P["holm96"].items() if v_["p_holm"] < 0.05]
    pool_sup = [k for k, a in P["pooled_holm8"].items() if a < 0.05]
    sup = bool(pool_sup) or len(cell_sup) >= 2
    con = P["binom_p_excess"] > 0.5 and not cell_sup
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    out.append(("H-COTX-7", "llm_in_sample", v, {"n_raw_p05_of_96": P["n_raw_p05"], "binom_p_excess": P["binom_p_excess"], "cells_holm_pass": cell_sup,
                                                 "pooled": P["pooled"], "pooled_holm8": P["pooled_holm8"],
                                                 "top_cells": sorted(P["holm96"].items(), key=lambda kv: kv[1]["p"])[:6],
                                                 "books": {k: {"IS": b["llm_in_sample"].get("mean_R"), "WF": b["WF"].get("mean_R"), "WF_p_pos": b["WF"].get("p_pos"),
                                                               "HO_n": b["clean_holdout"].get("n"), "HO": b["clean_holdout"].get("mean_R"), "dsr": b.get("dsr", {}).get("dsr")}
                                                           for k, b in P["books"].items()}, "books_pbo": P.get("books_pbo"), "n_trials": N_COTX},
                "4 of 96 pair cells at raw p<0.05 (chance level); best ZC/ZW dL h5 t 2.76 (Holm 0.55, HO opposite sign); ES/NQ h21 pair book WF +0.21 R p 0.011 but DSR 0.70"))
    out.append(("H-COTX-7", "clean_holdout", "inconclusive", {"pooled_HO": {k: v_ for k, v_ in P["pooled"].items() if k.endswith("_HO")}, "n_trials": N_COTX},
                "HO pair cells 15-24 reports; not decisive"))
    # H-COTX-8 / 9
    if s3:
        out += verdicts_prob(s3)
    return out


def verdicts_prob(s3: dict) -> list:
    out = []
    H8 = s3["H8"]
    cells = []
    for h in (5, 21):
        wf = H8[f"all|h{h}"]["WF"]
        cells.append((h, wf["ologit"]["dm_rps"], wf["Q_qr"]["dm"], wf["ologit"]["reliability_top"].get("slope")))
    p_ol = holm([c[1].get("p_one_sided", 1) for c in cells])
    p_qr = holm([c[2].get("p_one_sided", 1) for c in cells])
    sup = any(c[1].get("mean_gain", 0) > 0 and a < 0.05 and c[3] is not None and 0.7 <= c[3] <= 1.3 for c, a in zip(cells, p_ol)) or \
        any(c[2].get("mean_gain", 0) > 0 and a < 0.05 for c, a in zip(cells, p_qr))
    con = all(c[1].get("mean_gain", 0) < 0 and c[1].get("p_one_sided", 0) > 0.95 and c[2].get("mean_gain", 0) < 0 and c[2].get("p_one_sided", 0) > 0.95 for c in cells)
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    slim = {k: {seg: {m: (vv if not isinstance(vv, dict) else {kk: vvv for kk, vvv in vv.items() if kk != "reliability_top" or True})
                      for m, vv in sc.get(seg, {}).items()} for seg in ("WF", "HO")} for k, sc in H8.items()}
    out.append(("H-COTX-8", "llm_in_sample", v, {"pooled_cells": [{"h": c[0], "ologit_dm_rps": c[1], "qr_dm_pinball": c[2], "rel_slope": c[3]} for c in cells],
                                                 "holm_ologit": p_ol, "holm_qr": p_qr, "all_specs": slim, "n_trials": N_COTX},
                "WF 2016-2026H1: every positioning-only probabilistic model scores WORSE than climatology (ologit RPS skill -0.07 % h5 / -0.19 % h21, QR pinball -0.08 % / -0.16 %, DM p_neg < 0.05; HGB / MLP worse still); IS quantile slopes show L widens both tails at 21d (q05 t -3.8, q95 t +2.7) but that does not forecast out of sample"))
    hc = []
    for h in (5, 21):
        ho = H8[f"all|h{h}"].get("HO", {})
        if "ologit" in ho:
            hc.append(ho["ologit"]["dm_rps"])
    hov = "supports" if any(x.get("mean_gain", 0) > 0 and x.get("p_one_sided", 1) < 0.05 for x in hc) else "inconclusive"
    out.append(("H-COTX-8", "clean_holdout", hov, {"HO_ologit_dm": hc, "n_trials": N_COTX}, ""))
    H9 = s3["H9"]
    cells = []
    for h in (5, 21):
        vs = H9[f"OWN+M+P+INT|h{h}"].get("vs_OWN", {}).get("WF", {})
        cells += [("ologit", h, vs.get("ologit_rps_vs_OWN", {})), ("qr", h, vs.get("qr_pinball_vs_OWN", {}))]
    adj = holm([c[2].get("p_one_sided", 1) for c in cells])
    sup_wf = any(c[2].get("mean_gain", 0) > 0 and a < 0.05 for c, a in zip(cells, adj))
    hos = []
    for h in (5, 21):
        vs = H9[f"OWN+M+P+INT|h{h}"].get("vs_OWN", {}).get("HO", {})
        hos += [vs.get("ologit_rps_vs_OWN", {}), vs.get("qr_pinball_vs_OWN", {})]
    sup = sup_wf and any(x.get("mean_gain", 0) > 0 for x in hos)
    con = all(c[2].get("mean_gain", 0) < 0 and c[2].get("p_one_sided", 0) > 0.95 for c in cells if c[0] == "ologit") or \
        all(c[2].get("mean_gain", 0) < 0 and c[2].get("p_one_sided", 0) > 0.95 for c in cells if c[0] == "qr")
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    out.append(("H-COTX-9", "llm_in_sample", v, {"OWN+M+P+INT_vs_OWN_WF": [{"model": c[0], "h": c[1], **c[2]} for c in cells], "holm4": adj,
                                                 "comparators": {k: sc.get("vs_OWN") for k, sc in H9.items()}, "pca_diag": s3.get("H9_diag"), "n_trials": N_COTX},
                "OWN+M+P+INT vs OWN in WF: ologit RPS t -0.5 (h5) / -1.5 (h21), QR pinball t +0.7 / -2.5 -> neither rule met; HO 21d t +2.1 / +2.2 but only because OWN itself is worse than climatology; clustered-block variant overfits (23-32 clusters); macro-only QR h5 beats climatology at t 1.36 (info)"))
    hov = "supports" if sup_wf and any(x.get("mean_gain", 0) > 0 and x.get("p_one_sided", 1) < 0.05 for x in hos) else "inconclusive"
    out.append(("H-COTX-9", "clean_holdout", hov, {"HO_vs_OWN": hos, "n_trials": N_COTX}, ""))
    return out


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    for hid, seg, v, m, note in verdicts():
        rec(hid, seg, v, json.loads(json.dumps(m, default=float)), note=f"COTX: {note}", data=DATA)
        print(hid, seg, v)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tables"
    if cmd == "tables":
        tables()
    elif cmd == "dry":
        for hid, seg, v, m, note in verdicts():
            print(hid, seg, v, "|", note)
    elif cmd == "record":
        record()
