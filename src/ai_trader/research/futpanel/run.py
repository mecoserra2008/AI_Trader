"""FUTPANEL tests (block FUTPANEL in research/hypotheses.yaml; code frozen at the premise commit). RB-1: every step
refuses to start unless data/research/futpanel/premise.json exists with all_pass true.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name futpanel --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpanel.run [rv mon hl sig vol]

Outputs res_rv.json, res_mon.json (+ mon_daily.parquet), res_hl.json, res_sig.json, res_vol.json.
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd

from . import common as C
from . import data as DA
from . import rv as RV
from . import traits as TR
from . import vol as VO


# ============================================================================ OSA-FUTRV-AR (+ arms, assumption table)
def run_rv() -> dict:
    pr = C.gate()
    SP, fr = DA.spreads("frozen")
    cal = DA.union_calendar(fr)
    g_is, g_ho = DA.origin_dates(cal, C.IS0, C.IS1), DA.origin_dates(cal, C.HO0)
    R_is, R_ho = {}, {}
    for sid, S in SP.items():
        R_is[sid] = RV.primary_rows(sid, S, g_is, C.IS1)
        R_ho[sid] = RV.primary_rows(sid, S, g_ho, C.DATA_END)
    units = [s for s in DA.SIDS if len(R_is[s]) >= C.MIN_ORIG_IS]
    assert units == pr["c"]["rv_units"], "OSA-FUTRV-AR units differ from the premise's"
    ho_units = [s for s in units if len(R_ho[s]) >= C.MIN_ORIG_HO]
    # arms (same origins, same target)
    v11fr, v11meta, _fx, _rf = DA.v11_inputs("frozen")
    ym = DA.leg_frames(["YM"])["YM"]
    Rm = RV.market_returns(v11fr, ym)
    yrs = sorted(set(pd.concat([R_is[s]["date"] for s in units] + [R_ho[s]["date"] for s in ho_units]).dt.year))
    cl_by_year = {y: RV.clusters_at(Rm, y) for y in yrs}
    ms_info = {}
    for seg, RR, us in (("IS", R_is, units), ("HO", R_ho, ho_units)):
        for sid in us:
            S, r = SP[sid], RR[sid]
            r["arm_ADJ"] = RV.arm_adj(sid, S, r)
            r["arm_TAR"] = RV.arm_tar(sid, S, r)
            r["arm_KAL"] = RV.arm_kalman(sid, S, r, fr)
            r["arm_MSAR"], ms_info[f"{seg}|{sid}"] = RV.arm_msar(sid, S, r)
            r["arm_PCA"] = RV.arm_pca(sid, S, r, Rm, cl_by_year)
            C.log(seg, sid, len(r))
    dis = pd.concat([R_is[s] for s in units], ignore_index=True)
    dho = pd.concat([R_ho[s] for s in ho_units], ignore_index=True)
    prim_is = RV.cw_pool(dis, seed=C.SEED)
    prim_ho = RV.cw_pool(dho, seed=C.SEED + 1)
    arms = {}
    for k, a in enumerate(("ADJ", "TAR", "KAL", "MSAR", "PCA")):
        arms[a] = {"IS": RV.cw_pool(dis, f"arm_{a}", seed=C.SEED + 10 + k), "HO": RV.cw_pool(dho, f"arm_{a}", seed=C.SEED + 20 + k),
                   "per_spread_IS": RV.per_spread(dis, f"arm_{a}")}
    holm_is = C.holm({a: arms[a]["IS"]["decisive_p"] for a in arms})
    holm_ho = C.holm({a: arms[a]["HO"]["decisive_p"] for a in arms})
    contra_is = bool(prim_is.get("mspe_ratio_lb95") is not None and prim_is["mspe_ratio_lb95"] > 1)
    v_is = "supports" if prim_is["verdict_pass"] else "contradicts" if contra_is else "inconclusive"
    v_ho = "supports" if prim_ho["verdict_pass"] else "inconclusive"
    overall = "supports" if (prim_is["verdict_pass"] and prim_ho["verdict_pass"]) else "contradicts" if contra_is else "inconclusive"
    # collinearity before / after (PCA arm): the 2016 clustering (trailing 2011-2015 window)
    col = {}
    for y in (2010, 2016, 2026):
        cl = cl_by_year.get(y) or RV.clusters_at(Rm, y)
        if not cl:
            continue
        W = Rm[(Rm.index < pd.Timestamp(f"{y}-01-01"))].iloc[-C.PCA_WIN:]
        fac = pd.DataFrame({c: RV.factor_index(Rm, cl, c).diff() for c in cl["members"]}).loc[W.index]
        col[str(y)] = {"before_markets": RV.collinearity(cl["corr"]), "after_cluster_pc1": RV.collinearity(fac.corr().fillna(0).to_numpy()),
                       "clusters": {str(c): m for c, m in cl["members"].items()}}
    assum = {sid: RV.assumption_table(sid, SP[sid]) for sid in units}
    res = {"ts": C.iso_now(), "units": units, "ho_units": ho_units, "primary_IS": prim_is, "primary_HO": prim_ho, "verdict_IS": v_is, "verdict_HO": v_ho,
           "verdict": overall, "contra_IS": contra_is, "per_spread_IS": RV.per_spread(dis), "per_spread_HO": RV.per_spread(dho),
           "breakeven_IS": RV.breakeven(dis), "breakeven_HO": RV.breakeven(dho), "arms": arms, "holm_arms_IS": holm_is, "holm_arms_HO": holm_ho,
           "msar_info": ms_info, "collinearity": col, "assumptions": assum,
           "origins": {s: {"IS": int(len(R_is[s])), "HO": int(len(R_ho[s]))} for s in DA.SIDS}}
    C.save("res_rv.json", res)
    dis.to_parquet(C.guard(C.OUT / "rv_rows_is.parquet"))
    dho.to_parquet(C.guard(C.OUT / "rv_rows_ho.parquet"))
    C.log("OSA-FUTRV-AR", v_is, v_ho, overall, {k: prim_is.get(k) for k in ("mean_f_pooled", "t_dk", "decisive_p", "mspe_ratio")})
    return res


# ============================================================================ MON-FUTRV
def run_mon() -> dict:
    pr = C.gate()
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SPC
    from ai_trader.research.bookv1 import v1c as V1C
    from ai_trader.research.bookx import book as BX

    SP, fr = DA.spreads("frozen")
    with DA.source_ctx("frozen") as D:
        uni = dict(D.UNIVERSE)
    units = pr["c"]["rv_units"]
    per = {sid: RV.mon_spread(sid, SP[sid], fr, uni) for sid in units}
    G = pd.DataFrame({s: per[s]["gross"] for s in units}).fillna(0.0)
    K = pd.DataFrame({s: per[s]["cost"] for s in units}).fillna(0.0)
    G, K = G.loc[C.IS0:], K.loc[C.IS0:]
    gross, cost = G.sum(axis=1), K.sum(axis=1)
    net = gross - cost
    is_m = (net.index <= pd.Timestamp(C.IS1))
    ho_m = net.index >= pd.Timestamp(C.HO0)

    def st(x: pd.Series) -> dict:
        x = x.dropna()
        t = C.nw_test(x.to_numpy(), small=False)
        sd = x.std()
        return {"n": int(len(x)), "mean": float(x.mean()), "sharpe": float(x.mean() / sd * np.sqrt(C.PPY)) if sd > 0 else None, "nw": t, "p_one": t.get("p"),
                "ann_ret": float(x.mean() * C.PPY), "ann_vol": float(sd * np.sqrt(C.PPY))}

    s_is, s_ho = st(net[is_m]), st(net[ho_m])
    be = float(gross[is_m].mean() / cost[is_m].mean()) if cost[is_m].mean() > 0 else None
    net15 = gross - C.COST_BE * cost
    s15 = st(net15[is_m])
    # walk-forward book: v1c with the FUTRV stream in the carry slot (equal risk per cluster, spec.compose)
    W, V, meta = BT.load_v()
    v1c = V1C.books("v1b")["v1c"]
    sid = "FUTPANEL|FUTRV|zband"
    w = net.reindex(W.index).fillna(0.0)
    W2 = W.copy()
    W2[sid] = w
    kinds = BX.kind_of(meta)
    k2 = pd.concat([kinds, pd.Series({sid: kinds[SPC.FUT]})])
    V2 = BX.vol_scale(W2, k2)
    cl = SPC.clusters("v1")
    cl.pop("CARRY")
    cl["FUTRV"] = {sid: 1.0}
    bk = SPC.compose(V2, cl, crypto_cap=SPC.CRYPTO_CAP)
    newb = bk["book"]
    seg = {"IS": (BT.IS0, BT.CUT - pd.Timedelta(days=1)), "HO": (BT.CUT, BT.END)}
    book = {}
    for s_, (lo, hi) in seg.items():
        a, b = BT.stats(newb.loc[lo:hi]), BT.stats(v1c.loc[lo:hi])
        book[s_] = {"v1c_plus_futrv": a, "v1c": b, "sharpe_diff": (a["sharpe"] - b["sharpe"]) if a.get("sharpe") is not None and b.get("sharpe") is not None else None,
                    "corr_futrv_vs_v1c": float(np.corrcoef(V2[sid].loc[lo:hi].fillna(0), v1c.loc[lo:hi].fillna(0))[0, 1])}
    # paired stationary bootstrap of the IS Sharpe difference (context, not the rule)
    lo, hi = seg["IS"]
    A, B = newb.loc[lo:hi].to_numpy(), v1c.reindex(newb.loc[lo:hi].index).to_numpy()
    rng = np.random.default_rng(C.SEED + 40)
    dd = []
    for _ in range(500):
        ix = C.stationary_index(len(A), 20.0, rng)
        sa, sb = A[ix].std(), B[ix].std()
        if sa > 0 and sb > 0:
            dd.append((A[ix].mean() / sa - B[ix].mean() / sb) * np.sqrt(365))
    book["IS"]["boot_sharpe_diff"] = C.boot_p_le0(dd)
    c1 = bool(s_is["p_one"] is not None and s_is["p_one"] < C.P3A)
    c2 = bool(s_ho["mean"] > 0)
    c3 = bool(s15["mean"] > 0)
    c4 = bool(book["IS"]["sharpe_diff"] is not None and book["IS"]["sharpe_diff"] >= 0)
    contra = bool(s_is["nw"].get("ub95") is not None and s_is["nw"]["ub95"] < 0)
    v_is = "supports" if (c1 and c3 and c4) else "contradicts" if contra else "inconclusive"
    v_ho = "supports" if (v_is == "supports" and c2) else "inconclusive"
    overall = "supports" if (v_is == "supports" and c2) else "contradicts" if contra else "inconclusive"
    per_s = {}
    for s in units:
        g_, k_ = G[s], K[s]
        n_ = g_ - k_
        trades = int(((per[s]["pos"].diff().fillna(0) != 0) & (per[s]["pos"] != 0)).loc[C.IS0:C.IS1].sum())
        per_s[s] = {"IS_net_sharpe": st(n_[is_m])["sharpe"], "IS_gross_sum": float(g_[is_m].sum()), "IS_cost_sum": float(k_[is_m].sum()),
                    "HO_net_sum": float(n_[ho_m].sum()), "entries_IS": trades, "time_in_market_IS": float((per[s]["pos"].loc[C.IS0:C.IS1] != 0).mean())}
    res = {"ts": C.iso_now(), "units": units, "IS": s_is, "HO": s_ho, "gross_IS": st(gross[is_m]), "cost_IS_mean": float(cost[is_m].mean()),
           "breakeven_cost_multiple": be, "IS_at_1p5x_costs": s15, "book": book, "conditions": {"nw_p_lt_0.15": c1, "HO_same_sign": c2, "net_gt0_at_1.5x": c3,
           "book_sharpe_ge_v1c": c4}, "contra": contra, "verdict_IS": v_is, "verdict_HO": v_ho, "verdict": overall, "tier3a": overall == "supports",
           "per_spread": per_s}
    C.save("res_mon.json", res)
    pd.DataFrame({"gross": gross, "cost": cost, "net": net}).to_parquet(C.guard(C.OUT / "mon_daily.parquet"))
    C.log("MON-FUTRV", v_is, v_ho, overall, s_is.get("sharpe"), s_is.get("p_one"), be, book["IS"]["sharpe_diff"])
    return res


# ============================================================================ TRT-FUTRV-HL
def run_hl() -> dict:
    pr = C.gate()
    frames, meta, _fx, _rf = DA.v11_inputs("frozen")
    cls = {n: meta[n]["cls"] for n in frames}
    pairs = TR.within_class_pairs(list(frames), cls)
    win = {"H1": C.H1, "H2": C.H2, "HOa": C.HO_H1, "HOb": C.HO_H2}
    LI = TR.log_indices(frames)
    tab = TR.hl_table(LI, pairs, win)
    units = TR.hl_units(tab, "H1", "H2", C.MIN_SESS_HALF)
    ho_units = TR.hl_units(tab, "HOa", "HOb", C.MIN_SESS_HO_HALF)
    assert len(units) == pr["c"]["hl_units_IS"], "TRT-FUTRV-HL IS units differ from the premise's count"
    k1, X1 = TR.hl_arrays(tab, units, "H1")
    k2, X2 = TR.hl_arrays(tab, units, "H2")
    t_is = TR.pair_test(k1, k2, X1, X2, units, seed=C.SEED + 100)
    r_is = TR.hl_is_rule(t_is)
    h1, Y1 = TR.hl_arrays(tab, ho_units, "HOa")
    h2, Y2 = TR.hl_arrays(tab, ho_units, "HOb")
    t_ho = TR.pair_test(h1, h2, Y1, Y2, ho_units, seed=C.SEED + 110)
    r_ho = TR.hl_new_rule(t_ho)
    overall = "supports" if (r_is["pass"] and r_ho["pass"]) else "contradicts" if (r_is["contra"] or r_ho["contra"]) else "inconclusive"
    # arms
    from ai_trader.research.trendhs import common as TH

    gl = np.array([C.GROUP.get(cls[u.split("|")[0]], cls[u.split("|")[0]]) for u in units])
    Dm = TH.dummies(gl)
    t_dum = TR.pair_test(k1, k2, np.column_stack([X1, Dm]), np.column_stack([X2, Dm]), units, seed=C.SEED + 120)
    LIr = TR.log_indices(frames, raw=True)
    tab_r = TR.hl_table(LIr, pairs, {"H1": C.H1, "H2": C.H2})
    ur = TR.hl_units(tab_r, "H1", "H2", C.MIN_SESS_HALF)
    a1, A1 = TR.hl_arrays(tab_r, ur, "H1")
    a2, A2 = TR.hl_arrays(tab_r, ur, "H2")
    t_raw = TR.pair_test(a1, a2, A1, A2, ur, seed=C.SEED + 130)
    hl1 = np.array([tab[u]["H1"]["half_life"] or np.inf for u in units])
    hl2 = np.array([tab[u]["H2"]["half_life"] or np.inf for u in units])
    res = {"ts": C.iso_now(), "n_pairs_all": len(pairs), "units": units, "ho_units": ho_units, "IS": t_is, "rule_IS": r_is, "HO": t_ho, "rule_HO": r_ho,
           "verdict_IS": r_is["verdict"], "verdict_HO": r_ho["verdict"], "verdict": overall,
           "arms": {"with_class_dummies": {k: t_dum.get(k) for k in ("partial", "boot_partial")}, "raw_level": {"n": len(ur), **{k: t_raw.get(k) for k in ("rho", "partial", "boot_partial")}}},
           "half_life_median": {"H1": float(np.median(hl1)), "H2": float(np.median(hl2))}, "share_phi_ge0": {"H1": float(np.mean(~np.isfinite(hl1))), "H2": float(np.mean(~np.isfinite(hl2)))},
           "per_pair": {u: {w: tab[u][w] for w in win} for u in units}}
    C.save("res_hl.json", res)
    C.log("TRT-FUTRV-HL", r_is, r_ho["verdict"], overall)
    return res


# ============================================================================ REP-SIGBIAS-FUT
def run_sig() -> dict:
    pr = C.gate()
    pre, _fr, _meta = DA.v11_pre("frozen")
    groups = {n: C.GROUP.get(str(c), str(c)) for n, c in zip(pre.names, pre.cls, strict=True)}
    win = {"H1": C.H1, "H2": C.H2, "HOa": C.HO_H1, "HOb": C.HO_H2}
    tab = TR.sig_table(pre, win)
    units = TR.sig_units(tab, "H1", "H2", C.MIN_ORIG_SIG_HALF)
    ho_units = TR.sig_units(tab, "HOa", "HOb", C.MIN_ORIG_SIG_HO)
    assert units == pr["c"]["sig_units_IS"], "REP-SIGBIAS-FUT IS units differ from the premise's"
    t_is = TR.sig_test(tab, units, groups, "H1", "H2", seed=C.SEED + 200)
    r_is = TR.sig_rule(t_is)
    t_ho = TR.sig_test(tab, ho_units, groups, "HOa", "HOb", seed=C.SEED + 210)
    r_ho = TR.sig_rule(t_ho)
    overall = "supports" if (r_is["pass"] and r_ho["pass"]) else "contradicts" if (r_is["contra"] or r_ho["contra"]) else "inconclusive"
    lv_is = TR.sig_test(tab, units, groups, "H1", "H2", stat="b_level", seed=C.SEED + 220)
    lv_ho = TR.sig_test(tab, ho_units, groups, "HOa", "HOb", stat="b_level", seed=C.SEED + 230)
    pooled = {w: {"mean_b": float(np.mean([tab[u][w]["b"] for u in (units if w in ("H1", "H2") else ho_units)])),
                  "mean_b_level": float(np.mean([tab[u][w]["b_level"] for u in (units if w in ("H1", "H2") else ho_units)]))} for w in win}
    slim = ("n", "k", "rho", "partial", "p_perm_rho", "p_perm_partial", "boot_market_partial", "boot_class_partial", "fisher_partial")
    res = {"ts": C.iso_now(), "units": units, "ho_units": ho_units, "groups": {u: groups[u] for u in units}, "IS": t_is, "rule_IS": r_is, "HO": t_ho, "rule_HO": r_ho,
           "verdict_IS": r_is["verdict"], "verdict_HO": r_ho["verdict"], "verdict": overall,
           "arms": {"level_IS": {k: lv_is.get(k) for k in slim} | {"rule": TR.sig_rule(lv_is)}, "level_HO": {k: lv_ho.get(k) for k in slim} | {"rule": TR.sig_rule(lv_ho)}},
           "pooled": pooled, "per_market": tab}
    C.save("res_sig.json", res)
    C.log("REP-SIGBIAS-FUT", r_is, r_ho["verdict"], overall)
    return res


# ============================================================================ OSA-FUTVOL-RANGE
def run_vol() -> dict:
    pr = C.gate()
    codes = pr["c"]["vol_markets"]
    rows5, rows1, rows20 = [], [], []
    for c in codes:
        F = DA.ohlc_frame(c)
        rows5.append(VO.market_forecasts(c, C.VOL_H, F=F))
        rows1.append(VO.market_forecasts(c, 1, proxies=("CC", "GK"), F=F))
        rows20.append(VO.market_forecasts(c, 20, proxies=("CC", "GK"), F=F))
        C.log("vol", c, len(rows5[-1]))
        gc.collect()
    d5, d1, d20 = (pd.concat(x, ignore_index=True) for x in (rows5, rows1, rows20))
    with DA.source_ctx("frozen") as D:
        grp = {c: C.GROUP.get(D.UNIVERSE[c][1], D.UNIVERSE[c][1]) for c in codes}
    out = {"ts": C.iso_now(), "markets": codes, "segments": {}}
    for seg, (lo, hi) in (("IS", (C.IS0, C.IS1)), ("HO", (C.HO0, C.DATA_END))):
        s5, s1, s20 = VO.segment(d5, lo, hi), VO.segment(d1, lo, hi), VO.segment(d20, lo, hi)
        o = {"GK_vs_CC": VO.gain_test(s5, "GK", "CC", C.VOL_H, seed=C.SEED + 300), "GK_vs_V11": VO.gain_test(s5, "GK", "V11", C.VOL_H, seed=C.SEED + 301),
             "arms": {"PK_vs_CC": VO.gain_test(s5, "PK", "CC", C.VOL_H, seed=C.SEED + 302), "RS_vs_CC": VO.gain_test(s5, "RS", "CC", C.VOL_H, seed=C.SEED + 303),
                      "CC_vs_V11": VO.gain_test(s5, "CC", "V11", C.VOL_H, seed=C.SEED + 304),
                      "GK_vs_CC_h1": VO.gain_test(s1, "GK", "CC", 1, seed=C.SEED + 305), "GK_vs_CC_h20": VO.gain_test(s20, "GK", "CC", 20, seed=C.SEED + 306)},
             "per_market_GK_vs_CC": VO.per_market_gain(s5, "GK", "CC")}
        o["per_group_GK_vs_CC"] = {g: float(1 - s5[s5["code"].map(grp) == g]["q_GK"].sum() / s5[s5["code"].map(grp) == g]["q_CC"].sum())
                                   for g in sorted(set(grp.values())) if (s5["code"].map(grp) == g).any()}
        o["pass"] = bool(o["GK_vs_CC"]["pass"] and o["GK_vs_V11"]["pass"])
        o["contra"] = bool(o["GK_vs_CC"]["contra"]) if seg == "IS" else False
        o["decisive_p"] = C.pmax(o["GK_vs_CC"]["decisive_p"], o["GK_vs_V11"]["decisive_p"])
        o["analytic_p"] = C.pmax(o["GK_vs_CC"]["analytic_p"], o["GK_vs_V11"]["analytic_p"])
        out["segments"][seg] = o
    i, h = out["segments"]["IS"], out["segments"]["HO"]
    out["verdict_IS"] = "supports" if i["pass"] else "contradicts" if i["contra"] else "inconclusive"
    out["verdict_HO"] = "supports" if h["pass"] else "inconclusive"
    out["verdict"] = "supports" if (i["pass"] and h["pass"]) else "contradicts" if i["contra"] else "inconclusive"
    C.save("res_vol.json", out)
    C.log("OSA-FUTVOL-RANGE", out["verdict_IS"], out["verdict_HO"], out["verdict"], i["GK_vs_CC"]["gain"], i["GK_vs_V11"]["gain"])
    return out


STEPS = {"rv": run_rv, "mon": run_mon, "hl": run_hl, "sig": run_sig, "vol": run_vol}

if __name__ == "__main__":
    for s in sys.argv[1:] or list(STEPS):
        STEPS[s]()
        gc.collect()
