"""D-RRT-P (REALRT premise; descriptive; committed alone before registration and before any outcome of TRT-V11-RRBETA-XREG: no
slope of V11's vol-standardised weekly return on the real-rate change of the real alignment is computed here in any IS / HO /
period cell, and no arm is computed; the only loading computed is MACRODEC's seen 2021-26 one, reproduced and split by class in
MACRODEC's own design, as the spec's section 7 row 8 asks).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name realrt --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.realrt.premise all

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.566309 and sha16 1392e4c88ee00ff1 from the frozen fastv11.simulate; V11 2010-26H1 Sharpe
  0.379, vol 12.55 %; the stream equals futtail/v11_official.parquet; V11VT's engine copy equals fastv11; MACRODEC's real-rates PC
  loading +0.2352 (HAC t 2.94) of v1c's futures sleeve on 2021-26H1 reproduced from macrodec's frozen code, with its innovations and
  factor fit recomputed and compared to the stored files), the weekly table (weeks.parquet), counts per cell, FRED effective_ts and
  staleness, factor_fit.json's printed keys (the seen list), the per-class split of MACRODEC's loading (2021-26H1, seen era, MACRODEC's
  design), ADF + KPSS, the regressors' correlations / VIFs per period (design only).
nulls: PS-1(d) null simulation of the registered rule with the real design: false support / contradiction on three null world types
  (x shifted >= 104 weeks; V11's residual after the controls shifted >= 104 weeks; x in 52-week blocks reordered) for the widest
  q025 / q975 line, the widest q05 / q95 line, each single family and a bare HAC t; power on planted-beta worlds; HO power (IP-1).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F
from ai_trader.research.v11vt import common as VT

from . import common as C

N_WORLD = 500
N_POW = 300
B_IN = 400                  # draws per family inside each null world (the run uses 2,000)
BETAS = (0.05, 0.10, 0.133, 0.20)


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


# ============================================================================ build
def rb1_macrodec(pre) -> dict:
    """MACRODEC D-BOOK-MACROEXPO reproduced from macrodec's frozen code (innovations and factor fit recomputed and compared to the
    stored files; tail_design + macroexpo on the stored fit)."""
    from ai_trader.research.macrodec import common as MD
    from ai_trader.research.macrodec import premise as MP

    es, nq = MD.panel_series(pre, "ES"), MD.panel_series(pre, "NQ")
    mondays = MD.week_mondays(pd.Timestamp("2006-01-02"), pd.Timestamp("2026-12-14"))
    Z = MD.innovations(mondays, es, nq)
    Zs = pd.read_parquet(MD.OUT / "innovations.parquet")
    Zs.index = MD.ns_index(Zs.index)
    dz = (Z - Zs.reindex(Z.index)).abs().to_numpy()
    nan_mis = int((np.isnan(Z.to_numpy()) != np.isnan(Zs.reindex(Z.index).to_numpy())).sum())
    fit = json.loads((MD.OUT / "factor_fit.json").read_text(encoding="utf-8"))
    fit2 = MD.fit_factor(Z.loc[MD.F_FIT0:MD.F_FIT1])
    same_fit = (fit2["k"] == fit["k"] and all(fit2["clusters"][c]["members"] == fit["clusters"][c]["members"] for c in fit["clusters"])
                and max(float(np.max(np.abs(np.asarray(fit2["clusters"][c]["loadings"]) - np.asarray(fit["clusters"][c]["loadings"]))))
                        for c in fit["clusters"]) < 1e-10)
    wk = MD.v1c_weeks()
    tw = MP.tail_design(wk, Z, fit, es)
    me = MP.macroexpo(tw, Z, fit)
    pc_real = next(f"PC{c}" for c in fit["clusters"] if "DFII10" in fit["clusters"][c]["members"])
    stored = json.loads((MD.OUT / "premise_build.json").read_text(encoding="utf-8"))["macroexpo"]
    out = {"innov_max_abs_diff": float(np.nanmax(dz)), "innov_nan_mismatch": nan_mis, "fit_recomputed_equal": bool(same_fit),
           "pc_real": pc_real, "members_real": fit["clusters"][pc_real[2:]]["members"],
           "loadings_real": fit["clusters"][pc_real[2:]]["loadings"],
           "fut_loading": me["y_IS_loadings"][pc_real], "fut_hac_t": me["y_IS_hac_t"][pc_real],
           "crypto_loading": me["x_IS_loadings"][pc_real], "crypto_hac_t": me["x_IS_hac_t"][pc_real],
           "stored_fut_loading": stored["y_IS_loadings"][pc_real], "stored_fut_hac_t": stored["y_IS_hac_t"][pc_real],
           "stored_crypto_loading": stored["x_IS_loadings"][pc_real],
           "n_IS_weeks": int(tw["is"].sum()), "first_week": str(wk.index[0].date()),
           "factor_fit_keys": sorted(fit.keys()), "macroexpo_keys": sorted(stored.keys())}
    # per-class split of the seen loading (2021-26H1, MACRODEC's design: joint OLS on the standardised cluster PCs, v1c's IS weeks)
    return out, (wk, tw, Z, fit, me)


def class_split(pre, inst: pd.DataFrame, ctx) -> dict:
    """Seen era only (2021-26H1, MACRODEC's weeks and PCs): V11's official weekly (Mon..Sun) log return and its class parts, all
    divided by the same ex-ante weekly scale (MACRODEC's week_std EWM, HL 13 weeks, of V11's weekly total), each regressed on the
    standardised cluster PCs (joint OLS). Class loadings sum to the total's. Also corr(V11 weekly, v1c futures sleeve)."""
    from ai_trader.research.macrodec import common as MD

    wk, tw, Z, fit, me = ctx
    ix = MD.ns_index(inst.index)
    mon = (ix - pd.to_timedelta(ix.day_of_week, unit="D")).normalize()
    cls = np.asarray(pre.cls)
    names = list(pre.names)
    lr = pd.Series(np.log1p(inst.sum(axis=1).to_numpy()), index=ix)
    tot = lr.groupby(mon.to_numpy()).sum()
    parts = {c: inst[[n for n in inst.columns if cls[names.index(n)] == c]].sum(axis=1).set_axis(ix).groupby(mon.to_numpy()).sum()
             for c in sorted(set(cls.tolist()))}
    scale = np.sqrt(MD.ewm_var_before(tot.to_numpy(float), MD.HL_W, MD.SEED_W))
    scale = pd.Series(scale, index=tot.index)
    idx = tw["x"].index
    P = pd.DataFrame({f"PC{c}": MD.factor_scores(Z.reindex(idx), fit, c) for c in fit["clusters"]})
    y_tot = (tot / scale).reindex(idx)
    m = tw["is"].to_numpy() & P.notna().all(axis=1).to_numpy() & np.isfinite(y_tot.to_numpy())
    Xp = P[m].to_numpy()
    Xp = (Xp - Xp.mean(axis=0)) / Xp.std(axis=0, ddof=1)
    X = np.column_stack([np.ones(len(Xp)), Xp])
    j = 1 + list(P.columns).index(next(f"PC{c}" for c in fit["clusters"] if "DFII10" in fit["clusters"][c]["members"]))
    out = {"n": int(m.sum()), "total": float(C.ols(y_tot.to_numpy()[m], X)[j]),
           "total_hac_t": C.nw_t(X, y_tot.to_numpy()[m], j, 4), "classes": {}}
    s = 0.0
    for c, p in parts.items():
        yc = (p / scale).reindex(idx).to_numpy()[m]
        yc = np.nan_to_num(yc)
        b = float(C.ols(yc, X)[j])
        out["classes"][c] = {"loading": b, "hac_t": C.nw_t(X, yc, j, 4)}
        s += b
    out["sum_of_classes"] = s
    out["corr_v11_weekly_vs_v1c_fut_sleeve"] = float(np.corrcoef(y_tot.to_numpy()[m], tw["y"].to_numpy()[m])[0, 1])
    out["note"] = ("seen era (2021-26H1) in MACRODEC's design (real-rates PC = DFII10 + DGS2, Mon..Sun weeks, HL-13 weekly scale); "
                   "not REALRT's statistic (DFII10 with ES and T10YIE controls, engine ex-ante scale, W-FRI weeks)")
    return out


def weekly_table(pre, off: pd.Series, inst: pd.DataFrame, sx: dict) -> pd.DataFrame:
    from ai_trader.research.macrodec import common as MD
    from ai_trader.research.vixst import common as VX

    dates = pre.dates
    K = len(pre.names)
    rows = VT.week_end_rows(dates)
    r_full = pd.Series(np.nan, index=dates)
    r_full.loc[off.index] = off.to_numpy()
    lr = np.log1p(r_full.to_numpy())
    cls = np.asarray(pre.cls)
    classes = sorted(set(cls.tolist()))
    inst_full = inst.reindex(dates)
    lr_cls = {c: inst_full[[n for n in inst.columns if cls[pre.names.index(n)] == c]].sum(axis=1, min_count=1).to_numpy() for c in classes}
    i_es = pre.names.index("ES")
    es_r = np.where(pre.has_bar[:, i_es] & np.isfinite(pre.ret[:, i_es]), np.log1p(np.where(np.isfinite(pre.ret[:, i_es]), pre.ret[:, i_es], 0.0)), np.nan)
    hs, hcs = [], {c: [] for c in classes}
    for t in rows:
        t = int(t)
        R = VT.mat_from_pairs(K, pre.iu, pre.ju, pre.corr[t])
        x = sx["N"][t] * pre.sigma[t] / sx["nav"][t]
        act = np.isfinite(x) & (x != 0)
        hs.append(float(x[act] @ R[np.ix_(act, act)] @ x[act] / pre.cfg.ppy) if act.any() else np.nan)
        for c in classes:
            xc = np.where(act & (cls == c), x, 0.0)
            ac = xc != 0
            hcs[c].append(float(xc[ac] @ R[np.ix_(ac, ac)] @ xc[ac] / pre.cfg.ppy) if ac.any() else np.nan)
    wk = []
    for i in range(1, len(rows)):
        a, b = int(rows[i - 1]) + 1, int(rows[i])
        seg = lr[a: b + 1]
        e = es_r[a: b + 1]
        row = {"row": b, "row_prev": int(rows[i - 1]), "t": dates[b], "t_prev": dates[int(rows[i - 1])], "n": b - a + 1,
               "h_prev": hs[i - 1], "ret": float(seg.sum()) if len(seg) and np.isfinite(seg).all() else np.nan,
               "es": float(np.nansum(e)) if np.isfinite(e).any() else np.nan, "es_n": int(np.isfinite(e).sum())}
        for c in classes:
            sc = lr_cls[c][a: b + 1]
            row[f"ret_{c}"] = float(sc.sum()) if len(sc) and np.isfinite(sc).all() else np.nan
            row[f"h_prev_{c}"] = hcs[c][i - 1]
        wk.append(row)
    W = pd.DataFrame(wk)
    W["v"] = W["ret"] / np.sqrt(W["h_prev"] * W["n"])
    for c in classes:
        W[f"v_{c}"] = W[f"ret_{c}"] / np.sqrt(W[f"h_prev_{c}"] * W["n"])
    # FRED factors by effective_ts: value as of t 00:00 UTC (previous US close) and as of t + 1 day (the Friday close; arm)
    anc = MD.ns_index(pd.DatetimeIndex(dates[rows]))
    for sid in (*C.FACTORS, "DGS2"):
        d = MD.fred_file(sid)
        for tag, sh in (("", pd.Timedelta(0)), ("_fri", pd.Timedelta(days=1))):
            val, ob = VX.asof_with_obs(d, anc + sh)
            age = ((anc + sh).to_numpy() - ob) / np.timedelta64(1, "D")
            val = np.where(age <= C.STALE_D, val, np.nan)
            W[f"d_{sid}{tag}"] = val[1:] - val[:-1]
            if sid == "DFII10":
                W[f"obs_{sid}{tag}"] = pd.DatetimeIndex(ob[1:])
                W[f"age_{sid}{tag}"] = age[1:]
    t_ = pd.DatetimeIndex(W["t"])
    ok = (np.isfinite(W["v"]) & np.isfinite(W["d_DFII10"]) & np.isfinite(W["es"]) & np.isfinite(W["d_T10YIE"])).to_numpy()
    W["cell_IS"] = ok & (t_ >= C.IS0) & (t_ <= C.IS1)
    for p, (a, b) in C.PERIODS.items():
        W[f"cell_{p}"] = W["cell_IS"] & (t_ >= a) & (t_ <= b)
    W["cell_HO"] = ok & (t_ >= C.CUT)
    return W


def build() -> dict:
    t0 = time.time()
    pre, M, SIG = VT.base()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    o = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    off, inst = o["net"], o["inst"]
    from ai_trader.research.macrodec import common as MD
    from ai_trader.research.v11u import common as VC

    st = VC.stats(off)
    x10 = off.loc[pd.Timestamp("2010-01-01"):C.IS1]
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_sha16": sha16(off),
                  "v11_2010_sharpe": float(x10.mean() / x10.std(ddof=1) * C.SQ), "v11_2010_vol": float(x10.std(ddof=1) * C.SQ),
                  "panel_end": str(pre.dates[-1].date()), "n_sessions": int(len(off))}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.55"] = abs(res["rb1"]["v11_2010_vol"] - C.RB1_V11_VOL) < 0.00051
    fs = {k: C.fsha(C.ROOT / "data" / "research" / k) for k in C.FILE_SHA}
    res["rb1"]["file_sha"] = fs
    ck["rb1_file_shas"] = all(fs[k] == v for k, v in C.FILE_SHA.items())
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "futtail" / "v11_official.parquet")["V11"]
    j = pd.concat([off.set_axis(MD.ns_index(off.index)), ref.set_axis(MD.ns_index(ref.index))], axis=1, join="outer")
    res["rb1"]["futtail_file_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
    ck["rb1_futtail_file_equal"] = res["rb1"]["futtail_file_max_abs_diff"] < 1e-15 and int(j.isna().sum().sum()) == 0
    sx = VT.simulate_x(pre, M, SIG)
    ck["engine_copy_equal"] = float((sx["net"] - off).abs().max()) < 1e-12 and len(sx["net"]) == len(off)
    ck["inst_sums_to_book"] = float((inst.sum(axis=1) - off).abs().max()) < 1e-12
    C.log("[build] rb1 V11", round(time.time() - t0), {k: v for k, v in ck.items()})
    # ---------------------------------------------------------------- MACRODEC's real-rate loading (RB-1) and the class split (seen)
    md, ctx = rb1_macrodec(pre)
    res["rb1_macrodec"] = md
    ck["rb1_macrodec_innovations_equal"] = md["innov_max_abs_diff"] < 1e-12 and md["innov_nan_mismatch"] == 0
    ck["rb1_macrodec_fit_equal"] = md["fit_recomputed_equal"]
    ck["rb1_macrodec_0.2352"] = abs(md["fut_loading"] - C.RB1_MACRODEC_PC1) < 1e-12 and abs(md["fut_loading"] - md["stored_fut_loading"]) < 1e-12
    ck["rb1_macrodec_t_2.94"] = abs(md["fut_hac_t"] - md["stored_fut_hac_t"]) < 1e-9 and abs(md["fut_hac_t"] - 2.94) < 0.005
    res["class_split_seen"] = class_split(pre, inst, ctx)
    C.log("[build] macrodec", round(time.time() - t0), md["fut_loading"], md["fut_hac_t"], res["class_split_seen"]["total"])
    del ctx
    # ---------------------------------------------------------------- weekly table
    W = weekly_table(pre, off, inst, sx)
    W.to_parquet(C.guard(C.OUT / "weeks.parquet"))
    res["weeks_sha16"] = C.weeks_sha(W)
    t_ = pd.DatetimeIndex(W["t"])
    cnt = {}
    for c in C.CELLS:
        m = W[f"cell_{c}"].to_numpy()
        cnt[c] = {"weeks": int(m.sum()), "first": str(t_[m].min().date()) if m.any() else None,
                  "last": str(t_[m].max().date()) if m.any() else None,
                  "dfii10_fri_fresh": int((m & np.isfinite(W["d_DFII10_fri"])).sum())}
    res["counts"] = cnt
    after = t_ >= C.IS0
    res["drops"] = {"weeks_after_2005": int(after.sum()), "v_nan": int((~np.isfinite(W["v"]) & after).sum()),
                    "dfii10_stale_or_nan": int((~np.isfinite(W["d_DFII10"]) & after).sum()),
                    "t10yie_nan": int((~np.isfinite(W["d_T10YIE"]) & after).sum()), "es_nan": int((~np.isfinite(W["es"]) & after).sum()),
                    "es_sessions_median": float(W.loc[after, "es_n"].median())}
    ck["date_unit_weeks"] = bool((t_.dayofweek <= 4).all()) and cnt["P1"]["weeks"] + cnt["P2"]["weeks"] + cnt["P3"]["weeks"] == cnt["IS"]["weeks"]
    ck["weeks_about_1120"] = 1080 <= cnt["IS"]["weeks"] <= 1130
    # PIT unit check: a week's DFII10 change equals (obs of t - 1 business day) minus (obs of t_prev - 1 business day), revision 0
    d = MD.fred_file("DFII10")
    lv = d[d.revision == 0].set_index("obs")["value"]
    k = int(np.flatnonzero(np.asarray(t_ >= pd.Timestamp("2022-06-01")) & np.isfinite(W["d_DFII10"].to_numpy()))[0])
    ta, tb = pd.Timestamp(W.loc[k, "t_prev"]), pd.Timestamp(W.loc[k, "t"])
    man = float(lv.loc[:tb - pd.Timedelta(days=1)].iloc[-1] - lv.loc[:ta - pd.Timedelta(days=1)].iloc[-1])
    res["pit_check"] = {"week_end": str(tb.date()), "d_table": float(W.loc[k, "d_DFII10"]), "manual_prev_close": man,
                        "obs_used": str(pd.Timestamp(W.loc[k, "obs_DFII10"]).date())}
    ck["fred_pit_unit"] = abs(res["pit_check"]["d_table"] - man) < 1e-12 and pd.Timestamp(W.loc[k, "obs_DFII10"]) < tb
    ck["no_obs_after_week_end"] = bool((pd.DatetimeIndex(W.loc[after & np.isfinite(W["d_DFII10"]), "obs_DFII10"])
                                        < pd.DatetimeIndex(W.loc[after & np.isfinite(W["d_DFII10"]), "t"])).all())
    feed = {}
    for sid in (*C.FACTORS, "DGS2"):
        dd = MD.fred_file(sid)
        feed[sid] = {"first_obs": str(dd.obs.min().date()), "last_obs": str(dd.obs.max().date()), "rows": int(len(dd)),
                     "revised_rows": int((dd.revision > 0).sum()),
                     "eff_minus_obs_days": {str(a): int(b) for a, b in ((dd.eff - dd.obs).dt.days.value_counts().sort_index().items())}}
    res["fred"] = feed
    res["dfii10_age_days_IS"] = {str(a): int(b) for a, b in W.loc[W["cell_IS"], "age_DFII10"].round().value_counts().sort_index().items()}
    res["fri_vs_prev_close_corr_IS"] = float(np.corrcoef(W.loc[W["cell_IS"] & np.isfinite(W["d_DFII10_fri"]), "d_DFII10"],
                                                          W.loc[W["cell_IS"] & np.isfinite(W["d_DFII10_fri"]), "d_DFII10_fri"])[0, 1])
    # ---------------------------------------------------------------- stationarity and design (no outcome)
    from statsmodels.tsa.stattools import adfuller, kpss

    stn = {}
    m = W["cell_IS"].to_numpy()
    for c in ("v", "d_DFII10", "d_T10YIE", "d_DGS10", "es"):
        xx = W.loc[m, c].to_numpy(float)
        try:
            kp = float(kpss(xx, regression="c", nlags="auto")[1])
        except Exception:  # noqa: BLE001
            kp = float("nan")
        stn[c] = {"adf_p": float(adfuller(xx, autolag="AIC")[1]), "kpss_p": kp}
    res["stationarity"] = stn
    ck["adf_rejects_unit_root_all"] = all(v["adf_p"] < 0.05 for v in stn.values())
    sd = C.sds(W)
    res["sd_IS"] = sd
    des = {}
    for cell in ("IS", "P1", "P2", "P3", "HO"):
        mm = W[f"cell_{cell}"].to_numpy()
        X = W.loc[mm, ["d_DFII10", "es", "d_T10YIE"]].to_numpy(float)
        Rm = np.corrcoef(X.T)
        des[cell] = {"n": int(mm.sum()), "corr_dfii10_es": float(Rm[0, 1]), "corr_dfii10_t10yie": float(Rm[0, 2]),
                     "corr_es_t10yie": float(Rm[1, 2]), "vif": np.diag(np.linalg.inv(Rm)).tolist(),
                     "sd_dfii10_bp": float(X[:, 0].std(ddof=1) * 100), "v_sd": float(W.loc[mm, "v"].std(ddof=1)),
                     "x_acf1": float(pd.Series(X[:, 0]).autocorr(1)), "v_acf1": float(W.loc[mm, "v"].autocorr(1))}
    res["design"] = des
    res["classes"] = sorted({c[2:] for c in W.columns if c.startswith("v_")})
    fam = {k: C.ledger_family(k) for k in (C.FAM_V11, C.FAM_D)}
    res["ledger_family"] = fam
    ck["ledger_family_labels"] = fam == {C.FAM_V11: "TREND", C.FAM_D: "FORECAST"}
    res["n_trials"] = {f: C.n_trials(f) for f in ("TREND", "PROGRAM")}
    res["secs"] = round(time.time() - t0, 1)
    C.log("[build] done", res["secs"], {k: v for k, v in ck.items()}, cnt)
    return res


# ============================================================================ PS-1(d) null simulation of the rule
def rule_in_world(v, x, Cm, per, rng, B=B_IN) -> dict:
    fams = C.cell_families(v, x, Cm, rng, B=B, nshift=B * 3)
    b = C.slope(v, x, Cm)
    bp = {p: C.slope(v[mk], x[mk], Cm[mk]) for p, mk in per.items()}
    out = {"widest": C.verdict_is(b, bp, C.lines(fams)), "widest_q05": C.verdict_is(b, bp, C.lines(fams, 0.05, 0.95))}
    f3 = {k: fams[k] for k in ("shift", "plant", "boot")}
    out["widest3_q05"] = C.verdict_is(b, bp, C.lines(f3, 0.05, 0.95))
    for k, vv in fams.items():
        out[k] = C.verdict_is(b, bp, C.lines({k: vv}, 0.025, 0.975))
    X = np.column_stack([x, Cm])
    t = C.nw_t(X, v, 0, 4)
    out["bare_hac_t"] = ("supports" if t > 1.96 and sum(1 for z in bp.values() if z > 0) >= 2
                         else ("contradicts" if t < -1.96 else "inconclusive"))
    return out


def rates(vs: list[dict]) -> dict:
    return {k: {"supports": float(np.mean([v[k] == "supports" for v in vs])), "contradicts": float(np.mean([v[k] == "contradicts" for v in vs]))}
            for k in vs[0]}


def nulls() -> dict:
    rng = np.random.default_rng(C.SEED)
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    sd = C.sds(W)
    v, x, Cm, m = C.design(W, "IS", sd=sd)
    Wi = W[m].reset_index(drop=True)
    per = {p: Wi[f"cell_{p}"].to_numpy() for p in C.PERIODS}
    n = len(v)
    res = {"n_IS": n, "B_in": B_IN, "n_world": N_WORLD}
    # residual of V11 after the controls only (ES, the breakeven change): used to build the planted worlds; its coefficients are not
    # reported (an arm's neighbour)
    e = v - Cm @ C.ols(v, Cm)
    fit_c = Cm @ C.ols(v, Cm)
    # family widths on the real design that do not use the real (v, x) pairing: shift and blockz of x, the planted family
    sh = C.centred(C.fam_shift(v, x, Cm, rng))
    pl = C.centred(C.fam_plant(v, x, Cm, rng))
    bz = C.centred(C.fam_blockz(v, x, Cm, rng))
    res["family_widths_IS"] = {k: {"q025": C.q(a, 0.025), "q975": C.q(a, 0.975), "q05": C.q(a, 0.05), "q95": C.q(a, 0.95), "n": int(len(a))}
                               for k, a in (("shift", sh), ("plant", pl), ("blockz", bz))}
    ss = C.shifts(n)

    def world(kind, beta=0.0):
        if kind == "shiftx":
            s = int(rng.choice(ss))
            xw, vw = np.roll(x, s), v.copy()
        elif kind == "shiftres":
            s = int(rng.choice(ss))
            xw, vw = x.copy(), fit_c + np.roll(e, s)
        else:                                             # blockx: x in 52-week blocks, block order shuffled, random phase
            L = C.BLOCKZ_W
            ph = int(rng.integers(0, L))
            xr = np.roll(x, -ph)
            bl = [xr[i: i + L] for i in range(0, n, L)]
            order = rng.permutation(len(bl))
            xw, vw = np.concatenate([bl[k] for k in order])[:n], v.copy()
        return vw + beta * xw, xw

    fr = {}
    for kind in ("shiftx", "shiftres", "blockx"):
        vs = []
        for _ in range(N_WORLD):
            vw, xw = world(kind)
            vs.append(rule_in_world(vw, xw, Cm, per, rng))
        fr[kind] = rates(vs)
        C.log("[nulls]", kind, fr[kind]["widest"], fr[kind]["widest_q05"], fr[kind]["bare_hac_t"])
    res["false_rates"] = fr
    pw = {}
    for kind in ("shiftx", "shiftres"):
        pw[kind] = {}
        for bt in BETAS:
            vs = [rule_in_world(*world(kind, bt), Cm, per, rng)["widest"] for _ in range(N_POW)]
            pw[kind][str(bt)] = {"supports": float(np.mean([z == "supports" for z in vs])), "contradicts": float(np.mean([z == "contradicts" for z in vs]))}
        C.log("[power]", kind, pw[kind])
    res["power"] = pw
    res["power_haircut"] = {k: {b_: z["supports"] * C.HAIRCUT for b_, z in pk.items()} for k, pk in pw.items()}
    # HO power (IP-1): windows of HO length from IS worlds, HO lines from the HO families
    vh, xh, Ch, mh = C.design(W, "HO", sd=sd)
    nho = int(mh.sum())
    hp = {}
    for bt in (0.0, *BETAS):
        hits = cont = 0
        for _ in range(N_POW):
            vw, xw = world("shiftx", bt)
            a = int(rng.integers(0, n - nho))
            vv, xx, cc = vw[a: a + nho], xw[a: a + nho], Cm[a: a + nho]
            try:
                ln = C.lines(C.cell_families(vv, xx, cc, rng, B=B_IN, nshift=B_IN))
                bh = C.slope(vv, xx, cc)
            except np.linalg.LinAlgError:
                continue
            hits += int(bh > ln["hi"])
            cont += int(bh < ln["lo"])
        hp[str(bt)] = {"p_gt_hi": hits / N_POW, "p_lt_lo": cont / N_POW}
    res["ho_power"] = {"n_HO": nho, "rates": hp}
    return res


def assemble(b: dict, nl: dict) -> dict:
    checks = dict(b["checks"])
    fr = nl["false_rates"]
    checks["widest_false_support_le_5pct"] = all(fr[k]["widest"]["supports"] <= 0.05 for k in fr)
    checks["widest_false_contra_le_5pct"] = all(fr[k]["widest"]["contradicts"] <= 0.05 for k in fr)
    return {"version": C.VERSION, "build": b, "nulls": nl, "checks": checks, "weeks_sha16": b["weeks_sha16"],
            "n_pass": int(sum(bool(v) for v in checks.values())), "n_checks": len(checks), "all_pass": all(bool(v) for v in checks.values())}


def main(steps) -> None:
    if "all" in steps or "build" in steps:
        b = build()
        C.save("premise_build.json", b)
    if "all" in steps or "nulls" in steps:
        nl = nulls()
        C.save("premise_nulls.json", nl)
    if "all" in steps or "assemble" in steps:
        pr = assemble(C.load("premise_build.json"), C.load("premise_nulls.json"))
        C.save("premise.json", pr)
        C.log("[premise]", pr["n_pass"], "/", pr["n_checks"], pr["all_pass"], [k for k, v in pr["checks"].items() if not v])


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
