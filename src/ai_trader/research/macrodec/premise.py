"""D-SMILE-P and D-BOOK-MACROEXPO (MACRODEC premise; descriptive; committed alone before registration and before any outcome of
MEC-V11-SMILE or MEC-V1C-MACROTAIL: no curvature, beta or correlation of V11's months on ES's months, and no correlation of the
two v1c sleeves (in any cell, shock or calm), is computed here).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name macrodec --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.macrodec.premise build nulls assemble

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.5663 and sha16 1392e4c88ee00ff1 from the frozen fastv11.simulate; V11 2010-26H1
  Sharpe 0.379, vol 12.55 %; the stream equals futtail/v11_official.parquet; the data files' sha256[:16] as the ideation
  printed; v1c's daily book recomposed by futtail.common.load_book equals bookv1/book_daily_v1c.parquet and its weekly sleeve
  sums equal weeks_v1c's contrib columns), counts (months per smile cell, weeks per tail cell, shock weeks, vol-state strata),
  date-unit checks, the FRED point-in-time build (spans, revisions, WTI endpoints), ADF + KPSS of the nine innovations, the Ward
  / silhouette factor fit with VIFs and condition numbers (IS only) and D-BOOK-MACROEXPO (each sleeve's marginal loadings on the
  cluster PCs: full IS and rolling 52 weeks; descriptive).
nulls: PS-1(d) null simulations of both registered rules with the real design (see the functions), false rates, power (x 0.5,
  DCHK22) and IP-1 holdout power.
assemble: checks and the fixed lines for the registration.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C

N_SHIFT_MIN = C.MIN_SHIFT_M
BETAS = (-0.3, 0.0, 0.3)
N_PLANT = 1000
N_RULE = 400           # worlds per family for the full-rule false-rate simulation
B_RULE = 300           # bootstrap / placebo draws per world in the rule simulation
C_EFFECTS = (0.05, 0.10, 0.15, 0.20)
RHOS = (0.0, 0.25, 0.5)
RHO_U = (0.0, 0.25)
G_EFFECTS = (0.1, 0.2, 0.3, 0.4)
N_TAIL = 1000


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    res: dict = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    pre, M, SIG, off = C.panel()
    from ai_trader.research.v11u import common as VC

    st = VC.stats(off)
    x10 = off.loc["2010-01-01":"2026-06-30"]
    rb = {"official_IS_sharpe": st["IS"]["sharpe"], "official_sha16": C.sha16(off.to_numpy(float)),
          "v11_2010_sharpe": float(x10.mean() / x10.std(ddof=1) * math.sqrt(252)), "v11_2010_vol": float(x10.std(ddof=1) * math.sqrt(252)),
          "n_days": int(len(off)), "first": str(off.index[0].date()), "last": str(off.index[-1].date())}
    ck["rb1_v11u_0.5663"] = abs(rb["official_IS_sharpe"] - C.RB1_IS_SHARPE) < 0.00005
    ck["rb1_sha16"] = rb["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(rb["v11_2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.55"] = abs(rb["v11_2010_vol"] - C.RB1_V11_VOL) < 0.00005
    fs = {k: C.fsha(C.ROOT / "data" / "research" / k) for k in C.FILE_SHA}
    rb["file_sha"] = fs
    ck["rb1_file_shas"] = all(fs[k] == v for k, v in C.FILE_SHA.items())
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "futtail" / "v11_official.parquet")["V11"]
    j = pd.concat([off.set_axis(C.ns_index(off.index)), ref.set_axis(C.ns_index(ref.index))], axis=1, join="outer")
    rb["futtail_file_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
    rb["futtail_file_nan"] = int(j.isna().sum().sum())
    ck["rb1_futtail_file_equal"] = rb["futtail_file_max_abs_diff"] < 1e-15 and rb["futtail_file_nan"] == 0
    res["rb1"] = rb
    C.log("[build] rb1 V11", round(time.time() - t0), ck)
    # ---------------------------------------------------------------- panel series (ES, NQ, BTC) persisted for run / later
    es, nq, btc = C.panel_series(pre, "ES"), C.panel_series(pre, "NQ"), C.panel_series(pre, "BTC")
    ps = pd.DataFrame({"ES": es, "NQ": nq, "BTC": btc})
    ps.to_parquet(C.guard(C.OUT / "panel_series.parquet"))
    i_es = list(pre.names).index("ES")
    res["es_source"] = {"n_sessions": int(len(es)), "first": str(es.index[0].date()), "last": str(es.index[-1].date()),
                        "n_rolls": int(pre.rolled[:, i_es].sum()), "btc_first": str(btc.index[0].date()), "nq_first": str(nq.index[0].date()),
                        "panel_series_sha16": {k: C.sha16(ps[k].dropna().to_numpy()) for k in ps.columns}}
    # ---------------------------------------------------------------- smile counts (no outcome)
    sf = C.smile_frame(off, es)
    cnt = {c: int(C.smile_cell(sf.index, c).sum()) for c in ("IS", "E05", "P1", "P23", "HO")}
    res["smile_counts"] = cnt
    exp_is = (2026 - 2005) * 12 + 3
    ck["date_unit_months"] = cnt["IS"] == exp_is and cnt["E05"] + cnt["P1"] + cnt["P23"] == cnt["IS"] and cnt["HO"] == 6
    res["smile_first_month"] = str(sf.index[0].date())
    del pre, M, SIG, sf
    import gc

    gc.collect()
    # ---------------------------------------------------------------- v1c daily book (RB-1) and weeks
    try:
        from ai_trader.research.futtail import common as FT

        W, V, meta, comp, rc = FT.load_book()
        comp.index = C.ns_index(comp.index)
        wk = C.v1c_weeks()
        ws = comp.index - pd.to_timedelta(comp.index.day_of_week, unit="D")
        sums = comp[["contrib_CRYPTO", "contrib_FUT"]].groupby(ws.normalize()).sum().reindex(wk.index)
        d1 = float((sums["contrib_CRYPTO"] - wk["contrib_CRYPTO"]).abs().max())
        d2 = float((sums["contrib_FUT"] - wk["contrib_FUT"]).abs().max())
        res["rb1_v1c"] = {"v1c_recompose_max_abs_diff": rc, "weekly_crypto_max_abs_diff": d1, "weekly_fut_max_abs_diff": d2,
                          "n_days": int(len(comp))}
        ck["rb1_v1c_daily_book"] = rc < 1e-10
        ck["rb1_v1c_weekly_contribs"] = d1 < 1e-10 and d2 < 1e-10
        comp[["contrib_CRYPTO", "contrib_FUT"]].to_parquet(C.guard(C.OUT / "v1c_daily_contrib.parquet"))
        del W, V, meta, comp
    except Exception as ex:  # noqa: BLE001
        res["rb1_v1c"] = {"error": repr(ex)}
        ck["rb1_v1c_daily_book"] = False
        ck["rb1_v1c_weekly_contribs"] = False
    C.log("[build] v1c", round(time.time() - t0), res["rb1_v1c"])
    wk = C.v1c_weeks()
    res["weeks"] = {"n": int(len(wk)), "IS": int((wk.seg == "IS").sum()), "HO": int((wk.seg == "HO").sum()),
                    "first": str(wk.index[0].date()), "last": str(wk.index[-1].date()),
                    "all_monday": bool((wk.index.day_of_week == 0).all())}
    ck["date_unit_weeks"] = res["weeks"]["all_monday"] and bool((wk.index[wk.seg == "IS"] + pd.Timedelta(days=6) <= C.W_IS_END).all())
    # ---------------------------------------------------------------- FRED build and innovations
    spans = {}
    for k, (sid, _kind) in C.FRED.items():
        d = C.fred_file(sid)
        spans[k] = {"sid": sid, "rows": int(len(d)), "first_obs": str(d.obs.min().date()), "last_obs": str(d.obs.max().date()),
                    "revised_rows": int((d.revision > 0).sum()), "min_value": float(d.value.min()),
                    "eff_minus_obs_days_median": float(((d.eff - d.obs).dt.total_seconds() / 86400).median())}
    res["fred"] = spans
    mondays = C.week_mondays(pd.Timestamp("2006-01-02"), pd.Timestamp("2026-12-14"))
    Z = C.innovations(mondays, es, nq)
    Z.to_parquet(C.guard(C.OUT / "innovations.parquet"))
    res["innov_counts"] = {k: int(Z[k].notna().sum()) for k in Z.columns}
    # PIT unit check: a week's VIX innovation equals Friday-close to Friday-close from obs_date (revision 0)
    d = C.fred_file("VIXCLS")
    lv = d[d.revision == 0].set_index("obs")["value"]
    m0 = pd.Timestamp("2020-03-09")
    a = lv.loc[:m0 - pd.Timedelta(days=1)].iloc[-1]
    b = lv.loc[:m0 + pd.Timedelta(days=6)].iloc[-1]
    res["pit_check_vix_2020-03-09"] = {"innov": float(Z.loc[m0, "VIX"]), "fri_to_fri": float(math.log(b / a))}
    ck["fred_pit_unit"] = abs(res["pit_check_vix_2020-03-09"]["innov"] - res["pit_check_vix_2020-03-09"]["fri_to_fri"]) < 1e-12
    fitZ = Z.loc[C.F_FIT0:C.F_FIT1]
    # ADF + KPSS (house rule) on each innovation in the fit window
    from statsmodels.tsa.stattools import adfuller, kpss

    stn = {}
    for k in Z.columns:
        x = fitZ[k].dropna().to_numpy()
        try:
            kp = kpss(x, regression="c", nlags="auto")[1]
        except Exception:  # noqa: BLE001
            kp = float("nan")
        stn[k] = {"adf_p": float(adfuller(x, autolag="AIC")[1]), "kpss_p": float(kp), "n": int(len(x))}
    res["stationarity"] = stn
    ck["innovations_adf_reject_unit_root_all"] = all(v["adf_p"] < 0.05 for v in stn.values())
    res["kpss_rejects_5pct"] = [k for k, v in stn.items() if not v["kpss_p"] > 0.05]   # reported (assumption check), not a gate
    fit = C.fit_factor(fitZ)
    C.save("factor_fit.json", fit)
    fit21 = C.fit_factor(Z.loc[pd.Timestamp("2021-01-04"):C.F_FIT1])
    res["factor"] = {k: fit[k] for k in ("k", "silhouette", "clusters", "largest", "vif", "cond", "n_fit")}
    res["factor_2021_fit"] = {k: fit21[k] for k in ("k", "silhouette", "clusters", "largest")}
    C.log("[build] factor", round(time.time() - t0), fit["k"], fit["clusters"][fit["largest"]]["members"])
    # ---------------------------------------------------------------- tail design: study weeks, shock flags, vol state
    tw = tail_design(wk, Z, fit, es)
    res["tail_counts"] = tw["counts"]
    ck["shock_weeks_about_56"] = 50 <= tw["counts"]["IS_shock"] <= 62
    # D-BOOK-MACROEXPO: marginal loadings of each sleeve on the cluster PCs (no sleeve-to-sleeve statistic)
    res["macroexpo"] = macroexpo(tw, Z, fit)
    # ledger family labels on origin
    fam = {k: C.ledger_family(k) for k in (C.FAM_SMILE, C.FAM_TAIL, C.FAM_D)}
    res["ledger_family"] = fam
    ck["ledger_family_labels"] = fam == {C.FAM_SMILE: "TREND", C.FAM_TAIL: "FORECAST", C.FAM_D: "FORECAST"}
    res["n_trials"] = {f: C.n_trials(f) for f in ("TREND", "FORECAST", "PROGRAM")}
    res["secs"] = round(time.time() - t0, 1)
    C.save("premise_build.json", res)
    C.log("[build] done", res["secs"], {k: v for k, v in ck.items()})
    return res


def tail_design(wk: pd.DataFrame, Z: pd.DataFrame, fit: dict, es: pd.Series) -> dict:
    """Standardised sleeve weeks (x, y), F, shock flags (IS deciles) and the vol state (ES realised / ex-ante) per week."""
    x = C.week_std(wk["contrib_CRYPTO"])
    y = C.week_std(wk["contrib_FUT"])
    F = C.factor_scores(Z.reindex(wk.index), fit)
    # vol state: ES realised vol in the week over its ex-ante daily sigma x sqrt(n) (daily EWM before the week)
    v = C.ewm_var_before(es.to_numpy(float), C.HL_D, C.SEED_D)
    d = pd.DataFrame({"l": es.to_numpy(float), "v": v}, index=es.index)
    wsd = (d.index - pd.to_timedelta(d.index.day_of_week, unit="D")).normalize()
    g = d.groupby(wsd)
    state = (np.sqrt(g["l"].apply(lambda s: float((s ** 2).sum()))) / np.sqrt(g["v"].first() * g.size())).reindex(wk.index)
    ok = x.notna() & y.notna() & F.notna() & state.notna()
    is_ = ok & (wk.seg == "IS")
    ho = ok & (wk.seg == "HO")
    lo_c, hi_c = float(F[is_].quantile(C.SHOCK_Q)), float(F[is_].quantile(1 - C.SHOCK_Q))
    shock = (F <= lo_c) | (F >= hi_c)
    counts = {"IS_weeks": int(is_.sum()), "HO_weeks": int(ho.sum()), "IS_shock": int((shock & is_).sum()), "HO_shock": int((shock & ho).sum()),
              "dropped_burnin_IS": int(((wk.seg == "IS") & ~ok).sum()), "F_cut_lo": lo_c, "F_cut_hi": hi_c}
    st_is = state[is_].to_numpy()
    edges = np.quantile(st_is, np.linspace(0, 1, 6)[1:-1])
    strata = np.searchsorted(edges, st_is, side="right")
    counts["shock_by_vol_quintile"] = np.bincount(strata[shock[is_].to_numpy()], minlength=5).tolist()
    counts["weeks_by_vol_quintile"] = np.bincount(strata, minlength=5).tolist()
    return {"x": x, "y": y, "F": F, "state": state, "is": is_, "ho": ho, "shock": shock, "counts": counts, "cuts": (lo_c, hi_c)}


def macroexpo(tw: dict, Z: pd.DataFrame, fit: dict) -> dict:
    """Each sleeve's marginal loadings on the cluster PCs (IS: joint OLS with HAC t; rolling 52 weeks: quantiles), the
    loadings on F alone (used by the planted factor worlds) and the VIFs of the cluster PCs vs the raw innovations."""
    idx = tw["x"].index
    P = pd.DataFrame({f"PC{c}": C.factor_scores(Z.reindex(idx), fit, c) for c in fit["clusters"]})
    is_ = tw["is"].to_numpy() & P.notna().all(axis=1).to_numpy()
    out = {"pcs": list(P.columns), "members": {f"PC{c}": fit["clusters"][c]["members"] for c in fit["clusters"]}}
    Xp = P[is_].to_numpy()
    Xp = (Xp - Xp.mean(axis=0)) / Xp.std(axis=0, ddof=1)
    X = np.column_stack([np.ones(len(Xp)), Xp])
    Rp = np.corrcoef(Xp.T) if Xp.shape[1] > 1 else np.ones((1, 1))
    out["vif_pcs_IS"] = np.diag(np.linalg.inv(Rp)).tolist() if Xp.shape[1] > 1 else [1.0]
    out["cond_pcs_IS"] = float(np.linalg.cond(Xp))
    Zr = Z.reindex(idx)[is_]
    Zs = ((Zr - Zr.mean()) / Zr.std(ddof=1)).to_numpy()
    out["vif_raw_IS"] = dict(zip(Z.columns, np.diag(np.linalg.inv(np.corrcoef(Zs.T))).tolist()))
    out["cond_raw_IS"] = float(np.linalg.cond(Zs))
    Ft = tw["F"][is_]
    Ft = (Ft - Ft.mean()) / Ft.std(ddof=1)
    for nm in ("x", "y"):
        yv = tw[nm].to_numpy()[is_]
        b = np.linalg.lstsq(X, yv, rcond=None)[0]
        out[f"{nm}_IS_loadings"] = dict(zip(P.columns, b[1:].tolist()))
        out[f"{nm}_IS_hac_t"] = dict(zip(P.columns, [C.nw_t(X, yv, j + 1, 4) for j in range(Xp.shape[1])]))
        out[f"{nm}_IS_beta_F"] = float(C.corr(yv, Ft.to_numpy()))
        roll = []
        yy, XX = tw[nm].to_numpy(), P.to_numpy()
        for t in range(52, len(idx) + 1):
            sl = slice(t - 52, t)
            okr = np.isfinite(yy[sl]) & np.isfinite(XX[sl]).all(axis=1)
            if okr.sum() < 40:
                continue
            Xr = XX[sl][okr]
            Xr = (Xr - Xr.mean(axis=0)) / Xr.std(axis=0, ddof=1)
            roll.append(np.linalg.lstsq(np.column_stack([np.ones(len(Xr)), Xr]), yy[sl][okr], rcond=None)[0][1:])
        roll = np.array(roll)
        out[f"{nm}_roll52_q10_q50_q90"] = {P.columns[j]: [C.q(roll[:, j], 0.1), C.q(roll[:, j], 0.5), C.q(roll[:, j], 0.9)]
                                           for j in range(roll.shape[1])} if len(roll) else {}
    out["note"] = "marginal loadings of each sleeve on macro PCs; no sleeve-to-sleeve correlation is computed in the premise"
    return out


# ============================================================================ nulls: MEC-V11-SMILE
def smile_inputs():
    off = pd.read_parquet(C.ROOT / "data" / "research" / "futtail" / "v11_official.parquet")["V11"]
    es = pd.read_parquet(C.OUT / "panel_series.parquet")["ES"].dropna()
    sf = C.smile_frame(off, es)
    m = C.smile_cell(sf.index, "IS")
    v, e = sf.v.to_numpy()[m], sf.e.to_numpy()[m]
    per = {p: C.smile_cell(sf.index[m], p) for p in C.SMILE_PERIODS}
    return sf, v, e, per


def c_cells(v: np.ndarray, e: np.ndarray, per: dict) -> tuple[float, dict]:
    return C.coef_c(v, e), {p: C.coef_c(v[mk], e[mk]) for p, mk in per.items()}


def smile_rule(v, e, per, fixed_lo, fixed_hi, rng, B=B_RULE) -> tuple[str, float, float, float, dict]:
    """The registered rule on one (v, e): c_IS, periods, the centred month-block bootstrap lines, widest with the fixed lines."""
    c, cp = c_cells(v, e, per)
    cb = C.coef_c_boot(v, e, C.sb_idx(len(v), B, C.BLOCK_M, rng)) - c
    lo, hi = min(fixed_lo, C.q(cb, C.LO_Q)), max(fixed_hi, C.q(cb, C.HI_Q))
    return C.smile_verdict(c, cp, lo, hi), c, lo, hi, cp


def nulls_smile() -> dict:
    rng = np.random.default_rng(C.SEED)
    sf, v, e, per = smile_inputs()
    n = len(v)
    shifts = [k for k in range(1, n) if min(k, n - k) >= N_SHIFT_MIN]
    # (ii) shifted pairing: V11's months paired with ES's months >= 24 months away (circular over IS)
    Vs = np.stack([np.roll(v, k) for k in shifts])
    c_shift = C.coef_c_many(Vs, e)
    c_shift_p = {p: C.coef_c_many(Vs[:, mk], e[mk]) for p, mk in per.items()}
    # (iii) planted linear worlds: v* = beta e + sqrt(1 - beta^2) noise, noise = V11's own months shifted (>= 24) or Student-t(4)
    fam = {"shift_raw": c_shift, "shift_c": c_shift - np.median(c_shift)}
    for bta in BETAS:
        ks = rng.choice(shifts, N_PLANT)
        Vn = np.stack([np.roll(v, k) for k in ks])
        fam[f"lin_shiftnoise_b{bta:+.1f}"] = C.coef_c_many(bta * e + math.sqrt(1 - bta * bta) * Vn, e)
        T4 = rng.standard_t(4, (N_PLANT, n)) / math.sqrt(2.0)
        fam[f"lin_t4_b{bta:+.1f}"] = C.coef_c_many(bta * e + math.sqrt(1 - bta * bta) * T4, e)
    lines = C.lines_of(fam)
    per_lines = {p: C.lines_of({"shift_raw": c_shift_p[p], "shift_c": c_shift_p[p] - np.median(c_shift_p[p])}) for p in per}
    fixed_lo, fixed_hi = lines["lo"], lines["hi"]
    # full-rule false rates (each world its own centred bootstrap)
    rates = {}
    naive = {}
    X = C.quad_X(e)
    for name in ("shift", "lin_t4_b+0.0", "lin_t4_b+0.3", "lin_shiftnoise_b+0.3", "lin_t4_b-0.3"):
        verd = []
        nv = []
        for w in range(N_RULE):
            if name == "shift":
                k = shifts[rng.integers(len(shifts))]
                vw = np.roll(v, k)
            else:
                bta = float(name.split("_b")[1])
                noise = np.roll(v, rng.choice(shifts)) if "shiftnoise" in name else rng.standard_t(4, n) / math.sqrt(2.0)
                vw = bta * e + math.sqrt(1 - bta * bta) * noise
            vd, c, lo, hi, cp = smile_rule(vw, e, per, fixed_lo, fixed_hi, rng)
            verd.append(vd)
            nv.append(c > 0 and C.nw_t(X, vw, 2, 6) > 1.645)
        rates[name] = {"false_support": float(np.mean([x == "supports" for x in verd])),
                       "false_contradict": float(np.mean([x == "contradicts" for x in verd]))}
        naive[name] = {"c_gt0_nw_t_1.645": float(np.mean(nv))}
    # naive 2-of-3 clause alone and pooled line alone (in the shifted family)
    two3 = float(np.mean(np.sum(np.stack([c_shift_p[p] > 0 for p in per]), axis=0) >= 2))
    # power: planted smile worlds v* = c_p (e^2 - mean e^2) + noise (V11's shifted months), full rule
    power = {}
    for cp_ in C_EFFECTS:
        hits, hits_pool = [], []
        for w in range(N_RULE):
            noise = np.roll(v, rng.choice(shifts))
            vw = cp_ * (e * e - np.mean(e * e)) + noise
            vd, c, lo, hi, cpp = smile_rule(vw, e, per, fixed_lo, fixed_hi, rng)
            hits.append(vd == "supports")
            hits_pool.append(c > hi)
        power[f"{cp_:.2f}"] = {"power": float(np.mean(hits)), "power_pooled_clause": float(np.mean(hits_pool)),
                               "power_haircut": float(np.mean(hits)) * C.HAIRCUT}
    # IP-1: HO (6 months) and a 24-month later window; planted worlds with t4 noise scaled like V11's months, c_p 0.10 / 0.20
    sd_v = float(np.std(v, ddof=1))
    ip1 = {}
    for nm, nn in (("HO_6m", 6), ("later_24m", 24)):
        out = {}
        for cp_ in (0.10, 0.20):
            hits = []
            for w in range(N_RULE):
                ee = e[rng.integers(0, n, nn)]
                vw = cp_ * (ee * ee - 1.0) + sd_v * rng.standard_t(4, nn) / math.sqrt(2.0)
                if nn <= 6:
                    hits.append(False)          # HO is descriptive (3 parameters on 6 months): no decisive read
                    continue
                c = C.coef_c(vw, ee)
                cb = C.coef_c_boot(vw, ee, C.sb_idx(nn, 200, C.BLOCK_M, rng)) - c
                null = np.array([C.coef_c(sd_v * rng.standard_t(4, nn) / math.sqrt(2.0), ee) for _ in range(200)])
                hits.append(c > max(C.q(cb, C.HI_Q), C.q(null, C.HI_Q)))
            out[f"{cp_:.2f}"] = float(np.mean(hits)) * C.HAIRCUT
        ip1[nm] = out
    return {"n_months_IS": n, "n_shifts": len(shifts), "lines_IS": lines, "lines_periods": per_lines,
            "fixed_lo": fixed_lo, "fixed_hi": fixed_hi, "rule_false_rates": rates, "naive_false_rates": naive,
            "naive_two_of_three_shift": two3, "power": power, "ip1": ip1,
            "sd_e_sq_IS": float(np.std(e * e, ddof=1)), "e_kurtosis_IS": float(pd.Series(e).kurt()),
            "note": "c computed only on shifted, planted or resampled worlds; the real pairing's c is not computed here"}


# ============================================================================ nulls: MEC-V1C-MACROTAIL
def tail_inputs():
    wk = C.v1c_weeks()
    Z = pd.read_parquet(C.OUT / "innovations.parquet")
    fit = C.load("factor_fit.json")
    es = pd.read_parquet(C.OUT / "panel_series.parquet")["ES"].dropna()
    tw = tail_design(wk, Z, fit, es)
    is_ = tw["is"].to_numpy()
    x, y = tw["x"].to_numpy()[is_], tw["y"].to_numpy()[is_]
    sh = tw["shock"].to_numpy()[is_]
    st = tw["state"].to_numpy()[is_]
    F = tw["F"].to_numpy()[is_]
    return tw, x, y, sh, st, F


def rms5(a: np.ndarray) -> np.ndarray:
    s = pd.Series(a * a).rolling(5, center=True, min_periods=3).mean().to_numpy()
    s = np.sqrt(s)
    return s / math.sqrt(np.mean(s * s))


def draw_pair(n, rho, rng, kind="g", df=4.0):
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + math.sqrt(1 - rho * rho) * rng.standard_normal(n)
    if kind == "t":
        w = np.sqrt(rng.chisquare(df, n) / (df - 2.0))
        z1, z2 = z1 / w, z2 / w
    return z1, z2


def tail_rule(xw, yw, sh, st, fixed_lo, fixed_hi, rng, B=B_RULE):
    g = C.gap(xw, yw, sh)
    pl = C.vol_matched(xw, yw, sh, st, B, rng)
    bt = C.gap_boot(xw, yw, sh, C.sb_idx(len(xw), B, C.BLOCK_W, rng)) - g
    lo = min(fixed_lo, C.q(pl, C.LO_Q), C.q(bt, C.LO_Q))
    hi = max(fixed_hi, C.q(pl, C.HI_Q), C.q(bt, C.HI_Q))
    return C.tail_verdict(g, lo, hi), g, lo, hi


def nulls_tail(build: dict) -> dict:
    rng = np.random.default_rng(C.SEED + 1)
    tw, x, y, sh, st, F = tail_inputs()
    n = len(x)
    sx, sy = rms5(x), rms5(y)
    Ft = (F - F.mean()) / F.std(ddof=1)
    bx, by = build["macroexpo"]["x_IS_beta_F"], build["macroexpo"]["y_IS_beta_F"]
    fam = {}

    def world(kind, rho):
        if kind in ("g", "t"):
            z1, z2 = draw_pair(n, rho, rng, kind)
            return sx * z1, sy * z2
        u1, u2 = draw_pair(n, rho, rng, "g")
        return bx * Ft + math.sqrt(1 - bx * bx) * u1, by * Ft + math.sqrt(1 - by * by) * u2

    specs = [("g", r) for r in RHOS] + [("t", r) for r in RHOS] + [("fac", r) for r in RHO_U]
    for kind, rho in specs:
        gs = np.array([C.gap(*world(kind, rho), sh) for _ in range(N_TAIL)])
        fam[f"{kind}_rho{rho:.2f}_raw"] = gs
        fam[f"{kind}_rho{rho:.2f}_c"] = gs - np.median(gs)
    lines = C.lines_of(fam)
    fixed_lo, fixed_hi = lines["lo"], lines["hi"]
    rates = {}
    naive = {}
    for kind, rho in [("g", 0.25), ("t", 0.25), ("t", 0.5), ("fac", 0.0), ("fac", 0.25)]:
        verd, nv, nv2 = [], [], []
        for w in range(N_RULE // 2):
            xw, yw = world(kind, rho)
            vd, g, lo, hi = tail_rule(xw, yw, sh, st, fixed_lo, fixed_hi, rng)
            verd.append(vd)
            # naive: Fisher-z test of corr(shock) vs corr(other), one-sided 5 %
            r1, r0 = C.corr(xw[sh], yw[sh]), C.corr(xw[~sh], yw[~sh])
            zf = (np.arctanh(r1) - np.arctanh(r0)) / math.sqrt(1 / (sh.sum() - 3) + 1 / ((~sh).sum() - 3))
            nv.append(zf > 1.645)
            bt = C.gap_boot(xw, yw, sh, C.sb_idx(n, 200, C.BLOCK_W, rng)) - g
            nv2.append(g > C.q(bt, 0.95))
        rates[f"{kind}_rho{rho:.2f}"] = {"false_support": float(np.mean([v == "supports" for v in verd])),
                                         "false_contradict": float(np.mean([v == "contradicts" for v in verd]))}
        naive[f"{kind}_rho{rho:.2f}"] = {"fisher_z_1.645": float(np.mean(nv)), "bootstrap_only": float(np.mean(nv2))}
    # power: correlation rho0 in calm weeks and rho0 + delta in shock weeks, the real vol paths, full rule
    power = {}
    for dl in G_EFFECTS:
        hits = []
        for w in range(N_RULE // 3):
            z1, z2 = draw_pair(n, 0.1, rng, "g")
            a1, a2 = draw_pair(n, min(0.1 + dl, 0.95), rng, "g")
            z1, z2 = np.where(sh, a1, z1), np.where(sh, a2, z2)
            vd, g, lo, hi = tail_rule(sx * z1, sy * z2, sh, st, fixed_lo, fixed_hi, rng)
            hits.append(vd == "supports")
        power[f"{dl:.1f}"] = {"power": float(np.mean(hits)), "power_haircut": float(np.mean(hits)) * C.HAIRCUT}
    # IP-1: HO (about 23 weeks, about 5 shock weeks) and a 52-week later window (about 10 shock weeks), delta 0.3 / 0.4
    ip1 = {}
    for nm, nn, nsh in (("HO", int(build["tail_counts"]["HO_weeks"]), int(build["tail_counts"]["HO_shock"])), ("later_52w", 52, 10)):
        out = {}
        for dl in (0.3, 0.4):
            hits = []
            for w in range(200):
                shw = np.zeros(nn, bool)
                shw[rng.choice(nn, max(nsh, 3), replace=False)] = True
                z1, z2 = draw_pair(nn, 0.1, rng, "t")
                a1, a2 = draw_pair(nn, 0.1 + dl, rng, "t")
                z1, z2 = np.where(shw, a1, z1), np.where(shw, a2, z2)
                g = C.gap(z1, z2, shw)
                nul = np.array([C.gap(*draw_pair(nn, r, rng, "t"), shw) for r in (0.0, 0.25, 0.5) for _ in range(70)])
                hits.append(g > C.q(nul, C.HI_Q))
            out[f"{dl:.1f}"] = float(np.mean(hits)) * C.HAIRCUT
        ip1[nm] = out
    return {"n_weeks_IS": n, "n_shock_IS": int(sh.sum()), "beta_F": {"x": bx, "y": by}, "lines_IS": lines, "fixed_lo": fixed_lo,
            "fixed_hi": fixed_hi, "rule_false_rates": rates, "naive_false_rates": naive, "power": power, "ip1": ip1,
            "note": "gaps computed only on planted worlds (real vol paths, real F, marginal loadings); the real pairing is not used"}


def nulls() -> dict:
    b = C.load("premise_build.json")
    t0 = time.time()
    sm = nulls_smile()
    C.log("[nulls] smile", round(time.time() - t0), sm["fixed_lo"], sm["fixed_hi"], sm["rule_false_rates"])
    tl = nulls_tail(b)
    C.log("[nulls] tail", round(time.time() - t0), tl["fixed_lo"], tl["fixed_hi"], tl["rule_false_rates"])
    out = {"smile": sm, "tail": tl, "secs": round(time.time() - t0, 1)}
    C.save("premise_nulls.json", out)
    return out


def assemble() -> dict:
    b, nl = C.load("premise_build.json"), C.load("premise_nulls.json")
    ck = dict(b["checks"])
    sm, tl = nl["smile"], nl["tail"]
    ck["smile_rule_false_support_le_5pct"] = all(v["false_support"] <= 0.05 for v in sm["rule_false_rates"].values())
    ck["smile_rule_false_contradict_le_5pct"] = all(v["false_contradict"] <= 0.05 for v in sm["rule_false_rates"].values())
    ck["tail_rule_false_support_le_5pct"] = all(v["false_support"] <= 0.05 for v in tl["rule_false_rates"].values())
    ck["tail_rule_false_contradict_le_5pct"] = all(v["false_contradict"] <= 0.05 for v in tl["rule_false_rates"].values())
    out = {"version": C.VERSION, "checks": ck, "n_pass": f"{sum(bool(v) for v in ck.values())} / {len(ck)}",
           "all_pass": all(bool(v) for v in ck.values()), "build": b, "nulls": nl,
           "registered": {"smile_fixed_lo": sm["fixed_lo"], "smile_fixed_hi": sm["fixed_hi"], "tail_fixed_lo": tl["fixed_lo"],
                          "tail_fixed_hi": tl["fixed_hi"], "factor_members": b["factor"]["clusters"][b["factor"]["largest"]]["members"],
                          "F_cuts": [b["tail_counts"]["F_cut_lo"], b["tail_counts"]["F_cut_hi"]]}}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], {k: v for k, v in ck.items() if not v})
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["build", "nulls", "assemble"]):
        {"build": build, "nulls": nulls, "assemble": assemble}[step]()
