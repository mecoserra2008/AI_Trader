"""SPRFX study: run every registered test (H-SPRFX-1..12) and write data/research/sprfx/{results.json, tables, charts}.

    python -m ai_trader.research.sprfx.study run
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.sprfx import core as C
from ai_trader.research.sprfx import data as D
from ai_trader.research.sprgb import core as SG

OUT = D.OUT
CHARTS = OUT / "charts"
GATE_KW = {"n_boot": 499, "n_placebo": 299}


def _seg(idx: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    t = idx.tz_convert(None) if idx.tz is not None else idx
    return {"llm_in_sample": np.asarray(t < C.CUT), "clean_holdout": np.asarray(t >= C.CUT)}


def _mean_t(x: pd.Series, lag: int = 5) -> dict:
    v = x.dropna().to_numpy(float)
    if len(v) < 10:
        return {"n": len(v)}
    r = C.nw(v, np.ones((len(v), 1)), lag)
    return {"n": len(v), "mean_bp": float(1e4 * r["beta"][0]), "t": float(r["t"][0]), "ann_pct": float(100 * 252 * r["beta"][0])}


def _row(r: dict, names: list[str], scale: float = 1.0) -> dict:
    return {nm: {"b": float(r["beta"][i] * scale), "t": float(r["t"][i])} for i, nm in enumerate(names)} | {"r2": r["r2"], "n": r["n"]}


# ====================================================================== A. the gap and the carry
def decomposition(d: pd.DataFrame, h: pd.DataFrame) -> dict:
    out: dict = {}
    snap = json.loads((D.ROOT / "data/research/pairs/raw/index_components_20261208.json").read_text())

    def comp(sym: str) -> dict:
        x = snap[sym]
        return {"index": float(x["lastPrice"]), "ts": str(pd.to_datetime(int(x["updateTime"]), unit="ms")),
                "components": {f"{c['exchange']}:{c['spotPair']}": (float(c["equivalentPrice"]), float(c["weight"])) for c in x["components"]}}
    cl, bz = comp("CLUSDT"), comp("BZUSDT")
    w_f, w_g = cl["components"]["Pyth:Commodities.CLLF7/USD"][0], cl["components"]["Pyth:Commodities.CLLG7/USD"][0]
    b_g, b_h = bz["components"]["Pyth:Commodities.BRENTG7/USD"][0], bz["components"]["Pyth:Commodities.BRENTH7/USD"][0]
    s_idx = math.log(cl["index"] / bz["index"])
    same = math.log(w_g / b_g)                        # WTI Feb-27 vs Brent Feb-27: the cash grade / location differential
    cl_mix = math.log(cl["index"] / w_g)              # the CL index leans to the Jan-27 contract (higher in backwardation)
    bz_mix = math.log(bz["index"] / b_g)              # the BZ index leans to Mar-27 (lower in backwardation)
    out["snapshot_20261208"] = {
        "cl_index": cl["index"], "bz_index": bz["index"], "usd_gap_index": cl["index"] - bz["index"], "s_index": s_idx,
        "wti_jan27": w_f, "wti_feb27": w_g, "brent_feb27": b_g, "brent_mar27": b_h,
        "a_same_month_feb27_log": same, "a_same_month_feb27_usd": w_g - b_g,
        "b_cl_index_vs_wti_feb_log": cl_mix, "b_bz_index_vs_brent_feb_log": bz_mix, "b_month_mix_log": cl_mix - bz_mix,
        "wti_calendar_jan_feb_log": math.log(w_f / w_g), "brent_calendar_feb_mar_log": math.log(b_g / b_h),
        "check_sum_log": same + cl_mix - bz_mix, "components_cl": cl["components"], "components_bz": bz["components"]}
    # perps: last vs index (basis) and funding, latest day and averages
    hh = h.copy()
    hh["basis_cl"] = np.log(hh.cl / hh.cl_idx)
    hh["basis_bz"] = np.log(hh.bz / hh.bz_idx)
    last = hh.iloc[-1]
    out["perps_latest"] = {"ts": str(hh.index[-1]), "cl": float(last.cl), "bz": float(last.bz), "usd_gap": float(last.cl - last.bz),
                           "s_perp": float(last.s), "s_index": float(last.s_idx), "basis_cl_bp": float(1e4 * last.basis_cl),
                           "basis_bz_bp": float(1e4 * last.basis_bz)}
    m = hh.resample("ME").agg({"s": "mean", "s_idx": "mean", "basis_cl": "mean", "basis_bz": "mean", "f_cl": "sum", "f_bz": "sum", "fd": "sum",
                               "cl": "mean", "bz": "mean"})
    m["usd_gap"] = m.cl - m.bz
    out["perps_monthly"] = {str(k.date()): {c: float(v) for c, v in r.items()} for k, r in m.iterrows()}
    # cash: front-front vs same-month (SPRGB construction (d) on our panel, flipped to log CL / BZ)
    same_m = d[d.same_month].groupby(d[d.same_month].index.to_period("M")).tail(1)
    out["cash_latest"] = {"date": str(d.index[-1].date()), "cl": float(d.cl.iloc[-1]), "bz": float(d.bz.iloc[-1]), "s": float(d.s.iloc[-1]),
                          "usd": float(d.usd.iloc[-1]), "same_month": bool(d.same_month.iloc[-1]),
                          "last_same_month_obs": {"date": str(same_m.index[-1].date()), "s": float(same_m.s.iloc[-1]), "usd": float(same_m.usd.iloc[-1])}}
    eras = {}
    for nm, a, b in C.ERAS:
        e = d[(d.index >= a) & (d.index < b)]
        sm = same_m[(same_m.index >= a) & (same_m.index < b)]
        eras[nm] = {"s_front_mean": float(e.s.mean()), "usd_front_mean": float(e.usd.mean()), "s_same_month_mean": float(sm.s.mean()) if len(sm) else None,
                    "usd_same_month_mean": float(sm.usd.mean()) if len(sm) else None,
                    "mix_effect_log": float(e.s.mean() - sm.s.mean()) if len(sm) else None}
    out["levels_by_era"] = eras
    return out


def carry(d: pd.DataFrame, h: pd.DataFrame) -> dict:
    out: dict = {}
    sg = _seg(d.index)
    # cash rolled long CL / short BZ: roll-clean drift (= what the rolled holder earns) and the roll-gap differential
    for nm, col in (("registered_roll_day", "ds"), ("robust_roll_window", "ds_w")):
        out[f"cash_{nm}"] = {k: _mean_t(d[col][m]) for k, m in sg.items()} | {"post2016_is": _mean_t(d[col][(d.index >= C.Y16) & sg["llm_in_sample"]])}
    by = {}
    for nm, a, b in C.ERAS:
        m = (d.index >= a) & (d.index < b)
        e = d[m]
        yrs = max(len(e) / 252, 1e-9)
        by[nm] = {"clean_ds_bp_day": float(1e4 * e.ds.mean()), "clean_ds_w_bp_day": float(1e4 * e.ds_w.mean()),
                  "rolled_holder_pct_yr": float(100 * 252 * e.ds.mean()),
                  "roll_gap_cl_bp_per_roll": float(1e4 * e.ds_raw[e.roll_cl & ~e.roll_bz].mean()),
                  "roll_gap_bz_bp_per_roll": float(1e4 * e.ds_raw[e.roll_bz & ~e.roll_cl].mean()),
                  "roll_yield_diff_pct_yr": float(-100 * e.ds_raw[e.roll].sum() / yrs),
                  "level_change": float(e.s.iloc[-1] - e.s.iloc[0])}
    out["cash_by_era"] = by
    # perps: daily funding differential paid to long CL / short BZ, and the static book decomposition
    fd = h.fd.resample("1D").sum()
    fd = fd[fd.index >= "2026-05-14"]
    out["perp_funding_daily"] = {"may_jun": _mean_t(fd[fd.index < "2026-07-01"]), "jul_dec": _mean_t(fd[fd.index >= "2026-07-01"]),
                                 "all": _mean_t(fd), "f_cl_bp_day": float(1e4 * h.f_cl[h.index >= "2026-05-14"].resample("1D").sum().mean()),
                                 "f_bz_bp_day": float(1e4 * h.f_bz[h.index >= "2026-05-14"].resample("1D").sum().mean()),
                                 "last_7d_bp_day": float(1e4 * fd.iloc[-7:].mean()), "last_30d_bp_day": float(1e4 * fd.iloc[-30:].mean())}
    hh = h[h.index >= "2026-05-14"]
    R = (np.expm1(hh.r_cl) - np.expm1(hh.r_bz)).fillna(0)
    out["perp_static_decomp"] = {"start": str(hh.index[0]), "end": str(hh.index[-1]), "s_start": float(hh.s.iloc[0]), "s_end": float(hh.s.iloc[-1]),
                                 "price_pnl_pct": float(100 * R.sum()), "funding_pct": float(100 * hh.fd.sum()),
                                 "costs_pct_rt_mt": float(2 * C.COST["MT"] / 100), "ds_total": float(hh.s.iloc[-1] - hh.s.iloc[0]),
                                 "index_ds_total": float(hh.s_idx.iloc[-1] - hh.s_idx.iloc[0])}
    return out


def index_roll_diag(d: pd.DataFrame, h: pd.DataFrame) -> dict:
    """Do the Bybit indices roll with the exchange calendar? Compare the 20:00 UTC perp / index spread with the cash front
    spread (CL=F / BZ=F close) on the cash roll days, and on days when the two fronts are the same vs different months."""
    x = h[["s", "s_idx"]].copy()
    x = x[x.index.hour == 20]
    x.index = x.index.tz_convert(None).normalize()
    j = d[["s", "ds", "ds_raw", "roll", "roll_cl", "roll_bz", "same_month"]].join(x.add_prefix("p_"), how="inner")
    j["dp"] = j.p_s_idx.diff()
    j["dperp"] = j.p_s.diff()
    j["gap"] = j.p_s_idx - j.s
    out = {"days": int(len(j)), "start": str(j.index[0].date())}
    for nm, m in (("cl_roll_days", j.roll_cl), ("bz_roll_days", j.roll_bz), ("other_days", ~j.roll)):
        out[nm] = {"n": int(m.sum()), "cash_ds_raw_bp": float(1e4 * j.ds_raw[m].mean()), "index_ds_bp": float(1e4 * j.dp[m].mean()),
                   "abs_cash_bp": float(1e4 * j.ds_raw[m].abs().mean()), "abs_index_bp": float(1e4 * j.dp[m].abs().mean())}
    out["index_minus_cash_front"] = {"same_month_days": float(j.gap[j.same_month].mean()), "diff_month_days": float(j.gap[~j.same_month].mean()),
                                     "n_same": int(j.same_month.sum()), "n_diff": int((~j.same_month).sum())}
    ok = ~j.roll & j.dperp.notna()
    out["corr_perp_vs_cash_clean"] = float(np.corrcoef(j.dperp[ok], j.ds[ok])[0, 1])
    out["sd_perp_daily_pct"] = float(100 * j.dperp.std())
    out["sd_cash_clean_daily_pct"] = float(100 * j.ds[ok].std())
    return out


# ====================================================================== B. distributed lags
def adl(d: pd.DataFrame, ycol: str = "ds") -> dict:
    out: dict = {}
    sg = _seg(d.index)
    dfi = d[["ds", "ds_w", "r_cl", "r_bz", "r_oil", "s"]].copy()
    dfi["y"] = dfi[ycol]
    for x in ("r_cl", "r_bz", "r_oil"):
        tr = dfi[sg["llm_in_sample"]]
        sel = C.bic_select(tr, "y", x)
        p, k = sel["p"], sel["k"]
        res = {"bic": sel}
        y, X, names = C.lagmat(dfi, "y", x if k >= 0 else None, p, max(k, 0))
        r = C.nw(y[sg["llm_in_sample"]], X[sg["llm_in_sample"]])
        res["fit_is"] = _row(r, names)
        lagged = [i for i, nm in enumerate(names) if nm.startswith(x) and not nm.endswith("_l0")]
        res["wald_lags_1k"] = C.wald(r, lagged) if k >= 1 else {"note": "BIC chose k <= 0: no lagged oil term"}
        # fixed lags 1..5 for comparison
        y5, X5, n5 = C.lagmat(dfi, "y", x, p, 5)
        r5 = C.nw(y5[sg["llm_in_sample"]], X5[sg["llm_in_sample"]])
        res["wald_fixed_1_5"] = C.wald(r5, [i for i, nm in enumerate(n5) if nm.startswith(x) and not nm.endswith("_l0")])
        res["wald_fixed_1_5_holdout"] = C.wald(C.nw(y5[sg["clean_holdout"]], X5[sg["clean_holdout"]]),
                                               [i for i, nm in enumerate(n5) if nm.startswith(x) and not nm.endswith("_l0")])
        # dynamic multipliers on the BIC model (k >= 0), cumulative response of s to a 1-sd move in x
        if k >= 0:
            a = np.array([r["beta"][names.index(f"y_l{i}")] for i in range(1, p + 1)])
            b = np.array([r["beta"][names.index(f"{x}_l{j}")] for j in range(0, k + 1)])
            sdx = float(dfi[x][sg["llm_in_sample"]].std())
            cm = np.cumsum(C.dyn_multipliers(a, b, 20)) * sdx * 1e4
            res["cum_response_bp_per_1sd"] = {"sd_x_pct": 100 * sdx, "h0": float(cm[0]), "h1": float(cm[1]), "h5": float(cm[5]), "h20": float(cm[20])}
        # predictive (lag-only) model: OOS R^2 in the holdout vs the in-sample mean
        kk = max(k, 5) if k < 1 else k
        yl, Xl, nl = C.lagmat(dfi, "y", x, p, kk, lag0=False)
        ok = np.isfinite(yl) & np.all(np.isfinite(Xl), axis=1)
        tr_m, te_m = ok & sg["llm_in_sample"], ok & sg["clean_holdout"]
        rl = C.nw(yl[tr_m], Xl[tr_m])
        pred = Xl[te_m] @ rl["beta"]
        e1 = yl[te_m] - pred
        e0 = yl[te_m] - yl[tr_m].mean()
        res["oos_r2_holdout"] = float(1 - (e1 @ e1) / (e0 @ e0))
        res["oos_lags"] = kk
        res["ho_n"] = int(te_m.sum())
        # ECM: add s_{t-1} (the raw front level: ADF rejects in-sample, KPSS also rejects -> both_reject; DF caveat on t)
        ye, Xe, ne = C.lagmat(dfi, "y", x if k >= 0 else None, p, max(k, 0), ecm="s")
        for seg_nm, mm in (("llm_in_sample", sg["llm_in_sample"]), ("is_2007_2015", np.asarray(d.index < C.Y16)),
                           ("is_2016_2026H1", np.asarray((d.index >= C.Y16) & (d.index < C.CUT)))):
            re = C.nw(ye[mm], Xe[mm])
            g = float(re["beta"][-1])
            res[f"ecm_{seg_nm}"] = {"gamma": g, "t_df": float(re["t"][-1]), "hl_days": float(math.log(0.5) / math.log(1 + g)) if -1 < g < 0 else None,
                                    "st": G.adf_kpss(d.s[mm].to_numpy()).get("verdict")}
        out[x] = res
    # daily cross-leg lead-lag
    ll = {}
    for a_, b_ in (("r_cl", "r_bz"), ("r_bz", "r_cl")):
        cols = [np.ones(len(dfi))] + [dfi[a_].shift(i).to_numpy() for i in (1, 2, 3)] + [dfi[b_].shift(i).to_numpy() for i in (1, 2, 3)]
        X = np.column_stack(cols)
        for sn, m in sg.items():
            r = C.nw(dfi[a_].to_numpy()[m], X[m])
            ll[f"{b_}->{a_}:{sn}"] = C.wald(r, [4, 5, 6]) | {"sum_b": float(r["beta"][4:7].sum())}
    out["daily_lead_lag"] = ll
    return out


def hourly_leadlag(h: pd.DataFrame) -> dict:
    hs = h[h.session & (h.index >= "2026-05-14")].copy()
    # returns across a session gap (the Sunday open) are dropped
    gap = hs.index.to_series().diff() > pd.Timedelta(hours=1)
    for c in ("r_cl", "r_bz", "ds"):
        hs.loc[gap.values, c] = np.nan
    hs["r_oil"] = 0.5 * (hs.r_cl + hs.r_bz)
    sg = _seg(hs.index)
    out = {"bars": {k: int(m.sum()) for k, m in sg.items()}}
    for a_, b_ in (("r_cl", "r_bz"), ("r_bz", "r_cl")):
        cols = [np.ones(len(hs))] + [hs[a_].shift(i).to_numpy() for i in (1, 2, 3)] + [hs[b_].shift(i).to_numpy() for i in (1, 2, 3)]
        X = np.column_stack(cols)
        for sn, m in sg.items():
            r = C.nw(hs[a_].to_numpy()[m], X[m])
            out[f"{b_}->{a_}:{sn}"] = C.wald(r, [4, 5, 6]) | {"sum_b": float(r["beta"][4:7].sum()), "t_l1": float(r["t"][4])}
    # hourly ADL of ds on r_oil (BIC on IS)
    tr = hs[sg["llm_in_sample"]]
    sel = C.bic_select(tr, "ds", "r_oil", pmax=3, kmax=12)
    y, X, names = C.lagmat(hs, "ds", "r_oil" if sel["k"] >= 0 else None, sel["p"], max(sel["k"], 0))
    out["adl_is"] = {"bic": sel} | {"fit": _row(C.nw(y[sg["llm_in_sample"]], X[sg["llm_in_sample"]]), names)}
    out["adl_ho"] = _row(C.nw(y[sg["clean_holdout"]], X[sg["clean_holdout"]]), names)
    out["contemp_beta"] = {sn: _row(C.nw(hs.ds.to_numpy()[m], np.column_stack([np.ones(m.sum()), hs.r_oil.to_numpy()[m]])), ["const", "r_oil"])
                           for sn, m in sg.items()}
    return out


# ====================================================================== C. factors
def factors(d: pd.DataFrame, ycol: str = "ds") -> dict:
    out: dict = {}
    sg = _seg(d.index)
    segs = sg | {"is_2007_2015": np.asarray(d.index < C.Y16), "is_2016_2026H1": np.asarray((d.index >= C.Y16) & (d.index < C.CUT))}
    specs = {"A1_oil": ["r_oil"], "A2_shocks": ["r_oil", "shock_up", "shock_dn"], "A3_macro": ["r_oil", "r_dxy", "r_spx", "d_ovx"],
             "A4_all": ["r_oil", "shock_up", "shock_dn", "r_dxy", "r_spx", "d_ovx"], "A5_abs": ["r_oil", "abs_oil"],
             "A6_legs": ["r_bz"], "A7_slope": ["r_oil", "d_slope"]}
    dd = d.copy()
    dd["abs_oil"] = dd.r_oil.abs()
    dd["d_slope"] = dd.slope.diff()
    for nm, cols in specs.items():
        res = {}
        X = np.column_stack([np.ones(len(dd))] + [dd[c].to_numpy(float) for c in cols])
        for sn, m in segs.items():
            if nm == "A7_slope" and sn == "clean_holdout":
                continue
            r = C.nw(dd[ycol].to_numpy(float)[m], X[m])
            if r["n"] < 30:
                continue
            row = _row(r, ["const"] + cols)
            row["const"]["b"] *= 1e4  # bp/day
            for c in ("shock_up", "shock_dn"):
                if c in row:
                    row[c]["b"] *= 1e4  # bp on shock days beyond the linear oil term
            if nm in ("A2_shocks", "A4_all"):
                iu, idn = 1 + cols.index("shock_up"), 1 + cols.index("shock_dn")
                Rv = np.zeros(len(r["beta"]))
                Rv[iu], Rv[idn] = 1, -1
                diff = float(Rv @ r["beta"])
                se = math.sqrt(max(Rv @ r["V"] @ Rv, 0))
                from scipy.stats import norm
                row["up_minus_dn"] = {"b": 1e4 * diff, "t": diff / se if se > 0 else float("nan"), "p": float(2 * norm.sf(abs(diff / se))) if se > 0 else float("nan")}
            res[sn] = row
        out[nm] = res
    # shock-day means (raw ds on shock days, and forward 5-day ds after shocks)
    sh = {}
    fwd5 = dd.ds.fillna(0)[::-1].rolling(5, min_periods=1).sum()[::-1].shift(-1)
    for sn, m in segs.items():
        e = dd[m]
        f = fwd5[m]
        sh[sn] = {"n_up": int(e.shock_up.sum()), "n_dn": int(e.shock_dn.sum()),
                  "ds_up_bp": float(1e4 * e.ds[e.shock_up == 1].mean()), "ds_dn_bp": float(1e4 * e.ds[e.shock_dn == 1].mean()),
                  "fwd5_up_bp": float(1e4 * f[e.shock_up == 1].mean()), "fwd5_dn_bp": float(1e4 * f[e.shock_dn == 1].mean()),
                  "fwd5_all_bp": float(1e4 * f.mean())}
    out["shock_days"] = sh
    # predictive: vol-standardised next-day / next-5-day u on lagged features (univariate, NW lag >= h-1)
    pred = {}
    u = dd.u
    y1 = u.shift(-1)
    y5 = u[::-1].rolling(5, min_periods=5).sum()[::-1].shift(-1)
    for feat, y, hzn in (("sgn5", y1, 1), ("sgn20", y1, 1), ("sgn60", y1, 1), ("z60", y1, 1), ("z60", y5, 5), ("slope", y1, 1),
                         ("shock_up", y5, 5), ("shock_dn", y5, 5), ("r_oil", y1, 1)):
        res = {}
        for sn, m in segs.items():
            X = np.column_stack([np.ones(m.sum()), dd[feat].to_numpy(float)[m]])
            r = C.nw(y.to_numpy(float)[m], X, max(G.nw_auto_lag(int(m.sum())), 2 * (hzn - 1)))
            if r["n"] >= 30:
                res[sn] = {"b": float(r["beta"][1]), "t": float(r["t"][1]), "n": r["n"]}
        pred[f"{feat}_h{hzn}"] = res
    out["predictive"] = pred
    return out


def gate_cards(d: pd.DataFrame) -> dict:
    cards = {}
    sg = _seg(d.index)
    u = d.u.to_numpy(float)
    rows = np.arange(len(d))
    dates = [str(x.date()) for x in d.index]
    for hyp, feat, hzn, sign, mech in (
            ("H-SPRFX-7", "sgn60", 1, 1, "Capacity-limited physical arbitrage lets relative-price dislocations extend; under-reacting RV traders pay the trend."),
            ("H-SPRFX-8", "z60", 5, -1, "Transport arbitrage pulls the relative price back once cargoes can be fixed.")):
        y = G.forward_sum(np.nan_to_num(u), rows, hzn)
        res = {}
        for sn, m in sg.items():
            ok = m & np.isfinite(d[feat].to_numpy(float)) & np.isfinite(u)
            if sn == "llm_in_sample":  # the target window must end before the holdout starts
                ok &= rows + hzn < int(np.argmax(sg["clean_holdout"]))
            spec = G.GateSpec(name=f"SPRFX_{feat}_h{hzn}_{sn}", horizon=hzn, mechanism=mech, expected_sign=sign, family="SPRFX",
                              hypothesis=hyp, **GATE_KW)
            card = G.predictive_gate(y[ok], d[feat].to_numpy(float)[ok][:, None], spec, [feat], dates=[dates[i] for i in np.flatnonzero(ok)],
                                     ret=np.nan_to_num(u), rows=rows[ok], run_breaks=(sn == "llm_in_sample"))
            (OUT / "cards").mkdir(exist_ok=True, parents=True)
            G.write_card(card, OUT / "cards" / f"{hyp}_{sn}.json")
            inf = card.get("inference", {})
            res[sn] = {"verdict": card.get("verdict"), "slope": inf.get("slope", inf.get("beta")), "t_nw": inf.get("t_nw"),
                       "p": inf.get("p_inference"), "checks": card.get("checks"), "summary": G.summary_line(card)}
        cards[hyp] = res
    return cards


# ====================================================================== D. time variation
def time_variation(d: pd.DataFrame) -> dict:
    out: dict = {}
    e = d[["ds", "r_oil"]].dropna()
    roll = []
    for i in range(252, len(e) + 1, 21):
        w = e.iloc[i - 252:i]
        r = C.nw(w.ds.to_numpy(), np.column_stack([np.ones(len(w)), w.r_oil.to_numpy()]))
        roll.append({"date": str(w.index[-1].date()), "beta": float(r["beta"][1]), "t": float(r["t"][1]),
                     "corr": float(np.corrcoef(w.ds, w.r_oil)[0, 1]), "mean_bp": float(1e4 * w.ds.mean())})
    out["rolling_1y"] = roll
    rb = np.array([x["beta"] for x in roll])
    out["rolling_summary"] = {"share_beta_neg": float(np.mean(rb < 0)), "share_t_lt_m2": float(np.mean(np.array([x["t"] for x in roll]) < -2)),
                              "share_t_gt_2": float(np.mean(np.array([x["t"] for x in roll]) > 2)), "min": float(rb.min()), "max": float(rb.max())}
    is_ = e[e.index < C.CUT]
    spec = G.GateSpec(name="SPRFX_oil_beta_breaks", horizon=1)
    out["breaks_oil_beta"] = G.breaks(is_.ds.to_numpy(), np.column_stack([np.ones(len(is_)), is_.r_oil.to_numpy()]), spec,
                                      [str(x.date()) for x in is_.index])
    out["breaks_mean_ds"] = G.breaks(is_.ds.to_numpy(), np.ones((len(is_), 1)), spec, [str(x.date()) for x in is_.index])
    dm = (is_.index >= C.Y16).astype(float)
    r = C.nw(is_.ds.to_numpy(), np.column_stack([np.ones(len(is_)), is_.r_oil.to_numpy(), dm, dm * is_.r_oil.to_numpy()]))
    from scipy.stats import norm
    out["chow_2016"] = {"beta_pre": float(r["beta"][1]), "beta_shift": float(r["beta"][3]), "t_shift": float(r["t"][3]),
                        "p_shift": float(2 * norm.sf(abs(r["t"][3]))), "wald_joint": C.wald(r, [2, 3])}
    eras = {}
    for nm, a, b in C.ERAS:
        w = d[(d.index >= a) & (d.index < b)]
        X = np.column_stack([np.ones(len(w)), w.r_oil.to_numpy(), w.shock_up.to_numpy(), w.shock_dn.to_numpy()])
        r = C.nw(w.ds.to_numpy(), X)
        r1 = C.nw(w.ds.to_numpy(), X[:, :2])
        eras[nm] = {"n": r1["n"], "beta_oil": float(r1["beta"][1]), "t_oil": float(r1["t"][1]),
                    "corr": float(w[["ds", "r_oil"]].dropna().corr().iloc[0, 1]),
                    "ds_vol_ann_pct": float(100 * w.ds.std() * math.sqrt(252)), "oil_vol_ann_pct": float(100 * w.r_oil.std() * math.sqrt(252)),
                    "c_up_bp": float(1e4 * r["beta"][2]), "t_up": float(r["t"][2]), "c_dn_bp": float(1e4 * r["beta"][3]), "t_dn": float(r["t"][3]),
                    "n_up": int(w.shock_up.sum()), "n_dn": int(w.shock_dn.sum())}
    out["eras"] = eras
    return out


# ====================================================================== E. rules
def rules(d: pd.DataFrame) -> dict:
    out: dict = {"cost_bp_per_unit_change": C.COST}
    pos = C.rule_positions(d)
    sg = _seg(d.index)
    streams = {lv: {k: C.book(d, p, c) for k, p in pos.items()} for lv, c in C.COST.items()}
    tab = {}
    for lv in C.COST:
        for k, p in pos.items():
            x = streams[lv][k]
            tab[f"{k}@{lv}"] = {sn: C.metrics(x[m].to_numpy(), p[m].to_numpy()) for sn, m in sg.items()} | \
                               {"is_post2016": C.metrics(x[(d.index >= C.Y16) & sg["llm_in_sample"]].to_numpy())}
    out["table"] = tab
    out["folds"] = {lv: C.folds_select(streams[lv], sg["llm_in_sample"]) for lv in C.COST}
    best = out["folds"]["MT"]["best_on_all_is"]
    is_m = sg["llm_in_sample"]
    M = np.column_stack([streams[lv][k].to_numpy()[is_m] for lv in C.COST for k in pos])
    sr = M.mean(0) / M.std(0, ddof=1)
    x = streams["MT"][best].to_numpy()
    out["dsr_best_mt"] = G.deflated_sharpe(x[is_m], n_trials=M.shape[1], var_sr=float(np.var(sr, ddof=1)), periods=252)
    spec = G.GateSpec(name=f"SPRFX_{best}_MT", mechanism="carry / trend / shock under-reaction (see H-SPRFX-2/7/6)", expected_sign=1,
                      family="SPRFX", hypothesis="H-SPRFX-11", n_trials=M.shape[1], **GATE_KW)
    variants = np.column_stack([streams["MT"][k].to_numpy()[is_m] for k in pos])
    card = G.strategy_gate(x[is_m], spec, dates=[str(t.date()) for t in d.index[is_m]], variants=variants, periods=252)
    G.write_card(card, OUT / "cards" / "H-SPRFX-11_best_MT.json")
    out["gate_best_mt"] = {"rule": best, "verdict": card.get("verdict"), "checks": card.get("checks"), "summary": G.summary_line(card)}
    out["holdout_best_mt"] = C.metrics(x[sg["clean_holdout"]], pos[best].to_numpy()[sg["clean_holdout"]])
    eq = pd.DataFrame({k: np.cumprod(1 + streams["MT"][k].to_numpy()) for k in pos}, index=d.index)
    return out, eq


def perp_rules(h: pd.DataFrame) -> dict:
    hh = h[h.index >= "2026-05-14"].copy()
    R = (np.expm1(hh.r_cl) - np.expm1(hh.r_bz)).fillna(0.0)
    out = {}
    # decisions at 00:00 UTC from funding prints with timestamp <= decision time; position applies from the next hour
    fd_day = hh.fd.resample("1D").sum()
    trail = fd_day.shift(1)  # the full previous UTC day's prints (3 x 8 h, or more when CL ran 4 h / 1 h)
    sig = (trail >= 0).astype(float)
    pos_fa = sig.reindex(hh.index, method="ffill").fillna(0.0)
    pos_st = pd.Series(1.0, index=hh.index)
    for nm, p in (("static", pos_st), ("funding_aware", pos_fa)):
        held = p.shift(1).fillna(0.0)
        price = held * R
        fund = held * hh.fd  # funding at hour t paid on the position held into t
        tc = p.diff().abs().fillna(p.abs()) * C.COST["MT"] * 1e-4
        tc.iloc[-1] += abs(p.iloc[-1]) * C.COST["MT"] * 1e-4  # close at the end
        net = price + fund - tc
        daily = net.resample("1D").sum()
        res = {"price_pct": float(100 * price.sum()), "funding_pct": float(100 * fund.sum()), "costs_pct": float(100 * tc.sum()),
               "net_pct": float(100 * net.sum()), "exposure": float(held.mean()), "switches": int((p.diff().abs() > 0).sum())}
        for sn, m in (("may_jun", daily.index < "2026-07-01"), ("jul_dec", daily.index >= "2026-07-01"), ("all", np.ones(len(daily), bool))):
            res[sn] = C.metrics(daily[m].to_numpy(), periods=365) | {"net_pct": float(100 * daily[m].sum())}
        out[nm] = res
        out[f"_daily_{nm}"] = daily
    return out


# ====================================================================== F. sizing and costs
def sizing(d: pd.DataFrame, h: pd.DataFrame, carry_res: dict) -> dict:
    hh = h[h.index >= "2026-05-14"]
    dd = hh.s.resample("1D").last().diff().dropna()
    cash_ho = d.ds_raw[d.index >= C.CUT].dropna()
    q = {"perp_daily_sd_pct": float(100 * dd.std()), "perp_daily_q99_abs_pct": float(100 * dd.abs().quantile(0.99)),
         "perp_daily_max_abs_pct": float(100 * dd.abs().max()), "perp_hourly_q999_abs_pct": float(100 * hh.ds.abs().quantile(0.999)),
         "cash_ho_daily_sd_pct": float(100 * cash_ho.std()), "cash_ho_max_abs_pct": float(100 * cash_ho.abs().max()),
         "cash_all_q999_abs_clean_pct": float(100 * d.ds.abs().quantile(0.999))}
    # worst case per trade = stop distance (2.5 daily sd) + a gap through the stop (the hourly 99.9 % move) + round trip TT + 1 day funding
    fund_day = abs(carry_res["perp_funding_daily"]["last_30d_bp_day"]) / 1e4
    stop = 2.5 * dd.std()
    wc = stop + hh.ds.abs().quantile(0.999) + 2 * C.COST["TT"] * 1e-4 + fund_day
    q["worst_case_frac"] = float(wc)
    q["notional_per_leg_for_2usd"] = float(2.0 / wc)
    q["notional_per_leg_for_30usd_q99"] = float(30.0 / (dd.abs().quantile(0.99) + 2 * C.COST["MT"] * 1e-4 + fund_day))
    q["funding_cost_usd_day_at_30usd_size"] = float(q["notional_per_leg_for_30usd_q99"] * fund_day)
    q["funding_cost_usd_day_at_2usd_size"] = float(q["notional_per_leg_for_2usd"] * fund_day)
    q["book_spreads"] = D.book_spreads()
    return q


# ====================================================================== charts
def charts(d: pd.DataFrame, h: pd.DataFrame, tv: dict, adl_res: dict, eq: pd.DataFrame, pr: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    CHARTS.mkdir(parents=True, exist_ok=True)
    files = []
    fig, ax = plt.subplots(3, 1, figsize=(11, 10))
    ax[0].plot(d.index, d.s, lw=0.6, label="front-front s = log(CL=F / BZ=F)")
    sm = d[d.same_month].groupby(d[d.same_month].index.to_period("M")).tail(1)
    ax[0].plot(sm.index, sm.s, lw=1.2, label="same delivery month (monthly)")
    ax[0].axvline(C.Y16, color="k", ls=":", lw=0.8)
    ax[0].axvline(C.CUT, color="r", ls=":", lw=0.8)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Cash: s = log(P_CL / P_BZ)")
    ax[1].plot(d.index, d.ds.fillna(0).cumsum(), lw=0.8, label="rolled long CL / short BZ (sum of roll-clean ds)")
    ax[1].plot(d.index, d.ds_w.fillna(0).cumsum(), lw=0.8, label="same, roll day +-1 excluded")
    ax[1].plot(d.index, d.ds_raw.where(d.roll, 0).fillna(0).cumsum(), lw=0.8, label="roll-day ds (gap differential)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Cash carry: what a rolled holder earns vs the roll gaps (log units)")
    hh = h[h.index >= "2026-05-14"]
    ax[2].plot(hh.index, hh.s, lw=0.7, label="perps s (last)")
    ax[2].plot(hh.index, hh.s_idx, lw=0.7, label="index s")
    ax2 = ax[2].twinx()
    R = (np.expm1(hh.r_cl) - np.expm1(hh.r_bz)).fillna(0)
    ax2.plot(hh.index, 100 * R.cumsum(), color="g", lw=0.8, label="static price P&L %")
    ax2.plot(hh.index, 100 * hh.fd.cumsum(), color="r", lw=0.8, label="funding %")
    ax2.plot(hh.index, 100 * (R + hh.fd).cumsum(), color="k", lw=1.0, label="net %")
    ax[2].legend(fontsize=8, loc="upper left")
    ax2.legend(fontsize=8, loc="lower left")
    ax[2].set_title("Bybit CLUSDT / BZUSDT: long CL / short BZ since BZ listing")
    fig.tight_layout()
    f = CHARTS / "spread_levels_carry.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f.name)
    r = pd.DataFrame(tv["rolling_1y"])
    r["date"] = pd.to_datetime(r.date)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(r.date, r.beta, label="rolling 1y beta of ds on r_oil")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_title("Time variation: oil beta and correlation of the spread")
    ax[1].plot(r.date, r["corr"], label="corr")
    ax[1].plot(r.date, r.mean_bp / 10, label="mean ds (10 bp/day units)")
    ax[1].axhline(0, color="k", lw=0.5)
    for a in ax:
        a.legend(fontsize=8)
        a.axvline(C.Y16, color="k", ls=":", lw=0.8)
    fig.tight_layout()
    f = CHARTS / "rolling_oil_beta.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f.name)
    fig, ax = plt.subplots(figsize=(11, 5))
    for c in eq.columns:
        ax.plot(eq.index, eq[c], lw=0.8, label=c)
    ax.axvline(C.CUT, color="r", ls=":")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title("Cash rules at Bybit MT cost (equity on one leg's notional)")
    fig.tight_layout()
    f = CHARTS / "rules_equity.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f.name)
    fig, ax = plt.subplots(figsize=(11, 4))
    for nm in ("static", "funding_aware"):
        x = pr[f"_daily_{nm}"]
        ax.plot(x.index, 100 * x.cumsum(), label=nm)
    ax.axhline(0, color="k", lw=0.5)
    ax.legend()
    ax.set_title("Perps: long CL / short BZ net P&L % of one leg (MT costs, funding)")
    fig.tight_layout()
    f = CHARTS / "perp_rules.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f.name)
    return files


# ====================================================================== verdicts
def verdicts(res: dict) -> dict:
    v = {}
    c = res["carry"]
    f = c["perp_funding_daily"]
    jd, mj = f["jul_dec"], f["may_jun"]
    v["H-SPRFX-1"] = ("supports" if jd["mean_bp"] < 0 and jd["t"] < -2 and mj["mean_bp"] < 0 else "contradicts" if jd["mean_bp"] > 0 else "inconclusive",
                      {"jul_dec": jd, "may_jun": mj}, "clean_holdout")
    ci, ch = c["cash_registered_roll_day"]["llm_in_sample"], c["cash_registered_roll_day"]["clean_holdout"]
    v["H-SPRFX-2"] = ("supports" if ci["mean_bp"] < 0 and ci["t"] < -2 and ch["mean_bp"] < 0 else "contradicts" if ci["mean_bp"] > 0 else "inconclusive",
                      {"is": ci, "ho": ch, "robust_window_is": c["cash_robust_roll_window"]["llm_in_sample"]}, "llm_in_sample+clean_holdout")
    a = res["adl"]
    ps = [a[x]["wald_lags_1k"].get("p", float("nan")) for x in ("r_cl", "r_bz")]
    oos = max(a[x]["oos_r2_holdout"] for x in ("r_cl", "r_bz"))
    ok = any(np.isfinite(p) and p < 0.05 for p in ps)
    allbig = all((not np.isfinite(p)) or p > 0.2 for p in ps)
    v["H-SPRFX-3"] = ("supports" if ok and oos > 0 else "contradicts" if allbig else "inconclusive",
                      {"wald_p_cl": ps[0], "wald_p_bz": ps[1], "oos_r2_max": oos,
                       "fixed15_p": {x: a[x]["wald_fixed_1_5"]["p"] for x in ("r_cl", "r_bz", "r_oil")}}, "llm_in_sample+clean_holdout")
    hl = res["hourly"]
    is_sig = {k.split(":")[0]: hl[k]["p"] < 0.05 for k in hl if k.endswith(":llm_in_sample")}
    ho_sig = {k.split(":")[0]: hl[k]["p"] < 0.05 for k in hl if k.endswith(":clean_holdout")}
    one = [k for k, s in is_sig.items() if s]
    if len(one) == 1 and ho_sig.get(one[0]) and not ho_sig.get([k for k in is_sig if k != one[0]][0]):
        vv = "supports"
    elif not any(ho_sig.values()):
        vv = "contradicts"
    else:
        vv = "inconclusive"
    v["H-SPRFX-4"] = (vv, {k: hl[k] for k in hl if "->" in k}, "exploratory (perps)")
    fa = res["factors"]
    b_is, b_ho = fa["A1_oil"]["llm_in_sample"]["r_oil"], fa["A1_oil"]["clean_holdout"]["r_oil"]
    v["H-SPRFX-5"] = ("supports" if b_is["b"] < 0 and b_is["t"] < -2 and b_ho["b"] < 0 else "contradicts" if b_is["b"] > 0 else "inconclusive",
                      {"is": b_is, "ho": b_ho}, "llm_in_sample+clean_holdout")
    a2i, a2h = fa["A2_shocks"]["llm_in_sample"], fa["A2_shocks"]["clean_holdout"]
    v["H-SPRFX-6"] = ("supports" if a2i["shock_up"]["t"] < -2 and a2i["up_minus_dn"]["p"] < 0.05 and a2h["shock_up"]["b"] < 0
                      else "contradicts" if a2i["shock_up"]["b"] > 0 else "inconclusive",
                      {"c_up_is": a2i["shock_up"], "c_dn_is": a2i["shock_dn"], "diff_is": a2i["up_minus_dn"], "c_up_ho": a2h["shock_up"]}, "llm_in_sample+clean_holdout")
    for hyp, sign in (("H-SPRFX-7", 1), ("H-SPRFX-8", -1)):
        g = res["cards"][hyp]
        gi, gh = g["llm_in_sample"], g["clean_holdout"]
        si = gi.get("slope") or 0.0
        sh = gh.get("slope") or 0.0
        ok = (gi.get("p") is not None and gi["p"] < 0.05 and np.sign(si) == sign and np.sign(sh) == sign)
        vv = "supports" if ok and gi.get("verdict") != "fail" else "contradicts" if np.sign(si) == -sign else "inconclusive"
        v[hyp] = (vv, {"is": gi, "ho": gh}, "llm_in_sample+clean_holdout")
    a3i, a3h = fa["A3_macro"]["llm_in_sample"], fa["A3_macro"]["clean_holdout"]
    v["H-SPRFX-9"] = ("supports" if a3i["r_dxy"]["t"] < -2 and a3h["r_dxy"]["b"] < 0 else "contradicts" if a3i["r_dxy"]["b"] > 0 else "inconclusive",
                      {"dxy_is": a3i["r_dxy"], "dxy_ho": a3h["r_dxy"], "spx_is": a3i["r_spx"], "ovx_is": a3i["d_ovx"]}, "llm_in_sample+clean_holdout")
    t = res["time"]
    br = t["breaks_oil_beta"]
    any_b = bool(br.get("any_break"))
    chow = t["chow_2016"]["p_shift"] < 0.05
    v["H-SPRFX-10"] = ("supports" if any_b and chow else "contradicts" if not any_b and not chow else "inconclusive",
                       {"any_break": any_b, "bp": br.get("bai_perron", {}).get("UDmax"), "chow": t["chow_2016"]}, "llm_in_sample")
    r = res["rules"]
    fm = r["folds"]["MT"]
    ho = r["holdout_best_mt"]
    dsr = r["dsr_best_mt"].get("dsr", float("nan"))
    v["H-SPRFX-11"] = ("supports" if fm["median_oos_sharpe"] > 0 and dsr > 0.5 and ho.get("total", -1) > 0
                       else "contradicts" if fm["median_oos_sharpe"] <= 0 else "inconclusive",
                       {"best": fm["best_on_all_is"], "median_oos_sharpe": fm["median_oos_sharpe"], "dsr": dsr, "holdout": ho,
                        "gate": r["gate_best_mt"]["verdict"]}, "llm_in_sample+clean_holdout")
    p = res["perp_rules"]
    st, fa_ = p["static"]["jul_dec"]["net_pct"], p["funding_aware"]["jul_dec"]["net_pct"]
    v["H-SPRFX-12"] = ("supports" if st > 0 and fa_ > st else "contradicts" if st < 0 and fa_ < 0 else "inconclusive",
                       {"static_jul_dec_net_pct": st, "funding_aware_jul_dec_net_pct": fa_,
                        "static_all": {k: p["static"][k] for k in ("price_pct", "funding_pct", "costs_pct", "net_pct")},
                        "fa_all": {k: p["funding_aware"][k] for k in ("price_pct", "funding_pct", "costs_pct", "net_pct", "exposure")}},
                       "exploratory (perps, mostly post-cutoff)")
    # Holm over the in-sample p's of H3..H10
    from scipy.stats import norm
    pv = {"H-SPRFX-3": min([x for x in ps if np.isfinite(x)] or [1.0]),
          "H-SPRFX-4": min(hl[k]["p"] for k in hl if k.endswith(":llm_in_sample")),
          "H-SPRFX-5": float(norm.cdf(b_is["t"])), "H-SPRFX-6": float(norm.cdf(a2i["shock_up"]["t"])),
          "H-SPRFX-7": res["cards"]["H-SPRFX-7"]["llm_in_sample"].get("p") or 1.0,
          "H-SPRFX-8": res["cards"]["H-SPRFX-8"]["llm_in_sample"].get("p") or 1.0,
          "H-SPRFX-9": float(norm.cdf(a3i["r_dxy"]["t"])), "H-SPRFX-10": t["chow_2016"]["p_shift"]}
    hm = G.holm(pv)
    return {k: {"verdict": vv, "metrics": m, "segment": sgm, "holm_p_is": hm.get(k)} for k, (vv, m, sgm) in v.items()}


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    d = C.cash_panel()
    h = C.perp_hourly()
    res: dict = {"as_of": str(pd.Timestamp.now(tz="UTC")), "cash_range": [str(d.index[0].date()), str(d.index[-1].date())],
                 "perp_range": [str(h.index[0]), str(h.index[-1])], "roll_days": {"cl": int(d.roll_cl.sum()), "bz": int(d.roll_bz.sum())}}
    res["decomposition"] = decomposition(d, h)
    print("decomposition", flush=True)
    res["carry"] = carry(d, h)
    res["index_roll"] = index_roll_diag(d, h)
    res["adl"] = adl(d)
    res["adl_robust_window"] = {x: {k: res_x[k] for k in ("bic", "wald_lags_1k", "wald_fixed_1_5", "oos_r2_holdout")}
                                for x, res_x in adl(d, "ds_w").items() if x != "daily_lead_lag"}
    print("adl", flush=True)
    res["hourly"] = hourly_leadlag(h)
    res["factors"] = factors(d)
    res["factors_robust_window"] = {k: factors(d, "ds_w")[k] for k in ("A1_oil", "A2_shocks", "A3_macro")}
    print("factors", flush=True)
    res["cards"] = gate_cards(d)
    print("cards", flush=True)
    res["time"] = time_variation(d)
    res["rules"], eq = rules(d)
    pr = perp_rules(h)
    res["perp_rules"] = {k: v for k, v in pr.items() if not k.startswith("_")}
    res["sizing"] = sizing(d, h, res["carry"])
    res["charts"] = charts(d, h, res["time"], res["adl"], eq, pr)
    res["verdicts"] = verdicts(res)
    (OUT / "results.json").write_text(json.dumps(G._clean(res), indent=1, default=str))
    print(json.dumps(G._clean(res["verdicts"]), indent=1, default=str))
    return res


def record() -> None:
    """Append the verdicts to research/hypotheses_results.jsonl (once)."""
    res = json.loads((OUT / "results.json").read_text())
    p = D.ROOT / "research" / "hypotheses_results.jsonl"
    ts = pd.Timestamp.now(tz="UTC").isoformat()
    notes = {
        "H-SPRFX-1": "funding paid to long CL / short BZ per UTC day; Jul-Dec is post-cutoff; prior saw the last 3 prints",
        "H-SPRFX-2": "roll-clean mean ds (roll day of either leg excluded); robust_window excludes roll day +-1 (yfinance roll is fuzzy)",
        "H-SPRFX-11": "6 rules x 2 cost levels = 12 trials; cash history at Bybit-equivalent cost; roll days earn 0",
        "H-SPRFX-12": "BZUSDT listed 2026-05-13; almost entirely post-cutoff: exploratory",
    }
    with p.open("a", encoding="utf-8") as f:
        for k, v in res["verdicts"].items():
            f.write(json.dumps({"ts": ts, "id": k, "segment": v["segment"], "verdict": v["verdict"], "metrics": v["metrics"],
                                "holm_p_is": v.get("holm_p_is"), "data": "data/research/sprfx/results.json",
                                "note": notes.get(k, "")}, default=str) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:] or ["run"]
    if a[0] == "run":
        run()
    elif a[0] == "record":
        record()
