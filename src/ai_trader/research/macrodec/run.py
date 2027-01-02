"""MACRODEC run (frozen at the premise commit): MEC-V11-SMILE and MEC-V1C-MACROTAIL as registered.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.macrodec.run

RB-1 gate: premise.json all_pass; the data files' sha256[:16]; the panel series' sha16 as the premise persisted; the V11
stream's sha16 1392e4c88ee00ff1. The premise's fixed lines (q02.5 / q97.5 over its null families) are widened at run time by
the run-time families: the centred month-block bootstrap (smile) and the vol-matched placebo weeks plus the centred week-block
bootstrap (tail). Arms carry no verdict weight.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from . import common as C

DRY = False          # code-path check before registration: every pairing broken (V11 and LOO streams rolled by 1,260 sessions,
                     # the crypto sleeve by 100 weeks); writes res_dry.json to the scratch dir, never res.json


def _v11() -> pd.Series:
    off = pd.read_parquet(C.ROOT / "data" / "research" / "futtail" / "v11_official.parquet")["V11"]
    return pd.Series(np.roll(off.to_numpy(), 1260), index=off.index) if DRY else off


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"MACRODEC: premise checks did not pass (RB-1): {[k for k, v in pr['checks'].items() if not v]}")
    for k, v in C.FILE_SHA.items():
        if C.fsha(C.ROOT / "data" / "research" / k) != v:
            raise SystemExit(f"MACRODEC: {k} changed (RB-1)")
    ps = pd.read_parquet(C.OUT / "panel_series.parquet")
    want = pr["build"]["es_source"]["panel_series_sha16"]
    if any(C.sha16(ps[k].dropna().to_numpy()) != want[k] for k in want):
        raise SystemExit("MACRODEC: panel_series changed since the premise (RB-1)")
    # the file (sha256[:16] ad42297d491488d7, checked above) equals the engine stream (sha16 1392e4c88ee00ff1) within 1e-15
    # (premise check rb1_futtail_file_equal; max |diff| 6.9e-18, so its own byte hash differs from the engine stream's)
    if not pr["checks"].get("rb1_futtail_file_equal"):
        raise SystemExit("MACRODEC: V11 file not equal to the engine stream (RB-1)")
    return pr


# ============================================================================ smile
def smile(pr: dict) -> dict:
    rng = np.random.default_rng(C.SEED + 100)
    off = _v11()
    ps = pd.read_parquet(C.OUT / "panel_series.parquet")
    es = ps["ES"].dropna()
    sf = C.smile_frame(off, es)
    m = C.smile_cell(sf.index, "IS")
    v, e = sf.v.to_numpy()[m], sf.e.to_numpy()[m]
    idx = sf.index[m]
    per = {p: C.smile_cell(idx, p) for p in C.SMILE_PERIODS}
    X = C.quad_X(e)
    b = np.linalg.lstsq(X, v, rcond=None)[0]
    c = float(b[2])
    cp = {p: C.coef_c(v[mk], e[mk]) for p, mk in per.items()}
    n = len(v)
    shifts = [k for k in range(1, n) if min(k, n - k) >= C.MIN_SHIFT_M]
    c_shift = C.coef_c_many(np.stack([np.roll(v, k) for k in shifts]), e)
    cb = C.coef_c_boot(v, e, C.sb_idx(n, C.N_BOOT, C.BLOCK_M, rng)) - c
    fams = {"shift_raw": c_shift, "shift_c": c_shift - np.median(c_shift), "boot_c": cb}
    fixed_lo, fixed_hi = pr["registered"]["smile_fixed_lo"], pr["registered"]["smile_fixed_hi"]
    lo, hi = min(fixed_lo, C.q(cb, C.LO_Q)), max(fixed_hi, C.q(cb, C.HI_Q))
    verdict = C.smile_verdict(c, cp, lo, hi)
    out = {"c_IS": c, "a_IS": float(b[0]), "b_IS": float(b[1]), "c_periods": cp, "n_IS": n,
           "n_periods": {p: int(mk.sum()) for p, mk in per.items()}, "lines": {"lo": lo, "hi": hi, "fixed_lo": fixed_lo, "fixed_hi": fixed_hi,
                                                                              "boot_lo": C.q(cb, C.LO_Q), "boot_hi": C.q(cb, C.HI_Q)},
           "p_hi": C.p_hi(c, fams), "p_lo": C.p_lo(c, fams), "verdict_IS": verdict,
           "hac_t_c": C.nw_t(X, v, 2, 6), "hac_t_b": C.nw_t(X, v, 1, 6)}
    # period lines (shifted-pairing within period, raw and centred, and each period's centred bootstrap): descriptive
    pl = {}
    for p, mk in per.items():
        cs = C.coef_c_many(np.stack([np.roll(v, k) for k in shifts])[:, mk], e[mk])
        cbp = C.coef_c_boot(v[mk], e[mk], C.sb_idx(int(mk.sum()), 1000, C.BLOCK_M, rng)) - cp[p]
        ln = C.lines_of({"shift_raw": cs, "shift_c": cs - np.median(cs), "boot_c": cbp})
        pl[p] = {"lo": ln["lo"], "hi": ln["hi"]}
    out["period_lines"] = pl
    # HO (descriptive)
    mh = C.smile_cell(sf.index, "HO")
    out["HO"] = {"n": int(mh.sum()), "months": [str(d.date()) for d in sf.index[mh]], "v": sf.v.to_numpy()[mh].tolist(),
                 "e": sf.e.to_numpy()[mh].tolist(),
                 "c": C.coef_c(sf.v.to_numpy()[mh], sf.e.to_numpy()[mh]) if mh.sum() >= 4 else None}
    # ---------------------------------------------------------------- arms
    arms = {}
    up, dn = np.maximum(e, 0), np.minimum(e, 0)
    Xud = np.column_stack([np.ones(n), up, dn])
    bud = np.linalg.lstsq(Xud, v, rcond=None)[0]
    bi = C.sb_idx(n, 1000, C.BLOCK_M, rng)
    dud = np.array([np.diff(np.linalg.lstsq(Xud[i], v[i], rcond=None)[0][[2, 1]])[0] for i in bi])
    d0 = float(bud[1] - bud[2])
    arms["updown"] = {"b_up": float(bud[1]), "b_down": float(bud[2]), "b_up_minus_b_down": d0,
                      "boot_centred_q025_q975": [C.q(dud - d0, 0.025), C.q(dud - d0, 0.975)]}
    import statsmodels.api as sm

    qr = {}
    for tau in (0.1, 0.5, 0.9):
        r = sm.QuantReg(v, X).fit(q=tau)
        qr[f"q{int(tau * 100)}"] = {"c": float(r.params[2]), "b": float(r.params[1])}
    arms["quantile"] = qr
    from sklearn.isotonic import IsotonicRegression

    qs = np.quantile(e, np.linspace(0, 1, 6))
    bins = np.clip(np.searchsorted(qs[1:-1], e, side="right"), 0, 4)
    arms["binned_quintiles"] = {"e_mean": [float(e[bins == k].mean()) for k in range(5)], "v_mean": [float(v[bins == k].mean()) for k in range(5)],
                                "n": [int((bins == k).sum()) for k in range(5)]}
    iso_u = IsotonicRegression(increasing=True).fit(e[e > 0], v[e > 0])
    iso_d = IsotonicRegression(increasing=False).fit(e[e <= 0], v[e <= 0])
    arms["isotonic"] = {"up_fit_at_e_q50_q90": iso_u.predict(np.quantile(e[e > 0], [0.5, 0.9])).tolist(),
                        "down_fit_at_e_q50_q10": iso_d.predict(np.quantile(e[e <= 0], [0.5, 0.1])).tolist()}
    # assumption checks
    u = v - X @ b
    dec = np.clip(np.searchsorted(np.quantile(np.abs(e), np.linspace(0, 1, 11)[1:-1]), np.abs(e), side="right"), 0, 9)
    rv = [float(np.var(u[dec == k], ddof=1)) for k in range(10)]
    from scipy import stats as ss
    from statsmodels.stats.diagnostic import het_breuschpagan

    dft = ss.t.fit(u / u.std(ddof=1))
    qq = ss.probplot(u, dist=ss.t, sparams=(dft[0],))
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    hii = np.diag(H)
    s2 = (u @ u) / (n - 3)
    cook = (u ** 2 / (3 * s2)) * hii / (1 - hii) ** 2
    top5 = np.argsort(-cook)[:5]
    big5 = np.argsort(-np.abs(e))[:5]
    arms["assumptions"] = {"resid_var_by_abs_e_decile": rv, "var_ratio_top_vs_median": rv[9] / float(np.median(rv)),
                           "breusch_pagan_p": float(het_breuschpagan(u, X)[1]), "resid_t_df": float(dft[0]),
                           "qq_corr_t": float(qq[1][2]), "top5_cook_months": [str(idx[i].date()) for i in top5],
                           "top5_abs_e_months": [str(idx[i].date()) for i in big5]}
    keep = np.ones(n, bool)
    keep[top5] = False
    keep2 = np.ones(n, bool)
    keep2[big5] = False
    ew = np.clip(e, -2.5, 2.5)
    arms["trimmed"] = {"drop_top5_cook": C.coef_c(v[keep], e[keep]), "drop_top5_abs_e": C.coef_c(v[keep2], e[keep2]),
                       "winsor_e_2.5": C.coef_c(v, ew)}
    yr = idx.year.to_numpy()
    era = {}
    for nm, ys in (("ex2008", (2008,)), ("ex2020", (2020,)), ("ex2022", (2022,)), ("ex2008_2020_2022", (2008, 2020, 2022))):
        k = ~np.isin(yr, ys)
        era[nm] = C.coef_c(v[k], e[k])
    arms["era_drop"] = era
    rvs, res_ = sf.rv.to_numpy()[m], sf.re.to_numpy()[m]
    arms["raw_returns"] = {"c": C.coef_c(rvs / rvs.std(ddof=1), res_ / res_.std(ddof=1))}
    # BTC's month (the panel's BTC, 2018-01 .. 2026-06)
    sb = C.smile_frame(off, ps["BTC"].dropna())
    mb = C.smile_cell(sb.index, "IS")
    arms["btc_month"] = {"c": C.coef_c(sb.v.to_numpy()[mb], sb.e.to_numpy()[mb]), "n": int(mb.sum()),
                         "first": str(sb.index[mb][0].date()) if mb.any() else None}
    # the cluster-compressed macro factor's month (weekly F summed over the month's weeks, standardised over IS)
    Z = pd.read_parquet(C.OUT / "innovations.parquet")
    fit = C.load("factor_fit.json")
    Fw = C.factor_scores(Z, fit).dropna()
    Fm = Fw.groupby(Fw.index.to_period("M")).sum()
    Fm.index = Fm.index.to_timestamp()
    jj = pd.concat([pd.Series(v, index=idx, name="v"), Fm.rename("f")], axis=1, join="inner").dropna()
    fz = ((jj.f - jj.f.mean()) / jj.f.std(ddof=1)).to_numpy()
    arms["macro_factor_month"] = {"c": C.coef_c(jj.v.to_numpy(), fz), "b": float(np.linalg.lstsq(C.quad_X(fz), jj.v.to_numpy(), rcond=None)[0][1]),
                                  "n": int(len(jj))}
    # per class: V11 leave-one-class-out books (v11u/streams)
    st = pd.read_parquet(C.ROOT / "data" / "research" / "v11u" / "streams.parquet")
    loo = {}
    for col in [c_ for c_ in st.columns if c_.startswith("LOO-")]:
        sc = st[col].dropna()
        if DRY:
            sc = pd.Series(np.roll(sc.to_numpy(), 1260), index=sc.index)
        s2f = C.smile_frame(sc, es)
        mm = C.smile_cell(s2f.index, "IS")
        loo[col] = C.coef_c(s2f.v.to_numpy()[mm], s2f.e.to_numpy()[mm])
    arms["loo_class"] = loo
    sq = C.smile_frame(off, es, freq="Q")
    mq = C.smile_cell(sq.index, "IS")
    arms["quarterly"] = {"c": C.coef_c(sq.v.to_numpy()[mq], sq.e.to_numpy()[mq]), "n": int(mq.sum())}
    out["arms"] = arms
    return out


# ============================================================================ tail
def dcc_t(x: np.ndarray, y: np.ndarray) -> dict:
    """Bivariate DCC(1,1) on the ex-ante standardised pair with a Student-t likelihood (a, b, nu); returns rho_t."""
    from scipy.optimize import minimize
    from scipy.special import gammaln

    Zs = np.column_stack([x / x.std(ddof=1), y / y.std(ddof=1)])
    Qbar = np.cov(Zs.T, ddof=1)
    Qbar = Qbar / np.sqrt(np.outer(np.diag(Qbar), np.diag(Qbar)))

    def path(a, bb):
        Q = Qbar.copy()
        rho = np.empty(len(Zs))
        for t in range(len(Zs)):
            rho[t] = Q[0, 1] / math.sqrt(Q[0, 0] * Q[1, 1])
            z = Zs[t][:, None]
            Q = (1 - a - bb) * Qbar + a * (z @ z.T) + bb * Q
        return rho

    def nll(p):
        a, bb, nu = p
        if a < 0 or bb < 0 or a + bb >= 0.999 or nu <= 2.05:
            return 1e10
        rho = np.clip(path(a, bb), -0.999, 0.999)
        det = 1 - rho ** 2
        q_ = (Zs[:, 0] ** 2 - 2 * rho * Zs[:, 0] * Zs[:, 1] + Zs[:, 1] ** 2) / det
        ll = gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log((nu - 2) * math.pi) - 0.5 * np.log(det) - (nu + 2) / 2 * np.log1p(q_ / (nu - 2))
        return -float(ll.sum())

    best = min((minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-6})
                for p0 in ([0.03, 0.9, 6.0], [0.1, 0.5, 5.0], [0.01, 0.2, 8.0])), key=lambda r: r.fun)
    a, bb, nu = best.x
    return {"a": float(a), "b": float(bb), "nu": float(nu), "rho": path(a, bb), "nll": float(best.fun)}


def tail(pr: dict) -> dict:
    from .premise import tail_design

    rng = np.random.default_rng(C.SEED + 200)
    wk = C.v1c_weeks()
    if DRY:
        wk["contrib_CRYPTO"] = np.roll(wk["contrib_CRYPTO"].to_numpy(), 100)
    Z = pd.read_parquet(C.OUT / "innovations.parquet")
    fit = C.load("factor_fit.json")
    es = pd.read_parquet(C.OUT / "panel_series.parquet")["ES"].dropna()
    tw = tail_design(wk, Z, fit, es)
    is_ = tw["is"].to_numpy()
    x, y = tw["x"].to_numpy()[is_], tw["y"].to_numpy()[is_]
    sh, st = tw["shock"].to_numpy()[is_], tw["state"].to_numpy()[is_]
    F = tw["F"].to_numpy()[is_]
    g = C.gap(x, y, sh)
    pl = C.vol_matched(x, y, sh, st, C.N_BOOT, rng)
    bt = C.gap_boot(x, y, sh, C.sb_idx(len(x), C.N_BOOT, C.BLOCK_W, rng)) - g
    fixed_lo, fixed_hi = pr["registered"]["tail_fixed_lo"], pr["registered"]["tail_fixed_hi"]
    lo = min(fixed_lo, C.q(pl, C.LO_Q), C.q(bt, C.LO_Q))
    hi = max(fixed_hi, C.q(pl, C.HI_Q), C.q(bt, C.HI_Q))
    fams = {"placebo_raw": pl, "boot_c": bt}
    out = {"gap_IS": g, "corr_shock": C.corr(x[sh], y[sh]), "corr_other": C.corr(x[~sh], y[~sh]), "corr_all": C.corr(x, y),
           "n_IS": int(len(x)), "n_shock": int(sh.sum()),
           "lines": {"lo": lo, "hi": hi, "fixed_lo": fixed_lo, "fixed_hi": fixed_hi, "placebo_q025": C.q(pl, C.LO_Q), "placebo_q50": C.q(pl, 0.5),
                     "placebo_q975": C.q(pl, C.HI_Q), "boot_lo": C.q(bt, C.LO_Q), "boot_hi": C.q(bt, C.HI_Q)},
           "p_hi": C.p_hi(g, fams), "p_lo": C.p_lo(g, fams), "verdict_IS": C.tail_verdict(g, lo, hi)}
    # shock sides
    Fq_lo, Fq_hi = tw["cuts"]
    dn, upm = F <= Fq_lo, F >= Fq_hi
    out["sides"] = {"corr_bottom_decile": C.corr(x[dn], y[dn]), "n_bottom": int(dn.sum()), "corr_top_decile": C.corr(x[upm], y[upm]), "n_top": int(upm.sum())}
    # Forbes-Rigobon adjusted shock correlation (delta = var ratio of the futures sleeve, shock vs other, minus 1)
    dl = float(np.var(y[sh], ddof=1) / np.var(y[~sh], ddof=1) - 1)
    r1 = out["corr_shock"]
    out["forbes_rigobon"] = {"delta": dl, "corr_shock_adj": float(r1 / math.sqrt(1 + dl * (1 - r1 * r1))),
                             "gap_adj": float(r1 / math.sqrt(1 + dl * (1 - r1 * r1)) - out["corr_other"])}
    # HO (descriptive)
    ho = tw["ho"].to_numpy()
    xh, yh, shh = tw["x"].to_numpy()[ho], tw["y"].to_numpy()[ho], tw["shock"].to_numpy()[ho]
    out["HO"] = {"n": int(ho.sum()), "n_shock": int(shh.sum()), "corr_all": C.corr(xh, yh),
                 "corr_other": C.corr(xh[~shh], yh[~shh]), "shock_products": (xh[shh] * yh[shh]).tolist()}
    # ---------------------------------------------------------------- arms
    arms = {}
    qa, qb = np.quantile(F, C.EXC_Q), np.quantile(F, 1 - C.EXC_Q)
    lo20, hi20, mid = F <= qa, F >= qb, (F > qa) & (F < qb)
    arms["exceedance_20"] = {"corr_bottom20": C.corr(x[lo20], y[lo20]), "corr_top20": C.corr(x[hi20], y[hi20]),
                             "corr_mid60": C.corr(x[mid], y[mid]), "n": [int(lo20.sum()), int(hi20.sum()), int(mid.sum())]}
    dc = dcc_t(x, y)
    af = np.abs((F - F.mean()) / F.std(ddof=1))
    Xd = np.column_stack([np.ones(len(af)), af])
    bd = np.linalg.lstsq(Xd, dc["rho"], rcond=None)[0]
    arms["dcc_t"] = {"a": dc["a"], "b": dc["b"], "nu": dc["nu"], "rho_mean": float(dc["rho"].mean()), "rho_sd": float(dc["rho"].std()),
                     "slope_on_absF": float(bd[1]), "hac_t": C.nw_t(Xd, dc["rho"], 1, 8),
                     "note": "rho_t is persistent by construction; the HAC t is a diagnostic only"}
    # raw innovations: unclustered PC1 of all nine (fit window), ES alone; product regression on |innovations|
    fitZ = Z.loc[C.F_FIT0:C.F_FIT1].dropna()
    mu, sd = fitZ.mean(), fitZ.std(ddof=1)
    w_, V_ = np.linalg.eigh(((fitZ - mu) / sd).corr().to_numpy())
    v1 = V_[:, -1] * np.sign(V_[list(fitZ.columns).index("ES"), -1])
    Zw = Z.reindex(tw["x"].index)
    pc_all = (((Zw - mu) / sd).to_numpy() @ v1)[is_]
    es_w = Zw["ES"].to_numpy()[is_]
    raw = {}
    for nm, s_ in (("pc1_all_nine", pc_all), ("es_alone", es_w)):
        a_, b_ = np.nanquantile(s_, C.SHOCK_Q), np.nanquantile(s_, 1 - C.SHOCK_Q)
        shk = (s_ <= a_) | (s_ >= b_)
        raw[nm] = {"gap": C.gap(x, y, shk), "n_shock": int(shk.sum()), "overlap_with_F_shocks": int((shk & sh).sum())}
    Za = np.abs(((Zw - mu) / sd).to_numpy()[is_])
    okr = np.isfinite(Za).all(axis=1)
    Xr = np.column_stack([np.ones(okr.sum()), Za[okr]])
    prod = (x * y)[okr]
    br = np.linalg.lstsq(Xr, prod, rcond=None)[0]
    Rz = np.corrcoef(Za[okr].T)
    raw["product_on_abs_innov"] = {"coef": dict(zip(Z.columns, br[1:].tolist())),
                                   "hac_t": dict(zip(Z.columns, [C.nw_t(Xr, prod, j + 1, 4) for j in range(Za.shape[1])])),
                                   "vif": dict(zip(Z.columns, np.diag(np.linalg.inv(Rz)).tolist())), "cond": float(np.linalg.cond(Za[okr]))}
    arms["raw_innovations"] = raw
    arms["v1c_daily_1day_shocks"] = "not run (time; disclosed)"
    out["arms"] = arms
    return out


def main() -> dict:
    t0 = time.time()
    pr = gate()
    sm = smile(pr)
    C.log("[run] smile", sm["c_IS"], sm["lines"]["lo"], sm["lines"]["hi"], sm["c_periods"], sm["verdict_IS"])
    tl = tail(pr)
    C.log("[run] tail", tl["gap_IS"], tl["lines"]["lo"], tl["lines"]["hi"], tl["verdict_IS"])
    ph = {"MEC-V11-SMILE": sm["p_hi"], "MEC-V1C-MACROTAIL": tl["p_hi"]}
    order = sorted(ph, key=ph.get)
    holm, prev = {}, 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, ph[k] * (len(order) - i)))
        holm[k] = prev
    res = {"version": C.VERSION, "smile": sm, "tail": tl, "holm": holm,
           "verdicts": {"MEC-V11-SMILE": {"llm_in_sample": sm["verdict_IS"], "clean_holdout": "inconclusive"},
                        "MEC-V1C-MACROTAIL": {"llm_in_sample": tl["verdict_IS"], "clean_holdout": "inconclusive"}},
           "secs": round(time.time() - t0, 1)}
    if DRY:
        import json

        p = C.guard(C.SCR / "res_dry.json")
        p.write_text(json.dumps(C.jsonable(res), indent=1, default=str), encoding="utf-8")
        return res
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    import sys

    if "--dry" in sys.argv:
        DRY = True
    main()
