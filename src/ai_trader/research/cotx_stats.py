"""COTX Stage 1: relationships between CFTC positioning and forward vol-standardised returns (H-COTX-1..5).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cotx_stats

Pooled panel = instrument fixed effects (within) with Driscoll-Kraay SEs; per instrument = Newey-West; Huber RLM and
median QR on the within-transformed data as estimator robustness; Pesaran CD, ADF / KPSS, Ljung-Box, Breusch-Pagan,
Jarque-Bera / Student-t df as assumption checks. Registered in research/hypotheses_pending/COTX.yaml (commit b31d335).
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ai_trader.research.cotx_data import CUTOFF, HORIZONS, OUT

warnings.filterwarnings("ignore")
CLASSES = ["energy", "metals", "grains", "softs_livestock", "equity", "rates", "fx"]
P0, P1, P2 = ("2000-01-01", "2005-12-31"), ("2006-01-01", "2015-12-31"), ("2016-01-01", "2026-06-30")
WF_TEST = ("2016-01-01", "2026-06-30")


def lag_for(h: int, T: int) -> int:
    return int(max(math.ceil(h / 5) + 1, math.floor(4 * (max(T, 1) / 100) ** (2 / 9))))


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def within(df: pd.DataFrame, ycol: str, xcols: list[str], unit: str = "ticker") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    d = df.dropna(subset=[ycol, *xcols]).copy()
    g = d.groupby(unit)
    yt = d[ycol] - g[ycol].transform("mean")
    xt = d[xcols] - g[xcols].transform("mean")
    return yt.to_numpy(float), xt.to_numpy(float), d


def dk_ols(df: pd.DataFrame, ycol: str, xcols: list[str], h: int, unit: str = "ticker", time: str = "report",
           fe: bool = True) -> dict:
    """Within (FE) OLS with Driscoll-Kraay (Bartlett) covariance; returns per-regressor est / se / t / p."""
    if fe:
        y, X, d = within(df, ycol, xcols, unit)
    else:
        d = df.dropna(subset=[ycol, *xcols]).copy()
        y = d[ycol].to_numpy(float)
        X = np.column_stack([np.ones(len(d)), d[xcols].to_numpy(float)])
    if len(y) < 30:
        return {"n": int(len(y))}
    XtX = X.T @ X
    try:
        inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return {"n": int(len(y))}
    b = inv @ X.T @ y
    e = y - X @ b
    tcodes, tix = np.unique(d[time].to_numpy(), return_inverse=True)
    T = len(tcodes)
    k = X.shape[1]
    H = np.zeros((T, k))
    np.add.at(H, tix, X * e[:, None])
    L = lag_for(h, T)
    S = H.T @ H
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = H[l:].T @ H[:-l]
        S += w * (G + G.T)
    V = inv @ S @ inv * (T / max(T - 1, 1))
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    names = xcols if fe else ["const", *xcols]
    out = {"n": int(len(y)), "T": int(T), "N": int(d[unit].nunique()), "lag": L, "coef": {}, "resid_sd": float(e.std())}
    for i, nm in enumerate(names):
        t = b[i] / se[i] if se[i] > 0 else np.nan
        out["coef"][nm] = {"est": float(b[i]), "se": float(se[i]), "t": float(t), "p": float(2 * stats.norm.sf(abs(t)))}
    out["_resid"] = e
    out["_d"] = d
    out["_V"] = V
    out["_names"] = names
    return out


def robust_fits(df: pd.DataFrame, ycol: str, xcols: list[str]) -> dict:
    y, X, _ = within(df, ycol, xcols)
    if len(y) < 30:
        return {}
    res = {}
    try:
        r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
        res["huber"] = {nm: {"est": float(r.params[i]), "t": float(r.tvalues[i])} for i, nm in enumerate(xcols)}
    except Exception:  # noqa: BLE001
        pass
    try:
        q = sm.QuantReg(y, X).fit(q=0.5, max_iter=2000)
        res["lad"] = {nm: {"est": float(q.params[i]), "t": float(q.tvalues[i])} for i, nm in enumerate(xcols)}
    except Exception:  # noqa: BLE001
        pass
    return res


def pesaran_cd(resid: np.ndarray, d: pd.DataFrame) -> float:
    w = pd.DataFrame({"t": d.report.values, "i": d.ticker.values, "e": resid}).pivot_table(index="t", columns="i", values="e")
    cols = w.columns
    num, N = 0.0, len(cols)
    for a in range(N):
        for b in range(a + 1, N):
            x = w[[cols[a], cols[b]]].dropna()
            if len(x) > 10:
                num += math.sqrt(len(x)) * np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1]
    return float(math.sqrt(2 / (N * (N - 1))) * num) if N > 1 else float("nan")


def diagnostics(fit: dict, h: int) -> dict:
    if "_resid" not in fit:
        return {}
    e, d = fit["_resid"], fit["_d"]
    out = {}
    em = pd.Series(e, index=d.report.values).groupby(level=0).mean()
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan

    lb = acorr_ljungbox(em.values, lags=[math.ceil(h / 5) + 1], return_df=True)
    out["ljungbox_time_mean_resid"] = {"lag": int(math.ceil(h / 5) + 1), "stat": float(lb.lb_stat.iloc[0]), "p": float(lb.lb_pvalue.iloc[0])}
    X = d[fit["_names"]].to_numpy(float) if fit["_names"][0] != "const" else d[fit["_names"][1:]].to_numpy(float)
    try:
        bp = het_breuschpagan(e, sm.add_constant(X))
        out["breusch_pagan"] = {"lm": float(bp[0]), "p": float(bp[1])}
    except Exception:  # noqa: BLE001
        pass
    jb = stats.jarque_bera(e)
    out["jarque_bera"] = {"stat": float(jb.statistic), "p": float(jb.pvalue), "skew": float(stats.skew(e)), "exkurt": float(stats.kurtosis(e))}
    sub = e if len(e) <= 6000 else np.random.default_rng(0).choice(e, 6000, replace=False)
    try:
        df_, _, _ = stats.t.fit(sub)
        out["student_t_df"] = float(df_)
    except Exception:  # noqa: BLE001
        pass
    out["pesaran_cd"] = pesaran_cd(e, d)
    return out


def strip(fit: dict) -> dict:
    return {k: v for k, v in fit.items() if not k.startswith("_")}


def nw_slope(y: np.ndarray, x: np.ndarray, h: int) -> tuple[float, float, int]:
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 30:
        return np.nan, np.nan, int(ok.sum())
    X = sm.add_constant(x[ok])
    r = sm.OLS(y[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": lag_for(h, ok.sum())})
    return float(r.params[1]), float(r.bse[1]), int(ok.sum())


# ----------------------------------------------------------------------------------------------------------- helpers
def seg_frame(p: pd.DataFrame, h: int, seg: str, period: tuple[str, str] | None = None) -> pd.DataFrame:
    d = p[p[f"seg{h}"] == seg]
    if period:
        d = d[(d.entry >= period[0]) & (d.entry <= period[1])]
    return d


def cell(p: pd.DataFrame, h: int, feat: str | list[str], ycol: str | None = None, robust: bool = True, diag: bool = False) -> dict:
    xs = [feat] if isinstance(feat, str) else feat
    ycol = ycol or f"y{h}"
    f = dk_ols(p, ycol, xs, h)
    out = strip(f)
    if robust and "coef" in f:
        out["robust"] = robust_fits(p, ycol, xs)
    if diag and "coef" in f:
        out["diag"] = diagnostics(f, h)
    return out


def stationarity(p: pd.DataFrame) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss

    res = {}
    is_ = p[p.entry < CUTOFF]
    for feat in ["S_noi", "L", "D1", "D4", "LFD", "HL"]:
        adf_rej, kpss_rej, n = 0, 0, 0
        for tk, g in is_.groupby("ticker"):
            x = g.sort_values("report")[feat].dropna().to_numpy(float)
            if len(x) < 150:
                continue
            n += 1
            try:
                adf_rej += adfuller(x, autolag="AIC")[1] < 0.05
                kpss_rej += kpss(x, regression="c", nlags="auto")[1] < 0.05
            except Exception:  # noqa: BLE001
                pass
        res[feat] = {"n_instruments": n, "adf_reject_unitroot_share": adf_rej / max(n, 1), "kpss_reject_stationary_share": kpss_rej / max(n, 1)}
    return res


# ------------------------------------------------------------------------------------------------------------- stages
def run() -> dict:
    p = pd.read_parquet(OUT / "panel.parquet")
    p = p[p.cls != "crypto"].copy()          # BTC reported separately, never pooled
    btc = pd.read_parquet(OUT / "panel.parquet").query("cls == 'crypto'")
    R: dict = {"stationarity": stationarity(p)}
    feats1 = {"COTX-1": ["L"], "COTX-2": ["D1", "D4"], "COTX-3": ["X"], "COTX-4": ["HL"]}
    groups = {"all": p, **{c: p[p.cls == c] for c in CLASSES}}

    # ---- main cells: feature x horizon x group x segment / period
    cells = {}
    for fam, fs in feats1.items():
        for feat in fs:
            for h in HORIZONS:
                for gname, g in groups.items():
                    key = f"{feat}|h{h}|{gname}"
                    c = {}
                    c["IS"] = cell(seg_frame(g, h, "llm_in_sample"), h, feat, diag=(gname == "all"))
                    c["WF_2016_2026H1"] = cell(seg_frame(g, h, "llm_in_sample", WF_TEST), h, feat, robust=False)
                    c["P1_2006_2015"] = cell(seg_frame(g, h, "llm_in_sample", P1), h, feat, robust=False)
                    c["HO"] = cell(seg_frame(g, h, "clean_holdout"), h, feat, robust=False)
                    cells[key] = c
                print(fam, feat, h, "done", flush=True)
    R["cells"] = cells

    # ---- declared variants (pooled + per class, OLS-DK IS)
    var = {}
    for feat in ["L", "D1", "D4", "X", "HL"]:
        for h in HORIZONS:
            for gname, g in groups.items():
                gi = seg_frame(g, h, "llm_in_sample")
                v = {}
                for tag, ycol in (("V-raw", f"y{h}_raw"), ("V-etf", f"y{h}_etf"), ("S-fri", f"y{h}_fri"), ("S-roll0", f"y{h}_r0")):
                    f = dk_ols(gi, ycol, [feat], h)
                    v[tag] = f.get("coef", {}).get(feat)
                if feat == "L":
                    for alt in ("L52", "L260", "LFD"):
                        f = dk_ols(gi, f"y{h}", [alt], h)
                        v[alt] = f.get("coef", {}).get(alt)
                var[f"{feat}|h{h}|{gname}"] = v
    R["variants"] = var

    # ---- H-COTX-2 joint L + D4, H-COTX-4 joint L + HL (with VIF / correlation)
    joint = {}
    for h in HORIZONS:
        gi = seg_frame(p, h, "llm_in_sample")
        for xs in (["L", "D4"], ["L", "HL"], ["L", "D1", "D4", "HL"]):
            f = dk_ols(gi, f"y{h}", xs, h)
            d = gi.dropna(subset=xs)
            cm = d[xs].corr().to_numpy()
            try:
                vif = np.diag(np.linalg.inv(cm)).tolist()
            except np.linalg.LinAlgError:
                vif = None
            joint[f"{'+'.join(xs)}|h{h}"] = {"IS": strip(f), "corr": d[xs].corr().round(3).to_dict(), "vif": vif,
                                            "cond": float(np.linalg.cond(cm)),
                                            "HO": strip(dk_ols(seg_frame(p, h, "clean_holdout"), f"y{h}", xs, h))}
    R["joint"] = joint

    # ---- per-instrument slopes (NW), mean group, Swamy / delta tests, EB shrinkage
    het = {}
    per_inst = {}
    for feat in ["L", "D4", "D1", "X", "HL"]:
        for h in HORIZONS:
            gi = seg_frame(p, h, "llm_in_sample")
            fe = dk_ols(gi, f"y{h}", [feat], h)
            bfe = fe.get("coef", {}).get(feat, {}).get("est", np.nan)
            rows = []
            for tk, g in gi.groupby("ticker"):
                b, se, n = nw_slope(g[f"y{h}"].to_numpy(float), g[feat].to_numpy(float), h)
                if np.isfinite(b) and se > 0:
                    gh = seg_frame(p[p.ticker == tk], h, "clean_holdout")
                    bh, seh, nh = nw_slope(gh[f"y{h}"].to_numpy(float), gh[feat].to_numpy(float), h) if len(gh) > 10 else (np.nan, np.nan, len(gh))
                    rows.append({"ticker": tk, "cls": g.cls.iloc[0], "b": b, "se": se, "n": n, "b_ho": bh, "se_ho": seh, "n_ho": nh})
            t = pd.DataFrame(rows)
            N = len(t)
            S = float((((t.b - bfe) / t.se) ** 2).sum())
            k = 1
            delta = (math.sqrt(N) * (S / N - k) / math.sqrt(2 * k)) if N else np.nan
            # Pesaran-Yamagata small-sample adjustment for normal errors uses T; with HAC variances we report raw delta
            # and the variant with the mean T (Blomquist-Westerlund style HAC delta is the raw one with HAC se_i).
            Tm = float(t.n.mean()) if N else np.nan
            delta_adj = (math.sqrt(N) * (S / N - k) / math.sqrt(2 * k * (Tm - k - 1) / (Tm + 1))) if N else np.nan
            mg = float(t.b.mean())
            mg_se = float(t.b.std(ddof=1) / math.sqrt(N))
            tau2 = max(float(t.b.var(ddof=1) - (t.se ** 2).mean()), 0.0)
            # EB shrinkage toward the class mean (class tau2 computed within class)
            shr = []
            for c, gc in t.groupby("cls"):
                tc2 = max(float(gc.b.var(ddof=1) - (gc.se ** 2).mean()), 0.0) if len(gc) > 1 else 0.0
                mc = float(np.average(gc.b, weights=1 / gc.se ** 2))
                for _, r in gc.iterrows():
                    w = tc2 / (tc2 + r.se ** 2) if tc2 > 0 else 0.0
                    shr.append((r.ticker, w * r.b + (1 - w) * mc, w))
            sh = pd.DataFrame(shr, columns=["ticker", "b_eb", "w_eb"])
            t = t.merge(sh, on="ticker")
            t["t"] = t.b / t.se
            t["p"] = 2 * stats.norm.sf(t.t.abs())
            per_inst[f"{feat}|h{h}"] = t.round(5).to_dict(orient="records")
            het[f"{feat}|h{h}"] = {"N": N, "b_fe": bfe, "mg": mg, "mg_se": mg_se, "mg_t": mg / mg_se if mg_se > 0 else np.nan,
                                  "swamy_S": S, "swamy_p": float(stats.chi2.sf(S, k * (N - 1))), "delta": delta,
                                  "delta_p": float(stats.norm.sf(delta)), "delta_adj": delta_adj,
                                  "delta_adj_p": float(stats.norm.sf(delta_adj)), "tau2_random_coef": tau2,
                                  "share_pos": float((t.b > 0).mean()), "n_sig_pos": int(((t.p < 0.05) & (t.b > 0)).sum()),
                                  "n_sig_neg": int(((t.p < 0.05) & (t.b < 0)).sum())}
    R["heterogeneity"] = het
    R["per_instrument"] = per_inst

    # instrument intercept FE: joint F of instrument means of y (average return differences), IS h=21
    fe_test = {}
    for h in (5, 21):
        gi = seg_frame(p, h, "llm_in_sample").dropna(subset=[f"y{h}", "L"])
        m = gi.groupby("ticker")[f"y{h}"].mean()
        # HAC-robust per-instrument means; chi2 of equality using NW variances
        rows = []
        for tk, g in gi.groupby("ticker"):
            y = g[f"y{h}"].to_numpy(float)
            r = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lag_for(h, len(y))})
            rows.append((tk, float(r.params[0]), float(r.bse[0])))
        t = pd.DataFrame(rows, columns=["ticker", "mean", "se"])
        wbar = np.average(t["mean"], weights=1 / t.se ** 2)
        chi = float((((t["mean"] - wbar) / t.se) ** 2).sum())
        fe_test[f"h{h}"] = {"chi2": chi, "df": len(t) - 1, "p": float(stats.chi2.sf(chi, len(t) - 1)),
                            "means": t.round(4).to_dict(orient="records")}
    R["intercept_fe"] = fe_test

    # ---- persistence across decades: legacy non-commercial G_L (comparable 2000-2026H1)
    pers = {}
    for h in HORIZONS:
        gi = p[(p[f"seg{h}"] == "llm_in_sample") & (p.entry >= "2000-01-01")].dropna(subset=["G_L", f"y{h}"]).copy()
        gi["per"] = np.where(gi.entry <= P0[1], 0, np.where(gi.entry <= P1[1], 1, 2))
        gi["GL_P1"] = gi.G_L * (gi.per == 1)
        gi["GL_P2"] = gi.G_L * (gi.per == 2)
        f = dk_ols(gi, f"y{h}", ["G_L", "GL_P1", "GL_P2"], h)
        wald = np.nan
        if "_V" in f:
            b = np.array([f["coef"]["GL_P1"]["est"], f["coef"]["GL_P2"]["est"]])
            V = f["_V"][1:3, 1:3]
            wald = float(b @ np.linalg.inv(V) @ b)
        sub = {}
        for nm, per in (("P0_2000_2005", P0), ("P1_2006_2015", P1), ("P2_2016_2026H1", P2)):
            sub[nm] = dk_ols(gi[(gi.entry >= per[0]) & (gi.entry <= per[1])], f"y{h}", ["G_L"], h).get("coef", {}).get("G_L")
        sub_d4 = {}
        for nm, per in (("P0_2000_2005", P0), ("P1_2006_2015", P1), ("P2_2016_2026H1", P2)):
            sub_d4[nm] = dk_ols(gi[(gi.entry >= per[0]) & (gi.entry <= per[1])], f"y{h}", ["G_D4"], h).get("coef", {}).get("G_D4")
        pers[f"h{h}"] = {"wald_chi2": wald, "wald_p": float(stats.chi2.sf(wald, 2)) if np.isfinite(wald) else np.nan,
                         "interaction_fit": strip(f), "by_period_G_L": sub, "by_period_G_D4": sub_d4,
                         "full_G_L": dk_ols(gi, f"y{h}", ["G_L"], h).get("coef", {}).get("G_L"),
                         "full_G_D4": dk_ols(gi, f"y{h}", ["G_D4"], h).get("coef", {}).get("G_D4")}
    R["persistence"] = pers

    # ---- conditional means at extremes (H-COTX-3 detail), pooled and per class
    ext = {}
    for h in HORIZONS:
        gi = seg_frame(p, h, "llm_in_sample")
        for gname in ["all", *CLASSES]:
            g = gi if gname == "all" else gi[gi.cls == gname]
            r = {}
            for side in (1.0, -1.0):
                y = g.loc[g.X == side, f"y{h}"].dropna()
                if len(y) > 20:
                    m = sm.OLS(y.to_numpy(), np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lag_for(h, len(y))})
                    r["top" if side > 0 else "bottom"] = {"n": int(len(y)), "mean": float(m.params[0]), "t": float(m.tvalues[0])}
            ext[f"h{h}|{gname}"] = r
    R["extremes"] = ext

    # ---- BTC (reported only)
    b = {}
    for h in HORIZONS:
        gi = btc[btc[f"seg{h}"] == "llm_in_sample"]
        for feat in ["L", "D1", "D4"]:
            bb, se, n = nw_slope(gi[f"y{h}"].to_numpy(float), gi[feat].to_numpy(float), h)
            b[f"{feat}|h{h}"] = {"b": bb, "se": se, "t": bb / se if se else np.nan, "n": n}
    R["btc"] = b

    (OUT / "stage1.json").write_text(json.dumps(R, indent=1, default=float))
    return R


if __name__ == "__main__":
    run()
