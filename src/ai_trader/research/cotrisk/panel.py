"""COTRISK panel tests (block COTR, registered f54827f): H-COTR-1 (primary), H-COTR-1o (walk-forward QLIKE), H-COTR-1a
(asymmetry), the 7 class reads and D-COTR-1R (sub-periods, random-date placebo, report-date alignment, definitions,
assumption checks).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name cotrisk -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.panel        # -> data/research/cotrisk/panel.json
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research.cotrisk import common as C
from ai_trader.research.cotrisk import data as D

X1 = ["c", *D.HAR]
START = pd.Timestamp("2000-01-01")      # sub-periods and the stated 2000+ return coverage (DX alone reaches back to 1993)
N_PLACEBO = 500
MIN_SHIFT = 104


def frame(df: pd.DataFrame, **kw) -> pd.DataFrame:
    a = D.assemble(df, **kw)
    return a[a["t"] >= START]


def is_ho(a: pd.DataFrame, y: str = "y", min_n: int = 5) -> dict:
    """IS within-OLS with DK / double cluster; HO per-date slope of the IS-fitted baseline residual on c."""
    ai, ah = a[a.seg == "IS"], a[a.seg == "HO"]
    r = C.ols_within(ai, y, X1, "cell", "t", unit="mkt")
    b, fe = C.fe_fit(ai, y, D.HAR, "cell")
    h = ah.copy()
    h["res"] = h[y] - C.fe_predict(h, D.HAR, "cell", b, fe)
    ho = C.per_date_slope(h, "res", "c", "t", min_n=min_n)
    return {"IS": {"beta_c": r["beta"]["c"], "se_dk": r["se_dk"]["c"], "t_dk": r["t_dk"]["c"], "p_gt0": r["p_gt0"]["c"], "p_lt0": r["p_lt0"]["c"],
                   "t_2c": r["t_2c"]["c"], "partial_r": r["partial_r"], "beta_std": r["beta_std"], "n": r["n"], "T": r["T"],
                   "har": {k: r["beta"][k] for k in D.HAR}}, "HO": ho, "_r": r}


def huber(a: pd.DataFrame, y: str = "y") -> dict:
    import statsmodels.api as sm

    ai = a[a.seg == "IS"]
    W = C.within(ai, [y, *X1], "cell")
    m = sm.RLM(W[y].to_numpy(), W[X1].to_numpy(), M=sm.robust.norms.HuberT()).fit()
    return {"beta_c": float(m.params[0]), "t": float(m.tvalues[0])}


def walk_forward(a: pd.DataFrame, years=range(2010, 2027)) -> dict:
    """H-COTR-1o: annual expanding refits; QLIKE on RSa + f with smearing; DM per date; OOS R^2 on y; HO from the all-IS fit."""
    ai, ah = a[a.seg == "IS"].copy(), a[a.seg == "HO"].copy()
    preds = []

    def fit_pred(tr, te):
        out = {}
        for nm, xs in (("base", D.HAR), ("crowd", X1)):
            b, fe = C.fe_fit(tr, "y", xs, "cell")
            fit_tr = C.fe_predict(tr, xs, "cell", b, fe)
            smear = float(np.mean(np.exp(tr["y"] - fit_tr)))
            yhat = C.fe_predict(te, xs, "cell", b, fe)
            out[nm] = (yhat, np.exp(yhat) * smear)
        return out

    for yr in years:
        jan = pd.Timestamp(f"{yr}-01-01")
        tr = ai[ai["_end"] < jan]
        te = ai[pd.DatetimeIndex(ai["t"]).year == yr]
        if len(tr) < 2000 or te.empty:
            continue
        o = fit_pred(tr, te)
        preds.append(pd.DataFrame({"t": te["t"], "y": te["y"], "x": te["rsa"] + te["f"], "yb": o["base"][0], "yc": o["crowd"][0],
                                   "hb": o["base"][1], "hc": o["crowd"][1]}, index=te.index))
    P = pd.concat(preds)
    lb, lc = C.qlike(P["x"], P["hb"]), C.qlike(P["x"], P["hc"])
    dm = C.dm_test(lb, lc, P["t"].to_numpy())
    r2 = 1.0 - float(((P["y"] - P["yc"]) ** 2).sum() / ((P["y"] - P["yb"]) ** 2).sum())
    o = fit_pred(ai, ah)
    lbh, lch = C.qlike(ah["rsa"] + ah["f"], o["base"][1]), C.qlike(ah["rsa"] + ah["f"], o["crowd"][1])
    dmh = C.dm_test(lbh, lch, ah["t"].to_numpy(), t_ref=True)
    r2h = 1.0 - float(((ah["y"] - o["crowd"][0]) ** 2).sum() / ((ah["y"] - o["base"][0]) ** 2).sum())
    per_year = P.assign(d=lb - lc).groupby(pd.DatetimeIndex(P["t"]).year)["d"].mean()
    return {"IS": {**{k: v for k, v in dm.items() if not k.startswith("_")}, "oos_r2_log": r2, "n": int(len(P)), "qlike_base": float(lb.mean()),
                   "qlike_crowd": float(lc.mean()), "per_year_mean_gain": {str(k): float(v) for k, v in per_year.items()}},
            "HO": {**{k: v for k, v in dmh.items() if not k.startswith("_")}, "oos_r2_log": r2h, "n": int(len(ah))},
            "_series": dm["_series"]}


def placebo(df: pd.DataFrame, actual_t: float, n: int = N_PLACEBO, seed: int = C.SEED) -> dict:
    """D-COTR-1R (ii): each ticker's spliced z circularly shifted by its own offset >= MIN_SHIFT reports; IS DK t of beta_c."""
    rng = np.random.default_rng(seed)
    base = df[(df["report"] >= START)].copy()
    ts = []
    groups = {tk: g.index.to_numpy() for tk, g in base.groupby("ticker")}
    for _i in range(n):
        z = base["z"].copy()
        for tk, ix in groups.items():
            v = base.loc[ix, "z"].to_numpy()
            ok = np.isfinite(v)
            vv = v[ok]
            if len(vv) <= 2 * MIN_SHIFT:
                continue
            sh = int(rng.integers(MIN_SHIFT, len(vv) - MIN_SHIFT))
            v2 = v.copy()
            v2[ok] = np.roll(vv, sh)
            z.loc[ix] = v2
        b2 = base.copy()
        b2["zp"] = z
        a = D.assemble(b2, zcol="zp")
        ai = a[a.seg == "IS"]
        r = C.ols_within(ai, "y", X1, "cell", "t")
        ts.append(r["t_dk"]["c"])
    ts = np.array(ts)
    return {"n": int(len(ts)), "p": float(np.mean(ts >= actual_t)), "t_q": [float(np.quantile(ts, q)) for q in (0.05, 0.5, 0.95)],
            "t_mean": float(ts.mean())}


def assumptions(a: pd.DataFrame, res) -> dict:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tsa.stattools import adfuller, kpss

    ai = a[a.seg == "IS"]
    adf_rej, kpss_rej, n = 0, 0, 0
    for _m, g in ai.groupby("mkt"):
        x = g.sort_values("t")["c"].to_numpy()
        if len(x) < 100:
            continue
        n += 1
        adf_rej += int(adfuller(x, autolag="AIC")[1] < 0.05)
        try:
            kpss_rej += int(kpss(x, regression="c", nlags="auto")[1] < 0.05)
        except Exception:
            pass
    e = res["_e"]
    X = res["_X"]
    df_t = stats.t.fit(e)[0]
    vif = [float(variance_inflation_factor(np.column_stack([np.ones(len(X)), X]), i + 1)) for i in range(X.shape[1])]
    return {"markets": n, "adf_reject_share": adf_rej / max(n, 1), "kpss_reject_share": kpss_rej / max(n, 1),
            "resid_excess_kurtosis": float(stats.kurtosis(e)), "resid_t_df": float(df_t), "max_vif": max(vif), "vif": dict(zip(X1, vif))}


def run() -> dict:
    t0 = time.time()
    df, chk = D.build()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "D-COTR-0": {"a_y21": D.reproduce_y21(), "b_pit": chk}}
    if not res["D-COTR-0"]["a_y21"]["pass"]:
        raise SystemExit("D-COTR-0 (a) failed")
    df["_end"] = df["end"]
    a = frame(df)
    a["_end"] = df.loc[a.index, "end"]
    res["sample"] = {"IS_rows": int((a.seg == "IS").sum()), "HO_rows": int((a.seg == "HO").sum()), "IS_dates": int(a[a.seg == "IS"].t.nunique()),
                     "HO_dates": int(a[a.seg == "HO"].t.nunique()), "first": str(a.t.min())[:10], "last_HO": str(a[a.seg == "HO"].t.max())[:10],
                     "side_long_share_IS": float((a[a.seg == "IS"].side > 0).mean()), "c_mean_IS": float(a[a.seg == "IS"].c.mean())}
    # ---- H-COTR-1
    p1 = is_ho(a)
    res["H-COTR-1"] = {k: v for k, v in p1.items() if not k.startswith("_")}
    res["H-COTR-1"]["huber"] = huber(a)
    print("COTR-1", json.dumps(C.jsonable(res["H-COTR-1"]["IS"])), "HO", json.dumps(C.jsonable(res["H-COTR-1"]["HO"])), flush=True)
    # ---- H-COTR-1a (asymmetry) and with-side / RV descriptives
    res["H-COTR-1a"] = {k: v for k, v in is_ho(a, "yasym").items() if not k.startswith("_")}
    # ---- H-COTR-1o
    wf = walk_forward(a)
    res["H-COTR-1o"] = {k: v for k, v in wf.items() if not k.startswith("_")}
    wf["_series"].to_frame("qlike_gain").to_parquet(C.out("wf_gain_primary.parquet"))
    print("COTR-1o", json.dumps(C.jsonable(res["H-COTR-1o"]["IS"]))[:400], flush=True)
    # ---- class reads
    cls = {}
    for c_, hid in C.CLASS_IDS.items():
        sub = a[a.cls == c_]
        cls[hid] = {k: v for k, v in is_ho(sub, min_n=3).items() if not k.startswith("_")}
        cls[hid]["class"] = c_
        cls[hid]["markets"] = sorted(sub.mkt.unique())
    hp = C.holm({k: v["IS"]["p_gt0"] for k, v in cls.items()})
    hpl = C.holm({k: v["IS"]["p_lt0"] for k, v in cls.items()})
    for k in cls:
        cls[k]["IS"]["p_gt0_holm7"] = hp[k]
        cls[k]["IS"]["p_lt0_holm7"] = hpl[k]
        cls[k]["class_p015"] = bool(cls[k]["IS"]["p_gt0"] < 0.15 and cls[k]["IS"]["beta_c"] > 0)
    res["class"] = cls
    # ---- D-COTR-1R
    rob = {}
    sp = {}
    for nm, y0, y1 in C.SUBPERIODS:
        s = a[(a.year >= y0) & (a.year <= y1)]
        r = C.ols_within(s[s.seg == "IS"], "y", X1, "cell", "t")
        sp[nm] = {"beta_c": r["beta"]["c"], "t_dk": r["t_dk"]["c"], "n": r["n"]}
    rob["subperiods"] = sp
    rob["stable"] = bool(sum(v["beta_c"] > 0 for v in sp.values()) >= 2)
    defs = {}
    for nm, kw, y in (("legacy_only", dict(zcol="zleg"), "y"), ("side_net", dict(side="net"), "y"), ("z52", dict(zcol="z52"), "y"),
                      ("z260", dict(zcol="z260"), "y"), ("target_RSw", {}, "yw"), ("target_RV", {}, "yrv"),
                      ("report_date_lookahead", dict(pre="rd_", seg="rd_seg"), "y")):
        aa = frame(df, **kw)
        r = C.ols_within(aa[aa.seg == "IS"], y, X1, "cell", "t")
        defs[nm] = {"beta_c": r["beta"]["c"], "t_dk": r["t_dk"]["c"], "p_gt0": r["p_gt0"]["c"], "n": r["n"], "partial_r": r["partial_r"]}
    rob["definitions"] = defs
    rob["assumptions"] = assumptions(a, p1["_r"])
    print("robust defs", json.dumps(C.jsonable(defs))[:600], flush=True)
    rob["placebo"] = placebo(df, p1["IS"]["t_dk"])
    rob["placebo_pass"] = bool(rob["placebo"]["p"] < 0.05)
    rob["classification"] = "ROBUST" if (rob["stable"] and rob["placebo_pass"]) else "FRAGILE"
    res["D-COTR-1R"] = rob
    # walk-forward variants for the DSR cross-trial variance (same procedure, definitional variants)
    var = {}
    for nm, kw in (("legacy_only", dict(zcol="zleg")), ("side_net", dict(side="net")), ("z52", dict(zcol="z52")), ("z260", dict(zcol="z260"))):
        aa = frame(df, **kw)
        aa["_end"] = df.loc[aa.index, "end"]
        w = walk_forward(aa)
        var[nm] = {"mean_diff": w["IS"]["mean_diff"], "t": w["IS"]["t"], "_s": w["_series"]}
        pd.Series(w["_series"]).to_frame("qlike_gain").to_parquet(C.out(f"wf_gain_{nm}.parquet"))
    res["wf_variants"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in var.items()}
    res["compute_s"] = round(time.time() - t0)
    C.out("panel.json").write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8")
    print("done", res["compute_s"], flush=True)
    return res


if __name__ == "__main__":
    run()
