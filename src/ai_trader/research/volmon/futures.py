"""VOLMON futures (asset class 2): H-VOLMON-F0 (pooled daily log-HAR vs the TRENDSR blended std, QLIKE at 20 sessions) and
H-VOLMON-8 (V11 trend-only sized with the HAR sigma). Registered 8ccdc7b. Cached yfinance raw only (no download).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name volmon_f -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.volmon.futures     # -> futures.json, futures_streams.parquet

HAR (per instrument, on its own sessions): dP = adj.diff(); v_w = mean dP^2 over the last w sessions (5, 22, 66; v5 floored
at 1e-4 v66); y20 = log mean dP^2 over t+1 .. t+20. Pooled OLS y20 - lv66 = a + b5 (lv5 - lv66) + b22 (lv22 - lv66), refit
every 1 January from 2008 on rows whose 20-session target window ended before the refit date; forecast
sigma_hat = sqrt(v66 exp(yhat + s^2 / 2)) (s^2 = training residual variance).
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.volmon import crypto as C
from ai_trader.research.volmon import sizing as Z

OUT = C.OUT
FIRST_REFIT = 2008
CUT = pd.Timestamp("2026-07-01")
H = 20
V11 = "TRENDSR|FUT|V11_trendonly"


def har_features(dP: pd.Series) -> pd.DataFrame:
    x2 = dP.astype(float) ** 2
    v = {w: x2.rolling(w, min_periods=w).mean() for w in (5, 22, 66)}
    v5 = np.maximum(v[5], 1e-4 * v[66])
    fut = x2[::-1].rolling(H, min_periods=H).mean()[::-1].shift(-1)       # mean over t+1 .. t+20
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.DataFrame({"lv5": np.log(v5), "lv22": np.log(v[22]), "lv66": np.log(v[66]), "y20": np.log(fut)}, index=dP.index)
    return out.replace([np.inf, -np.inf], np.nan)


def panel_features(frames: dict) -> pd.DataFrame:
    parts = []
    for n, f in frames.items():
        dP = f["adj"].astype(float).diff()
        X = har_features(dP)
        X["label_end"] = pd.Series(f.index, index=f.index).shift(-H)       # date of session t+20
        X["name"] = n
        X["date"] = f.index
        parts.append(X.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True)


def fit_predict(P: pd.DataFrame) -> pd.DataFrame:
    P = P.copy()
    P["yhat"] = np.nan
    P["s2"] = np.nan
    feats = P[["lv5", "lv22", "lv66"]].notna().all(axis=1)
    years = range(FIRST_REFIT, int(P["date"].dt.year.max()) + 1)
    coefs = {}
    for y in years:
        t0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        tr = feats & P["y20"].notna() & (P["label_end"] < t0)
        if tr.sum() < 1000:
            continue
        Xt = np.column_stack([np.ones(int(tr.sum())), (P.loc[tr, "lv5"] - P.loc[tr, "lv66"]).to_numpy(), (P.loc[tr, "lv22"] - P.loc[tr, "lv66"]).to_numpy()])
        yt = (P.loc[tr, "y20"] - P.loc[tr, "lv66"]).to_numpy()
        b, *_ = np.linalg.lstsq(Xt, yt, rcond=None)
        s2 = float(np.var(yt - Xt @ b, ddof=3))
        coefs[y] = {"b": b.tolist(), "s2": s2, "n": int(tr.sum())}
        te = feats & (P["date"] >= t0) & (P["date"] < t1)
        Xe = np.column_stack([np.ones(int(te.sum())), (P.loc[te, "lv5"] - P.loc[te, "lv66"]).to_numpy(), (P.loc[te, "lv22"] - P.loc[te, "lv66"]).to_numpy()])
        P.loc[te, "yhat"] = Xe @ b + P.loc[te, "lv66"].to_numpy()
        P.loc[te, "s2"] = s2
    P["F_har"] = np.exp(P["yhat"] + P["s2"] / 2)
    P.attrs["coefs"] = coefs
    return P


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    r = rv / f
    return r - np.log(r) - 1.0


def run() -> dict:
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    OUT.mkdir(parents=True, exist_ok=True)
    rf, fx = D.irx(), R.fx_dict()
    fr, meta0 = R.futures_frames("cal", "FS")
    meta = R.set_costs(meta0, "base")
    cfg = E.Cfg(sleeves=("trend",))
    Pf = fit_predict(panel_features(fr))
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n_markets": len(fr), "har_coefs": Pf.attrs["coefs"]}
    # blended std (the engine's) per instrument on its own sessions
    bl = []
    for n, f in fr.items():
        dP = f["adj"].astype(float).diff()
        bl.append(pd.DataFrame({"name": n, "date": f.index, "F_bl": (E._blended_std(dP) ** 2).to_numpy()}))
    Pf = Pf.merge(pd.concat(bl, ignore_index=True), on=["name", "date"], how="left")
    # ---- H-VOLMON-F0
    q = Pf[Pf["F_har"].notna() & Pf["F_bl"].notna() & Pf["y20"].notna() & (Pf["F_bl"] > 0)].copy()
    q["rv"] = np.exp(q["y20"])
    q = q[q["rv"] > 0]
    q["L_har"], q["L_bl"] = qlike(q["rv"].to_numpy(), q["F_har"].to_numpy()), qlike(q["rv"].to_numpy(), q["F_bl"].to_numpy())
    daily = q.groupby("date")[["L_har", "L_bl"]].mean()
    daily["d"] = daily["L_bl"] - daily["L_har"]                  # > 0: HAR better
    f0 = {}
    for seg, m in (("llm_in_sample", daily.index < CUT), ("clean_holdout", daily.index >= CUT)):
        d = daily.loc[m, "d"].to_numpy()
        t = Z.nw_t(d, lag=H)
        from scipy import stats as sst

        f0[seg] = {"days": int(len(d)), "qlike_har": float(daily.loc[m, "L_har"].mean()), "qlike_bl": float(daily.loc[m, "L_bl"].mean()),
                   "mean_d": float(d.mean()) if len(d) else None, "dm_t": t, "p_one_har_better": float(1 - sst.norm.cdf(t)) if np.isfinite(t) else None,
                   "p_one_bl_better": float(sst.norm.cdf(t)) if np.isfinite(t) else None,
                   "rows": int(m.sum())}
    by_cls = {}
    for cls in sorted({meta[n]["cls"] for n in fr}):
        names = [n for n in fr if meta[n]["cls"] == cls]
        qq = q[q["name"].isin(names) & (q["date"] < CUT)]
        by_cls[cls] = {"qlike_har": float(qq["L_har"].mean()), "qlike_bl": float(qq["L_bl"].mean()), "n": int(len(qq))}
    f0["by_class_is"] = by_cls
    res["F0"] = f0
    # ---- H-VOLMON-8: V11 with the HAR sigma
    P = E.build_panel(fr, meta, cfg, fx=fx)
    P.extras.pop("sigs", None)
    gc.collect()
    rfn = E.rf_accrual(P.dates, rf)
    s_inc = E.simulate(P, cfg, rf_next=rfn)
    inc = R.series(s_inc)
    tn_inc = pd.Series(s_inc["traded_notional"], index=s_inc["dates"]) if "traded_notional" in s_inc else None
    del s_inc
    gc.collect()
    pos = {d: i for i, d in enumerate(P.dates)}
    sig_h = np.full_like(P.sigma, np.nan)
    piv = Pf[Pf["F_har"].notna()]
    for k, n in enumerate(P.names):
        sub = piv[piv["name"] == n]
        if sub.empty:
            continue
        ii = np.array([pos[d] for d in sub["date"]])
        sig_h[ii, k] = np.sqrt(sub["F_har"].to_numpy()) * P.mult[k] * math.sqrt(cfg.ppy) * P.fx[ii, k]
    use_h = np.isfinite(sig_h) & (sig_h > 0)
    sigma_alt = np.where(use_h, sig_h, P.sigma)
    res["har_sigma_coverage"] = float(use_h[np.isfinite(P.sigma)].mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = sig_h / P.sigma
    rr = ratio[use_h & np.isfinite(ratio)]
    res["har_over_blended_sigma"] = {"median": float(np.median(rr)), "p05": float(np.quantile(rr, 0.05)), "p95": float(np.quantile(rr, 0.95))}
    P2 = dataclasses.replace(P, sigma=sigma_alt)
    s_har = E.simulate(P2, cfg, rf_next=rfn)
    har = R.series(s_har)
    tn_har = pd.Series(s_har["traded_notional"], index=s_har["dates"]) if "traded_notional" in s_har else None
    del s_har, P, P2
    gc.collect()
    pd.DataFrame({"inc": inc, "har": har}).to_parquet(OUT / "futures_streams.parquet")
    del Pf, q, piv, sig_h, sigma_alt, ratio
    gc.collect()
    # reconciliation with the BOOKX V11 stream
    from ai_trader.research.bookx import streams as ST

    Wb, _ = ST.load()
    ref = Wb[V11].dropna()
    j = pd.concat([inc, ref], axis=1, join="inner").dropna()
    res["reconcile_inc_vs_bookx"] = {"corr": float(j.corr().iloc[0, 1]), "days": int(len(j)), "max_abs": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())}
    # stats
    seg = {}
    for sg, (lo, hi) in (("llm_in_sample", (pd.Timestamp("2008-01-01"), CUT - pd.Timedelta(days=1))), ("clean_holdout", (CUT, inc.index.max()))):
        a, b = har.loc[lo:hi].to_numpy(), inc.loc[lo:hi].to_numpy()
        idx = Z.sb_indices(len(a), C.REPS, C.BLOCK, C.SEED)
        seg[sg] = {"har": Z.summary(a, ppy=252, units="ret"), "inc": Z.summary(b, ppy=252, units="ret"),
                   "diff": Z.paired(a, b, lambda v: Z.sharpe(v, 252), idx), "corr": float(np.corrcoef(a, b)[0, 1]),
                   "nw_t_diff": Z.nw_t(a / a.std(ddof=1) - b / b.std(ddof=1))}
        if tn_inc is not None:
            seg[sg]["traded_notional_ratio"] = float(tn_har.loc[lo:hi].sum() / tn_inc.loc[lo:hi].sum())
    res["V11"] = seg
    res["verdicts"] = verdicts(res)
    (OUT / "futures.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def verdicts(res: dict) -> dict:
    fi, fh = res["F0"]["llm_in_sample"], res["F0"]["clean_holdout"]
    sup = fi["p_one_har_better"] is not None and fi["p_one_har_better"] < 0.05 and (fh["mean_d"] or 0) > 0
    con = fi["p_one_bl_better"] is not None and fi["p_one_bl_better"] < 0.05
    seg_is = "supports" if (fi["p_one_har_better"] or 1) < 0.05 else ("contradicts" if con else "inconclusive")
    seg_ho = ("supports" if (fh["p_one_har_better"] or 1) < 0.05 else ("contradicts" if (fh["p_one_bl_better"] or 1) < 0.05 else "inconclusive"))
    out = {"H-VOLMON-F0": {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "llm_in_sample": seg_is, "clean_holdout": seg_ho}}
    out["H-VOLMON-8"] = Z.verdict_3a(res["V11"]["llm_in_sample"]["diff"], res["V11"]["clean_holdout"]["diff"])
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps({"F0": r["F0"], "V11": {k: {"har": v["har"]["sharpe"], "inc": v["inc"]["sharpe"], "diff": v["diff"]} for k, v in r["V11"].items()},
                      "reconcile": r["reconcile_inc_vs_bookx"], "verdicts": r["verdicts"], "cov": r["har_sigma_coverage"],
                      "ratio": r["har_over_blended_sigma"]}, indent=1, default=float))
