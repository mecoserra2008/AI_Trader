"""XMAC-2: the weekly NFCI change (within the latest vintage, at its release known_ts) -> next-5-session futures variance
beyond the pooled log-HAR (46 TRENDSR markets, class-averaged QLIKE). XMAC-7: weekly GDELT GRI -> next-week CL / GC GK
variance beyond HAR. Block XMACRO definitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D

H = 5
FIRST_REFIT = 2013
NW_LAG = 2


def futures_panel():
    from ai_trader.research.trendsr import run as R
    fr, meta = R.futures_frames("cal", "FS")
    return fr, {n: meta[n]["cls"] for n in fr}


def panel_rows(fr: dict, cls: dict, nfci: pd.DataFrame) -> pd.DataFrame:
    parts = []
    Ks = nfci.sort_values("K").reset_index(drop=True)
    kdates = Ks["K"].dt.tz_localize(None).dt.normalize().to_numpy()
    for n, f in fr.items():
        x = np.log1p(f["r_cc"].astype(float).to_numpy())
        x2 = x * x
        s = pd.Series(x2, index=f.index)
        v = {w: s.rolling(w, min_periods=w).mean().to_numpy() for w in (5, 22, 66)}
        fut = s[::-1].rolling(H, min_periods=H).mean()[::-1].shift(-1).to_numpy()
        dates = f.index.to_numpy()
        # origin per vintage: first session dated >= K's date
        pos = np.searchsorted(dates, kdates, side="left")
        ok = pos < len(dates) - H
        for k in np.flatnonzero(ok):
            i = pos[k]
            v66 = v[66][i]
            if not np.isfinite(v66) or v66 <= 0 or not np.isfinite(fut[i]):
                continue
            v5 = max(v[5][i], 1e-4 * v66)
            parts.append((n, cls[n], Ks["K"].iloc[k], pd.Timestamp(dates[i]), pd.Timestamp(dates[i + H]), np.log(v5), np.log(v[22][i]),
                          np.log(v66), np.log(max(fut[i], 1e-4 * v66)), Ks["dnfci"].iloc[k], Ks["max_known"].iloc[k]))
    P = pd.DataFrame(parts, columns=["name", "cls", "K", "date", "label_end", "lv5", "lv22", "lv66", "y5", "dnfci", "nfci_known"])
    assert (P["nfci_known"] <= P["K"]).all()
    # the origin session closes after K (session dated >= K's date; K is 00:00 UTC)
    assert (P["date"] >= P["K"].dt.tz_localize(None).dt.normalize()).all()
    return P


def fit_predict(P: pd.DataFrame) -> pd.DataFrame:
    P = P.copy()
    for m in ("B", "A"):
        P[f"F_{m}"] = np.nan
    coefs = {}
    for y in range(FIRST_REFIT, int(P["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        tr = P["label_end"] < t0
        te = (P["date"] >= t0) & (P["date"] < t1)
        if tr.sum() < 1000 or te.sum() == 0:
            continue
        coefs[y] = {}
        for m, extra in (("B", []), ("A", ["dnfci"])):
            def X(s):
                return np.column_stack([np.ones(int(s.sum())), (P.loc[s, "lv5"] - P.loc[s, "lv66"]).to_numpy(),
                                        (P.loc[s, "lv22"] - P.loc[s, "lv66"]).to_numpy()] + [P.loc[s, c].to_numpy() for c in extra])
            b, e = C.ols(X(tr), (P.loc[tr, "y5"] - P.loc[tr, "lv66"]).to_numpy())
            sm = float(np.mean(np.exp(e)))
            P.loc[te, f"F_{m}"] = np.exp(X(te) @ b + P.loc[te, "lv66"].to_numpy()) * sm
            coefs[y][m] = {"b": [float(v) for v in b], "n": int(tr.sum())}
    P["rv"] = np.exp(P["y5"])
    for m in ("B", "A"):
        P[f"L_{m}"] = C.qlike(P["rv"], P[f"F_{m}"])
    P.attrs["coefs"] = coefs
    return P


def run(fr: dict, cls: dict, nfci: pd.DataFrame) -> dict:
    P = fit_predict(panel_rows(fr, cls, nfci))
    q = P.dropna(subset=["F_A", "F_B"]).copy()
    q["d"] = q["L_A"] - q["L_B"]
    by = q.groupby(["K", "cls"]).agg(d=("d", "mean"), LA=("L_A", "mean"), LB=("L_B", "mean"), end=("label_end", "max"))
    per_k = by.groupby(level="K").agg(d=("d", "mean"), LA=("LA", "mean"), LB=("LB", "mean"), end=("end", "max"), ncls=("d", "size"))
    per_k["seg"] = np.where(per_k["end"] <= C.IS_LAST_DATE, "llm_in_sample",
                            np.where(per_k.index >= C.CUT, "clean_holdout", ""))
    res = {}
    out = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        s = per_k[per_k["seg"] == seg]
        r = C.dm_test(s["d"].to_numpy(), NW_LAG)
        r["mean_loss_model"], r["mean_loss_bench"] = float(s["LA"].mean()), float(s["LB"].mean())
        r["rel"] = r["mean_d"] / r["mean_loss_bench"] if r.get("mean_d") is not None else None
        r["first"], r["last"] = str(s.index.min()), str(s.index.max())
        out[seg] = r
    res["H-XMAC-2"] = out
    bycls = {}
    for c, g in by.groupby(level="cls"):
        g = g.droplevel("cls")
        seg = np.where(g["end"] <= C.IS_LAST_DATE, "llm_in_sample", np.where(g.index >= C.CUT, "clean_holdout", ""))
        bycls[c] = {sg: C.dm_test(g.loc[seg == sg, "d"].to_numpy(), NW_LAG) for sg in ("llm_in_sample", "clean_holdout")}
    res["xmac2_by_class"] = bycls
    res["xmac2_coefs_last"] = {str(k): v for k, v in list(P.attrs["coefs"].items())[-2:]}
    res["xmac2_n"] = {"rows": int(len(q)), "origins": int(per_k.shape[0]), "by_seg": per_k["seg"].value_counts().to_dict(),
                      "markets": int(q["name"].nunique())}
    return res


# ================================================================================= XMAC-7
def xmac7_table(name: str, gri: pd.DataFrame) -> pd.DataFrame:
    d = D.load_daily(name, source="cotx")
    g = d["gk"].to_numpy()
    idx = d.index
    rows = []
    for i in np.flatnonzero(idx.day_of_week == 0):
        m = idx[i]
        if i < 22 or i + 5 > len(idx):
            continue
        win = gri.loc[(gri.index >= m - pd.Timedelta(days=8)) & (gri.index <= m - pd.Timedelta(days=2))]
        vals = win["gri_GLOBAL"].dropna()
        if len(vals) < 5 or m < gri.index.min() + pd.Timedelta(days=8):
            continue
        kmax = win["known_ts"].max()
        sun = (m - pd.Timedelta(days=1)).tz_localize("UTC")
        assert kmax <= sun, "GRI known after Sunday 00:00 UTC"
        rows.append({"m": m, "end": idx[i + 4], "y": np.log(g[i:i + 5].mean()), "rv": g[i:i + 5].mean(),
                     "lg1": np.log(g[i - 1]), "lg5": np.log(g[i - 5:i].mean()), "lg22": np.log(g[i - 22:i].mean()),
                     "g7": float(vals.mean()), "asset": name})
    t = pd.DataFrame(rows)
    t["t"] = t["m"]
    t["seg"] = np.where(t["end"] <= C.IS_LAST_DATE, "llm_in_sample", np.where(t["m"] >= C.CUT_DATE, "clean_holdout", ""))
    return t


def run7() -> dict:
    gri = D.load_gri()
    parts = []
    for n in ("CL", "GC"):
        t = xmac7_table(n, gri)
        # targets that ended before the origin's Monday (end < m)
        F = C.expanding_forecasts(t, {"B": ["lg1", "lg5", "lg22"], "A": ["lg1", "lg5", "lg22", "g7"]}, "y",
                                  (t["end"] + pd.Timedelta(days=1)).to_numpy(), 40)
        t = pd.concat([t, F.add_prefix("F_")], axis=1)
        for m in ("B", "A"):
            t[f"L_{m}"] = C.qlike(t["rv"], t[f"F_{m}"])
        parts.append(t)
    P = pd.concat(parts, ignore_index=True)
    P["d"] = P["L_A"] - P["L_B"]
    q = P.dropna(subset=["d"])
    w = q.groupby("m").agg(d=("d", "mean"), k=("d", "size"), seg=("seg", "first"), LA=("L_A", "mean"), LB=("L_B", "mean"))
    w = w[w["k"] == 2]
    res = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        s = w[w["seg"] == seg]
        r = C.dm_test(s["d"].to_numpy(), NW_LAG)
        r["mean_loss_model"], r["mean_loss_bench"] = float(s["LA"].mean()), float(s["LB"].mean())
        r["first"], r["last"] = (str(s.index.min().date()), str(s.index.max().date())) if len(s) else (None, None)
        res[seg] = r
    per = {}
    for n in ("CL", "GC"):
        s = q[q["asset"] == n]
        per[n] = {seg: C.dm_test(s.loc[s["seg"] == seg, "d"].to_numpy(), NW_LAG) for seg in ("llm_in_sample", "clean_holdout")}
    return {"H-XMAC-7": res, "xmac7_per_asset": per, "xmac7_n": {"weeks_by_seg": w["seg"].value_counts().to_dict()}}
