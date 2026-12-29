"""XMAC-3 / 3e (US-close dlogVIX, + ES GK -> next-24h BTC/ETH RV), XMAC-4 / 4d (ln VIX9D/VIX3M -> next-7d BTC/ETH RV)
and XMAC-6 (weekly NFCI change -> next-7d BTC/ETH RV). Crypto HAR + DVOL baselines at a stamp S (block XMACRO).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D

ASSETS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
MIN_ROWS_DAILY = 250
MIN_ROWS_WEEKLY = 52
HAR = ["lrv1", "lrv7", "lrv30", "ldv"]


def crypto_features(g: D.Grid, dv: pd.DataFrame, stamp_ms: int, horizon_h: int) -> dict | None:
    """Inputs known by S (bars closed by S - 1 h, DVOL known_ts <= S) and the target over returns closing in (S, S + h]."""
    e = stamp_ms - C.HOUR_MS
    r1, r7, r30 = g.rv(e - 24 * C.HOUR_MS, e), g.rv(e - 168 * C.HOUR_MS, e), g.rv(e - 720 * C.HOUR_MS, e)
    dval, dk = D.dvol_at(dv, stamp_ms)
    if not all(np.isfinite([r1, r7, r30, dval])) or min(r1, r7, r30) <= 0:
        return None
    kn = g.known_at(e)
    assert np.isfinite(kn) and kn <= stamp_ms and dk <= stamp_ms, "input known after the stamp"
    y = g.rv(stamp_ms, stamp_ms + horizon_h * C.HOUR_MS)
    return {"lrv1": np.log(r1), "lrv7": np.log(r7 / 7.0), "lrv30": np.log(r30 / 30.0),
            "ldv": np.log((dval / 100.0) ** 2 / 365.0), "rv": y * 24.0 / horizon_h if np.isfinite(y) else np.nan,
            "known_in_ms": max(kn, dk)}


def seg_of(stamp: pd.Timestamp, horizon_h: int) -> str:
    if stamp + pd.Timedelta(hours=horizon_h) <= C.CUT:
        return "llm_in_sample"
    if stamp >= C.CUT:
        return "clean_holdout"
    return ""


def origin_table(stamps: pd.DataFrame, grids: dict, dvols: dict, horizon_h: int) -> pd.DataFrame:
    """stamps: DataFrame with column 'S' (UTC Timestamp) plus conditioner columns. One row per (origin, asset)."""
    rows = []
    for rec in stamps.to_dict("records"):
        S = rec["S"]
        sm = int(C.to_ms([S])[0])
        for a, sym in ASSETS.items():
            f = crypto_features(grids[sym], dvols[a], sm, horizon_h)
            if f is None:
                continue
            rows.append({**rec, **f, "asset": a})
    t = pd.DataFrame(rows)
    t = t[np.isfinite(t["rv"]) & (t["rv"] > 0)].copy()
    t["y"] = np.log(t["rv"])
    t["t"] = t["S"]
    t["seg"] = [seg_of(s, horizon_h) for s in t["S"]]
    return t.sort_values(["asset", "S"]).reset_index(drop=True)


def forecasts(t: pd.DataFrame, models: dict, horizon_h: int, min_rows: int) -> pd.DataFrame:
    parts = []
    for a, g in t.groupby("asset"):
        g = g.sort_values("S").reset_index(drop=True)
        avail = (g["S"] + pd.Timedelta(hours=horizon_h)).to_numpy()
        F = C.expanding_forecasts(g, models, "y", avail, min_rows)
        g = pd.concat([g, F.add_prefix("F_")], axis=1)
        for m in models:
            g[f"L_{m}"] = C.qlike(g["rv"], g[f"F_{m}"])
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def dm_block(P: pd.DataFrame, model: str, bench: str, lag: int, assets=("BTC", "ETH")) -> dict:
    q = P[P["asset"].isin(assets)].copy()
    q["d"] = q[f"L_{model}"] - q[f"L_{bench}"]
    q = q[np.isfinite(q["d"])]
    w = q.groupby("S").agg(d=("d", "mean"), k=("d", "size"), seg=("seg", "first"))
    w = w[w["k"] == len(assets)]
    res = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        x = w.loc[w["seg"] == seg, "d"].to_numpy()
        r = C.dm_test(x, lag)
        sub = q[(q["seg"] == seg) & q["S"].isin(w.index[w["seg"] == seg])]
        r["mean_loss_model"] = float(sub[f"L_{model}"].mean()) if len(sub) else None
        r["mean_loss_bench"] = float(sub[f"L_{bench}"].mean()) if len(sub) else None
        r["rel"] = (r["mean_d"] / r["mean_loss_bench"]) if r.get("mean_d") is not None and r["mean_loss_bench"] else None
        if len(x):
            r["first"], r["last"] = str(w.index[w["seg"] == seg].min()), str(w.index[w["seg"] == seg].max())
        res[seg] = r
    return res


def us_close_stamps(vix: pd.DataFrame, vix9: pd.DataFrame, vix3m: pd.DataFrame, es: pd.DataFrame) -> pd.DataFrame:
    rows = []
    idx = vix.index
    for i in range(1, len(idx)):
        dte = idx[i]
        if dte < pd.Timestamp("2021-03-01"):
            continue
        S = (dte + pd.Timedelta(hours=22)).tz_localize("UTC")
        kv = vix["known_ts"].iloc[i]
        assert kv <= S
        rec = {"S": S, "date": dte, "dlv": float(np.log(vix["close"].iloc[i] / vix["close"].iloc[i - 1])), "vix_known": kv}
        if dte in vix9.index and dte in vix3m.index:
            assert vix9.loc[dte, "known_ts"] <= S and vix3m.loc[dte, "known_ts"] <= S
            rec["ts"] = float(np.log(vix9.loc[dte, "close"] / vix3m.loc[dte, "close"]))
        else:
            rec["ts"] = np.nan
        rec["lgk_es"] = float(np.log(es.loc[dte, "gk"])) if dte in es.index else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def verdicts_dm(res: dict) -> dict:
    v = {seg: C.seg_verdict(-r["mean_d"] if r.get("mean_d") is not None else None, r.get("p_lt"), r.get("p_gt"))
         for seg, r in res.items()}
    v["overall"] = C.combine(v["llm_in_sample"], v["clean_holdout"])
    return v


def verdicts_slope(res: dict) -> dict:
    v = {seg: C.seg_verdict(r["slope"], r["p_gt"], r["p_lt"]) for seg, r in res.items()}
    v["overall"] = C.combine(v["llm_in_sample"], v["clean_holdout"])
    return v


def coef_summary(t: pd.DataFrame, cols: list[str], x: str) -> dict:
    """Full-segment OLS coefficient of x per asset (information only)."""
    out = {}
    for a, g in t.groupby("asset"):
        for seg in ("llm_in_sample", "clean_holdout"):
            s = g[g["seg"] == seg].dropna(subset=cols + [x, "y"])
            if len(s) < 20:
                continue
            X = np.column_stack([np.ones(len(s))] + [s[c].to_numpy(dtype=float) for c in cols + [x]])
            b, _ = C.ols(X, s["y"].to_numpy(dtype=float))
            out[f"{a}_{seg}"] = {"coef": float(b[-1]), "n": int(len(s))}
    return out


def run(grids: dict, dvols: dict, vix: pd.DataFrame, vix9: pd.DataFrame, vix3m: pd.DataFrame, es: pd.DataFrame,
        nfci: pd.DataFrame) -> dict:
    res = {}
    st = us_close_stamps(vix, vix9, vix3m, es)
    # ---- XMAC-3 / 3e: 24h
    t24 = origin_table(st, grids, dvols, 24)
    m24 = {"B": HAR, "A": HAR + ["dlv"], "E": HAR + ["dlv", "lgk_es"]}
    P24 = forecasts(t24, m24, 24, MIN_ROWS_DAILY)
    res["H-XMAC-3"] = dm_block(P24, "A", "B", 1)
    res["H-XMAC-3e"] = dm_block(P24, "E", "B", 1)
    res["xmac3_rob"] = {"nw_lag5": dm_block(P24, "A", "B", 5), "btc": dm_block(P24, "A", "B", 1, ("BTC",)),
                        "eth": dm_block(P24, "A", "B", 1, ("ETH",)), "coef_dlv": coef_summary(t24, HAR, "dlv"),
                        "mcs": {seg: C.mcs(P24[P24["seg"] == seg].groupby("S")[["L_B", "L_A", "L_E"]].mean().dropna(), 0.10, 2.0)
                                for seg in ("llm_in_sample", "clean_holdout")}}
    res["xmac3_n"] = {"origins": int(t24["S"].nunique()), "rows": int(len(t24)), "by_seg": t24["seg"].value_counts().to_dict(),
                      "max_input_known_minus_stamp_ms": float((t24["known_in_ms"].to_numpy() - C.to_ms(t24["S"])).max())}
    # ---- XMAC-4 / 4d: 168h
    t168 = origin_table(st, grids, dvols, 168)
    t168["inv"] = (t168["ts"] > 0).astype(float).where(t168["ts"].notna())
    res["H-XMAC-4"] = {seg: C.dk_slope(t168[t168["seg"] == seg], "y", HAR, "ts", "asset", "S", 7)
                       for seg in ("llm_in_sample", "clean_holdout")}
    m168 = {"B7": HAR, "A7": HAR + ["ts"]}
    P168 = forecasts(t168.dropna(subset=["ts"]), m168, 168, MIN_ROWS_DAILY)
    res["H-XMAC-4d"] = dm_block(P168, "A7", "B7", 7)
    res["xmac4_rob"] = {"indicator_slope": {seg: C.dk_slope(t168[t168["seg"] == seg], "y", HAR, "inv", "asset", "S", 7)
                                            for seg in ("llm_in_sample", "clean_holdout")},
                        "slope_lag10": {seg: C.dk_slope(t168[t168["seg"] == seg], "y", HAR, "ts", "asset", "S", 10)
                                        for seg in ("llm_in_sample", "clean_holdout")},
                        "dm_lag10": dm_block(P168, "A7", "B7", 10),
                        "share_inverted": {seg: float(t168.loc[t168["seg"] == seg, "inv"].mean()) for seg in ("llm_in_sample", "clean_holdout")}}
    res["xmac4_n"] = {"origins": int(t168["S"].nunique()), "by_seg": t168["seg"].value_counts().to_dict()}
    # ---- XMAC-6: NFCI origins at known_ts K
    st6 = pd.DataFrame({"S": nfci["K"], "dnfci": nfci["dnfci"], "nfci_known": nfci["max_known"]})
    st6 = st6[st6["S"] >= pd.Timestamp("2021-03-01", tz="UTC")]
    assert (st6["nfci_known"] <= st6["S"]).all()
    t6 = origin_table(st6, grids, dvols, 168)
    m6 = {"B6": HAR, "A6": HAR + ["dnfci"]}
    P6 = forecasts(t6, m6, 168, MIN_ROWS_WEEKLY)
    res["H-XMAC-6"] = dm_block(P6, "A6", "B6", 2)
    res["xmac6_n"] = {"origins": int(t6["S"].nunique()), "by_seg": t6["seg"].value_counts().to_dict(),
                      "coef_dnfci": coef_summary(t6, HAR, "dnfci")}
    res["_tables"] = {"t24": t24, "t168": t168, "t6": t6}
    return res
