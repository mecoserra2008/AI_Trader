"""XMAC-1: crypto weekend realised variance -> Monday ES/NQ (YM, RTY arms) Garman-Klass variance beyond log-HAR + VIX9D.

Ids: H-XMAC-1 (DM, ES+NQ), -1s (DK slope), -1r (model R), -1ES/-1NQ/-1YM/-1RTY (per index). Block XMACRO definitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D

MIN_ROWS = 52
NW_LAG = 2
INDICES = ("ES", "NQ", "YM", "RTY")
CTRL = ["lg1", "lg5", "lg22", "lvix"]
MODELS = {
    "HAR": ["lg1", "lg5", "lg22"],
    "B": CTRL,
    "A": CTRL + ["lcw"],
    "R": CTRL + ["lcw", "absr"],
    "B30": ["lg1", "lg5", "lg22", "lvix30"],
    "A30": ["lg1", "lg5", "lg22", "lvix30", "lcw"],
    "A_noiv": ["lg1", "lg5", "lg22", "lcw"],
    "A22": CTRL + ["lcw22"],
    "Abtc": CTRL + ["lcw_btc"],
}


def crypto_weekends(fridays: pd.DatetimeIndex, grids: dict) -> pd.DataFrame:
    """Per Friday f: window closes Fri 21:00 UTC -> Sun 21:00 UTC (48 returns) and the 22:00 robustness end (49)."""
    rows = []
    for f in fridays:
        a = int(C.to_ms([pd.Timestamp(f).tz_localize("UTC")])[0]) + 21 * C.HOUR_MS
        b, b22 = a + 48 * C.HOUR_MS, a + 49 * C.HOUR_MS
        rv, rv22, ar, kn = {}, {}, {}, {}
        for s, g in grids.items():
            rv[s], rv22[s] = g.rv(a, b), g.rv(a, b22)
            pa, pb = g.px(a), g.px(b)
            ar[s] = abs(np.log(pb / pa)) if np.isfinite(pa) and np.isfinite(pb) and np.isfinite(rv[s]) else np.nan
            kn[s] = g.known_at(b)
        if not np.isfinite(rv["BTCUSDT"]):
            continue
        use = [s for s in grids if np.isfinite(rv[s])]
        use22 = [s for s in grids if np.isfinite(rv22[s])]
        sun22 = a + 49 * C.HOUR_MS
        assert all(kn[s] <= sun22 for s in use), "crypto window bar known after Sun 22:00 UTC"
        rows.append({"f": pd.Timestamp(f), "lcw": np.log(np.mean([rv[s] for s in use])),
                     "lcw22": np.log(np.mean([rv22[s] for s in use22])) if "BTCUSDT" in use22 else np.nan,
                     "lcw_btc": np.log(rv["BTCUSDT"]), "absr": float(np.nanmean([ar[s] for s in use])),
                     "n_assets": len(use), "max_known_ms": max(kn[s] for s in use)})
    return pd.DataFrame(rows).set_index("f")


def weekend_table(name: str, cw: pd.DataFrame, vix9: pd.DataFrame, vix: pd.DataFrame, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    d = daily if daily is not None else D.load_daily(name)
    gk = d["gk"]
    pos = {t: i for i, t in enumerate(d.index)}
    g = gk.to_numpy()
    rows = []
    for m in d.index[d.index.day_of_week == 0]:
        f = m - pd.Timedelta(days=3)
        if f not in pos or f not in vix9.index or m not in vix9.index or f not in cw.index:
            continue
        i = pos[f]
        if i < 21:
            continue
        rows.append({"m": m, "f": f, "y": np.log(gk[m]), "gk_m": float(gk[m]), "lg1": np.log(g[i]),
                     "lg5": np.log(g[i - 4:i + 1].mean()), "lg22": np.log(g[i - 21:i + 1].mean()),
                     "lvix": np.log((vix9.loc[f, "close"] / 100.0) ** 2 / 252.0),
                     "lvix30": np.log((vix.loc[f, "close"] / 100.0) ** 2 / 252.0) if f in vix.index else np.nan,
                     "vix9_known": vix9.loc[f, "known_ts"]})
    t = pd.DataFrame(rows)
    t = t.join(cw, on="f")
    t["index"] = name
    t["t"] = t["m"]
    t["seg"] = np.where(t["m"] <= C.IS_LAST_DATE, "llm_in_sample", np.where(t["m"] >= C.CUT_DATE, "clean_holdout", ""))
    return t.sort_values("m").reset_index(drop=True)


def forecasts(t: pd.DataFrame) -> pd.DataFrame:
    avail = t["m"].to_numpy()          # a weekend's target (Monday bar) has ended before the next Friday
    # the training rule: rows whose Monday is strictly before the origin's Friday (all earlier weekends)
    t = t.copy()
    t["t"] = t["f"]
    F = C.expanding_forecasts(t, MODELS, "y", avail, MIN_ROWS)
    F2 = C.expanding_forecasts(t, {"B_roll": MODELS["B"], "A_roll": MODELS["A"]}, "y", avail, MIN_ROWS, window=156)
    out = pd.concat([t, F.add_prefix("F_"), F2.add_prefix("F_")], axis=1)
    for m in list(MODELS) + ["B_roll", "A_roll"]:
        out[f"L_{m}"] = C.qlike(out["gk_m"], out[f"F_{m}"])
    return out


def dm_block(P: pd.DataFrame, names: list[str], model: str, bench: str, lag: int = NW_LAG) -> dict:
    """Per-weekend d averaged over `names` (weekends where every index has both forecasts); DM per segment."""
    q = P[P["index"].isin(names)].copy()
    q["d"] = q[f"L_{model}"] - q[f"L_{bench}"]
    q = q[np.isfinite(q["d"])]
    w = q.groupby("m").agg(d=("d", "mean"), k=("d", "size"), seg=("seg", "first"))
    w = w[w["k"] == len(names)]
    res = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        x = w.loc[w["seg"] == seg, "d"].to_numpy()
        r = C.dm_test(x, lag)
        sub = q[q["seg"] == seg]
        r["mean_loss_model"] = float(sub[f"L_{model}"].mean()) if len(sub) else None
        r["mean_loss_bench"] = float(sub[f"L_{bench}"].mean()) if len(sub) else None
        r["rel"] = (r["mean_d"] / r["mean_loss_bench"]) if r.get("mean_d") is not None and r["mean_loss_bench"] else None
        r["first"], r["last"] = (str(w.index[w["seg"] == seg].min().date()), str(w.index[w["seg"] == seg].max().date())) if len(x) else (None, None)
        res[seg] = r
    return res


def verdicts_dm(res: dict) -> dict:
    v = {}
    for seg, r in res.items():
        md = r.get("mean_d")
        v[seg] = C.seg_verdict(-md if md is not None else None, r.get("p_lt"), r.get("p_gt"))
    v["overall"] = C.combine(v["llm_in_sample"], v["clean_holdout"])
    return v


def verdicts_slope(res: dict) -> dict:
    v = {seg: C.seg_verdict(r["slope"], r["p_gt"], r["p_lt"]) for seg, r in res.items()}
    v["overall"] = C.combine(v["llm_in_sample"], v["clean_holdout"])
    return v


def per_year(P: pd.DataFrame, names: list[str], model: str, bench: str) -> dict:
    q = P[P["index"].isin(names)].copy()
    q["d"] = q[f"L_{model}"] - q[f"L_{bench}"]
    w = q.dropna(subset=["d"]).groupby("m").agg(d=("d", "mean"), k=("d", "size"))
    w = w[w["k"] == len(names)]
    return {int(y): {"n": int(len(g)), "mean_d": float(g["d"].mean())} for y, g in w.groupby(w.index.year)}


def run(grids: dict, vix9: pd.DataFrame, vix: pd.DataFrame) -> dict:
    fr = pd.date_range("2020-03-27", "2026-12-25", freq="W-FRI")
    cw = crypto_weekends(fr, grids)
    tabs = {n: weekend_table(n, cw, vix9, vix) for n in INDICES}
    P = pd.concat([forecasts(tabs[n]) for n in INDICES], ignore_index=True)
    res = {"n_weekends_crypto": int(len(cw)), "eligible": {n: int(len(tabs[n])) for n in INDICES},
           "eligible_by_seg": {n: tabs[n]["seg"].value_counts().to_dict() for n in INDICES}}
    # PIT assertions: Friday VIX9D known before Sunday 21:00 UTC, crypto bars known by Sunday 22:00 UTC
    for n in INDICES:
        tt = tabs[n]
        sun21 = (tt["m"] - pd.Timedelta(days=1) + pd.Timedelta(hours=21)).dt.tz_localize("UTC")
        assert (tt["vix9_known"] < sun21).all()
        assert (tt["max_known_ms"].to_numpy() <= C.to_ms(sun21) + C.HOUR_MS).all()
    res["pit_rows_checked"] = int(sum(len(tabs[n]) for n in INDICES))
    EN = ["ES", "NQ"]
    res["H-XMAC-1"] = dm_block(P, EN, "A", "B")
    res["H-XMAC-1r"] = dm_block(P, EN, "R", "B")
    for n in INDICES:
        res[f"H-XMAC-1{n}"] = dm_block(P, [n], "A", "B")
    # H-XMAC-1s: in-segment DK slope, ES and NQ stacked (all eligible weekends of the segment)
    S = pd.concat([tabs[n] for n in EN], ignore_index=True)
    res["H-XMAC-1s"] = {seg: C.dk_slope(S[S["seg"] == seg], "y", CTRL, "lcw", "index", "m", NW_LAG)
                        for seg in ("llm_in_sample", "clean_holdout")}
    # robustness (no verdict)
    rob = {
        "nw_lag4": dm_block(P, EN, "A", "B", lag=4),
        "vix30": dm_block(P, EN, "A30", "B30"),
        "no_implied_vol": dm_block(P, EN, "A_noiv", "HAR"),
        "window_end_22utc": dm_block(P, EN, "A22", "B"),
        "btc_only": dm_block(P, EN, "Abtc", "B"),
        "rolling156": dm_block(P, EN, "A_roll", "B_roll"),
        "vix9d_vs_har": dm_block(P, EN, "B", "HAR"),
        "per_year": per_year(P, EN, "A", "B"),
    }
    q = P[P["index"].isin(EN)].copy()
    first52 = q.dropna(subset=["F_A"]).groupby("index")["m"].apply(lambda s: s.sort_values().iloc[51] if len(s) > 52 else s.max())
    q2 = q[q["m"] > first52.max()]
    rob["drop_first52_eval"] = dm_block(q2, EN, "A", "B")
    rob["slope_coef_full_is"] = {n: C.dk_slope(tabs[n][tabs[n]["seg"] == "llm_in_sample"].assign(u=n), "y", CTRL, "lcw", "u", "m", NW_LAG)
                                 for n in INDICES}
    # MCS over {HAR, B, A, R} on the ES+NQ weekend-averaged losses, per segment
    mc = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        sub = q[q["seg"] == seg]
        L = sub.groupby("m")[["L_HAR", "L_B", "L_A", "L_R"]].mean().dropna()
        mc[seg] = C.mcs(L, alpha=0.10, block=NW_LAG + 1)
    rob["mcs"] = mc
    res["robustness"] = rob
    res["n_eval"] = {seg: int(q.loc[q["seg"] == seg].dropna(subset=["F_A", "F_B"])["m"].nunique()) for seg in ("llm_in_sample", "clean_holdout")}
    res["_tables"] = tabs
    res["_P"] = P
    return res


def frozen_fit(tabs: dict, last_monday: str = "2026-12-21") -> dict:
    """H-XMAC-1L frozen object: per index (ES, NQ) OLS coefficients and smearing of models B and A on all eligible
    weekends with Monday <= last_monday."""
    out = {}
    for n in ("ES", "NQ"):
        t = tabs[n]
        t = t[(t["m"] <= pd.Timestamp(last_monday))].dropna(subset=CTRL + ["lcw", "y"])
        out[n] = {"n": int(len(t)), "first_monday": str(t["m"].min().date()), "last_monday": str(t["m"].max().date())}
        for mname in ("B", "A"):
            cols = MODELS[mname]
            X = np.column_stack([np.ones(len(t))] + [t[c].to_numpy(dtype=float) for c in cols])
            b, e = C.ols(X, t["y"].to_numpy(dtype=float))
            out[n][mname] = {"cols": ["const"] + cols, "b": [float(x) for x in b], "smear": float(np.mean(np.exp(e)))}
    return out
