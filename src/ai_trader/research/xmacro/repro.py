"""D-XMAC-0: reproductions and point-in-time checks (block XMACRO)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D

VOLMON_F0_IS = 0.24176324728305815
VOLMON_F0_DAYS = 4777


def check_a_daily_span(name: str) -> dict:
    """Monday daily bar vs the 1h bars of the Sunday-evening session (ES_F_1h / NQ_F_1h, 2024-08 ..)."""
    d = D.load_daily(name)
    h = pd.read_parquet(D.EXT / f"{name}_F_1h.parquet")
    h["ts"] = pd.to_datetime(h["ts"], utc=True)
    tick = 0.25
    rows = []
    for m in d.index[(d.index.day_of_week == 0) & (d.index >= pd.Timestamp("2024-08-05"))]:
        sun = (m - pd.Timedelta(days=1)).tz_localize("UTC")
        end = m.tz_localize("UTC") + pd.Timedelta(hours=22)
        seg = h[(h["ts"] >= sun + pd.Timedelta(hours=21)) & (h["ts"] < end)]
        if len(seg) < 10:
            continue
        first = seg.iloc[0]
        rows.append({"m": m, "first_hour_utc": first["ts"].hour, "open_match": abs(first["open"] - d.loc[m, "open"]) <= tick,
                     "high_match": abs(seg["high"].max() - d.loc[m, "high"]) <= tick,
                     "low_match": abs(seg["low"].min() - d.loc[m, "low"]) <= tick})
    r = pd.DataFrame(rows)
    if r.empty:
        return {"n": 0}
    return {"n": int(len(r)), "open_match": float(r["open_match"].mean()), "high_match": float(r["high_match"].mean()),
            "low_match": float(r["low_match"].mean()), "first_hour_utc_counts": r["first_hour_utc"].value_counts().to_dict()}


def check_b_ext_vs_cotx(name: str) -> dict:
    a = D.load_daily(name)
    b = D.load_daily(name, source="cotx")
    j = a.join(b, rsuffix="_c", how="inner")
    rel = {c: float((j[c] / j[f"{c}_c"] - 1).abs().max()) for c in ("open", "high", "low", "close")}
    return {"common_rows": int(len(j)), "max_rel_diff": rel, "rows_rel_gt_1e6": int(((j["close"] / j["close_c"] - 1).abs() > 1e-6).sum())}


def check_c_lake(grids: dict, dvols: dict, nfci: pd.DataFrame, n: int = 12) -> dict:
    """Spot checks against Lake.read_asof at the origin stamp."""
    lk = D.lake()
    rng = np.random.default_rng(C.SEED)
    out = {"bars": [], "dvol": [], "nfci": []}
    # bars: stamps at Sunday 22:00 UTC and US-close 22:00 UTC
    stamps = pd.date_range("2021-06-06 22:00", "2026-12-20 22:00", freq="7D", tz="UTC")
    for S in rng.choice(stamps, n, replace=False):
        S = pd.Timestamp(S)
        for sym, g in grids.items():
            df = lk.read_asof("bars", S.to_pydatetime(), symbols=[sym], start=(S - pd.Timedelta(hours=6)).to_pydatetime(),
                              filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                              columns=["close_ts", "close", "known_ts"]).to_pandas()
            last = df.sort_values("close_ts").iloc[-1]
            ct = int(C.to_ms([last["close_ts"]])[0])
            exp_ct = int(C.to_ms([S])[0]) - C.HOUR_MS
            out["bars"].append({"S": str(S), "sym": sym, "last_close_ts_is_S_minus_1h": ct == exp_ct,
                                "abs_diff": abs(float(last["close"]) - g.px(ct))})
    for S in rng.choice(stamps, n, replace=False):
        S = pd.Timestamp(S)
        for a, dv in dvols.items():
            df = lk.read_asof("alt_series", S.to_pydatetime(), symbols=[a], start=(S - pd.Timedelta(hours=6)).to_pydatetime(),
                              filters={"source": "deribit", "series_id": "dvol_close"}, columns=["event_ts", "value", "known_ts"]).to_pandas()
            last = df.sort_values("event_ts").iloc[-1]
            v, _ = D.dvol_at(dv, int(C.to_ms([S])[0]))
            out["dvol"].append({"S": str(S), "entity": a, "abs_diff": abs(float(last["value"]) - v)})
    ks = nfci.sample(n, random_state=C.SEED)
    for rec in ks.to_dict("records"):
        K = rec["K"]
        df = lk.read_asof("alt_series", K.to_pydatetime(), symbols=None,
                          start=(rec["E0"] - pd.Timedelta(days=1)).to_pydatetime(), end=(rec["E1"] + pd.Timedelta(days=1)).to_pydatetime(),
                          filters={"source": "fred", "series_id": "NFCI"}, columns=["event_ts", "value", "known_ts"]).to_pandas()
        df["event_ts"] = pd.to_datetime(df["event_ts"], utc=True)
        df = df.sort_values("event_ts")
        v1 = float(df.loc[df["event_ts"] == rec["E1"], "value"].iloc[0])
        v0 = float(df.loc[df["event_ts"] == rec["E0"], "value"].iloc[0])
        out["nfci"].append({"K": str(K), "abs_diff_v1": abs(v1 - rec["nfci"]), "abs_diff_v0": abs(v0 - rec["nfci_prev"]),
                            "latest_event_match": pd.Timestamp(df["event_ts"].max()) == rec["E1"]})
    summ = {
        "bars_n": len(out["bars"]), "bars_max_abs_diff": max(x["abs_diff"] for x in out["bars"]),
        "bars_last_bar_is_S_minus_1h": all(x["last_close_ts_is_S_minus_1h"] for x in out["bars"]),
        "dvol_n": len(out["dvol"]), "dvol_max_abs_diff": max(x["abs_diff"] for x in out["dvol"]),
        "nfci_n": len(out["nfci"]), "nfci_max_abs_diff": max(max(x["abs_diff_v1"], x["abs_diff_v0"]) for x in out["nfci"]),
        "nfci_latest_event_match": all(x["latest_event_match"] for x in out["nfci"]),
    }
    summ["pass"] = (summ["bars_max_abs_diff"] < 1e-9 and summ["bars_last_bar_is_S_minus_1h"] and summ["dvol_max_abs_diff"] < 1e-9
                    and summ["nfci_max_abs_diff"] < 1e-12 and summ["nfci_latest_event_match"])
    return {"summary": summ, "detail": out}


def check_d_volmon(fr: dict) -> dict:
    """Reproduce H-VOLMON-F0's llm_in_sample QLIKE of the pooled HAR with the shared trendsr loader and VOLMON's fit."""
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.volmon import futures as VF

    Pf = VF.fit_predict(VF.panel_features(fr))
    bl = []
    for n, f in fr.items():
        dP = f["adj"].astype(float).diff()
        bl.append(pd.DataFrame({"name": n, "date": f.index, "F_bl": (E._blended_std(dP) ** 2).to_numpy()}))
    Pf = Pf.merge(pd.concat(bl, ignore_index=True), on=["name", "date"], how="left")
    q = Pf[Pf["F_har"].notna() & Pf["F_bl"].notna() & Pf["y20"].notna() & (Pf["F_bl"] > 0)].copy()
    q["rv"] = np.exp(q["y20"])
    q = q[q["rv"] > 0]
    q["L_har"] = VF.qlike(q["rv"].to_numpy(), q["F_har"].to_numpy())
    daily = q.groupby("date")["L_har"].mean()
    m = daily.index < pd.Timestamp("2026-07-01")
    val = float(daily[m].mean())
    return {"qlike_har_is": val, "days": int(m.sum()), "recorded": VOLMON_F0_IS, "recorded_days": VOLMON_F0_DAYS,
            "abs_diff": abs(val - VOLMON_F0_IS), "pass": abs(val - VOLMON_F0_IS) < 1e-6 and int(m.sum()) == VOLMON_F0_DAYS}


def run(grids: dict, dvols: dict, nfci: pd.DataFrame, fr: dict) -> dict:
    res = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    res["a_daily_span"] = {n: check_a_daily_span(n) for n in ("ES", "NQ")}
    res["b_ext_vs_cotx"] = {n: check_b_ext_vs_cotx(n) for n in ("ES", "NQ")}
    res["c_lake"] = check_c_lake(grids, dvols, nfci)
    res["d_volmon"] = check_d_volmon(fr)
    res["daily_cleaning"] = {n: D.load_daily(n, source=("cotx" if n in ("YM", "RTY", "CL", "GC") else None)).attrs
                             for n in ("ES", "NQ", "YM", "RTY", "CL", "GC")}
    return res
