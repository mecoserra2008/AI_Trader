"""D-RELEV-HALFLIFE: after OI flushes, how fast OI rebuilds and funding's sign returns (descriptive; block DESC27).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc27.relev [rb1|bn|by|summary|all]

rb1      HLAUD's stored IS dL and six losses from hlaud.common.seg_stats on main_e2.npz (aggregation step only).
bn       primary: every casclong/bn1h symbol with OI, relx/binance_funding; events 2021-01-01 .. bn1h end.
by       arm: Bybit 4h OI snapshots and funding (altwk raw) with casclong/by4h closes.
summary  Kaplan-Meier medians, shares and cuts -> data/research/desc27/relev.json (events in relev_events_<src>.csv).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import common as C

R = C.ROOT / "data" / "research"
BN1H = R / "casclong" / "bn1h"
BY4H = R / "casclong" / "by4h"
BNF = R / "relx" / "binance_funding"
BYOI = R / "altwk" / "raw" / "oi"
BYF = R / "altwk" / "raw" / "funding"
T0 = C.ms(2021, 1, 1)
CUT = C.ms(2026, 7, 1)
CENSOR_D = 90.0
SIG_D, SIG_MIN_D = 90, 60
DECLUSTER_H = 72
PRE_F_D = 7
FLIP_H = 72
CORE = ("BTCUSDT", "ETHUSDT")
HLAUD_RB1 = {"dL": 0.0856, "L": {"30": 5.108, "60": 5.049, "180": 4.951, "365": 4.903, "730": 4.866, "inf": 4.865}}


def rb1() -> dict:
    from ai_trader.research.hlaud import common as HC

    z = np.load(R / "hlaud" / "main_e2.npz")
    e2, is_ = z["e2"].astype(np.float64), z["is_"]
    m = is_.astype(bool)
    s = HC.seg_stats(e2, m)
    stored = json.loads((R / "hlaud" / "res_main.json").read_text(encoding="utf-8"))
    got = {"dL": float(s["dL"]), "G": float(s["G"]), "L": dict(zip(HC.HNAMES, [float(x) for x in s["L"]])), "n_pairs": int(s["n_pairs"]),
           "n_orig": int(s["n_orig"])}
    want = stored["is"]
    ok = abs(got["dL"] - want["dL"]) < 1e-5 and abs(got["G"] - want["G"]) < 1e-5 and got["n_pairs"] == want["n_pairs"]
    out = {"got": got, "stored": {"dL": want["dL"], "G": want["G"], "L": want["L"], "n_pairs": want["n_pairs"], "n_orig": want["n_orig"]},
           "exact": bool(ok), "abs_diff_dL": abs(got["dL"] - want["dL"]), "note": "e2 stored as float32 (tolerance 1e-5); aggregation of the stored per-origin squared errors only; the walk (walk_k) is not re-run"}
    C.save("relev_rb1.json", out)
    C.log("[relev rb1]", out["exact"], got["dL"], want["dL"])
    return out


def _rolling_sd_before(x: np.ndarray, win: int, minp: int) -> np.ndarray:
    return pd.Series(x).rolling(win, min_periods=minp).std().shift(1).to_numpy()


def events_one(sym: str, ts: np.ndarray, lnoi: np.ndarray, lnp: np.ndarray, step_h: int, fts: np.ndarray, frt: np.ndarray) -> list[dict]:
    """ts: regular grid (ms) with step step_h hours; lnoi / lnp: log OI snapshot and log price AT each grid instant (NaN missing)."""
    k24 = 24 // step_h
    n = len(ts)
    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    x[k24:] = lnoi[k24:] - lnoi[:-k24]
    y[k24:] = lnp[k24:] - lnp[:-k24]
    per_day = 24 // step_h
    sx = _rolling_sd_before(x, SIG_D * per_day, SIG_MIN_D * per_day)
    sy = _rolling_sd_before(y, SIG_D * per_day, SIG_MIN_D * per_day)
    with np.errstate(invalid="ignore"):
        hit = (ts >= T0) & np.isfinite(x) & np.isfinite(y) & (sx > 0) & (sy > 0) & (x <= -2 * sx) & (np.abs(y) >= 2 * sy)
    out = []
    last = -10 ** 18
    fin_oi = np.isfinite(lnoi)
    last_fin = int(np.flatnonzero(fin_oi)[-1]) if fin_oi.any() else -1
    cen_k = int(CENSOR_D * 24 / step_h)
    for i in np.flatnonzero(hit):
        if ts[i] - last < DECLUSTER_H * C.H1:
            continue
        last = ts[i]
        L0 = lnoi[i - k24]
        w = lnoi[i: i + k24 + 1]
        if not np.isfinite(w).any():
            continue
        tau = i + int(np.nanargmin(w))
        tgt = 0.5 * (lnoi[tau] + L0)
        hi = min(i + cen_k, n - 1)
        seg = lnoi[tau + 1: hi + 1]
        with np.errstate(invalid="ignore"):
            j = np.flatnonzero(seg >= tgt)
        if len(j):
            d_oi, ev_oi = (tau + 1 + int(j[0]) - i) * step_h / 24.0, True
        else:
            d_oi, ev_oi = min(CENSOR_D, (min(last_fin, hi) - i) * step_h / 24.0), False
        row = {"symbol": sym, "t": int(ts[i]), "x": float(x[i]), "y": float(y[i]), "sx": float(sx[i]), "sy": float(sy[i]),
               "drop_depth": float(L0 - lnoi[tau]), "days_oi": float(d_oi), "oi_event": ev_oi,
               "s0": 0, "flipped": None, "days_f": np.nan, "f_event": None}
        # funding
        if len(fts):
            a, b = ts[i] - C.H1 * 24 - PRE_F_D * C.DAY, ts[i] - C.H1 * 24
            pre = frt[(fts >= a) & (fts < b)]
            s0 = int(np.sign(pre.mean())) if len(pre) else 0
            row["s0"] = s0
            if s0 != 0:
                post_m = fts >= ts[i]
                pts, prt = fts[post_m], frt[post_m]
                opp = np.flatnonzero((np.sign(prt) == -s0) & (pts <= ts[i] + FLIP_H * C.H1))
                end_t = min(ts[i] + CENSOR_D * C.DAY, fts[-1])
                if not len(opp):
                    row.update(flipped=False, days_f=0.0, f_event=True)
                else:
                    f1 = opp[0]
                    back = np.flatnonzero((np.arange(len(pts)) > f1) & (np.sign(prt) == s0) & (pts <= ts[i] + CENSOR_D * C.DAY))
                    if len(back):
                        row.update(flipped=True, days_f=float((pts[back[0]] - ts[i]) / C.DAY), f_event=True)
                    else:
                        row.update(flipped=True, days_f=float(max(0.0, (end_t - ts[i]) / C.DAY)), f_event=False)
        out.append(row)
    return out


def bn() -> pd.DataFrame:
    rows = []
    syms = sorted(p.stem for p in BN1H.glob("*.parquet"))
    for s in syms:
        t = pq.read_table(BN1H / f"{s}.parquet", columns=["ts", "close", "oi"]).to_pandas()
        if t["oi"].notna().sum() < 24 * 120:
            continue
        t = t.sort_values("ts").drop_duplicates("ts", keep="last")
        g = np.arange(int(t["ts"].iloc[0]), int(t["ts"].iloc[-1]) + C.H1, C.H1, dtype=np.int64)
        t = t.set_index("ts").reindex(g)
        oi = t["oi"].to_numpy(float)
        lnoi = np.log(np.where(oi > 0, oi, np.nan))
        cl = t["close"].to_numpy(float)
        p_at = np.r_[np.nan, cl[:-1]]                 # price at instant t = close of the bar opening at t - 1h
        lnp = np.log(np.where(p_at > 0, p_at, np.nan))
        fts, frt = np.array([], np.int64), np.array([])
        fp = BNF / f"{s}.parquet"
        if fp.exists():
            f = pq.read_table(fp, columns=["ts", "rate"]).to_pandas().dropna().sort_values("ts").drop_duplicates("ts")
            fts, frt = f["ts"].to_numpy(np.int64), f["rate"].to_numpy(float)
        rows += events_one(s, g, lnoi, lnp, 1, fts, frt)
    df = pd.DataFrame(rows)
    C.save_csv("relev_events_bn.csv", df)
    C.log("[relev bn]", len(df), "events", df["symbol"].nunique() if len(df) else 0, "symbols")
    return df


def by() -> pd.DataFrame:
    rows = []
    syms = sorted(p.stem for p in BYOI.glob("*.parquet"))
    for s in syms:
        bp = BY4H / f"{s}.parquet"
        if not bp.exists():
            continue
        o = pq.read_table(BYOI / f"{s}.parquet", columns=["ts", "oi"]).to_pandas().dropna().sort_values("ts").drop_duplicates("ts", keep="last")
        b = pq.read_table(bp, columns=["close_ms", "c"]).to_pandas().dropna().sort_values("close_ms").drop_duplicates("close_ms", keep="last")
        if len(o) < 6 * 120:
            continue
        step = 4 * C.H1
        g = np.arange(int(o["ts"].iloc[0]) // step * step, int(o["ts"].iloc[-1]) + step, step, dtype=np.int64)
        oi = o.set_index("ts")["oi"].reindex(g).to_numpy(float)
        px = b.set_index("close_ms")["c"].reindex(g).to_numpy(float)
        lnoi = np.log(np.where(oi > 0, oi, np.nan))
        lnp = np.log(np.where(px > 0, px, np.nan))
        fts, frt = np.array([], np.int64), np.array([])
        fp = BYF / f"{s}.parquet"
        if fp.exists():
            f = pq.read_table(fp, columns=["ts", "rate"]).to_pandas().dropna().sort_values("ts").drop_duplicates("ts")
            fts, frt = f["ts"].to_numpy(np.int64), f["rate"].to_numpy(float)
        rows += events_one(s, g, lnoi, lnp, 4, fts, frt)
    df = pd.DataFrame(rows)
    C.save_csv("relev_events_by.csv", df)
    C.log("[relev by]", len(df), "events", df["symbol"].nunique() if len(df) else 0, "symbols")
    return df


def cut_stats(d: pd.DataFrame) -> dict:
    if not len(d):
        return {"n": 0}
    o = {"n": int(len(d)), "symbols": int(d["symbol"].nunique()), "event_days": int((d["t"] // C.DAY).nunique()),
         "km_median_days_oi": C.km_median(d["days_oi"].to_numpy(), d["oi_event"].to_numpy(bool)),
         "censored_share_oi": float(1 - d["oi_event"].mean()),
         "recovered_within": {str(k): float(((d["days_oi"] <= k) & d["oi_event"]).mean()) for k in (1, 3, 7, 30, 90)},
         "median_drop_depth_log": float(d["drop_depth"].median())}
    dd = d.assign(day=d["t"] // C.DAY)
    dm = dd[dd["oi_event"]].groupby("day")["days_oi"].median()
    o["median_of_day_medians_oi_uncensored"] = float(dm.median()) if len(dm) else float("nan")
    f = d[d["s0"] != 0]
    if len(f):
        o["funding_n"] = int(len(f))
        o["s0_positive_share"] = float((f["s0"] > 0).mean())
        o["flipped_share"] = float(f["flipped"].astype(bool).mean())
        o["km_median_days_f_all"] = C.km_median(f["days_f"].to_numpy(float), f["f_event"].astype(bool).to_numpy())
        ff = f[f["flipped"].astype(bool)]
        o["km_median_days_f_flipped"] = C.km_median(ff["days_f"].to_numpy(float), ff["f_event"].astype(bool).to_numpy()) if len(ff) else float("nan")
        o["censored_share_f_flipped"] = float(1 - ff["f_event"].astype(bool).mean()) if len(ff) else float("nan")
    return o


def summary() -> dict:
    res = {"version": C.VERSION, "id": "D-RELEV-HALFLIFE"}
    try:
        res["rb1"] = C.load("relev_rb1.json")
    except FileNotFoundError:
        res["rb1"] = None
    for src in ("bn", "by"):
        p = C.OUT / f"relev_events_{src}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["oi_event"] = d["oi_event"].astype(bool)
        d["year"] = pd.to_datetime(d["t"], unit="ms", utc=True).dt.year
        core = d["symbol"].isin(CORE)
        r = {"all": cut_stats(d), "long_flush_y_neg": cut_stats(d[d["y"] < 0]), "short_squeeze_y_pos": cut_stats(d[d["y"] > 0]),
             "btc_eth": cut_stats(d[core]), "rest": cut_stats(d[~core]), "IS": cut_stats(d[d["t"] < CUT]), "HO": cut_stats(d[d["t"] >= CUT]),
             "by_year": {str(y): cut_stats(g) for y, g in d.groupby("year")},
             "btc_eth_by_dir": {"y_neg": cut_stats(d[core & (d["y"] < 0)]), "y_pos": cut_stats(d[core & (d["y"] > 0)])},
             "first_event": str(pd.to_datetime(d["t"].min(), unit="ms", utc=True)), "last_event": str(pd.to_datetime(d["t"].max(), unit="ms", utc=True))}
        res[src] = r
    C.save("relev.json", res)
    C.log("[relev summary]", {s: (res[s]["all"]["n"], res[s]["all"]["km_median_days_oi"], res[s]["all"].get("km_median_days_f_all"),
                                  res[s]["all"].get("flipped_share")) for s in ("bn", "by") if s in res})
    return res


if __name__ == "__main__":
    t0 = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("rb1", "all"):
        rb1()
    if what in ("bn", "all"):
        bn()
    if what in ("by", "all"):
        by()
    if what in ("summary", "all"):
        summary()
    C.log("[relev]", what, f"{time.time() - t0:.0f}s")
