"""INTAKE1 batch-1 candidates from the web intake (research/programs/strategy_intake_2026-12-24.md), as registered in
research/hypotheses_pending/INTAKE1.yaml:

  HOD  (S8)   BTC hour-of-day seasonality: long 22:00 -> 00:00 UTC (Quantpedia / Padysak-Vojtko), neighbourhood of windows.
  IM   (S1/P4/P5/P6) market intraday momentum: the first half-hour (GHLZ) or rest-of-day (Baltussen et al.) return from
       the previous close predicts the last 30 minutes of the session; trade the last 30 minutes in its sign.
  VIX2 (S13/P7) dual VIX signal (Zarattini-Mele-Aziz / QuantConnect replication): VIXY weight from eVRP sign and
       VIX/VIX3M slope, remaining capital in IVV when short vol.
  MEF  (S30)  month-end equity / bond rebalancing flows: fade month-to-date IVV-minus-TLT outperformance into month end.
  FOMC (S10/P11) pre-FOMC 24 h drift, all events and high-VIX-gated.

    python -m ai_trader.research.intake1.others [hod im vix2 mef fomc]
"""

from __future__ import annotations

import gc
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.intake1 import x4
from ai_trader.research.xvb import data as X
from ai_trader.research.xvb.engine import last_close

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake1" / "others"
EXT = ROOT / "data" / "raw" / "ext"
EXT1 = EXT / "intake1"


def _save(name: str, df: pd.DataFrame | pl.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if isinstance(df, pd.DataFrame):
        df.to_parquet(OUT / f"{name}.parquet")
    else:
        df.write_parquet(OUT / f"{name}.parquet")
    print(name, "saved", flush=True)


def yf_series(path: Path, col: str = "adj_close") -> pd.Series:
    d = pl.read_parquet(path).to_pandas()
    s = pd.Series(d[col].to_numpy(), index=pd.to_datetime(d["ts"]).dt.tz_localize(None).dt.normalize())
    return s[~s.index.duplicated(keep="last")].sort_index().astype(float)


# ====================================================================== HOD (S8)
HOD_CELLS = [(19, 1), (19, 2), (20, 1), (20, 2), (21, 1), (21, 2), (21, 3), (22, 1), (22, 2), (23, 1)]
HOD_PRIMARY = (22, 2)


def run_hod() -> None:
    rows = []
    for sym in X.CRYPTO:
        ms, A = X.binance_1m(sym)
        n0 = len(ms) // 1440
        O = A["O"][: n0 * 1440].reshape(n0, 1440).astype(np.float64)
        C = A["C"][: n0 * 1440].reshape(n0, 1440).astype(np.float64)
        d0 = datetime.fromtimestamp(ms[0] / 1000, tz=UTC).date()
        days = pd.date_range(pd.Timestamp(d0), periods=n0, freq="D")
        half = 0.5e-4 if sym in ("BTCUSDT", "ETHUSDT") else 1.5e-4
        for h, k in HOD_CELLS:
            i0, i1 = h * 60, (h + k) * 60 - 1          # open of hh:00, close of the last minute before the exit hour
            o, c = O[:, i0], C[:, i1]
            g = np.log(c / o)
            net = g - 2 * (5.5e-4 + half)
            mk = g - 2 * 2.0e-4
            rows.append(pd.DataFrame({"sym": sym, "cell": f"h{h}_k{k}", "date": days, "gross": g, "net": net, "maker": mk}))
        del ms, A, O, C
        gc.collect()
    _save("hod", pd.concat(rows, ignore_index=True))


# ====================================================================== IM (S1 / P4 / P5 / P6)
IM_SIG = {"f15": 15, "f30": 30, "f60": 60, "rod": None}      # minutes after the open; rod = close - trade window
IM_TRADE = (15, 30, 60)
IM_PRIMARY = ("f30", 30)


def _im_tier(t: dict, cost: dict | None = None) -> pd.DataFrame:
    """Per day, per (signal, trade window): R in ATR(14) units, net of two market fills (no stop slippage)."""
    O, C = t["O"], t["C"]
    D, B = C.shape
    bl = t["bar_len"]
    Cl, li = last_close(C)
    pc = np.r_[np.nan, Cl[:-1]]                       # own previous session close
    a = t["atr"][14]
    cost = cost or t["cost"]
    out = {"date": pd.to_datetime(t["dates"])}
    sess = B * bl if bl != 60 else 390
    for sg, m in IM_SIG.items():
        for tw in IM_TRADE:
            if bl == 60:
                # 1h ETF bars: 09:30, 10:30, ..., 15:30 (30-min last bar). Only first-hour / rest-of-day -> last 30 min.
                if not ((sg == "f60" and tw == 30) or (sg == "rod" and tw == 30)):
                    continue
                si = 0 if sg == "f60" else 5
                ei = 6
            else:
                end_sig = (sess - tw) if sg == "rod" else m
                if end_sig % bl or tw % bl:
                    continue
                si = end_sig // bl - 1
                ei = (sess - tw) // bl
            if ei >= B or si < 0:
                continue
            s_ret = np.log(C[:, si] / pc)
            ent = O[:, ei]
            ex = Cl
            ok = np.isfinite(s_ret) & np.isfinite(ent) & np.isfinite(ex) & (li >= ei) & np.isfinite(a) & (s_ret != 0)
            side = np.sign(s_ret)
            g = side * np.log(ex / ent)
            c = X.side_cost(cost, ent, False) + X.side_cost(cost, ex, False)
            out[f"{sg}_t{tw}_gross"] = np.where(ok, g / a, np.nan)
            out[f"{sg}_t{tw}"] = np.where(ok, (g - c) / a, np.nan)
            out[f"{sg}_t{tw}_absig"] = np.where(ok, np.abs(s_ret) / a, np.nan)
    df = pd.DataFrame(out)
    df["tier"] = t["name"]
    df["seg"] = list(t["seg"])
    return df


def run_im() -> None:
    parts = []
    for name, sym, dp, cost in x4.M1:
        t = x4.tier_bb(name, sym, dp, cost)
        parts.append(_im_tier(t))
        del t
        gc.collect()
    for s in x4.ETFS:
        for iv in ("5m", "1h"):
            t = x4.tier_etf(f"E{iv}_{s}", s, iv)
            parts.append(_im_tier(t))
            del t
            gc.collect()
    us = X.us_trading_days()
    for sym in X.CRYPTO:
        t = X.tier_crypto(sym, "CUS", us)
        parts.append(_im_tier(t))
        del t
        gc.collect()
    # crypto with the 00:00 UTC boundary (P6 alternative): 24 h session
    for sym in ("BTCUSDT", "ETHUSDT"):
        t = X.tier_crypto(sym, "C00")
        t["name"] = f"C00_{sym}"
        parts.append(_im_tier(t))
        del t
        gc.collect()
    _save("im", pd.concat(parts, ignore_index=True))


# ====================================================================== VIX2 (S13 / P7)
VIX_RV = (5, 10, 15, 20, 30)
VIX_SCALE = (0.5, 0.75, 1.0, 1.25, 1.5)
VIX_PRIMARY = (10, 1.0)


def vix2_stream(rvw: int, scale: float, lag: int = 1, ivv=None, vixy=None, vix=None, vix3m=None, rf=None) -> pd.DataFrame:
    idx = vixy.dropna().index.intersection(ivv.index).intersection(vix.index).intersection(vix3m.index)
    ivv, vixy, vix, vix3m = ivv.reindex(idx), vixy.reindex(idx), vix.reindex(idx), vix3m.reindex(idx)
    lr = np.log(ivv).diff()
    rv = lr.rolling(rvw).std() * math.sqrt(252) * 100
    evrp = vix - rv
    cont = vix < vix3m
    w = pd.Series(0.0, index=idx)
    w[(evrp > 0) & cont] = -vix / 100 * scale
    w[(evrp <= 0) & cont] = -0.5 * vix / 100 * scale
    w[(evrp <= 0) & ~cont] = vix / 100 * scale
    w = w.clip(-1.0, 1.0)
    # rebalance band: trade only if the sign flips or |change| > 2 %
    wt = w.copy()
    cur = 0.0
    for i in range(len(w)):
        x = w.iat[i]
        if np.isfinite(x) and (np.sign(x) != np.sign(cur) or abs(x - cur) > 0.02):
            cur = x
        wt.iat[i] = cur
    wv = wt.shift(lag)                                   # decided at close t-lag, held over day t
    wi = (1 - wv.abs()).where(wv < 0, 0.0)               # remaining capital in IVV only when short vol
    rv_ = vixy.pct_change()
    ri = ivv.pct_change()
    rfd = rf.reindex(idx).ffill().fillna(0.0)
    cash = 1 - wv.abs() - wi
    tc = wv.diff().abs() * 5e-4 + wi.diff().abs() * 1e-4
    borrow = (-wv).clip(lower=0) * 0.05 / 252
    ret = wv * rv_ + wi * ri + cash * rfd - tc - borrow
    return pd.DataFrame({"ret": ret, "excess": ret - rfd, "w_vixy": wv, "w_ivv": wi, "ivv_excess": ri - rfd})


def run_vix2() -> None:
    ivv = yf_series(EXT / "IVV_1d.parquet")
    vixy = yf_series(EXT1 / "VIXY_1d.parquet")
    vix = yf_series(EXT / "IDX_VIX_1d.parquet", "close")
    vix3m = yf_series(EXT / "IDX_VIX3M_1d.parquet", "close")
    irx = yf_series(EXT1 / "IDX_IRX_1d.parquet", "close") / 100
    rf = (1 + irx) ** (1 / 252) - 1
    cols = {}
    for rvw in VIX_RV:
        for sc in VIX_SCALE:
            s = vix2_stream(rvw, sc, 1, ivv, vixy, vix, vix3m, rf)
            cols[f"rv{rvw}_s{sc}"] = s["excess"]
            if (rvw, sc) == VIX_PRIMARY:
                cols["ivv_excess"] = s["ivv_excess"]
                cols["primary_w_vixy"] = s["w_vixy"]
                cols["primary_lag0"] = vix2_stream(rvw, sc, 0, ivv, vixy, vix, vix3m, rf)["excess"]
    _save("vix2", pd.DataFrame(cols))


# ====================================================================== MEF (S30)
MEF_K = (3, 4, 5, 6, 7)
MEF_THR = (0.0, 0.5)
MEF_PRIMARY = (5, 0.0)


def run_mef() -> None:
    ivv = yf_series(EXT / "IVV_1d.parquet")
    tlt = yf_series(EXT1 / "TLT_1d.parquet")
    idx = ivv.index.intersection(tlt.index)
    ivv, tlt = ivv.reindex(idx), tlt.reindex(idx)
    ri, rb = ivv.pct_change(), tlt.pct_change()
    si = np.log(ivv).diff().rolling(60, min_periods=40).std().shift(1)
    sb = np.log(tlt).diff().rolling(60, min_periods=40).std().shift(1)
    tgt = 0.10 / math.sqrt(252)
    wi_base = (tgt / si).clip(upper=3.0)
    wb_base = (tgt / sb).clip(upper=3.0)
    ym = pd.Series(idx.year * 100 + idx.month, index=idx)
    month_last = ym.groupby(ym).apply(lambda s: s.index[-1])
    pos_of = {d: i for i, d in enumerate(idx)}
    cols = {}
    for k in MEF_K:
        for thr in MEF_THR:
            dirn = pd.Series(0.0, index=idx)
            past_mtd = []
            months = list(month_last.index)
            for j in range(1, len(months)):
                T = month_last[months[j]]
                prevT = month_last[months[j - 1]]
                iT = pos_of[T]
                iD = iT - k
                if iD <= pos_of[prevT]:
                    continue
                D = idx[iD]
                mtd = math.log(ivv[D] / ivv[prevT]) - math.log(tlt[D] / tlt[prevT])
                sd = np.std(past_mtd) if len(past_mtd) >= 24 else np.nan
                past_mtd.append(mtd)
                if thr > 0 and not np.isfinite(sd):
                    continue
                if mtd > thr * (sd if thr > 0 else 0):
                    d = -1.0                                # equities ran ahead: short equity / long bond
                elif mtd < -thr * (sd if thr > 0 else 0):
                    d = 1.0
                else:
                    continue
                dirn.iloc[iD + 1: iT + 1] = d              # held from close D to close T
            wi = dirn * wi_base.ffill()
            wb = -dirn * wb_base.ffill()
            # weights fixed at entry within each episode: use the entry-day weights
            ent = (dirn != dirn.shift(1)) & (dirn != 0)
            wi_e = wi.where(ent).ffill().where(dirn != 0, 0.0)
            wb_e = wb.where(ent).ffill().where(dirn != 0, 0.0)
            tc = (wi_e.diff().abs().fillna(0) * 1e-4 + wb_e.diff().abs().fillna(0) * 2e-4)
            cols[f"k{k}_thr{thr}"] = wi_e * ri + wb_e * rb - tc
    _save("mef", pd.DataFrame(cols))


# ====================================================================== FOMC (S10 / P11)
def run_fomc() -> None:
    ev = pl.read_parquet(ROOT / "data" / "research" / "news" / "events" / "events.parquet").filter(pl.col("kind") == "fomc")
    ts = [t for t in ev["scheduled_ts"].to_list() if t < datetime(2026, 12, 23, tzinfo=UTC)]
    vix = yf_series(EXT / "IDX_VIX_1d.parquet", "close")
    vmed = vix.rolling(252, min_periods=126).median()
    rows = []

    def window(ms, C, t, cost):
        t1 = int(t.timestamp() * 1000) - 5 * 60_000
        t0 = int(t.timestamp() * 1000) - 24 * 3_600_000
        i0 = int(np.searchsorted(ms, t0, side="right")) - 1
        i1 = int(np.searchsorted(ms, t1, side="right")) - 1
        # last finite closes at or before each time
        while i0 >= 0 and not np.isfinite(C[i0]):
            i0 -= 1
        while i1 >= 0 and not np.isfinite(C[i1]):
            i1 -= 1
        if i0 < 0 or i1 <= i0 or (t1 - ms[i1]) > 3 * 3_600_000 or (t0 - ms[i0]) > 3 * 3_600_000:
            return np.nan
        return math.log(C[i1] / C[i0]) - cost

    for sym in ("BTCUSDT", "ETHUSDT"):
        ms, A = X.binance_1m(sym)
        C = A["C"].astype(np.float64)
        for t in ts:
            rows.append({"inst": sym, "ts": t, "ret": window(ms, C, t, 2 * (5.5e-4 + 0.5e-4))})
        del ms, A, C
        gc.collect()
    for sym, cost in (("SPX500", 2 * 0.25 / 5000 + 2 * 0.62 / (5 * 5000)), ("NAS100", 2 * 0.25 / 15000 + 2 * 0.62 / (2 * 15000))):
        ms, A = __import__("ai_trader.research.intake1.x6", fromlist=["grid_cfd"]).grid_cfd(sym)
        for t in ts:
            if datetime.fromtimestamp(ms[0] / 1000, tz=UTC) < t < datetime.fromtimestamp(ms[-1] / 1000, tz=UTC):
                rows.append({"inst": sym, "ts": t, "ret": window(ms, A["C"], t, cost)})
        del ms, A
        gc.collect()
    d = pl.read_parquet(EXT1 / "IVV_1h.parquet").drop_nulls(["close"])
    ms = d["ts"].dt.epoch("ms").to_numpy() + 3_600_000            # bar END (the 15:30 bar ends at 16:00; ~30 min early)
    C = d["close"].to_numpy().astype(float)
    for t in ts:
        if datetime.fromtimestamp(ms[0] / 1000, tz=UTC) < t < datetime.fromtimestamp(ms[-1] / 1000, tz=UTC):
            rows.append({"inst": "IVV1h", "ts": t, "ret": window(ms, C, t, 2 * (0.01 / 600))})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime([x.date() for x in df["ts"]])
    prev = df["date"] - pd.Timedelta(days=1)
    df["vix_prev"] = vix.reindex(pd.date_range(vix.index.min(), vix.index.max())).ffill().reindex(prev).to_numpy()
    df["vmed_prev"] = vmed.reindex(pd.date_range(vmed.index.min(), vmed.index.max())).ffill().reindex(prev).to_numpy()
    df["hi_iv"] = df["vix_prev"] > df["vmed_prev"]
    df["ts"] = df["ts"].astype(str)
    _save("fomc", df)


if __name__ == "__main__":
    for g in sys.argv[1:] or ["hod", "im", "vix2", "mef", "fomc"]:
        {"hod": run_hod, "im": run_im, "vix2": run_vix2, "mef": run_mef, "fomc": run_fomc}[g]()
