"""D-CME-ROLL (exact check inside the premise D-FUTCARRY-P): which minute is the continuous BTC=F close, and on which row does the
continuous series roll to the next contract?

Neither question needs the carry: the minute is the CT minute whose Bybit BTCUSDT close makes the day-to-day change of
x = ln(F / P) least noisy (robust sd, 1.4826 x MAD, of dx over consecutive valid rows away from any last trading day); the roll is
the row offset k (trading rows relative to the CME last trading day, k = 0 on the LTD row) at which dx jumps (standardised
|dx| / robust sd) in each contract month. Only dispersions and standardised jumps are reported; no mean of dx or of the carry.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from . import common as C
from . import data as D


def rsd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) > 10 else float("nan")


def ltd_set(y0: int = 2017, y1: int = 2027) -> list[date]:
    return sorted(C.cme_ltd(y, m) for y in range(y0, y1 + 1) for m in range(1, 13))


def offsets(dates: list[date], ltds: list[date]) -> np.ndarray:
    """Trading-row offset of each row to the nearest LTD (k = 0 on the LTD row, or on the first row after a missing LTD row is
    not assigned: rows are counted from the LTD position in the row list), +-99 when farther than 8 rows."""
    pos = np.searchsorted(np.array(dates, dtype="datetime64[D]"), np.array(ltds, dtype="datetime64[D]"))
    k = np.full(len(dates), 99, dtype=np.int64)
    ds = np.array(dates, dtype="datetime64[D]")
    for L, p in zip(ltds, pos):
        has = p < len(dates) and ds[min(p, len(dates) - 1)] == np.datetime64(L)
        for j in range(max(0, p - 8), min(len(dates), p + 9)):
            off = j - p if has else (j - p if j < p else j - p + 1)
            if abs(off) < abs(k[j]):
                k[j] = off
    return k


def minute_search(cme: pl.DataFrame, bars5: tuple, minutes=C.MINUTES_CT, lo: str = "2020-04-02", hi: str = "2026-09-27") -> dict:
    dates = cme["date"].to_list()
    k = offsets(dates, ltd_set())
    ok_row = (~cme["q_zero_vol"].to_numpy() & ~cme["q_close_outside"].to_numpy() & ~cme["q_repeat"].to_numpy()
              & (cme["date"].cast(pl.Utf8).to_numpy() >= lo) & (cme["date"].cast(pl.Utf8).to_numpy() < hi))
    away = np.abs(k) > 6
    F = cme["close"].to_numpy().astype(float)
    rows = []
    for hm in minutes:
        t = np.array([C.settle_ms(z, hm) for z in dates], dtype=np.int64)
        P = D.at_times(*bars5, t)
        x = np.log(F / P)
        v = ok_row & np.isfinite(x)
        i = np.arange(1, len(x))
        m = v[i] & v[i - 1] & away[i] & away[i - 1]
        dx = x[i[m]] - x[i[m] - 1]
        rows.append({"ct": f"{hm[0]:02d}:{hm[1]:02d}", "n": int(m.sum()), "rsd_bp": rsd(dx) * 1e4, "sd_bp": float(np.std(dx, ddof=1) * 1e4)})
    best = min(rows, key=lambda r: r["rsd_bp"])
    srt = sorted(rows, key=lambda r: r["rsd_bp"])
    return {"table": rows, "best": best, "second": srt[1], "ratio_second_to_best": srt[1]["rsd_bp"] / best["rsd_bp"],
            "window": [lo, hi]}


def roll_scan(p: pl.DataFrame) -> dict:
    """Per contract month: standardised dx at offsets k in ROLL_K; the offset of the largest |dx| / rsd; volume ratios."""
    dates = p["date"].to_list()
    ltds = [L for L in ltd_set() if dates[0] < L <= dates[-1]]
    k = offsets(dates, ltds)
    x = p["x"].to_numpy()
    v = p["valid"].to_numpy()
    vol = p["volume"].to_numpy().astype(float)
    i = np.arange(1, len(x))
    dx = np.full(len(x), np.nan)
    m = v[i] & v[i - 1]
    dx[i[m]] = x[i[m]] - x[i[m] - 1]
    away = (np.abs(k) > 6) & np.isfinite(dx)
    s = rsd(dx[away])
    z = dx / s
    per_k = {}
    for kk in C.ROLL_K:
        zz = z[(k == kk) & np.isfinite(z)]
        per_k[str(kk)] = {"n": int(len(zz)), "median_abs_z": float(np.median(np.abs(zz))) if len(zz) else None,
                          "share_abs_z_gt4": float(np.mean(np.abs(zz) > 4)) if len(zz) else None,
                          "share_pos": float(np.mean(zz > 0)) if len(zz) else None}
    months, argk = [], []
    ds = np.array(dates, dtype="datetime64[D]")
    for L in ltds:
        pos = int(np.searchsorted(ds, np.datetime64(L)))
        lo, hi = max(1, pos - 8), min(len(x), pos + 9)
        idx = [j for j in range(lo, hi) if k[j] in C.ROLL_K and np.isfinite(z[j])]
        if not idx:
            months.append({"ltd": L.isoformat(), "argmax_k": None})
            continue
        j = max(idx, key=lambda q: abs(z[q]))
        pre = vol[max(0, pos - 15):max(0, pos - 6)]
        vr = {str(int(k[q])): float(vol[q] / np.median(pre)) if len(pre) and np.median(pre) > 0 else None for q in idx}
        has_ltd_row = bool(pos < len(ds) and ds[pos] == np.datetime64(L))
        months.append({"ltd": L.isoformat(), "argmax_k": int(k[j]), "max_abs_z": float(abs(z[j])), "sign": int(np.sign(z[j])),
                       "has_ltd_row": has_ltd_row, "vol_ratio": vr})
        argk.append(int(k[j]))
    ak = np.array(argk)
    dist = {str(kk): int((ak == kk).sum()) for kk in C.ROLL_K}
    big = [mm for mm in months if mm.get("argmax_k") is not None and mm["max_abs_z"] > 4]
    return {"rsd_bp_away": s * 1e4, "per_k": per_k, "argmax_k_dist": dist, "months": months, "n_months": len(ltds),
            "n_big": len(big), "big_argmax_k_dist": {str(kk): int(sum(1 for mm in big if mm["argmax_k"] == kk)) for kk in C.ROLL_K}}


def qa(cme: pl.DataFrame) -> dict:
    d = cme.with_columns(pl.col("date").dt.year().alias("y"))
    out = {"rows": d.height, "first": str(d["date"].min()), "last": str(d["date"].max())}
    for q in ("q_zero_vol", "q_close_outside", "q_repeat", "q_same_volume"):
        g = d.filter(pl.col(q)).group_by("y").len().sort("y")
        out[q] = {str(a): int(b) for a, b in g.iter_rows()}
        out[q + "_dates"] = [str(z) for z in d.filter(pl.col(q))["date"].to_list()][:60]
    wd = d.filter(pl.col("date").dt.weekday() >= 6)
    out["weekend_rows"] = wd.height
    gaps = np.diff(np.array(d["date"].to_list(), dtype="datetime64[D]")).astype(int)
    out["gap_hist"] = {str(g): int((gaps == g).sum()) for g in sorted(set(gaps.tolist()))}
    return out
