"""OPTW2 section B: daily SVI / Heston / Bates fits on the 08:00 surface (S(D, 07)) and their out-of-sample pricing of the
next hour (S(D, 08)) and the next day (S(D+1, 07)).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.fv calib COIN [YYYY-MM-DD YYYY-MM-DD]
      -> data/research/optw2/fv/<coin>_<start>_<end>_{params,is,oos}.parquet

params: one row per (day, model) with parameters, IS IV-RMSE, failure flag, at-bound flag.
is:     S(D, 07) usable rows with mark IV and each model's IS IV (residual tests B5 / B6).
oos:    target rows (horizon 'h1' = S(D, 08), 'd1' = S(D+1, 07)) with mark / vwap IV, model IVs and the persistence baseline.
Research / paper only; no network.
"""

from __future__ import annotations

import sys
import time
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research import opx_surface as X
from ai_trader.research.optw2 import heston as HS
from ai_trader.research.optw2 import surface as SF

OUT = SF.OUT / "fv"
FAIL_RMSE = 0.05
COLS = ["day", "hh", "instrument", "expiry", "strike", "cp", "tau", "F", "iv_mark", "iv_vwap", "vega", "n", "last_mark", "last_index"]


def model_iv_svi(sm: dict, rows: pl.DataFrame) -> np.ndarray:
    """Sticky-moneyness SVI IV for rows (expiry must have a smile in sm: expiry -> smile dict)."""
    out = np.full(rows.height, np.nan)
    ex = rows["expiry"].to_list()
    k = np.log(rows["strike"].to_numpy() / rows["F"].to_numpy())
    for e in set(ex):
        if e not in sm:
            continue
        m = np.array([x == e for x in ex])
        out[m] = SF.smile_iv(sm[e], k[m])
    return out


def model_iv_param(p: np.ndarray, rows: pl.DataFrame) -> np.ndarray:
    """Heston / Bates IV for rows: per expiry, priced at the group's median tau at each row's F, K, then inverted."""
    out = np.full(rows.height, np.nan)
    if p is None or rows.height == 0:
        return out
    ex = rows["expiry"].to_numpy()
    F, K, tau, iv = (rows[c].to_numpy().astype(float) for c in ("F", "strike", "tau", "iv_mark"))
    cp = np.where(rows["cp"].to_numpy() == "C", 1.0, -1.0)
    for e in np.unique(ex):
        m = np.flatnonzero(ex == e)
        te = float(np.median(tau[m]))
        atm = float(np.nanmedian(iv[m])) if np.isfinite(iv[m]).any() else 0.6
        with np.errstate(all="ignore"):
            px = HS.prices(F[m], K[m], te, cp[m], p, atm * np.sqrt(te))
            out[m] = X.implied_vol(px, F[m], K[m], te, cp[m])
    return out


def day_obj(rows: pl.DataFrame) -> HS.Day:
    cp = np.where(rows["cp"].to_numpy() == "C", 1.0, -1.0)
    return HS.Day(rows["F"].to_numpy(), rows["strike"].to_numpy(), cp, rows["tau"].to_numpy(), rows["iv_mark"].to_numpy(),
                  np.log1p(rows["n"].to_numpy().astype(float)), rows["expiry"].cast(pl.Int32).to_numpy())


def at_bound(p: np.ndarray, kind: str) -> bool:
    lb, ub = (HS.HESTON_LB, HS.HESTON_UB) if kind == "heston" else (HS.BATES_LB, HS.BATES_UB)
    return bool(np.any(np.abs(p - lb) <= 1e-4 * (ub - lb)) or np.any(np.abs(p - ub) <= 1e-4 * (ub - lb)))


def calib(coin: str, start: date | None = None, end: date | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    start = start or SF.FIRST[coin]
    end = end or SF.LAST[coin]
    rows = SF.load_rows(coin, hours=(7, 8), columns=COLS, d0=start, d1=end + timedelta(days=1))
    rows = rows.filter(pl.col("tau") * 365 >= 1.0)
    sm = SF.load_smiles(coin).filter((pl.col("hh") == 7) & (pl.col("day") >= start) & (pl.col("day") <= end))
    smd: dict = {}
    for r in sm.iter_rows(named=True):
        smd.setdefault(r["day"], {})[r["expiry"]] = r
    by = {k[0]: g for k, g in rows.group_by(["day", "hh"]) if k[1] == 7}
    by8 = {k[0]: g for k, g in rows.group_by(["day", "hh"]) if k[1] == 8}
    prm, isr, oos = [], [], []
    warm = {"heston": None, "bates": None}
    d = start
    t0 = time.time()
    while d <= end:
        g = by.get(d)
        if g is None or g.height < 12:
            d += timedelta(days=1)
            continue
        dy = day_obj(g)
        atm = g.filter(pl.col("tau") * 365 <= 45).sort((pl.col("strike") / pl.col("F")).log().abs())
        atm2 = float(atm["iv_mark"][0]) ** 2 if atm.height else 0.36
        fits = {}
        for kind in ("heston", "bates"):
            p, rm = HS.calibrate(dy, kind, warm[kind], atm2)
            fail = p is None or not np.isfinite(rm) or rm > FAIL_RMSE
            fits[kind] = None if p is None else p
            warm[kind] = p if not fail else None
            row = {"day": d, "model": kind, "rmse_is": rm, "fail": fail, "at_bound": (p is not None and at_bound(p, kind))}
            for i, nm in enumerate(HS.NAMES[kind]):
                row[nm] = float(p[i]) if p is not None else float("nan")
            prm.append(row)
        s_d = smd.get(d, {})
        iv_s = model_iv_svi(s_d, g)
        rs = np.where(np.isfinite(iv_s), iv_s - g["iv_mark"].to_numpy(), np.nan)
        prm.append({"day": d, "model": "svi", "rmse_is": float(np.sqrt(np.nanmean(rs ** 2))) if np.isfinite(rs).any() else float("nan"),
                    "fail": not np.isfinite(rs).any(), "at_bound": False, "n_smiles": len(s_d), "n_rows": g.height})
        ivh, ivb = model_iv_param(fits["heston"], g), model_iv_param(fits["bates"], g)
        isr.append(g.with_columns(pl.Series("iv_svi", iv_s), pl.Series("iv_hes", ivh), pl.Series("iv_bat", ivb)))
        prev = dict(zip(g["instrument"].to_list(), g["iv_mark"].to_list(), strict=True))
        for hz, tg in (("h1", by8.get(d)), ("d1", by.get(d + timedelta(days=1)))):
            if tg is None or tg.height == 0:
                continue
            oos.append(tg.with_columns(pl.lit(hz).alias("horizon"), pl.lit(d).alias("cal_day"),
                                       pl.Series("iv_svi", model_iv_svi(s_d, tg)), pl.Series("iv_hes", model_iv_param(fits["heston"], tg)),
                                       pl.Series("iv_bat", model_iv_param(fits["bates"], tg)),
                                       pl.Series("iv_prev", [prev.get(i, float("nan")) for i in tg["instrument"].to_list()], dtype=pl.Float64)))
        if len(prm) % 90 == 0:
            print(f"{coin} {d} {time.time() - t0:.0f}s", flush=True)
        d += timedelta(days=1)
    tag = f"{coin}_{start:%Y%m%d}_{end:%Y%m%d}"
    pl.DataFrame(prm, infer_schema_length=None).write_parquet(OUT / f"{tag}_params.parquet")
    if isr:
        pl.concat(isr, how="diagonal_relaxed").write_parquet(OUT / f"{tag}_is.parquet", compression="zstd")
    if oos:
        pl.concat(oos, how="diagonal_relaxed").write_parquet(OUT / f"{tag}_oos.parquet", compression="zstd")
    print("done", tag, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "calib":
        s = date.fromisoformat(a[2]) if len(a) > 2 else None
        e = date.fromisoformat(a[3]) if len(a) > 3 else None
        calib(a[1], s, e)
