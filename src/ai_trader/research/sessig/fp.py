"""SESSIG first-passage origins (frozen at the premise commit): one row per (symbol, 1h bar open) with the stop outcomes of
every registered variant. See stats.py for the definitions.

Columns: symbol, arm, ts, day, seg (IS / HO / None), ses (session at the origin instant), cl (symbol-day cluster), sig;
for each H in HS and k in KS: ok_{H}, y_house_{H}_{k} = (hit_long + hit_short) / 2 under D = k sig sqrt(H);
y_sess_{H}_{k} (origin factor, cross-fitted: D = k sig sqrt(f(ses)) sqrt(H)); y_win_{H}_{k} (window factor, cross-fitted:
D = k sig sqrt(sum_j f(ses_mid_j))); y_mark_{H}_{k} (house D, MARK extremes, entry = LAST open; ok_mark_{H} where all H
mark bars exist); dist_house_{H}_{k}, dist_sess_{H}_{k} (D in log units)."""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C
from . import stats as ST

HS = (4, 24)
KS = (2, 3, 4)
ARMS = ("stock_etf", "commodity")


def seg_of(ts: np.ndarray) -> np.ndarray:
    out = np.full(len(ts), None, dtype=object)
    for s, (lo, hi) in C.SEGMENTS.items():
        out[(ts >= lo) & (ts < hi)] = s
    return out


def symbol_origins(p: pl.DataFrame, fac: dict | None, hs=HS, ks=KS, mark: bool = True) -> pl.DataFrame:
    """p: one symbol's 1h panel (data.panel_1h + arm), sorted by ts. fac: factors_crossfit.json content (None: house only)."""
    p = p.sort("ts")
    ts = p["ts"].to_numpy().astype(np.int64)
    hours = ts // C.H1
    o = p["open"].to_numpy().astype(float)
    hi, lo, cl = (p[c].to_numpy().astype(float) for c in ("high", "low", "close"))
    sig = p["sig"].to_numpy().astype(float)
    arm = p["arm"][0]
    ses = p["ses_open"].to_numpy().astype(str)
    ses_mid = p["ses_mid"].to_numpy().astype(str)
    seg = seg_of(ts)
    out = {"symbol": p["symbol"].to_list(), "arm": [arm] * len(ts), "ts": ts, "day": ts // C.DAY, "seg": seg.astype(str), "ses": ses, "sig": sig}
    has_mark = mark and "m_high" in p.columns
    if has_mark:
        mh = p["m_high"].fill_null(np.nan).to_numpy().astype(float)
        ml = p["m_low"].fill_null(np.nan).to_numpy().astype(float)
    f_or = f_mid = None
    if fac is not None and arm in ARMS:
        f_or = np.full(len(ts), np.nan)
        f_mid = np.full(len(ts), np.nan)
        for s in ("IS", "HO"):
            m = seg == s
            if not m.any():
                continue
            ff = C.crossfit_for(s, fac)[arm]
            f_or[m] = [ff[x] for x in ses[m]]
        # window factor: each bar of the window carries the factor of its own ses_mid, under the ORIGIN's segment's
        # cross-fit table; built per origin segment below
    for H in hs:
        okH = None
        for k in ks:
            D = k * sig * np.sqrt(H)
            v, a, b = ST.first_passage(hours, o, hi, lo, D, H)
            out[f"y_house_{H}_{k}"] = np.where(v, (a.astype(float) + b) / 2, np.nan)
            out[f"dist_house_{H}_{k}"] = np.where(v, D, np.nan)
            okH = v if okH is None else okH
            if f_or is not None:
                Ds = k * sig * np.sqrt(f_or) * np.sqrt(H)
                v2, a2, b2 = ST.first_passage(hours, o, hi, lo, Ds, H)
                out[f"y_sess_{H}_{k}"] = np.where(v2, (a2.astype(float) + b2) / 2, np.nan)
                out[f"dist_sess_{H}_{k}"] = np.where(v2, Ds, np.nan)
                fw = np.full(len(ts), np.nan)
                for s in ("IS", "HO"):
                    m = seg == s
                    if not m.any():
                        continue
                    ff = C.crossfit_for(s, fac)[arm]
                    fb = np.array([ff[x] for x in ses_mid], float)
                    fw[m] = ST.window_factor_sum(hours, fb, H)[m]
                Dw = k * sig * np.sqrt(fw)
                v3, a3, b3 = ST.first_passage(hours, o, hi, lo, Dw, H)
                out[f"y_win_{H}_{k}"] = np.where(v3, (a3.astype(float) + b3) / 2, np.nan)
            if has_mark:
                v4, a4, b4 = ST.first_passage(hours, o, mh, ml, D, H)
                out[f"y_mark_{H}_{k}"] = np.where(v4, (a4.astype(float) + b4) / 2, np.nan)
                if k == ks[0]:
                    out[f"ok_mark_{H}"] = v4
        out[f"ok_{H}"] = okH
        wc = ST.window_close(hours, cl, H)
        out[f"ret_{H}"] = np.log(wc / o)
    df = pl.DataFrame(out)
    return df.with_columns((pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))


def all_origins(panel: pl.DataFrame, fac: dict | None, arms=ARMS, **kw) -> pl.DataFrame:
    parts = []
    for sym in sorted(panel.filter(pl.col("arm").is_in(list(arms)))["symbol"].unique().to_list()):
        g = panel.filter(pl.col("symbol") == sym)
        parts.append(symbol_origins(g, fac, **kw))
    return pl.concat(parts, how="diagonal_relaxed")
