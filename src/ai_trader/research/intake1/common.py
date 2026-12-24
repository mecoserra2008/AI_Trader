"""INTAKE1 shared statistics: segment stats, 3a verdicts, neighbourhood rule, DSR, marginal contribution to Book v1b."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookx.book import _sb_index, nw_t, p_one, sharpe

ROOT = Path(__file__).resolve().parents[4]
CUT = pd.Timestamp("2026-07-01")
# Trial counts disclosed in the registration (prior trend / breakout / intraday-breakout families + this block).
N_PRIOR = 424 + 416 + 63 + 216      # TRENDSR (incl. WS16 111, TRX 78, XTA 209) + XVB 408+8 + MODX S4 63 + BOOKX 216
LAG = {252: 5, 365: 7, 12: 2}


def seg_split(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    s = s.dropna()
    return s[s.index < CUT], s[s.index >= CUT]


def stats(x: pd.Series, ppy: int, active: pd.Series | None = None) -> dict:
    x = x.dropna()
    if len(x) < 5:
        return {"n": int(len(x))}
    t = nw_t(x.to_numpy(), LAG.get(ppy, 5)) if len(x) >= 20 else float("nan")
    out = {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "sharpe": sharpe(x.to_numpy(), ppy),
           "nw_t": t, "p_one": p_one(t, len(x)), "first": str(x.index[0].date()), "last": str(x.index[-1].date())}
    if active is not None:
        out["active_days"] = int(active.reindex(x.index).fillna(0).astype(bool).sum())
    return out


def by_seg(x: pd.Series, ppy: int) -> dict:
    a, b = seg_split(x)
    return {"IS": stats(a, ppy), "HO": stats(b, ppy)}


def verdict_3a(s: dict, *, ho_min: int = 1) -> tuple[str, str]:
    """Block INTAKE1 rule. IS: supports iff mean > 0 and one-sided p < 0.15 (3a tier); contradicts iff mean < 0 with
    p(neg) < 0.05; else inconclusive. HO: supports iff the IS passed 3a AND HO mean > 0 with one-sided p < 0.05
    (protocol D7a); 'same sign' (3a) iff HO mean > 0; contradicts iff HO mean < 0 with p(neg) < 0.05; else inconclusive."""
    i, h = s.get("IS", {}), s.get("HO", {})
    def cls(d, thr):
        if d.get("n", 0) < 20 or not np.isfinite(d.get("nw_t", np.nan)):
            return "inconclusive"
        if d["mean"] > 0 and d["p_one"] < thr:
            return "supports"
        if d["mean"] < 0 and (1 - d["p_one"]) < 0.05:
            return "contradicts"
        return "inconclusive"
    vi = cls(i, 0.15)
    if h.get("n", 0) < ho_min or "mean" not in h:
        return vi, "inconclusive"
    vh = cls(h, 0.05)
    if vh == "supports" and vi != "supports":      # guard (fixed 2026-12-24): HO 'supports' requires the IS to pass
        vh = "inconclusive"
    return vi, vh


def tier3a(s: dict) -> bool:
    i, h = s.get("IS", {}), s.get("HO", {})
    ok_is = i.get("n", 0) >= 20 and i.get("mean", -1) > 0 and i.get("p_one", 1) < 0.15
    ok_ho = ("mean" not in h) or h.get("n", 0) == 0 or h["mean"] > 0
    return bool(ok_is and ok_ho)


def neighbourhood(cells: dict[str, pd.Series], ppy: int, frac: float = 0.75) -> dict:
    """Pass iff >= frac of the declared cells have a positive IS mean AND the cell-average stream has IS one-sided
    p < 0.15 (no magic combination)."""
    m = {k: float(seg_split(v)[0].mean()) for k, v in cells.items()}
    df = pd.concat(cells, axis=1)
    # a cell with no exit / trade on a day of the union index is flat (0), within its own first..last date
    for c in df.columns:
        f, l = df[c].first_valid_index(), df[c].last_valid_index()
        df.loc[f:l, c] = df.loc[f:l, c].fillna(0.0)
    avg = df.mean(axis=1)
    sa = by_seg(avg, ppy)
    pos = sum(1 for v in m.values() if v > 0)
    return {"cells": len(m), "positive": pos, "share_pos": pos / max(1, len(m)), "cell_means": m, "avg": sa,
            "pass": bool(pos / max(1, len(m)) >= frac and sa["IS"].get("mean", -1) > 0 and sa["IS"].get("p_one", 1) < 0.15)}


def dsr(x: pd.Series, n_trials: int, ppy: int, var_sr: float | None = None) -> dict:
    """Deflated Sharpe (Bailey-Lopez de Prado) of per-period returns x with n_trials; var_sr of per-period SR across trials
    defaults to 1 / T (conservative-neutral)."""
    import scipy.stats as st
    x = x.dropna().to_numpy()
    T = len(x)
    if T < 30 or x.std() == 0:
        return {"dsr": float("nan")}
    sr = x.mean() / x.std(ddof=1)
    g3 = float(st.skew(x))
    g4 = float(st.kurtosis(x, fisher=False))
    v = var_sr if var_sr is not None else 1.0 / T
    em = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - em) * st.norm.ppf(1 - 1 / n_trials) + em * st.norm.ppf(1 - 1 / (n_trials * math.e)))
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return {"dsr": float(st.norm.cdf(z)), "sr_ann": float(sr * math.sqrt(ppy)), "sr0_ann": float(sr0 * math.sqrt(ppy)),
            "n_trials": int(n_trials), "T": int(T)}


# ====================================================================== Book v1b marginal contribution
def book_v1b() -> pd.DataFrame:
    b = pd.read_parquet(ROOT / "data" / "research" / "bookv1" / "book_daily_v1b.parquet")
    b.index = pd.to_datetime(b.index)
    return b


def to_calendar(x: pd.Series) -> pd.Series:
    x = x.copy()
    x.index = pd.to_datetime(x.index)
    x = x.groupby(x.index.normalize()).sum()
    full = pd.date_range(x.index.min(), x.index.max(), freq="D")
    return x.reindex(full).fillna(0.0)


def marginal(cand: pd.Series, name: str, reps: int = 2000, seed: int = 20261224) -> dict:
    """Declared method: the candidate's calendar-daily stream is scaled ex ante to the book's 10 % annual target by its
    trailing 120-day sd (lagged one day; >= 60 obs), then added to Book v1b at weight 1 / sqrt(3) (one equal-risk cluster
    of the three). Reported over the candidate's dates (from its first scaled day): correlations with the book and the
    sleeves, Sharpe of B and B', paired stationary-bootstrap p of the Sharpe gain, max DD; and the walk-forward-gated
    version (candidate on only while its expanding past-data one-sided NW p < 0.15, re-checked at each month start)."""
    b = book_v1b()
    c = to_calendar(cand)
    sd = c.rolling(120, min_periods=60).std().shift(1)
    cz = (c * (0.10 / math.sqrt(365)) / sd).replace([np.inf, -np.inf], np.nan)
    # disclosed deviation (post hoc, information): for intermittent streams the trailing sd collapses in flat spells and
    # the ex-ante scale explodes at re-entry; 'floored' uses sd >= the expanding median of past trailing sds (ex ante)
    sd_f = np.maximum(sd, sd.expanding(min_periods=60).median().shift(1))
    czf = (c * (0.10 / math.sqrt(365)) / sd_f).replace([np.inf, -np.inf], np.nan)
    df = pd.concat({"book": b["book"], "cz": cz, "czf": czf, "craw": c, "CRYPTO": b["contrib_CRYPTO"], "FUT": b["contrib_FUT"],
                    "CARRY": b["contrib_CARRY"]}, axis=1).dropna(subset=["book", "cz"])
    if len(df) < 120:
        return {"name": name, "days": int(len(df))}
    lam = 1 / math.sqrt(3)
    df["B1"] = df["book"] + lam * df["cz"]
    # walk-forward gate on the raw candidate (past data only)
    gate = pd.Series(0.0, index=df.index)
    months = df.index.to_period("M")
    for m in months.unique():
        first = df.index[months == m][0]
        past = c[c.index < first]
        past = past[past.index >= c.index[0]]
        if len(past) >= 120:
            t = nw_t(past.to_numpy(), 7)
            if np.isfinite(t) and past.mean() > 0 and p_one(t, len(past)) < 0.15:
                gate[months == m] = 1.0
    df["Bg"] = df["book"] + lam * df["cz"] * gate
    def mdd(r):
        eq = (1 + r).cumprod()
        return float((eq / eq.cummax() - 1).min())
    x = df[["B1", "book"]].to_numpy()
    rng = np.random.default_rng(seed)
    obs = sharpe(x[:, 0]) - sharpe(x[:, 1])
    d = np.empty(reps)
    for r in range(reps):
        ix = _sb_index(len(x), 20.0, rng)
        d[r] = sharpe(x[ix, 0]) - sharpe(x[ix, 1])
    df["B1f"] = df["book"] + lam * df["czf"].fillna(0.0)
    xf = df[["B1f", "book"]].to_numpy()
    rngf = np.random.default_rng(seed + 1)
    obsf = sharpe(xf[:, 0]) - sharpe(xf[:, 1])
    dfb = np.array([sharpe(xf[ix, 0]) - sharpe(xf[ix, 1]) for ix in (_sb_index(len(xf), 20.0, rngf) for _ in range(reps))])
    out = {"name": name, "days": int(len(df)),
           "floored": {"sharpe_B1": sharpe(df["B1f"].to_numpy()), "dSharpe": obsf, "p_gain_le0": float((dfb <= 0).mean()),
                       "maxdd_B1": mdd(df["B1f"]), "corr_book": float(df["czf"].corr(df["book"])),
                       "IS_dSharpe": sharpe(df.loc[df.index < CUT, "B1f"].to_numpy()) - sharpe(df.loc[df.index < CUT, "book"].to_numpy()),
                       "HO_dSharpe": (sharpe(df.loc[df.index >= CUT, "B1f"].to_numpy()) - sharpe(df.loc[df.index >= CUT, "book"].to_numpy()))
                       if (df.index >= CUT).sum() > 30 else None}, "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
           "corr_book": float(df["cz"].corr(df["book"])), "corr_crypto": float(df["cz"].corr(df["CRYPTO"])),
           "corr_fut": float(df["cz"].corr(df["FUT"])), "corr_carry": float(df["cz"].corr(df["CARRY"])),
           "sharpe_book": sharpe(df["book"].to_numpy()), "sharpe_B1": sharpe(df["B1"].to_numpy()), "dSharpe": obs,
           "p_gain_le0": float((d <= 0).mean()), "maxdd_book": mdd(df["book"]), "maxdd_B1": mdd(df["B1"]),
           "sharpe_gated": sharpe(df["Bg"].to_numpy()), "gate_on_share": float(gate.mean()),
           "dSharpe_gated": sharpe(df["Bg"].to_numpy()) - sharpe(df["book"].to_numpy())}
    a, h = df[df.index < CUT], df[df.index >= CUT]
    for lab, seg in (("IS", a), ("HO", h)):
        if len(seg) > 30:
            out[f"{lab}_dSharpe"] = sharpe(seg["B1"].to_numpy()) - sharpe(seg["book"].to_numpy())
    return out
