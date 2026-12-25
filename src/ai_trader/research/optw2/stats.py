"""OPTW2 statistics: weekly segment stats, block verdict rule, placebos, BH, DSR, Book v1b test (block OPTW2 STATISTICS / F)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np

from ai_trader.research.optw1.run import bh, boot_idx  # noqa: F401  (re-exported)
from ai_trader.research.vols_study import deflated_sharpe, nw_mean, p_one  # noqa: F401

CUT = date(2026, 7, 1)
REPS = 2000
SEED = 20261225
N_PRIOR = 455


def seg(d: date) -> str:
    return "IS" if d < CUT else "HO"


def week_of(d: date) -> date:
    return d - timedelta(days=(d.weekday() - 4) % 7)


def seg_stats(x: np.ndarray, weeks: list[date], lag: int, ppy: float = 52.0) -> dict:
    out = {}
    for s in ("IS", "HO"):
        m = np.array([seg(w) == s for w in weeks], bool)
        v = np.asarray(x, float)[m]
        v = v[np.isfinite(v)]
        if len(v) < 5:
            out[s] = {"n": len(v), "mean": float(np.mean(v)) if len(v) else float("nan"), "t": float("nan"), "p": float("nan"),
                      "p_neg": float("nan"), "sharpe": float("nan"), "sr_w": float("nan")}
            continue
        r = nw_mean(v, lag)
        sd = float(np.std(v, ddof=1))
        out[s] = {"n": len(v), "mean": r["mean"], "t": r["t"], "p": p_one(r["t"]), "p_neg": p_one(r["t"], "lt"),
                  "sharpe": float(v.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan"),
                  "sr_w": float(v.mean() / sd) if sd > 0 else float("nan"), "n_nonzero": int(np.sum(v != 0))}
    return out


def verdict(st: dict, placebo_ok: bool | None = None) -> dict:
    """Block rule: supports (IS p < 0.05 and HO one-sided p < 0.05), 3a flag (IS p < 0.15 and HO mean > 0), contradicts (IS
    mean < 0 with p_neg < 0.05 and HO <= 0); conditioned versions need placebo_ok for supports / 3a."""
    i, h = st["IS"], st["HO"]
    ok_p = True if placebo_ok is None else bool(placebo_ok)
    fin = all(np.isfinite([i.get("mean", np.nan), i.get("p", np.nan)]))
    sup = fin and i["mean"] > 0 and i["p"] < 0.05 and np.isfinite(h.get("p", np.nan)) and h["mean"] > 0 and h["p"] < 0.05 and ok_p
    t3a = fin and i["mean"] > 0 and i["p"] < 0.15 and np.isfinite(h.get("mean", np.nan)) and h["mean"] > 0 and ok_p
    con = fin and i["mean"] < 0 and i["p_neg"] < 0.05 and (not np.isfinite(h.get("mean", np.nan)) or h["mean"] <= 0)
    v = "supports" if sup else ("contradicts" if con else "inconclusive")
    return {"verdict": v, "tier_3a": bool(t3a or sup), "placebo_ok": placebo_ok}


def sign_placebo(gross: np.ndarray, cost: np.ndarray, sign: np.ndarray, reps: int = REPS, seed: int = SEED) -> dict:
    """Active units (sign != 0): actual mean of sign x gross - cost vs i.i.d. random signs (costs kept). One-sided p."""
    m = sign != 0
    g, c, s = gross[m], cost[m], sign[m]
    if len(g) < 5:
        return {"p": float("nan"), "n": len(g)}
    act = float(np.mean(s * g - c))
    rng = np.random.default_rng(seed)
    sims = np.array([np.mean(rng.choice([-1.0, 1.0], size=len(g)) * g - c) for _ in range(reps)])
    return {"p": float(np.mean(sims >= act)), "actual": act, "placebo_mean": float(sims.mean()), "n": len(g)}


def shift_placebo(pnl_by_sign: dict[int, np.ndarray], sign: np.ndarray, reps: int = REPS, seed: int = SEED + 1) -> dict:
    """Circularly shift the signal by a random 8 .. N-8 units; pnl_by_sign[s][i] = P&L of unit i traded with sign s (0 -> 0)."""
    n = len(sign)
    if n < 20 or np.sum(sign != 0) < 5:
        return {"p": float("nan")}

    def val(sg):
        out = np.zeros(n)
        for s, arr in pnl_by_sign.items():
            mk = sg == s
            out[mk] = arr[mk]
        return float(np.nanmean(out))

    act = val(sign)
    rng = np.random.default_rng(seed)
    sims = np.array([val(np.roll(sign, int(rng.integers(8, n - 8)))) for _ in range(reps)])
    return {"p": float(np.mean(sims >= act)), "actual": act, "placebo_mean": float(sims.mean())}


def zscore_prev(x: np.ndarray, n: int = 52, need: int = 26) -> np.ndarray:
    z = np.full(len(x), np.nan)
    for i in range(len(x)):
        h = x[max(0, i - n): i]
        h = h[np.isfinite(h)]
        if len(h) >= need and np.isfinite(x[i]):
            sd = h.std(ddof=1)
            if sd > 0:
                z[i] = (x[i] - h.mean()) / sd
    return z


def median_prev(x: np.ndarray, n: int = 52, need: int = 26) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        h = x[max(0, i - n): i]
        h = h[np.isfinite(h)]
        if len(h) >= need:
            out[i] = np.median(h)
    return out


# ====================================================================== book test (block F)
def vol_scale(r: np.ndarray, tgt: float = 0.10 / math.sqrt(365.0)) -> np.ndarray:
    """z_t = r_t x tgt / sigma_hat_t; sigma_hat = trailing 90-day sd lagged 1 day (>= 30 obs, else expanding >= 20), floored at
    0.5 x the expanding median of sigma_hat; 0 before warm-up."""
    n = len(r)
    sh = np.full(n, np.nan)
    for t in range(1, n):
        h = r[max(0, t - 90): t]
        h = h[np.isfinite(h)]
        if len(h) >= 30:
            sh[t] = h.std(ddof=1)
        else:
            e = r[:t]
            e = e[np.isfinite(e)]
            if len(e) >= 20:
                sh[t] = e.std(ddof=1)
    z = np.zeros(n)
    hist = []
    for t in range(n):
        if np.isfinite(sh[t]) and sh[t] > 0:
            hist.append(sh[t])
            s = max(sh[t], 0.5 * float(np.median(hist)))
            z[t] = (r[t] if np.isfinite(r[t]) else 0.0) * tgt / s
    return z


def sharpe_d(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    sd = np.std(x, ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(365.0)) if sd > 0 else float("nan")


def boot_delta(b: np.ndarray, bp: np.ndarray, reps: int = REPS, seed: int = SEED + 2, block: float = 10.0) -> dict:
    ok = np.isfinite(b) & np.isfinite(bp)
    b, bp = b[ok], bp[ok]
    if len(b) < 60:
        return {"delta": float("nan"), "p_le0": float("nan"), "n": len(b)}
    d0 = sharpe_d(bp) - sharpe_d(b)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(reps):
        ix = boot_idx(len(b), rng, block)
        ds.append(sharpe_d(bp[ix]) - sharpe_d(b[ix]))
    ds = np.array(ds)
    return {"delta": d0, "p_le0": float(np.mean(ds <= 0)), "p_ge0": float(np.mean(ds >= 0)), "n": len(b)}


def max_dd(x: np.ndarray) -> float:
    eq = np.cumsum(np.nan_to_num(x))
    return float(np.min(eq - np.maximum.accumulate(np.r_[0.0, eq])[1:])) if len(eq) else float("nan")
