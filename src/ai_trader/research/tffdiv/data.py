"""TFFDIV data (frozen at the premise commit). Read-only.

TFF. tffnq.data.tff_weekly(code) (frozen): one row per report week (largest-OI row per report date, cotx_data.weekly_keep),
release = cotx_data.release_date (Friday 15:30 ET, one business day later in holiday weeks), released by 2026-12-22, shutdown
reports out. W = asset managers' net long / OI; L = leveraged funds' net SHORT / OI, so leveraged funds' net long share = -L.
The Nasdaq mini code 209742 carries both market names (to 2022-02-01 / from 2022-02-08): one series, joined by code.

SIGNAL. zA = z156(W), zF = z156(-L) over usable reports (rolling mean / sd of the last 156 including the current, >= 52);
s = zA - zF. Position at report k: +1 if s_k >= the 90th percentile of the last 156 finite s values (including s_k, >= 52),
-1 if s_k <= the 10th percentile, else 0.

DAILY. btcnq2.data.closes(NQ_F) (frozen; ES_F arm): log returns on consecutive rows before 2026-12-22; a return spanning more
than 5 calendar days is NaN (gap); the expiry-row and next-row returns (btcnq2.data.expiry_rows: third Fridays of Mar / Jun /
Sep / Dec, the yfinance roll gaps) are set to 0 inside a hold (the roll gap is not a return) and skipped by the EWMA sigma.
sigma_e = EWMA (lambda 0.97) daily sd through the entry close (>= 60 finite returns).

TRADES. Entry = the close of the first NQ_F row dated after the release date (COTX's first close after release). Exit = entry
row + h rows (h = 20 for 4 weeks; 10 / 40 arms). y = sum of the h daily returns / (sigma_e sqrt(h)); a hold with a gap return
is dropped. Cost (vol units) = [2 sides x (1 tick + USD 2.50) + (h / 63) rolls x (2 ticks + 2 x USD 2.50)] /
(entry price x multiplier) / (sigma_e sqrt(h)). Net = pos x y - cost for pos != 0.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import common as C


# ============================================================================ TFF
def tff_weekly(code: str = C.CODE_NQ, include_shutdown: bool = False) -> pd.DataFrame:
    from ai_trader.research.tffnq import data as ND

    t = ND.tff_weekly(code, include_shutdown=include_shutdown).sort_values("report").reset_index(drop=True)
    t["F"] = -t["L"]
    return t


def zroll(x: np.ndarray, n: int = C.Z_WIN, nmin: int = C.Z_MIN) -> np.ndarray:
    s = pd.Series(np.asarray(x, float))
    mu, sd = s.rolling(n, min_periods=nmin).mean(), s.rolling(n, min_periods=nmin).std()
    return ((s - mu) / sd).to_numpy()


def zroll_reset(x: np.ndarray, reset_idx: list[int], n: int = C.Z_WIN, nmin: int = C.Z_MIN) -> np.ndarray:
    """zroll restarted at each index in reset_idx (the window never reaches back across a reset)."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    cuts = [0, *sorted(i for i in reset_idx if 0 < i < len(x)), len(x)]
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        out[a:b] = zroll(x[a:b], n, nmin)
    return out


def decile_pos(s: np.ndarray, n: int = C.DEC_WIN, nmin: int = C.DEC_MIN, q: float = C.DEC_Q) -> np.ndarray:
    """+1 / -1 / 0 per report from s's trailing window (including the current value)."""
    s = np.asarray(s, float)
    out = np.zeros(len(s))
    for k in range(len(s)):
        if not np.isfinite(s[k]):
            continue
        w = s[max(0, k - n + 1): k + 1]
        w = w[np.isfinite(w)]
        if len(w) < nmin:
            continue
        lo, hi = np.quantile(w, [q, 1 - q])
        out[k] = 1.0 if s[k] >= hi else (-1.0 if s[k] <= lo else 0.0)
    return out


def signal(W: np.ndarray, F: np.ndarray, mode: str = "amlf", reset_idx: list[int] | None = None) -> dict:
    """mode amlf: s = z(W) - z(F) (primary); lf: s = -z(F) (leveraged funds alone, against them)."""
    zf = zroll_reset(F, reset_idx) if reset_idx else zroll(F)
    za = zroll_reset(W, reset_idx) if reset_idx else zroll(W)
    s = za - zf if mode == "amlf" else -zf
    return {"zA": za, "zF": zf, "s": s, "pos": decile_pos(s)}


# ============================================================================ daily
def daily(fut: str = C.NQF, end: str = C.LAST_DAY) -> dict:
    from ai_trader.research.btcnq2 import data as BD

    if fut in C.EXCLUDED:
        raise ValueError("excluded symbol")
    cl = BD.closes(fut)
    ds = sorted(d for d in cl if d < end)
    px = np.array([cl[d] for d in ds], float)
    r = np.r_[np.nan, np.diff(np.log(px))]
    od = np.array([date.fromisoformat(d).toordinal() for d in ds])
    gap = np.r_[0, np.diff(od)] > 5
    roll = np.zeros(len(ds), bool)
    for k in BD.expiry_rows(fut, ds):
        roll[k] = True
        if k + 1 < len(ds):
            roll[k + 1] = True
    r[gap] = np.nan
    sig = ewma_sigma(np.where(roll, np.nan, r))
    return {"ds": np.array(ds), "px": px, "r": r, "gap": gap, "roll": roll, "sig": sig, "fut": fut,
            "qa": {"rows": len(ds), "first": ds[0], "last": ds[-1], "gap_gt5": int(gap.sum()), "roll_rows": int(roll.sum())}}


def ewma_sigma(r: np.ndarray, lam: float = C.EWMA_LAM, nmin: int = C.EWMA_MIN) -> np.ndarray:
    """EWMA sd through each row (finite returns only update it; NaN until nmin finite returns were seen)."""
    out = np.full(len(r), np.nan)
    v, cnt, seed = None, 0, []
    for i, x in enumerate(r):
        if np.isfinite(x):
            cnt += 1
            if v is None:
                seed.append(x * x)
                if len(seed) >= 20:
                    v = float(np.mean(seed))
            else:
                v = lam * v + (1 - lam) * x * x
        if v is not None and cnt >= nmin:
            out[i] = np.sqrt(v)
    return out


def cost_vol(fut: str, price: float, h_rows: int, sig: float) -> float:
    side = C.TICK_USD[fut] + C.COMM_USD
    rolls = h_rows / C.ROLL_EVERY * (2 * C.TICK_USD[fut] + 2 * C.COMM_USD)
    frac = (2 * side + rolls) / (price * C.MULT[fut])
    return float(frac / (sig * np.sqrt(h_rows)))


def trades(t: pd.DataFrame, pos: np.ndarray, Dd: dict, h_weeks: int = C.H_WEEKS) -> pd.DataFrame:
    """One row per usable report with a complete hold: entry / exit dates, y (vol-standardised gross forward return, long),
    cost (vol units), pos, net (= pos x y - cost if pos != 0 else 0), seg."""
    h = C.H_ROWS[h_weeks]
    ds, r, px, sig, roll = Dd["ds"], Dd["r"], Dd["px"], Dd["sig"], Dd["roll"]
    rz = np.where(roll, 0.0, r)
    rows = []
    for k in range(len(t)):
        rel = t.release[k].isoformat()
        e = int(np.searchsorted(ds, rel, side="right"))
        if e + h >= len(ds) or not np.isfinite(sig[e]):
            continue
        seg_r = rz[e + 1: e + 1 + h]
        if len(seg_r) < h or not np.all(np.isfinite(seg_r)):
            continue
        y = float(np.sum(seg_r) / (sig[e] * np.sqrt(h)))
        c = cost_vol(Dd["fut"], float(px[e]), h, float(sig[e]))
        p = float(pos[k])
        seg = C.period_of(str(ds[e]), str(ds[e + h]))
        rows.append({"k": k, "report": t.report[k], "release": t.release[k], "entry": str(ds[e]), "exit": str(ds[e + h]),
                     "pos": p, "y": y, "cost": c, "net": (p * y - c) if p != 0 else 0.0, "seg": seg})
    return pd.DataFrame(rows)


def panel(code: str = C.CODE_NQ, fut: str = C.NQF, h_weeks: int = C.H_WEEKS, mode: str = "amlf", t: pd.DataFrame | None = None,
          Dd: dict | None = None, pos: np.ndarray | None = None, reset_idx: list[int] | None = None) -> pd.DataFrame:
    t = t if t is not None else tff_weekly(code)
    Dd = Dd if Dd is not None else daily(fut)
    if pos is None:
        pos = signal(t.W.to_numpy(float), t.F.to_numpy(float), mode, reset_idx)["pos"]
    return trades(t, pos, Dd, h_weeks)


def segments(p: pd.DataFrame) -> dict:
    return {"IS": p[p.seg.isin(list(C.PERIODS))].reset_index(drop=True), "HO": p[p.seg == "HO"].reset_index(drop=True)}


# ============================================================================ steps and roll weeks (positioning only)
def step_reports(t: pd.DataFrame, col: str, thr: float = C.STEP_DA) -> list[date]:
    """TFFNQ's rule: reports whose share moved by more than thr against the previous usable report."""
    d = t[col].diff().abs().to_numpy()
    return [t.report[i] for i in range(1, len(t)) if d[i] > thr]


def persistent_steps(t: pd.DataFrame, col: str, thr: float = C.STEP_DA, persist: float = C.STEP_PERSIST,
                     late: float = C.STEP_LATE) -> list[dict]:
    """TFFNQ-rule candidates kept as reporting steps only when the level shift persists: mean(k .. k+7) - mean(k-26 .. k-1)
    exceeds persist with the jump's sign, and mean(k+18 .. k+25) - mean(k-26 .. k-1) still exceeds late (no reversal). The
    26-report base keeps the end of a short spike (a reversal) from reading as a step (premise amendment)."""
    x = t[col].to_numpy(float)
    out = []
    for i in range(1, len(x)):
        dx = x[i] - x[i - 1]
        if abs(dx) <= thr:
            continue
        pre = x[max(0, i - C.STEP_PRE): i]
        post = x[i: i + 8]
        lat = x[i + 18: i + 26]
        sh = float(np.mean(post) - np.mean(pre)) if len(pre) and len(post) else float("nan")
        lt = float(np.mean(lat) - np.mean(pre)) if len(lat) and len(pre) else float("nan")
        keep = bool(np.isfinite(sh) and np.isfinite(lt) and np.sign(sh) == np.sign(dx) and abs(sh) > persist
                    and np.sign(lt) == np.sign(dx) and abs(lt) > late)
        out.append({"report": t.report[i], "d": float(dx), "shift8": sh, "shift_late": lt, "step": keep})
    return out


def roll_week(reports, before_days: int = 14, after_days: int = 7) -> np.ndarray:
    """True for reports dated from 14 days before a quarterly expiry (third Friday) to 7 days after it (the OI roll)."""
    from ai_trader.research.btcnq2.data import _third_fridays

    yrs = sorted({r.year for r in reports})
    ex = [date.fromisoformat(s) for s in _third_fridays(range(yrs[0] - 1, yrs[-1] + 2))]
    return np.array([any(e - timedelta(days=before_days) <= r <= e + timedelta(days=after_days) for e in ex) for r in reports])
