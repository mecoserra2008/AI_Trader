"""CARRY signals: per-symbol settlement series, the tercile gate, the funding forecasts (AR1 / HAR / HARX) and the
predicted-funding gate (definitions: the CARRY block of research/hypotheses.yaml).

Everything is computed at a settlement t from information known at t: rates settled <= t, the 1h bar closing at t (basis),
open-interest snapshots <= t, turnover from UTC days that closed before t. Forecast models are refitted on the 1st of
each month (UTC) on (features_j, a_{j+1}) pairs whose target settled before the refit time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ai_trader.research.carry.data import DAY_MS, H_MS, Panel

HOLD_DAYS = 7.0
TERC_WIN_D, TERC_MIN_D = 180, 90
MIN_TRAIN_D = 180
FEATS = {"AR1": ("a",), "HAR": ("a", "m3", "m21"), "HARX_b": ("a", "m3", "m21", "basis"), "HARX": ("a", "m3", "m21", "basis", "doi")}


@dataclass
class Series:
    """One symbol's settlements: ms, rate, interval hours, annualised rate a and the features known at each settlement."""
    sym: str
    ts: np.ndarray
    rate: np.ndarray
    ivl: np.ndarray
    a: np.ndarray
    feats: dict[str, np.ndarray] = field(default_factory=dict)


def series(P: Panel) -> dict[str, Series]:
    out = {}
    for j, s in enumerate(P.syms):
        if s not in P.fund:
            continue
        ts, r = P.fund[s]
        keep = np.isfinite(r)
        ts, r = ts[keep], r[keep]
        if len(ts) < 2:
            continue
        ivl = np.r_[8.0, np.clip(np.diff(ts) / H_MS, 1.0, 8.0)]
        a = r * 8760.0 / ivl
        S = Series(s, ts, r, ivl, a)
        cs = np.r_[0.0, np.cumsum(a)]
        n = np.arange(1, len(a) + 1)
        S.feats["a"] = a
        S.feats["m3"] = (cs[n] - cs[np.maximum(n - 3, 0)]) / np.minimum(n, 3)
        S.feats["m21"] = (cs[n] - cs[np.maximum(n - 21, 0)]) / np.minimum(n, 21)
        # basis at t: the 1h bar closing at t (row of t - 1h)
        rows = ((ts - P.t0) // H_MS - 1).astype(np.int64)
        okr = (rows >= 0) & (rows < P.T)
        b = np.full(len(ts), np.nan)
        pc, sc = P.perp_c[np.clip(rows, 0, P.T - 1), j], P.spot_c[np.clip(rows, 0, P.T - 1), j]
        fresh = (P.perp_age[np.clip(rows, 0, P.T - 1), j] <= 3) & (P.spot_age[np.clip(rows, 0, P.T - 1), j] <= 3)
        b[okr & fresh] = np.log(pc / sc)[okr & fresh]
        S.feats["basis"] = b
        doi = np.full(len(ts), np.nan)
        if s in P.oi and len(P.oi[s][0]) > 1:
            ot, ov = P.oi[s]
            i1 = np.searchsorted(ot, ts, side="right") - 1
            i0 = np.searchsorted(ot, ts - DAY_MS, side="right") - 1
            ok = (i1 >= 0) & (i0 >= 0) & (i1 > i0)
            v1, v0 = ov[np.clip(i1, 0, None)], ov[np.clip(i0, 0, None)]
            ok &= (v1 > 0) & (v0 > 0)
            doi[ok] = np.log(v1[ok] / v0[ok])
        S.feats["doi"] = doi
        out[s] = S
    return out


def trailing_mean(S: Series, k_h: float) -> np.ndarray:
    """m_k(t): mean of a over the settlements in (t - k, t]."""
    cs = np.r_[0.0, np.cumsum(S.a)]
    i1 = np.arange(1, len(S.ts) + 1)
    i0 = np.searchsorted(S.ts, S.ts - int(k_h * H_MS), side="right")
    return (cs[i1] - cs[i0]) / np.maximum(i1 - i0, 1)


def trailing_quantiles(S: Series, m: np.ndarray, qs: tuple[float, ...] = (2 / 3, 0.5)) -> np.ndarray:
    """(n, len(qs)) quantiles of m over the settlements in (t - 180d, t]; NaN until 90 days of history."""
    out = np.full((len(m), len(qs)), np.nan)
    i0 = np.searchsorted(S.ts, S.ts - TERC_WIN_D * DAY_MS, side="right")
    first = S.ts[0]
    for i in range(len(m)):
        if S.ts[i] - first < TERC_MIN_D * DAY_MS:
            continue
        w = m[i0[i]: i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 20:
            out[i] = np.quantile(w, qs)
    return out


@dataclass
class Gate:
    """Per symbol arrays aligned with Series.ts: entry / exit conditions and the ranking score at each settlement."""
    entry: dict[str, np.ndarray]
    exit: dict[str, np.ndarray]
    score: dict[str, np.ndarray]
    forecast: dict[str, np.ndarray] = field(default_factory=dict)


def tercile_gate(ser: dict[str, Series], k_h: float, exit_rule: str) -> Gate:
    en, ex, sc = {}, {}, {}
    for s, S in ser.items():
        m = trailing_mean(S, k_h)
        q = trailing_quantiles(S, m)
        ok = np.isfinite(q[:, 0])
        en[s] = ok & (m > 0) & (m >= q[:, 0])
        ex[s] = (~ok) | ((m < q[:, 1]) if exit_rule == "median" else (m <= 0))
        sc[s] = m
    return Gate(en, ex, sc)


def month_starts(t_from: int, t_to: int) -> list[int]:
    from datetime import UTC, datetime

    d = datetime.fromtimestamp(t_from / 1000, UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    out = []
    while True:
        y, mo = (d.year + (d.month == 12), 1 if d.month == 12 else d.month + 1)
        d = d.replace(year=y, month=mo)
        ms = int(d.timestamp() * 1000)
        if ms > t_to:
            return out
        out.append(ms)


def design(S: Series, names: tuple[str, ...]) -> np.ndarray:
    return np.column_stack([np.ones(len(S.ts)), *[S.feats[n] for n in names]])


def fit_forecasts(ser: dict[str, Series], model: str, t_end: int | None = None, frozen: dict | None = None) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Pooled OLS forecasts f_t of a_{t+1}. Expanding refit monthly; a settlement uses the fit of its month.
    With `frozen` ({'coef': [...], 'names': [...]}) the given coefficients are applied everywhere (forward runner)."""
    names = FEATS[model]
    X = {s: design(S, names) for s, S in ser.items()}
    if frozen is not None:
        b = np.asarray(frozen["coef"], float)
        return {s: X[s] @ b for s in ser}, [{"frozen": True, "coef": b.tolist()}]
    t_first = min(S.ts[0] for S in ser.values())
    t_last = t_end or max(S.ts[-1] for S in ser.values())
    refits = month_starts(t_first, t_last + 31 * DAY_MS)
    # training pairs (features at j, target a[j+1], target time ts[j+1])
    Xs, ys, tt, tf = [], [], [], []
    for s, S in ser.items():
        if len(S.ts) < 2:
            continue
        Xs.append(X[s][:-1])
        ys.append(S.a[1:])
        tt.append(S.ts[1:])
        tf.append(S.ts[:-1])
    Xa, ya, ta = np.vstack(Xs), np.concatenate(ys), np.concatenate(tt)
    ok = np.all(np.isfinite(Xa), axis=1) & np.isfinite(ya)
    Xa, ya, ta = Xa[ok], ya[ok], ta[ok]
    order = np.argsort(ta)
    Xa, ya, ta = Xa[order], ya[order], ta[order]
    fits = []
    coef_at = []  # (refit ms, coef)
    for R in refits:
        n = np.searchsorted(ta, R, side="left")  # targets settled strictly before R
        if n < 50 or ta[0] > R - MIN_TRAIN_D * DAY_MS:
            continue
        b, *_ = np.linalg.lstsq(Xa[:n], ya[:n], rcond=None)
        coef_at.append((R, b))
        fits.append({"refit": int(R), "n": int(n), "coef": b.tolist()})
    out = {}
    Rs = np.array([c[0] for c in coef_at], dtype=np.int64)
    for s, S in ser.items():
        f = np.full(len(S.ts), np.nan)
        if len(Rs):
            k = np.searchsorted(Rs, S.ts, side="right") - 1  # last refit at or before the settlement
            for i in np.where(k >= 0)[0]:
                f[i] = X[s][i] @ coef_at[k[i]][1]
        out[s] = f
    return out, fits


def predicted_gate(ser: dict[str, Series], fc: dict[str, np.ndarray], c_rt: dict[str, np.ndarray], exit_rule: str) -> Gate:
    """ON iff f x 7/365 > c_rt; exit iff f <= 0 ('zero') or f x 7/365 < c_rt / 2 ('half')."""
    en, ex, sc = {}, {}, {}
    for s, S in ser.items():
        f = fc[s]
        hold = f * HOLD_DAYS / 365.0
        c = c_rt[s]
        en[s] = np.isfinite(hold) & np.isfinite(c) & (hold > c)
        ex[s] = (~np.isfinite(hold)) | ((f <= 0) if exit_rule == "zero" else (hold < c / 2))
        sc[s] = f
    return Gate(en, ex, sc, forecast=fc)


def weekly_c1_gate(ser: dict[str, Series]) -> Gate:
    """H-C1's own rule as a gate: decisions only at Monday 00:00 UTC settlements; ON iff the trailing 7-day mean rate > 0."""
    en, ex, sc = {}, {}, {}
    for s, S in ser.items():
        m = trailing_mean(S, 7 * 24)
        mon = ((S.ts // DAY_MS + 3) % 7 == 0) & (S.ts % DAY_MS == 0)  # 1970-01-01 was a Thursday
        en[s] = mon & (m > 0)
        ex[s] = mon & (m <= 0)
        sc[s] = m
    return Gate(en, ex, sc)
