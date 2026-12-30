"""Day-bootstrap SPRT sequences with a running per-trade scale (D-SPRT-STUD, D-SPRT-ROLLC; premise RB-1).

The draw loop is killfut.sprt.sequences' (itself deskfix9.kill.simulate's): DaySampler.day_draws, short draws redrawn,
killmon.cohort.Draw and seq_path, horizon = the day end after the entry of the 1,000th trade. So with the same seeds every path's
max(-S) equals KILLMON's seq_summary.npz (pooled) and KILLFUT's era paths (D-SPRT-XREG), which the premise checks.

Per path, on top of S(d) = M(d) + 0.05 N(d) (D-KILL-SEQ; M = marked sum of the entered trades, N = their count):
  scale  re-estimated at every 7th synthetic day end u from the path's CLOSED trades (exit <= u): s_u = sd (ddof 1) of their
         net R and deff_u = max(1, sum_g (sum_i in g (R - Rbar))^2 / sum_i (R - Rbar)^2) over entry-day clusters g; 'exp' uses
         every closed trade, 'trail' those closed in the last 365 days; a scale needs >= 50 trades (no kill before).
  Z(d) = S(d) / (s_u sqrt(N(d) deff_u))       studentized statistic (primary; u = the last update <= d)
  Y(d) = S(d) / (s_u sqrt(deff_u))            scaled-SPRT arm (the SPRT shape in per-trade sd units)
Stored per path: max(-S), the horizon, and min Z / min Y up to day 181, 365, 730, 1095 and the horizon for each scale.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C

CHECK_DAYS = (181, 365, 730, 1095)
UPDATE_EVERY = 7
MIN_SCALE_N = 50
TRAIL_DAYS = 365
K_TRADES = 1000


def entered_counts(D, d_h: int) -> np.ndarray:
    T_end = d_h * C.DAY_MS
    keep = D.ent < T_end
    e_d = D.ent[keep] // C.DAY_MS + 1
    N = np.zeros(d_h)
    np.add.at(N, np.clip(e_d - 1, 0, d_h - 1), 1.0)
    return np.cumsum(N)


def _scale(r: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    n = len(r)
    if n < MIN_SCALE_N:
        return float("nan"), float("nan")
    e = r - r.mean()
    den = float(np.sum(e * e))
    s = math.sqrt(den / (n - 1))
    if den <= 0:
        return float("nan"), float("nan")
    gs = np.bincount(g, weights=e)
    return s, max(1.0, float(np.sum(gs * gs) / den))


def path_stats(D, d_h: int) -> dict:
    from ai_trader.research.killmon import cohort as KC

    S = KC.seq_path(D, d_h).astype(np.float64)
    N = entered_counts(D, d_h)
    out = {"max_negS": float(np.max(-S.astype(np.float32))), "d_h": d_h}
    g_all = D.syn_day
    upd = np.arange(UPDATE_EVERY, d_h + UPDATE_EVERY, UPDATE_EVERY)
    upd[-1] = min(upd[-1], d_h)
    for var in ("exp", "trail"):
        s_d = np.full(d_h, np.nan)
        f_d = np.full(d_h, np.nan)
        for j, u in enumerate(upd):
            t = u * C.DAY_MS
            closed = D.ext <= t
            if var == "trail":
                closed &= D.ext > t - TRAIL_DAYS * C.DAY_MS
            idx = np.flatnonzero(closed)
            s, f = _scale(D.r[idx], C.cluster_ids(g_all[idx])) if len(idx) >= MIN_SCALE_N else (float("nan"), float("nan"))
            a = u - 1                                   # day end u (1-based) -> index u - 1; in force from u to the next update - 1
            b = (upd[j + 1] - 1) if j + 1 < len(upd) else d_h
            s_d[a:b] = s
            f_d[a:b] = f
        ok = np.isfinite(s_d) & (N > 0)
        Z = np.full(d_h, np.inf)
        Y = np.full(d_h, np.inf)
        Z[ok] = S[ok] / (s_d[ok] * np.sqrt(N[ok] * f_d[ok]))
        Y[ok] = S[ok] / (s_d[ok] * np.sqrt(f_d[ok]))
        for nm, v in (("Z", Z), ("Y", Y)):
            rm = np.minimum.accumulate(v)
            out[f"{nm}_{var}"] = [float(rm[min(c, d_h) - 1]) for c in CHECK_DAYS] + [float(rm[-1])]
        fin = s_d[np.isfinite(s_d)]
        out[f"s_end_{var}"] = float(fin[-1]) if len(fin) else None
        fd = f_d[np.isfinite(f_d)]
        out[f"deff_end_{var}"] = float(fd[-1]) if len(fd) else None
    out["N_end"] = float(N[-1])
    return out


def sequences_ext(S, offs, vals, m, n_seq: int, seed_pair, k: int = K_TRADES) -> tuple[list[dict], int]:
    """killfut.sprt.sequences' draw loop (identical RNG use) returning path_stats per accepted path."""
    from ai_trader.research.killmon import cohort as KC

    n_days = int(math.ceil(1.6 * k / S.rate)) + 30
    rng = np.random.default_rng(seed_pair)
    rows, short = [], 0
    while len(rows) < n_seq:
        need = n_seq - len(rows)
        draws = S.day_draws(n_days, need, rng)
        for days in draws:
            if S.sequence(days, m, k) is None:
                short += 1
                continue
            D = KC.Draw(S, days, m, offs, vals)
            eo = D.entry_order
            t_h = int(D.ent[eo[min(k - 1, D.n - 1)]])
            d_h = int(t_h // C.DAY_MS) + 1
            rows.append(path_stats(D, d_h))
    return rows, short


def pack(rows: list[dict]) -> dict[str, np.ndarray]:
    """Arrays: max_negS (n,), d_h (n,), and per statistic (n, 5) running minima at CHECK_DAYS + horizon."""
    out = {"max_negS": np.array([r["max_negS"] for r in rows], np.float64), "d_h": np.array([r["d_h"] for r in rows], np.int64),
           "N_end": np.array([r["N_end"] for r in rows])}
    for key in ("Z_exp", "Y_exp", "Z_trail", "Y_trail"):
        out[key] = np.array([r[key] for r in rows], np.float64)
    for key in ("s_end_exp", "deff_end_exp", "s_end_trail", "deff_end_trail"):
        out[key] = np.array([np.nan if r[key] is None else r[key] for r in rows], np.float64)
    return out


def calib(minv: np.ndarray, alpha: float = 0.10) -> float:
    """Boundary b > 0 with P(min stat <= -b) = alpha over the paths (finite minima only count as possible kills)."""
    return float(-np.quantile(minv, alpha))


def p_kill(minv: np.ndarray, b: float) -> float:
    return float(np.mean(minv <= -b))


# ------------------------------------------------------------------------------------------------ samplers
def window_sampler(trades: list[dict], offs: np.ndarray, vals: np.ndarray, lo_ms: int, hi_ms: int, exit_before_ms: int | None = None):
    """deskfix9 DaySampler on the trades entered in [lo, hi) (and closed before exit_before_ms if given), with KILLMON's
    marks sliced in the same order (killfut.sprt.era_sampler plus the as-of exit filter)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K

    keep = [i for i, t in enumerate(trades) if lo_ms <= t["entry_ms"] < hi_ms and (exit_before_ms is None or t["exit_ms"] < exit_before_ms)]
    if len(keep) < 20:
        return None, None, None, []
    sub = [trades[i] for i in keep]
    lens = np.array([offs[i + 1] - offs[i] for i in keep], np.int64)
    o2 = np.r_[0, np.cumsum(lens)]
    v2 = np.concatenate([vals[offs[i]:offs[i + 1]] for i in keep])
    return K.DaySampler(sub, TS.MIN_BLOCK_DAYS), o2, v2, sub


def sleeve_inputs(sleeve: str):
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K
    from ai_trader.research.killmon import cohort as KC

    d = KC.er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    trades = K.sleeve_trades(d, sleeve, fs)
    offs, vals = KC.load_marks(sleeve)
    if len(offs) - 1 != len(trades):
        raise RuntimeError("marks do not match the sleeve's trades")
    return trades, offs, vals
