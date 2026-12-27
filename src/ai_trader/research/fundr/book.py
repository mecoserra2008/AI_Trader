"""FUNDR pure functions: the spec A walk with an entry block mask (delay semantics), the daily R book with funding, entry
multipliers and a one-way de-risk overlay, gate construction and trade-level diagnostics. No IO.

Walk: `walk_gated` is trend_sleeves.walk (history mode: no peg) with one change: at a close t where the walk would enter on
`side`, the entry is skipped when block[side][t] is True; the walk stays flat and armed and decides again at the next close
(the desk's candidate semantics: a guard-skipped candidate is re-proposed at every later close while the signal qualifies).
With no block it reproduces trend_sleeves.walk exactly (unit test).

Book (volmon.sizing.trade_book conventions plus funding):
  den      = |entry - stop| + entry (c_in + c_out)
  bar b    = side (p_b - p_{b-1}) / den x m_held        (4h closes; the exit bar at the exit price)
  entry    = - c_in entry m_entry / den;  exit = - c_out exit m_held / den
  resize   = - |dm| p_j c_rs / den at the decision close j (one-way overlay cut)
  funding  = - side x rate_k x entry x m_held / den for every settlement k with event_ts in (entry_ms, exit_ms]
             (stress.funding_paid convention: share of the entry notional), booked on the settlement's book day
A trade with m_entry = 0 contributes nothing (drop semantics).
"""

from __future__ import annotations

import math

import numpy as np

DAY = 86_400_000


def walk_gated(close_ms: np.ndarray, close: np.ndarray, s: np.ndarray, sigma: np.ndarray, path: dict[str, np.ndarray],
               block_long: np.ndarray | None = None, block_short: np.ndarray | None = None, *, theta: float = 0.30,
               stop_k: float = 4.0, exit_thr: float = 0.0) -> dict:
    ts, o, h, lo = (np.asarray(path[k]) for k in ("ts", "o", "h", "l"))
    n = len(close_ms)
    a = np.r_[np.searchsorted(ts, close_ms, side="left"), len(ts)]
    s = np.nan_to_num(np.asarray(s, dtype=float))
    bl = np.zeros(n, bool) if block_long is None else np.asarray(block_long, bool)
    bs = np.zeros(n, bool) if block_short is None else np.asarray(block_short, bool)
    trades: list[dict] = []
    skipped: list[dict] = []
    pos, entry, stop, ets, ebar, s_e, ei = 0, 0.0, 0.0, 0, 0, 0.0, 0
    armed, stopped_side = True, 0

    def rec(x: float, xms: int, why: str, gap: bool = False) -> None:
        trades.append({"side": pos, "entry_ms": ets, "exit_ms": xms, "entry": entry, "stop": stop, "exit": x, "why": why, "gap": gap,
                       "s_entry": s_e, "i_entry": ei})

    for t in range(n):
        st = s[t]
        if pos != 0 and st * pos <= exit_thr:
            rec(float(close[t]), int(close_ms[t]), "signal")
            pos = 0
        if not armed and st * stopped_side <= 0:
            armed = True
        if pos == 0 and armed and abs(st) >= theta and np.isfinite(sigma[t]) and sigma[t] > 0:
            side, px = (1 if st > 0 else -1), float(close[t])
            if (side > 0 and bl[t]) or (side < 0 and bs[t]):
                skipped.append({"close_ms": int(close_ms[t]), "side": side, "i": t})
            else:
                pos, entry, ets, ebar, s_e, ei = side, px, int(close_ms[t]), int(a[t]), float(abs(st)), t
                stop = px * math.exp(-pos * stop_k * float(sigma[t]))
        if pos != 0:
            for i in range(max(int(a[t]), ebar), int(a[t + 1])):
                if (pos > 0 and lo[i] <= stop) or (pos < 0 and h[i] >= stop):
                    gap = (pos > 0 and o[i] < stop) or (pos < 0 and o[i] > stop)
                    rec(float(o[i]) if gap else float(stop), int(ts[i] + 3_600_000), "stop", gap)
                    armed, stopped_side, pos = False, pos, 0
                    break
    open_ = None
    if pos != 0:
        open_ = {"side": pos, "entry_ms": ets, "entry": entry, "stop": stop, "s_entry": s_e, "i_entry": ei}
    return {"trades": trades, "open": open_, "skipped": skipped}


def trade_book(trades: list[dict], open_tr: dict | None, cms: np.ndarray, cl: np.ndarray, c_in: float, c_out: float, c_rs: float,
               f_ev: np.ndarray, f_rate: np.ndarray, m_entry: np.ndarray | None = None, cut_mask: tuple[np.ndarray, np.ndarray] | None = None,
               m_cut: float = 0.5, funding: bool = True) -> tuple[dict[str, dict[int, float]], list[dict]]:
    """Daily {book_day: value} for 'pnl' (net R incl. funding and resize costs), 'fund' (funding R, negative = paid),
    'rs_cost', 'turn', and per-trade rows (net R at the realised multipliers, funding R, cut flag, m at entry).
    m_entry: per trade (same order as trades + open). cut_mask: (against_long, against_short) bool arrays over closes;
    the overlay cuts m to min(m, m_cut) at the first close j > entry with against[side][j] (one-way, never restored)."""
    bday = ((cms - 1) // DAY).astype(np.int64)
    daily: dict[str, dict[int, float]] = {"pnl": {}, "fund": {}, "rs_cost": {}, "turn": {}}
    rows: list[dict] = []

    def add(key: str, d: int, v: float) -> None:
        daily[key][d] = daily[key].get(d, 0.0) + v

    n = len(cms)
    items = [(t, True) for t in trades] + ([(dict(open_tr, exit_ms=int(cms[-1]), exit=float(cl[-1])), False)] if open_tr else [])
    cf = np.r_[0.0, np.cumsum(f_rate)] if len(f_rate) else np.zeros(1)
    for k, (tr, closed) in enumerate(items):
        m0 = 1.0 if m_entry is None else float(m_entry[k])
        den = abs(tr["entry"] - tr["stop"]) + tr["entry"] * (c_in + c_out)
        side, e, x = tr["side"], tr["entry"], tr["exit"]
        i0 = int(np.searchsorted(cms, tr["entry_ms"]))
        i1 = int(np.searchsorted(cms, tr["exit_ms"], side="left"))
        row = {"side": side, "entry_ms": int(tr["entry_ms"]), "exit_ms": int(tr["exit_ms"]), "closed": closed, "m0": m0, "cut": False,
               "r": 0.0, "fund_r": 0.0, "i_entry": i0}
        if m0 <= 0:
            rows.append(row)
            continue
        m = m0
        v = -c_in * e * m / den
        add("pnl", int(bday[i0]), v)
        row["r"] += v
        prev = e
        last = min(i1, n - 1)
        for b in range(i0 + 1, last + 1):
            j = b - 1
            if cut_mask is not None and j > i0 and m > m_cut:
                ag = cut_mask[0] if side > 0 else cut_mask[1]
                if ag[j]:
                    t_ = (m - m_cut) * cl[j] / den
                    add("turn", int(bday[j]), t_)
                    add("rs_cost", int(bday[j]), t_ * c_rs)
                    add("pnl", int(bday[j]), -t_ * c_rs)
                    row["r"] -= t_ * c_rs
                    m = m_cut
                    row["cut"] = True
            px = x if (b == i1 and closed) else cl[b]
            v = side * (px - prev) / den * m
            add("pnl", int(bday[b]), v)
            row["r"] += v
            if funding and len(f_ev):
                t_lo = cms[j] if j > i0 else tr["entry_ms"]
                t_hi = tr["exit_ms"] if (b == i1 and closed) else cms[b]
                ka = int(np.searchsorted(f_ev, t_lo, "right"))
                kb = int(np.searchsorted(f_ev, t_hi, "right"))
                for kk in range(ka, kb):
                    fv = -side * f_rate[kk] * e * m / den
                    dd = int((f_ev[kk] - 1) // DAY)
                    add("pnl", dd, fv)
                    add("fund", dd, fv)
                    row["r"] += fv
                    row["fund_r"] += fv
            prev = px
        if closed:
            v = -c_out * x * m / den
            add("pnl", int((tr["exit_ms"] - 1) // DAY), v)
            row["r"] += v
        rows.append(row)
    return daily, rows


def crowd_masks(pct: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """(block_long, block_short): a long pays an extreme funding when pct >= 1 - q; a short when pct <= q. NaN = no block."""
    p = np.asarray(pct, float)
    ok = np.isfinite(p)
    return ok & (p >= 1.0 - q), ok & (p <= q)


def ls_masks(ls_z: np.ndarray, z0: float) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(ls_z, float)
    ok = np.isfinite(z)
    return ok & (z >= z0), ok & (z <= -z0)


def shift_days(cms: np.ndarray, x: np.ndarray, days: int) -> np.ndarray:
    """x as known `days` earlier (value at the close exactly days earlier; NaN if absent)."""
    pos = np.searchsorted(cms, cms - days * DAY)
    ok = (pos < len(cms)) & (cms[np.minimum(pos, len(cms) - 1)] == cms - days * DAY)
    out = np.full(len(cms), np.nan)
    out[ok] = np.asarray(x, float)[pos[ok]]
    return out


def regime_shuffle(cms: np.ndarray, x: np.ndarray, s: np.ndarray, vol: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """P-shuffle: whole UTC days of x (all 6 closes together) are permuted within (sign of the trend signal at the day's
    00:00 close, tercile of the trailing 30-day vol at that close; full-sample cut points, a null construct). Keeps the
    funding-trend-side association and the vol state; breaks the timing of funding extremes within them."""
    day = cms // DAY
    slot = (cms % DAY) // (4 * 3_600_000)
    days = np.unique(day)
    di = np.searchsorted(days, day)
    m0 = (cms % DAY) == 0
    sg = np.zeros(len(days))
    vv = np.full(len(days), np.nan)
    sg[di[m0]] = np.sign(np.asarray(s, float)[m0])
    vv[di[m0]] = np.asarray(vol, float)[m0]
    reg = np.full(len(days), -1)
    ok = np.isfinite(vv)
    if ok.sum() >= 30:
        q1, q2 = np.quantile(vv[ok], [1 / 3, 2 / 3])
        t3 = np.where(vv <= q1, 0, np.where(vv <= q2, 1, 2))
        reg[ok] = (t3[ok] * 3 + (sg[ok] + 1)).astype(int)
    perm = np.arange(len(days))
    for g in np.unique(reg):
        ix = np.flatnonzero(reg == g)
        perm[ix] = ix[rng.permutation(len(ix))]
    grid = np.full((len(days), 6), -1, dtype=np.int64)
    grid[di, slot] = np.arange(len(cms))
    j = grid[perm[di], slot]
    out = np.full(len(cms), np.nan)
    out[j >= 0] = np.asarray(x, float)[j[j >= 0]]
    return out


def winners_check(r_base: np.ndarray, flagged: np.ndarray, top: float = 0.2) -> dict:
    """Top-quintile (by base net R) share among flagged trades vs `top`, one-sided binomial p both ways; R shares."""
    from scipy.stats import binom

    r = np.asarray(r_base, float)
    f = np.asarray(flagged, bool)
    n = len(r)
    if n < 10 or f.sum() == 0:
        return {"n": int(n), "n_flag": int(f.sum())}
    thr = np.quantile(r, 1 - top)
    w = r >= thr
    k, m = int((w & f).sum()), int(f.sum())
    return {"n": int(n), "n_flag": m, "flag_share": m / n, "top_thr_R": float(thr), "n_top_flagged": k, "top_share_in_flagged": k / m,
            "p_enriched": float(binom.sf(k - 1, m, top)), "p_depleted": float(binom.cdf(k, m, top)),
            "mean_R_flagged": float(r[f].mean()), "mean_R_unflagged": float(r[~f].mean()) if (~f).any() else float("nan"),
            "sum_R_flagged": float(r[f].sum()), "sum_R_all": float(r.sum()), "share_of_top_R_flagged": float(r[w & f].sum() / r[w].sum()) if r[w].sum() else float("nan")}
