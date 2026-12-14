"""XSEW features: hierarchical EWMA trend states, aggregations, breakout states, benchmark scores, point-in-time
eligibility, interval returns / funding / costs, sampled at the rebalance signal times (block XSEW).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_features build   -> data/research/xsew/arrays/<grid>.{json,bin}

Everything at a signal time t uses bars that closed at or before t (row i = the 1h bar ending at t). Execution is at the
close of row i + 1 (one hour later) unless the grid is a zero-delay sensitivity. The arrays are the input of the Rust replay
(crates/at-xsew) and of the Python reference replay (xsew_book.replay_py); the layout is voltf_rules.write_arrays'.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from ai_trader.research import xsew_data as XD

ARR = XD.OUT / "arrays"
H, DAY = XD.H_MS, XD.DAY_MS
TAUS = {"1h": 1, "4h": 4, "1d": 24}
HL, SLOPE_W, WARM = 12, 6, 36          # half-life in tau-bars, slope window, EWMA warm-up (tau-bars)
SIG_HL = 168                            # sigma_1h EWMA half-life (hours)
AGGS = ("H1", "H2e", "H2h", "H3e", "H3h", "H4", "H0")
BENCH = ("XSMOM7", "XSMOM30", "TSMOM30", "ZOO_EW", "LV30")
BRKS = ("B1_20", "B1_55", "B2_1", "B2_2", "B3_1.5", "B3_2", "B4_1", "B4_1.5", "B5_TTM", "B5_QW")
NONDIR = ("B4_1", "B4_1.5")
MIN_HIST_DAYS = 90
TOP_N_PIT, TOP_N_IX = 15, 40
MIN_TURN = 20e6
TAKER_BPS, MAKER_BPS, PEG_BPS = 5.5, 2.0, 1.3
SLIP = ((100e6, 2.0), (20e6, 6.0), (0.0, 16.0))


# ====================================================================== filters (vectorised / simple loops)
def ewma(x: np.ndarray, hl: float) -> np.ndarray:
    """EWMA y_k = y_{k-1} + a (x_k - y_{k-1}), a = 1 - 0.5^(1/hl), started at the first finite x; NaN before it.
    Interior NaNs are not expected (inputs are forward-filled inside the life)."""
    a = 1.0 - 0.5 ** (1.0 / hl)
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if not ok.any():
        return out
    f = int(np.argmax(ok))
    xs = x[f:].copy()
    xs[~np.isfinite(xs)] = 0.0  # pragma: no cover - guarded by ffill
    y, _ = lfilter([a], [1.0, -(1.0 - a)], xs, zi=[(1.0 - a) * xs[0]])
    out[f:] = y
    return out


def wilder_atr(h: np.ndarray, lo: np.ndarray, c: np.ndarray, n: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """True range and Wilder ATR(n); ATR starts as the mean of the first n TRs."""
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h, pc) - np.fmin(lo, pc)
    tr[0] = h[0] - lo[0]
    atr = np.full(len(c), np.nan)
    ok = np.flatnonzero(np.isfinite(tr))
    if len(ok) < n:
        return tr, atr
    s = ok[0]
    first = s + n - 1
    if not np.isfinite(tr[s:first + 1]).all():
        return tr, atr
    atr[first] = tr[s:first + 1].mean()
    for k in range(first + 1, len(c)):
        t = tr[k] if np.isfinite(tr[k]) else atr[k - 1]
        atr[k] = atr[k - 1] + (t - atr[k - 1]) / n
    return tr, atr


def roll_max_prev(x: np.ndarray, n: int) -> np.ndarray:
    """max of x[k-n .. k-1] (NaN until n prior values exist)."""
    from numpy.lib.stride_tricks import sliding_window_view

    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    w = sliding_window_view(x, n)[:-1]           # window ending at k-1 for k = n..len-1
    with np.errstate(invalid="ignore"):
        out[n:] = np.max(w, axis=1)
    return out


def roll_min_prev(x: np.ndarray, n: int) -> np.ndarray:
    return -roll_max_prev(-x, n)


def donchian_state(c: np.ndarray, h: np.ndarray, lo: np.ndarray, n: int) -> np.ndarray:
    up = c > roll_max_prev(h, n)
    dn = c < roll_min_prev(lo, n)
    ev = np.where(up, 1.0, np.where(dn, -1.0, np.nan))
    st = np.zeros(len(c))
    cur = 0.0
    for k in range(len(c)):
        if np.isfinite(ev[k]):
            cur = ev[k]
        st[k] = cur
    return st


def keltner_state(c: np.ndarray, center: np.ndarray, atr: np.ndarray, k_: float) -> np.ndarray:
    st = np.zeros(len(c))
    cur = 0.0
    for k in range(len(c)):
        if not (np.isfinite(c[k]) and np.isfinite(center[k]) and np.isfinite(atr[k])):
            st[k] = cur
            continue
        if cur > 0 and c[k] < center[k]:
            cur = 0.0
        elif cur < 0 and c[k] > center[k]:
            cur = 0.0
        if cur == 0.0:
            if c[k] > center[k] + k_ * atr[k]:
                cur = 1.0
            elif c[k] < center[k] - k_ * atr[k]:
                cur = -1.0
        st[k] = cur
    return st


def recent_event_state(ev: np.ndarray, w: int) -> np.ndarray:
    """State at k = the sign of the most recent event in k-w+1 .. k, else 0 (ev: +1 / -1 / 0)."""
    st = np.zeros(len(ev))
    last, last_k = 0.0, -10**9
    for k in range(len(ev)):
        if ev[k] != 0:
            last, last_k = ev[k], k
        st[k] = last if k - last_k < w else 0.0
    return st


def range_expansion_state(c: np.ndarray, tr: np.ndarray, atr: np.ndarray, m: float, w: int = 6) -> np.ndarray:
    pc = np.r_[np.nan, c[:-1]]
    pa = np.r_[np.nan, atr[:-1]]
    with np.errstate(invalid="ignore"):
        big = tr > m * pa
        ev = np.where(big & (c > pc), 1.0, np.where(big & (c < pc), -1.0, 0.0))
    return recent_event_state(ev, w)


def _roll_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Rolling mean over x[k-n+1 .. k]; NaN if any value in the window is NaN."""
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    ok = np.isfinite(x)
    cs = np.cumsum(np.r_[0.0, np.where(ok, x, 0.0)])
    cn = np.cumsum(np.r_[0, ok.astype(np.int64)])
    full = (cn[n:] - cn[:-n]) == n
    out[n - 1:] = np.where(full, (cs[n:] - cs[:-n]) / n, np.nan)
    return out


def _roll_sd(x: np.ndarray, n: int) -> np.ndarray:
    m = _roll_mean(x, n)
    m2 = _roll_mean(x * x, n)
    return np.sqrt(np.maximum(m2 - m * m, 0.0) * n / (n - 1))


def squeeze_state(c: np.ndarray, atr: np.ndarray, kind: str, w: int = 6) -> np.ndarray:
    sma = _roll_mean(c, 20)
    sd = _roll_sd(c, 20)
    if kind == "TTM":
        a = 2.0 / 21.0
        ema = np.full(len(c), np.nan)
        e = np.nan
        for k in range(len(c)):
            e = c[k] if not np.isfinite(e) else e + a * (c[k] - e)
            ema[k] = e
        with np.errstate(invalid="ignore"):
            sq = (sma + 2 * sd < ema + 1.5 * atr) & (sma - 2 * sd > ema - 1.5 * atr)
    else:
        width = 4 * sd / sma
        from numpy.lib.stride_tricks import sliding_window_view

        q = np.full(len(c), np.nan)
        if len(c) >= 120:
            win = sliding_window_view(width, 120)
            with np.errstate(invalid="ignore"):
                q[119:] = np.nanquantile(win, 0.2, axis=1) if np.isfinite(win).any() else np.nan
        with np.errstate(invalid="ignore"):
            sq = width <= q
    sq = np.where(np.isfinite(sma), sq, False)
    prev = np.r_[False, sq[:-1]]
    rel = prev & ~sq
    ev = np.where(rel, np.sign(c - sma), 0.0)
    ev = np.where(np.isfinite(ev), ev, 0.0)
    return recent_event_state(ev, w)


# ====================================================================== tau bars
@dataclass
class TauBars:
    c: np.ndarray
    h: np.ndarray
    lo: np.ndarray
    E: np.ndarray
    n_valid: np.ndarray       # count of bars since the first close (for the warm-up)


def tau_bars(Cf: np.ndarray, Hh: np.ndarray, Ll: np.ndarray, k: int, hl: float) -> TauBars:
    n = (len(Cf) // k) * k
    if k == 1:
        c, h, lo = Cf[:n].copy(), np.where(np.isfinite(Hh[:n]), Hh[:n], Cf[:n]), np.where(np.isfinite(Ll[:n]), Ll[:n], Cf[:n])
    else:
        c = Cf[:n].reshape(-1, k)[:, -1].copy()
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                h = np.nanmax(Hh[:n].reshape(-1, k), axis=1)
                lo = np.nanmin(Ll[:n].reshape(-1, k), axis=1)
        h = np.where(np.isfinite(h), h, c)
        lo = np.where(np.isfinite(lo), lo, c)
    E = ewma(np.log(c), hl)
    ok = np.isfinite(c)
    nv = np.cumsum(ok)
    return TauBars(c, h, lo, E, nv)


# ====================================================================== per-panel features at signal rows
@dataclass
class Grid:
    name: str               # e.g. lake_1d
    panel: str
    reb_h: int              # 4 or 24 (hours)
    delay: int              # rows between signal and execution (1 = one hour; 0 = at the signal close)
    hl: float = HL
    slope_w: int = SLOPE_W


def signal_rows(p: XD.Panel, reb_h: int, delay: int) -> np.ndarray:
    """Rows i whose close time is a rebalance time (UTC multiple of reb_h) and whose execution row and next execution row exist."""
    cms = p.close_ms()
    hrs = (cms // H) % 24
    rows = np.flatnonzero(hrs % reb_h == 0)
    step = reb_h  # rows per rebalance on the 1h grid
    rows = rows[rows + delay + step < p.n]
    return rows


def sigma_1h(Cf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lc = np.log(Cf)
    r = np.r_[np.nan, np.diff(lc)]
    r2 = np.where(np.isfinite(r), r * r, np.nan)
    v = ewma(r2, SIG_HL)
    first = np.argmax(np.isfinite(r2)) if np.isfinite(r2).any() else len(r2)
    v[: first + 24] = np.nan
    return np.sqrt(v), r


def daily_from_hourly(Cf: np.ndarray, TO: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily close (Cf at the day's last hour) and daily turnover (nansum, NaN if < 20 bars that day)."""
    nd = len(Cf) // 24
    dc = Cf[: nd * 24].reshape(nd, 24, -1)[:, -1, :]
    cnt = np.isfinite(C[: nd * 24]).reshape(nd, 24, -1).sum(axis=1)
    to = np.nansum(np.nan_to_num(TO[: nd * 24]).reshape(nd, 24, -1), axis=1)
    to = np.where(cnt >= 20, to, np.nan)
    return dc, to


def trailing_stats(x: np.ndarray, n: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Median and mean of x[k-n+1 .. k] per column (NaN if < min_n finite)."""
    from numpy.lib.stride_tricks import sliding_window_view

    T, K = x.shape
    med = np.full((T, K), np.nan)
    mean = np.full((T, K), np.nan)
    if T < n:
        return med, mean
    w = sliding_window_view(x, n, axis=0)        # (T-n+1, K, n)
    cnt = np.isfinite(w).sum(axis=2)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        md = np.nanmedian(w, axis=2)
        mn = np.nanmean(w, axis=2)
    md[cnt < min_n] = np.nan
    mn[cnt < min_n] = np.nan
    med[n - 1:] = md
    mean[n - 1:] = mn
    return med, mean


def rolling_beta(rd: np.ndarray, rb: np.ndarray, n: int = 90, min_n: int = 60) -> np.ndarray:
    """OLS beta of each column of rd on rb over days k-n+1..k (pairwise complete), shrunk 0.6 b + 0.4."""
    T, K = rd.shape
    out = np.full((T, K), np.nan)
    for j in range(K):
        x, y = rb, rd[:, j]
        ok = np.isfinite(x) & np.isfinite(y)
        xz, yz = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        o = ok.astype(float)

        def rs(v: np.ndarray) -> np.ndarray:
            cs = np.cumsum(np.r_[0.0, v])
            r = np.full(T, np.nan)
            r[n - 1:] = cs[n:] - cs[:-n]
            return r

        cn, sx, sy, sxx, sxy = rs(o), rs(xz), rs(yz), rs(xz * xz), rs(xz * yz)
        with np.errstate(invalid="ignore", divide="ignore"):
            vx = sxx - sx * sx / cn
            b = (sxy - sx * sy / cn) / vx
        b = np.where((cn >= min_n) & (vx > 0), b, np.nan)
        out[:, j] = 0.6 * b + 0.4
    return out


def frame_signals(syms: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """spec A zoo_ew and spec B tsmom_30d on the 4h market frame (agent.trend_sleeves.compute_signals), by 4h close ms."""
    cache = XD.OUT / "frame_signals.npz"
    if cache.exists():
        z = np.load(cache)
        return {s: (z[f"ms_{s}"], z[f"zoo_{s}"], z[f"ts_{s}"]) for s in syms if f"ms_{s}" in z}
    from ai_trader.agent.trend_sleeves import compute_signals
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    XD._cap_duckdb()
    lake = Lake()
    out, save = {}, {}
    for s in syms:
        try:
            f4 = market_frame(s, "4h", XD.AS_OF, lake=lake, oi=False)
        except Exception as e:  # noqa: BLE001
            print("frame fail", s, e, flush=True)
            continue
        f4 = f4.filter(f4["close_ts"] <= XD.AS_OF)
        if f4.height < 200:
            continue
        sg = compute_signals(f4)
        ms = f4["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        out[s] = (ms, sg["zoo_ew"], sg["tsmom_30d"])
        save[f"ms_{s}"], save[f"zoo_{s}"], save[f"ts_{s}"] = out[s]
        print("frame", s, f4.height, flush=True)
    np.savez_compressed(cache, **save)
    return out


def _fund_between(fms: np.ndarray, frt: np.ndarray, a_ms: np.ndarray, b_ms: np.ndarray) -> np.ndarray:
    """Sum of rates of settlements with a < ts <= b, per interval."""
    if len(fms) == 0:
        return np.zeros(len(a_ms))
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(frt))]
    ia = np.searchsorted(fms, a_ms, side="right")
    ib = np.searchsorted(fms, b_ms, side="right")
    return cs[ib] - cs[ia]


def build_grid(g: Grid, p: XD.Panel, frames: dict | None = None) -> dict:
    """All arrays of one rebalance grid: dict(f64=..., i64=..., meta=...)."""
    assert p.step == H, "hourly panels only (the IX daily panel uses build_ix_grid)"
    K, n = p.K, p.n
    Cf = XD.ffill_life(p.C)
    rows = signal_rows(p, g.reb_h, g.delay)
    R = len(rows)
    ex = rows + g.delay
    ex_next = np.r_[ex[1:], ex[-1] + g.reb_h]
    cms = p.close_ms()
    sym_ix = {s: j for j, s in enumerate(p.syms)}

    F = {}
    states = {t: np.full((R, K), np.nan) for t in TAUS}
    dist = {t: np.full((R, K), np.nan) for t in TAUS}
    slope = {t: np.full((R, K), np.nan) for t in TAUS}
    brk = {b: np.zeros((R, K)) for b in BRKS}
    sig = np.full((R, K), np.nan)
    rvr = np.full((R, K), np.nan)
    xs7 = np.full((R, K), np.nan)
    xs30 = np.full((R, K), np.nan)
    first_row = np.array([int(np.argmax(np.isfinite(p.C[:, j]))) if np.isfinite(p.C[:, j]).any() else n for j in range(K)])
    for j in range(K):
        c = Cf[:, j]
        if not np.isfinite(c).any():
            continue
        s1, r = sigma_1h(c)
        sig[:, j] = s1[rows]
        lp = np.log(c)
        for t, k in TAUS.items():
            tb = tau_bars(c, p.H[:, j], p.L[:, j], k, g.hl)
            kk = (rows + 1) // k - 1
            ok = (kk >= g.slope_w) & (kk < len(tb.E))
            kk_ = np.where(ok, kk, 0)
            s_tau = s1[rows] * np.sqrt(k)
            valid = ok & (tb.n_valid[kk_] >= WARM) & np.isfinite(tb.E[kk_]) & np.isfinite(s_tau) & (s_tau > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                sl = (tb.E[kk_] - tb.E[np.maximum(kk_ - g.slope_w, 0)]) / (s_tau * np.sqrt(g.slope_w))
                d = (lp[rows] - tb.E[kk_]) / s_tau
            slope[t][:, j] = np.where(valid, sl, np.nan)
            dist[t][:, j] = np.where(valid, d, np.nan)
            st = np.where((sl > 0) & (d > 0), 1.0, np.where((sl < 0) & (d < 0), -1.0, 0.0))
            states[t][:, j] = np.where(valid, st, np.nan)
            if k == g.reb_h:  # breakout states on the rebalance timeframe's bars
                trr, atr = wilder_atr(tb.h, tb.lo, tb.c)
                kb = kk_
                brk["B1_20"][:, j] = donchian_state(tb.c, tb.h, tb.lo, 20)[kb]
                brk["B1_55"][:, j] = donchian_state(tb.c, tb.h, tb.lo, 55)[kb]
                center = np.exp(tb.E)
                brk["B2_1"][:, j] = keltner_state(tb.c, center, atr, 1.0)[kb]
                brk["B2_2"][:, j] = keltner_state(tb.c, center, atr, 2.0)[kb]
                brk["B3_1.5"][:, j] = range_expansion_state(tb.c, trr, atr, 1.5)[kb]
                brk["B3_2"][:, j] = range_expansion_state(tb.c, trr, atr, 2.0)[kb]
                brk["B5_TTM"][:, j] = squeeze_state(tb.c, atr, "TTM")[kb]
                brk["B5_QW"][:, j] = squeeze_state(tb.c, atr, "QW")[kb]
        r2 = np.where(np.isfinite(r), r * r, 0.0)
        m24 = _roll_mean(r2, 24)
        m720 = _roll_mean(r2, 720)
        with np.errstate(invalid="ignore", divide="ignore"):
            rvr[:, j] = (m24 / m720)[rows]
        xs7[:, j] = np.where(rows >= 168, lp[rows] - lp[np.maximum(rows - 168, 0)], np.nan)
        xs30[:, j] = np.where(rows >= 720, lp[np.maximum(rows - 24, 0)] - lp[np.maximum(rows - 720, 0)], np.nan)
    with np.errstate(invalid="ignore"):
        brk["B4_1"] = np.where(rvr > 1.0, 1.0, 0.0)
        brk["B4_1.5"] = np.where(rvr > 1.5, 1.0, 0.0)

    s1h, s4h, s1d = states["1h"], states["4h"], states["1d"]
    cl = {t: np.clip(dist[t], -3, 3) for t in TAUS}
    agree = {t: (np.sign(slope[t]) == np.sign(dist[t])).astype(float) for t in TAUS}
    lvl = 1.0 + (s4h == s1d) + ((s4h == s1d) & (s1h == s1d))
    F["H1"] = np.where(s1d == 0, 0.0, s1d * lvl)
    F["H2e"] = (s1h + s4h + s1d) / 3.0
    F["H2h"] = (s1h + 2 * s4h + 3 * s1d) / 6.0
    cont = {t: cl[t] * agree[t] for t in TAUS}
    F["H3e"] = (cont["1h"] + cont["4h"] + cont["1d"]) / 3.0
    F["H3h"] = (cont["1h"] + 2 * cont["4h"] + 3 * cont["1d"]) / 6.0
    F["H4"] = np.where((s1h == s4h) & (s4h == s1d) & (s1d != 0), s1d, 0.0)
    F["H0"] = cont["1d"]
    allv = np.isfinite(s1h) & np.isfinite(s4h) & np.isfinite(s1d)
    for a in AGGS:
        F[a] = np.where(allv, F[a], np.nan)
    tie = np.where(allv, np.clip((cl["1h"] + cl["4h"] + cl["1d"]) / 3.0, -3, 3), np.nan)

    # daily turnover / close, beta, LV30 (last completed day before the signal)
    dc, dto = daily_from_hourly(Cf, p.TO, p.C)
    with np.errstate(invalid="ignore", divide="ignore"):
        rd = np.diff(np.log(dc), axis=0, prepend=np.nan)
    medto, meanto = trailing_stats(dto, 30, 20)
    lv = np.full_like(rd, np.nan)
    from numpy.lib.stride_tricks import sliding_window_view

    if rd.shape[0] >= 30:
        w = sliding_window_view(rd, 30, axis=0)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(w, axis=2, ddof=1)
        sd[np.isfinite(w).sum(axis=2) < 25] = np.nan
        lv[29:] = sd
    btc = sym_ix.get("BTCUSDT")
    beta = rolling_beta(rd, rd[:, btc]) if btc is not None else np.ones_like(rd)
    kd = (rows + 1) // 24 - 1                     # last completed day
    kd_ok = kd >= 0
    kd_ = np.where(kd_ok, kd, 0)
    MED = np.where(kd_ok[:, None], medto[kd_], np.nan)
    MEAN = np.where(kd_ok[:, None], meanto[kd_], np.nan)
    BETA = np.where(kd_ok[:, None], beta[kd_], np.nan)
    if btc is None:
        BETA = np.ones((R, K))
    F["LV30"] = -np.where(kd_ok[:, None], lv[kd_], np.nan)
    F["XSMOM7"] = xs7
    F["XSMOM30"] = xs30
    F["TSMOM30"] = np.full((R, K), np.nan)
    F["ZOO_EW"] = np.full((R, K), np.nan)
    if frames:
        tms = cms[rows]
        for s, (ms, zoo, ts) in frames.items():
            if s not in sym_ix:
                continue
            j = sym_ix[s]
            pos = np.searchsorted(ms, tms)
            hit = (pos < len(ms)) & (ms[np.minimum(pos, len(ms) - 1)] == tms)
            F["ZOO_EW"][:, j] = np.where(hit, zoo[np.minimum(pos, len(ms) - 1)], np.nan)
            F["TSMOM30"][:, j] = np.where(hit, ts[np.minimum(pos, len(ms) - 1)], np.nan)

    # returns and funding over the holding interval (execution close -> next execution close)
    a_ms, b_ms = cms[ex], cms[np.minimum(ex_next, n - 1)]
    ret = Cf[np.minimum(ex_next, n - 1)] / Cf[ex] - 1.0
    fund = np.zeros((R, K))
    for j, s in enumerate(p.syms):
        fms, frt = p.fund.get(s, (np.zeros(0, np.int64), np.zeros(0)))
        o = np.argsort(fms)
        fund[:, j] = _fund_between(fms[o], frt[o], a_ms, b_ms)

    # eligibility
    hist_ok = (rows[:, None] - first_row[None, :] + 1) >= MIN_HIST_DAYS * 24
    live = np.isfinite(p.C[rows]) & np.isfinite(p.C[ex]) & np.isfinite(ret)
    base = hist_ok & live & np.isfinite(sig) & (sig > 0) & allv & np.isfinite(BETA) & np.isfinite(tie)
    el = {}
    if p.name == "lake":
        pit = base & (MED >= MIN_TURN) & np.isfinite(MEAN)
        rank = np.where(pit, -MEAN, np.inf).argsort(axis=1).argsort(axis=1)
        el["elig_pit"] = pit & (rank < TOP_N_PIT)
        inL = np.array([s in XD.UNIVERSE_L for s in p.syms])
        el["elig_l"] = base & inL[None, :]
    else:
        histT = (rows[:, None] - first_row[None, :] + 1) >= 45 * 24
        el["elig_t"] = histT & live & np.isfinite(sig) & (sig > 0) & allv & np.isfinite(tie)
    slip = np.where(MED >= SLIP[0][0], SLIP[0][1], np.where(MED >= SLIP[1][0], SLIP[1][1], SLIP[2][1]))
    ctk = (TAKER_BPS + slip) / 1e4
    cmk = np.full((R, K), (MAKER_BPS + PEG_BPS) / 1e4)

    f64 = {**{f"score_{k}": v for k, v in F.items()}, "tie": tie, **{f"brk_{b}": brk[b] for b in BRKS},
           **{f"state_{t}": states[t] for t in TAUS}, **{f"dist_{t}": dist[t] for t in TAUS}, **{f"slope_{t}": slope[t] for t in TAUS},
           "ret": np.where(np.isfinite(ret), ret, 0.0), "fund": fund, "sig": sig, "beta": BETA, "ctk": ctk, "cmk": cmk,
           "medto": MED, "rvr": rvr, **{k: v.astype(float) for k, v in el.items()}}
    i64 = {"t_ms": cms[rows].astype(np.int64), "day": (cms[rows] // DAY).astype(np.int64), "ex_ms": cms[ex].astype(np.int64)}
    meta = {"grid": g.name, "panel": p.name, "R": int(R), "K": int(K), "syms": p.syms, "reb_h": g.reb_h, "delay": g.delay,
            "hl": g.hl, "slope_w": g.slope_w, "aggs": list(AGGS), "bench": list(BENCH), "brks": list(BRKS), "nondir": list(NONDIR),
            "universes": sorted(el)}
    return {"f64": f64, "i64": i64, "meta": meta}


def build_ix_grid(p: XD.Panel) -> dict:
    """IX daily panel: H0 and XSMOM30 only, execution at the signal close (row = day; signal at the day's close)."""
    assert p.step == DAY
    K, n = p.K, p.n
    Cf = XD.ffill_life(p.C)
    rows = np.arange(n - 1)
    R = len(rows)
    lc = np.log(Cf)
    rd = np.diff(lc, axis=0, prepend=np.nan)
    sig = np.full((n, K), np.nan)
    E = np.full((n, K), np.nan)
    nv = np.cumsum(np.isfinite(Cf), axis=0)
    for j in range(K):
        r2 = np.where(np.isfinite(rd[:, j]), rd[:, j] ** 2, np.nan)
        v = ewma(r2, 7.0)
        f = int(np.argmax(np.isfinite(r2))) if np.isfinite(r2).any() else n
        v[: f + 5] = np.nan
        sig[:, j] = np.sqrt(v)
        E[:, j] = ewma(lc[:, j], HL)
    with np.errstate(invalid="ignore", divide="ignore"):
        sl = (E - np.vstack([np.full((SLOPE_W, K), np.nan), E[:-SLOPE_W]])) / (sig * np.sqrt(SLOPE_W))
        d = (lc - E) / sig
    valid = (nv >= WARM) & np.isfinite(sl) & np.isfinite(d) & (sig > 0)
    h0 = np.where(valid, np.clip(d, -3, 3) * (np.sign(sl) == np.sign(d)), np.nan)
    xs30 = np.full((n, K), np.nan)
    xs30[30:] = lc[29:-1] - lc[:-30]
    medto, meanto = trailing_stats(p.TO, 30, 20)
    btc = p.syms.index("BTCUSDT") if "BTCUSDT" in p.syms else None
    beta = rolling_beta(rd, rd[:, btc]) if btc is not None else np.ones((n, K))
    ret = Cf[rows + 1] / Cf[rows] - 1.0
    cms = p.close_ms()
    fund = np.zeros((R, K))
    for j, s in enumerate(p.syms):
        fms, frt = p.fund.get(s, (np.zeros(0, np.int64), np.zeros(0)))
        o = np.argsort(fms)
        fund[:, j] = _fund_between(fms[o], frt[o], cms[rows], cms[rows + 1])
    first_row = np.array([int(np.argmax(np.isfinite(p.C[:, j]))) if np.isfinite(p.C[:, j]).any() else n for j in range(K)])
    hist_ok = (rows[:, None] - first_row[None, :] + 1) >= MIN_HIST_DAYS
    live = np.isfinite(p.C[rows]) & np.isfinite(p.C[rows + 1]) & np.isfinite(ret)
    base = hist_ok & live & np.isfinite(h0[rows]) & np.isfinite(beta[rows]) & (medto[rows] >= MIN_TURN) & np.isfinite(meanto[rows])
    rank = np.where(base, -meanto[rows], np.inf).argsort(axis=1).argsort(axis=1)
    elig = base & (rank < TOP_N_IX)
    MED = medto[rows]
    slip = np.where(MED >= SLIP[0][0], SLIP[0][1], np.where(MED >= SLIP[1][0], SLIP[1][1], SLIP[2][1]))
    nan = np.full((R, K), np.nan)
    f64 = {"score_H0": h0[rows], "score_XSMOM30": xs30[rows], "tie": np.where(np.isfinite(d[rows]), np.clip(d[rows], -3, 3), np.nan),
           "ret": np.where(np.isfinite(ret), ret, 0.0), "fund": fund, "sig": sig[rows] * np.sqrt(1 / 24), "beta": beta[rows],
           "ctk": (TAKER_BPS + slip) / 1e4, "cmk": np.full((R, K), (MAKER_BPS + PEG_BPS) / 1e4), "medto": MED,
           "elig_ix": elig.astype(float)}
    for a in AGGS:
        if a != "H0":
            f64[f"score_{a}"] = nan
    for b in ("XSMOM7", "TSMOM30", "ZOO_EW", "LV30"):
        f64[f"score_{b}"] = nan
    for b in BRKS:
        f64[f"brk_{b}"] = np.zeros((R, K))
    i64 = {"t_ms": cms[rows].astype(np.int64), "day": (cms[rows] // DAY).astype(np.int64), "ex_ms": cms[rows].astype(np.int64)}
    meta = {"grid": "ix_1d", "panel": "ix", "R": int(R), "K": int(K), "syms": p.syms, "reb_h": 24, "delay": 0, "hl": HL,
            "slope_w": SLOPE_W, "aggs": list(AGGS), "bench": list(BENCH), "brks": list(BRKS), "nondir": list(NONDIR),
            "universes": ["elig_ix"]}
    return {"f64": f64, "i64": i64, "meta": meta}


# ====================================================================== IO (voltf_rules.write_arrays layout)
def write_grid(d: dict) -> Path:
    from ai_trader.research.voltf_rules import write_arrays

    ARR.mkdir(parents=True, exist_ok=True)
    stem = ARR / d["meta"]["grid"]
    f64 = {k: np.ascontiguousarray(v, dtype=np.float64).ravel() for k, v in d["f64"].items()}
    i64 = {k: np.ascontiguousarray(v, dtype=np.int64).ravel() for k, v in d["i64"].items()}
    write_arrays(stem, f64, i64, d["meta"])
    return stem


def read_grid(name: str) -> dict:
    stem = ARR / name
    hdr = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    raw = np.fromfile(stem.with_suffix(".bin"), dtype="<u1")
    off = 0
    f64, i64 = {}, {}
    R, K = hdr["meta"]["R"], hdr["meta"]["K"]
    for a in hdr["arrays"]:
        nbytes = 8 * a["len"]
        buf = raw[off: off + nbytes]
        off += nbytes
        if a["dtype"] == "i64":
            i64[a["name"]] = buf.view("<i8").copy()
        else:
            v = buf.view("<f8").copy()
            f64[a["name"]] = v.reshape(R, K) if a["len"] == R * K else v
    return {"f64": f64, "i64": i64, "meta": hdr["meta"]}


GRIDS = (
    Grid("lake_1d", "lake", 24, 1),
    Grid("lake_4h", "lake", 4, 1),
    Grid("lake_1d_d0", "lake", 24, 0),
    Grid("lake_1d_hl24", "lake", 24, 1, hl=24.0, slope_w=12),
    Grid("tradfi_1d", "tradfi", 24, 1),
    Grid("tradfi_4h", "tradfi", 4, 1),
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    panels: dict[str, XD.Panel] = {}
    frames = None
    for g in GRIDS:
        if only and g.name not in only:
            continue
        if g.panel not in panels:
            panels[g.panel] = XD.load(g.panel)
        if g.panel == "lake" and frames is None:
            frames = frame_signals([s for s in panels["lake"].syms if s in XD.UNIVERSE_L])
        d = build_grid(g, panels[g.panel], frames if g.panel == "lake" else None)
        write_grid(d)
        print(g.name, d["meta"]["R"], d["meta"]["K"], flush=True)
    if not only or "ix_1d" in only:
        d = build_ix_grid(XD.load("ix"))
        write_grid(d)
        print("ix_1d", d["meta"]["R"], d["meta"]["K"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
