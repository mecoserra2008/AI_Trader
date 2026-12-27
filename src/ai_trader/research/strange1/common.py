"""STRANGE1 shared constants, loaders and statistics (registration research/hypotheses_pending/STRANGE1.yaml)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import scipy.stats as sst

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "strange1"
KL = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
BFUND = ROOT / "data" / "research" / "relx" / "binance_funding"
BMET = ROOT / "data" / "research" / "relx" / "binance_metrics_5m"
LAKE = ROOT / "data" / "lake"
H = 3_600_000
M = 60_000
DAY = 86_400_000
CUT_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
CUT = date(2026, 7, 1)
IS0_MS = int(datetime(2021, 1, 1, tzinfo=UTC).timestamp() * 1000)
L18 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
       "BNBUSDT", "NEARUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT"]
G1 = {"BTCUSDT", "ETHUSDT"}
TAKER_RT = 2 * (5.5 + 2.0) / 1e4          # 15 bp round trip
MAKER_RT = 2 * (2.0 + 1.3) / 1e4          # 6.6 bp round trip (information only)
SEED = 20261227


def seg_ms(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms) < CUT_MS, "IS", "HO")


def period_ms(t_ms) -> np.ndarray:
    """IS walk-forward periods 2021 .. 2025, 2026H1; HO."""
    t = np.asarray(t_ms, dtype=np.int64)
    yrs = (t // DAY).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    lab = yrs.astype(str).astype(object)
    lab[(yrs == 2026) & (t < CUT_MS)] = "2026H1"
    lab[t >= CUT_MS] = "HO"
    return lab


# ====================================================================== Binance 1m grid with taker-buy volume
def binance_grid(sym: str) -> tuple[int, dict[str, np.ndarray]]:
    """(t0 ms, {O, C: float64; QV, BQ: float32}) on a full 1m grid, NaN for missing minutes."""
    fs = sorted((KL / sym).glob("*.parquet"))
    lo = min(pl.scan_parquet(f).select(pl.col("ts").min()).collect().item() for f in fs)
    hi = max(pl.scan_parquet(f).select(pl.col("ts").max()).collect().item() for f in fs)
    t0 = int(lo // DAY * DAY)
    n = int((hi - t0) // M) + 1
    out = {"O": np.full(n, np.nan), "C": np.full(n, np.nan), "QV": np.full(n, np.nan, np.float32), "BQ": np.full(n, np.nan, np.float32)}
    for f in fs:
        d = pl.read_parquet(f, columns=["ts", "px_exp", "open", "close", "quote_vol", "buy_q"])
        i = ((d["ts"].to_numpy() - t0) // M).astype(np.int64)
        sc = 10.0 ** (-d["px_exp"].cast(pl.Float64).to_numpy())
        out["O"][i] = d["open"].to_numpy() * sc
        out["C"][i] = d["close"].to_numpy() * sc
        out["QV"][i] = d["quote_vol"].to_numpy().astype(np.float32)
        out["BQ"][i] = d["buy_q"].to_numpy().astype(np.float32)
        del d, i, sc
    return t0, out


class Grid:
    """Minute-grid accessor: returns over [a, b) use O at minute a and C at minute b - 1m."""

    def __init__(self, t0: int, A: dict[str, np.ndarray]):
        self.t0, self.A, self.n = t0, A, len(A["C"])
        C = A["C"]
        # hourly closes (minute 59 of each hour) for sigma
        h0 = (-(t0 % H)) % H // M      # first minute index at an hour boundary
        self.h_first_ms = t0 + h0 * M
        idx = np.arange(h0 + 59, self.n, 60)
        hc = C[idx]
        self.h_end_ms = self.h_first_ms + (np.arange(len(idx)) + 1) * H      # hour-end times
        with np.errstate(divide="ignore", invalid="ignore"):
            self.h_ret = np.r_[np.nan, np.diff(np.log(hc))]

    def ix(self, t_ms: np.ndarray) -> np.ndarray:
        i = (np.asarray(t_ms, dtype=np.int64) - self.t0) // M
        return np.where((i >= 0) & (i < self.n), i, -1)

    def ret(self, a_ms: np.ndarray, b_ms: np.ndarray) -> np.ndarray:
        i0, i1 = self.ix(a_ms), self.ix(np.asarray(b_ms) - M)
        ok = (i0 >= 0) & (i1 >= 0)
        out = np.full(len(i0), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[ok] = np.log(self.A["C"][i1[ok]] / self.A["O"][i0[ok]])
        return out

    def price_open(self, t_ms: np.ndarray) -> np.ndarray:
        i = self.ix(t_ms)
        out = np.full(len(i), np.nan)
        out[i >= 0] = self.A["O"][i[i >= 0]]
        return out

    def mean_close(self, a_ms: np.ndarray, b_ms: np.ndarray) -> np.ndarray:
        out = np.full(len(a_ms), np.nan)
        for k, (a, b) in enumerate(zip(a_ms, b_ms, strict=True)):
            i0, i1 = self.ix(np.array([a]))[0], self.ix(np.array([b - M]))[0]
            if i0 >= 0 and i1 >= i0:
                v = self.A["C"][i0:i1 + 1]
                if np.isfinite(v).sum() >= 0.5 * len(v):
                    out[k] = float(np.nanmean(v))
        return out

    def imbalance(self, a_ms: np.ndarray, b_ms: np.ndarray) -> np.ndarray:
        """I = (2 sum buy_q - sum quote_vol) / sum quote_vol over [a, b)."""
        cq = np.r_[0.0, np.cumsum(np.nan_to_num(self.A["QV"].astype(np.float64)))]
        cb = np.r_[0.0, np.cumsum(np.nan_to_num(self.A["BQ"].astype(np.float64)))]
        i0, i1 = self.ix(a_ms), self.ix(np.asarray(b_ms) - M)
        ok = (i0 >= 0) & (i1 >= i0)
        out = np.full(len(i0), np.nan)
        q = cq[i1[ok] + 1] - cq[i0[ok]]
        b = cb[i1[ok] + 1] - cb[i0[ok]]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[ok] = np.where(q > 0, (2 * b - q) / q, np.nan)
        return out

    def rv(self, a_ms: np.ndarray, b_ms: np.ndarray) -> np.ndarray:
        """Sum of squared 1m log returns (close to close, consecutive minutes) over [a, b)."""
        C = self.A["C"]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.r_[np.nan, np.diff(np.log(C))]
        r2 = np.where(np.isfinite(r), r * r, 0.0)
        cn = np.r_[0, np.cumsum(np.isfinite(r))]
        cs = np.r_[0.0, np.cumsum(r2)]
        i0, i1 = self.ix(np.asarray(a_ms) + M), self.ix(np.asarray(b_ms) - M)
        ok = (i0 >= 0) & (i1 >= i0)
        out = np.full(len(i0), np.nan)
        n = cn[i1[ok] + 1] - cn[i0[ok]]
        L = i1[ok] - i0[ok] + 1
        v = cs[i1[ok] + 1] - cs[i0[ok]]
        out[ok] = np.where(n >= 0.8 * L, v * L / np.maximum(n, 1), np.nan)
        return out

    def sigma1h(self, at_ms: np.ndarray, hours: int = 720, min_n: int = 360) -> np.ndarray:
        """sd of hourly log returns of the hours ending in (at - hours, at] (point in time at 'at')."""
        x = self.h_ret
        ok = np.isfinite(x)
        xs = np.where(ok, x, 0.0)
        c1, c2, cn = np.r_[0.0, np.cumsum(xs)], np.r_[0.0, np.cumsum(xs * xs)], np.r_[0, np.cumsum(ok)]
        hi = np.searchsorted(self.h_end_ms, np.asarray(at_ms), side="right")
        lo = np.maximum(hi - hours, 0)
        n = cn[hi] - cn[lo]
        mu = (c1[hi] - c1[lo]) / np.maximum(n, 1)
        var = (c2[hi] - c2[lo]) / np.maximum(n, 1) - mu * mu
        out = np.sqrt(np.maximum(var, 0) * n / np.maximum(n - 1, 1))
        return np.where(n >= min_n, out, np.nan)


# ====================================================================== statistics
def nw_var(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v)


def nw_mean(x: np.ndarray, lag: int) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"n": n, "mean": float(np.mean(x)) if n else float("nan"), "se": float("nan"), "t": float("nan")}
    v = nw_var(x, lag)
    se = math.sqrt(v / n) if v > 0 else float("nan")
    return {"n": n, "mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se and se > 0 else float("nan")}


def p_up(t: float) -> float:
    """One-sided p for H1: effect > 0 (normal approximation)."""
    return float(1 - sst.norm.cdf(t)) if np.isfinite(t) else float("nan")


def welch(xe: np.ndarray, xp: np.ndarray, lag_e: int, lag_p: int) -> dict:
    a, b = nw_mean(xe, lag_e), nw_mean(xp, lag_p)
    if not (np.isfinite(a["se"]) and np.isfinite(b["se"])):
        return {"diff": a["mean"] - b["mean"], "t": float("nan"), "n_e": a["n"], "n_p": b["n"], "mean_e": a["mean"], "mean_p": b["mean"]}
    se = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
    d = a["mean"] - b["mean"]
    return {"diff": d, "se": se, "t": d / se, "n_e": a["n"], "n_p": b["n"], "mean_e": a["mean"], "mean_p": b["mean"]}


def dk_slope(t_id: np.ndarray, x: np.ndarray, y: np.ndarray, lag: int) -> dict:
    """Pooled OLS slope of y on x with Driscoll-Kraay SE (moments summed per time, NW over time order)."""
    ok = np.isfinite(x) & np.isfinite(y)
    t_id, x, y = t_id[ok], x[ok], y[ok]
    if len(x) < 30:
        return {"beta": float("nan"), "t": float("nan"), "n": int(len(x))}
    xm, ym = x.mean(), y.mean()
    xd = x - xm
    sxx = float(xd @ xd)
    beta = float(xd @ (y - ym)) / sxx
    e = (y - ym) - beta * xd
    order = np.argsort(t_id, kind="stable")
    tt, hh = t_id[order], (xd * e)[order]
    u, start = np.unique(tt, return_index=True)
    h = np.add.reduceat(hh, start)
    S = float(h @ h)
    for k in range(1, min(lag, len(h) - 1) + 1):
        S += 2 * (1 - k / (lag + 1)) * float(h[k:] @ h[:-k])
    se = math.sqrt(S) / sxx
    return {"beta": beta, "se": se, "t": beta / se if se > 0 else float("nan"), "n": int(len(x)), "n_t": int(len(u))}


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    q = np.full(n, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty(len(pv))
    qq[o] = np.minimum(r, 1.0)
    q[ok] = qq
    return q


def sb_index(n: int, block: float, rng) -> np.ndarray:
    ix = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        s = rng.integers(n)
        L = rng.geometric(1 / block)
        k = min(L, n - i)
        ix[i:i + k] = (s + np.arange(k)) % n
        i += k
    return ix


def romano_wolf(cells: dict[str, dict[str, np.ndarray]], dirs: dict[str, float], B: int = 2000, block: float = 10.0,
                seed: int = SEED) -> dict[str, dict]:
    """Studentised Romano-Wolf stepdown. cells[c] = per-day arrays A, Bd, Cn, Dd (same day grid) with
    stat = sum A / sum Bd - sum Cn / sum Dd (the second term absent if Cn is None); dirs[c] = +1 / -1 registered direction."""
    names = list(cells)
    nd = len(next(iter(cells.values()))["A"])

    def stat(c, ix=None):
        v = cells[c]
        A, Bd = (v["A"], v["Bd"]) if ix is None else (v["A"][ix], v["Bd"][ix])
        s = A.sum() / Bd.sum() if Bd.sum() != 0 else np.nan
        if v.get("Cn") is not None:
            Cn, Dd = (v["Cn"], v["Dd"]) if ix is None else (v["Cn"][ix], v["Dd"][ix])
            s = s - (Cn.sum() / Dd.sum() if Dd.sum() != 0 else np.nan)
        return dirs[c] * s

    obs = np.array([stat(c) for c in names])
    rng = np.random.default_rng(seed)
    bs = np.empty((B, len(names)))
    for b in range(B):
        ix = sb_index(nd, block, rng)
        bs[b] = [stat(c, ix) for c in names]
    sd = np.nanstd(bs, axis=0, ddof=1)
    t_obs = obs / sd
    t_b = (bs - obs) / sd
    order = np.argsort(-np.nan_to_num(t_obs, nan=-1e9))
    p_adj = np.full(len(names), np.nan)
    remaining = list(order)
    prev = 0.0
    for j in order:
        mx = np.nanmax(t_b[:, remaining], axis=1)
        p = float(np.mean(mx >= t_obs[j])) if np.isfinite(t_obs[j]) else float("nan")
        p = max(p, prev) if np.isfinite(p) else p
        p_adj[j] = p
        prev = p if np.isfinite(p) else prev
        remaining.remove(j)
    return {c: {"stat": float(obs[i]), "boot_sd": float(sd[i]), "t_boot": float(t_obs[i]), "p_rw": float(p_adj[i])} for i, c in enumerate(names)}


def day_grid(t_ms: np.ndarray, vals: np.ndarray, d0: date, d1: date) -> tuple[np.ndarray, np.ndarray]:
    """Per-day sum and count of finite vals over days d0..d1 (inclusive)."""
    nd = (d1 - d0).days + 1
    di = (np.asarray(t_ms, np.int64) // DAY - (datetime(d0.year, d0.month, d0.day, tzinfo=UTC).timestamp() * 1000) // DAY).astype(np.int64)
    ok = np.isfinite(vals) & (di >= 0) & (di < nd)
    s = np.bincount(di[ok], weights=vals[ok], minlength=nd)
    c = np.bincount(di[ok], minlength=nd).astype(float)
    return s, c


def to_ms(d: datetime) -> int:
    return int(d.timestamp() * 1000)


def last_friday(y: int, m: int) -> date:
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - 4) % 7)


def easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    L = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * L) // 451
    mo = (h + L - 7 * m + 114) // 31
    da = ((h + L - 7 * m + 114) % 31) + 1
    return date(y, mo, da)


def cme_last_trading_day(y: int, m: int) -> date:
    """Last Friday of the month; the preceding business day if it is Good Friday, Dec 25 or Jan 1 (registered rule)."""
    d = last_friday(y, m)
    hol = {easter(y) - timedelta(days=2), date(y, 12, 25), date(y, 1, 1)}
    while d in hol or d.weekday() >= 5:
        d -= timedelta(days=1)
    return d
