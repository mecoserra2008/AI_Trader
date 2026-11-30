"""XG: the Bybit gold complex (XAUUSDT, XAUTUSDT, PAXGUSDT, the USDC perps, spot XAUT, the XAUT dated futures).

Research only. Public market data only: the REST client below refuses any path outside a GET whitelist of /v5/market
endpoints, so no trading or private call can be issued from here. Registered design: research/hypotheses_pending/XG.yaml
(H-XG-1..27). Every spread is a log ratio in bp, s = 1e4 ln(P_A / P_B).

Contents
- `Rest`: throttled GET-only client (urllib, stdlib) with retries; `klines`, `funding`, `open_interest`, `delivery_price`.
- `gold_open`: the gold session calendar in New York time (Sun 18:00 .. Fri 17:00 ET, daily break 17:00 .. 18:00 ET).
- `maker_first`: the registered 1 m maker-first execution (trade-through fills within 5 minutes, taker fallback).
- `simulate_spread_rule` / `trade_pnl`: two-leg spread trades with fees and funding at the prints held over.
- inference helpers: day-clustered bootstrap of a mean, Newey-West t, ADF + KPSS, AR(1) half-life, Holm / BH.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

BYBIT = "https://api.bybit.com"
UA = "AI_Trader research XG (public market data)"
ALLOWED = frozenset({
    "/v5/market/kline", "/v5/market/mark-price-kline", "/v5/market/index-price-kline",
    "/v5/market/premium-index-price-kline", "/v5/market/funding/history", "/v5/market/open-interest",
    "/v5/market/instruments-info", "/v5/market/delivery-price", "/v5/market/tickers",
})
KLINE_PATH = {"last": "/v5/market/kline", "mark": "/v5/market/mark-price-kline", "index": "/v5/market/index-price-kline",
              "premium": "/v5/market/premium-index-price-kline"}
NY = ZoneInfo("America/New_York")
MIN_MS = 60_000
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
CUTOFF_MS = int(CUTOFF.timestamp() * 1000)
FORWARD = datetime(2026, 11, 29, 23, 0, tzinfo=UTC)
FORWARD_MS = int(FORWARD.timestamp() * 1000)
SEED = 20261129

# Registered costs (bp per fill). Maker 2.0 everywhere; taker by class.
MAKER = {"XAUUSDT": 2.0, "XAUTUSDT": 2.0, "PAXGUSDT": 2.0}
TAKER = {"XAUUSDT": 2.75, "XAUTUSDT": 5.5, "PAXGUSDT": 5.5}
HURDLE = {"s1": 12.25, "s2": 15.0, "s3": 12.25}
SPREADS = {"s1": ("XAUTUSDT", "XAUUSDT"), "s2": ("PAXGUSDT", "XAUTUSDT"), "s3": ("PAXGUSDT", "XAUUSDT")}


class PublicError(RuntimeError):
    pass


class Rest:
    """Throttled JSON GET with retries over a whitelist of public Bybit market paths. `get_raw` is injectable for tests."""

    def __init__(self, min_gap: float = 0.12, timeout: float = 20.0, attempts: int = 5,
                 get_raw: Callable[[str], bytes] | None = None):
        self.min_gap, self.timeout, self.attempts = min_gap, timeout, attempts
        self._lock = threading.Lock()
        self._last = 0.0
        self._get_raw = get_raw
        self.calls = 0

    def _raw(self, url: str) -> bytes:
        if self._get_raw is not None:
            return self._get_raw(url)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - fixed public https host
            return r.read()

    def get(self, path: str, **params) -> dict:
        if path not in ALLOWED:
            raise PublicError(f"path not allowed (public GET whitelist only): {path}")
        q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        url = f"{BYBIT}{path}?{q}"
        err: Exception | None = None
        for i in range(self.attempts):
            with self._lock:
                wait = self._last + self.min_gap - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                self.calls += 1
                d = json.loads(self._raw(url))
                if d.get("retCode") == 0:
                    return d["result"]
                if d.get("retCode") in (10006, 10018, 10016, 10000):  # rate limit / transient server error: back off
                    time.sleep(2.0 * (i + 1))
                    err = PublicError(f"{path}: {d.get('retMsg')}")
                    continue
                raise PublicError(f"{path} {params}: retCode {d.get('retCode')} {d.get('retMsg')}")
            except PublicError:
                raise
            except Exception as e:  # noqa: BLE001 - network: retry
                err = e
                time.sleep(1.0 * (i + 1))
        raise PublicError(f"{path} {params}: failed after {self.attempts} attempts: {err}")


def _windows(start_ms: int, end_ms: int, step_min: int = 1000) -> list[tuple[int, int]]:
    out, s = [], start_ms - start_ms % MIN_MS
    while s <= end_ms:
        e = min(s + (step_min - 1) * MIN_MS, end_ms)
        out.append((s, e))
        s = e + MIN_MS
    return out


def klines(rest: Rest, symbol: str, kind: str, start_ms: int, end_ms: int, category: str = "linear",
           workers: int = 2) -> pl.DataFrame:
    """1 m klines over [start_ms, end_ms] (minute open times). kind in last / mark / index / premium. Sorted, deduplicated."""
    path = KLINE_PATH[kind]
    if category == "spot" and kind != "last":
        raise ValueError("spot has last-price klines only")

    cols = ["ts", "o", "h", "l", "c", "vol", "turnover"] if kind == "last" else ["ts", "o", "h", "l", "c"]
    schema = {c: (pl.Int64 if c == "ts" else pl.Float64) for c in cols}

    def one(w):
        r = rest.get(path, category=category, symbol=symbol, interval="1", start=w[0], end=w[1], limit=1000)
        rows = r.get("list", [])
        if not rows:
            return None
        a = np.array([x[:len(cols)] for x in rows], dtype=float)  # one window -> numbers at once (memory)
        return pl.DataFrame({c: (a[:, i].astype(np.int64) if c == "ts" else a[:, i]) for i, c in enumerate(cols)},
                            schema=schema)

    wins = _windows(start_ms, end_ms)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        parts = [p for p in ex.map(one, wins) if p is not None]
    if not parts:
        return pl.DataFrame(schema=schema)
    return pl.concat(parts).unique("ts").sort("ts")


def funding(rest: Rest, symbol: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Settled funding prints (ts ms, rate as a fraction) in [start_ms, end_ms]."""
    rows, end = [], end_ms
    while True:
        r = rest.get("/v5/market/funding/history", category="linear", symbol=symbol, startTime=start_ms, endTime=end,
                     limit=200)
        lst = r.get("list", [])
        if not lst:
            break
        rows += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in lst]
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if oldest <= start_ms or len(lst) < 200:
            break
        end = oldest - 1
    if not rows:
        return pl.DataFrame(schema={"ts": pl.Int64, "rate": pl.Float64})
    return pl.DataFrame(rows, schema={"ts": pl.Int64, "rate": pl.Float64}, orient="row").unique("ts").sort("ts")


def open_interest(rest: Rest, symbol: str, start_ms: int, end_ms: int, interval: str = "1h") -> pl.DataFrame:
    rows, cursor = [], None
    while True:
        r = rest.get("/v5/market/open-interest", category="linear", symbol=symbol, intervalTime=interval,
                     startTime=start_ms, endTime=end_ms, limit=200, cursor=cursor)
        lst = r.get("list", [])
        rows += [(int(x["timestamp"]), float(x["openInterest"])) for x in lst]
        cursor = r.get("nextPageCursor")
        if not lst or not cursor:
            break
    if not rows:
        return pl.DataFrame(schema={"ts": pl.Int64, "oi": pl.Float64})
    return pl.DataFrame(rows, schema={"ts": pl.Int64, "oi": pl.Float64}, orient="row").unique("ts").sort("ts")


def delivery_price(rest: Rest, symbol: str) -> tuple[int, float] | None:
    r = rest.get("/v5/market/delivery-price", category="linear", symbol=symbol, limit=10)
    for x in r.get("list", []):
        if x.get("symbol") == symbol:
            return int(x["deliveryTime"]), float(x["deliveryPrice"])
    return None


# ----------------------------------------------------------------------------------------------- gold session calendar
def gold_open(ts_ms: np.ndarray) -> np.ndarray:
    """True where the gold market is open by the calendar: Sun 18:00 ET .. Fri 17:00 ET, minus the daily 17:00-18:00 ET
    break. ts_ms are minute open times (UTC ms). Holidays are handled by the stale-index flag, not here."""
    s = pl.Series("ts", np.asarray(ts_ms, dtype=np.int64)).cast(pl.Datetime("ms", "UTC")).dt.convert_time_zone(
        "America/New_York")
    wd = s.dt.weekday().cast(pl.Int32).to_numpy()  # Mon = 1 .. Sun = 7
    hm = (s.dt.hour().cast(pl.Int32) * 60 + s.dt.minute().cast(pl.Int32)).to_numpy()
    brk = (hm >= 17 * 60) & (hm < 18 * 60)
    closed = (wd == 6) | ((wd == 5) & (hm >= 17 * 60)) | ((wd == 7) & (hm < 18 * 60)) | brk
    return ~closed


def ny_parts(ts_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(weekday Mon=1..Sun=7, minute of day, session-day id) in New York time. The session day starts at 18:00 ET and
    is labelled by the calendar date of its close (so Sunday 18:00 ET belongs to Monday's session)."""
    s = pl.Series("ts", np.asarray(ts_ms, dtype=np.int64)).cast(pl.Datetime("ms", "UTC")).dt.convert_time_zone(
        "America/New_York")
    wd = s.dt.weekday().cast(pl.Int32).to_numpy()
    hm = (s.dt.hour().cast(pl.Int32) * 60 + s.dt.minute().cast(pl.Int32)).to_numpy()
    shifted = (s + timedelta(hours=6)).dt.date()  # 18:00 ET -> next calendar day
    sday = shifted.cast(pl.Int32).to_numpy()
    return wd, hm, sday


def stale_runs(x: np.ndarray, min_len: int = 30) -> np.ndarray:
    """True for points inside a run of >= min_len consecutive equal values (the run includes its first point)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    same = np.concatenate([[False], x[1:] == x[:-1]])
    start = 0
    for i in range(1, n + 1):
        if i == n or not same[i]:
            if i - start >= min_len:
                out[start:i] = True
            start = i
    return out


# ------------------------------------------------------------------------------------------------------ execution
@dataclass
class Fill:
    t: int          # index of the minute whose close / trade-through filled the order
    px: float
    maker: bool


def maker_first(o_h: np.ndarray, o_l: np.ndarray, c: np.ndarray, t: int, side: int, window: int = 5,
                limit_px: float | None = None) -> Fill | None:
    """Registered 1 m maker-first fill of one leg: a limit at the minute-t close (or limit_px); a buy (side +1) fills in
    minute k in t+1..t+window if low[k] < L, a sell if high[k] > L. Returns None if unfilled (caller decides fallback)."""
    L = c[t] if limit_px is None else limit_px
    n = len(c)
    for k in range(t + 1, min(t + window, n - 1) + 1):
        if side > 0 and o_l[k] < L:
            return Fill(k, L, True)
        if side < 0 and o_h[k] > L:
            return Fill(k, L, True)
    return None


@dataclass
class Leg:
    sym: str
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray


@dataclass
class Trade:
    side: int                 # +1 long the spread (long A, short B), -1 short
    t_sig: int
    t_in: int
    t_out: int
    px_in: tuple[float, float]
    px_out: tuple[float, float]
    makers_in: tuple[bool, bool]
    makers_out: tuple[bool, bool]
    gross: float = 0.0
    fees: float = 0.0
    fund: float = 0.0
    net: float = 0.0
    reason: str = ""
    extra: dict = field(default_factory=dict)


def two_leg_fill(A: Leg, B: Leg, t: int, side: int, mode: str = "maker_first", window: int = 5) -> tuple | None:
    """Fill both legs of a spread order signalled at minute t. side = +1 buys A / sells B. Returns
    (t_done, (pxA, pxB), (makerA, makerB)) or None if neither leg filled (skip and re-arm)."""
    n = len(A.c)
    if mode == "taker":
        k = min(t + 1, n - 1)
        return k, (A.c[k], B.c[k]), (False, False)
    fa = maker_first(A.h, A.l, A.c, t, side, window)
    fb = maker_first(B.h, B.l, B.c, t, -side, window)
    if fa is None and fb is None:
        return None
    k = min(t + window, n - 1)
    pa, ma, ta = (fa.px, True, fa.t) if fa else (A.c[k], False, k)
    pb, mb, tb = (fb.px, True, fb.t) if fb else (B.c[k], False, k)
    return max(ta, tb), (pa, pb), (ma, mb)


def two_leg_exit(A: Leg, B: Leg, t: int, side: int, mode: str = "maker_first", window: int = 5) -> tuple:
    """Exit a spread position (side as entered) signalled at minute t: maker-first, unfilled legs taken at t+window."""
    n = len(A.c)
    if mode == "taker":
        k = min(t + 1, n - 1)
        return k, (A.c[k], B.c[k]), (False, False)
    fa = maker_first(A.h, A.l, A.c, t, -side, window)
    fb = maker_first(B.h, B.l, B.c, t, side, window)
    k = min(t + window, n - 1)
    pa, ma, ta = (fa.px, True, fa.t) if fa else (A.c[k], False, k)
    pb, mb, tb = (fb.px, True, fb.t) if fb else (B.c[k], False, k)
    return max(ta, tb), (pa, pb), (ma, mb)


def fee_bp(sym: str, maker: bool, maker_override: dict | None = None, taker_override: dict | None = None,
           half_spread_bp: float = 0.0) -> float:
    if maker:
        return (maker_override or MAKER).get(sym, 2.0)
    return (taker_override or TAKER).get(sym, 5.5) + half_spread_bp


def funding_bp(ts_ms: np.ndarray, rates: dict[int, float], t_in: int, t_out: int) -> float:
    """Sum of settled funding (bp) over prints in (ts[t_in], ts[t_out]] for a LONG position (pays a positive rate)."""
    a, b = ts_ms[t_in], ts_ms[t_out]
    return -sum(r * 1e4 for k, r in rates.items() if a < k <= b)


def trade_pnl(tr: Trade, A: Leg, B: Leg, ts_ms: np.ndarray, fundA: dict[int, float], fundB: dict[int, float],
              maker_ov: dict | None = None, taker_ov: dict | None = None, half_spread: dict | None = None) -> Trade:
    hs = half_spread or {}
    gA = 1e4 * math.log(tr.px_out[0] / tr.px_in[0])
    gB = 1e4 * math.log(tr.px_out[1] / tr.px_in[1])
    tr.gross = tr.side * (gA - gB)
    tr.fees = (fee_bp(A.sym, tr.makers_in[0], maker_ov, taker_ov, hs.get(A.sym, 0.0))
               + fee_bp(B.sym, tr.makers_in[1], maker_ov, taker_ov, hs.get(B.sym, 0.0))
               + fee_bp(A.sym, tr.makers_out[0], maker_ov, taker_ov, hs.get(A.sym, 0.0))
               + fee_bp(B.sym, tr.makers_out[1], maker_ov, taker_ov, hs.get(B.sym, 0.0)))
    # long A pays A's funding when side=+1; short B receives B's funding
    fa = funding_bp(ts_ms, fundA, tr.t_in, tr.t_out)
    fb = funding_bp(ts_ms, fundB, tr.t_in, tr.t_out)
    tr.fund = tr.side * (fa - fb)
    tr.net = tr.gross - tr.fees + tr.fund
    return tr


def trailing_mean_sd(x: np.ndarray, valid: np.ndarray, window: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of x over the last `window` valid points up to and including each valid point (point in time).
    Non-valid points get NaN. O(n) via cumulative sums over the compressed valid series."""
    n = len(x)
    m = np.full(n, np.nan)
    s = np.full(n, np.nan)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return m, s
    v = x[idx].astype(float)
    c1 = np.concatenate([[0.0], np.cumsum(v)])
    c2 = np.concatenate([[0.0], np.cumsum(v * v)])
    j = np.arange(1, len(v) + 1)
    lo = np.maximum(0, j - window)
    cnt = j - lo
    mu = (c1[j] - c1[lo]) / cnt
    var = np.maximum((c2[j] - c2[lo]) / cnt - mu * mu, 0.0) * cnt / np.maximum(cnt - 1, 1)
    ok = cnt >= min_n
    m[idx[ok]] = mu[ok]
    s[idx[ok]] = np.sqrt(var[ok])
    return m, s


def simulate_spread_rule(ts: np.ndarray, A: Leg, B: Leg, valid: np.ndarray, *, window: int = 1440, min_n: int = 720,
                         z_in: float = 2.0, hurdle: float = 12.25, max_hold: int = 1440, z_stop: float | None = None,
                         mode: str = "maker_first", entry_allowed: np.ndarray | None = None,
                         fundA: dict | None = None, fundB: dict | None = None, **pnl_kw) -> list[Trade]:
    """The registered H-XG-2 rule. Signals and exits are evaluated on valid minutes only; max_hold counts valid minutes."""
    s = 1e4 * np.log(A.c / B.c)
    m, sd = trailing_mean_sd(s, valid, window, min_n)
    z = (s - m) / sd
    vidx = np.flatnonzero(valid)
    pos_in_valid = np.full(len(s), -1)
    pos_in_valid[vidx] = np.arange(len(vidx))
    trades: list[Trade] = []
    i = 0
    n = len(s)
    allowed = entry_allowed if entry_allowed is not None else np.ones(n, dtype=bool)
    while i < len(vidx):
        t = vidx[i]
        if not (np.isfinite(z[t]) and allowed[t] and abs(z[t]) >= z_in and abs(s[t] - m[t]) >= hurdle):
            i += 1
            continue
        side = -1 if z[t] > 0 else 1
        f = two_leg_fill(A, B, t, side, mode)
        if f is None:
            i += 1
            continue
        t_in, px_in, mk_in = f
        # exit search from the first valid minute after the fill
        j = np.searchsorted(vidx, t_in, side="right")
        start_v = pos_in_valid[vidx[j]] if j < len(vidx) else len(vidx)
        reason, t_exit_sig = "end", None
        k = j
        while k < len(vidx):
            u = vidx[k]
            dev = s[u] - m[u]
            if np.isfinite(dev) and side * dev >= 0:  # s - m changed sign (or hit 0) relative to the entry deviation
                reason, t_exit_sig = "revert", u
                break
            if z_stop is not None and np.isfinite(z[u]) and abs(z[u]) >= z_stop and np.sign(z[u]) == -side:
                reason, t_exit_sig = "stop", u
                break
            if pos_in_valid[u] - start_v >= max_hold:
                reason, t_exit_sig = "time", u
                break
            k += 1
        if t_exit_sig is None:
            break  # open at the end of the data: not counted
        t_out, px_out, mk_out = two_leg_exit(A, B, t_exit_sig, side, mode)
        tr = Trade(side, t, t_in, t_out, px_in, px_out, mk_in, mk_out, reason=reason)
        trades.append(trade_pnl(tr, A, B, ts, fundA or {}, fundB or {}, **pnl_kw))
        i = np.searchsorted(vidx, t_out, side="right")
    return trades


# ------------------------------------------------------------------------------------------------------ inference
def cluster_boot_mean(x: np.ndarray, clusters: np.ndarray, B: int = 4000, seed: int = SEED) -> dict:
    """Cluster bootstrap of the mean (ratio of sums over resampled clusters). One-sided p for mean > 0."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "lo95": float("nan"), "hi95": float("nan"), "p_gt0": float("nan"),
                "p_lt0": float("nan"), "clusters": 0}
    cl = np.asarray(clusters)
    u, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=x, minlength=len(u))
    cnts = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(u), size=(B, len(u)))
    bm = sums[draws].sum(1) / cnts[draws].sum(1)
    return {"n": int(len(x)), "clusters": int(len(u)), "mean": float(x.mean()), "lo95": float(np.quantile(bm, 0.05)),
            "hi95": float(np.quantile(bm, 0.95)), "p_gt0": float((1 + (bm <= 0).sum()) / (B + 1)),
            "p_lt0": float((1 + (bm >= 0).sum()) / (B + 1))}


def cluster_boot_ratio(num: np.ndarray, den: np.ndarray, clusters: np.ndarray, B: int = 4000, seed: int = SEED,
                       null: float = 0.5) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0:
        return {"n": 0, "ratio": float("nan")}
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(u))
    sd = np.bincount(inv, weights=den, minlength=len(u))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(u), size=(B, len(u)))
    with np.errstate(divide="ignore", invalid="ignore"):
        br = sn[draws].sum(1) / sd[draws].sum(1)
    br = br[np.isfinite(br)]
    r = float(num.sum() / den.sum()) if den.sum() != 0 else float("nan")
    return {"n": int(len(num)), "clusters": int(len(u)), "ratio": r, "lo95": float(np.quantile(br, 0.05)),
            "hi95": float(np.quantile(br, 0.95)), "p_gt": float((1 + (br <= null).sum()) / (len(br) + 1)),
            "p_lt": float((1 + (br >= null).sum()) / (len(br) + 1))}


def nw_mean_test(x: np.ndarray, lags: int) -> dict:
    """Mean with a Newey-West (Bartlett) SE; t with Student-t(n-1) one-sided p-values."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float("nan")}
    e = x - x.mean()
    g0 = e @ e / n
    v = g0
    L = min(lags, n - 1)
    for k in range(1, L + 1):
        w = 1 - k / (L + 1)
        v += 2 * w * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0) / n)
    t = x.mean() / se if se > 0 else float("nan")
    return {"n": n, "mean": float(x.mean()), "se": se, "t": t, "p_gt0": float(stats.t.sf(t, n - 1)),
            "p_lt0": float(stats.t.cdf(t, n - 1)), "lags": L}


def adf_kpss(x: np.ndarray, maxlag: int = 24, trend: bool = False) -> dict:
    import warnings
    from statsmodels.tsa.stattools import adfuller, kpss
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 50 or np.std(x) == 0:
        return {"n": len(x), "ok": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(x, maxlag=maxlag, regression="ct" if trend else "c", autolag="AIC")
        k = kpss(x, regression="ct" if trend else "c", nlags="auto")
    return {"n": len(x), "ok": True, "adf_stat": float(a[0]), "adf_p": float(a[1]), "kpss_stat": float(k[0]),
            "kpss_p": float(k[1]), "pass": bool(a[1] < 0.05 and k[1] >= 0.05)}


def ar1_fe(x: np.ndarray, groups: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Pooled AR(1) coefficient with group (day) fixed effects. Returns (phi, y, ylag) arrays of demeaned pairs."""
    x = np.asarray(x, float)
    g = np.asarray(groups)
    same = np.concatenate([[False], g[1:] == g[:-1]]) & np.isfinite(x) & np.concatenate([[False], np.isfinite(x[:-1])])
    y, yl, gg = x[same], np.concatenate([[np.nan], x[:-1]])[same], g[same]
    df = pl.DataFrame({"g": gg, "y": y, "yl": yl})
    df = df.with_columns((pl.col("y") - pl.col("y").mean().over("g")).alias("yd"),
                         (pl.col("yl") - pl.col("yl").mean().over("g")).alias("yld"))
    yd, yld = df["yd"].to_numpy(), df["yld"].to_numpy()
    phi = float((yd @ yld) / (yld @ yld)) if (yld @ yld) > 0 else float("nan")
    return phi, yd, yld, df["g"].to_numpy()


def half_life(phi: float, step_min: float) -> float:
    if not np.isfinite(phi) or phi <= 0:
        return 0.0 if np.isfinite(phi) else float("nan")
    if phi >= 1:
        return float("inf")
    return step_min * math.log(0.5) / math.log(phi)


def ar1_halflife_boot(x: np.ndarray, groups: np.ndarray, step_min: float, block: int = 1, B: int = 2000,
                      seed: int = SEED) -> dict:
    phi, yd, yld, g = ar1_fe(x, groups)
    u, inv = np.unique(g, return_inverse=True)
    num = np.bincount(inv, weights=yd * yld, minlength=len(u))
    den = np.bincount(inv, weights=yld * yld, minlength=len(u))
    rng = np.random.default_rng(seed)
    nb = len(u)
    draws = rng.integers(0, nb, size=(B, nb))
    phis = num[draws].sum(1) / den[draws].sum(1)
    hls = np.array([half_life(p, step_min) for p in phis])
    return {"phi": phi, "half_life_min": half_life(phi, step_min), "hl_lo95": float(np.quantile(hls, 0.05)),
            "hl_hi95": float(np.quantile(hls, 0.95)), "days": int(nb)}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(((k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out, running, stop = {}, 0.0, False
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        rej = (not stop) and p <= alpha / (m - i)
        if not rej:
            stop = True
        out[k] = {"p": p, "p_holm": running, "reject": rej}
    for k, v in pvals.items():
        if k not in out:
            out[k] = {"p": v, "p_holm": None, "reject": False}
    return out


def bh(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(((k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev = 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        prev = min(prev, p * m / (i + 1))
        adj[k] = prev
    return {k: {"p": v, "p_bh": adj.get(k), "reject": bool(adj.get(k) is not None and adj[k] <= alpha)}
            for k, v in pvals.items()}


def segment_of(ts_ms: int | np.ndarray) -> np.ndarray | str:
    a = np.asarray(ts_ms)
    seg = np.where(a < CUTOFF_MS, "llm_in_sample", np.where(a < FORWARD_MS, "clean_holdout", "forward"))
    return seg if a.ndim else str(seg)


def binom_p_gt(k: int, n: int, p0: float = 0.5) -> float:
    from scipy import stats
    return float(stats.binom.sf(k - 1, n, p0)) if n else float("nan")


def binom_p_lt(k: int, n: int, p0: float = 0.5) -> float:
    from scipy import stats
    return float(stats.binom.cdf(k, n, p0)) if n else float("nan")


def utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M")


def day_of(ts_ms: np.ndarray) -> np.ndarray:
    return (np.asarray(ts_ms, dtype=np.int64) // 86_400_000).astype(np.int64)
