"""LQ2: estimated liquidation heatmap for every liquid Bybit USDT crypto perp (v2), calibration and validation.

Map model (descriptive; registered as H-LQ2-1..5 in research/hypotheses.yaml, design in the 2026-11-29 diary):
  - every hourly rise of singleOpenInterest (one side) opens a long AND a short of that size at the hour's typical price
    (H + L + C) / 3, spread over a leverage mix on the fixed grid GRID (weight above the symbol's maxLeverage moves to it);
  - long liq = E (1 - 1/L + mmr), short liq = E (1 + 1/L - mmr), mmr = the symbol's lowest risk tier;
  - a lot is removed (liquidated) in the first later hour whose low (long) / high (short) trades through its liq price;
  - an hourly fall of OI shrinks every open lot pro rata.
The simulation keeps lots per leverage bucket UNWEIGHTED, so modeled liquidations are linear in the mix:
m(s, h, side) = sum_L w_L X_L(s, h, side). Public REST data only (no keys, no orders).
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

API = "https://api.bybit.com/v5/market"
HOUR = 3_600_000
DAY = 24 * HOUR
GRID = np.array([2, 5, 10, 20, 25, 50, 75, 100], dtype=float)
ASSUMED = np.array([0.0, 0.10, 0.30, 0.25, 0.15, 0.15, 0.0, 0.05])     # v1 mix on GRID
TWEEDIE_P = 1.5
LOGBIN = 0.0025                                                          # 0.25% log-price bins for the tests
EXCLUDE = {"SPYUSDT"}
NON_CRYPTO_TYPES = {"innovation", "stock", "etf", "commodity", "forex"}


# ---------------------------------------------------------------- public REST

def get(path: str, params: dict, tries: int = 6) -> dict:
    q = "&".join(f"{k}={v}" for k, v in params.items() if v is not None and v != "")
    url = f"{API}/{path}?{q}"
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ai-trader-research/lq2"})
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.loads(r.read().decode("utf-8"))
            if d.get("retCode") == 0:
                return d["result"]
            if d.get("retCode") in (10006, 10018):        # rate limit
                time.sleep(2.0 * (i + 1))
                continue
            raise RuntimeError(f"{path}: {d.get('retCode')} {d.get('retMsg')}")
        except RuntimeError:
            raise
        except Exception:
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET failed: {path} {params.get('symbol', '')}")


def universe(min_turnover: float = 20e6, rule: str = "24h") -> list[dict]:
    """Bybit linear USDT crypto perps: Trading, not innovation / TradFi, no SPYUSDT, and liquid:
    rule '24h' (registered, H-LQ2): 24h turnover >= min_turnover; rule '7d' (display universe): max(24h turnover, mean
    daily turnover of the last 7 complete UTC days) >= min_turnover, so a quiet weekend does not drop names."""
    inst, cur = [], ""
    while True:
        r = get("instruments-info", {"category": "linear", "limit": 1000, "cursor": cur})
        inst += r["list"]
        cur = r.get("nextPageCursor") or ""
        if not cur:
            break
    tick = {t["symbol"]: t for t in get("tickers", {"category": "linear"})["list"]}
    out = []
    for x in inst:
        s = x["symbol"]
        if (x.get("contractType") != "LinearPerpetual" or x.get("status") != "Trading" or x.get("quoteCoin") != "USDT"
                or x.get("settleCoin") != "USDT" or s in EXCLUDE or (x.get("symbolType") or "").lower() in NON_CRYPTO_TYPES
                or (x.get("symbolType") or "") != ""):
            continue
        t = tick.get(s)
        if not t or float(t.get("turnover24h") or 0) < (min_turnover if rule == "24h" else min_turnover / 5):
            continue
        out.append({"symbol": s, "turnover24h": float(t["turnover24h"]), "last": float(t["lastPrice"]),
                    "max_lev_filter": float(x["leverageFilter"]["maxLeverage"]), "launch_ms": int(x.get("launchTime") or 0),
                    "tick": float(x["priceFilter"]["tickSize"])})

    def risk(u: dict) -> dict:
        tiers = get("risk-limit", {"category": "linear", "symbol": u["symbol"]})["list"]
        low = next((t for t in tiers if int(t.get("isLowestRisk") or 0) == 1), None) or min(tiers, key=lambda t: float(t["riskLimitValue"]))
        u["mmr"], u["max_lev"] = float(low["maintenanceMargin"]), float(low["maxLeverage"])
        return u

    def avg7(u: dict) -> dict:
        day0 = int(time.time() * 1000) // DAY * DAY
        r = get("kline", {"category": "linear", "symbol": u["symbol"], "interval": "D", "start": day0 - 7 * DAY, "end": day0 - 1, "limit": 8})
        vals = [float(k[6]) for k in r["list"] if day0 - 7 * DAY <= int(k[0]) < day0]
        u["turnover7d_avg"] = sum(vals) / len(vals) if vals else 0.0
        return u

    with ThreadPoolExecutor(4) as ex:
        if rule == "7d":
            out = list(ex.map(avg7, out))
            out = [u for u in out if max(u["turnover24h"], u["turnover7d_avg"]) >= min_turnover]
        out = list(ex.map(risk, out))
    for u in out:
        u["rule"] = rule
    return sorted(out, key=lambda u: -max(u["turnover24h"], u.get("turnover7d_avg", 0.0)))


def _backwards(path: str, params: dict, start: int, end: int, limit: int, key_ts: str) -> list[dict]:
    """Page backwards by endTime (robust for open-interest / account-ratio)."""
    rows, e = {}, end
    for _ in range(400):
        r = get(path, {**params, "startTime": start, "endTime": e, "limit": limit})
        lst = r.get("list") or []
        if not lst:
            break
        for x in lst:
            rows[int(x[key_ts])] = x
        oldest = min(int(x[key_ts]) for x in lst)
        if oldest <= start or len(lst) < limit:
            break
        e = oldest - 1
    return [rows[k] for k in sorted(rows)]


def fetch_symbol(sym: str, start: int, end: int) -> dict[str, np.ndarray]:
    """Hourly klines (complete hours in [start, end)), singleOpenInterest at each hour end and the account buy ratio."""
    kl: dict[int, list] = {}
    t = start
    while t < end:
        r = get("kline", {"category": "linear", "symbol": sym, "interval": 60, "start": t, "end": min(end, t + 999 * HOUR), "limit": 1000})
        for k in r["list"]:
            kl[int(k[0])] = k
        t += 1000 * HOUR
    ts = np.array(sorted(k for k in kl if k + HOUR <= end), dtype=np.int64)
    if ts.size == 0:
        return {}
    ar = np.array([[float(v) for v in kl[k][1:7]] for k in ts])
    oi_rows = _backwards("open-interest", {"category": "linear", "symbol": sym, "intervalTime": "1h"}, start, end, 200, "timestamp")
    oi = {int(x["timestamp"]): float(x.get("singleOpenInterest") or float(x["openInterest"]) / 2) for x in oi_rows}
    try:
        br = _backwards("account-ratio", {"category": "linear", "symbol": sym, "period": "1h"}, start, end, 500, "timestamp")
        buy = {int(x["timestamp"]): float(x["buyRatio"]) for x in br}
    except RuntimeError:
        buy = {}
    oi_end = np.array([oi.get(int(k) + HOUR, np.nan) for k in ts])
    buy_end = np.array([buy.get(int(k) + HOUR, buy.get(int(k), np.nan)) for k in ts])
    return {"ts": ts, "open": ar[:, 0], "high": ar[:, 1], "low": ar[:, 2], "close": ar[:, 3], "turnover": ar[:, 5],
            "oi": oi_end, "buy": buy_end}


def load_cached(sym: str, cache: Path, start: int, end: int) -> dict[str, np.ndarray]:
    """Cache per symbol as .npz; refetch only the tail (last 3 h re-read so revised last values are replaced)."""
    p = cache / f"{sym}.npz"
    old = None
    if p.is_file():
        z = np.load(p)
        old = {k: z[k] for k in z.files}
        if old["ts"].size == 0 or old["ts"][0] > start + DAY:
            old = None
    if old is None:
        new = fetch_symbol(sym, start, end)
    else:
        t0 = int(old["ts"][-1]) - 3 * HOUR
        tail = fetch_symbol(sym, t0, end)
        if tail:
            keep = old["ts"] < tail["ts"][0]
            new = {k: np.concatenate([old[k][keep], tail[k]]) for k in old}
        else:
            new = old
    if not new:
        return {}
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **new)
    keep = new["ts"] >= start
    return {k: v[keep] for k, v in new.items()}


# ---------------------------------------------------------------- simulation

@dataclass
class SimResult:
    X: np.ndarray            # [n_hours, n_buckets, 2] liquidated notional (USD) per hour, unweighted bucket, side (0 long, 1 short)
    lots_end: dict = field(default_factory=dict)


def lev_eff(max_lev: float) -> np.ndarray:
    return np.minimum(GRID, max(1.0, max_lev))


def simulate(d: dict[str, np.ndarray], mmr: float, max_lev: float, gamma: float = 0.0,
             hook: Callable[[int, tuple, tuple], None] | None = None, hook_at: np.ndarray | None = None,
             prune: float = 1e-7, liq_out: list | None = None) -> SimResult:
    """Run the lot model hour by hour. hook(i, long_state, short_state) is called at the START of hour i for i in hook_at
    (state = (coins, liq_price, bucket)) and once at the end with i = n (state after the last hour). If liq_out is a list,
    every liquidated batch is appended as (hour index, side, buckets, liq prices, notional USD) for level matching."""
    n, nb = d["ts"].size, GRID.size
    lev = lev_eff(max_lev)
    X = np.zeros((n, nb, 2))
    lc, lp, lb = np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    sc, sp, sb = np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    hi, lo, cl, oi, buy = d["high"], d["low"], d["close"], d["oi"], d["buy"]
    tp = (hi + lo + cl) / 3
    want = np.zeros(n + 1, dtype=bool)
    if hook is not None and hook_at is not None:
        want[np.asarray(hook_at, dtype=np.int64)] = True
    prev = np.nan
    bidx = np.arange(nb)
    for i in range(n):
        if want[i]:
            hook(i, (lc, lp, lb), (sc, sp, sb))
        if lc.size:
            hit = lp >= lo[i]
            if hit.any():
                X[i, :, 0] = np.bincount(lb[hit], weights=lc[hit] * lp[hit], minlength=nb)
                if liq_out is not None:
                    liq_out.append((i, 0, lb[hit], lp[hit], lc[hit] * lp[hit]))
                lc, lp, lb = lc[~hit], lp[~hit], lb[~hit]
        if sc.size:
            hit = sp <= hi[i]
            if hit.any():
                X[i, :, 1] = np.bincount(sb[hit], weights=sc[hit] * sp[hit], minlength=nb)
                if liq_out is not None:
                    liq_out.append((i, 1, sb[hit], sp[hit], sc[hit] * sp[hit]))
                sc, sp, sb = sc[~hit], sp[~hit], sb[~hit]
        cur = oi[i]
        if np.isfinite(cur) and np.isfinite(prev):
            dd = cur - prev
            if dd > 0:
                fl = fs = 1.0
                if gamma and np.isfinite(buy[i]):
                    fl, fs = (2 * buy[i]) ** gamma, (2 * (1 - buy[i])) ** gamma
                e = tp[i]
                lc = np.concatenate([lc, np.full(nb, dd * fl)])
                lp = np.concatenate([lp, e * (1 - 1 / lev + mmr)])
                lb = np.concatenate([lb, bidx])
                sc = np.concatenate([sc, np.full(nb, dd * fs)])
                sp = np.concatenate([sp, e * (1 + 1 / lev - mmr)])
                sb = np.concatenate([sb, bidx])
            elif dd < 0 and prev > 0:
                f = max(cur / prev, 0.0)
                lc, sc = lc * f, sc * f
            if (i & 63) == 0 and cur > 0:
                k = lc > prune * cur
                lc, lp, lb = lc[k], lp[k], lb[k]
                k = sc > prune * cur
                sc, sp, sb = sc[k], sp[k], sb[k]
        if np.isfinite(cur):
            prev = cur
    if hook is not None:
        hook(n, (lc, lp, lb), (sc, sp, sb))
    return SimResult(X=X)


def weights_on_grid(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, float), 0, None)
    return w / w.sum()


def hist_state(state: tuple, w: np.ndarray, edges: np.ndarray, scale: float = 1.0) -> np.ndarray:
    c, p, b = state
    if c.size == 0:
        return np.zeros(edges.size - 1)
    return np.histogram(p, bins=edges, weights=c * p * w[b] * scale)[0]


# ---------------------------------------------------------------- count model (calibration)

def tweedie_dev(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Unit Tweedie deviance for p = 1.5: 4 (sqrt(mu) - sqrt(y))^2 / sqrt(mu)."""
    mu = np.maximum(mu, 1e-12)
    return 4.0 * (np.sqrt(mu) - np.sqrt(y)) ** 2 / np.sqrt(mu)


def _dmu(y, mu):
    mu = np.maximum(mu, 1e-12)
    return 2.0 * mu ** -1.5 * (mu - y)


def poisson_dev(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Unit Poisson (quasi-likelihood) deviance 2 (y ln(y / mu) - (y - mu)); y may be non-integer (normalised notional)."""
    mu = np.maximum(mu, 1e-12)
    yl = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return 2.0 * (yl - (y - mu))


def _dmu_pois(y, mu):
    mu = np.maximum(mu, 1e-12)
    return 2.0 * (1.0 - y / mu)


LOSSES = {"tweedie": (tweedie_dev, _dmu), "poisson": (poisson_dev, _dmu_pois)}


@dataclass
class SymData:
    sym: str
    y: np.ndarray        # [n, 2] normalised recorded notional
    X: np.ndarray        # [n, nb, 2] normalised modeled per bucket
    c: np.ndarray        # [n] coverage
    e: np.ndarray        # [n, 2] excursion (move-only benchmark)
    hour: np.ndarray     # [n] hour start ms
    norm: float


def fit_symbol_ab(m: np.ndarray, y: np.ndarray, c: np.ndarray, loss: str = "tweedie") -> tuple[float, float]:
    """Per-symbol k, b for mu = c (k m + b) on fixed m (Tweedie p = 1.5 or Poisson deviance), via L-BFGS-B in logs."""
    from scipy.optimize import minimize
    dev, dmu = LOSSES[loss]
    cc = np.repeat(c, m.shape[1]) if m.ndim == 2 else c
    m, y = m.ravel(), y.ravel()

    def f(th):
        k, b = np.exp(th)
        mu = cc * (k * m + b)
        g = dmu(y, mu) * cc
        return dev(y, mu).sum(), np.array([(g * m).sum() * k, g.sum() * b])

    best = None
    for th0 in ([0.0, math.log(0.1)], [math.log(0.1), math.log(0.5)], [math.log(3.0), math.log(0.05)]):
        r = minimize(f, np.array(th0), jac=True, method="L-BFGS-B", bounds=[(-25, 12), (-25, 5)])
        if best is None or r.fun < best.fun:
            best = r
    return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


def fit_pooled(data: list[SymData], w0: np.ndarray, iters: int = 400, loss: str = "tweedie",
               ab_init: list[tuple[float, float]] | None = None) -> tuple[np.ndarray, dict[str, tuple[float, float]], float]:
    """Joint fit of the pooled mix (softmax on GRID) and per-symbol (k_s, b_s). Returns w, params, FIT loss.
    loss 'tweedie' (hour-side units, H-LQ2-1..3) or 'poisson' (level-matched refit cells, H-LQ2-6). Params are keyed by
    symbol (a symbol repeated in a bootstrap sample keeps its last entry)."""
    from scipy.optimize import minimize
    dev, dmu = LOSSES[loss]
    nb, S = GRID.size, len(data)
    ab0 = ab_init or [fit_symbol_ab(np.einsum("hls,l->hs", sd.X, w0), sd.y, sd.c, loss) for sd in data]
    th0 = np.concatenate([np.log(np.maximum(w0, 1e-4)), np.log([a for a, _ in ab0]), np.log([b for _, b in ab0])])

    def f(th):
        z = th[:nb]
        w = np.exp(z - z.max())
        w /= w.sum()
        tot, gz, ga, gb = 0.0, np.zeros(nb), np.zeros(S), np.zeros(S)
        for j, sd in enumerate(data):
            k, b = math.exp(th[nb + j]), math.exp(th[nb + S + j])
            m = np.einsum("hls,l->hs", sd.X, w)
            cc = sd.c[:, None]
            mu = cc * (k * m + b)
            tot += dev(sd.y, mu).sum()
            g = dmu(sd.y, mu) * cc                                  # d loss / d (k m + b)
            ga[j] = (g * m).sum() * k
            gb[j] = g.sum() * b
            gw = k * np.einsum("hs,hls->l", g, sd.X)                # d loss / d w
            gz += w * (gw - (gw * w).sum())
        return tot, np.concatenate([gz, ga, gb])

    bounds = [(-12, 12)] * nb + [(-25, 12)] * S + [(-25, 5)] * S
    r = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": iters})
    z = r.x[:nb]
    w = np.exp(z - z.max())
    w /= w.sum()
    params = {sd.sym: (float(math.exp(r.x[nb + j])), float(math.exp(r.x[nb + S + j]))) for j, sd in enumerate(data)}
    return w, params, float(r.fun)


def predict(sd: SymData, w: np.ndarray, k: float, b: float) -> np.ndarray:
    return sd.c[:, None] * (k * np.einsum("hls,l->hs", sd.X, w) + b)


# ---------------------------------------------------------------- level-matched refit (bankruptcy-price shift)

def bankrupt_factor(max_lev: float, mmr: float) -> tuple[np.ndarray, np.ndarray]:
    """Per grid bucket, bankruptcy price / liquidation (trigger) price for longs and shorts: the trigger E (1 -+ 1/L +- mmr)
    moved by the maintenance margin to E (1 -+ 1/L), the price Bybit's allLiquidation stream reports."""
    lev = lev_eff(max_lev)
    return (1 - 1 / lev) / (1 - 1 / lev + mmr), (1 + 1 / lev) / (1 + 1 / lev - mmr)


@dataclass
class Cells:
    """Level-matched refit cells of one symbol: (covered hour, side, 0.25% log-price bin) held in a SymData with a single
    'side' column (so fit_pooled / predict apply unchanged), plus the side and bin of every cell."""
    sd: SymData
    side: np.ndarray
    kbin: np.ndarray
    n_hours: int


def build_cells(sym: str, d: dict[str, np.ndarray], mmr: float, max_lev: float, liq: list, ev: list, cov: dict,
                t_from: int, t_to: int, cov_min: float = 0.9, max_bins: int = 2000) -> Cells | None:
    """Cells for hours in [t_from, t_to) with coverage >= cov_min. Each hour-side spans the bins of the hour's range
    (long: [low (1 - mmr) e^-LOGBIN, high]; short: [low, high (1 + mmr) e^LOGBIN]) widened to any bin holding modelled
    (lots liquidated in that hour, at their bankruptcy price) or recorded (stream price) mass. X [m, nb, 1] model USD per
    bucket, y [m, 1] recorded USD (both unnormalised)."""
    ts = d["ts"]
    nb = GRID.size
    fl, fs = bankrupt_factor(max_lev, mmr)
    i0, i1 = int(np.searchsorted(ts, t_from)), int(np.searchsorted(ts, t_to))
    mod: dict[tuple[int, int], tuple] = {}
    for i, side, b, lp, usd in liq:
        if not (i0 <= i < i1):
            continue
        pb = lp * (fl if side == 0 else fs)[b]
        ok = pb > 0
        mod[(i, side)] = (np.floor(np.log(pb[ok]) / LOGBIN).astype(np.int64), b[ok], usd[ok])
    pos = {int(t): j for j, t in enumerate(ts)}
    rec: dict[tuple[int, int], list] = {}
    for ms, side, p, usd in ev:
        j = pos.get(ms // HOUR * HOUR)
        if j is None or not (i0 <= j < i1) or p <= 0:
            continue
        rec.setdefault((j, side), []).append((math.floor(math.log(p) / LOGBIN), usd))
    Xs, ys, cs, hs, ss, ks = [], [], [], [], [], []
    nh = 0
    for j in range(i0, i1):
        c = cov.get(int(ts[j]), 0.0)
        if c < cov_min:
            continue
        nh += 1
        lo, hi = float(d["low"][j]), float(d["high"][j])
        for side in (0, 1):
            if side == 0:
                k0, k1 = math.floor(math.log(lo * (1 - mmr)) / LOGBIN) - 1, math.floor(math.log(hi) / LOGBIN)
            else:
                k0, k1 = math.floor(math.log(lo) / LOGBIN), math.floor(math.log(hi * (1 + mmr)) / LOGBIN) + 1
            m = mod.get((j, side))
            r = rec.get((j, side), [])
            if m is not None and m[0].size:
                k0, k1 = min(k0, int(m[0].min())), max(k1, int(m[0].max()))
            if r:
                k0, k1 = min(k0, min(x[0] for x in r)), max(k1, max(x[0] for x in r))
            K = k1 - k0 + 1
            if K > max_bins:
                continue
            X = np.zeros((K, nb))
            if m is not None and m[0].size:
                np.add.at(X, (m[0] - k0, m[1]), m[2])
            y = np.zeros(K)
            for kk, u in r:
                y[kk - k0] += u
            Xs.append(X)
            ys.append(y)
            cs.append(np.full(K, c))
            hs.append(np.full(K, int(ts[j]), dtype=np.int64))
            ss.append(np.full(K, side, dtype=np.int8))
            ks.append(np.arange(k0, k1 + 1, dtype=np.int64))
    if not Xs:
        return None
    y = np.concatenate(ys)[:, None]
    sd = SymData(sym=sym, y=y, X=np.concatenate(Xs)[:, :, None], c=np.concatenate(cs), e=np.zeros_like(y),
                 hour=np.concatenate(hs), norm=1.0)
    return Cells(sd=sd, side=np.concatenate(ss), kbin=np.concatenate(ks), n_hours=nh)


def cells_subset(cl: Cells, mask: np.ndarray, norm: float) -> SymData:
    sd = cl.sd
    return SymData(sym=sd.sym, y=sd.y[mask] / norm, X=sd.X[mask] / norm, c=sd.c[mask], e=sd.e[mask], hour=sd.hour[mask],
                   norm=norm)


# ---------------------------------------------------------------- tests

def dm_test(diff: np.ndarray, lag: int = 24) -> dict:
    """Diebold-Mariano on a loss-difference series (positive = second model better), NW HAC + HLN correction."""
    from scipy import stats
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    T = d.size
    if T < 10:
        return {"T": T, "stat": float("nan"), "p_one_sided": float("nan")}
    u = d - d.mean()
    lrv = u @ u / T
    for k in range(1, min(lag, T - 1) + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / T
    lrv = max(lrv, 1e-300)
    stat = d.mean() / math.sqrt(lrv / T)
    h = 1
    stat *= math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = float(1 - stats.t.cdf(stat, T - 1))
    return {"T": T, "mean_diff": float(d.mean()), "stat": float(stat), "p_one_sided": p, "p_opposite": float(stats.t.cdf(stat, T - 1))}


def block_boot_mean(vals: np.ndarray, days: np.ndarray, B: int = 4000, seed: int = 20261129) -> dict:
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    idx = {d: np.flatnonzero(days == d) for d in ud}
    sums = np.array([vals[idx[d]].sum() for d in ud])
    cnts = np.array([idx[d].size for d in ud])
    bs = np.empty(B)
    for i in range(B):
        pick = rng.integers(0, ud.size, ud.size)
        bs[i] = sums[pick].sum() / max(cnts[pick].sum(), 1)
    m = float(vals.mean()) if vals.size else float("nan")
    return {"mean": m, "n": int(vals.size), "days": int(ud.size), "p_one_sided": float((bs <= 0).mean()),
            "lo95": float(np.quantile(bs, 0.05)), "hi95": float(np.quantile(bs, 0.95)),
            "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))], "upper95_2s": float(np.quantile(bs, 0.975))}


# ---------------------------------------------------------------- display grid

def nice_bin(price: float, band: float = 0.20, target: int = 180) -> float:
    """A 'nice' bin width (m x 10^e) giving 150..220 bins across +-band, closest to target."""
    raw = 2 * band * price / target
    e = 10 ** math.floor(math.log10(raw))
    cands = [m * e for m in (0.5, 0.6, 0.8, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20)]
    ok = [b for b in cands if 150 <= 2 * band * price / b <= 220]
    pool = ok or cands
    b = min(pool, key=lambda b: abs(2 * band * price / b - target))
    return float(f"{b:.10g}")


def round_sig(a: np.ndarray, sig: int = 2) -> np.ndarray:
    a = np.asarray(a, float)
    out = np.zeros_like(a)
    nz = a >= 0.5
    mag = np.floor(np.log10(np.where(nz, a, 1.0)))
    q = 10 ** np.maximum(mag - sig + 1, 0)
    out[nz] = np.round(a[nz] / q[nz]) * q[nz]
    return out.astype(np.int64)


def encode_grid(G: np.ndarray) -> dict:
    """[n_hours, n_bins] ints -> first row + per-hour change lists [d_bin, value, d_bin, value, ...] (d_bin from the
    previous changed bin + 1, so consecutive changes cost 0)."""
    first = G[0].tolist()
    ch = []
    for h in range(1, G.shape[0]):
        idx = np.flatnonzero(G[h] != G[h - 1])
        row, prevb = [], -1
        for b in idx:
            row += [int(b - prevb - 1), int(G[h, b])]
            prevb = b
        ch.append(row)
    return {"first": first, "ch": ch}


def decode_grid(enc: dict, nb: int) -> np.ndarray:
    rows = [np.array(enc["first"], dtype=np.int64)]
    for row in enc["ch"]:
        cur = rows[-1].copy()
        b = -1
        for j in range(0, len(row), 2):
            b += row[j] + 1
            cur[b] = row[j + 1]
        rows.append(cur)
    return np.vstack(rows)


def clusters_from_profile(vals: np.ndarray, centers: np.ndarray, last: float, side: str, thr: float, edges: np.ndarray) -> list[dict]:
    """Merge neighbouring bins >= thr (one gap bin allowed) on one side of price into clusters."""
    ok = centers < last if side == "long" else centers >= last
    out, cur, gap = [], None, 0
    for b in range(vals.size):
        v = vals[b] if ok[b] else 0.0
        if v >= thr and v > 0:
            if cur is None:
                cur = {"b0": b, "b1": b, "usd": 0.0, "peak": 0.0, "pb": b}
            cur["b1"], cur["usd"] = b, cur["usd"] + v
            gap = 0
            if v > cur["peak"]:
                cur["peak"], cur["pb"] = v, b
        elif cur is not None:
            gap += 1
            if gap > 1:
                out.append(cur)
                cur, gap = None, 0
    if cur is not None:
        out.append(cur)
    res = []
    for c in out:
        pk = float(centers[c["pb"]])
        res.append({"side": side, "lo": float(edges[c["b0"]]), "hi": float(edges[c["b1"] + 1]), "peak_price": pk,
                    "usd": float(c["usd"]), "dist": pk / last - 1})
    return res
