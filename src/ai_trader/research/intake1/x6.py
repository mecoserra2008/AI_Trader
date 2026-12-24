"""INTAKE1 / X6: breakouts of significant swings (CrackingMarkets research note; external_strategies.md X6).

Registered rule (research/hypotheses_pending/INTAKE1.yaml):
  * Daily ATR(14) (Wilder) on UTC-day bars aggregated from the 1m series, known at the prior UTC day's close.
  * Swings: an ATR-reversal zigzag on 1m highs / lows. In an up-leg track the running max high H*; when a bar's low
    <= H* - k * ATR the swing high H* is CONFIRMED (at that bar) and a down-leg starts at that bar's low (and vice versa).
  * Only the most recent confirmed swing high and swing low are active; a newly confirmed swing of the same type replaces
    the older untraded one; each swing is traded at most once.
  * Entry: buy-stop at the active swing high (sell-stop at the active swing low) from the bar AFTER confirmation; fill at
    the level, or at the bar open if the bar opens through it. Triggers are checked before the zigzag update of each bar.
  * Exit: time only, at the close of the bar `hold` minutes after the entry bar (next finite close if missing).
  * Size: vol-normalised; R = signed log return / (ATR as a fraction of price), i.e. P&L in daily-ATR units.
  * Costs per fill: crypto = Bybit taker 5.5 bp + half-spread (BTC/ETH 0.5 bp, others 1.5 bp) + 2 bp slippage on the
    stop entry; CFDs = futures-equivalent 1 tick + commission per side + 1 tick on the stop entry; FX = 0.25 bp fee +
    0.5 bp half-spread + 0.5 bp stop slippage.
  * Daily streams: trade R summed on the UTC date of the EXIT.

    python -m ai_trader.research.intake1.x6 [crypto|cfd]
"""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.xvb import data as X

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake1" / "x6"
KS = (0.75, 1.0, 1.25, 1.5)
HOLDS = (30, 60, 120, 300, 600, 1440, 2880)
PRIMARY_K = 1.0
CUT_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)

CRYPTO = X.CRYPTO
# CFD -> (cost model). tick / multiplier / commission of the micro future, or a bps model for FX.
CFD = {"NAS100": ("fut", 0.25, 2.0, 0.62), "SPX500": ("fut", 0.25, 5.0, 0.62), "XAUUSD": ("fut", 0.10, 10.0, 0.62),
       "USOIL.F": ("fut", 0.01, 100.0, 0.62), "UKBRENT.F": ("fut", 0.01, 100.0, 0.62),
       "EURUSD": ("bps",), "USDJPY": ("bps",), "EURJPY": ("bps",), "AUDUSD": ("bps",)}


def grid_cfd(sym: str) -> tuple[np.ndarray, dict]:
    d = pl.read_parquet(X.BB / sym / "m1.parquet").sort("time_utc").unique("time_utc", keep="last").sort("time_utc")
    ms = d["time_utc"].cast(pl.Datetime("ms")).dt.epoch("ms").to_numpy()
    t0 = int(ms[0] // 86_400_000 * 86_400_000)
    n = int((ms[-1] - t0) // 60_000) + 1
    i = ((ms - t0) // 60_000).astype(np.int64)
    out = {}
    for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
        a = np.full(n, np.nan, dtype=np.float64)
        a[i] = d[c].to_numpy()
        out[k] = a
    return t0 + np.arange(n, dtype=np.int64) * 60_000, out


def daily_atr(ms: np.ndarray, A: dict, n: int = 14) -> np.ndarray:
    """Per-minute ATR fraction known at the start of the minute's UTC day (Wilder ATR over days with data, through the
    previous day with data)."""
    day = (ms - ms[0]) // 86_400_000
    nd = int(day[-1]) + 1
    D = len(ms) // 1440 + 1
    pad = D * 1440 - len(ms)
    def rs(a, fill):
        return np.r_[a, np.full(pad, fill)].reshape(D, 1440)
    with np.errstate(all="ignore"):
        H = np.nanmax(rs(A["H"], np.nan), axis=1)
        L = np.nanmin(rs(A["L"], np.nan), axis=1)
        Cm = rs(A["C"], np.nan)
    fin = np.isfinite(Cm)
    li = 1439 - np.argmax(fin[:, ::-1], axis=1)
    C = np.where(fin.any(axis=1), Cm[np.arange(D), li], np.nan)
    has = np.isfinite(H) & np.isfinite(L) & np.isfinite(C)
    idx = np.flatnonzero(has)
    atr_d = X.wilder_atr(H[idx], L[idx], C[idx], n) / C[idx]
    known = np.full(D, np.nan)
    # day idx[j] uses ATR through idx[j-1]; days without data inherit the last known value
    for j in range(1, len(idx)):
        known[idx[j - 1] + 1: idx[j] + 1] = atr_d[j - 1]
    if len(idx):
        known[idx[-1] + 1:] = atr_d[-1]
    return known[:nd][day]


def zigzag_trades(H: np.ndarray, L: np.ndarray, O: np.ndarray, atr: np.ndarray, k: float,
                  chunk: int = 200_000) -> tuple[list, int, int]:
    """Return trades [(entry_idx, side, fill)] and counts of confirmed swing highs / lows. Processes the arrays in chunks
    (Python lists per chunk, state carried across chunks) to bound memory."""
    n = len(H)
    trades = []
    mode = 0            # 0 undefined, 1 up-leg, -1 down-leg
    ext = 0.0
    act_hi = None
    act_lo = None
    n_hi = n_lo = 0
    started = False
    hi0 = lo0 = 0.0
    for c0 in range(0, n, chunk):
        Hl = H[c0:c0 + chunk].tolist()
        Ll = L[c0:c0 + chunk].tolist()
        Ol = O[c0:c0 + chunk].tolist()
        Al = atr[c0:c0 + chunk].tolist()
        for jj in range(len(Hl)):
            h = Hl[jj]
            if h != h:
                continue
            a = Al[jj]
            j = c0 + jj
            if not started:
                if a == a:
                    started = True
                    hi0, lo0 = h, Ll[jj]
                continue
            lo = Ll[jj]
            # 1) triggers on active swings (confirmed at earlier bars)
            if act_hi is not None and h >= act_hi:
                o = Ol[jj]
                trades.append((j, 1, o if o >= act_hi else act_hi))
                act_hi = None
            if act_lo is not None and lo <= act_lo:
                o = Ol[jj]
                trades.append((j, -1, o if o <= act_lo else act_lo))
                act_lo = None
            if a != a:
                continue
            p0 = Ol[jj] if Ol[jj] == Ol[jj] else h
            thr = k * a * p0
            # 2) zigzag update
            if mode == 0:
                if h > hi0:
                    hi0 = h
                if lo < lo0:
                    lo0 = lo
                if hi0 - lo0 >= thr:
                    # the bar that completed the range sets the current leg; the older extreme is the confirmed swing
                    # (bar made the low -> down-leg, swing high confirmed)
                    mode = -1 if lo == lo0 else 1
                    ext = h if mode == 1 else lo
                    if mode == 1:
                        act_lo = lo0
                        n_lo += 1
                    else:
                        act_hi = hi0
                        n_hi += 1
            elif mode == 1:
                if h > ext:
                    ext = h
                elif lo <= ext - thr:
                    act_hi = ext
                    n_hi += 1
                    mode = -1
                    ext = lo
            else:
                if lo < ext:
                    ext = lo
                elif h >= ext + thr:
                    act_lo = ext
                    n_lo += 1
                    mode = 1
                    ext = h
        del Hl, Ll, Ol, Al
    return trades, n_hi, n_lo


def next_finite(C: np.ndarray) -> np.ndarray:
    """idx -> first index >= idx with a finite close (or -1)."""
    n = len(C)
    out = np.full(n, -1, dtype=np.int64)
    nxt = -1
    fin = np.isfinite(C)
    for i in range(n - 1, -1, -1):
        if fin[i]:
            nxt = i
        out[i] = nxt
    return out


def cost_frac(spec: tuple, price: np.ndarray, stop: bool) -> np.ndarray:
    if spec[0] == "fut":
        _, tick, mult, comm = spec
        return tick / price + comm / (mult * price) + (tick / price if stop else 0.0)
    if spec[0] == "bps":
        return np.full_like(price, 0.25e-4 + 0.5e-4 + (0.5e-4 if stop else 0.0))
    _, fee, half, slip = spec
    return np.full_like(price, fee + half + (slip if stop else 0.0))


def run_symbol(name: str, ms: np.ndarray, A: dict, spec: tuple, null_draws: int = 200, seed: int = 20261224) -> tuple:
    atr = daily_atr(ms, A)
    nf = next_finite(A["C"])
    rows, nulls, meta = [], [], {}
    rng = np.random.default_rng(seed)
    day = (ms // 86_400_000)
    # per-day finite-minute index lists for the null
    fin_idx = np.flatnonzero(np.isfinite(A["C"]) & np.isfinite(atr))
    for k in KS:
        tr, n_hi, n_lo = zigzag_trades(A["H"], A["L"], A["O"], atr, k)
        meta[f"k{k}"] = {"trades": len(tr), "swings_hi": n_hi, "swings_lo": n_lo,
                         "swings_per_day": (n_hi + n_lo) / max(1.0, float(np.isfinite(A["C"]).sum()) / 1440)}
        if not tr:
            continue
        e = np.array([t[0] for t in tr], dtype=np.int64)
        sd = np.array([t[1] for t in tr], dtype=np.int64)
        fill = np.array([t[2] for t in tr], dtype=np.float64)
        a = atr[e]
        cin = cost_frac(spec, fill, True)
        for hd in HOLDS:
            xi = np.minimum(e + hd, len(ms) - 1)
            xi = nf[xi]
            ok = (xi >= 0) & np.isfinite(a) & (a > 0)
            xp = np.where(ok, A["C"][np.maximum(xi, 0)], np.nan)
            gross = sd * np.log(xp / fill)
            cout = cost_frac(spec, np.where(ok, xp, fill), False)
            g_R = gross / a
            n_R = (gross - cin - cout) / a
            okk = ok & np.isfinite(g_R)
            rows.append(pl.DataFrame({"mkt": name, "k": k, "hold": hd, "entry_ms": ms[e[okk]], "exit_ms": ms[xi[okk]],
                                      "side": sd[okk].astype(np.int8), "gross_R": g_R[okk], "net_R": n_R[okk],
                                      "cost_R": ((cin + cout) / a)[okk], "atr": a[okk]}))
            # random-entry null (same day, same side, same hold), gross R; k = PRIMARY_K, holds 60 and 600 only
            if k == PRIMARY_K and hd in (60, 600, 2880) and null_draws:
                dmin = np.searchsorted(fin_idx, (day[e[okk]] * 1440 - ms[0] // 60_000), side="left")
                dmax = np.searchsorted(fin_idx, ((day[e[okk]] + 1) * 1440 - ms[0] // 60_000), side="left")
                span = np.maximum(dmax - dmin, 1)
                res = np.zeros(null_draws)
                res_net = np.zeros(null_draws)
                ee = e[okk]
                for b in range(null_draws):
                    ri = fin_idx[np.minimum(dmin + (rng.random(len(ee)) * span).astype(np.int64), len(fin_idx) - 1)]
                    rx = nf[np.minimum(ri + hd, len(ms) - 1)]
                    good = rx >= 0
                    p0 = A["C"][ri]
                    p1 = np.where(good, A["C"][np.maximum(rx, 0)], p0)
                    aa = atr[ri]
                    g = sd[okk] * np.log(p1 / p0) / aa
                    c = (cost_frac(spec, p0, True) + cost_frac(spec, p1, False)) / aa
                    m = np.isfinite(g)
                    res[b] = np.mean(g[m])
                    res_net[b] = np.mean((g - c)[m])
                nulls.append({"mkt": name, "hold": hd, "null_gross_mean": res.tolist(), "null_net_mean": res_net.tolist()})
    return (pl.concat(rows) if rows else None), nulls, meta


T0 = time.time()


def save(name, tr, nulls, meta):
    (OUT / "trades").mkdir(parents=True, exist_ok=True)
    if tr is not None:
        tr.write_parquet(OUT / "trades" / f"{name}.parquet")
    (OUT / "null").mkdir(exist_ok=True)
    (OUT / "null" / f"{name}.json").write_text(json.dumps(nulls))
    mf = OUT / "meta.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m[name] = meta
    mf.write_text(json.dumps(m, indent=1, default=str))
    print(name, {k: v["trades"] for k, v in meta.items()}, f"{time.time() - T0:.0f}s", flush=True)


def group_crypto():
    for sym in CRYPTO:
        ms, A = X.binance_1m(sym)
        A = {k: v.astype(np.float64) for k, v in A.items() if k != "V"}
        half = 0.5e-4 if sym in ("BTCUSDT", "ETHUSDT") else 1.5e-4
        save(sym, *run_symbol(sym, ms, A, ("bpsx", 5.5e-4, half, 2e-4)))
        del ms, A
        gc.collect()


def group_cfd():
    for sym, spec in CFD.items():
        ms, A = grid_cfd(sym)
        save(sym, *run_symbol(sym, ms, A, spec))
        del ms, A
        gc.collect()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for g in sys.argv[1:] or ["crypto", "cfd"]:
        {"crypto": group_crypto, "cfd": group_cfd}[g]()
