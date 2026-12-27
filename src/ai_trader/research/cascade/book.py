"""CASCADE pure functions (no IO): flag masks, the spec A walk with entry blocks AND a per-entry stop multiplier, the
placebo shuffle of the flag masks, and the winners / top-quintile-R-removed diagnostics.

Walk: `walk_cascade` is fundr.book.walk_gated (= trend_sleeves.walk in history mode) plus one option: an entry taken at a
close where tight_long / tight_short is True gets its stop at k_tight x sigma instead of stop_k x sigma, and the trade row
carries `stop_den` = the standard stop_k stop, so the book sizes its notional off the standard stop (den unchanged) while
the exchange stop sits tighter (TIGHT, block CASCADE (b)). Open positions are never re-stopped. With no blocks and no
tight masks it reproduces walk_gated exactly (unit test).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.fundr import book as FB

DAY = 86_400_000


# ------------------------------------------------------------------------------------------------------------- flags
def rolling_any(x: np.ndarray, n: int) -> np.ndarray:
    """True at t if x is True anywhere in [t - n + 1, t]."""
    x = np.asarray(x, bool)
    c = np.r_[0, np.cumsum(x)]
    i = np.arange(len(x))
    return (c[i + 1] - c[np.maximum(0, i - n + 1)]) > 0


def cascade_bars(z_bar: np.ndarray, pct_doi: np.ndarray, q: float, k: float) -> tuple[np.ndarray, np.ndarray]:
    """(up, down) cascade bars: pct_doi <= q and |z| >= k, by the sign of z. NaN never flags."""
    z, p = np.asarray(z_bar, float), np.asarray(pct_doi, float)
    cb = np.isfinite(z) & np.isfinite(p) & (p <= q) & (np.abs(z) >= k)
    return cb & (z > 0), cb & (z < 0)


def f1_masks(ft: dict, hours: int = 24, q: float = 0.10, k: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """F1 (block_long, block_short): an up (down) cascade bar among the bars ending in (t - hours, t] blocks a long (short):
    the entry would chase the forced flow."""
    up, dn = cascade_bars(ft["z_bar"], ft["pct_doi_90"], q, k)
    n = max(1, hours // 4)
    return rolling_any(up, n), rolling_any(dn, n)


def f2_masks(ft: dict, m: float = 4.0, p: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """F2: the adverse estimated liquidation cluster within m sigma (long liqs below for a long, short liqs above for a
    short) is at or above its trailing 90-day percentile p."""
    a = np.asarray(ft[f"pct_liqL_{m:g}"], float)
    b = np.asarray(ft[f"pct_liqS_{m:g}"], float)
    return np.isfinite(a) & (a >= p), np.isfinite(b) & (b >= p)


def f3_masks(ft: dict, p: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """F3: top-decile 72h OI build-up in the direction of the 72h move blocks an entry on that side."""
    q = np.asarray(ft["pct_dloi72_90"], float)
    r = np.asarray(ft["r72"], float)
    hi = np.isfinite(q) & (q >= p) & np.isfinite(r)
    return hi & (r > 0), hi & (r < 0)


def union(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return a[0] | b[0], a[1] | b[1]


def flag_masks(ft: dict) -> tuple[np.ndarray, np.ndarray]:
    """The registered primary FLAG = F1 (24h, q 0.10, k 2) or F2 (m 4, p 0.90)."""
    return union(f1_masks(ft), f2_masks(ft))


def shift_masks(cms: np.ndarray, masks: tuple[np.ndarray, np.ndarray], days: int) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for m in masks:
        x = FB.shift_days(cms, np.asarray(m, float), days)
        out.append(np.nan_to_num(x, nan=0.0) > 0.5)
    return out[0], out[1]


def shuffle_masks(cms: np.ndarray, masks: tuple[np.ndarray, np.ndarray], s: np.ndarray, vol: np.ndarray,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """P-shuffle: whole UTC days of the (long, short) masks permuted together within (zoo sign at 00:00, vol tercile),
    via fundr.book.regime_shuffle on the code 1 x long + 2 x short."""
    code = np.asarray(masks[0], float) + 2.0 * np.asarray(masks[1], float)
    x = np.nan_to_num(FB.regime_shuffle(cms, code, s, vol, rng), nan=0.0).astype(int)
    return (x & 1) > 0, (x & 2) > 0


# ------------------------------------------------------------------------------------------------------------- walk
def walk_cascade(close_ms: np.ndarray, close: np.ndarray, s: np.ndarray, sigma: np.ndarray, path: dict[str, np.ndarray],
                 block_long: np.ndarray | None = None, block_short: np.ndarray | None = None,
                 tight_long: np.ndarray | None = None, tight_short: np.ndarray | None = None, *, k_tight: float = 2.5,
                 theta: float = 0.30, stop_k: float = 4.0, exit_thr: float = 0.0) -> dict:
    ts, o, h, lo = (np.asarray(path[k]) for k in ("ts", "o", "h", "l"))
    n = len(close_ms)
    a = np.r_[np.searchsorted(ts, close_ms, side="left"), len(ts)]
    s = np.nan_to_num(np.asarray(s, dtype=float))
    z = np.zeros(n, bool)
    bl = z if block_long is None else np.asarray(block_long, bool)
    bs = z if block_short is None else np.asarray(block_short, bool)
    tl = z if tight_long is None else np.asarray(tight_long, bool)
    tsh = z if tight_short is None else np.asarray(tight_short, bool)
    trades: list[dict] = []
    skipped: list[dict] = []
    pos, entry, stop, stop_den, ets, ebar, s_e, ei, tight = 0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0, False
    armed, stopped_side = True, 0

    def rec(x: float, xms: int, why: str, gap: bool = False) -> None:
        trades.append({"side": pos, "entry_ms": ets, "exit_ms": xms, "entry": entry, "stop": stop, "stop_den": stop_den, "exit": x,
                       "why": why, "gap": gap, "s_entry": s_e, "i_entry": ei, "tight": tight})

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
                tight = bool((side > 0 and tl[t]) or (side < 0 and tsh[t]))
                stop_den = px * math.exp(-pos * stop_k * float(sigma[t]))
                stop = px * math.exp(-pos * (k_tight if tight else stop_k) * float(sigma[t]))
        if pos != 0:
            for i in range(max(int(a[t]), ebar), int(a[t + 1])):
                if (pos > 0 and lo[i] <= stop) or (pos < 0 and h[i] >= stop):
                    gap = (pos > 0 and o[i] < stop) or (pos < 0 and o[i] > stop)
                    rec(float(o[i]) if gap else float(stop), int(ts[i] + 3_600_000), "stop", gap)
                    armed, stopped_side, pos = False, pos, 0
                    break
    open_ = None
    if pos != 0:
        open_ = {"side": pos, "entry_ms": ets, "entry": entry, "stop": stop, "stop_den": stop_den, "s_entry": s_e, "i_entry": ei, "tight": tight}
    return {"trades": trades, "open": open_, "skipped": skipped}


def for_book(w: dict) -> tuple[list[dict], dict | None]:
    """Trades as fundr.book.trade_book expects them, with `stop` = the sizing stop (stop_den): the book's den is sized off
    the standard stop while exits already happened at the actual (possibly tighter) stop."""
    tr = [dict(t, stop=t["stop_den"]) for t in w["trades"]]
    op = dict(w["open"], stop=w["open"]["stop_den"]) if w["open"] else None
    return tr, op


# ------------------------------------------------------------------------------------------------------------- winners
def tqr_removed(base: list[dict], variant: list[dict], top: float = 0.2) -> dict:
    """Top-quintile R removed: base rows (closed, already segment-filtered) in the top quintile of base net R; for each, R
    lost = R_base - R_variant on the same (sym, side, entry_ms) (0 if the variant has no such trade)."""
    if len(base) < 10:
        return {"n": len(base)}
    r = np.array([b["r"] for b in base], float)
    thr = np.quantile(r, 1 - top)
    vm = {(v["sym"], v["side"], v["entry_ms"]): v["r"] for v in variant}
    lost, kept, tot = 0.0, 0, 0.0
    for b in base:
        if b["r"] < thr:
            continue
        key = (b["sym"], b["side"], b["entry_ms"])
        rv = vm.get(key)
        kept += rv is not None
        lost += b["r"] - (rv if rv is not None else 0.0)
        tot += b["r"]
    nt = int((r >= thr).sum())
    return {"n_top": nt, "top_R": tot, "R_removed": lost, "TQR_removed": lost / tot if tot else float("nan"), "kept_same_entry": int(kept)}


winners_check = FB.winners_check
