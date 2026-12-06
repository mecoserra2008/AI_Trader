"""FPT structural candidate levels (second target family), hourly tier, in-sample.

    ... governor ... -- uv run python -m ai_trader.research.fpt.levels build      (resumable per symbol)

For every label origin t (labels.hourly_symbol rows), using bars <= t-1 only, ten candidate levels:
  p1h_hi / p1h_lo   nearest UNBROKEN 1h swing high above / swing low below. A swing high at bar i: High_i > max of the 3
                    bars before and >= max of the 3 bars after; confirmed when bar i+3 closes; broken when a later bar's
                    high exceeds it (lows mirrored). The nearest unbroken one is the most recent (stack invariant).
                    (The registered "15m swings" need sub-hour bars, which exist in-sample for BTC / ETH only; on the
                    hourly tier the 1h swing is the shortest pivot scale. Deviation stated in the stage-0 note.)
  p4h_hi / p4h_lo   the same on UTC-aligned 4h bars built from completed hours, 2 bars each side.
  med4 / med24      median of the last 4 / 24 hourly closes (the "60 / 240-min medians" at hourly resolution; the 15-min
                    median needs sub-hour bars).
  rnd_up / rnd_dn   nearest round number above / below: multiples of q = 10^(floor(log10 P) - 1) (1-10 % apart);
                    `rnd_major` flags multiples of 5q.
  pdh / pdl         previous complete UTC day's high / low.
Liquidity walls (book / liquidation clusters) exist only from 2026-11 (flow_1m, liquidations): forward-only, not built.
Stored per level: dist (log(L) - c0) / sig_1 (signed; side = sign), fh = first-passage hour 1..24 (25 = not within 24 h,
-1 = unknown), age in hours for pivots. Label touch within h <=> 1 <= fh <= h.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import targets as TG
from ai_trader.research.fpt.labels import lake_bars, on_grid

TYPES = ("p1h_hi", "p1h_lo", "p4h_hi", "p4h_lo", "med4", "med24", "rnd_up", "rnd_dn", "pdh", "pdl")


def _pivot_levels(Hh: np.ndarray, Lh: np.ndarray, Hp: np.ndarray, Lp: np.ndarray, n: int, per: int, first: int):
    """Sequential unbroken-pivot stacks at hourly resolution.

    Hh, Lh: hourly highs / lows (break the pivots, hour by hour). Hp, Lp: pivot-scale bars (hourly, or UTC 4h blocks);
    pivot bar p covers hours first + per*p .. first + per*(p+1) - 1. A swing high at pivot bar i: Hp_i > max of the n bars
    before and >= max of the n bars after; it is confirmed when bar i+n closes and broken when a later HOURLY high exceeds
    it (lows mirrored). Returns per hour g (as known after bar g closed): nearest unbroken swing high (the most recent one:
    stack invariant), its age in hours since its pivot bar closed, and the same for lows."""
    G = len(Hh)
    hi_lv, hi_age = np.full(G, np.nan), np.full(G, np.nan)
    lo_lv, lo_age = np.full(G, np.nan), np.full(G, np.nan)
    sh: list[tuple[float, int]] = []  # (price, hour at which the pivot bar closed)
    sl: list[tuple[float, int]] = []
    for g in range(G):
        h, low = Hh[g], Lh[g]
        if np.isfinite(h):
            while sh and h > sh[-1][0]:
                sh.pop()
        if np.isfinite(low):
            while sl and low < sl[-1][0]:
                sl.pop()
        if g >= first and (g - first + 1) % per == 0:
            p = (g - first + 1) // per - 1  # pivot bar that just closed
            i = p - n
            if i - n >= 0:
                end_i = first + per * (i + 1) - 1
                w = Hp[i - n:i + n + 1]
                if np.isfinite(w).all() and Hp[i] > w[:n].max() and Hp[i] >= w[n + 1:].max():
                    # unbroken by every hour after bar i: those hours lie in bars i+1..i+n, all <= Hp_i
                    while sh and Hp[i] >= sh[-1][0]:
                        sh.pop()
                    sh.append((float(Hp[i]), end_i))
                w = Lp[i - n:i + n + 1]
                if np.isfinite(w).all() and Lp[i] < w[:n].min() and Lp[i] <= w[n + 1:].min():
                    while sl and Lp[i] <= sl[-1][0]:
                        sl.pop()
                    sl.append((float(Lp[i]), end_i))
        if sh:
            hi_lv[g], hi_age[g] = sh[-1][0], g - sh[-1][1]
        if sl:
            lo_lv[g], lo_age[g] = sl[-1][0], g - sl[-1][1]
    return hi_lv, hi_age, lo_lv, lo_age


def symbol_levels(sym: str, lab: pl.DataFrame, P_ts: np.ndarray, lake=None) -> pl.DataFrame:
    """Levels for the label rows of one symbol (lab = labels_h rows of sym)."""
    t0 = int(P_ts[0]) - 24 * 3 * C.HOUR  # pre-roll for pivots / prior day
    n = int((int(P_ts[-1]) - t0) // C.HOUR) + 2
    b = on_grid(lake_bars(sym, "1h", lake), t0, n, C.HOUR)
    H, L, Cl = b["high"], b["low"], b["close"]
    hi1, age1h, lo1, age1l = _pivot_levels(H, L, H, L, 3, 1, 0)
    # 4h bars: UTC-aligned blocks of 4 completed hours; value known after the block's last hour
    hours = ((t0 // C.HOUR) + np.arange(n)) % 24
    first4 = int(np.argmax(hours % 4 == 0))
    nb = (n - first4) // 4
    sl = slice(first4, first4 + 4 * nb)
    H4 = H[sl].reshape(nb, 4)
    L4 = L[sl].reshape(nb, 4)
    H4 = np.where(np.isfinite(H4).all(1), H4.max(1), np.nan)
    L4 = np.where(np.isfinite(L4).all(1), L4.min(1), np.nan)
    h4, a4h, l4, a4l = _pivot_levels(H, L, H4, L4, 2, 4, first4)
    # prior UTC day high / low
    day = ((t0 // C.HOUR) + np.arange(n)) // 24
    dmin = day[0]
    nd = int(day[-1] - dmin + 1)
    dh, dl = np.full(nd, np.nan), np.full(nd, np.nan)
    di = day - dmin
    for x, out, red in ((H, dh, np.fmax), (L, dl, np.fmin)):
        cnt = np.bincount(di, weights=np.isfinite(x).astype(float), minlength=nd)
        tmp = np.full(nd, np.nan)
        red.at(tmp, di, x)
        out[:] = np.where(cnt == 24, tmp, np.nan)
    # per origin row: last known bar g = (t - HOUR - t0) / HOUR
    ts = lab["ts"].to_numpy()
    g = ((ts - C.HOUR - t0) // C.HOUR).astype(np.int64)
    c0 = np.log(Cl[g])
    sig1 = TG.sig_cols(lab)[1]
    lv = {"p1h_hi": (hi1[g], age1h[g]), "p1h_lo": (lo1[g], age1l[g]), "p4h_hi": (h4[g], a4h[g]), "p4h_lo": (l4[g], a4l[g])}
    win4 = np.stack([Cl[g - i] for i in range(4)], 1)
    win24 = np.stack([Cl[g - i] for i in range(24)], 1)
    lv["med4"] = (np.where(np.isfinite(win4).all(1), np.median(win4, 1), np.nan), None)
    lv["med24"] = (np.where(np.isfinite(win24).all(1), np.median(win24, 1), np.nan), None)
    P0 = np.exp(c0)
    with np.errstate(all="ignore"):
        q = 10.0 ** (np.floor(np.log10(P0)) - 1)
        up = np.ceil(P0 / q) * q
        up = np.where(np.isclose(up, P0, rtol=1e-12, atol=0), up + q, up)
        dn = np.floor(P0 / q) * q
        dn = np.where(np.isclose(dn, P0, rtol=1e-12, atol=0), dn - q, dn)
    lv["rnd_up"], lv["rnd_dn"] = (up, None), (dn, None)
    dprev = (ts // C.HOUR) // 24 - dmin - 1  # the UTC day before the origin's day (complete at t)
    okd = dprev >= 0
    lv["pdh"] = (np.where(okd, dh[np.maximum(dprev, 0)], np.nan), None)
    lv["pdl"] = (np.where(okd, dl[np.maximum(dprev, 0)], np.nan), None)
    U, D = TG.paths(lab)
    cols = {"ts": ts, "sym": lab["sym"].to_numpy()}
    for name in TYPES:
        price, age = lv[name]
        with np.errstate(all="ignore"):
            dlog = np.log(price) - c0
        d = dlog / sig1
        up_side = dlog > 0
        fu = TG.first_hour(U, np.where(np.isfinite(dlog), dlog, np.inf), True)
        fd = TG.first_hour(D, np.where(np.isfinite(dlog), -dlog, np.inf), False)
        fh = np.where(up_side, fu, fd)
        fh = np.where(np.isfinite(dlog), fh, -1)
        cols[f"{name}_d"] = d.astype(np.float32)
        cols[f"{name}_fh"] = fh.astype(np.int8)
        if age is not None:
            cols[f"{name}_age"] = age.astype(np.float32)
    rmaj = np.isclose(np.mod(np.round(up / q), 5), 0)
    cols["rnd_up_major"] = rmaj
    cols["rnd_dn_major"] = np.isclose(np.mod(np.round(dn / q), 5), 0)
    return pl.DataFrame(cols)


def build(symbols: list[str] | None = None) -> None:
    from ai_trader.storage.lake import Lake

    P = C.load_panel_is(("ts", "symbols"))
    lake = Lake()
    out = C.sub("levels_h")
    for f in sorted(C.sub("labels_h").glob("*.parquet")):
        sym = f.stem
        if symbols and sym not in symbols:
            continue
        p = out / f"{sym}.parquet"
        if p.is_file():
            continue
        t1 = time.time()
        lab = pl.read_parquet(f)
        df = symbol_levels(sym, lab, P["ts"], lake)
        df.write_parquet(p, compression="zstd", compression_level=9)
        print(sym, df.height, f"{time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(sys.argv[2:] or None)
