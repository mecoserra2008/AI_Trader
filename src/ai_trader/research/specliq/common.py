"""SPECLIQ shared pieces (IDEATION-23 2027-01-02b, commit 47a6c07, programme 2 SPECLIQ; charter v4): constants, the per-trade
features on BYSTREAM's frozen Bybit-only stream (liquidity tercile, basket-hedged R, gross R, listing age, the hour-before-entry
quote volume), the two-group difference with its CR1 t over 30-day entry blocks, the null families (label permutation within
blocks, day-shifted labels, renamed coins, coin- and day-block bootstraps of both skews), the liquidity-floor book, guarded
writes, the RB-1 gate and the captured appends.

Ids: D-SPECLIQ-P (premise, descriptive), MEC-SPECA-LIQ-BY (mechanical, prior 0.26: does spec A earn more on liquid Bybit-only
coins?), MEC-SPECA-SIDE-BY (mechanical, prior 0.26: do shorts beat longs after hedging the basket's drift?), OVL-SPECA-LIQBOOK-BY
(overlay, prior 0.03: a 3-slot book limited to top-tercile coins vs the unrestricted first-come book) and IP-1 later reads where the
premise's holdout power is below 0.5 (blocked on a by1h refresh, a user decision).

Inputs are read-only: BYSTREAM's frozen stream (bystream.common.gate / read_stream), casclong/by1h bars (ts, close, qv), the frozen
book (bybook.common.candidates / run_book / replay_world / diff_stat; edge20.book), edge20.common.t_stat, stresscorr.data.valid_bars
and trend_sleeves.net_r's cost model (config read, never written). Derived data go to data/research/specliq/ (guarded, < 20 MB).
Nothing is downloaded or deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most.
Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "specliq"
CAP = OUT / "append"
BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
VERSION = "specliq.v1"
PROGRAMME = "SPECLIQ"
SEED = 20270106
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
SEGS = BS.SEGS                                  # IS 2024-07-01 .. 2026-06-30 (entries from 2025-02; one regime), HO 2026-07-01 .. 12-28
SEG_LIST = ("IS", "HO")
INF = np.iinfo(np.int64).max
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text

GRID_START = ms(2024, 12, 1)                    # by1h files start 2024-12-01
LIQ_WIN_D = 30                                  # trailing quote-volume window (days, known before the entry day)
YOUNG_D = 180                                   # listing-age arm: first by1h bar < 180 days before entry (a lower bound)
BLOCK_D = 30                                    # CR1 clusters: 30-day entry blocks from the segment's start
WEEK_D = 7                                      # SIDE's ideation permutation blocks (entry weeks)
BURN_H = 24                                     # basket: each coin's first 24 hourly returns dropped (listing spikes)
RET_CAP = 1.0                                   # basket: |hourly log return| > 1 treated as a data error (dropped)
MIN_BASKET = 10                                 # basket: an hour with fewer coins contributes 0
SHIFT_MIN_D = 30                                # day-shift worlds: shift of at least 30 days (circular within the segment)
N_WORLD = 1000
N_WORLD_BOOK = 500
CHUNK = 200
LIQ_EFFECTS = (0.2, 0.4)                        # planted top - bottom (slopes +0.1 / +0.2 R per tercile step; ideation)
SIDE_EFFECTS = (0.1, 0.2)                       # planted short - long hR (ideation SE about 0.10 R)
BOOK_EFFECTS = (0.25, 0.5)                      # planted improvement, R per restricted-book trade
SLOTS = 3
SLOT_ARMS = (5, 10)
HAIRCUT = 0.5                                   # DCHK22's power haircut for joint-cell / dependence-heavy rules (reported beside)
LIQ_FAMS = ("perm30", "dayshift", "rename", "coinboot+", "coinboot-", "dayboot+", "dayboot-", "blockboot+", "blockboot-")
SIDE_FAMS = ("permweek", "perm30", "coinboot+", "coinboot-", "dayboot+", "dayboot-", "blockboot+", "blockboot-")
BOOK_FAMS = ("perm30", "dayshift", "rename", "replay", "blockboot+", "blockboot-")

FAMILY = {"D-SPECLIQ-P": "DESKAUD", "MEC-SPECA-LIQ-BY": "DESKAUD", "MEC-SPECA-SIDE-BY": "DESKAUD", "OVL-SPECA-LIQBOOK-BY": "TRISK",
          "MEC-SPECA-LIQ-BY-L": "DESKAUD", "MEC-SPECA-SIDE-BY-L": "DESKAUD", "OVL-SPECA-LIQBOOK-BY-L": "TRISK"}
PRIOR = {"MEC-SPECA-LIQ-BY": 0.26, "MEC-SPECA-SIDE-BY": 0.26, "OVL-SPECA-LIQBOOK-BY": 0.03,
         "MEC-SPECA-LIQ-BY-L": 0.26, "MEC-SPECA-SIDE-BY-L": 0.26, "OVL-SPECA-LIQBOOK-BY-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ bars (read only)
def read_bars(sym: str) -> dict | None:
    """One coin's by1h bars: raw ts / qv (duplicate ts keep last) and the valid closes (stresscorr.data.valid_bars)."""
    import polars as pl

    from ai_trader.research.stresscorr.data import valid_bars

    p = BY1H / f"{sym}.parquet"
    if not p.is_file():
        return None
    df = pl.read_parquet(p, columns=["ts", "open", "high", "low", "close", "qv"]).sort("ts").unique("ts", keep="last").sort("ts")
    if df.height == 0:
        return None
    v = valid_bars(df)
    return {"ts": df["ts"].to_numpy().astype(np.int64), "qv": df["qv"].cast(pl.Float64).fill_null(0.0).to_numpy(),
            "close": df["close"].cast(pl.Float64).to_numpy(), "valid": np.asarray(v, bool), "first_ms": int(df["ts"].min())}


# ============================================================================ features (pure, unit-tested)
def qv_days(bars: dict, d0: int, nd: int) -> tuple[np.ndarray, int, int]:
    """Daily quote-volume sums on the day grid [d0, d0 + nd) (UTC day numbers), with the coin's first and last bar day."""
    d = bars["ts"] // DAY - d0
    ok = (d >= 0) & (d < nd)
    out = np.bincount(d[ok], weights=bars["qv"][ok], minlength=nd)[:nd].astype(float)
    return out, int(bars["ts"][0] // DAY - d0), int(bars["ts"][-1] // DAY - d0)


def tercile_table(Q: np.ndarray, first: np.ndarray, last: np.ndarray, win: int = LIQ_WIN_D) -> tuple[np.ndarray, np.ndarray]:
    """Per coin and day D: T = sum of daily quote volume over days [D - win, D - 1] (known before day D), valid iff the coin's
    first bar day <= D - win and its last bar day >= D - 1; the tercile (0 low, 1 mid, 2 top) of T among that day's valid coins
    (ascending rank, ties by coin order; tercile = floor(3 rank / n)); -1 where invalid or fewer than 3 valid coins."""
    n, nd = Q.shape
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(Q, axis=1)], axis=1)
    lab = np.full((n, nd), -1, np.int8)
    T = np.full((n, nd), np.nan)
    for D in range(win, nd):
        ok = (first <= D - win) & (last >= D - 1)
        if ok.sum() < 3:
            continue
        t = cs[ok, D] - cs[ok, D - win]
        T[ok, D] = t
        o = np.argsort(t, kind="stable")
        r = np.empty(len(t), np.int64)
        r[o] = np.arange(len(t))
        lab[np.flatnonzero(ok), D] = (3 * r // len(t)).astype(np.int8)
    return lab, T


def fill_labels(lab: np.ndarray) -> np.ndarray:
    """Forward- then backward-filled labels per coin (renamed-coin worlds look up a coin that may be invalid that day)."""
    out = lab.copy()
    for i in range(out.shape[0]):
        row = out[i]
        ok = np.flatnonzero(row >= 0)
        if len(ok) == 0:
            continue
        idx = np.searchsorted(ok, np.arange(len(row)), side="right") - 1
        idx = np.where(idx < 0, 0, idx)
        out[i] = row[ok[idx]]
    return out


def basket_cum(R: np.ndarray, min_coins: int = MIN_BASKET) -> np.ndarray:
    """Equal-weight basket of hourly log returns (hours x coins, NaN where absent): the mean over available coins (0 with fewer
    than min_coins), cumulated; cum[h] = basket log level after bar h closes."""
    n = np.isfinite(R).sum(1)
    with np.errstate(invalid="ignore"):
        m = np.where(n >= min_coins, np.nansum(R, axis=1) / np.maximum(n, 1), 0.0)
    return np.cumsum(m)


def coin_returns(bars: dict, t0: int, nh: int, burn: int = BURN_H, cap: float = RET_CAP) -> np.ndarray:
    """A coin's hourly log returns on the hour grid [t0, t0 + nh h) (bar opening at t0 + h H1 -> index h): consecutive valid bars
    only, the first `burn` returns dropped, |r| > cap dropped."""
    out = np.full(nh, np.nan)
    ts, c, v = bars["ts"], bars["close"], bars["valid"]
    ts, c = ts[v], c[v]
    if len(ts) < 2:
        return out
    r = np.log(c[1:] / c[:-1])
    cons = (ts[1:] - ts[:-1]) == H1
    r = np.where(cons & np.isfinite(r) & (np.abs(r) <= cap), r, np.nan)
    r[:burn] = np.nan
    h = (ts[1:] - t0) // H1
    ok = (h >= 0) & (h < nh)
    out[h[ok]] = r[ok]
    return out


def level_at(cum: np.ndarray, t0: int, T: np.ndarray) -> np.ndarray:
    """Basket log level at instants T (ms): bars with close time <= T, i.e. the bar opening at T - 1h is the last included."""
    i = (np.asarray(T, np.int64) - t0) // H1 - 1
    i = np.clip(i, -1, len(cum) - 1)
    return np.where(i >= 0, cum[np.maximum(i, 0)], 0.0)


def hedged_r(R: np.ndarray, side: np.ndarray, entry: np.ndarray, stop: np.ndarray, move: np.ndarray) -> np.ndarray:
    """Basket-hedged R: net R minus side x the basket's log move over the trade's holding window / the stop distance (|entry - stop|
    / entry, the R unit as a fraction of price)."""
    s = np.abs(entry - stop) / entry
    return R - side * move / s


def gross_r(R: np.ndarray, side: np.ndarray, entry: np.ndarray, stop: np.ndarray, costs: dict) -> np.ndarray:
    """Gross R: trend_sleeves.net_r (peg entry) inverted for the exit price x, then side (x - entry) / |entry - stop|."""
    c_in = (costs["maker"] + costs["peg_slip"]) / 1e4
    c_out = (costs["taker"] + costs["slip"]) / 1e4
    den = np.abs(entry - stop) + entry * (c_in + c_out)
    x = (R * den + c_in * entry + side * entry) / (side - c_out)
    return side * (x - entry) / np.abs(entry - stop)


# ============================================================================ the two-group difference (pure, unit-tested)
def onehot(blk: np.ndarray) -> tuple[np.ndarray, int]:
    u, inv = np.unique(blk, return_inverse=True)
    B = np.zeros((len(blk), len(u)))
    B[np.arange(len(blk)), inv] = 1.0
    return B, len(u)


def wdiff(y: np.ndarray, Fm: np.ndarray, Am: np.ndarray, W: np.ndarray | None, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise D = weighted mean y (F) - weighted mean y (A) with the linearised CR1 se over the blocks in B (n x G one-hot):
    z_g = (S_F,g - m_F N_F,g) / N_F - (S_A,g - m_A N_A,g) / N_A, se = sqrt(G / (G - 1) sum z^2) (bybook.common.diff_stat's formula,
    with weights). Fm, Am: (k, n) bool; W: (k, n) weights or None. Returns (D, se, t)."""
    Fm, Am = np.atleast_2d(Fm).astype(float), np.atleast_2d(Am).astype(float)
    if W is not None:
        W = np.atleast_2d(W).astype(float)
        Fm, Am = Fm * W, Am * W
    G = B.shape[1]
    NF, NA = Fm.sum(1), Am.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mF, mA = (Fm @ y) / NF, (Am @ y) / NA
        SF, SA = (Fm * y) @ B, (Am * y) @ B
        nF, nA = Fm @ B, Am @ B
        z = (SF - mF[:, None] * nF) / NF[:, None] - (SA - mA[:, None] * nA) / NA[:, None]
        se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1))
        D = mF - mA
        t = np.where(se > 0, D / se, np.nan)
    return D, se, t


def perm_within(lab: np.ndarray, blk: np.ndarray, rng) -> np.ndarray:
    """Labels permuted within blocks (block composition kept)."""
    o0 = np.argsort(blk, kind="stable")
    o1 = np.lexsort((rng.random(len(blk)), blk))
    out = np.empty_like(lab)
    out[o1] = lab[o0]
    return out


def shift_labels(lab: np.ndarray, day: np.ndarray, nd: int, k: int, rng) -> np.ndarray:
    """Day-shifted labels: a trade on segment day d takes the label of a random trade on day (d + k) mod nd (the next day with
    trades if that day has none, wrapping): the daily label composition is kept, the trade-to-outcome link is broken."""
    o = np.argsort(day, kind="stable")
    ds, ls = day[o], lab[o]
    u, start, cnt = np.unique(ds, return_index=True, return_counts=True)
    tgt = (day + k) % nd
    j = np.searchsorted(u, tgt, side="left")
    j = np.where(j >= len(u), 0, j)
    pick = start[j] + np.floor(rng.random(len(day)) * cnt[j]).astype(np.int64)
    return ls[pick]


def boot_weights(group: np.ndarray, rng, k: int) -> np.ndarray:
    """(k, n) weights of a cluster bootstrap: clusters (coins or entry days) drawn with replacement, each trade weighted by its
    cluster's multiplicity."""
    u, inv = np.unique(group, return_inverse=True)
    m = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(k)])
    return m[:, inv].astype(float)


def centred(y: np.ndarray, f: np.ndarray, a: np.ndarray) -> np.ndarray:
    """y minus its own group's mean (F and A separately; others 0): a world with true D = 0 and the real noise."""
    out = np.zeros_like(y, dtype=float)
    out[f] = y[f] - y[f].mean()
    out[a] = y[a] - y[a].mean()
    return out


def blockboot(y: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray, rng, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whole-block bootstrap of the CR1 unit (premise fix, disclosed): the 30-day blocks' group sums of y (already centred, true
    D = 0) resampled with replacement, duplicates kept as separate clusters; D*, se*, t* exactly as wdiff on the resampled data."""
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max() + 1)
    SF = np.bincount(inv, weights=np.where(f, y, 0.0), minlength=G)
    SA = np.bincount(inv, weights=np.where(a, y, 0.0), minlength=G)
    nF = np.bincount(inv, weights=f.astype(float), minlength=G)
    nA = np.bincount(inv, weights=a.astype(float), minlength=G)
    J = rng.integers(0, G, size=(k, G))
    sf, sa, nf, na = SF[J], SA[J], nF[J], nA[J]
    NF, NA = nf.sum(1), na.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mF, mA = sf.sum(1) / NF, sa.sum(1) / NA
        z = (sf - mF[:, None] * nf) / NF[:, None] - (sa - mA[:, None] * na) / NA[:, None]
        se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1))
        D = mF - mA
        t = np.where(se > 0, D / se, np.nan)
    return D, se, t


def t_worlds(fam: str, y: np.ndarray, lab: np.ndarray, hi_lab, lo_lab, blk: np.ndarray, wk: np.ndarray, day: np.ndarray,
             coin: np.ndarray, nd: int, rng, n_world: int, rename_fn=None) -> dict:
    """Null t (and D, se) samples of one family for the difference mean y (lab == hi_lab) - mean y (lab == lo_lab) on the used
    trades (finite y, lab >= 0). fam: perm30 / permweek (labels permuted within 30-day / week blocks), dayshift (labels from
    circularly shifted days, shift >= 30 days), rename (labels looked up on a randomly renamed coin via rename_fn(rng)), coinboot+-
    / dayboot+- (group-centred y, coins / entry days resampled, + and - skews)."""
    B, _ = onehot(blk)
    f0, a0 = lab == hi_lab, lab == lo_lab
    Ds, ses, ts = [], [], []
    done = 0
    while done < n_world:
        k = min(CHUNK, n_world - done)
        W = None
        yy = y
        if fam in ("perm30", "permweek"):
            bb = blk if fam == "perm30" else wk
            L = np.stack([perm_within(lab, bb, rng) for _ in range(k)])
        elif fam == "dayshift":
            L = np.stack([shift_labels(lab, day, nd, int(rng.integers(SHIFT_MIN_D, max(nd - SHIFT_MIN_D, SHIFT_MIN_D + 1))), rng) for _ in range(k)])
        elif fam == "rename":
            L = np.stack([rename_fn(rng) for _ in range(k)])
        elif fam.startswith("blockboot"):
            D, se, t = blockboot(centred(y, f0, a0) * (1.0 if fam.endswith("+") else -1.0), f0, a0, blk, rng, k)
            Ds.append(D)
            ses.append(se)
            ts.append(t)
            done += k
            continue
        elif fam.startswith(("coinboot", "dayboot")):
            L = np.broadcast_to(lab, (k, len(lab)))
            W = boot_weights(coin if fam.startswith("coin") else day, rng, k)
            yy = centred(y, f0, a0) * (1.0 if fam.endswith("+") else -1.0)
        else:
            raise ValueError(fam)
        D, se, t = wdiff(yy, L == hi_lab, L == lo_lab, W, B)
        Ds.append(D)
        ses.append(se)
        ts.append(t)
        done += k
    D, se = np.concatenate(Ds), np.concatenate(ses)
    out = {"D_raw": D, "D": D, "se": se, "t": np.concatenate(ts)}
    if fam in ("perm30", "permweek"):
        # premise fix (disclosed): a within-block permutation is a null of 'no WITHIN-block difference'; its centre is the
        # between-block (time-composition) part of the real difference, not 0. It enters the lines centred at its own mean
        # (shape and tails only); the raw draws are kept for the ideation-rule check.
        Dc = D - np.nanmean(D)
        out.update({"D": Dc, "t": np.where(se > 0, Dc / se, np.nan)})
    return out


def lines(tnulls: dict) -> dict:
    """Registered lines: hi = the largest q95, lo = the smallest q05 of t* over the families."""
    return {"hi": float(max(np.nanpercentile(v, 95) for v in tnulls.values())), "lo": float(min(np.nanpercentile(v, 5) for v in tnulls.values()))}


def t_cell(D: float, se: float, thr: dict, tnulls: dict) -> dict:
    """pass iff D > 0 and t > hi; contra iff t < lo; p_hi / p_lo = the largest over the families of P(t* >= t) / P(t* <= t) (+1)."""
    t = D / se if se and np.isfinite(se) and se > 0 else float("nan")
    nz = [x[np.isfinite(x)] for x in tnulls.values()]
    ph = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in nz)
    return {"D": float(D), "se": float(se), "t": float(t), "hi": thr["hi"], "lo": thr["lo"], "lb": float(D - thr["hi"] * se),
            "p_hi": ph, "p_lo": pl, "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(t < thr["lo"])}


def seg_verdicts(cells: dict) -> dict:
    """IS supports iff the IS cell passes; contradicts iff it contradicts; HO supports iff IS supports and HO passes; HO
    contradicts iff HO contradicts; inconclusive otherwise (one regime: IS is one cell)."""
    c_is, c_ho = cells.get("IS") or {}, cells.get("HO") or {}
    v_is = "supports" if c_is.get("pass") else ("contradicts" if c_is.get("contra") else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and c_ho.get("pass")) else ("contradicts" if c_ho.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def power(nul: dict, hi: float, delta: float) -> float:
    """P((D* + delta) / se* > hi and D* + delta > 0) on one family's null worlds."""
    D, se = nul["D"], nul["se"]
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    return float(np.mean(((D[ok] + delta) / se[ok] > hi) & (D[ok] + delta > 0)))


# ============================================================================ the liquidity-floor book (edge20.book via bybook, frozen)
def sub_cd(cd: dict, keep: np.ndarray) -> dict:
    return {"idx": cd["idx"][keep], "sym": [s for s, k in zip(cd["sym"], keep) if k], "entry_ms": cd["entry_ms"][keep],
            "exit_ms": cd["exit_ms"][keep], "R": cd["R"][keep]}


def book_days(cd: dict, adm: np.ndarray, rsig_by_idx: np.ndarray, day0: int, nd: int) -> np.ndarray:
    """Daily R of a book: the sum of the admitted trades' signal R (net R; the last close's mark for open trades) by the trade's
    ORIGINAL entry day (stream index cd['idx']) on the day grid [day0, day0 + nd)."""
    ix = cd["idx"][adm]
    d = (BOOK_E0[ix] // DAY) - day0
    ok = (d >= 0) & (d < nd)
    return np.bincount(d[ok], weights=rsig_by_idx[ix][ok], minlength=nd)[:nd]


BOOK_E0 = np.zeros(0, np.int64)                 # set by book_setup: the stream's original entry_ms (identity decides the day)


def book_setup(S: dict) -> None:
    global BOOK_E0
    BOOK_E0 = S["entry_ms"].astype(np.int64)


def day_blocks(nd: int, L: int = BLOCK_D) -> np.ndarray:
    return np.arange(nd) // L


def book_t(dd: np.ndarray, L: int = BLOCK_D) -> dict:
    """D = mean daily difference (R per day) over the segment's days with the linearised CR1 se over 30-day blocks (edge20's
    t_stat with block weights = days per block)."""
    from ai_trader.research.edge20 import common as E20

    b = day_blocks(len(dd), L)
    d_b = np.bincount(b, weights=dd).astype(float)
    w_b = np.bincount(b).astype(float)
    D, t = E20.t_stat(d_b, w_b)
    D, t = float(D[0]), float(t[0])
    return {"D": D, "t": t, "se": abs(D / t) if t and np.isfinite(t) and t != 0 else float("nan"), "G": int(len(d_b)), "days": int(len(dd))}


def book_blockboot(dd: np.ndarray, rng, n_world: int, sign: float, L: int = BLOCK_D) -> dict:
    """Whole-block bootstrap of the daily difference, centred (true D = 0), one skew: 30-day block sums resampled with replacement
    (edge20.common.boot_worlds), D* and t* by edge20.common.t_stat."""
    from ai_trader.research.edge20 import common as E20

    b = day_blocks(len(dd), L)
    d_b = np.bincount(b, weights=dd).astype(float)
    w_b = np.bincount(b).astype(float)
    D0 = d_b.sum() / w_b.sum()
    dw, ww = E20.boot_worlds(sign * (d_b - D0 * w_b), w_b, n_world, rng)
    D, t = E20.t_stat(dw, ww)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(np.isfinite(t) & (t != 0), np.abs(D / t), np.nan)
    return {"D": D, "se": se, "t": t}


def seg_days(S: dict, seg: str) -> tuple[int, int]:
    """The segment's day grid: from its first stream entry day to its last stream entry day (inclusive)."""
    lo, hi = SEGS[seg]
    e = S["entry_ms"][(S["entry_ms"] >= lo) & (S["entry_ms"] < hi)]
    d0, d1 = int(e.min() // DAY), int(e.max() // DAY)
    return d0, d1 - d0 + 1


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/specliq" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/specliq/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def gate() -> dict:
    """RB-1: BYSTREAM's gate (premise all_pass, stream sha unchanged), then SPECLIQ's premise all_pass with its inputs unchanged."""
    BS.gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("SPECLIQ: premise.json missing (run specliq.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"SPECLIQ: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"SPECLIQ: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("SPECLIQ_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "specliq_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
