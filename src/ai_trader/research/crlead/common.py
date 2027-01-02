"""CRLEAD shared pieces (IDEATION-25 2027-01-02d, commit d9ee6dd, programme 7 CRLEAD; charter v4; frozen at the premise commit).

Ids: D-CRLEAD-P (premise, descriptive), DIR-STOPBURST-BASK (direction, prior 0.03: after a market-wide spec A stop burst on EDGE20's
Binance universe-L stream, the alt basket continues against the stopped side over the next 72 h), OSA-SHORTBR-TAIL-F ('X beyond Y',
0.02, forward: short-crowding breadth B_s improves HAR-RS forecasts of the alt basket's next-72 h downside semivariance on calendar
2027) and, where the premise's holdout power is below 0.5, DIR-STOPBURST-BASK-L (IP-1 later read on calendar-2027 bursts).

DESIGN (stated before any outcome of the burst id was computed):
  stops     every spec A stop exit of EDGE20's frozen stream (edge20.book.stream / walk, k 4.0; 20 universe-L symbols incl. BTC; why
            == 'stop'); a stop belongs to the 4h bar ending at c = clusexit.common.ceil4(exit_ms) (LEADS' convention: the first 4h
            close at or after the stop print).
  burst     at close c: n(c) = n_long(c) + n_short(c) >= K, K = the IS (2021-01 .. 2026-06) 90th percentile of n over 4h bars with
            at least one stop (numpy 'higher', an integer count; fixed in the premise from counts only), and a dominant side: the
            stopped longs (or shorts) are >= 75 % of n. stopped side s_c = +1 if longs were stopped (the market fell), -1 if shorts.
  basket    the equal-weight non-BTC universe-L basket (fragil.data.basket: constituents listed >= 30 days before each hour, hours with
            < 5 constituents contribute 0) on the stream's own screened 1h paths (sideh.common.coin_returns via leads.common
            .bn_returns); its log level L(c) = the sum of hourly returns of bars closing at or before c.
  sigma     sigma_h(c) = sd (ddof 1) of the basket's hourly returns over the 720 bars closing at or before c x sqrt(h) (>= 480 bars
            with >= 5 constituents, else no target).
  target    y(c) = -s_c x (L(c + 72 h) - L(c)) / sigma_72(c): the basket's move over the next 72 h signed against the stopped side
            (positive = continuation of the move that stopped them), in units of its ex-ante 72 h sigma. H1: mean y > 0.
  vol state tercile of sigma_72(c) among the 4h closes of the previous 180 days (point in time; >= 90 days of closes, else none).
  cells     IS = bursts with c in E1 2021-01 .. 2022-12, E2 2023-01 .. 2024-06, E3 2024-07 .. 2026-06 (pooled; the registered
            cell; eras reported); HO = c in 2026-07-01 .. 2026-12-25 (c + 72 h <= 2026-12-28, the bn1h end).
  nulls     (i) placebo bursts: burst episodes (bursts whose closes are < 72 h apart; moved together, keeping their spacing and
            overlap) shifted by k whole weeks, k in +-1 .. +-13 (hour of week kept), to a time in the same era whose first close has
            the same vol state, whose every close has a target, and no shifted close within 72 h of a real burst close; the real
            stopped sides are kept (the side composition's drift is inside the null); 1,000 worlds; raw and centred. (ii) premise
            fix 1: the same placebo with far shifts k in +-14 .. +-26 weeks (raw and centred; 1,000 worlds): the premise found the
            near-placebo lines alone miscalibrated out of design (far-shift worlds falsely passed 40 % in E1 and 24 % in HO, falsely
            contradicted 12 % in E3: the no-signal centre moves with the drift regime the shift lands in). (iii) a centred
            whole-block bootstrap of the bursts (30-day blocks from each era's start), 1,000 worlds. Lines: hi = the largest q95 and
            lo = the smallest q05 over the five families. Held-out check: the vol-unmatched placebo. The seen LEADS arms are not
            reused.
  verdict   IS supports iff M > 0 and M > hi_IS; contradicts iff M < lo_IS; inconclusive otherwise. HO supports iff IS supports and
            M_HO > hi_HO; contradicts iff M_HO < lo_HO.

Inputs are read-only: EDGE20's stream through edge20.book (frozen), leads.common / fragil.data / fragil.models / sideh.common /
clusexit.common (frozen functions, imported), BYSTREAM's frozen stream and SPECLIQ's frozen basket (arm), the lake's Bybit funding
and bars (forward id; Lake.read_asof). Derived data go to data/research/crlead/ (guarded, < 20 MB). Nothing is downloaded or
deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no LLM decision
is evaluated.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.edge20 import common as E20

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "crlead"
CAP = OUT / "append"
VERSION = "crlead.v1"
PROGRAMME = "CRLEAD"
SEED = 20270301
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
WEEK = 7 * DAY
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
INF = np.iinfo(np.int64).max

ERAS = E20.ERAS                                 # E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026-07-01 .. 12-28
BN_START, BN_END = E20.BN_START, E20.BN_END
IS_ERAS = ("E1", "E2", "E3")
CELLS = ("IS", "E1", "E2", "E3", "HO")
BTC = "BTCUSDT"
# ---------------------------------------------------------------- burst design
P_BURST = 0.90                                  # K = IS q90 of the per-bar stop count (bars with >= 1 stop)
DOM = 0.75                                      # dominant side share
H_TARGET = 72
ARM_H = (24, 168)
SIG_H = 720
SIG_MIN = 480
VOL_WIN_D = 180
VOL_MIN_D = 90
# ---------------------------------------------------------------- nulls, power
N_WORLD = 1000
SHIFT_WEEKS = 13
FAR_WEEKS = (14, 26)                            # premise fix 1: far-shift placebo family (raw, centred) added to the lines
OOD_WEEKS = FAR_WEEKS                           # the premise's first out-of-design check (which found the fix)
N_OOD = 300
EXCL_H = 72
BLOCK_D = 30
EFFECTS = (0.10, 0.20, 0.30)                    # planted mean y above the no-signal centre (sigma_72 units)
EFFECT = 0.20                                   # the IP-1 reference effect (the ideation's MDE 0.15 rounded up to the grid)
HAIRCUT = 0.5                                   # DCHK22 (market-level concurrent states)
FAMS = ("placebo", "placebo_c", "placebo_far", "placebo_far_c", "blockboot")
# ---------------------------------------------------------------- forward id (OSA-SHORTBR-TAIL-F)
FWD_WIN = (ms(2027, 1, 1), ms(2027, 12, 29))    # rows t in 2027 with t + 72 h <= 2027-12-31 00:00 UTC
FWD_END = ms(2027, 12, 31)
FWD_READ = "2028-01-10"
FWD_MIN_ROWS = 600
# ---------------------------------------------------------------- later read of the burst id
LATER_WIN = (ms(2027, 1, 4), ms(2027, 12, 28))
LATER_READ = "2028-01-15"
LATER_MIN_BURSTS = 15

IDS = ("D-CRLEAD-P", "DIR-STOPBURST-BASK", "OSA-SHORTBR-TAIL-F", "DIR-STOPBURST-BASK-L")
FAMILY = {"D-CRLEAD-P": "DESKAUD", "DIR-STOPBURST-BASK": "DESKAUD", "DIR-STOPBURST-BASK-L": "DESKAUD",
          "OSA-SHORTBR-TAIL-F": "macro_models"}
PRIOR = {"DIR-STOPBURST-BASK": 0.03, "DIR-STOPBURST-BASK-L": 0.03, "OSA-SHORTBR-TAIL-F": 0.02}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}


# ============================================================================ pure pieces (unit-tested)
def ceil4(t) -> np.ndarray:
    t = np.asarray(t, np.int64)
    return ((t + H4 - 1) // H4) * H4


def stop_counts(exit_ms: np.ndarray, side: np.ndarray, why: np.ndarray, g0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per 4h close g0 + i H4 (i < n): the number of stopped longs and stopped shorts whose stop print falls in the bar ending there."""
    st = (np.asarray(why, dtype=object) == "stop") & (np.asarray(exit_ms, np.int64) < INF)
    c = ceil4(np.asarray(exit_ms, np.int64)[st])
    i = ((c - g0) // H4).astype(np.int64)
    sd = np.asarray(side, np.int64)[st]
    ok = (i >= 0) & (i < n)
    nl = np.bincount(i[ok & (sd > 0)], minlength=n)[:n]
    ns = np.bincount(i[ok & (sd < 0)], minlength=n)[:n]
    return nl.astype(np.int64), ns.astype(np.int64)


def threshold(nl: np.ndarray, ns: np.ndarray, in_is: np.ndarray, q: float = P_BURST) -> int:
    """K = the q-quantile ('higher') of the per-bar stop count over IS bars with at least one stop."""
    n = (nl + ns)[in_is]
    n = n[n >= 1]
    return int(np.quantile(n, q, method="higher")) if len(n) else 0


def bursts(nl: np.ndarray, ns: np.ndarray, K: int, dom: float | None = DOM) -> tuple[np.ndarray, np.ndarray]:
    """(burst mask, stopped side) per bar: n >= K and a side with >= dom of the stops (+1 longs stopped, -1 shorts stopped); with
    dom None (arm) the majority side, exact ties dropped."""
    n = nl + ns
    if dom is None:
        s = np.sign(nl - ns).astype(np.int64)
    else:
        s = np.where(nl >= dom * n, 1, np.where(ns >= dom * n, -1, 0)).astype(np.int64)
    m = (n >= K) & (s != 0) & (n > 0)
    return m, np.where(m, s, 0)


def level_cs(rb: np.ndarray) -> np.ndarray:
    """cs[i] = sum of rb[0:i] = the basket log level at t0 + i H1 (bars closing at or before that instant)."""
    return np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.asarray(rb, float)))])


def sigma_at(rb: np.ndarray, nb: np.ndarray, hi: np.ndarray, win: int = SIG_H, nmin: int = SIG_MIN, min_basket: int = 5) -> np.ndarray:
    """sd (ddof 1) of rb over the `win` bars closing at or before each instant with hour index hi (bars [hi - win, hi)), counting only
    bars with >= min_basket constituents; NaN with fewer than nmin such bars. Per-hour units."""
    rb = np.asarray(rb, float)
    ok = np.asarray(nb) >= min_basket
    x = np.where(ok, rb, 0.0)
    c1, c2, cn = (np.concatenate([[0.0], np.cumsum(v)]) for v in (x, x * x, ok.astype(float)))
    hi = np.asarray(hi, np.int64)
    lo = np.maximum(hi - win, 0)
    hi_ = np.clip(hi, 0, len(rb))
    k = cn[hi_] - cn[lo]
    s, s2 = c1[hi_] - c1[lo], c2[hi_] - c2[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (s2 - s * s / k) / (k - 1)
    return np.where((k >= nmin) & (hi >= win), np.sqrt(np.maximum(v, 0.0)), np.nan)


def moves(cs: np.ndarray, hi: np.ndarray, h: int, hmax: int) -> np.ndarray:
    """L(t + h) - L(t) at hour indices hi; NaN when t + h passes the last usable hour hmax."""
    hi = np.asarray(hi, np.int64)
    ok = (hi >= 0) & (hi + h <= hmax)
    j = np.clip(hi, 0, len(cs) - 1)
    j2 = np.clip(hi + h, 0, len(cs) - 1)
    return np.where(ok, cs[j2] - cs[j], np.nan)


def vol_state(sig: np.ndarray, g: np.ndarray, win_d: int = VOL_WIN_D, min_d: int = VOL_MIN_D) -> np.ndarray:
    """Tercile (0 / 1 / 2) of sig at each 4h close among the finite values of the previous win_d days of closes (strictly before);
    -1 with fewer than min_d days of finite history. g is the regular 4h grid (ms)."""
    sig = np.asarray(sig, float)
    n = len(sig)
    w = win_d * 6
    out = np.full(n, -1, np.int64)
    for i in range(n):
        if not np.isfinite(sig[i]):
            continue
        a = max(i - w, 0)
        h = sig[a:i]
        h = h[np.isfinite(h)]
        if len(h) < min_d * 6:
            continue
        p = float(np.mean(h < sig[i]))
        out[i] = 0 if p < 1 / 3 else (1 if p < 2 / 3 else 2)
    return out


def episodes(ib: np.ndarray, gap: int) -> np.ndarray:
    """Episode id per burst (grid indices ib, sorted): a new episode starts when the gap to the previous burst is >= gap bars."""
    ib = np.asarray(ib, np.int64)
    if len(ib) == 0:
        return np.zeros(0, np.int64)
    return np.concatenate([[0], np.cumsum(np.diff(ib) >= gap)]).astype(np.int64)


def era_of_idx(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, np.int64)
    out = np.full(len(t), -1, np.int64)
    for k, e in enumerate(("E1", "E2", "E3", "HO")):
        lo, hi = ERAS[e]
        out[(t >= lo) & (t < hi)] = k
    return out


def block_of(t: np.ndarray) -> np.ndarray:
    """30-day blocks from each era's start, unique across eras; -1 outside every era (leads.common.era_block's rule)."""
    t = np.asarray(t, np.int64)
    out = np.full(len(t), -1, np.int64)
    for k, e in enumerate(("E1", "E2", "E3", "HO")):
        lo, hi = ERAS[e]
        m = (t >= lo) & (t < hi)
        out[m] = 1000 * k + E20.block_ids(t[m], lo, BLOCK_D)
    return out


def shift_candidates(ib: np.ndarray, ep: np.ndarray, era_g: np.ndarray, state_g: np.ndarray, ok_g: np.ndarray, excl_g: np.ndarray,
                     weeks) -> list[np.ndarray]:
    """Per episode: the admissible shifts (in 4h bars, whole weeks: 42 bars per week) k in +-weeks (an int W -> 1..W, a pair (a, b)
    -> a..b): every shifted close inside the grid, in the episode's era, with a target (ok_g) and not excluded (excl_g: within 72 h
    of a real burst); the episode's first shifted close with the first close's vol state."""
    ks = np.arange(1, weeks + 1) if np.isscalar(weeks) else np.arange(weeks[0], weeks[1] + 1)
    ks = np.concatenate([ks, -ks]) * 42
    n = len(era_g)
    out = []
    for e in np.unique(ep):
        jj = ib[ep == e]
        era0, st0 = era_g[jj[0]], state_g[jj[0]]
        good = []
        for k in ks:
            tj = jj + k
            if tj.min() < 0 or tj.max() >= n:
                continue
            if np.any(era_g[tj] != era0) or not np.all(ok_g[tj]) or np.any(excl_g[tj]) or state_g[tj[0]] != st0:
                continue
            good.append(int(k))
        out.append(np.asarray(good, np.int64))
    return out


def placebo_draw(ib: np.ndarray, ep: np.ndarray, cand: list[np.ndarray], rng) -> tuple[np.ndarray, np.ndarray]:
    """One placebo world: each episode moved by one admissible shift drawn at random. Returns (shifted grid indices, kept mask);
    episodes without an admissible shift keep no bursts in the world."""
    eps = np.unique(ep)
    sh = np.zeros(len(ib), np.int64)
    keep = np.zeros(len(ib), bool)
    for q, e in enumerate(eps):
        if len(cand[q]) == 0:
            continue
        jj = ep == e
        sh[jj] = cand[q][rng.integers(0, len(cand[q]))]
        keep[jj] = True
    return ib + sh, keep


def placebo_means(ib: np.ndarray, ep: np.ndarray, sides: np.ndarray, z_g: np.ndarray, cand: list[np.ndarray], rng, k: int) -> tuple[np.ndarray, int]:
    """k placebo worlds; the world's mean of -side x z at the shifted closes. Returns (means, number of episodes without a shift)."""
    M = np.full(k, np.nan)
    for w in range(k):
        j, keep = placebo_draw(ib, ep, cand, rng)
        if keep.any():
            M[w] = float(np.mean(-sides[keep] * z_g[j[keep]]))
    return M, int(sum(len(c) == 0 for c in cand))


def block_boot(y: np.ndarray, blk: np.ndarray, rng, k: int) -> np.ndarray:
    """Centred whole-block bootstrap of the mean: blocks' (sum, count) of y - mean(y) resampled with replacement."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return np.full(k, np.nan)
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max()) + 1
    S = np.bincount(inv, weights=y - y.mean(), minlength=G)
    N = np.bincount(inv, minlength=G).astype(float)
    J = rng.integers(0, G, size=(k, G))
    return S[J].sum(1) / np.maximum(N[J].sum(1), 1)


def mean_cr1(y: np.ndarray, blk: np.ndarray) -> dict:
    """Mean with the linearised CR1 se over blocks (diagnostic only; sideh.common.mean1's formula)."""
    y = np.asarray(y, float)
    if len(y) < 2:
        return {"M": float(np.mean(y)) if len(y) else float("nan"), "se": float("nan"), "t": float("nan"), "n": int(len(y)), "G": 0}
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max()) + 1
    n = len(y)
    m = float(y.mean())
    z = np.bincount(inv, weights=y, minlength=G) - m * np.bincount(inv, minlength=G)
    se = float(np.sqrt(G / max(G - 1, 1) * (z @ z)) / n)
    return {"M": m, "se": se, "t": m / se if se > 0 else float("nan"), "n": int(n), "G": G}


def fam_lines(fam: dict) -> dict:
    """hi = the largest q95, lo = the smallest q05 over the families (the widest line wins)."""
    fin = {f: np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for f, v in fam.items()}
    fin = {f: v for f, v in fin.items() if len(v)}
    if not fin:
        return {"hi": float("nan"), "lo": float("nan"), "by_family": {}}
    return {"hi": float(max(np.percentile(v, 95) for v in fin.values())), "lo": float(min(np.percentile(v, 5) for v in fin.values())),
            "by_family": {f: [float(np.percentile(v, 5)), float(np.percentile(v, 50)), float(np.percentile(v, 95)), int(len(v))] for f, v in fin.items()}}


def pvals(M: float, fam: dict) -> tuple[float, float]:
    """p_hi / p_lo = the largest over the families of P(M* >= M) / P(M* <= M) (+1 rule)."""
    nz = [np.asarray(x, float)[np.isfinite(np.asarray(x, float))] for x in fam.values()]
    nz = [x for x in nz if len(x)]
    ph = max(float((1 + np.sum(x >= M)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= M)) / (len(x) + 1)) for x in nz)
    return ph, pl


def reading(M: float, L: dict) -> dict:
    return {"pass": bool(np.isfinite(M) and M > 0 and M > L["hi"]), "contra": bool(np.isfinite(M) and M < L["lo"])}


def seg_verdicts(r_is: dict, r_ho: dict) -> dict:
    v_is = "supports" if r_is.get("pass") else ("contradicts" if r_is.get("contra") else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and r_ho.get("pass")) else ("contradicts" if r_ho.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def power_above(fam_c: dict, c0: float, L: dict, delta: float) -> float:
    """P(c0 + delta + e > hi and > 0) with e drawn from each centred family; the minimum over the families."""
    ps = []
    for v in fam_c.values():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if len(v):
            m = c0 + delta + v
            ps.append(float(np.mean((m > L["hi"]) & (m > 0))))
    return min(ps) if ps else float("nan")


# ============================================================================ the burst panel (data; read-only inputs)
def bn_load() -> tuple[dict, dict]:
    """EDGE20's stream and its walk (frozen), as trade arrays (leads.common.trades_arrays)."""
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.leads import common as LC

    st = EB.stream()
    closed, opened = EB.walk(st)
    S = LC.trades_arrays(closed + opened)
    S["n_closed"] = len(closed)
    S["closed_entry"] = np.asarray([t["entry_ms"] for t in closed], np.int64)
    return st, S


def basket_series(st: dict, t0: int = BN_START, t1: int = BN_END + 10 * DAY) -> dict:
    """The equal-weight non-BTC basket's hourly returns rb, constituent counts nb, BTC's hourly returns and the grid start."""
    from ai_trader.research.fragil import data as FD
    from ai_trader.research.leads import common as LC

    R, syms, first = LC.bn_returns(st, t0, t1)
    rb, nb = FD.basket(R, syms, first, t0=t0)
    rbtc = R[:, syms.index(BTC)] if BTC in syms else np.full(R.shape[0], np.nan)
    return {"rb": np.asarray(rb, float), "nb": np.asarray(nb, np.int64), "rbtc": np.asarray(rbtc, float), "t0": int(t0), "syms": syms}


def grid_panel(S: dict, B: dict, g0: int, g1: int, end_ms: int) -> dict:
    """The regular 4h grid [g0, g1) with stop counts, sigma_h, basket moves z_h = move_h / sigma_h (h = 72 and the arms), the
    BTC-hedged z_72 (basket minus its trailing 720 h OLS beta x BTC's move, over the hedged series' own sigma), vol state, era."""
    g = np.arange(g0, g1, H4, dtype=np.int64)
    n = len(g)
    nl, ns = stop_counts(S["exit_i"], S["side"], S["why"], g0, n)
    hi = ((g - B["t0"]) // H1).astype(np.int64)
    hmax = int((end_ms - B["t0"]) // H1)
    cs = level_cs(B["rb"])
    sig1 = sigma_at(B["rb"], B["nb"], hi)
    P = {"g": g, "nl": nl, "ns": ns, "sig1": sig1, "era": era_of_idx(g), "blk": block_of(g)}
    for h in (H_TARGET, *ARM_H):
        P[f"z{h}"] = moves(cs, hi, h, hmax) / (sig1 * np.sqrt(h))
    # BTC-hedged arm: beta over the 720 bars before t (pairs with both finite and >= 5 constituents; >= 480 pairs else NaN)
    rbt = np.asarray(B["rbtc"], float)
    okp = np.isfinite(rbt) & (B["nb"] >= 5)
    x, yb = np.where(okp, rbt, 0.0), np.where(okp, B["rb"], 0.0)
    cx, cy, cxx, cxy, cn = (np.concatenate([[0.0], np.cumsum(v)]) for v in (x, yb, x * x, x * yb, okp.astype(float)))
    lo = np.maximum(hi - SIG_H, 0)
    k = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        sx, sy = cx[hi] - cx[lo], cy[hi] - cy[lo]
        vxx = (cxx[hi] - cxx[lo]) - sx * sx / k
        vxy = (cxy[hi] - cxy[lo]) - sx * sy / k
        beta = np.where((k >= SIG_MIN) & (vxx > 0), vxy / vxx, np.nan)
    cbt = level_cs(np.where(np.isfinite(rbt), rbt, 0.0))
    mb = moves(cbt, hi, H_TARGET, hmax)
    mk = moves(cs, hi, H_TARGET, hmax)
    # residual sigma: sd of (rb - beta x rbtc) over the same 720 bars, beta fixed at t
    with np.errstate(invalid="ignore", divide="ignore"):
        syy = np.concatenate([[0.0], np.cumsum(yb * yb)])
        vyy = (syy[hi] - syy[lo]) - sy * sy / k
        vres = (vyy - 2 * beta * vxy + beta * beta * vxx) / (k - 1)
        sres = np.sqrt(np.maximum(vres, 0.0))
    P["beta"] = beta
    P["z72_btch"] = (mk - beta * mb) / (sres * np.sqrt(H_TARGET))
    P["vstate"] = vol_state(P["sig1"], g)
    return P


def burst_set(P: dict, K: int, dom: float | None = DOM, zcol: str = "z72", cell: str = "IS", with_y: bool = False) -> dict:
    """Bursts of a cell with a finite target: grid indices, sides, y = -side x z, blocks, episodes (gap 72 h = 18 bars)."""
    m, s = bursts(P["nl"], P["ns"], K, dom)
    era = P["era"]
    inc = (era >= 0) & (era <= 2) if cell == "IS" else (era == ("E1", "E2", "E3", "HO").index(cell))
    z = P[zcol]
    ib = np.flatnonzero(m & inc & np.isfinite(z))
    y = -s[ib] * z[ib] if with_y else None
    return {"ib": ib, "side": s[ib], "y": y, "blk": P["blk"][ib], "ep": episodes(ib, EXCL_H // 4), "n_all": int((m & inc).sum())}


def exclusion(P: dict, K: int, dom: float | None = DOM) -> np.ndarray:
    """Grid closes within 72 h (either way) of a real burst close (any cell)."""
    m_all, _ = bursts(P["nl"], P["ns"], K, dom)
    n = len(P["g"])
    excl = np.zeros(n, bool)
    w = EXCL_H // 4
    for b in np.flatnonzero(m_all):
        excl[max(b - w + 1, 0):min(b + w, n)] = True
    return excl


def candidates_for(P: dict, K: int, Bs: dict, zcol: str, dom: float | None = DOM, weeks=SHIFT_WEEKS, match_state: bool = True) -> list[np.ndarray]:
    ok = np.isfinite(P[zcol]) & (P["vstate"] >= 0)
    st = P["vstate"] if match_state else np.zeros(len(P["g"]), np.int64)
    return shift_candidates(Bs["ib"], Bs["ep"], P["era"], st, ok, exclusion(P, K, dom), weeks)


def null_families(P: dict, K: int, Bs: dict, zcol: str, rng, dom: float | None = DOM, n_world: int = N_WORLD, weeks=SHIFT_WEEKS,
                  boot: bool = True) -> dict:
    """The registered families for one burst set Bs: placebo (raw), placebo_c (centred) and, with boot, blockboot (the centred
    whole-block bootstrap of the real y: run time only)."""
    cand = candidates_for(P, K, Bs, zcol, dom, weeks)
    Mp, n_none = placebo_means(Bs["ib"], Bs["ep"], Bs["side"].astype(float), P[zcol], cand, rng, n_world)
    cf = candidates_for(P, K, Bs, zcol, dom, FAR_WEEKS)
    Mf, _ = placebo_means(Bs["ib"], Bs["ep"], Bs["side"].astype(float), P[zcol], cf, rng, n_world)
    fam = {"placebo": Mp, "placebo_c": Mp - np.nanmean(Mp), "placebo_far": Mf, "placebo_far_c": Mf - np.nanmean(Mf)}
    if boot:
        fam["blockboot"] = block_boot(Bs["y"], Bs["blk"], rng, n_world)
    return {"fam": fam, "episodes": int(len(np.unique(Bs["ep"]))), "episodes_without_shift": n_none, "cand": cand,
            "shifts_median": float(np.median([len(c) for c in cand])) if cand else 0.0,
            "placebo_centre": float(np.nanmean(Mp)) if np.isfinite(Mp).any() else float("nan")}


# ============================================================================ Bybit-only arm (BYSTREAM + SPECLIQ's frozen basket)
def by_panel(K: int | None = None) -> dict:
    from ai_trader.research.clusexit import common as CX

    BS.gate()
    S = BS.read_stream()
    cum = np.load(CX.SPECLIQ_FEAT, allow_pickle=False)["cum"]
    t0 = CX.GRID_START
    rb = np.diff(np.concatenate([[0.0], np.asarray(cum, float)]))
    B = {"rb": rb, "nb": np.full(len(rb), 99, np.int64), "rbtc": np.full(len(rb), np.nan), "t0": int(t0)}
    g0 = ((t0 + 30 * DAY) // H4) * H4
    end = min(BS.BY_END, int(t0 + len(rb) * H1))
    return {"S": S, "B": B, "g0": g0, "g1": end, "end": end}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s:
        raise PermissionError("never write to the lake or raw")
    if "/data/research/crlead/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/crlead/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save_npz(name: str, **arr) -> Path:
    p = guard(OUT / name)
    np.savez_compressed(p, **arr)
    return p


def sha_src(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


PINNED = ("common.py", "run.py", "later.py")


def pins() -> dict:
    here = Path(__file__).resolve().parent
    return {f: sha_src(here / f) for f in PINNED}


def gate() -> dict:
    """RB-1: premise.json exists with every check passed and the pinned code unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CRLEAD: premise.json missing (run D-CRLEAD-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CRLEAD: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    bad = [k for k, v in (pr.get("pins") or {}).items() if pins().get(k) != v]
    if bad:
        raise SystemExit(f"CRLEAD: pinned code changed since the premise (RB-1): {bad}")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    m = jsonable(metrics)
    m.setdefault("tier3a_eligible", False)
    return BS.record(hid, segment, verdict, m, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("CRLEAD_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "crlead_ledger_root"))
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
