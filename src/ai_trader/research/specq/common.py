"""SPECQ shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 5 SPECQ; charter v4): constants, the variance ratio at
entry (H-RG1's definition), the ratio bar builders (ln(alt / BTC) and ln(alt / leave-one-out alt basket)), spec A's frozen signal and
walk applied to a ratio series, the pair trade's net R, the side-stratified two-group CR1 statistic and its null families, the
one-sample and paired statistics with their null families, verdict rules, guarded writes, the RB-1 gate and the captured appends.

Ids: D-SPECQ-P (premise, descriptive), MEC-SPECA-VR-BN (mechanical, prior 0.133: spec A entries made when the trailing 7-day
variance ratio is > 1.2 earn more basket-hedged R than entries made when it is < 1.0), DIR-SPECA-RATIO-BN (direction, 0.03: spec A
walked on ln(alt / BTC) earns positive net R per pair trade), OVL-SPECA-HEXIT-BN (overlay, 0.03: exiting an alt trade at the first 4h
close where spec A's signal on ln(alt / basket) turns against it beats the signal exit) and IP-1 later reads where the premise's
holdout power is below 0.5.

CONSTRUCTIONS (stated before any outcome of these ids was computed; point in time):
  VR        H-RG1 (research/auction_study.py, frozen): Lo-MacKinlay VR(24) with unbiased variances and overlapping 24 h sums on the
            168 consecutive hourly log returns of the stream's own screened 1h path ending at the bar that closes at the entry
            (169 closes, contiguous, all finite; else missing). Groups: F = VR > 1.2, A = VR < 1.0 (the ideation's cuts; H-RG1 used
            0.8 for the low bucket: an arm); 1.0 <= VR <= 1.2 is in neither group.
  hR        SIDEH's registered hedge (sideh.common / sideh.premise.hedge_moves, frozen): net R - side x (LOO equal-weight alt basket's
            summed log return over the holding window) / (|entry - stop| / entry).
  pair      the ratio P_alt / P_BTC on the common hours of the two screened 1h paths; bar close = ratio of closes; open = the previous
            ratio close when the previous hour exists (else the ratio of opens); high / low = max / min of open and close (the
            registered 'closes only' bars); the arm 'extremes' adds alt high / BTC low and alt low / BTC high. Spec A's frozen
            signal code (stopbn.data.frame_4h -> trend_sleeves.signals_from_frame, zoo_ew, robust_bc stop sigma, warm-up masked) and
            frozen walk (tstop.core.walk_symbol, k 4.0) run on the ratio bars exactly as bn_stream / EDGE20 run them on prices.
            A ratio trade is long (short) the alt and short (long) BTC at equal notional. Net R per pair trade (pair_r): gross =
            side x (a1/a0 - b1/b0) with a1/a0 = (X/E)(b1/b0) (X, E = ratio exit, entry; b = BTC close of the entry / exit bar),
            costs = both legs' entry (maker + peg slip) and exit (taker + slip) legs (config costs, trend_sleeves._costs), divided
            by the at-risk budget s + 2 (c_in + c_out), s = |E - S| / E (trend_sleeves.net_r's convention on two legs).
  basket    for the exit overlay: per coin i an hourly index ln P_i - cumsum(b_i), b_i(h) = equal-weight mean hourly log return of the
            non-BTC coins j != i present at hour h whose first bar opened >= 30 days before h (0 when fewer than 5); hourly returns
            from the stream's screened paths (sideh.common.coin_returns: consecutive bars, first 24 dropped, |r| > 1 dropped). Bars
            from closes (open = previous close). Spec A's frozen signal code on it gives s_ratio at each 4h close.
  overlay   a non-BTC closed trade exits at the first 4h close t with entry < t < own exit where side x s_ratio(t) < 0 and side x
            s_ratio(previous ratio close) >= 0 (the ratio signal turns against the trade), at the alt's 4h close (taker exit,
            trend_sleeves.net_r with the stream's costs); otherwise unchanged. d = R(overlay) - R(signal exit), 0 when unaffected.

Inputs are read-only: STOPBN's frozen stream (stopbn.data.bn_stream) walked by edge20.book.walk (tstop.core.walk_symbol k 4.0,
frozen), sideh.common / sideh.premise (frozen hedge), specliq.common (perm_within, shift_labels; frozen), auction_study.variance_ratio
(H-RG1; frozen), edge20.common.t_stat (frozen). Derived data go to data/research/specq/ (guarded, < 20 MB). Nothing is downloaded or
deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no LLM decision
is evaluated.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.sideh import common as SH

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "specq"
CAP = OUT / "append"
VERSION = "specq.v1"
PROGRAMME = "SPECQ"
SEED = 20270125
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
INF = SH.INF
ERAS, IS_ERAS, SEGS, CELLS, BTC = SH.ERAS, SH.IS_ERAS, SH.SEGS, SH.CELLS, SH.BTC
GRID_START, GRID_END = SH.GRID_START, SH.GRID_END
cell_mask, block_of, mean1, blockboot1, lines, pvals = SH.cell_mask, SH.block_of, SH.mean1, SH.blockboot1, SH.lines, SH.pvals

VR_N, VR_Q = 168, 24                          # H-RG1: trailing 168 hourly returns, q = 24
VR_HI, VR_LO, VR_LO_RG1 = 1.2, 1.0, 0.8
VR_N_ARM = 720                                # arm: 30-day window
K = 4.0
N_WORLD = 1000
N_PLACEBO = 200
SHIFT_MIN_D = 30
PLACEBO_MIN_D = 90
HAIRCUT = 0.5
VR_EFFECTS = (0.2, 0.4)                       # planted hR gap (F - A), R per trade
RATIO_EFFECTS = (0.1, 0.2)                    # planted mean net R per pair trade
HEXIT_EFFECTS = (0.05, 0.1)                   # planted d, R per trade

FAMILY = {"D-SPECQ-P": "DESKAUD", "MEC-SPECA-VR-BN": "DESKAUD", "DIR-SPECA-RATIO-BN": "trend", "OVL-SPECA-HEXIT-BN": "TRISK",
          "MEC-SPECA-VR-BN-L": "DESKAUD", "DIR-SPECA-RATIO-BN-L": "trend", "OVL-SPECA-HEXIT-BN-L": "TRISK"}
LEDGER_FAMILY = {"MEC-SPECA-VR-BN": "FORECAST", "DIR-SPECA-RATIO-BN": "TREND", "OVL-SPECA-HEXIT-BN": "TREND_OVERLAY"}
PRIOR = {"MEC-SPECA-VR-BN": 0.133, "DIR-SPECA-RATIO-BN": 0.03, "OVL-SPECA-HEXIT-BN": 0.03,
         "MEC-SPECA-VR-BN-L": 0.133, "DIR-SPECA-RATIO-BN-L": 0.03, "OVL-SPECA-HEXIT-BN-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
RB1_EDGE20 = SH.RB1_EDGE20
RB1_SIDEH = {"MEC_IS": {"D": -0.572, "se": 0.204, "nF": 909, "nA": 817}, "MEC_HO_D": -0.074, "DIR_IS": {"D": 0.118, "se": 0.109, "n": 1726},
             "DIR_HO_D": -0.426}                                                               # SIDEH report (printed, 3 dp)


# ============================================================================ variance ratio (pure, unit-tested)
def variance_ratio(r: np.ndarray, q: int = VR_Q) -> float:
    from ai_trader.research.auction_study import variance_ratio as vr

    return vr(r, q)


def vr_at(ts: np.ndarray, c: np.ndarray, t_ms: int, n: int = VR_N, q: int = VR_Q) -> float:
    """VR from the n hourly log returns of the 1h bars (open times ts, closes c) ending with the bar that closes at t_ms; NaN unless
    that bar exists and the n + 1 closes are contiguous and finite."""
    ts = np.asarray(ts, np.int64)
    j = int(np.searchsorted(ts, int(t_ms) - H1, side="left"))
    if j >= len(ts) or int(ts[j]) != int(t_ms) - H1 or j - n < 0 or int(ts[j] - ts[j - n]) != n * H1:
        return float("nan")
    x = np.asarray(c[j - n:j + 1], float)
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        return float("nan")
    return float(variance_ratio(np.diff(np.log(x)), q))


def vr_group(v: np.ndarray, hi: float = VR_HI, lo: float = VR_LO) -> np.ndarray:
    """1 (F: VR > hi), 0 (A: VR < lo), -1 (neither, or missing)."""
    v = np.asarray(v, float)
    return np.where(v > hi, 1, np.where(v < lo, 0, -1)).astype(np.int64)


# ============================================================================ ratio bars (pure, unit-tested)
def ratio_bars(pa: dict, pb: dict, mode: str = "close") -> dict:
    """1h bars of P_a / P_b on the common open times of two paths (ts, o, h, l, c). open = previous ratio close when the previous
    hour is a common bar, else o_a / o_b; 'close' mode: high / low = max / min(open, close); 'extreme' mode also h_a / l_b, l_a / h_b."""
    ta, tb = np.asarray(pa["ts"], np.int64), np.asarray(pb["ts"], np.int64)
    ts, ia, ib = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
    c = np.asarray(pa["c"], float)[ia] / np.asarray(pb["c"], float)[ib]
    o = np.asarray(pa["o"], float)[ia] / np.asarray(pb["o"], float)[ib]
    if len(ts) > 1:
        prev = np.r_[False, (ts[1:] - ts[:-1]) == H1]
        o = np.where(prev, np.r_[np.nan, c[:-1]], o)
    h, lo = np.maximum(o, c), np.minimum(o, c)
    if mode == "extreme":
        h = np.maximum(h, np.asarray(pa["h"], float)[ia] / np.asarray(pb["l"], float)[ib])
        lo = np.minimum(lo, np.asarray(pa["l"], float)[ia] / np.asarray(pb["h"], float)[ib])
    return {"ts": ts, "o": o, "h": h, "l": lo, "c": c, "ia": ia, "ib": ib}


def basket_index(R: np.ndarray, syms: list[str], first_ms: dict, coin: str, t0: int = GRID_START, elig_d: int = SH.ELIG_D,
                 min_coins: int = SH.MIN_BASKET) -> np.ndarray:
    """Hourly cumulative log index of the point-in-time leave-one-out alt basket for `coin` (membership re-evaluated each hour: non-BTC
    coins j != coin whose first bar opened >= elig_d days before the hour); an hour with fewer than min_coins present adds 0."""
    nh = R.shape[0]
    cols = [j for j, s in enumerate(syms) if s not in (BTC, coin)]
    hour_ms = t0 + np.arange(nh, dtype=np.int64) * H1
    elig = np.stack([hour_ms >= first_ms.get(syms[j], INF) + elig_d * DAY for j in cols], axis=1)
    X = np.where(elig, R[:, cols], np.nan)
    return np.cumsum(SH.basket_mean(X, min_coins))


def basket_ratio_bars(p: dict, B: np.ndarray, t0: int = GRID_START) -> dict:
    """Bars of P_coin x exp(-B) on the coin's own 1h bars (B = basket_index; bar at open ts uses B at its hour); open = previous close
    when consecutive (else the close), high / low from open and close."""
    ts = np.asarray(p["ts"], np.int64)
    h = ((ts - t0) // H1).astype(np.int64)
    ok = (h >= 0) & (h < len(B))
    ts, h = ts[ok], h[ok]
    c = np.asarray(p["c"], float)[ok] * np.exp(-B[h])
    o = c.copy()
    if len(ts) > 1:
        prev = np.r_[False, (ts[1:] - ts[:-1]) == H1]
        o = np.where(prev, np.r_[np.nan, c[:-1]], c)
    return {"ts": ts, "o": o, "h": np.maximum(o, c), "l": np.minimum(o, c), "c": c}


def to_b1(rb: dict, turnover: np.ndarray | None = None):
    import polars as pl

    n = len(rb["ts"])
    tv = np.zeros(n) if turnover is None else np.asarray(turnover, float)
    return pl.DataFrame({"ts": np.asarray(rb["ts"], np.int64), "o": rb["o"], "h": rb["h"], "l": rb["l"], "c": rb["c"], "v": np.zeros(n), "turnover": tv})


def stream_entry(sym: str, b1) -> dict | None:
    """bn_stream's per-symbol construction (stopbn.data, frozen pieces) on any 1h bar frame: 4h frame (robust_bc stop sigma), spec A
    zoo_ew signal masked on the first lookback_bars() closes, the 1h path. None when the frame is not warm."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn import common as SC
    from ai_trader.research.stopbn import data as SD

    if b1.height < 24 * 60:
        return None
    f4 = SD.frame_4h(sym, b1)
    sg = TS.signals_from_frame(sym, f4, SC.AS_OF)
    if not sg.warm:
        return None
    lb = TS.lookback_bars()
    sv = np.asarray(sg.s["zoo_ew"], float).copy()
    sv[:lb] = np.nan
    return {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": SD.path_1h(b1)}


def walk_entry(sym: str, d: dict, start_ms: int, end_ms: int, k: float = K) -> tuple[list[dict], dict | None]:
    from ai_trader.research.tstop import core as TK

    return TK.walk_symbol(sym, d, k, start_ms, end_ms)


def pair_r(side, E, S, X, b0, b1, costs: dict) -> np.ndarray:
    """Net R of an equal-notional pair trade (long / short the alt, short / long BTC) from the ratio's entry E, stop S and exit X and
    BTC's prices at entry b0 and exit b1 (module doc)."""
    side, E, S, X, b0, b1 = (np.asarray(v, float) for v in (side, E, S, X, b0, b1))
    c_in = (costs["maker"] + costs["peg_slip"]) / 1e4
    c_out = (costs["taker"] + costs["slip"]) / 1e4
    gb = b1 / b0
    ga = (X / E) * gb
    s = np.abs(E - S) / E
    return (side * (ga - gb) - 2 * c_in - c_out * (ga + gb)) / (s + 2 * (c_in + c_out))


def close_at(ts: np.ndarray, c: np.ndarray, t_ms) -> np.ndarray:
    """Close of the 1h bar that closes exactly at t_ms (NaN if absent)."""
    ts = np.asarray(ts, np.int64)
    t = np.atleast_1d(np.asarray(t_ms, np.int64)) - H1
    if len(ts) == 0:
        return np.full(len(t), np.nan)
    j = np.clip(np.searchsorted(ts, t), 0, len(ts) - 1)
    return np.where(ts[j] == t, np.asarray(c, float)[j], np.nan)


# ============================================================================ the exit overlay (pure, unit-tested)
def first_turn(close_ms: np.ndarray, sr: np.ndarray, side: int, entry_ms: int, exit_ms: int, state: bool = False) -> int | None:
    """Index into close_ms of the first 4h close t with entry < t < exit where side x sr(t) < 0 and (unless `state`) side x sr at the
    previous close >= 0; NaN sr never triggers and a NaN previous value blocks the turn. None if no such close."""
    i0 = int(np.searchsorted(close_ms, entry_ms, side="right"))
    i1 = int(np.searchsorted(close_ms, exit_ms, side="left"))
    if i1 <= i0:
        return None
    x = side * np.asarray(sr[i0:i1], float)
    neg = np.isfinite(x) & (x < 0)
    if not state:
        prev = side * np.asarray(sr[i0 - 1:i1 - 1], float) if i0 >= 1 else np.r_[np.nan, side * np.asarray(sr[i0:i1 - 1], float)]
        neg &= np.isfinite(prev) & (prev >= 0)
    j = np.flatnonzero(neg)
    return None if len(j) == 0 else i0 + int(j[0])


# ============================================================================ statistics (pure, unit-tested)
def cell_sums(y: np.ndarray, grp: np.ndarray, side: np.ndarray, blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per block (G) and cell (short F, short A, long F, long A) the sums and counts of y over trades with grp in {0, 1}."""
    m = grp >= 0
    ub, inv = np.unique(blk[m], return_inverse=True)
    cell = np.where(side[m] < 0, 0, 2) + np.where(grp[m] == 1, 0, 1)
    G = len(ub)
    S = np.zeros((G, 4))
    N = np.zeros((G, 4))
    np.add.at(S, (inv, cell), y[m])
    np.add.at(N, (inv, cell), 1.0)
    return S, N, ub


def strat_stat(S: np.ndarray, N: np.ndarray, pooled: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Side-stratified D = sum_side w_side (mean F - mean A), w_side = the side's share of the grouped trades (a side with an empty
    group gets weight 0), with the linearised CR1 se over blocks; `pooled` ignores side (one stratum). S, N: (..., G, 4)."""
    S, N = np.asarray(S, float), np.asarray(N, float)
    if pooled:
        S = np.stack([S[..., 0] + S[..., 2], S[..., 1] + S[..., 3], np.zeros(S.shape[:-1]), np.zeros(S.shape[:-1])], axis=-1)
        N = np.stack([N[..., 0] + N[..., 2], N[..., 1] + N[..., 3], np.zeros(N.shape[:-1]), np.zeros(N.shape[:-1])], axis=-1)
    tS, tN = S.sum(-2), N.sum(-2)
    G = S.shape[-2]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = tS / tN
        ns = np.stack([tN[..., 0] + tN[..., 1], tN[..., 2] + tN[..., 3]], axis=-1)
        live = np.stack([(tN[..., 0] > 0) & (tN[..., 1] > 0), (tN[..., 2] > 0) & (tN[..., 3] > 0)], axis=-1)
        ns = np.where(live, ns, 0.0)
        w = ns / ns.sum(-1, keepdims=True)
        dF = np.stack([np.nan_to_num(m[..., 0] - m[..., 1]), np.nan_to_num(m[..., 2] - m[..., 3])], axis=-1)
        D = (w * dF).sum(-1)
        coef = np.stack([w[..., 0] / tN[..., 0], -w[..., 0] / tN[..., 1], w[..., 1] / tN[..., 2], -w[..., 1] / tN[..., 3]], axis=-1)
        coef = np.nan_to_num(coef, nan=0.0, posinf=0.0, neginf=0.0)
        z = ((S - np.nan_to_num(m)[..., None, :] * N) * coef[..., None, :]).sum(-1)
        se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(-1))
        t = np.where(se > 0, D / se, np.nan)
    return D, se, t


def strat_cell(y, grp, side, blk, pooled: bool = False) -> dict:
    S, N, ub = cell_sums(np.asarray(y, float), np.asarray(grp), np.asarray(side), np.asarray(blk))
    D, se, t = strat_stat(S, N, pooled)
    tN = N.sum(0)
    return {"D": float(D), "se": float(se), "t": float(t), "G": int(len(ub)), "n_short_F": int(tN[0]), "n_short_A": int(tN[1]),
            "n_long_F": int(tN[2]), "n_long_A": int(tN[3])}


def centre_cells(y: np.ndarray, grp: np.ndarray, side: np.ndarray) -> np.ndarray:
    """y minus its (side, group) cell mean (a planted zero for every within-side difference)."""
    yc = np.asarray(y, float).copy()
    for sd in (-1, 1):
        for g in (0, 1):
            m = (side == sd) & (grp == g)
            if m.any():
                yc[m] -= yc[m].mean()
    return yc


def strat_blockboot(yc, grp, side, blk, rng, k: int, delta: float = 0.0, pooled: bool = False) -> dict:
    """Whole-block bootstrap worlds of the stratified statistic on cell-centred y (+ delta on group F: power)."""
    y = np.asarray(yc, float) + delta * (np.asarray(grp) == 1)
    S, N, _ = cell_sums(y, np.asarray(grp), np.asarray(side), np.asarray(blk))
    G = S.shape[0]
    J = rng.integers(0, G, size=(k, G))
    D, se, t = strat_stat(S[J], N[J], pooled)
    return {"D": D, "se": se, "t": t}


def strat_label_worlds(y, grp, side, blk, day, nd, fam: str, rng, k: int, pooled: bool = False) -> dict:
    """perm30: group labels permuted within 30-day block x side (centred); dayshift: labels from trades on circularly shifted days (shift >= 30
    days; specliq.common.shift_labels), centred over the worlds (shape only)."""
    from ai_trader.research.specliq import common as SQ

    Ds, ses = [], []
    key = blk * 2 + (side > 0)
    for _ in range(k):
        if fam == "perm30":
            L = SQ.perm_within(grp, key, rng)
        elif fam == "dayshift":
            L = SQ.shift_labels(grp, day, nd, int(rng.integers(SHIFT_MIN_D, max(nd - SHIFT_MIN_D, SHIFT_MIN_D + 1))), rng)
        else:
            raise ValueError(fam)
        S, N, _ = cell_sums(y, L, side, blk)
        D, se, _ = strat_stat(S, N, pooled)
        Ds.append(float(D))
        ses.append(float(se))
    D, se = np.asarray(Ds), np.asarray(ses)
    D = D - np.nanmean(D)                     # both centred (premise fix 1: perm30 was off-centre, E1 t* q95 -0.30)
    return {"D": D, "se": se, "t": np.where(se > 0, D / se, np.nan)}


def flip1(y: np.ndarray, blk: np.ndarray, rng, k: int) -> dict:
    """Block sign-flip worlds of a one-sample CR1 mean (each block's sum keeps or flips its sign)."""
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max()) + 1
    S = np.bincount(inv, weights=y, minlength=G)
    Nn = np.bincount(inv, minlength=G).astype(float)
    sg = np.where(rng.random((k, G)) < 0.5, -1.0, 1.0)
    s = sg * S
    n = Nn.sum()
    m = s.sum(1) / n
    z = s - m[:, None] * Nn
    se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1)) / n
    return {"D": m, "se": se, "t": np.where(se > 0, m / se, np.nan)}


def power_hi(D, se, hi, delta) -> float:
    D, se = np.asarray(D, float), np.asarray(se, float)
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    return float(np.mean(ok & ((D + delta) / np.where(ok, se, 1.0) > hi) & (D + delta > 0)))


def size(T: dict, thr: dict) -> dict:
    return {f: {"false_hi": float(np.nanmean(v["t"] > thr["hi"])), "false_lo": float(np.nanmean(v["t"] < thr["lo"])),
                "bare_t_false_hi": float(np.nanmean(v["t"] > 1.645)), "bare_t_false_lo": float(np.nanmean(v["t"] < -1.645)),
                "t_q05": float(np.nanpercentile(v["t"], 5)), "t_q95": float(np.nanpercentile(v["t"], 95))} for f, v in T.items()}


def single(T: dict, ref: str) -> dict:
    q = {"hi": float(np.nanpercentile(T[ref]["t"], 95)), "lo": float(np.nanpercentile(T[ref]["t"], 5))}
    return {"lines": q, "false_hi": {f: float(np.nanmean(v["t"] > q["hi"])) for f, v in T.items() if f != ref},
            "false_lo": {f: float(np.nanmean(v["t"] < q["lo"])) for f, v in T.items() if f != ref}}


def verdicts_pos(cells: dict, era_clause: bool) -> dict:
    """H1 is D > 0. IS supports iff pooled D > 0 and t > hi_IS (and, with the era clause, no IS era t < lo_era); contradicts iff pooled
    t < lo_IS; HO supports iff IS supports and HO D > 0 and t > hi_HO; HO contradicts iff HO t < lo_HO; inconclusive otherwise."""
    c = cells["IS"]
    era_ok = (not era_clause) or all(cells[e]["t"] >= cells[e]["lo"] for e in IS_ERAS)
    v_is = "supports" if (c["D"] > 0 and c["t"] > c["hi"] and era_ok) else ("contradicts" if c["t"] < c["lo"] else "inconclusive")
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["D"] > 0 and h["t"] > h["hi"]) else ("contradicts" if h["t"] < h["lo"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/specq" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/specq/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def savez(name: str, **arr) -> Path:
    p = guard(OUT / name)
    np.savez_compressed(p, **arr)
    return p


def load_npz(name: str) -> dict:
    f = np.load(OUT / name, allow_pickle=False)
    return {k: f[k] for k in f.files}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed and its inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("SPECQ: premise.json missing (run specq.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"SPECQ: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"SPECQ: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("SPECQ_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "specq_ledger_root"))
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
