"""LEADS shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 3 LEADS; charter v4): constants, the Bybit-only open-state
panel with the card's driver point (DRVEXT's replica on by1h bars), R72 with its BTC-beta-hedged, basket-hedged and fixed-horizon
companions, the Binance universe-L stop-cascade states on EDGE20's stream with the live rule's same-bet classes (CLUSX's frozen bn1h
rows read through edge20.book.Classes), the two-class contrast with its CR1 se, the null families, guarded writes, the RB-1 gate and the
captured appends.

Ids: D-LEADS-P (premise, descriptive), MEC-DRVHEDGE-BY (post hoc re-test, prior 0.03: on BYSTREAM's frozen Bybit-only stream, at the
4h closes of open trades >= 24 h old, mean BTC-beta-hedged R72 where the card's driver point is on - where it is off < 0, IS
2025-02 .. 2026-06), MEC-CASC2-BN (post hoc re-test, prior 0.03: on EDGE20's Binance universe-L stream, mean R72 of open trades >= 24 h
old at a close where two or more same-bet mates stopped - at a close where exactly one did < 0, E1-E3 pooled) and IP-1 later reads
where the premise's holdout power is below 0.5.

DRVHEDGE STATES (by): every trade of the frozen stream (no BTC trade exists on it); states are the UTC 4h closes t with
  t >= entry + 24 h and t < min(own exit, BY_END) (oiexh.common.state_idx's rule on the 4h grid). R72 and its x instant: clusexit.common
  .r72 on casclong/by1h (H-CH3D-1's unit: stop on 1h bars, gap fills at the open, rule exit ignored). The driver point: drvext.common's
  replica of challenge3d.v1 driver_block (btc_series on by1h BTCUSDT at BTC's 4h grid, beta_at on the coin's and BTC's joined 1h
  closes, fav_dir, point at DRIVER_SIG24 0.5). hR72 (registered, premise fix 1) = R72 - beta x side x ln(BTC close at x / BTC close at
  t) / |ln(stop / entry)| (drvext.common.hedged's construction, the seen lead's own statistic; NaN where beta is None). Arms: net R72;
  basket-hedged R72 (R72 - side x the move of SPECLIQ's frozen Bybit-only basket over (t, x] / |ln(stop / entry)|, clusexit's arm);
  fixed-horizon R72 (no stop; side x ln(P_t+72h / P_t) / |ln(stop / entry)|) and its BTC-beta-hedged version.
CASC2 STATES (bn): EDGE20's stream walked by edge20.book.walk (frozen); pairs (survivor o, stopped mate m) by clusexit.common.stop_pairs
  (same direction, different coin, o open >= 24 h at the trigger close c = the first 4h close at or after m's stop print, o's exit after
  c); the same-bet code table at the origin in force at the pair's later entry (clusexit.common.pair_codes): edge20.book.Classes('lab')
  per origin, i.e. a coin in the live rule's btc_beta class (BTC, |btc corr| > 0.7, or too short: fail closed) shares code 0, a coin in a
  non-singleton 'lab' cluster shares that cluster's code, else -1 (premise fix 2: the rows alone exclude btc_beta coins, which from 2025
  are most of universe L). State (o, c) in the universe iff >= 1 eligible pair; n_same = its same-bet stopped mates; cascade iff
  n_same >= 2, one-stop iff n_same == 1. R72 from the stream's own bn1h paths (clusexit.common.r72). Arms: 'all' partition + btc_beta;
  'lab' without the btc_beta class; basket-hedged R72 (SIDEH's leave-one-out equal-weight alt basket, constituents known at c); the
  fixed-horizon R72; cascade vs CLUSEXIT's placebo comparator (share of persistent relabels under which the state is a cascade).

Inputs are read-only: BYSTREAM's frozen stream (bystream.common.gate / read_stream), casclong/by1h, SPECLIQ's frozen features.npz,
EDGE20's stream (edge20.book.stream / walk), CLUSX's frozen bn1h rows, the desk's challenge module (imported, never edited), DRVEXT /
CLUSEXIT / CLUSRISK / OIEXH / SIDEH / SPECLIQ frozen functions (imported). Derived data go to data/research/leads/ (guarded, < 20 MB).
Nothing is downloaded or deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most.
Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.clusexit import common as CX
from ai_trader.research.drvext import common as DX
from ai_trader.research.edge20 import common as E20

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "leads"
CAP = OUT / "append"
VERSION = "leads.v1"
PROGRAMME = "LEADS"
SEED = 20270226
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
INF = np.iinfo(np.int64).max

# ---------------------------------------------------------------- DRVHEDGE (Bybit-only)
BY_SEGS = BS.SEGS                               # IS 2024-07-01 .. 2026-06-30 (states from 2025-02), HO 2026-07-01 .. 12-29
BY_SEG_LIST = ("IS", "HO")
BY_END = BS.BY_END
BTC = "BTCUSDT"
MIN_AGE_H = 24
H_R72 = 72
SIG_TAIL = 168
ON, OFF, NA = DX.ON, DX.OFF, DX.NA
BASKET_T0 = CX.GRID_START                       # SPECLIQ's basket grid start (2024-12-01)
# ---------------------------------------------------------------- CASC2 (Binance universe L)
ERAS = E20.ERAS
BN_END = E20.BN_END
BN_START = E20.BN_START
IS_ERAS = ("E1", "E2", "E3")
BN_CELLS = ("IS", "E1", "E2", "E3", "HO")
CASC, ONE, NONE = 2, 1, 0
PART = "lab"                                    # edge20.book.Classes arm 'lab' with its btc_beta class (the live rule's same-bet classes)
ARM_PARTS = ("all", "lab_nobb")
# ---------------------------------------------------------------- nulls, power
N_PLACEBO = 40                                  # DRVEXT family A: shifts resampled as whole blocks
N_BOOT_PLACEBO = 250
N_RAW = 200                                     # DRVEXT family C: raw placebo worlds (the first N_PLACEBO are A's shifts)
N_OOD = 60                                      # fresh shifts for the out-of-design raw check
PLACEBO_MIN_D = 90
REPAIR_B = (30, 90)
N_RW_BY = 100                                   # CHMOM's random-walk worlds (real stop geometry, sigma, labels)
N_WORLD = 1000                                  # CLUSEXIT's families, per family
N_RW_BN = 500
SHIFT_MIN_D = 30
EFFECTS = (0.10, 0.20, 0.30)                    # planted negative gaps (R72 units)
EFFECT = 0.20                                   # DRVEXT's E2 hedged gap; the IP-1 reference effect for both ids
HAIRCUT = 0.5                                   # DCHK22
BY_FAMS = ("placebo", "repair_30", "repair_90", "placebo_raw", "placebo_raw_onesided", "rw")
BN_FAMS = ("persistent", "rename", "monthly", "dayshift", "blockboot+", "blockboot-", "rw")

IDS = ("D-LEADS-P", "MEC-DRVHEDGE-BY", "MEC-CASC2-BN")
FAMILY = {"D-LEADS-P": "DESKAUD", "MEC-DRVHEDGE-BY": "DESKAUD", "MEC-CASC2-BN": "DESKAUD", "MEC-DRVHEDGE-BY-L": "DESKAUD",
          "MEC-CASC2-BN-L": "DESKAUD"}
PRIOR = {"MEC-DRVHEDGE-BY": 0.03, "MEC-CASC2-BN": 0.03, "MEC-DRVHEDGE-BY-L": 0.03, "MEC-CASC2-BN-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ small pure helpers (unit-tested)
def state_times(entry_ms: int, exit_ms: int, end_ms: int, min_age_h: int = MIN_AGE_H) -> np.ndarray:
    """UTC 4h closes t with t >= entry + min_age_h and t < min(exit, end_ms)."""
    t0 = ((int(entry_ms) + min_age_h * H1 + H4 - 1) // H4) * H4
    t1 = min(int(exit_ms), int(end_ms))
    return np.arange(t0, t1, H4, dtype=np.int64) if t1 > t0 else np.zeros(0, np.int64)


def roll_sd(c: np.ndarray, n: int = SIG_TAIL) -> np.ndarray:
    """sd (ddof 1) of the last n 1h log returns ending at each bar (NaN with fewer than 24 returns)."""
    c = np.asarray(c, float)
    r = np.concatenate([[np.nan], np.diff(np.log(c))])
    ok = np.isfinite(r)
    rr = np.where(ok, r, 0.0)
    cs, cs2, cn = (np.concatenate([[0.0], np.cumsum(x)]) for x in (rr, rr * rr, ok.astype(float)))
    i = np.arange(len(c)) + 1
    j = np.maximum(i - n, 0)
    k = cn[i] - cn[j]
    s, s2 = cs[i] - cs[j], cs2[i] - cs2[j]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (s2 - s * s / k) / (k - 1)
    return np.where(k >= 24, np.sqrt(np.maximum(v, 0.0)), np.nan)


def cstat(cb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise D = mean A - mean B, CR1 se over blocks and t from (4, G) or (k, 4, G) block sums (oiexh.common.contrast_t's
    formula, with se returned)."""
    cb = np.asarray(cb, float)
    if cb.ndim == 2:
        cb = cb[None]
    nA, sA, nB, sB = cb[:, 0], cb[:, 1], cb[:, 2], cb[:, 3]
    G = nA.shape[1]
    NA_, NB_ = nA.sum(1), nB.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mA, mB = sA.sum(1) / NA_, sB.sum(1) / NB_
        D = mA - mB
        z = (sA - mA[:, None] * nA) / NA_[:, None] - (sB - mB[:, None] * nB) / NB_[:, None]
        se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1))
        t = np.where(se > 0, D / se, np.nan)
    return D, se, t


def blocks_cb(blk: np.ndarray, lab: np.ndarray, y: np.ndarray, G: int, a: int, b: int) -> np.ndarray:
    return DX.contrast_blocks(blk, lab, y, G, a, b)


def resample(cc: np.ndarray, k: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whole-block bootstrap of centred block sums cc (4, G): (D*, se*, t*) of k worlds (true D = 0)."""
    G = cc.shape[1]
    J = rng.integers(0, G, size=(k, G))
    return cstat(np.stack([cc[q][J] for q in range(4)], axis=1))


def lines(tn: dict) -> dict:
    """hi = the largest q95, lo = the smallest q05 of t* over the families (the widest line wins)."""
    fin = [np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for v in tn.values()]
    return {"hi": float(max(np.percentile(v, 95) for v in fin if len(v))), "lo": float(min(np.percentile(v, 5) for v in fin if len(v)))}


def pvals(t: float, tn: dict) -> tuple[float, float]:
    """p_hi / p_lo = the largest over the families of P(t* >= t) / P(t* <= t) (+1 rule)."""
    nz = [np.asarray(x, float)[np.isfinite(np.asarray(x, float))] for x in tn.values()]
    ph = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in nz)
    return ph, pl


def power_neg(D: np.ndarray, se: np.ndarray, lo: float, delta: float) -> float:
    """P((D* - delta) / se* < lo and D* - delta < 0): planting -delta on class A shifts D by exactly -delta and leaves the CR1 se
    unchanged (every block's influence z_g is invariant), so this is exact on each world."""
    D, se = np.asarray(D, float), np.asarray(se, float)
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(((D[ok] - delta) / se[ok] < lo) & (D[ok] - delta < 0)))


def cell_reading(D: float, se: float, thr: dict, tn: dict) -> dict:
    """H1 negative: pass iff D < 0 and t < lo; contra iff t > hi; decisive p = p_lo."""
    t = D / se if (se and np.isfinite(se) and se > 0) else float("nan")
    ph, pl = pvals(t, tn)
    return {"D": float(D), "se": float(se), "t": float(t), "lo": thr["lo"], "hi": thr["hi"], "p_lo": pl, "p_hi": ph,
            "ub": float(D - thr["lo"] * se), "pass": bool(D < 0 and t < thr["lo"]), "contra": bool(t > thr["hi"])}


def seg_verdicts(c_is: dict, c_ho: dict) -> dict:
    v_is = "supports" if c_is.get("pass") else ("contradicts" if c_is.get("contra") else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and c_ho.get("pass")) else ("contradicts" if c_ho.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def rw_r72(d: np.ndarray, s1: np.ndarray, den: np.ndarray, rng, h: int = H_R72) -> np.ndarray:
    """CHMOM's random-walk world: per state a driftless Gaussian 1h log path with the state's own sigma_1h, stopped at its real
    log distance to the stop d (>= 0); R72 = -d / den if touched, else the 72 h move / den (no information by construction)."""
    n = len(d)
    out = np.full(n, np.nan)
    ok = np.isfinite(d) & np.isfinite(s1) & (s1 > 0) & np.isfinite(den) & (den > 0)
    ix = np.flatnonzero(ok)
    for a in range(0, len(ix), 20000):
        jj = ix[a:a + 20000]
        x = np.cumsum(rng.standard_normal((len(jj), h), dtype=np.float32) * s1[jj, None].astype(np.float32), axis=1)
        dd = np.maximum(d[jj], 0.0)
        hit = x.min(1) <= -dd
        out[jj] = np.where(hit, -dd, x[:, -1]) / den[jj]
    return out


def era_block(t: np.ndarray) -> np.ndarray:
    """30-day blocks from each era's start, unique across eras (era k -> 1000 k + block); -1 outside every era."""
    t = np.asarray(t, np.int64)
    out = np.full(len(t), -1, np.int64)
    for k, e in enumerate(("E1", "E2", "E3", "HO")):
        lo, hi = ERAS[e]
        m = (t >= lo) & (t < hi)
        out[m] = 1000 * k + E20.block_ids(t[m], lo)
    return out


def bn_cell(t: np.ndarray, cell: str) -> np.ndarray:
    t = np.asarray(t, np.int64)
    if cell == "IS":
        return (t >= ERAS["E1"][0]) & (t < ERAS["E3"][1])
    lo, hi = ERAS[cell]
    return (t >= lo) & (t < hi)


def by_seg(t: np.ndarray, sg: str) -> np.ndarray:
    lo, hi = BY_SEGS[sg]
    t = np.asarray(t, np.int64)
    return (t >= lo) & (t < hi)


def by_block(t: np.ndarray, sg: str) -> np.ndarray:
    lo, _ = BY_SEGS[sg]
    return E20.block_ids(np.asarray(t, np.int64), lo)


def compress(blk: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(blk, return_inverse=True)
    return inv.astype(np.int64), int(inv.max() + 1) if len(inv) else 0


# ============================================================================ DRVHEDGE: the by panel
def as_path(b: dict) -> dict:
    return {k: np.asarray(b[k]) for k in ("ts", "o", "h", "l", "c")}


def by_panel(S: dict, bars_of, btc: dict, end_ms: int, cum: np.ndarray | None = None, basket_t0: int = BASKET_T0) -> dict:
    """One row per (trade, 4h close) state: trade, sym, t, side, den, R72, tx, fh72, beta, dlnB (to x), dlnB72, bk (basket move to
    x), d_stop (log distance to the stop at t), s1 (the coin's sigma_1h at t)."""
    sym = np.asarray(S["symbol"], dtype=object)
    syms = sorted(set(sym.tolist()))
    btc_end = int(btc["ts"][-1]) + H1
    cols: dict[str, list] = {k: [] for k in ("trade", "sym", "t", "side", "den", "R72", "tx", "fh72", "beta", "dlnB", "dlnB72", "bk", "d_stop", "s1")}
    missing = []
    for js, s in enumerate(syms):
        ii = np.flatnonzero(sym == s)
        b = bars_of(s)
        if b is None:
            missing.append(s)
            continue
        J = DX.joined(b, btc)
        sd1 = roll_sd(b["c"])
        last_end = int(b["ts"][-1]) + H1
        for i in ii:
            t = state_times(int(S["entry_ms"][i]), int(S["exit_i"][i]), end_ms)
            if len(t) == 0:
                continue
            kb = np.searchsorted(b["ts"] + H1, t, side="right") - 1
            t = t[kb >= 0]
            kb = kb[kb >= 0]
            if len(t) == 0:
                continue
            n = len(t)
            sd_, e_, st_ = int(S["side"][i]), float(S["entry"][i]), float(S["stop"][i])
            den = abs(math.log(st_ / e_))
            r, tx = CX.r72(b, np.full(n, sd_), np.full(n, e_), np.full(n, st_), t)
            pt = b["c"][kb]
            p72 = CX.close_at(b, t + H_R72 * H1)
            fh = np.where(t + H_R72 * H1 <= last_end, sd_ * (np.log(p72) - np.log(pt)) / den, np.nan)
            bt = CX.close_at(btc, t)
            with np.errstate(invalid="ignore", divide="ignore"):
                dlb = np.where((tx > 0) & (tx <= btc_end), np.log(CX.close_at(btc, np.maximum(tx, 0)) / bt), np.nan)
                dlb72 = np.where(t + H_R72 * H1 <= btc_end, np.log(CX.close_at(btc, t + H_R72 * H1) / bt), np.nan)
                if cum is not None:
                    bk = np.where(tx > 0, CX.basket_level(cum, np.maximum(tx, 0), basket_t0) - CX.basket_level(cum, t, basket_t0), np.nan)
                else:
                    bk = np.full(n, np.nan)
            cols["trade"].append(np.full(n, i))
            cols["sym"].append(np.full(n, js))
            cols["t"].append(t)
            cols["side"].append(np.full(n, sd_))
            cols["den"].append(np.full(n, den))
            cols["R72"].append(r)
            cols["tx"].append(tx)
            cols["fh72"].append(fh)
            cols["beta"].append(DX.beta_at(J, t))
            cols["dlnB"].append(dlb)
            cols["dlnB72"].append(dlb72)
            cols["bk"].append(bk)
            cols["d_stop"].append(sd_ * (np.log(pt) - math.log(st_)))
            cols["s1"].append(sd1[kb])
    P = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    for k in ("trade", "sym", "t", "side", "tx"):
        P[k] = P[k].astype(np.int64)
    P["syms"] = syms
    P["missing"] = missing
    return P


def by_btc_grid(btc: dict, end_ms: int) -> dict:
    """BTC's driver series on the UTC 4h grid from its first bar to end_ms (drvext.common.btc_series: the replica as of t)."""
    g0 = ((int(btc["ts"][0]) + H4 - 1) // H4) * H4
    g = np.arange(g0, end_ms + H4, H4, dtype=np.int64)
    bs = DX.btc_series(btc, g)
    bs["grid"] = g
    bs["valid"] = np.isfinite(bs["gap_up"]) & np.isfinite(bs["gap_dn"])
    return bs


def by_label(P: dict, bs: dict) -> dict:
    """gi, fav and the point (ON / OFF / NA) per state; hR72 (registered) and the arms."""
    g = bs["grid"]
    gi = DX.grid_index(g, P["t"])
    fav = DX.fav_dir(P["side"], P["beta"])
    lab = DX.labels(bs["gap_up"], bs["gap_dn"], gi, fav)
    with np.errstate(invalid="ignore"):
        hR = P["R72"] - P["beta"] * P["side"] * P["dlnB"] / P["den"]
        hbk = P["R72"] - P["side"] * P["bk"] / P["den"]
        hfh = P["fh72"] - P["beta"] * P["side"] * P["dlnB72"] / P["den"]
    return {"gi": gi, "fav": fav, "lab": lab, "hR72": hR, "hR72_bk": hbk, "hfh72": hfh}


# ============================================================================ CASC2: the bn states
def class_table(symbols: list[str], rows: list[dict], arm: str = PART) -> np.ndarray:
    """(origins, symbols) same-bet codes from edge20.book.Classes (frozen): 'lab' / 'all' = the arm's non-singleton clusters plus
    the btc_beta class as code 0 (the live rule's classes); 'lab_nobb' = the 'lab' clusters only. -1 = no class (shares nothing)."""
    from ai_trader.research.edge20 import book as EB

    Cl = EB.Classes(list(symbols), {}, rows)
    base = "lab" if arm == "lab_nobb" else arm
    tab = Cl.table(base)
    T = np.full((len(tab), len(symbols)), -1, np.int64)
    for q, row in enumerate(tab):
        codes: dict[str, int] = {"btc_beta": 0}
        for j, s in enumerate(symbols):
            c = row.get(s) or frozenset()
            if "btc_beta" in c:
                if arm != "lab_nobb":
                    T[q, j] = 0
                continue
            g = [x for x in c if x.startswith("clus:")]
            if g:
                T[q, j] = codes.setdefault(g[0], len(codes))
    return T


def bn_pairs(S: dict) -> dict:
    return CX.stop_pairs(S["symbol"], S["side"], S["entry_ms"], S["exit_i"], S["why"], MIN_AGE_H, True)


def bn_states(S: dict, P: dict, T: np.ndarray, rows: list[dict], sym_i: np.ndarray) -> dict:
    """States (o, c) and, under code table T, the eligible / same-bet pair flags, n_same per state, the cascade label and the pair ->
    state map for the relabel worlds."""
    inv, so, sc = CX.states_of(P)
    n = len(so)
    PC = CX.pair_codes(P, S["entry_ms"].astype(np.int64), sym_i, rows)
    el, same = CX.same_el(T, PC)
    E = CX.any_by(inv, el, n)
    nsame = np.bincount(inv, weights=same.astype(float), minlength=n).astype(np.int64)
    nstop = np.bincount(inv, minlength=n).astype(np.int64)
    lab = np.where(nsame >= 2, CASC, np.where(nsame == 1, ONE, NONE)).astype(np.int8)
    pk = np.flatnonzero(el)
    return {"inv": inv, "so": so, "sc": sc, "n": n, "E": E, "nsame": nsame, "nstop": nstop, "lab": lab, "PC": PC,
            "sub": {k: v[pk] for k, v in PC.items()}, "pst": inv[pk]}


def relabel_lab(T: np.ndarray, Z: dict, rng, mode: str) -> np.ndarray:
    """Cascade labels of every state under a placebo code table (clusexit.common.relabel_table: 'persistent' / 'monthly' size-
    preserving random partitions of each origin's eligible pool, 'rename' a random renaming of the coins); pairs stay restricted to
    the real eligible pool."""
    _, s = CX.same_el(CX.relabel_table(T, rng, mode), Z["sub"])
    ns = np.bincount(Z["pst"], weights=s.astype(float), minlength=Z["n"])
    return np.where(ns >= 2, CASC, np.where(ns == 1, ONE, NONE)).astype(np.int8)


def bn_outcomes(S: dict, so: np.ndarray, sc: np.ndarray, paths: dict, R: np.ndarray, syms_r: list[str], first_ms: dict,
                t0: int = BN_START) -> dict:
    """Per state: R72 and its x instant (clusexit.common.r72 on the stream's own 1h path), the fixed-horizon R72, the leave-one-out
    equal-weight alt-basket move over bars closing in (c, x] (SIDEH's construction, constituents known at c), d_stop, s1, den."""
    from ai_trader.research.sideh import common as SH

    n = len(so)
    out = {k: np.full(n, np.nan) for k in ("R72", "fh72", "bk", "d_stop", "s1", "den")}
    out["tx"] = np.full(n, -1, np.int64)
    sym = np.asarray(S["symbol"], dtype=object)[so]
    for s in sorted(set(sym.tolist())):
        kk = np.flatnonzero(sym == s)
        b = as_path(paths[s])
        o = so[kk]
        t = sc[kk]
        side, ent, stp = S["side"][o].astype(np.int64), np.asarray(S["entry"], float)[o], np.asarray(S["stop"], float)[o]
        r, tx = CX.r72(b, side, ent, stp, t)
        den = np.abs(np.log(stp / ent))
        pt = CX.close_at(b, t)
        last_end = int(b["ts"][-1]) + H1
        with np.errstate(invalid="ignore", divide="ignore"):
            fh = np.where(t + H_R72 * H1 <= last_end, side * (np.log(CX.close_at(b, t + H_R72 * H1)) - np.log(pt)) / den, np.nan)
        kb = np.searchsorted(b["ts"] + H1, t, side="right") - 1
        sd1 = roll_sd(b["c"])
        out["R72"][kk], out["tx"][kk], out["fh72"][kk], out["den"][kk] = r, tx, fh, den
        out["d_stop"][kk] = side * (np.log(pt) - np.log(stp))
        out["s1"][kk] = np.where(kb >= 0, sd1[np.maximum(kb, 0)], np.nan)
        for q, k in enumerate(kk):
            if tx[q] <= 0:
                continue
            cols = SH.constituents(syms_r, first_ms, s, int(t[q]))
            h0, h1 = SH.window(int(t[q]), int(tx[q]), t0)
            h0, h1 = max(h0, 0), min(max(h1, h0), R.shape[0])
            out["bk"][k] = float(SH.basket_mean(R[h0:h1][:, cols]).sum()) if cols else np.nan
    with np.errstate(invalid="ignore"):
        out["hR72"] = out["R72"] - S["side"][so] * out["bk"] / out["den"]
    return out


def bn_returns(st: dict, t0: int = BN_START, t1: int = BN_END + 10 * DAY) -> tuple[np.ndarray, list[str], dict]:
    from ai_trader.research.sideh import common as SH

    syms = list(st["symbols"])
    nh = int((t1 - t0) // H1)
    R = np.full((nh, len(syms)), np.nan, np.float32)
    first = {}
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = SH.coin_returns(np.asarray(p["ts"]), np.asarray(p["c"]), t0, nh)
        first[s] = int(np.asarray(p["ts"])[0]) if len(p["ts"]) else INF
    return R.astype(np.float64), syms, first


def trades_arrays(trades: list[dict]) -> dict:
    S = {"symbol": np.asarray([t["symbol"] for t in trades], dtype=object), "side": np.asarray([int(t["side"]) for t in trades], np.int64),
         "entry_ms": np.asarray([int(t["entry_ms"]) for t in trades], np.int64),
         "exit_i": np.asarray([INF if t.get("exit_ms") is None else int(t["exit_ms"]) for t in trades], np.int64),
         "why": np.asarray([str(t.get("why")) for t in trades], dtype=object), "entry": np.asarray([float(t["entry"]) for t in trades]),
         "stop": np.asarray([float(t["stop"]) for t in trades]),
         "R": np.asarray([np.nan if t.get("net_r") is None else float(t["net_r"]) for t in trades])}
    return S


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/leads" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/leads/)")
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


def load_npz(name: str) -> dict:
    f = np.load(OUT / name, allow_pickle=False)
    return {k: f[k] for k in f.files}


def gate() -> dict:
    """RB-1: BYSTREAM's gate, then premise.json all_pass with its inputs unchanged."""
    BS.gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("LEADS: premise.json missing (run leads.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"LEADS: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"LEADS: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("LEADS_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "leads_ledger_root"))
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
