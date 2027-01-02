"""CLUSEXIT shared pieces (IDEATION-23 2027-01-02b, commit 47a6c07, programme 5 CLUSEXIT; charter v4): constants, the post-stop
pairs and states on BYSTREAM's frozen Bybit-only stream, R72 from by1h paths (H-CH3D-1's unit, OIEXH's construction), the budget-
matched placebo comparator (BYBOOK / CLUSRISK relabels), the studentized state-time block CR1 difference, the null families
(CLUSRISK's three placebo structures, day-shifted labels, whole-block bootstraps of both skews), the cluster-exit overlay with its
design-null families, guarded writes, the RB-1 gate and the captured appends.

Ids: D-CLUSEXIT-P (premise, descriptive), MEC-CLUS-POSTSTOP-BY (mechanical, prior 0.26: is an open trade's next 72 h worse after
a same-direction, same-'unlab'-cluster mate stops out than after a budget-matched placebo mate's stop?), OVL-CLUSEXIT-BY (overlay,
prior 0.03: exit at the 4h close after a same-direction same-cluster mate's stop) and IP-1 later reads where the premise's holdout
power is below 0.5 (blocked on a by1h refresh, a user decision).

Inputs are read-only: BYSTREAM's frozen stream (bystream.common.gate / read_stream), CLUSX's frozen by1h clusters
(clusx.frozen._rows('by1h'), 'unlab' partition; never rebuilt), clusrisk.common (id_table, relabel, rename, same_code; frozen),
bybook.common (pair_frame, same_in, placebo; frozen) for RB-1, casclong/by1h bars (ts, open, high, low, close), SPECLIQ's frozen
basket (data/research/specliq/features.npz 'cum', sha-gated) for the hedged arm, specliq.common.wdiff (frozen) and
trend_sleeves.net_r's cost model (config read, never written). Derived data go to data/research/clusexit/ (guarded, < 20 MB).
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

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "clusexit"
CAP = OUT / "append"
BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
SPECLIQ_FEAT = ROOT / "data" / "research" / "specliq" / "features.npz"
VERSION = "clusexit.v1"
PROGRAMME = "CLUSEXIT"
SEED = 20270107
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
SEGS = BS.SEGS                                  # IS 2024-07-01 .. 2026-06-30 (stream entries from 2025-02; one regime), HO 2026-07-01 .. 12-29
SEG_LIST = ("IS", "HO")
INF = np.iinfo(np.int64).max
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text

GRID_START = ms(2024, 12, 1)                    # by1h files start 2024-12-01
PART = "unlab"                                  # CLUSX's unlabelled Bybit-only core (BYBOOK's registered partition)
PART_ARM = "all"
MIN_AGE_H = 24                                  # MEC: survivor open >= 24 h at the trigger close (ideation)
H_R72 = 72
BLOCK_D = 30                                    # CR1 clusters: 30-day blocks of the STATE time (MEC) / ENTRY time (OVL) from the segment start
SHIFT_MIN_D = 30                                # day-shift worlds: shift of at least 30 days
N_DEN = 400                                     # persistent relabels pooled into the comparator weights (BYBOOK's N_DEN)
N_DEN_ARM = 100
N_WORLD = 1000                                  # MEC null worlds per family
N_WORLD_OVL = 500                               # OVL placebo / shift worlds per family
N_WORLD_T = 1000                                # OVL whole-block proxy worlds per skew
CHUNK = 200
MEC_EFFECTS = (0.10, 0.20, 0.30)                # planted D (R72 units, negative direction); OIEXH's pre-stated 0.20
OVL_EFFECTS = (0.10, 0.25)                      # planted improvement per AFFECTED trade (R)
BREAK_EVEN = 0.02                               # ideation: D must exceed about 0.02 R per affected trade (one taker leg + slippage)
HAIRCUT = 0.5                                   # DCHK22's power haircut for dependence-heavy by-stream rules (reported beside)
MEC_FAMS = ("persistent", "rename", "monthly", "dayshift", "blockboot+", "blockboot-")
OVL_FAMS = ("all+", "all-", "affected+", "affected-", "persistent", "rename", "monthly", "dayshift")

FAMILY = {"D-CLUSEXIT-P": "DESKAUD", "MEC-CLUS-POSTSTOP-BY": "DESKAUD", "OVL-CLUSEXIT-BY": "TRISK",
          "MEC-CLUS-POSTSTOP-BY-L": "DESKAUD", "OVL-CLUSEXIT-BY-L": "TRISK"}
PRIOR = {"MEC-CLUS-POSTSTOP-BY": 0.26, "OVL-CLUSEXIT-BY": 0.03, "MEC-CLUS-POSTSTOP-BY-L": 0.26, "OVL-CLUSEXIT-BY-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ small pure helpers (unit-tested)
def ceil4(t: np.ndarray) -> np.ndarray:
    """The first 4h close at or after t (UTC 4h grid): the stop printing at the end of a 1h bar is known at that instant; if it is
    itself a 4h close, that close is the trigger."""
    t = np.asarray(t, np.int64)
    return ((t + H4 - 1) // H4) * H4


def costs_frac(costs: dict) -> tuple[float, float]:
    return (costs["maker"] + costs["peg_slip"]) / 1e4, (costs["taker"] + costs["slip"]) / 1e4


def net_r_vec(side, entry, stop, px, costs: dict) -> np.ndarray:
    """trend_sleeves.net_r (peg entry, taker exit) vectorised: (side (x - e) - c_in e - c_out x) / (|e - stop| + e (c_in + c_out))."""
    c_in, c_out = costs_frac(costs)
    side, entry, stop, px = (np.asarray(x, float) for x in (side, entry, stop, px))
    return (side * (px - entry) - c_in * entry - c_out * px) / (np.abs(entry - stop) + entry * (c_in + c_out))


def seg_of(t: np.ndarray) -> np.ndarray:
    out = np.full(len(t), "", dtype=object)
    for s, (lo, hi) in SEGS.items():
        out[(t >= lo) & (t < hi)] = s
    return out


def blocks_of(t: np.ndarray, seg: str) -> np.ndarray:
    lo, _ = SEGS[seg]
    return (np.asarray(t, np.int64) // DAY - lo // DAY) // BLOCK_D


# ============================================================================ pairs and states (pure, unit-tested)
def stop_pairs(sym: np.ndarray, side: np.ndarray, entry: np.ndarray, exit_: np.ndarray, why: np.ndarray, min_age_h: float,
               same_dir: bool = True) -> dict:
    """Every (survivor o, stopped mate m) with m a stop exit, c = ceil4(exit_m) its trigger close, o on a different coin, o's side
    equal to m's (same_dir) or opposite, o entered at or before c - min_age_h (strictly before c when min_age_h is 0) and o's own
    exit strictly after c (open trades: exit INF). Returns index arrays o, m and c (ms), sorted by (o, c, m)."""
    sym, side = np.asarray(sym), np.asarray(side)
    entry, exit_ = np.asarray(entry, np.int64), np.asarray(exit_, np.int64)
    ms_ = np.flatnonzero(np.asarray(why) == "stop")
    O, M, Cc = [], [], []
    for m in ms_:
        c = int(ceil4(np.asarray([exit_[m]]))[0])
        ok = (entry <= c - int(min_age_h * H1)) if min_age_h > 0 else (entry < c)
        ok &= exit_ > c
        ok &= (side == side[m]) if same_dir else (side == -side[m])
        ok &= sym != sym[m]
        oo = np.flatnonzero(ok)
        if len(oo):
            O.append(oo)
            M.append(np.full(len(oo), m))
            Cc.append(np.full(len(oo), c, np.int64))
    if not O:
        z = np.zeros(0, np.int64)
        return {"o": z, "m": z, "c": z}
    o, m, c = np.concatenate(O), np.concatenate(M), np.concatenate(Cc)
    k = np.lexsort((m, c, o))
    return {"o": o[k], "m": m[k], "c": c[k]}


def pair_codes(P: dict, entry: np.ndarray, sym_i: np.ndarray, rows: list[dict]) -> dict:
    """The frozen origin in force at the LATER entry of the pair (known at that entry, before the trigger) and the coin indices."""
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    t = np.maximum(np.asarray(entry, np.int64)[P["o"]], np.asarray(entry, np.int64)[P["m"]])
    q = np.searchsorted(org, t, side="right") - 1
    return {"q": q, "qq": np.maximum(q, 0), "ok": q >= 0, "os": sym_i[P["o"]], "ms": sym_i[P["m"]]}


def same_el(Tc: np.ndarray, PC: dict) -> tuple[np.ndarray, np.ndarray]:
    """(eligible, same) per pair under a code table (clusrisk.common.same_code's rule); pairs before the first origin ineligible."""
    ca, cb = Tc[PC["qq"], PC["os"]], Tc[PC["qq"], PC["ms"]]
    el = (ca >= 0) & (cb >= 0) & PC["ok"]
    return el, el & (ca == cb)


def states_of(P: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique (survivor, trigger close) states: (state index per pair, survivor per state, close per state)."""
    key = P["o"].astype(np.int64) * (1 << 24) + (P["c"] // H4).astype(np.int64)
    u, inv = np.unique(key, return_inverse=True)
    return inv, (u >> 24).astype(np.int64), (u & ((1 << 24) - 1)).astype(np.int64) * H4


def any_by(state: np.ndarray, flag: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(state, weights=flag.astype(float), minlength=n) > 0


def relabel_table(T: np.ndarray, rng, mode: str) -> np.ndarray:
    from ai_trader.research.clusrisk import common as CR

    if mode == "rename":
        return CR.rename(T, rng)
    return CR.relabel(T, rng, mode == "persistent")


def comparator_w(T: np.ndarray, PC: dict, state: np.ndarray, n_state: int, idx: np.ndarray, rng, n_den: int = N_DEN) -> np.ndarray:
    """Comparator weights: per state, the share of n_den persistent size-preserving relabels (CLUSRISK / BYBOOK) under which at
    least one of its eligible pairs (idx) is a same-cluster pair. The weighted mean of R72 is the 'after a placebo-cluster mate's
    stop' mean, pooled over the relabels (BYBOOK's pbar construction)."""
    w = np.zeros(n_state)
    sub = {k: v[idx] for k, v in PC.items()}
    st = state[idx]
    for _ in range(n_den):
        _, s = same_el(relabel_table(T, rng, "persistent"), sub)
        w += any_by(st, s, n_state)
    return w / n_den


# ============================================================================ R72 (H-CH3D-1's unit; OIEXH's construction)
def read_bars(sym: str) -> dict | None:
    import polars as pl

    p = BY1H / f"{sym}.parquet"
    if not p.is_file():
        return None
    df = (pl.read_parquet(p, columns=["ts", "open", "high", "low", "close"]).drop_nulls().unique("ts", keep="last").sort("ts")
          .filter((pl.col("close") > 0) & (pl.col("low") > 0)))
    if df.height == 0:
        return None
    return {"ts": df["ts"].to_numpy().astype(np.int64), "o": df["open"].cast(pl.Float64).to_numpy(), "h": df["high"].cast(pl.Float64).to_numpy(),
            "l": df["low"].cast(pl.Float64).to_numpy(), "c": df["close"].cast(pl.Float64).to_numpy()}


def close_at(b: dict, t: np.ndarray) -> np.ndarray:
    """Close of the last 1h bar ending at or before t (NaN before the first bar)."""
    i = np.searchsorted(b["ts"] + H1, np.asarray(t, np.int64), side="right") - 1
    return np.where(i >= 0, b["c"][np.maximum(i, 0)], np.nan)


def r72(b: dict, side: np.ndarray, entry: np.ndarray, stop: np.ndarray, t: np.ndarray, h: int = H_R72) -> tuple[np.ndarray, np.ndarray]:
    """R72 at states t (ms, 4h closes): side x (ln P_x - ln P_t) / |ln(stop / entry)|, P_t = the close of the last 1h bar ending by
    t, P_x = the stop if a 1h bar opening at or after t and ending by t + h touches it (the bar's open if it gapped through), else
    the close of the last bar ending by t + h; the rule exit is ignored. NaN when the path does not reach t + h. Also returns the
    x instant (the touching bar's end, else t + h) for the hedged arm."""
    ts, end = b["ts"], b["ts"] + H1
    out = np.full(len(t), np.nan)
    tx = np.full(len(t), -1, np.int64)
    if len(ts) == 0:
        return out, tx
    pt = close_at(b, t)
    last_end = int(end[-1])
    for k in range(len(t)):
        tt = int(t[k])
        t2 = tt + h * H1
        if last_end < t2 or not np.isfinite(pt[k]):
            continue
        i0 = int(np.searchsorted(ts, tt, side="left"))
        i1 = int(np.searchsorted(end, t2, side="right"))
        if i1 <= i0:
            continue
        sd, st = int(side[k]), float(stop[k])
        hit = np.flatnonzero(b["l"][i0:i1] <= st) if sd > 0 else np.flatnonzero(b["h"][i0:i1] >= st)
        if len(hit):
            j = i0 + int(hit[0])
            gap = (sd > 0 and b["o"][j] < st) or (sd < 0 and b["o"][j] > st)
            x = float(b["o"][j]) if gap else st
            tx[k] = int(end[j])
        else:
            x = float(b["c"][i1 - 1])
            tx[k] = t2
        out[k] = sd * (math.log(x) - math.log(float(pt[k]))) / abs(math.log(st / float(entry[k])))
    return out, tx


def basket_level(cum: np.ndarray, T: np.ndarray, t0: int = GRID_START) -> np.ndarray:
    """SPECLIQ's basket log level at instants T (bars closing at or before T; specliq.common.level_at's rule)."""
    i = (np.asarray(T, np.int64) - t0) // H1 - 1
    i = np.clip(i, -1, len(cum) - 1)
    return np.where(i >= 0, cum[np.maximum(i, 0)], 0.0)


# ============================================================================ the MEC difference and its families (pure, unit-tested)
def onehot(blk: np.ndarray) -> np.ndarray:
    u, inv = np.unique(blk, return_inverse=True)
    B = np.zeros((len(blk), len(u)))
    B[np.arange(len(blk)), inv] = 1.0
    return B


def wdiff(y, Fm, Am, B):
    """specliq.common.wdiff (frozen; weights as floats): D = weighted mean y (F) - weighted mean y (A), CR1 se over B's blocks."""
    from ai_trader.research.specliq import common as SQ

    return SQ.wdiff(y, Fm, Am, None, B)


def blockboot_w(y: np.ndarray, f: np.ndarray, w: np.ndarray, blk: np.ndarray, rng, k: int, sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whole-block bootstrap (both skews via sign) of the CR1 unit with a weighted comparator: per 30-day block, the S group's sum
    of (y - mean_S) and count, and the comparator's sum of w (y - mean_w) and sum of w; blocks resampled with replacement (duplicates
    kept as separate clusters); D*, se*, t* by the linearised CR1 formula. True D = 0; real heavy tails and block timing."""
    f = np.asarray(f, float)
    w = np.asarray(w, float)
    mS = (f @ y) / f.sum()
    mW = (w @ y) / w.sum()
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max() + 1)
    SF = sign * np.bincount(inv, weights=f * (y - mS), minlength=G)
    SA = sign * np.bincount(inv, weights=w * (y - mW), minlength=G)
    nF = np.bincount(inv, weights=f, minlength=G)
    nA = np.bincount(inv, weights=w, minlength=G)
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


def shift_pick(day: np.ndarray, nd: int, k: int, rng) -> np.ndarray:
    """Day-shifted label source: each state on segment day d takes the labels of a random state on day (d + k) mod nd (the next day
    with states if that day has none, wrapping): daily composition kept, the state-to-outcome link broken (SPECLIQ's shift_labels)."""
    o = np.argsort(day, kind="stable")
    ds = day[o]
    u, start, cnt = np.unique(ds, return_index=True, return_counts=True)
    tgt = (day + k) % nd
    j = np.searchsorted(u, tgt, side="left")
    j = np.where(j >= len(u), 0, j)
    return o[start[j] + np.floor(rng.random(len(day)) * cnt[j]).astype(np.int64)]


def lines(tnulls: dict) -> dict:
    """Registered lines: hi = the largest q95, lo = the smallest q05 of t* over the families."""
    return {"hi": float(max(np.nanpercentile(v, 95) for v in tnulls.values())), "lo": float(min(np.nanpercentile(v, 5) for v in tnulls.values()))}


def mec_cell(D: float, se: float, thr: dict, tnulls: dict) -> dict:
    """MEC's registered reading (H1 negative): pass iff D < 0 and t < lo; contra iff t > hi; p_lo / p_hi = the largest over the
    families of P(t* <= t) / P(t* >= t) (+1 rule); decisive p = p_lo."""
    t = D / se if se and np.isfinite(se) and se > 0 else float("nan")
    nz = [x[np.isfinite(x)] for x in tnulls.values()]
    ph = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in nz)
    return {"D": float(D), "se": float(se), "t": float(t), "hi": thr["hi"], "lo": thr["lo"], "ub": float(D - thr["lo"] * se),
            "p_lo": pl, "p_hi": ph, "pass": bool(D < 0 and t < thr["lo"]), "contra": bool(t > thr["hi"])}


def ovl_cell(D: float, se: float, thr: dict, tnulls: dict) -> dict:
    """OVL's registered reading (H1 positive): pass iff D > 0 and t > hi; contra iff t < lo; decisive p = p_hi."""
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


def power_neg(nul: dict, lo: float, delta: float) -> float:
    """P((D* - delta) / se* < lo and D* - delta < 0) on one family's worlds (MEC, planted negative effect)."""
    D, se = nul["D"], nul["se"]
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    return float(np.mean(((D[ok] - delta) / se[ok] < lo) & (D[ok] - delta < 0)))


def power_pos(nul: dict, hi: float, delta: float) -> float:
    D, se = nul["D"], nul["se"]
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    return float(np.mean(((D[ok] + delta) / se[ok] > hi) & (D[ok] + delta > 0)))


# ============================================================================ the overlay (pure, unit-tested)
def first_trigger(o: np.ndarray, c: np.ndarray, flag: np.ndarray, n: int) -> np.ndarray:
    """Per trade, the earliest trigger close among its flagged pairs (INF if none); pairs sorted by (o, c)."""
    out = np.full(n, INF, np.int64)
    if flag.any():
        oo, cc = o[flag], c[flag]
        np.minimum.at(out, oo, cc)
    return out


def ovl_t(d: np.ndarray, blk: np.ndarray) -> dict:
    """D = mean per-trade difference over the segment's trades with the linearised CR1 se over 30-day entry blocks (TSTOPBY's t_se)."""
    _, inv = np.unique(blk, return_inverse=True)
    d_b = np.bincount(inv, weights=d).astype(float)
    n_b = np.bincount(inv).astype(float)
    G = len(d_b)
    D = float(d_b.sum() / n_b.sum())
    z = d_b - D * n_b
    se = float(np.sqrt(G / max(G - 1, 1) * (z @ z)) / n_b.sum())
    return {"D": D, "se": se, "t": D / se if se > 0 else float("nan"), "G": int(G), "n": int(n_b.sum())}


def ovl_t_rows(Dm: np.ndarray, blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise ovl_t for a (k, n) matrix of per-trade differences."""
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max() + 1)
    B = np.zeros((len(blk), G))
    B[np.arange(len(blk)), inv] = 1.0
    d_b = Dm @ B
    n_b = B.sum(0)
    D = d_b.sum(1) / n_b.sum()
    z = d_b - D[:, None] * n_b[None, :]
    se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1)) / n_b.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, D / se, np.nan)
    return D, se, t


def proxy_boot(x: np.ndarray, sub: np.ndarray, blk: np.ndarray, rng, k: int, sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TSTOPBY's proxy worlds: x0 = sign (R_sig - mean over the subset) on the subset, 0 elsewhere; 30-day entry-block sums with all
    trades as weights, resampled as whole blocks (edge20.common.boot_worlds); D*, se*, t* by the CR1 ratio formula."""
    x0 = np.where(sub, x - x[sub].mean(), 0.0) * sign if sub.any() else np.zeros(len(x))
    _, inv = np.unique(blk, return_inverse=True)
    d_b = np.bincount(inv, weights=x0).astype(float)
    n_b = np.bincount(inv).astype(float)
    G = len(d_b)
    J = rng.integers(0, G, size=(k, G))
    dw, ww = d_b[J], n_b[J]
    sw = ww.sum(1)
    D = dw.sum(1) / sw
    z = dw - D[:, None] * ww
    se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1)) / sw
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, D / se, np.nan)
    return D, se, t


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/clusexit" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/clusexit/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def gate() -> dict:
    """RB-1: BYSTREAM's gate (premise all_pass, stream sha unchanged), then CLUSEXIT's premise all_pass with its inputs unchanged."""
    BS.gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CLUSEXIT: premise.json missing (run clusexit.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CLUSEXIT: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CLUSEXIT: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("CLUSEXIT_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "clusexit_ledger_root"))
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
