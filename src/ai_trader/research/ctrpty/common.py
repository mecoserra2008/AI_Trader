"""CTRPTY shared pieces (IDEATION-26 2027-01-02e, commit 6f68ac1, programme 7 CTRPTY; charter v4; frozen at the premise commit).

Ids: D-ACTORS-P (premise, descriptive), MEC-LSR-SPECA-SIDE (mechanical, prior 0.133), MEC-OIQUAD-CORE (mechanical, seen neighbour,
prior 0.100), PH-VRP-TREND-F (post hoc, forward, prior 0.03) and, where the premise's holdout power is below 0.5, IP-1 later reads
(MEC-LSR-SPECA-SIDE-L, MEC-OIQUAD-CORE-L).

DESIGN (stated before any outcome of the ids was computed):
  LSR trades   EDGE20's frozen Binance universe-L stream (edge20.book.stream / walk, k 4.0), cached by SIDEH in
               data/research/sideh/trades.npz (RB-1: the walk is re-run and must equal the cache exactly); closed trades; all 20
               universe-L coins are among the lake's 23 ls_ratio majors. Primary: NON-BTC trades (SIDEH's rule: BTC's hR uses the
               19-alt basket and is an arm, never pooled); the BTC + ETH arm separately.
  target       hR = SIDEH's basket-hedged R (data/research/sideh/features.npz 'hR': net R - side x LOO equal-weight alt-basket move /
               stop distance, beta 1; RB-1: recomputed from the frozen sideh.premise.hedge_moves and equal to the cache).
  ls z         per coin, the lake's Bybit ls_ratio (period 4h) buy_ratio; a row is known at max(known_ts, event_ts + 4 h); z at a
               row = (x - mean) / sd (ddof 1) over the rows whose event lies in (event - 90 days, event] (>= 432 of 540 rows, else
               NaN); at an entry T the z of the latest-event row known by T (rows older than 12 h by event time -> NaN).
  classes      against = (short and z >= +1) or (long and z <= -1); with = (long and z >= +1) or (short and z <= -1); else neither.
  statistic    side-stratified D = mean over sides with both groups >= MIN_CELL of [mean hR(against) - mean hR(with)] (equal weights
               per side); se = linearised CR1 over 30-day entry blocks from each era's start (sideh.common.block_of); t = D / se.
  cells        IS = entries in E1 (from the first usable z, 2021-11) .. E3 pooled (the registered cell; eras reported); HO = 2026-07-01
               .. 2026-12-28 (closed by the bn1h end).
  OIQUAD core  BETATR's core: the stream's BTCUSDT and ETHUSDT trades and BETATR's basket trades (core_basket.npz 'primary'), entered
               from 2021-01-01, one position per instrument. States: 4h closes t with t >= entry + 24 h and t < own exit (open trades:
               t < the bn1h end), R72 finite.
  OI state     market-wide, at each 4h close t: the coins = the 23 ls majors that are universe-L coins with a stream close (20; ETC /
               TRX / ATOM lack a price on disk: dropped, disclosed); a coin counts from its first lake OI 4h row if that is before
               2021-09-01, else 90 days after it. e1 = the latest OI event known at t (lake known_ts; normally t - 8 h), e0 = e1 - 24 h.
               dOI = ln(sum_i p_i(e0) OI_i(e1) / sum_i p_i(e0) OI_i(e0)) over coins with OI at e0 and e1 and a price at e0 (OI at
               constant e0 prices: premise fix 1, below); ret = the BETATR alt-basket log level change from e0 to e1 (same window).
               Quadrants: BL build-long (dOI > 0, ret > 0), BS build-short (dOI > 0, ret < 0), CV cover (dOI < 0, ret > 0), LQ
               liquidate (dOI < 0, ret < 0); >= 10 coins required, else none.
  alignment    long: new money = BL, unwinding = CV; short: new money = BS, unwinding = LQ; the two 'against' quadrants -> neither.
  R72          side x (ln P_x - ln P_t) / |ln(stop / entry)|: P_x = the stop if a 1h bar opening at or after t and ending by t + 72 h
               touches it (its open if gapped through), else the last such bar's close (oiexh.common.r72's unit, the rule exit
               ignored). BTC / ETH on the stream's screened 1h paths; the basket on BETATR's primary index bars (o = previous close,
               h / l = max / min(o, c); betatr.common.index_bars).
  OIQUAD stat  side-stratified D = mean over sides of [mean R72(new money) - mean R72(unwinding)]; CR1 over 30-day state-time blocks
               from each era's start. Verdict cells E2 and E3 (both); E1 an arm; HO reported.
  nulls        every id's line = the widest q95 / q05 of t* over its families (raw and centred where the centre can drift):
                 shift     the state series shifted circularly by >= 90 days (LSR: each coin's z rows by its own random offset;
                           OIQUAD: the market-wide quadrant series by one offset), labels re-derived; raw and centred (D* - mean D*)
                 swap      the real labels permuted among rows within side x era
                 rw        random-walk worlds: each calendar day's hourly moves sign-flipped together across coins (cross-coin and
                           within-day structure kept, direction across days random); LSR: the trade's hedged residual (coin - LOO
                           basket) summed over its real holding hours in R units (the exit is the signal's, so the stop is not
                           re-simulated; every entry sits exactly 1 R from its stop); OIQUAD: R72 re-simulated with the stop at its real
                           log distance (vrptr.common.rw_world's construction at 72 h)
                 boot      a whole-block bootstrap of 30-day blocks with y centred within each side x group cell
  verdicts     LSR: IS supports iff D > 0 and t > hi_IS; contradicts iff t < lo_IS. HO supports iff IS supports and D_HO > 0 and
               t_HO > hi_HO; contradicts iff t_HO < lo_HO. OIQUAD: IS supports iff D > 0 and t > hi in E2 AND in E3; contradicts iff
               t < lo in both; HO as LSR.

Inputs are read-only: EDGE20's frozen stream (edge20.book), SIDEH's cached trades / returns / features and its frozen hedge code,
BETATR's core_basket / basket / closes npz, VRPTR's states.parquet and frozen state code (RB-1 of the DVOL view), the lake's Bybit
ls_ratio / open_interest / funding / bars and Deribit DVOL (read only). Derived data go to data/research/ctrpty/ (guarded, < 20 MB).
Nothing is downloaded or deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most.
Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.edge20 import common as E20

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "ctrpty"
CAP = OUT / "append"
SCRATCH = Path(os.environ.get("CTRPTY_SCRATCH") or (OUT / "scratch"))
VERSION = "ctrpty.v1"
PROGRAMME = "CTRPTY"
SEED = 20270310
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
holm, sidak = E20.holm, E20.sidak
INF = np.iinfo(np.int64).max

ERAS = E20.ERAS                                 # E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026-07-01 .. 12-28
SEGS = ("E1", "E2", "E3", "HO")
CELLS = ("IS", "E1", "E2", "E3", "HO")
BN_START, BN_END = E20.BN_START, E20.BN_END
GRID_START = E20.BN_START                       # SIDEH / BETATR hour grid
BOOK_START = E20.BOOK_START
BTC, ETH, BASKET = "BTCUSDT", "ETHUSDT", "BASKETUSDT"
LS_MAJORS = ("AAVEUSDT", "ADAUSDT", "ATOMUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "DOTUSDT", "ENAUSDT", "ETCUSDT",
             "ETHUSDT", "FILUSDT", "HYPEUSDT", "LINKUSDT", "LTCUSDT", "NEARUSDT", "SOLUSDT", "SUIUSDT", "TRXUSDT", "UNIUSDT", "XLMUSDT",
             "XRPUSDT")
# ---------------------------------------------------------------- LSR design
Z_WIN_D = 90
Z_ROWS = Z_WIN_D * 6
Z_MIN = int(0.8 * Z_ROWS)                       # 432 rows
Z_STALE_H = 12
Z_THR = 1.0
Z_ARMS = (0.5, 1.5)
MIN_CELL = 5                                    # a side counts only with >= 5 trades in each group
# ---------------------------------------------------------------- OIQUAD design
OI_EARLY = ms(2021, 9, 1)
OI_LATE_D = 90
OI_MIN_COINS = 10
MIN_AGE_H = 24
H_R72 = 72
BL, BS_, CV, LQ = 1, 2, 3, 4
QLAB = {0: "none", BL: "build_long", BS_: "build_short", CV: "cover", LQ: "liquidate"}
# ---------------------------------------------------------------- nulls, power
BLOCK_D = 30
SHIFT_MIN_D = 90
N_WORLD = 1000
N_RW = 400
LSR_EFFECTS = (0.05, 0.10, 0.20)                # planted D (hR units); 0.10 = the ideation's MDE
LSR_EFFECT = 0.10
OIQ_EFFECTS = (0.05, 0.10, 0.20)                # planted D (R72 units); 0.10 = the CSV's MDE
OIQ_EFFECT = 0.10
HAIRCUT = 0.5                                   # DCHK22
# premise fix 2 (PS-1(d), disclosed): in a cell with fewer than 10 blocks (both HO cells: 6 blocks) the whole-block bootstrap draws
# few distinct blocks and its CR1 se collapses (OIQUAD HO q05 of t* -10.7), so its line would silence the cell; there it is a
# diagnostic only and the lines are the widest over the other families.
MIN_BLOCKS_BOOT = 10
LSR_FAMS = ("shift", "shift_c", "swap", "rw", "boot")
OIQ_FAMS = ("shift", "shift_c", "swap", "rw", "boot")

IDS = ("D-ACTORS-P", "MEC-LSR-SPECA-SIDE", "MEC-OIQUAD-CORE", "PH-VRP-TREND-F", "MEC-LSR-SPECA-SIDE-L", "MEC-OIQUAD-CORE-L")
FAMILY = {"D-ACTORS-P": "DESKAUD", "MEC-LSR-SPECA-SIDE": "predict", "MEC-LSR-SPECA-SIDE-L": "predict", "MEC-OIQUAD-CORE": "DESKAUD",
          "MEC-OIQUAD-CORE-L": "DESKAUD", "PH-VRP-TREND-F": "tr_bias"}
PRIOR = {"MEC-LSR-SPECA-SIDE": 0.133, "MEC-LSR-SPECA-SIDE-L": 0.133, "MEC-OIQUAD-CORE": 0.100, "MEC-OIQUAD-CORE-L": 0.100,
         "PH-VRP-TREND-F": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
RB1_EDGE20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
SIDEH_TRADES_SHA = "467bdeec6b2ace62"


# ============================================================================ ls z (pure, unit-tested)
def zrows(ev: np.ndarray, x: np.ndarray, win_rows: int = Z_ROWS, win_ms: int = Z_WIN_D * DAY, nmin: int = Z_MIN) -> np.ndarray:
    """z of each row against the rows whose event lies in (ev - win_ms, ev] (the row itself included), ddof 1; NaN with < nmin rows.
    Rows must be sorted by event."""
    ev = np.asarray(ev, np.int64)
    x = np.asarray(x, float)
    n = len(x)
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    lo = np.searchsorted(ev, ev - win_ms, side="right")
    hi = np.arange(1, n + 1)
    k = (hi - lo).astype(float)
    s, s2 = c1[hi] - c1[lo], c2[hi] - c2[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s * s / k) / (k - 1)
        z = (x - s / k) / np.sqrt(var)
    return np.where((k >= nmin) & (var > 0), z, np.nan)


def asof_rows(known: np.ndarray, ev: np.ndarray, T: np.ndarray, stale_ms: int = Z_STALE_H * H1) -> np.ndarray:
    """Index of the latest-event row known by each instant T (rows sorted by event with known non-decreasing); -1 when none or the
    row's event is older than stale_ms."""
    known = np.asarray(known, np.int64)
    T = np.asarray(T, np.int64)
    j = np.searchsorted(np.maximum.accumulate(known), T, side="right") - 1
    ok = j >= 0
    jj = np.maximum(j, 0)
    ok &= (T - np.asarray(ev, np.int64)[jj]) <= stale_ms
    return np.where(ok, jj, -1)


def lsr_group(z: np.ndarray, side: np.ndarray, thr: float = Z_THR) -> np.ndarray:
    """+1 against (retail leans opposite to the trade), -1 with, 0 neither / NaN."""
    z = np.asarray(z, float)
    side = np.asarray(side)
    hi, lo = z >= thr, z <= -thr
    a = ((side < 0) & hi) | ((side > 0) & lo)
    w = ((side > 0) & hi) | ((side < 0) & lo)
    return np.where(a, 1, np.where(w, -1, 0)).astype(np.int64)


# ============================================================================ OI quadrants (pure, unit-tested)
def quadrant(doi: np.ndarray, ret: np.ndarray) -> np.ndarray:
    doi, ret = np.asarray(doi, float), np.asarray(ret, float)
    ok = np.isfinite(doi) & np.isfinite(ret) & (doi != 0) & (ret != 0)
    q = np.where(doi > 0, np.where(ret > 0, BL, BS_), np.where(ret > 0, CV, LQ))
    return np.where(ok, q, 0).astype(np.int64)


def oiq_group(q: np.ndarray, side: np.ndarray) -> np.ndarray:
    """+1 new money with the position, -1 unwinding with it, 0 otherwise."""
    q, side = np.asarray(q), np.asarray(side)
    new = ((side > 0) & (q == BL)) | ((side < 0) & (q == BS_))
    unw = ((side > 0) & (q == CV)) | ((side < 0) & (q == LQ))
    return np.where(new, 1, np.where(unw, -1, 0)).astype(np.int64)


def doi_const(oi0: np.ndarray, oi1: np.ndarray, p0: np.ndarray, min_coins: int = OI_MIN_COINS) -> tuple[np.ndarray, np.ndarray]:
    """Rows = closes, columns = coins. ln(sum p0 oi1 / sum p0 oi0) over coins with all three finite and positive; NaN with fewer than
    min_coins such coins. Returns (dOI, n coins)."""
    ok = np.isfinite(oi0) & np.isfinite(oi1) & np.isfinite(p0) & (oi0 > 0) & (oi1 > 0) & (p0 > 0)
    a = np.where(ok, p0 * oi1, 0.0).sum(1)
    b = np.where(ok, p0 * oi0, 0.0).sum(1)
    n = ok.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log(a / b)
    return np.where((n >= min_coins) & (b > 0), d, np.nan), n


def doi_notional(oi0: np.ndarray, oi1: np.ndarray, p0: np.ndarray, p1: np.ndarray, min_coins: int = OI_MIN_COINS) -> np.ndarray:
    """The ideation's literal reading (USD notional at each instant's own price): ln(sum p1 oi1 / sum p0 oi0) (premise check only)."""
    ok = np.isfinite(oi0) & np.isfinite(oi1) & np.isfinite(p0) & np.isfinite(p1) & (oi0 > 0) & (oi1 > 0) & (p0 > 0) & (p1 > 0)
    a = np.where(ok, p1 * oi1, 0.0).sum(1)
    b = np.where(ok, p0 * oi0, 0.0).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log(a / b)
    return np.where((ok.sum(1) >= min_coins) & (b > 0), d, np.nan)


# ============================================================================ statistic (pure, unit-tested)
def onehot(blk: np.ndarray) -> np.ndarray:
    _, inv = np.unique(blk, return_inverse=True)
    B = np.zeros((len(blk), int(inv.max()) + 1 if len(blk) else 0))
    B[np.arange(len(blk)), inv] = 1.0
    return B


def sdiff(Y: np.ndarray, G: np.ndarray, side: np.ndarray, B: np.ndarray, min_cell: int = MIN_CELL) -> dict:
    """Side-stratified difference, vectorised over worlds. Y, G: (k, n) or (n,); side: (n,) +-1; B: (n, nb) block one-hot.
    D = mean over usable sides of [mean Y(G = +1) - mean Y(G = -1)] (a side is usable iff both groups have >= min_cell finite rows);
    se = linearised CR1 over the blocks; returns arrays D, se, t (k,) and per-side counts of the first world."""
    Y = np.atleast_2d(np.asarray(Y, float))
    G = np.atleast_2d(np.asarray(G))
    k = max(Y.shape[0], G.shape[0])
    if Y.shape[0] == 1 and k > 1:
        Y = np.broadcast_to(Y, (k, Y.shape[1]))
    if G.shape[0] == 1 and k > 1:
        G = np.broadcast_to(G, (k, G.shape[1]))
    fin = np.isfinite(Y)
    Y0 = np.where(fin, Y, 0.0)
    side = np.asarray(side)
    D = np.zeros(k)
    psi = np.zeros(Y.shape)
    nside = np.zeros(k)
    parts = {}
    counts = {}
    for sd in (1, -1):
        ms_ = side == sd
        Ma = (G == 1) & fin & ms_[None, :]
        Mw = (G == -1) & fin & ms_[None, :]
        na, nw = Ma.sum(1), Mw.sum(1)
        use = (na >= min_cell) & (nw >= min_cell)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = (Ma * Y0).sum(1) / na
            mw = (Mw * Y0).sum(1) / nw
        parts[sd] = (use, ma, mw, Ma, Mw, na, nw)
        nside += use
        counts["long" if sd > 0 else "short"] = [int(na[0]), int(nw[0])]
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(nside > 0, 1.0 / nside, np.nan)
    for sd in (1, -1):
        use, ma, mw, Ma, Mw, na, nw = parts[sd]
        u = use.astype(float)
        D += np.where(use, ma - mw, 0.0) * w
        with np.errstate(invalid="ignore", divide="ignore"):
            psi += (u * w)[:, None] * (Ma * (Y0 - np.nan_to_num(ma)[:, None]) / np.where(na > 0, na, 1)[:, None]
                                       - Mw * (Y0 - np.nan_to_num(mw)[:, None]) / np.where(nw > 0, nw, 1)[:, None])
    Sb = psi @ B
    nb_used = (np.abs(Sb) > 0).sum(1)
    nbk = B.shape[1]
    se = np.sqrt(nbk / max(nbk - 1, 1) * (Sb * Sb).sum(1))
    D = np.where(nside > 0, D, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(se > 0, D / se, np.nan)
    return {"D": D, "se": se, "t": t, "counts": counts, "sides": int(nside[0]), "blocks": int(nb_used[0])}


def centre_cells(y: np.ndarray, g: np.ndarray, side: np.ndarray) -> np.ndarray:
    """y minus its side x group cell mean (rows with g == 0 or non-finite y unchanged)."""
    y = np.asarray(y, float).copy()
    for sd in (1, -1):
        for gg in (1, -1):
            m = (np.asarray(side) == sd) & (np.asarray(g) == gg) & np.isfinite(y)
            if m.any():
                y[m] -= y[m].mean()
    return y


def boot_worlds(y: np.ndarray, g: np.ndarray, side: np.ndarray, blk: np.ndarray, rng, k: int, delta: float = 0.0, chunk: int = 100) -> dict:
    """Whole-block bootstrap of 30-day blocks with y centred within each side x group cell; delta planted on the against / new-money
    group (added to every G = +1 row, so the side-stratified D's expectation is delta). Returns D, se, t (k,)."""
    yc = centre_cells(y, g, side)
    yc = np.where(np.asarray(g) == 1, yc + delta, yc)
    _, inv = np.unique(blk, return_inverse=True)
    G_ = int(inv.max()) + 1
    rows = [np.flatnonzero(inv == b) for b in range(G_)]
    out = {"D": [], "se": [], "t": []}
    for a in range(0, k, chunk):
        kk = min(chunk, k - a)
        for _ in range(kk):
            pick = rng.integers(0, G_, size=G_)
            idx = np.concatenate([rows[b] for b in pick])
            nbk = np.repeat(np.arange(G_), [len(rows[b]) for b in pick])
            Bm = np.zeros((len(idx), G_))
            Bm[np.arange(len(idx)), nbk] = 1.0
            r = sdiff(yc[idx], np.asarray(g)[idx], np.asarray(side)[idx], Bm)
            for key in ("D", "se", "t"):
                out[key].append(float(r[key][0]))
    return {key: np.asarray(v) for key, v in out.items()}


def swap_labels(g: np.ndarray, strata: np.ndarray, rng, k: int) -> np.ndarray:
    """(k, n) label worlds: g permuted among rows within each stratum."""
    g = np.asarray(g)
    W = np.broadcast_to(g, (k, len(g))).copy()
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        if len(ix) < 2:
            continue
        P = np.argsort(rng.random((k, len(ix))), axis=1)
        W[:, ix] = g[ix][P]
    return W


def lines(tn: dict) -> dict:
    """hi = the largest q95, lo = the smallest q05 of t* over the families (the widest line)."""
    q95 = {f: float(np.nanpercentile(v, 95)) for f, v in tn.items()}
    q05 = {f: float(np.nanpercentile(v, 5)) for f, v in tn.items()}
    return {"hi": max(q95.values()), "lo": min(q05.values()), "q95": q95, "q05": q05,
            "q50": {f: float(np.nanpercentile(v, 50)) for f, v in tn.items()}}


def pvals(t: float, tn: dict) -> tuple[float, float]:
    nz = [np.asarray(x, float)[np.isfinite(np.asarray(x, float))] for x in tn.values()]
    ph = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in nz)
    return ph, pl


def centred_t(D: np.ndarray, se: np.ndarray) -> np.ndarray:
    D, se = np.asarray(D, float), np.asarray(se, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(se > 0, (D - np.nanmean(D)) / se, np.nan)


def power_hi(D: np.ndarray, se: np.ndarray, hi: float, delta: float) -> float:
    D, se = np.asarray(D, float), np.asarray(se, float)
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(((D[ok] + delta) / se[ok] > hi) & (D[ok] + delta > 0)))


def lsr_verdicts(cells: dict) -> dict:
    c = cells["IS"]
    v_is = "supports" if (c["D"] > 0 and c["t"] > c["hi"]) else ("contradicts" if c["t"] < c["lo"] else "inconclusive")
    h = cells["HO"]
    ok_h = h.get("t") is not None and np.isfinite(h.get("t", np.nan))
    v_ho = ("supports" if (v_is == "supports" and ok_h and h["D"] > 0 and h["t"] > h["hi"]) else
            ("contradicts" if (ok_h and h["t"] < h["lo"]) else "inconclusive"))
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def oiq_verdicts(cells: dict) -> dict:
    e2, e3 = cells["E2"], cells["E3"]
    sup = all(c["D"] > 0 and c["t"] > c["hi"] for c in (e2, e3))
    con = all(c["t"] < c["lo"] for c in (e2, e3))
    v_is = "supports" if sup else ("contradicts" if con else "inconclusive")
    h = cells["HO"]
    ok_h = h.get("t") is not None and np.isfinite(h.get("t", np.nan))
    v_ho = ("supports" if (v_is == "supports" and ok_h and h["D"] > 0 and h["t"] > h["hi"]) else
            ("contradicts" if (ok_h and h["t"] < h["lo"]) else "inconclusive"))
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ cells, blocks
def era_of(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, np.int64)
    e = np.full(len(t), -1, np.int64)
    for k, s in enumerate(SEGS):
        lo, hi = ERAS[s]
        e[(t >= lo) & (t < hi)] = k
    return e


def cell_mask(t: np.ndarray, cell: str) -> np.ndarray:
    t = np.asarray(t, np.int64)
    if cell == "IS":
        return (t >= ERAS["E1"][0]) & (t < ERAS["E3"][1])
    lo, hi = ERAS[cell]
    return (t >= lo) & (t < hi)


def block_of(t: np.ndarray) -> np.ndarray:
    """30-day block from each era's start, unique across eras (era k -> 1000 k + block); -1 outside every era."""
    t = np.asarray(t, np.int64)
    out = np.full(len(t), -1, np.int64)
    for k, sg in enumerate(SEGS):
        lo, hi = ERAS[sg]
        m = (t >= lo) & (t < hi)
        out[m] = 1000 * k + E20.block_ids(t[m], lo)
    return out


# ============================================================================ random-walk pieces (pure)
def day_signs(ndays: int, rng, k: int) -> np.ndarray:
    return np.where(rng.random((k, ndays)) < 0.5, -1.0, 1.0)


def rw_resid_worlds(res_list: list[np.ndarray], day_list: list[np.ndarray], scale: np.ndarray, SG: np.ndarray) -> np.ndarray:
    """(k, n) trade outcomes: scale_i x sum_h SG[:, day_h] x res_h over each trade's hours (the hedged residual in R units)."""
    k = SG.shape[0]
    out = np.full((k, len(res_list)), np.nan)
    for i, (r, d) in enumerate(zip(res_list, day_list, strict=True)):
        if r is None or len(r) == 0:
            continue
        out[:, i] = scale[i] * (SG[:, d] @ r)
    return out


def rw_r72_world(paths: dict, sgn_of_day, H: int = H_R72) -> dict:
    """R72 of every prepared state per instrument in one random-walk world (vrptr.common.rw_world's construction at H hours): each
    calendar day's hourly bar moves (o, h, l, c relative to the previous close) multiplied by that day's sign (a flip maps h <-> l),
    the stop at the real log distance from the state's close; stop on 1h bars, the bar's open when it gapped through, else the close
    H bars on. paths[name] = {'m', 'it', 'ro', 'rh', 'rl', 'rc', 'day', 'side', 'dist', 'den'}. Returns {name: R array}."""
    ar = np.arange(1, H + 1)
    out = {}
    for nm, q in paths.items():
        sg = sgn_of_day(q["day"])
        rc, ro = sg * q["rc"], sg * q["ro"]
        rh = np.where(sg > 0, q["rh"], -q["rl"])
        rl = np.where(sg > 0, q["rl"], -q["rh"])
        Lc = np.cumsum(rc)
        Lp = Lc - rc
        Lh, Ll, Lo = Lp + rh, Lp + rl, Lp + ro
        it, side, dist, den = q["it"], q["side"], q["dist"], q["den"]
        L0 = Lc[it]
        stop = L0 - side * dist
        rows = it[:, None] + ar[None, :]
        hit = np.where(side[:, None] > 0, Ll[rows] <= stop[:, None], Lh[rows] >= stop[:, None])
        anyh = hit.any(1)
        j = np.argmax(hit, 1)
        oj = Lo[rows[np.arange(len(it)), j]]
        gap = np.where(side > 0, oj < stop, oj > stop)
        x = np.where(anyh, np.where(gap, oj, stop), Lc[it + H])
        out[nm] = side * (x - L0) / den
    return out


def r72_path(side: int, entry: float, stop: float, path: dict, t: np.ndarray, px_t: np.ndarray, H: int = H_R72) -> np.ndarray:
    """oiexh.common.r72's unit on a 1h path (ts open, o, h, l, c) for states at instants t with price px_t; NaN past the path."""
    ts = np.asarray(path["ts"], np.int64)
    end = ts + H1
    lo_, hi_, op, cl = (np.asarray(path[k], float) for k in ("l", "h", "o", "c"))
    den = abs(math.log(stop / entry))
    out = np.full(len(t), np.nan)
    last_end = int(end[-1]) if len(end) else -1
    for k, tt in enumerate(np.asarray(t, np.int64)):
        t2 = int(tt) + H * H1
        if last_end < t2 or not np.isfinite(px_t[k]):
            continue
        i0 = int(np.searchsorted(ts, tt, side="left"))
        i1 = int(np.searchsorted(end, t2, side="right"))
        if i1 <= i0:
            continue
        hit = np.flatnonzero(lo_[i0:i1] <= stop) if side > 0 else np.flatnonzero(hi_[i0:i1] >= stop)
        if len(hit):
            j = i0 + int(hit[0])
            gap = (side > 0 and op[j] < stop) or (side < 0 and op[j] > stop)
            x = float(op[j]) if gap else stop
        else:
            x = float(cl[i1 - 1])
        out[k] = side * (math.log(x) - math.log(float(px_t[k]))) / den
    return out


# ============================================================================ lake readers (read only)
def read_lake(table: str, sub: str, cols: str, symbols, where: str = "") -> dict:
    """duckdb read of the lake's parquet partitions (read only): {symbol: {col: array}} sorted by event."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '300MB'")
    con.execute("SET TimeZone = 'UTC'")
    p = (ROOT / "data" / "lake" / table / sub).as_posix()
    syms = ",".join(f"'{s}'" for s in symbols)
    q = (f"select symbol, epoch_ms(event_ts) ev, epoch_ms(known_ts) kn, {cols} from read_parquet('{p}/*/*.parquet', hive_partitioning=1, "
         f"union_by_name=1) where symbol in ({syms}) {where} order by symbol, ev")
    rows = con.execute(q).fetchnumpy()
    out = {}
    sy = np.asarray(rows["symbol"]).astype(str)
    for s in symbols:
        m = sy == s
        if not m.any():
            continue
        d = {k: np.asarray(v)[m] for k, v in rows.items() if k != "symbol"}
        ev = d["ev"].astype(np.int64)
        _, first = np.unique(ev, return_index=True)          # de-duplicate events (keep the first)
        d = {k: v[first] for k, v in d.items()}
        d["ev"] = d["ev"].astype(np.int64)
        d["kn"] = d["kn"].astype(np.int64)
        out[s] = d
    return out


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/research/desk" in s:
        raise PermissionError("never write to the lake or research/desk")
    if "/data/research/ctrpty" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/ctrpty/)")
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
    with np.load(OUT / name, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed and its inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CTRPTY: premise.json missing (run ctrpty.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CTRPTY: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CTRPTY: input {rel} changed since the premise (RB-1)")
    return pr


def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("CTRPTY_LEDGER_ROOT") or (SCRATCH / "ledger_root"))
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
