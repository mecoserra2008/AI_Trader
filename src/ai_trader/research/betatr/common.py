"""BETATR shared pieces (IDEATION-25 2027-01-02d, commit d9ee6dd, programme 2 BETATR; charter v4): constants, the point-in-time
equal-weight alt basket index (daily rebalanced), daily mark-to-market P&L of spec A trades in R, the stationary / whole-block
bootstraps, the shifted-core and random-core families, the statistics (correlation, R-squared, annualised Sharpe and its paired
difference), verdict rules, guarded writes, the RB-1 gate and the captured appends.

Ids: D-BETATR-P (premise, descriptive), MEC-BASKTR-SPAN-BN (mechanical, prior 0.26: does a three-instrument spec A trend core on
BTC, ETH and the point-in-time alt basket span the 19-alt spec A book's daily P&L?), OVL-BASKTR-NI-BN (overlay, 0.03: is the core
non-inferior to the alt book in net Sharpe, margin 0.20?), DIR-ALTLONG-TAIL-BN (direction, post hoc, 0.03: does a basket-hedged
long-only alt sleeve add net Sharpe to the core?) and, where the premise's holdout power is below 0.5, their IP-1 later reads.

CONSTRUCTION (stated before any BETATR statistic was computed):
  stream     EDGE20's frozen Binance universe-L stream (stopbn.data.bn_stream, 20 symbols) walked by edge20.book.walk
             (tstop.core.walk_symbol, k 4.0, from 2020-01-01); cached by SIDEH in data/research/sideh/trades.npz (RB-1: the walk is
             re-run and must equal the cache exactly).
  alt book   edge20.book.run_book (3 slots, the live sector same-bet clause) on the stream's NON-BTC candidates (19 coins, ETH
             included) entered from 2021-01-01, fixed risk 1 R per trade (arms: 10 slots; ex-ETH 18-coin book; EDGE20's 20-coin
             book's non-BTC admissions).
  basket     a point-in-time equal-weight index of the non-BTC universe-L coins whose first 1h bar opened >= 30 days before the day
             start; weights reset to equal at each 00:00 UTC and drift with the constituents within the day (buy and hold inside the
             day); constituents' hourly log returns are SIDEH's (the stream's screened 1h closes, consecutive bars only, first 24
             dropped, |r| > 1 dropped; a missing return counts as 0); fewer than 5 constituents -> the index is flat. Primary bars:
             o = previous close, c = index close, h = max(o, c), l = min(o, c) ('highs and lows from the constituents' hourly
             closes'); intrabar arm: h / l = the equal-weight means of the constituents' own high / low relative to their previous
             close. The bars go through stopbn.data.frame_4h / signals_from_frame / path_1h and tstop.core.walk_symbol at k 4.0
             exactly as a coin (named BASKETUSDT).
  core       spec A trades on BTCUSDT and ETHUSDT (the stream's own) and on the basket, entered from 2021-01-01, 1 R each, no slot
             cap (one position per instrument). Arms: BTC-only, ETH-only, basket-only cores; random three-coin cores (all 1,140
             triples of the 20 stream coins, their own stream trades).
  costs      net_r (peg entry, taker exit, config costs) on every trade; the basket additionally pays its daily rebalancing turnover
             x (taker + slip) on the notional held through each 00:00 UTC rebalance, and a hedge leg pays one basket round trip at
             taker per hedged trade.
  daily P&L  R per calendar day (UTC): each trade is marked at every 00:00 UTC inside its holding window at the last 1h close
             (gross R on net_r's denominator, entry cost booked on the entry day), its final increment is net_r - the last mark;
             open trades are marked to the grid end (2026-12-28). A book's daily P&L is the sum over its trades.
  cells      E1 2021-22, E2 2023-24H1, E3 2024H2-26H1 (IS pooled = E1-E3, llm_in_sample), HO 2026-07-01 .. 12-27 (clean_holdout).

Inputs are read-only: frozen edge20.book / tstop.core / stopbn.data / agent.trend_sleeves, SIDEH's cached trades.npz, returns.npz
and features.npz, CLUSX's frozen rows, redata.sect.effective_labels. Derived data go to data/research/betatr/ (guarded, < 20 MB).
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
from ai_trader.research.edge20 import common as E20

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "betatr"
CAP = OUT / "append"
VERSION = "betatr.v1"
PROGRAMME = "BETATR"
SEED = 20270125
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
holm, sidak = E20.holm, E20.sidak
INF = np.iinfo(np.int64).max

ERAS = E20.ERAS
IS_ERAS = ("E1", "E2", "E3")
SEGS = ("E1", "E2", "E3", "HO")
CELLS = ("IS", "E1", "E2", "E3", "HO")
BTC, ETH, BASKET = "BTCUSDT", "ETHUSDT", "BASKETUSDT"
GRID_START = E20.BN_START                       # hour grid start 2020-01-01 (SIDEH's returns.npz grid)
GRID_END = E20.BN_END + 10 * DAY
BOOK_START = E20.BOOK_START                     # 2021-01-01: books and cores start flat here
DAY_END = E20.BN_END                            # 2026-12-28: last bars open before this instant
ND = int((DAY_END - BOOK_START) // DAY)         # calendar days on the P&L grid
ELIG_D = 30
MIN_BASKET = 5
SLOTS = E20.SLOTS
K = E20.K
BLOCK_MEAN = 20                                 # stationary bootstrap mean block (days; TW-1)
BLOCK_D = 30                                    # whole blocks (SPECLIQ / EDGE20) for the sleeve
SHIFT_MIN_D = 90                                # shifted-core placebos: >= 90 days circular shift
N_WORLD = 1000
N_SHIFT = 1000
N_PERM = 200
ANN = 365.0
CORR_SUP, CORR_CON, R2_SUP = 0.5, 0.3, 0.25     # H1 magnitudes (ideation)
NI_MARGIN = -0.20
PLANT = (0.0, 0.3, 0.4, 0.5, 0.6)               # planted core correlations (ideation: 0.3 and 0.6; 0.0 / 0.4 / 0.5 added)
DSR_EFFECTS = (0.0, 0.2)                        # NI power: true Sharpe difference 0 (core as good) and +0.2
TAIL_EFFECTS = (0.2, 0.4)                       # DIR power: planted Sharpe gain of the hedged sleeve
HAIRCUT = 0.5                                   # DCHK22

FAMILY = {"D-BETATR-P": "DESKAUD", "MEC-BASKTR-SPAN-BN": "DESKAUD", "OVL-BASKTR-NI-BN": "TRISK", "DIR-ALTLONG-TAIL-BN": "ws16_trend",
          "MEC-BASKTR-SPAN-BN-L": "DESKAUD", "OVL-BASKTR-NI-BN-L": "TRISK", "DIR-ALTLONG-TAIL-BN-L": "ws16_trend"}
PRIOR = {"MEC-BASKTR-SPAN-BN": 0.26, "OVL-BASKTR-NI-BN": 0.03, "DIR-ALTLONG-TAIL-BN": 0.03,
         "MEC-BASKTR-SPAN-BN-L": 0.26, "OVL-BASKTR-NI-BN-L": 0.03, "DIR-ALTLONG-TAIL-BN-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
RB1_EDGE20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
PILOT_BTC = {"E1": (14, 19), "E2": (13, 12), "E3": (18, 17), "HO": (5, 4)}     # closed long / short (ideation pilot)
PILOT_ETH = {"E1": (13, 20), "E2": (15, 16), "E3": (18, 19), "HO": (3, 2)}
SIDEH_TRADES_SHA = "467bdeec6b2ace62"


# ============================================================================ basket index (pure, unit-tested)
def constituents_at(syms: list[str], first_ms: dict, t_ms: int, elig_d: int = ELIG_D) -> list[int]:
    """Non-BTC columns whose first 1h bar opened >= elig_d days before t_ms."""
    return [j for j, s in enumerate(syms) if s != BTC and first_ms.get(s, INF) <= t_ms - elig_d * DAY]


def basket_index(R: np.ndarray, syms: list[str], first_ms: dict, t0: int = GRID_START, RH: np.ndarray | None = None,
                 RL: np.ndarray | None = None, min_coins: int = MIN_BASKET) -> dict:
    """Hourly log level of the daily-rebalanced equal-weight basket on the grid of R (hours x coins; R[h] = the log return of the
    bar opening at t0 + h H1). Returns lc (log close), lh / ll (log high / low of the intrabar arm when RH / RL are given: the
    constituents' log(high / previous close), log(low / previous close)), n (constituents per hour) and turnover per day start
    (one-way, drifted weights back to equal incl. membership changes)."""
    nh, _ = R.shape
    Rz = np.where(np.isfinite(R), R, 0.0)
    lc = np.zeros(nh)
    lh = np.full(nh, np.nan) if RH is not None else None
    ll = np.full(nh, np.nan) if RL is not None else None
    ncon = np.zeros(nh, np.int64)
    d0 = t0 // DAY
    nd = int(np.ceil(nh / 24))
    turn = np.zeros(nd)
    level = 0.0
    prev_w: dict[int, float] = {}
    for d in range(nd):
        a, b = d * 24, min((d + 1) * 24, nh)
        cols = constituents_at(syms, first_ms, int((d0 + d) * DAY))
        if len(cols) < min_coins:
            lc[a:b] = level
            if lh is not None:
                lh[a:b], ll[a:b] = level, level
            if prev_w:
                turn[d] = 0.5 * sum(abs(w) for w in prev_w.values())
            prev_w = {}
            continue
        tgt = {j: 1.0 / len(cols) for j in cols}
        keys = set(tgt) | set(prev_w)
        turn[d] = 0.5 * sum(abs(tgt.get(j, 0.0) - prev_w.get(j, 0.0)) for j in keys) if prev_w else 0.0
        cum = np.cumsum(Rz[a:b][:, cols], axis=0)                    # hours x cols: log growth since the day start
        g = np.exp(cum)
        ratio = g.mean(1)
        lc[a:b] = level + np.log(ratio)
        if lh is not None:
            gp = np.vstack([np.ones((1, len(cols))), g[:-1]])
            rh = np.where(np.isfinite(RH[a:b][:, cols]), RH[a:b][:, cols], Rz[a:b][:, cols])
            rl = np.where(np.isfinite(RL[a:b][:, cols]), RL[a:b][:, cols], Rz[a:b][:, cols])
            lh[a:b] = level + np.log((gp * np.exp(np.maximum(rh, Rz[a:b][:, cols]))).mean(1))
            ll[a:b] = level + np.log((gp * np.exp(np.minimum(rl, Rz[a:b][:, cols]))).mean(1))
        ncon[a:b] = len(cols)
        w_end = g[-1] / g[-1].sum()
        prev_w = {j: float(w) for j, w in zip(cols, w_end, strict=True)}
        level = float(lc[b - 1])
    return {"lc": lc, "lh": lh, "ll": ll, "n": ncon, "turnover": turn}


def index_bars(lc: np.ndarray, t0: int = GRID_START, lh: np.ndarray | None = None, ll: np.ndarray | None = None, start_h: int = 0,
               base: float = 100.0) -> dict:
    """1h bars (ts open ms, o, h, l, c) of the index from hour start_h: o = previous close; primary h / l = max / min(o, c); the
    intrabar arm takes max(o, c, exp lh) / min(o, c, exp ll)."""
    c = base * np.exp(lc)
    o = np.r_[c[0], c[:-1]]
    h, lo = np.maximum(o, c), np.minimum(o, c)
    if lh is not None:
        h = np.maximum(h, base * np.exp(lh))
        lo = np.minimum(lo, base * np.exp(ll))
    ts = t0 + np.arange(len(lc), dtype=np.int64) * H1
    sl = slice(start_h, None)
    return {"ts": ts[sl], "o": o[sl], "h": h[sl], "l": lo[sl], "c": c[sl]}


# ============================================================================ daily mark-to-market (pure, unit-tested)
def day_of(t_ms, start: int = BOOK_START) -> np.ndarray:
    return ((np.asarray(t_ms, np.int64) - start) // DAY).astype(np.int64)


def close_at(cl: np.ndarray, T: np.ndarray, t0: int = GRID_START) -> np.ndarray:
    """Close known at instant T: the close of the bar opening at T - 1h on the forward-filled hourly close grid cl."""
    i = (np.asarray(T, np.int64) - t0) // H1 - 1
    return cl[np.clip(i, 0, len(cl) - 1)]


def trade_daily(side: int, entry: float, stop: float, entry_ms: int, exit_ms: int, net: float, cl: np.ndarray, costs: dict,
                nd: int = ND, rebal: np.ndarray | None = None, t0: int = GRID_START, start: int = BOOK_START, day_end: int = DAY_END) -> np.ndarray:
    """Daily R increments of one trade on the day grid [BOOK_START, BOOK_START + nd days). Marks at every 00:00 UTC strictly inside
    (entry, exit) at the last 1h close, gross R on net_r's denominator minus the entry cost; the last increment closes to net_r
    (exit_ms >= INF: marked to DAY_END without an exit cost). rebal: per-day-start turnover of the basket (day grid of cl's t0),
    charged x (taker + slip) on the notional held through each 00:00."""
    out = np.zeros(nd)
    c_in = (costs["maker"] + costs["peg_slip"]) / 1e4
    c_out = (costs["taker"] + costs["slip"]) / 1e4
    den = abs(entry - stop) + entry * (c_in + c_out)
    end = min(int(exit_ms), day_end) if exit_ms < INF else day_end
    k0 = int(day_of(entry_ms, start))
    b = np.arange((int(entry_ms) // DAY + 1) * DAY, end, DAY, dtype=np.int64)    # 00:00 instants strictly after entry, before end
    if len(b) and b[-1] >= end:
        b = b[:-1]
    px = close_at(cl, b, t0) if len(b) else np.zeros(0)
    marks = side * (px - entry) / den - c_in * entry / den
    if rebal is not None and len(b):
        dg = ((b - t0) // DAY).astype(np.int64)
        cost = np.cumsum(rebal[np.clip(dg, 0, len(rebal) - 1)] * px * c_out / den)
        marks = marks - cost
    if exit_ms < INF:
        final = float(net) - (float(cost[-1]) if (rebal is not None and len(b)) else 0.0)
    else:
        px_e = float(close_at(cl, np.asarray([day_end]), t0)[0])
        final = side * (px_e - entry) / den - c_in * entry / den - (float(cost[-1]) if (rebal is not None and len(b)) else 0.0)
    vals = np.r_[0.0, marks, final]
    inc = np.diff(vals)
    days = np.r_[day_of(b - 1, start), day_of(end - 1, start)] if len(b) else np.asarray([day_of(end - 1, start)])
    days = np.clip(days, k0, nd - 1)
    ok = (days >= 0) & (days < nd)
    np.add.at(out, days[ok], inc[ok])
    return out


def book_daily(T: dict, idx, cl_by_sym: dict, costs: dict, rebal_by_sym: dict | None = None) -> np.ndarray:
    out = np.zeros(ND)
    for i in idx:
        s = str(T["symbol"][i])
        out += trade_daily(int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i]),
                           float(T["net_r"][i]) if np.isfinite(T["net_r"][i]) else np.nan, cl_by_sym[s], costs,
                           rebal=(rebal_by_sym or {}).get(s))
    return out


# ============================================================================ statistics (pure, unit-tested)
def cell_days(cell: str) -> np.ndarray:
    """Boolean day mask on the P&L grid for a cell."""
    t = BOOK_START + np.arange(ND, dtype=np.int64) * DAY
    if cell == "IS":
        return (t >= ERAS["E1"][0]) & (t < ERAS["E3"][1])
    lo, hi = ERAS[cell]
    return (t >= lo) & (t < hi)


def corr_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of (k, n) arrays (1-D inputs broadcast)."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    xc = x - x.mean(1, keepdims=True)
    yc = y - y.mean(1, keepdims=True)
    den = np.sqrt((xc * xc).sum(1) * (yc * yc).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (xc * yc).sum(1) / den, np.nan)


def sharpe_rows(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    sd = x.std(1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, x.mean(1) / sd * np.sqrt(ANN), np.nan)


def stat_boot_idx(n: int, k: int, rng, mean_block: float = BLOCK_MEAN) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (k, n), circular, geometric block lengths with the given mean."""
    p = 1.0 / mean_block
    idx = np.empty((k, n), np.int64)
    idx[:, 0] = rng.integers(0, n, k)
    new = rng.random((k, n)) < p
    starts = rng.integers(0, n, (k, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def whole_block_idx(n: int, k: int, rng, L: int = BLOCK_D) -> np.ndarray:
    """Whole consecutive L-day blocks resampled with replacement (the last partial block kept as a block), (k, n') indices."""
    nb = int(np.ceil(n / L))
    blocks = [np.arange(b * L, min((b + 1) * L, n)) for b in range(nb)]
    J = rng.integers(0, nb, (k, nb))
    return [np.concatenate([blocks[j] for j in row]) for row in J]


def shifts(n: int, k: int, rng, min_d: int = SHIFT_MIN_D) -> np.ndarray:
    if n <= 2 * min_d:
        return rng.integers(1, max(n, 2), k)
    return rng.integers(min_d, n - min_d + 1, k)


def zs(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    sd = x.std(1, keepdims=True)
    return (x - x.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def hac_t_alpha(y: np.ndarray, x: np.ndarray, lag: int = 20) -> tuple[float, float, float]:
    """OLS y = a + b x; Newey-West (Bartlett, lag) t of a. Returns (a, b, t_a)."""
    X = np.c_[np.ones(len(x)), x]
    if np.std(x) == 0:
        return float(np.mean(y)), float("nan"), float("nan")
    XtX = np.linalg.pinv(X.T @ X)
    beta = XtX @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX @ S @ XtX
    return float(beta[0]), float(beta[1]), float(beta[0] / np.sqrt(V[0, 0])) if V[0, 0] > 0 else float("nan")


def alpha_rows(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise OLS intercept and slope of y on x ((k, n) arrays)."""
    y, x = np.atleast_2d(y), np.atleast_2d(x)
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    vx = ((x - xm) ** 2).sum(1)
    b = np.where(vx > 0, ((x - xm) * (y - ym)).sum(1) / np.where(vx > 0, vx, 1.0), np.nan)
    a = ym[:, 0] - b * xm[:, 0]
    return a, b


# ============================================================================ verdicts
def span_verdicts(cells: dict, rule: dict) -> dict:
    """MEC-BASKTR-SPAN-BN. cells[c] = {corr, r2}; rule[c] = {corr_line (era / HO: the per-cell correlation line), r2_line (IS)}.
    IS supports iff every IS era has corr > max(0.5, corr_line_era) AND the pooled IS R2 >= 0.25 and > r2_line_IS; contradicts iff
    the pooled IS corr < 0.3 (and, premise fix, the pooled corr is below the contradiction line con_line_IS); HO supports iff IS
    supports and HO corr > max(0.5, corr_line_HO); HO contradicts iff HO corr < 0.3 and < con_line_HO."""
    era_ok = all(cells[e]["corr"] > max(CORR_SUP, rule[e]["corr_line"]) for e in IS_ERAS)
    c = cells["IS"]
    sup = era_ok and c["r2"] >= R2_SUP and c["r2"] > rule["IS"]["r2_line"]
    con = c["corr"] < min(CORR_CON, rule["IS"].get("con_line", CORR_CON))
    v_is = "supports" if sup else ("contradicts" if con else "inconclusive")
    h = cells["HO"]
    h_sup = v_is == "supports" and h["corr"] > max(CORR_SUP, rule["HO"]["corr_line"])
    h_con = h["corr"] < min(CORR_CON, rule["HO"].get("con_line", CORR_CON))
    return {"llm_in_sample": v_is, "clean_holdout": "supports" if h_sup else ("contradicts" if h_con else "inconclusive")}


def ni_verdicts(cells: dict) -> dict:
    """OVL-BASKTR-NI-BN: cells[c] = {dsr, q05, q95} (q = the widest centred quantiles over the families). Basic (pivotal) bounds:
    LB = dsr - q95, UB = dsr - q05 (premise fix 2). supports iff LB > -0.20; contradicts iff UB < -0.20; HO supports iff IS supports
    and HO's LB > -0.20; HO contradicts iff HO's UB < -0.20."""
    def one(c):
        if c["dsr"] - c["q95"] > NI_MARGIN:
            return "supports"
        return "contradicts" if c["dsr"] - c["q05"] < NI_MARGIN else "inconclusive"

    v_is = one(cells["IS"])
    vh = one(cells["HO"])
    return {"llm_in_sample": v_is, "clean_holdout": "supports" if (v_is == "supports" and vh == "supports") else ("contradicts" if vh == "contradicts" else "inconclusive")}


def tail_verdicts(cells: dict) -> dict:
    """DIR-ALTLONG-TAIL-BN: cells[c] = {dsr, lo, hi} (lines = widest centred q05 / q95). supports iff dsr > 0 and dsr > hi;
    contradicts iff dsr < lo; HO supports iff IS supports and HO passes; HO contradicts iff HO dsr < lo_HO."""
    c = cells["IS"]
    v_is = "supports" if (c["dsr"] > 0 and c["dsr"] > c["hi"]) else ("contradicts" if c["dsr"] < c["lo"] else "inconclusive")
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["dsr"] > 0 and h["dsr"] > h["hi"]) else ("contradicts" if h["dsr"] < h["lo"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/betatr" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/betatr/)")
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


def load_npz(name: str, base: Path | None = None) -> dict:
    f = np.load((base or OUT) / name, allow_pickle=False)
    return {k: f[k] for k in f.files}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed and its inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("BETATR: premise.json missing (run betatr.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"BETATR: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"BETATR: input {rel} changed since the premise (RB-1)")
    return pr


def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("BETATR_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "betatr_ledger_root"))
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
