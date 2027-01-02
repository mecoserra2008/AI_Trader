"""SIDEH shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme SIDEH; charter v4): constants, the cached EDGE20 stream,
the point-in-time basket hedges (leave-one-out equal-weight alt basket, BTC only, trailing 30-day beta), the one- and two-group CR1
statistics over 30-day entry blocks, the null families (whole-block bootstrap of both skews, placebo hedges from the basket
circularly shifted by >= 90 days, centred within-block and day-shifted side labels, coin / day bootstraps), the long-only book on
EDGE20's frozen 3-slot first-come book, guarded writes, the RB-1 gate and the captured appends.

Ids: D-SIDEH-P (premise, descriptive), MEC-SPECA-SIDEH-BN (mechanical, prior 0.26: on EDGE20's Binance universe-L stream, with the
alt basket hedged, do spec A's shorts lose to its longs?), DIR-SPECA-RESID-BN (direction, 0.03: mean basket-hedged R of non-BTC
trades > 0), OVL-SPECA-LONGONLY-BN (overlay, 0.03: the long-only 3-slot book vs the two-sided book, R per day) and IP-1 later reads
where the premise's holdout power is below 0.5 (2027 stream on the lake's Bybit universe-L bars).

HEDGE CONSTRUCTION (stated before any hedged number was computed; point in time):
  returns   each universe-L coin's hourly log return from the stream's own screened 1h path (st['data'][s]['path'], the bars the
            walk used): consecutive bars only, the first 24 returns of a coin dropped (listing spikes), |r| > 1 dropped.
  basket    for a trade on coin i entered at T: constituents = the non-BTC universe-L coins j != i whose first 1h bar opened at
            least 30 days before T (known at T); fixed equal weights among the constituents present in each hour (an hour with
            fewer than 5 present constituents contributes 0). The weights use only information at T (membership) and at each hour
            (whether the bar printed), so the hedge could be held in real time (a constant-weight, hourly-rebalanced basket).
  move      the basket's summed log return over the hours whose bars close in (T, exit] (specliq.common.level_at's convention).
  hR        net R - side x move / (|entry - stop| / entry)  (SPECLIQ's construction, beta 1).
  arms      BTC-only hedge (BTCUSDT's summed log return over the same hours); beta hedge: beta = OLS slope of the coin's hourly
            returns on the basket's over the 720 hours before T (>= 240 paired hours, else beta 1), hR_beta = net R - side x beta
            x move / s. BTC trades are hedged with the 19-alt basket (arm only, never pooled).

Inputs are read-only: STOPBN's frozen stream (stopbn.data.bn_stream) walked by edge20.book.walk (tstop.core.walk_symbol k 4.0,
frozen), edge20.book.candidates / run_book / Classes (frozen), redata.sect.effective_labels (config read, never written),
stopbn.data.bn_bars_1h for quote volume, SPECLIQ's frozen specliq.common / features.npz and BYSTREAM's stream for the RB-1 code
check. Derived data go to data/research/sideh/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/,
crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "sideh"
CAP = OUT / "append"
VERSION = "sideh.v1"
PROGRAMME = "SIDEH"
SEED = 20270124
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text
INF = np.iinfo(np.int64).max

ERAS = E20.ERAS                                 # E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026-07-01 .. 12-28 (bn1h end)
IS_ERAS = ("E1", "E2", "E3")
SEGS = ("E1", "E2", "E3", "HO")
CELLS = ("IS", "E1", "E2", "E3", "HO")          # IS = E1-E3 pooled (the registered cell); eras for the era clause
BTC = "BTCUSDT"
GRID_START = E20.BN_START                       # 2020-01-01: hour grid start (the walk's start)
GRID_END = E20.BN_END + 10 * DAY
BURN_H = 24
RET_CAP = 1.0
MIN_BASKET = 5                                  # fewer present constituents in an hour -> the hour contributes 0
ELIG_D = 30                                     # a constituent needs a first bar >= 30 days before the entry
BETA_H, BETA_MIN = 720, 240
LIQ_WIN_D = 30                                  # the coin's trailing 30-day quote volume (days before the entry day)
BLOCK_D = 30
SHIFT_MIN_D = 30                                # day-shifted side labels: shift >= 30 days (circular within the cell)
PLACEBO_MIN_D = 90                              # placebo hedges: basket shifted circularly by >= 90 days
N_WORLD = 1000
N_WORLD_BOOK = 500
CHUNK = 200
SIDE_EFFECTS = (-0.2, -0.37, -0.4)              # planted shorts - longs hR (ideation: -0.2 / -0.4; the shrunk 0.37)
RESID_EFFECTS = (0.1, 0.2)                      # planted mean hR
BOOK_EFFECTS = (0.2, 0.4)                       # planted R per long-book trade
SLOTS = E20.SLOTS
SLOT_ARMS = (10,)
HAIRCUT = 0.5                                   # DCHK22's power haircut (two eras / concurrent trades)
SIDE_FAMS = ("blockboot+", "blockboot-", "placebo", "perm30", "dayshift", "coinboot+", "coinboot-", "dayboot+", "dayboot-")
RESID_FAMS = ("blockboot+", "blockboot-", "placebo")
BOOK_FAMS = ("blockboot+", "blockboot-", "perm30", "dayshift")
# premise fix 1 (PS-1(d), disclosed): the placebo-hedge worlds keep each trade's real net R fixed and only swap the hedge, so their
# spread measures hedge noise, not the statistic's sampling noise (t* q05 / q95 about -0.6 / +0.6 in IS; one family's lines alone
# falsely fire 12-34 % on the real-noise families) and their se is about 3x the real one (power 0 by construction). They are kept as
# a diagnostic and a run-time arm (the real hedged D against the uncentred placebo-hedge D distribution: does the hedge matter?),
# never in the lines, the p values or the power.
SIDE_LINE_FAMS = tuple(f for f in SIDE_FAMS if f != "placebo")
RESID_LINE_FAMS = ("blockboot+", "blockboot-")

FAMILY = {"D-SIDEH-P": "DESKAUD", "MEC-SPECA-SIDEH-BN": "DESKAUD", "DIR-SPECA-RESID-BN": "ws16_trend", "OVL-SPECA-LONGONLY-BN": "TRISK",
          "MEC-SPECA-SIDEH-BN-L": "DESKAUD", "DIR-SPECA-RESID-BN-L": "ws16_trend", "OVL-SPECA-LONGONLY-BN-L": "TRISK"}
PRIOR = {"MEC-SPECA-SIDEH-BN": 0.26, "DIR-SPECA-RESID-BN": 0.03, "OVL-SPECA-LONGONLY-BN": 0.03,
         "MEC-SPECA-SIDEH-BN-L": 0.26, "DIR-SPECA-RESID-BN-L": 0.03, "OVL-SPECA-LONGONLY-BN-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
PILOT_SIDES = {"E1": (245, 315), "E2": (242, 227), "E3": (375, 415), "HO": (63, 68)}            # closed longs / shorts (ideation)
PILOT_SIDES_NB = {"E1": (231, 296), "E2": (229, 215), "E3": (357, 398), "HO": (58, 64)}         # non-BTC
RB1_EDGE20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
RB1_EDGE20_MEAN = {"E1": 0.201, "E2": 0.851, "E3": 0.119, "HO": 0.887}                           # EDGE20 report (printed, 3 dp)
RB1_SPECLIQ = {"IS": {"D": -0.545, "se": 0.124, "nF": 5383, "nA": 3870}, "HO": {"D": -0.971}}     # SPECLIQ report (printed)


# ============================================================================ basket pieces (pure, unit-tested)
def hour_index(t_ms, t0: int = GRID_START) -> np.ndarray:
    return ((np.asarray(t_ms, np.int64) - t0) // H1).astype(np.int64)


def coin_returns(ts: np.ndarray, c: np.ndarray, t0: int, nh: int, burn: int = BURN_H, cap: float = RET_CAP) -> np.ndarray:
    """Hourly log returns on the grid [t0, t0 + nh h): the return of the bar opening at t0 + h H1 (its close over the previous
    bar's close) at index h; consecutive bars only, the first `burn` returns dropped, |r| > cap dropped."""
    out = np.full(nh, np.nan)
    ts, c = np.asarray(ts, np.int64), np.asarray(c, float)
    if len(ts) < 2:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(c[1:] / c[:-1])
    cons = (ts[1:] - ts[:-1]) == H1
    r = np.where(cons & np.isfinite(r) & (np.abs(r) <= cap), r, np.nan)
    r[:burn] = np.nan
    h = (ts[1:] - t0) // H1
    ok = (h >= 0) & (h < nh)
    out[h[ok]] = r[ok]
    return out


def window(entry_ms: int, exit_ms: int, t0: int = GRID_START) -> tuple[int, int]:
    """Hour indices [h0, h1) of the bars closing in (entry, exit]: bars opening at entry .. exit - 1h."""
    return int((entry_ms - t0) // H1), int((exit_ms - t0) // H1)


def basket_mean(Rw: np.ndarray, min_coins: int = MIN_BASKET) -> np.ndarray:
    """Equal-weight mean of the present constituents' hourly returns (hours x constituents); 0 where fewer than min_coins."""
    n = np.isfinite(Rw).sum(1)
    with np.errstate(invalid="ignore"):
        return np.where(n >= min_coins, np.nansum(Rw, axis=1) / np.maximum(n, 1), 0.0)


def constituents(syms: list[str], first_ms: dict, coin: str, entry_ms: int, elig_d: int = ELIG_D) -> list[int]:
    """Column indices of the point-in-time basket for a trade on `coin` at entry_ms: non-BTC coins other than `coin` whose first
    1h bar opened at least elig_d days before the entry."""
    return [j for j, s in enumerate(syms) if s != BTC and s != coin and first_ms.get(s, INF) <= entry_ms - elig_d * DAY]


def beta_before(r: np.ndarray, rb: np.ndarray, h_end: int, nh: int = BETA_H, nmin: int = BETA_MIN) -> float:
    """OLS slope of r on rb over hours [h_end - nh, h_end) (strictly before the entry), pairs with both finite; 1.0 if < nmin."""
    a = max(h_end - nh, 0)
    x, y = rb[a:h_end], r[a:h_end]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < nmin:
        return 1.0
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    v = float(x @ x)
    return float(x @ y / v) if v > 0 else 1.0


def hedged_r(R: np.ndarray, side: np.ndarray, entry: np.ndarray, stop: np.ndarray, move: np.ndarray, beta=1.0) -> np.ndarray:
    s = np.abs(entry - stop) / entry
    return R - side * beta * move / s


# ============================================================================ statistics (pure, unit-tested)
def onehot(blk: np.ndarray) -> np.ndarray:
    _, inv = np.unique(blk, return_inverse=True)
    B = np.zeros((len(blk), int(inv.max()) + 1 if len(blk) else 0))
    B[np.arange(len(blk)), inv] = 1.0
    return B


def diff2(y: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray) -> dict:
    """D = mean y (f) - mean y (a) with the linearised CR1 se over the blocks (specliq.common.wdiff, one row)."""
    from ai_trader.research.specliq import common as SQ

    m = f | a
    B = onehot(blk[m])
    D, se, t = SQ.wdiff(y[m], f[m][None, :], a[m][None, :], None, B)
    return {"D": float(D[0]), "se": float(se[0]), "t": float(t[0]), "nF": int(f.sum()), "nA": int(a.sum()), "G": int(B.shape[1])}


def mean1(y: np.ndarray, blk: np.ndarray) -> dict:
    """One-sample mean with the linearised CR1 se over blocks: z_g = S_g - m n_g; se = sqrt(G/(G-1) sum z^2) / n."""
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max()) + 1
    n = len(y)
    m = float(y.mean())
    z = np.bincount(inv, weights=y, minlength=G) - m * np.bincount(inv, minlength=G)
    se = float(np.sqrt(G / max(G - 1, 1) * (z @ z)) / n)
    return {"D": m, "se": se, "t": m / se if se > 0 else float("nan"), "n": int(n), "G": G}


def blockboot1(y: np.ndarray, blk: np.ndarray, rng, k: int) -> dict:
    """Whole-block bootstrap of a one-sample CR1 mean: the blocks' (sum, count) of y (already centred) resampled with replacement."""
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max()) + 1
    S = np.bincount(inv, weights=y, minlength=G)
    N = np.bincount(inv, minlength=G).astype(float)
    J = rng.integers(0, G, size=(k, G))
    s, nn = S[J], N[J]
    n = nn.sum(1)
    m = s.sum(1) / n
    z = s - m[:, None] * nn
    se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, m / se, np.nan)
    return {"D": m, "se": se, "t": t}


def lines(tn: dict) -> dict:
    """hi = the largest q95, lo = the smallest q05 of t* over the families (the most conservative line)."""
    return {"hi": float(max(np.nanpercentile(v, 95) for v in tn.values())), "lo": float(min(np.nanpercentile(v, 5) for v in tn.values()))}


def pvals(t: float, tn: dict) -> tuple[float, float]:
    """p_hi / p_lo = the largest over the families of P(t* >= t) / P(t* <= t) (+1 rule)."""
    nz = [np.asarray(x, float)[np.isfinite(np.asarray(x, float))] for x in tn.values()]
    ph = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in nz)
    pl = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in nz)
    return ph, pl


def power_lo(D: np.ndarray, se: np.ndarray, lo: float, delta: float) -> np.ndarray:
    """Per-world indicator that (D* + delta) / se* < lo and D* + delta < 0 (a negative planted effect found)."""
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    return ok & ((D + delta) / np.where(ok, se, 1.0) < lo) & (D + delta < 0)


def power_hi(D: np.ndarray, se: np.ndarray, hi: float, delta: float) -> np.ndarray:
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    return ok & ((D + delta) / np.where(ok, se, 1.0) > hi) & (D + delta > 0)


def side_verdicts(cells: dict) -> dict:
    """MEC-SPECA-SIDEH-BN (H1 is D < 0): IS supports iff the pooled IS cell has D < 0 and t < lo_IS AND no era's t > hi_era;
    contradicts iff the pooled t > hi_IS; HO supports iff IS supports and HO D < 0 and t < lo_HO; HO contradicts iff HO t > hi_HO."""
    c = cells["IS"]
    era_ok = all(cells[e]["t"] <= cells[e]["hi"] for e in IS_ERAS)
    v_is = "supports" if (c["D"] < 0 and c["t"] < c["lo"] and era_ok) else ("contradicts" if c["t"] > c["hi"] else "inconclusive")
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["D"] < 0 and h["t"] < h["lo"]) else ("contradicts" if h["t"] > h["hi"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def resid_verdicts(cells: dict) -> dict:
    """DIR-SPECA-RESID-BN (H1 is mean hR > 0): IS supports iff pooled D > 0 and t > hi_IS AND no era's t < lo_era; contradicts iff
    pooled t < lo_IS; HO supports iff IS supports and HO passes (D > 0, t > hi_HO); HO contradicts iff HO t < lo_HO."""
    c = cells["IS"]
    era_ok = all(cells[e]["t"] >= cells[e]["lo"] for e in IS_ERAS)
    v_is = "supports" if (c["D"] > 0 and c["t"] > c["hi"] and era_ok) else ("contradicts" if c["t"] < c["lo"] else "inconclusive")
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["D"] > 0 and h["t"] > h["hi"]) else ("contradicts" if h["t"] < h["lo"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def book_verdicts(cells: dict) -> dict:
    """OVL-SPECA-LONGONLY-BN (H1 is D > 0, pooled E1-E3): IS supports iff D > 0 and t > hi; contradicts iff t < lo; HO supports iff
    IS supports and HO passes; HO contradicts iff HO t < lo_HO."""
    c = cells["IS"]
    v_is = "supports" if (c["D"] > 0 and c["t"] > c["hi"]) else ("contradicts" if c["t"] < c["lo"] else "inconclusive")
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["D"] > 0 and h["t"] > h["hi"]) else ("contradicts" if h["t"] < h["lo"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ cells (design: which trades, which blocks)
def cell_mask(entry_ms: np.ndarray, cell: str) -> np.ndarray:
    e = np.asarray(entry_ms, np.int64)
    if cell == "IS":
        return (e >= ERAS["E1"][0]) & (e < ERAS["E3"][1])
    lo, hi = ERAS[cell]
    return (e >= lo) & (e < hi)


def block_of(entry_ms: np.ndarray) -> np.ndarray:
    """30-day block from each era's start, unique across eras (era k -> 1000 k + block); entries outside every era -> -1."""
    e = np.asarray(entry_ms, np.int64)
    out = np.full(len(e), -1, np.int64)
    for k, sg in enumerate(SEGS):
        lo, hi = ERAS[sg]
        m = (e >= lo) & (e < hi)
        out[m] = 1000 * k + E20.block_ids(e[m], lo)
    return out


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/sideh" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/sideh/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def load_npz(name: str) -> dict:
    f = np.load(OUT / name, allow_pickle=False)
    return {k: f[k] for k in f.files}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed and its inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("SIDEH: premise.json missing (run sideh.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"SIDEH: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"SIDEH: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("SIDEH_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "sideh_ledger_root"))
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
