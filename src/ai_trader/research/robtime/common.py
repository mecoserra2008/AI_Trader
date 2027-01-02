"""ROBTIME common layer (IDEATION-26 2027-01-02e, programme 5; spec research/ideation/2027-01-02e_candidates.md section 6 items 7
and 15, section 7 row 7 (D-PERSIST-P), section 1 PS-1(d) / RB-1 rows, section 8 row 5).

TRT-FUT-TRENDPERSIST (trait, cross-regime): V11's per-market weekly sleeve (futtail/weekly_market_sleeve.parquet, 46 official
markets, net contributions as fractions of NAV, Monday-indexed weeks) in seven non-overlapping 3-year blocks 2005-07 .. 2023-25.
Per market and block the annualised Sharpe of its weekly contribution over its live weeks (live = in the engine's universe on at
least one session of the week); a market enters a transition iff it is live >= 100 weeks in both blocks. R = the mean over the six
transitions of the Spearman rank correlation between consecutive blocks' Sharpes. Lines: widest q05 / q95 over (i) PERM, market
labels permuted within class per block, (ii) AR0, each market-block Sharpe drawn i.i.d. from its class's pooled block Sharpes,
(iii) the centred stationary bootstrap of weeks within blocks (13-week mean blocks, the same weeks for every market).

OVL-V11-PERSISTFILT (overlay): each January Y = 2011 .. 2026 V11 drops the markets whose trailing-6-year per-market contribution
Sharpe (official V11 weekly sleeve, weeks Monday >= Y-6-01-01 with Monday + 4 days < Y-01-01) is <= 0, judged only on markets live
>= 100 weeks in the window; at least 30 markets kept (the best-Sharpe judged markets are re-admitted until 30 markets live at the
decision session are kept). The dropped markets leave the engine's universe for the year (V11U's mask mechanism: signals, 1/n and
the IDM over the rest); tau re-fitted so that P1's realised vol equals V11's; D = net Sharpe(filtered) - net Sharpe(V11).
Lines: widest over RX (random exclusions of the same count per year from the judged pool) and RXC (class-matched random
exclusions), raw and centred, and the real pair's centred week bootstrap.

Segments: blocks by Monday (a week belongs to a block iff Monday >= start and Monday + 4 days <= end); the 2026H1 stub is an arm;
HO = weeks from 2026-07-01 (trait) and sessions 2026-07-01 .. panel end (filter; IS 2011-01-01 .. 2026-06-30).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "robtime"
CAP_DIR = OUT / "append"
SCR = Path(os.environ.get("ROBTIME_SCRATCH") or (Path(tempfile.gettempdir()) / "robtime_scratch"))
VERSION = "robtime.v1"
PROGRAMME = "ROBTIME"
SEED = 20270112
SQ = math.sqrt(252.0)
SQW = math.sqrt(52.0)
SLEEVE = ROOT / "data" / "research" / "futtail" / "weekly_market_sleeve.parquet"
SLEEVE_SHA16 = "a5b395f81075b5e5"
V11U_STREAMS = ROOT / "data" / "research" / "v11u" / "streams.parquet"
V11U_STREAMS_SHA16 = "69fb30a0c0fa86fe"
RB1_PANEL_SHA16 = "bbba91f754cd5876"           # v11sig/panel.npz
RB1_IS_SHARPE = 0.566309                       # V11U OFFICIAL 2005-01-04 .. 2026-06-30 (XSFUT premise: 0.566309)
RB1_SHA16 = "1392e4c88ee00ff1"
RB1_V11_2010 = 0.379
RB1_V11_VOL = 0.1255
BLOCKS3 = tuple((y, y + 2) for y in range(2005, 2024, 3))          # 2005-07 .. 2023-25 (seven)
BLOCKS2 = tuple((y, y + 1) for y in range(2005, 2025, 2))          # arm: ten 2-year blocks 2005-06 .. 2023-24
BLOCKS5 = tuple((y, y + 4) for y in range(2005, 2021, 5))          # arm: four 5-year blocks 2005-09 .. 2020-24
MIN_LIVE3 = 100
MIN_RHO_N = 8                                  # fewer markets in a transition -> that transition's rho is NaN
STUB = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-30"))
HO_W = (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-31"))
MIN_LIVE_STUB = 20
BOOT_BLOCK_W = 13.0
N_BOOT = 2000
HAIRCUT = 0.5
# ---------------------------------------------------------------- filter
F_YEARS = tuple(range(2011, 2027))
F_WIN_Y = 6
F_MIN_LIVE = 100
F_FLOOR = 30
IS0 = pd.Timestamp("2011-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PERIODS = {"P1": (pd.Timestamp("2011-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
FAMILY = "V11U"                                # registry label (ledger: TREND)
FAM_D = "DESKAUD"
IDS = ("D-PERSIST-P", "TRT-FUT-TRENDPERSIST", "OVL-V11-PERSISTFILT", "TRT-FUT-TRENDPERSIST-L", "OVL-V11-PERSISTFILT-L")
PRIOR = {"TRT-FUT-TRENDPERSIST": 0.133, "OVL-V11-PERSISTFILT": 0.030, "TRT-FUT-TRENDPERSIST-L": 0.133, "OVL-V11-PERSISTFILT-L": 0.030}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/robtime" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/robtime/ or the scratch dir)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def q(a, p) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


def sha16_series(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def sha16_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ============================================================================ weeks and blocks
def week_start(idx) -> pd.DatetimeIndex:
    """Monday of each date's week (futtail.common.week_start, verbatim formula)."""
    idx = pd.DatetimeIndex(idx)
    return (idx - pd.to_timedelta(idx.day_of_week, unit="D")).normalize()


def week_rows(mondays: pd.DatetimeIndex, a: pd.Timestamp, b: pd.Timestamp) -> np.ndarray:
    """Weeks with Monday >= a and Monday + 4 days <= b (a week never straddles a block edge)."""
    m = pd.DatetimeIndex(mondays)
    return np.asarray((m >= a) & (m + pd.Timedelta(days=4) <= b))


def block_masks(mondays: pd.DatetimeIndex, blocks) -> list[np.ndarray]:
    return [week_rows(mondays, pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{b}-12-31")) for a, b in blocks]


def weekly_from_inst(inst: pd.DataFrame, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    """futtail.stage0.weekly_market: per-market weekly sums of the engine's per-market net contributions, on the given Mondays."""
    X = inst.groupby(week_start(inst.index)).sum()
    return X.reindex(mondays).fillna(0.0)


def weekly_live(dates: pd.DatetimeIndex, uni: np.ndarray, names: list, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    """Market-week live flag: in the engine's universe on at least one session of the week."""
    d = pd.DataFrame(uni.astype(np.int8), index=dates, columns=names)
    g = d.groupby(week_start(dates)).max()
    return g.reindex(mondays).fillna(0).astype(bool)


# ============================================================================ the trait's statistic
def block_sharpes(W: np.ndarray, live: np.ndarray, masks: list[np.ndarray], min_live: int, elig: np.ndarray | None = None,
                  idx: list[np.ndarray] | None = None) -> np.ndarray:
    """(n_blocks, K) annualised weekly Sharpes over each market's live weeks in each block; NaN where live weeks < min_live (or
    where elig[b, k] is False when elig is given). idx (per block, row indices into the block's weeks) resamples the weeks."""
    nb, K = len(masks), W.shape[1]
    S = np.full((nb, K), np.nan)
    for b, m in enumerate(masks):
        rows = np.flatnonzero(m)
        if idx is not None:
            rows = rows[idx[b]]
        x = W[rows]
        lv = live[rows]
        n = lv.sum(axis=0)
        xs = np.where(lv, x, 0.0)
        mu = xs.sum(axis=0) / np.maximum(n, 1)
        var = (np.where(lv, (x - mu) ** 2, 0.0)).sum(axis=0) / np.maximum(n - 1, 1)
        sd = np.sqrt(var)
        ok = (n >= (min_live if elig is None else 20)) & (sd > 0)
        if elig is not None:
            ok &= elig[b]
        S[b] = np.where(ok, mu / np.where(sd > 0, sd, 1.0) * SQW, np.nan)
    return S


def spearman(x: np.ndarray, y: np.ndarray, min_n: int = MIN_RHO_N) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n:
        return float("nan")
    rx = pd.Series(x[m]).rank().to_numpy()
    ry = pd.Series(y[m]).rank().to_numpy()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def demean_class(S: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Within-class arm: each block's Sharpe minus its class's mean over the block's markets with a Sharpe."""
    out = np.full_like(S, np.nan)
    for c in np.unique(cls):
        j = cls == c
        sub = S[:, j]
        mu = np.nanmean(np.where(np.isfinite(sub), sub, np.nan), axis=1, keepdims=True) if np.isfinite(sub).any() else 0.0
        out[:, j] = sub - mu
    return out


def rhos(S: np.ndarray, pairs: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Spearman rho of consecutive blocks' Sharpes (or the given block pairs); a market enters iff finite in both blocks."""
    pairs = pairs or [(b, b + 1) for b in range(S.shape[0] - 1)]
    return np.array([spearman(S[a], S[b]) for a, b in pairs])


def stat(S: np.ndarray, pairs=None) -> float:
    r = rhos(S, pairs)
    return float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")


def perm_world(S: np.ndarray, cls: np.ndarray, rng) -> np.ndarray:
    """PERM: per block, the Sharpes of the markets that have one are permuted among the markets of the same class."""
    out = np.full_like(S, np.nan)
    for b in range(S.shape[0]):
        for c in np.unique(cls):
            j = np.flatnonzero((cls == c) & np.isfinite(S[b]))
            if len(j):
                out[b, j] = S[b, rng.permutation(j)]
    return out


def ar0_world(S: np.ndarray, cls: np.ndarray, rng, pool_rows: np.ndarray | None = None) -> np.ndarray:
    """AR0: each market-block Sharpe (where the real one exists) drawn i.i.d. from its class's pooled real block Sharpes."""
    P = S if pool_rows is None else S[pool_rows]
    out = np.full_like(S, np.nan)
    for c in np.unique(cls):
        j = cls == c
        pool = P[:, j][np.isfinite(P[:, j])]
        m = np.isfinite(S[:, j])
        if len(pool) == 0:
            continue
        sub = np.full(S[:, j].shape, np.nan)
        sub[m] = rng.choice(pool, size=int(m.sum()), replace=True)
        out[:, j] = sub
    return out


def sb_index(n: int, block: float, rng) -> np.ndarray:
    """One stationary-bootstrap index over n rows (circular, mean block `block`)."""
    p = 1.0 / block
    idx = np.empty(n, np.int64)
    idx[0] = rng.integers(n)
    new = rng.random(n) < p
    fresh = rng.integers(0, n, n)
    for t in range(1, n):
        idx[t] = fresh[t] if new[t] else (idx[t - 1] + 1) % n
    return idx


def boot_stats(W: np.ndarray, live: np.ndarray, masks: list[np.ndarray], min_live: int, B: int, rng, pairs=None,
               within_cls: np.ndarray | None = None) -> np.ndarray:
    """B bootstrap replicates of the statistic: weeks resampled within each block (same weeks for every market), the real
    eligibility kept (a market eligible in a block stays eligible; its Sharpe over its resampled live weeks)."""
    S0 = block_sharpes(W, live, masks, min_live)
    elig = np.isfinite(S0)
    out = np.empty(B)
    for i in range(B):
        idx = [sb_index(int(m.sum()), BOOT_BLOCK_W, rng) for m in masks]
        S = block_sharpes(W, live, masks, min_live, elig=elig, idx=idx)
        if within_cls is not None:
            S = demean_class(S, within_cls)
        out[i] = stat(S, pairs)
    return out


def plant_weekly(W: np.ndarray, live: np.ndarray, masks: list[np.ndarray], tau: float, rng) -> np.ndarray:
    """Planted persistence: each market gets a true annualised Sharpe s_m ~ N(0, tau^2), fixed across blocks; its weekly series
    in each block is shifted by s_m x (its own live weekly sd in the block) / sqrt(52)."""
    K = W.shape[1]
    s = rng.standard_normal(K) * tau
    X = W.copy()
    for m in masks:
        rows = np.flatnonzero(m)
        x, lv = W[rows], live[rows]
        n = lv.sum(axis=0)
        mu = np.where(lv, x, 0).sum(axis=0) / np.maximum(n, 1)
        sd = np.sqrt(np.where(lv, (x - mu) ** 2, 0).sum(axis=0) / np.maximum(n - 1, 1))
        X[rows] = np.where(lv, x + (s * sd / SQW)[None, :], x)
    return X


def perm_weekly(W: np.ndarray, live: np.ndarray, masks: list[np.ndarray], cls: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Week-level PERM world: per block, whole weekly columns (and their live flags) permuted within class."""
    X, L = W.copy(), live.copy()
    for m in masks:
        rows = np.flatnonzero(m)
        for c in np.unique(cls):
            j = np.flatnonzero(cls == c)
            pj = rng.permutation(j)
            X[np.ix_(rows, j)] = W[np.ix_(rows, pj)]
            L[np.ix_(rows, j)] = live[np.ix_(rows, pj)]
    return X, L


def trait_lines(fams: dict[str, np.ndarray]) -> dict:
    lo = min(q(v, 0.05) for v in fams.values())
    hi = max(q(v, 0.95) for v in fams.values())
    return {"lo": lo, "hi": hi, "per_family": {k: {"q05": q(v, 0.05), "q50": q(v, 0.5), "q95": q(v, 0.95), "n": int(np.isfinite(v).sum())}
                                                for k, v in fams.items()}}


def trait_verdict(R: float, lines: dict) -> str:
    if np.isfinite(R) and R > 0 and R > lines["hi"]:
        return "supports"
    if np.isfinite(R) and R < lines["lo"]:
        return "contradicts"
    return "inconclusive"


# ============================================================================ the filter
def filter_schedule(W: pd.DataFrame, live: pd.DataFrame, dates: pd.DatetimeIndex, uni: np.ndarray, years=F_YEARS,
                    win_y: int = F_WIN_Y, min_live: int = F_MIN_LIVE, floor: int = F_FLOOR) -> dict:
    """{Y: {'drop': bool K, 'judged': bool K, 'row': decision session row, 'n_live': ...}} from the trailing weekly sleeve."""
    mondays = pd.DatetimeIndex(W.index)
    Wv, Lv = W.to_numpy(float), live.to_numpy(bool)
    K = Wv.shape[1]
    out = {}
    for Y in years:
        y0 = pd.Timestamp(f"{Y}-01-01")
        rows = np.flatnonzero((mondays >= pd.Timestamp(f"{Y - win_y}-01-01")) & (mondays + pd.Timedelta(days=4) < y0))
        x, lv = Wv[rows], Lv[rows]
        n = lv.sum(axis=0)
        mu = np.where(lv, x, 0).sum(axis=0) / np.maximum(n, 1)
        sd = np.sqrt(np.where(lv, (x - mu) ** 2, 0).sum(axis=0) / np.maximum(n - 1, 1))
        s = np.where(sd > 0, mu / np.where(sd > 0, sd, 1) * SQW, 0.0)
        judged = n >= min_live
        r = int(np.searchsorted(dates.to_numpy(), y0.to_datetime64(), "left"))
        if r >= len(dates):
            continue
        live_now = uni[r].astype(bool)
        drop = judged & (s <= 0)
        kept_live = live_now & ~drop
        if kept_live.sum() < floor:
            cand = np.flatnonzero(drop & live_now)
            for k in cand[np.argsort(-s[cand], kind="stable")]:
                if (live_now & ~drop).sum() >= floor:
                    break
                drop[k] = False
        out[Y] = {"drop": drop, "judged": judged, "row": r, "n_live": int(live_now.sum()), "n_kept_live": int((live_now & ~drop).sum()),
                  "sharpe": s}
    return out


def year_rows(dates: pd.DatetimeIndex, Y: int) -> np.ndarray:
    return np.asarray((dates >= pd.Timestamp(f"{Y}-01-01")) & (dates <= pd.Timestamp(f"{Y}-12-31")))


def mask_of(dates: pd.DatetimeIndex, M: np.ndarray, drops: dict) -> np.ndarray:
    """The engine's universe mask with each year's dropped markets set to 0 for that year's sessions."""
    Mf = M.copy()
    for Y, d in drops.items():
        r = year_rows(dates, Y)
        Mf[np.ix_(r, np.flatnonzero(d))] = 0
    return Mf


def draw_rx(judged: np.ndarray, count: int, rng) -> np.ndarray:
    d = np.zeros(len(judged), bool)
    pool = np.flatnonzero(judged)
    d[rng.choice(pool, size=min(count, len(pool)), replace=False)] = True
    return d


def draw_rxc(judged: np.ndarray, cls: np.ndarray, counts: dict, rng) -> np.ndarray:
    d = np.zeros(len(judged), bool)
    for c, n in counts.items():
        pool = np.flatnonzero(judged & (cls == c))
        if n:
            d[rng.choice(pool, size=min(n, len(pool)), replace=False)] = True
    return d


def cell_rows(idx: pd.DatetimeIndex, cell: str) -> np.ndarray:
    if cell == "IS":
        a, b = IS0, IS1
    elif cell == "HO":
        a, b = CUT, pd.Timestamp("2100-01-01")
    else:
        a, b = PERIODS[cell]
    return np.asarray((idx >= a) & (idx <= b))


def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * SQ) if s > 0 else float("nan")


def d_cells(a: pd.Series, b: pd.Series) -> dict:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    out = {}
    for c in CELLS:
        x = j[cell_rows(j.index, c)]
        out[c] = {"D": sharpe(x.a) - sharpe(x.b), "sa": sharpe(x.a), "sb": sharpe(x.b), "n": int(len(x))}
    return out


def boot_family(a: pd.Series, b: pd.Series, B: int = N_BOOT, seed: int = SEED) -> dict:
    """Centred stationary bootstrap of paired weeks per cell (v11hrp's week moments and resampler)."""
    from ai_trader.research.v11hrp import common as H

    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    rng = np.random.default_rng(seed)
    out = {}
    for c in CELLS:
        x = j[cell_rows(j.index, c)]
        if len(x) < 40:
            out[c] = None
            continue
        Mw, _ = H.week_moments(x)
        d0 = sharpe(x.a) - sharpe(x.b)
        db = H.boot_d(Mw, H.sb_weeks(len(Mw), B, BOOT_BLOCK_W, rng)) - d0
        out[c] = {"plus": db, "minus": -db}
    return out


def verdict_is(cells: dict, lines: dict) -> str:
    d = cells["IS"]["D"]
    if d > 0 and d > lines["IS"]["hi"] and all(cells[p]["D"] >= lines[p]["lo"] for p in PERIODS):
        return "supports"
    if d < lines["IS"]["lo"]:
        return "contradicts"
    return "inconclusive"


def verdict_ho(v_is: str, cells: dict, lines: dict) -> str:
    d = cells["HO"]["D"]
    if v_is == "supports" and d > 0 and d > lines["HO"]["hi"]:
        return "supports"
    if d < lines["HO"]["lo"]:
        return "contradicts"
    return "inconclusive"


# ============================================================================ engine
def base():
    """(pre, M, SIG): V11HRP's setup (V11U's OFFICIAL inputs: U47 precompute, official 46 mask) and V11's signals."""
    from ai_trader.research.v11hrp import common as H

    pre, M = H.setup()
    return pre, M, F.signals(pre, M)


def universe(pre: F.Pre, M: np.ndarray, SIG: np.ndarray) -> np.ndarray:
    sizeable = np.isfinite(SIG) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    return pre.tradable & began & pre.alive & (M > 0) & pre.ok


def p1_vol(s: pd.Series) -> float:
    x = s[cell_rows(s.index, "P1")].dropna()
    return float(x.std(ddof=1) * SQ)


def filtered_stream(pre: F.Pre, M: np.ndarray, drops: dict, target: float, steps: int = 1) -> tuple[pd.Series, float]:
    """(stream, tau multiplier): V11 on the reduced universe (signals over in-universe markets, 1/n and the IDM over the rest),
    tau re-fitted by `steps` ratio updates on P1's realised vol, then the final run (v11cap.common.simulate_c, the engine copy)."""
    from ai_trader.research.v11cap import common as VK

    Mf = mask_of(pre.dates, M, drops)
    SIG = F.signals(pre, Mf)
    m = 1.0
    for _ in range(steps):
        m *= target / p1_vol(VK.simulate_c(pre, Mf, SIG, tau_mult=m))
    return VK.simulate_c(pre, Mf, SIG, tau_mult=m), m


def official_weekly(pre: F.Pre, M: np.ndarray, SIG: np.ndarray, mondays: pd.DatetimeIndex | None = None):
    """(off net stream, weekly sleeve on the official 46, weekly live flags) from the frozen engine."""
    o = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    off, inst = o["net"], o["inst"]
    names = VC.official_names(pre.names)
    if mondays is None:
        mondays = pd.DatetimeIndex(sorted(set(week_start(inst.index))))
    Wk = weekly_from_inst(inst[names], mondays)
    uni = universe(pre, M, SIG)
    kk = [pre.names.index(n) for n in names]
    Lv = weekly_live(pre.dates, uni[:, kk], names, mondays)
    return off, Wk, Lv


# ============================================================================ bookkeeping (captured appends)
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP_DIR)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP_DIR)


def ledger_root() -> Path:
    from ai_trader.research.bystream import common as BS

    root = SCR / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(BS.origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
