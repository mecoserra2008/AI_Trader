"""TRCROWD common layer (IDEATION-26 2027-01-02e, programme 6; spec research/ideation/2027-01-02e_candidates.md section 6 items 6
and 17, section 7 rows 8-10 (D-TRCROWD-P, D-P3REV-DECOMP, D-COTR5S-FEED), section 1 PS-1(d) / RB-1 rows).

Questions:
  * MEC-FUT-TSCROWD: does speculator crowding on the trend's side lower futures trend continuation? FUTHZ's weekly panel
    (futhz.common.weekly_panel on V11HRP's setup = V11U's official engine inputs) restricted to the 27 V11 markets with a COT code
    (cotrisk.common.V11_COT). Regressor x = sign(26-week z-sum) (futhz.common.regressor), target y = next week's z
    (futhz.common.target); a row belongs to a cell by its target week's last session. COT z = COTR-5's usable z
    (cotrisk.v11.usable_z: spliced z156 (disaggregated / TFF speculator net, legacy non-commercial where missing), the latest
    report RELEASED strictly before the row's decision session = the week's last session; stale > 112 days = missing).
    Crowded = |z| >= 1.5 with sign(z) = x. Usable rows: finite z, x != 0, finite y. b_c / b_u = market-FE pooled slopes of y on
    x within crowded / uncrowded usable rows; D = b_c - b_u.
  * FWD-COTR5S-F: H-COTR-5s's cap on calendar 2027. The cap is futtail.engine's scale hook (target x 0.5 where the usable
    session z has |z| >= 1.5 and sign(z) = sign(target)); since the target's sign is SIGNAL's and the engine's target is linear in
    SIGNAL, the same cap is fastv11.simulate with SIGNAL x s (s = 0.5 on flagged cells), the slim path D-COTR5S-FEED checks.

Cells (by target date): POOL 2007-01-01 .. 2026-06-30 (decisive), E07 2007-09, P1 2010-18, P2 2019-22, P3 2023-26H1, HO
2026-07-01 .. panel end (2026-12-22).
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

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "trcrowd"
CAP = OUT / "append"
SCR = Path(os.environ.get("TRCROWD_SCRATCH") or (Path(tempfile.gettempdir()) / "trcrowd_scratch"))
VERSION = "trcrowd.v1"
PROGRAMME = "TRCROWD"
SEED = 20270115
CELLS = {"POOL": ("2007-01-01", "2026-06-30"), "E07": ("2007-01-01", "2009-12-31"), "P1": ("2010-01-01", "2018-12-31"),
         "P2": ("2019-01-01", "2022-12-31"), "P3": ("2023-01-01", "2026-06-30"), "HO": ("2026-07-01", "2100-01-01"),
         "Y2025": ("2025-01-01", "2025-12-31")}     # Y2025: a one-year proxy window for the 2027 read's calibration and power
THR = 1.5
L_SIG = 26
YOUNG_DAYS = 60
MIN_SHIFT_W = 52
BLOCK_W = 13
HAIRCUT = 0.5                                  # DCHK22
CAP_SCALE = 0.5
RB1_IS_SHARPE = 0.5663
RB1_SHA16 = "1392e4c88ee00ff1"
RB1_PANEL_SHA16 = "bbba91f754cd5876"           # v11sig/panel.npz sha256[:16]
RB1_B26 = {"IS": -0.00881610260073553, "P3": -0.07172508615122014}   # futhz/res_tsm.json (official 46)
RB1_COTCROWD = {"share_crowded": 0.43, "median_days_first": 68.0}     # DESC25 D-COTCROWD-WIN (IS winning legs)
RB1_COTR5S = {"IS_capped": 0.58439, "IS_v11": 0.56631, "HO_capped": 0.90437, "es5_IS_capped": 0.01871}  # H-COTR-5s stored rows
FAM_M = "COTR"                                 # H-COTR-1's registry label (premise check; the ideation wrote COTR-A)
FAM_F = "COTR-B"                               # H-COTR-5s's registry label
FAM_D = "DESKAUD"
PRIOR = {"MEC-FUT-TSCROWD": 0.200, "FWD-COTR5S-F": 0.030}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}

q = FH.q
lines_from = FH.lines_from
tail_p = FH.tail_p
sb_index = FH.sb_index
counts_from_index = FH.counts_from_index


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/trcrowd" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/trcrowd/ or the scratch dir)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    return FH.jsonable(o)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha16_series(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def sha16_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ============================================================================ COT z tables
def cot_ztab(col: str | None = None) -> dict:
    """cotrisk.v11.cot_z_table (spliced L156 / G_L156) when col is None; otherwise the same table built from one column only
    ('L156' = disaggregated managed money / TFF leveraged funds; 'G_L156' = legacy non-commercial)."""
    from ai_trader.research.cotrisk import common as CC
    from ai_trader.research.cotrisk import v11 as CV

    if col is None:
        return CV.cot_z_table()
    p = pd.read_parquet(CC.COTX / "panel.parquet", columns=["ticker", "report", "release", col])
    out = {}
    for tk, g in p.groupby("ticker"):
        g = g.sort_values("report")
        out[tk] = pd.DataFrame({"report": pd.to_datetime(g["report"]).values, "release": pd.to_datetime(g["release"]).values,
                                "z": g[col].to_numpy(float)}).dropna(subset=["z"])
    return out


def usable_z(ztab: dict, names: list[str], when) -> np.ndarray:
    from ai_trader.research.cotrisk import v11 as CV

    return CV.usable_z(ztab, names, pd.DatetimeIndex(when))


# ============================================================================ the weekly crowding panel
def cell_rows(tdates: pd.DatetimeIndex, c: str, end: pd.Timestamp | None = None) -> np.ndarray:
    a, b = (pd.Timestamp(x) for x in CELLS[c])
    if c == "HO" and end is not None:
        b = end
    d = pd.DatetimeIndex(tdates)
    return np.asarray((d >= a) & (d <= b))


def run_age_days(X: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Days since the current run of constant sign(X) began (a NaN or 0 row breaks the run); NaN where X is not +-1."""
    W, K = X.shape
    d = pd.DatetimeIndex(dates).to_numpy(dtype="datetime64[ns]")
    out = np.full((W, K), np.nan)
    for k in range(K):
        start = -1
        prev = np.nan
        for w in range(W):
            x = X[w, k]
            if not np.isfinite(x) or x == 0:
                start, prev = -1, np.nan
                continue
            if start < 0 or x != prev:
                start, prev = w, x
            out[w, k] = (d[w] - d[start]) / np.timedelta64(1, "D")
    return out


def panel(pre: F.Pre, ztab: dict | None = None, L: int = L_SIG) -> dict:
    """FUTHZ's weekly panel on the official 46, restricted to the 27 COT markets, with x, y, the usable z and the trend's age."""
    from ai_trader.research.cotrisk import common as CC

    P = FH.weekly_panel(pre)
    names = list(P["names"])
    ks = np.array([i for i, n in enumerate(names) if n in CC.V11_COT])
    sub = [names[i] for i in ks]
    Zw = P["Z"][:, ks]
    X = FH.regressor(Zw, L, "sign")
    lvl = np.abs(FH.regressor(Zw, L, "level"))
    Y = FH.target(Zw)
    dates = pd.DatetimeIndex(P["dates"])
    Zc = usable_z(ztab if ztab is not None else cot_ztab(), sub, dates)
    return {"dates": dates, "tdates": FH.target_dates(dates), "names": sub, "cls": np.asarray(P["cls"])[ks].astype(str),
            "Zw": Zw, "X": X, "Y": Y, "Z": Zc, "lvl": lvl, "age": run_age_days(X, dates), "all_names": names, "P": P}


def crowd_flags(Zc: np.ndarray, X: np.ndarray, thr: float = THR) -> np.ndarray:
    fz = np.isfinite(Zc)
    z = np.where(fz, Zc, 0.0)
    return fz & np.isfinite(X) & (X != 0) & (np.abs(z) >= thr) & (np.sign(z) == np.where(np.isfinite(X), X, 0.0))


def usable_rows(Zc: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.isfinite(Zc) & np.isfinite(X) & (np.where(np.isfinite(X), X, 0.0) != 0) & np.isfinite(Y)


def split(X: np.ndarray, use: np.ndarray, crowd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = np.where(use & crowd, X, np.nan)
    Xu = np.where(use & ~crowd, X, np.nan)
    return Xc, Xu


def d_stat(Xc, Xu, Y, rows) -> tuple[float, float, float]:
    bc = FH.fe_b(Xc, Y, rows)
    bu = FH.fe_b(Xu, Y, rows)
    return bc - bu, bc, bu


def d_cells(Xc, Xu, Y, tdates, cells=tuple(CELLS)) -> dict:
    out = {}
    for c in cells:
        r = cell_rows(tdates, c)
        D, bc, bu = d_stat(Xc, Xu, Y, r)
        out[c] = {"D": D, "b_c": bc, "b_u": bu, "n_c": int((np.isfinite(Xc) & np.isfinite(Y) & r[:, None]).sum()),
                  "n_u": int((np.isfinite(Xu) & np.isfinite(Y) & r[:, None]).sum())}
    return out


def identified(X, use, crowd, rows) -> dict:
    """Markets whose crowded (uncrowded) usable rows in the cell carry both signs of x: only they enter b_c (b_u) under market FE."""
    r = rows[:, None]
    out = {}
    for lab, m in (("crowded", use & crowd & r), ("uncrowded", use & ~crowd & r)):
        pos = (m & (X > 0)).sum(0)
        neg = (m & (X < 0)).sum(0)
        ok = (pos > 0) & (neg > 0)
        out[lab] = {"markets_identified": int(ok.sum()), "markets_with_rows": int((m.sum(0) > 0).sum()),
                    "rows_in_identified": int(m[:, ok].sum()), "rows": int(m.sum())}
    return out


# ---------------------------------------------------------------------------- interaction form (common market FE)
def _int_parts(X, Y, use, crowd, rows):
    """Per (week, market) pieces of y = a_i + b x + d (x * crowd) on usable rows in the cell (market FE common to both)."""
    m = use & rows[:, None] & np.isfinite(Y)
    x1 = np.where(m, X, 0.0)
    x2 = np.where(m & crowd, X, 0.0)
    y = np.where(m, Y, 0.0)
    mm = m.astype(float)
    return np.stack([mm, x1, x2, y, x1 * x1, x2 * x2, x1 * x2, x1 * y, x2 * y])       # (9, W, K)


def _int_solve(S) -> np.ndarray:
    """S: (9, ..., K) sums per market; returns d (...,) from the within-market 2x2 normal equations."""
    n, s1, s2, sy, s11, s22, s12, s1y, s2y = S
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = n > 1
        nn = np.where(ok, n, 1.0)
        a11 = np.where(ok, s11 - s1 * s1 / nn, 0).sum(-1)
        a22 = np.where(ok, s22 - s2 * s2 / nn, 0).sum(-1)
        a12 = np.where(ok, s12 - s1 * s2 / nn, 0).sum(-1)
        c1 = np.where(ok, s1y - s1 * sy / nn, 0).sum(-1)
        c2 = np.where(ok, s2y - s2 * sy / nn, 0).sum(-1)
        det = a11 * a22 - a12 * a12
        return np.where(det > 0, (a11 * c2 - a12 * c1) / det, np.nan)


def d_int(X, Y, use, crowd, rows) -> float:
    """Interaction form: D_int = d in y = a_i + b x + d x * crowd (market FE estimated on all usable rows of the cell). Identified
    from crowded vs uncrowded weeks of the same sign; an arm in the IS run and the statistic of the 2027 read."""
    return float(_int_solve(_int_parts(X, Y, use, crowd, rows).sum(1)))


def week_boot_dint(X, Y, use, crowd, rows, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    Pt = _int_parts(X, Y, use, crowd, rows)
    d0 = float(_int_solve(Pt.sum(1)))
    ix = np.flatnonzero(rows)
    idx = sb_index(len(ix), B, block, rng)
    G = np.zeros((B, len(rows)))
    G[:, ix] = counts_from_index(idx, len(ix))
    S = np.einsum("bw,pwk->pbk", G, Pt)
    return _int_solve(S) - d0


def market_boot_dint(X, Y, use, crowd, rows, B: int, rng) -> np.ndarray:
    Pt = _int_parts(X, Y, use, crowd, rows).sum(1)        # (9, K)
    d0 = float(_int_solve(Pt))
    K = Pt.shape[1]
    Dm = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)   # (B, K)
    S = Pt[:, None, :] * Dm[None, :, :]                   # copies scale every sum of a market
    return _int_solve(S) - d0


def tercile_cuts(lvl: np.ndarray, use: np.ndarray, rows: np.ndarray) -> tuple[float, float]:
    v = lvl[use & rows[:, None] & np.isfinite(lvl)]
    return float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3))


def d_cond(X, Y, use, crowd, age, lvl, rows, cuts) -> dict:
    """Trend-age x signal-strength stratified D: strata = (age < 60 d, >= 60 d) x (|26-week level| terciles, cut points fixed
    on the POOL cell's usable rows); D_cond = sum over strata of w_s (b_c,s - b_u,s), w_s = crowded rows in s / crowded rows in
    strata where both slopes exist."""
    a1, a2 = cuts
    young = np.where(np.isfinite(age), age < YOUNG_DAYS, False)
    st = np.where(lvl < a1, 0, np.where(lvl < a2, 1, 2))
    parts = {}
    num = 0.0
    wsum = 0.0
    for ag in (0, 1):
        for s in (0, 1, 2):
            m = use & ((young if ag == 0 else ~young)) & (st == s) & np.isfinite(lvl)
            Xc, Xu = split(X, m, crowd)
            D, bc, bu = d_stat(Xc, Xu, Y, rows)
            n_c = int((np.isfinite(Xc) & rows[:, None]).sum())
            parts[f"{'young' if ag == 0 else 'old'}_s{s}"] = {"D": D, "n_c": n_c}
            if np.isfinite(D) and n_c > 0:
                num += n_c * D
                wsum += n_c
    return {"D_cond": num / wsum if wsum > 0 else float("nan"), "strata": parts}


def week_boot_dcond(X, Y, use, crowd, age, lvl, rows, cuts, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    """Stationary week bootstrap of D_cond (the same resampled weeks for every stratum's two slopes; stratum weights fixed at the
    real crowded counts); D_cond* - D_cond."""
    a1, a2 = cuts
    young = np.where(np.isfinite(age), age < YOUNG_DAYS, False)
    st = np.where(lvl < a1, 0, np.where(lvl < a2, 1, 2))
    ix = np.flatnonzero(rows)
    idx = sb_index(len(ix), B, block, rng)
    G = np.zeros((B, len(rows)))
    G[:, ix] = counts_from_index(idx, len(ix))
    num = np.zeros(B)
    wsum = 0.0
    d0 = 0.0
    for ag in (0, 1):
        for s in (0, 1, 2):
            m = use & (young if ag == 0 else ~young) & (st == s) & np.isfinite(lvl)
            Xc, Xu = split(X, m, crowd)
            D, _, _ = d_stat(Xc, Xu, Y, rows)
            n_c = int((np.isfinite(Xc) & rows[:, None]).sum())
            if not (np.isfinite(D) and n_c > 0):
                continue
            Ds = FH.fe_weighted(Xc, Y, rows, G) - FH.fe_weighted(Xu, Y, rows, G)
            num += n_c * np.nan_to_num(Ds, nan=D)
            d0 += n_c * D
            wsum += n_c
    return num / wsum - d0 / wsum


# ============================================================================ null worlds
def shift_z(Zc: np.ndarray, rng, min_shift: int = MIN_SHIFT_W) -> np.ndarray:
    """Per market: the usable-z column circularly shifted within its own finite span by an independent s in [52, n - 52] weeks
    (keeps each market's crowding frequency, persistence and z distribution; destroys the alignment with its trend)."""
    out = np.full(Zc.shape, np.nan)
    for k in range(Zc.shape[1]):
        f = np.flatnonzero(np.isfinite(Zc[:, k]))
        if len(f) < 2 * min_shift + 2:
            continue
        a, b = f[0], f[-1] + 1
        n = b - a
        s = int(rng.integers(min_shift, n - min_shift))
        out[a:b, k] = np.roll(Zc[a:b, k], s)
    return out


def random_flags(use: np.ndarray, rate: np.ndarray, rng) -> np.ndarray:
    """Bernoulli flags on usable rows at each market's real on-rate."""
    return use & (rng.random(use.shape) < rate[None, :])


def live_start(Y: np.ndarray) -> int:
    return int(np.argmax(np.isfinite(Y).any(1)))


def planted_Y(Y: np.ndarray, X: np.ndarray, crowd: np.ndarray, s: int, g: float) -> np.ndarray:
    """y* = the real target panel circularly shifted by a common s weeks within the live span (real cross-section and vol
    clustering, no alignment with x) + g x x on crowded rows (g = 0: a null world; g < 0: a planted gap for power)."""
    i0 = live_start(Y)
    Yn = np.full(Y.shape, np.nan)
    Yn[i0:] = np.roll(Y[i0:], int(s), axis=0)
    add = np.where(crowd & np.isfinite(X), g * np.where(np.isfinite(X), X, 0.0), 0.0)
    return Yn + add


def week_boot_d(Xc, Xu, Y, rows, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    """Stationary bootstrap of the cell's weeks (both slopes on the same resampled weeks); D* - D (centred)."""
    ix = np.flatnonzero(rows)
    if len(ix) < 10:
        return np.full(B, np.nan)
    D0 = d_stat(Xc, Xu, Y, rows)[0]
    idx = sb_index(len(ix), B, block, rng)
    G = np.zeros((B, len(rows)))
    G[:, ix] = counts_from_index(idx, len(ix))
    return FH.fe_weighted(Xc, Y, rows, G) - FH.fe_weighted(Xu, Y, rows, G) - D0


def market_boot_d(Xc, Xu, Y, rows, B: int, rng) -> np.ndarray:
    """Market-block bootstrap (markets resampled with replacement, all their weeks; the same draw for both slopes); D* - D."""
    nc, dc = FH.fe_parts(Xc, Y, rows)
    nu, du = FH.fe_parts(Xu, Y, rows)
    K = len(nc)
    D0 = nc.sum() / dc.sum() - nu.sum() / du.sum()
    d = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (d @ nc) / (d @ dc) - (d @ nu) / (d @ du) - D0


def diag_t(Xc, Xu, Y, rows) -> dict:
    """Diagnostics only (never a rule): the interaction regression's D t-stats. y on [x, x * crowd] with market FE on the usable
    rows is not identical to the split slopes; report each slope's FE diagnostics (iid OLS, market-clustered, Driscoll-Kraay)."""
    return {"crowded": FH.fe_diag(Xc, Y, rows), "uncrowded": FH.fe_diag(Xu, Y, rows)}


Q_LO, Q_HI = 0.05, 0.975                       # PREMISE FIX (disclosed): the contradiction line is the widest q975, not q95


def lines_rule(fams: dict, centred: set, q_lo: float = Q_LO, q_hi: float = Q_HI) -> tuple[float, float, dict]:
    """Widest q_lo / q_hi over families (centred families on their own median). PREMISE FIX: with the widest q95 as the upper line
    the planted family's leave-family-out false-contradiction rate was 6.9 % (> 5 %); the support line (q05) passed (<= 4.5 %)."""
    per = {}
    for k, v in fams.items():
        v = np.asarray(v, float)
        if k in centred:
            v = v - np.nanmedian(v)
        per[k] = (q(v, q_lo), q(v, q_hi))
    return min(a for a, _ in per.values()), max(b for _, b in per.values()), per


def rule(D_pool: float, D_p3: float, L_pool: tuple) -> str:
    """The registered MEC-FUT-TSCROWD rule: supports iff D_POOL < lo_POOL and D_P3 < 0; contradicts iff D_POOL > hi_POOL."""
    if D_pool < L_pool[0] and D_p3 < 0:
        return "supports"
    if D_pool > L_pool[1]:
        return "contradicts"
    return "inconclusive"


def rule_ho(D: float, L: tuple) -> str:
    if D < L[0]:
        return "supports"
    if D > L[1]:
        return "contradicts"
    return "inconclusive"


# ============================================================================ the cap (FWD-COTR5S-F's slim path)
def cap_signal(SIG: np.ndarray, Zs: np.ndarray, thr: float = THR, scale: float = CAP_SCALE) -> tuple[np.ndarray, np.ndarray]:
    """SIGNAL x s, s = scale where the session's usable z has |z| >= thr and sign(z) = sign(SIGNAL) (SIGNAL finite, != 0); the
    flag matrix too. Equal to futtail.engine's scale hook with cotrisk.book.cap_fn (the target's sign is SIGNAL's; the target is
    linear in SIGNAL)."""
    fs = np.isfinite(SIG)
    fz = np.isfinite(Zs)
    sg = np.sign(np.where(fs, SIG, 0.0))
    z = np.where(fz, Zs, 0.0)
    flag = fs & fz & (sg != 0) & (np.abs(z) >= thr) & (np.sign(z) == sg)
    return np.where(flag, SIG * scale, SIG), flag


def weekly(net: pd.Series) -> pd.Series:
    x = net.dropna()
    return (1.0 + x).groupby(pd.DatetimeIndex(x.index).to_period("W-FRI")).prod() - 1.0


def es5(x) -> float:
    from ai_trader.research.volmon import sizing as Z

    return Z.es(np.asarray(x, float), 0.05)


def sharpe_d(x) -> float:
    return FH.sharpe_d(x)


def sharpe_w(x) -> float:
    return FH.sharpe_w(x)


def pair_week_boot(a: np.ndarray, b: np.ndarray, B: int, rng, block: float = 4.0) -> np.ndarray:
    """Centred stationary bootstrap of paired weekly returns: (ES5(a*) - ES5(b*)) - (ES5(a) - ES5(b))."""
    D0 = es5(a) - es5(b)
    idx = sb_index(len(a), B, block, rng)
    return np.array([es5(a[i]) - es5(b[i]) for i in idx]) - D0


# ============================================================================ bookkeeping
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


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
