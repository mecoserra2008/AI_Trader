"""DEADZ common layer (IDEATION-26 2027-01-02e, programme 8; spec research/ideation/2027-01-02e_candidates.md section 6 items 12
and 16, section 7 row 12 (D-DEADZ-P), section 1 PS-1(d) / RB-1 rows). Frozen at the premise commit with run.py and later.py.

Questions:
  * PH-V11-DEADZ-0509 (post hoc; V11SIG's lead re-asked on years no report printed): on V11SIG's frozen weekly panel
    (data/research/v11sig/panel.npz, sha16 bbba91f754cd5876), market-weeks of 2005-09 (V11SIG's PRE cell: forecast week in
    2005-01-01 .. 2009-12-31, target week ending before 2010-01-01) with 0 < |S| < 5. Target: the forecast-signed next-week z
    demeaned by the market's trailing mean target (V11SIG's drift arm, verbatim: mean of the market's targets of weeks w-1 ..
    w-260, at least 52 finite, all of which end by the forecast date). Statistic M = mean over the bin of sign(S) x (z - mu).
    H1: M < 0 and M below the widest lower line.
  * OVL-V11-DEADZ-F (forward): V11's frozen engine (fastv11.simulate) with the daily SIGNAL set to 0 where |SIGNAL| < 5 (buffer,
    tau, IDM, vol gate unchanged) vs V11, on calendar 2027 from the trendsr.forward cache; weekly net Sharpe difference vs
    risk-matched random-flatten worlds (each market's real dead-zone column circularly shifted inside the window, the shifted
    cells scaled so the removed |SIGNAL| mass matches; premise fix) and the paired week bootstrap, q025 / q975 (premise fix); the
    plain random-flatten worlds (shifted cells set to 0) are an arm. Its 2005-09 run is an arm of PH-V11-DEADZ-0509.

Premise fixes (disclosed before registration): (1) PH-V11-DEADZ-0509's support line is the widest q025 (q05: common-shift
held-out false support 6.7 %); (2) the overlay's registered random-flatten family is risk-matched (plain zeroing of the same
share removes about five times the dead zone's gross risk: sd 0.27 vs the bootstrap's 0.07 on proxy years, power <= 0.01 at
+0.2 Sharpe); (3) the overlay's lines are q025 / q975 (q95 held-out false support 7.2 % plain, 5.6 % risk-matched).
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
from ai_trader.research.v11sig import common as V
from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "deadz"
CAP = OUT / "append"
SCR = Path(os.environ.get("DEADZ_SCRATCH") or (Path(tempfile.gettempdir()) / "deadz_scratch"))
VERSION = "deadz.v1"
PROGRAMME = "DEADZ"
SEED = 20270205
DZ = 5.0                                       # V11SIG's bin edge (TW-1)
MU_WIN, MU_MIN = 260, 52                       # V11SIG's drift arm
PRE0, PRE1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")
YEARS_PRE = (2005, 2006, 2007, 2008, 2009)
HAIRCUT = 0.5                                  # DCHK22
B0 = 0.004                                     # V11SIG's planted-linear size (weekly z per unit of SIGNAL)
MIN_OFF = 20                                   # sessions: minimum circular offset of a random-flatten column
BOOT_BLOCK_W = 13.0                            # weeks (panel statistic)
PAIR_BLOCK_W = 4.0                             # weeks (paired weekly Sharpe bootstrap)
RB1_IS_SHARPE = 0.566309
RB1_SHA16 = "1392e4c88ee00ff1"
RB1_PANEL_SHA16 = "bbba91f754cd5876"
RB1_V11SIG_BIN0 = {"r": -0.00647, "n": 9277, "level": -0.017}     # V11SIG IS [0, 5) as printed (report): per unit, count, level
RB1_FUTHZ_XS121_IS = 0.0173
FAM_V11 = "V11U"                               # registry label (ledger: TREND)
FAM_D = "DESKAUD"
PRIOR = {"PH-V11-DEADZ-0509": 0.030, "OVL-V11-DEADZ-F": 0.030}
Q_LO, Q_HI = 0.025, 0.95                      # PREMISE FIX (disclosed): the support line is the widest q025 (with q05 the common-shift
                                               # family's held-out false support was 6.7 %); the contradiction line stays the widest q95

q = FH.q
sb_index = FH.sb_index
sharpe_w = FH.sharpe_w
sharpe_d = FH.sharpe_d


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/deadz" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/deadz/ or the scratch dir)")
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


# ============================================================================ the panel statistic (PH-V11-DEADZ-0509)
def load_panel() -> dict:
    return V.load_panel()


def pre_cell(P: dict) -> np.ndarray:
    """(W,) V11SIG's PRE cell: forecast week in 2005-09, target week ending before 2010-01-01."""
    return V.week_cells(P["d"], P["e"])["PRE"]


def trail_mu(Z: np.ndarray) -> np.ndarray:
    """V11SIG's drift arm verbatim: per market, the mean of targets of weeks w-1 .. w-260 (>= 52 finite). Target w-1 is the
    move of week w, which ends at the forecast date of week w: point in time."""
    return pd.DataFrame(Z).shift(1).rolling(MU_WIN, min_periods=MU_MIN).mean().to_numpy()


def demean(Z: np.ndarray) -> np.ndarray:
    return Z - trail_mu(Z)


def bin_mask(S: np.ndarray, Y: np.ndarray, m: np.ndarray, lo: float = 0.0, hi: float = DZ, strict_lo: bool = True) -> np.ndarray:
    A = np.abs(S)
    ok = np.isfinite(S) & np.isfinite(Y) & m[:, None]
    low = (A > lo) if strict_lo else (A >= lo)
    return ok & low & (A < hi)


def m_stat(S: np.ndarray, Y: np.ndarray, m: np.ndarray) -> float:
    """M = mean of sign(S) x Y over market-weeks in the week mask m with 0 < |S| < 5 (Y: demeaned z for the registered
    statistic)."""
    b = bin_mask(S, Y, m)
    n = int(b.sum())
    return float((np.sign(S[b]) * Y[b]).sum() / n) if n else float("nan")


def m_world(S: np.ndarray, Z: np.ndarray, m: np.ndarray) -> float:
    """The registered pipeline on a world's (S, Z): demean Z by its own trailing mean, then M."""
    return m_stat(S, demean(Z), m)


def g_dz(S: np.ndarray, c: float) -> np.ndarray:
    """Planted dead-zone response: -c x sign(S) where 0 < |S| < 5, else 0 (NaN S -> 0)."""
    A = np.abs(S)
    return np.where(np.isfinite(S) & (A > 0) & (A < DZ), -c * np.sign(np.nan_to_num(S)), 0.0)


def planted_Z(Z: np.ndarray, Sp: np.ndarray, c: float = 0.0, b_lin: float = 0.0) -> np.ndarray:
    """Z + b_lin x S' + g_dz(S', c) where S' is finite (the target itself is never set to NaN, so the trailing mean keeps its
    rows)."""
    add = np.where(np.isfinite(Sp), b_lin * np.nan_to_num(Sp), 0.0) + g_dz(Sp, c)
    return Z + add


def live_start(S: np.ndarray) -> int:
    return int(np.flatnonzero(np.isfinite(S).any(axis=1))[0])


def shift_common_live(S: np.ndarray, rng, min_lag: int = 52) -> np.ndarray:
    """All markets' forecasts shifted by one lag along the LIVE calendar weeks (from the first week with any forecast; the
    panel's 2000-04 rows hold none), so a 2005-09 week always receives a forecast from a live week (V11SIG's shift_common rolled
    the whole grid; for the new window the dead 2000-04 rows would have dropped about a fifth of the draws' pairs)."""
    w0 = live_start(S)
    n = S.shape[0] - w0
    L = int(rng.integers(min_lag, n - min_lag))
    out = S.copy()
    out[w0:] = np.roll(S[w0:], L, axis=0)
    return out


def families_world(S, Z, m, vix, rng, Zd: np.ndarray | None = None) -> dict:
    """One draw of V11SIG's five families (shifted-signal, common-shift, forecast-shuffle, sign-randomised, planted-linear on a
    common-shift base), each passed through the registered pipeline on cell m. Common shifts roll the live weeks."""
    Zd = demean(Z) if Zd is None else Zd
    out = {"shift": m_stat(V.shift_world(S, vix, rng), Zd, m),
           "shift_common": m_stat(shift_common_live(S, rng), Zd, m),
           "shuffle": m_stat(V.shuffle_world(S, vix, rng), Zd, m),
           "sign": m_world(S, V.sign_world(Z, rng), m)}
    Sp = shift_common_live(S, rng)
    out["plant_lin"] = m_world(Sp, planted_Z(Z, Sp, 0.0, B0), m)
    return out


def boot_weeks_m(S, Y, m, B, rng, block=BOOT_BLOCK_W) -> np.ndarray:
    """Centred stationary week-block bootstrap of M within the cell's weeks (all markets jointly; Y fixed = demeaned z)."""
    w = np.flatnonzero(m)
    Sc, Yc = S[w], Y[w]
    one = np.ones(len(w), bool)
    m0 = m_stat(Sc, Yc, one)
    ix = sb_index(len(w), B, block, rng)
    return np.array([m_stat(Sc[i], Yc[i], one) for i in ix]) - m0


def boot_markets_m(S, Y, m, B, rng) -> np.ndarray:
    w = np.flatnonzero(m)
    Sc, Yc = S[w], Y[w]
    one = np.ones(len(w), bool)
    keep = np.flatnonzero(np.isfinite(Sc).any(axis=0))
    m0 = m_stat(Sc, Yc, one)
    out = np.empty(B)
    for i in range(B):
        c = keep[rng.integers(0, len(keep), len(keep))]
        out[i] = m_stat(Sc[:, c], Yc[:, c], one)
    return out - m0


def lines_sets(fams: dict, q_lo: float = Q_LO, q_hi: float = Q_HI) -> tuple[float, float, dict]:
    """Widest q_lo / q_hi over every family raw and centred on its own median (V11SIG's construction)."""
    per = {}
    for k, v in fams.items():
        v = np.asarray(v, float)
        per[f"{k}_raw"] = (q(v, q_lo), q(v, q_hi))
        c = v - np.nanmedian(v)
        per[f"{k}_cen"] = (q(c, q_lo), q(c, q_hi))
    return min(a for a, _ in per.values()), max(b for _, b in per.values()), per


def rule(M: float, lo: float, hi: float) -> str:
    """The registered PH-V11-DEADZ-0509 rule: supports iff M < 0 and M < lo; contradicts iff M > hi."""
    if np.isfinite(M) and M < 0 and M < lo:
        return "supports"
    if np.isfinite(M) and M > hi:
        return "contradicts"
    return "inconclusive"


def pvals(v: float, fams: dict) -> dict:
    """Largest one-sided tail fraction over families, raw and centred (the calibrated p)."""
    lo_p, hi_p = [], []
    for k, a in fams.items():
        a = np.asarray(a, float)
        a = a[np.isfinite(a)]
        for x in (a, a - np.median(a)):
            lo_p.append(float(np.mean(x <= v)))
            hi_p.append(float(np.mean(x >= v)))
    return {"p_lo": max(lo_p), "p_hi": max(hi_p)}


# ============================================================================ the overlay (OVL-V11-DEADZ-F and the 2005-09 arm)
def base():
    """(pre, M, SIG): V11HRP's setup (V11U's official engine inputs) and V11's daily SIGNAL."""
    return FH.base()


def dz_mask(SIG: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(T, K) cells to flatten: finite SIGNAL with |SIGNAL| < 5 on the window's rows."""
    fin = np.isfinite(SIG)
    return rows[:, None] & fin & (np.abs(np.where(fin, SIG, 0.0)) < DZ)


def flatten(SIG: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, 0.0, SIG)


def rand_mask(mask: np.ndarray, SIG: np.ndarray, rows: np.ndarray, rng, min_off: int = MIN_OFF,
              groups: np.ndarray | None = None) -> np.ndarray:
    """Random-flatten world matched in flattened share: each market's real mask column, restricted to its live window rows
    (finite SIGNAL), circularly shifted by an independent offset in [min_off, n - min_off]; `groups` (T,) splits the window
    (e.g. calendar years) and shifts within each group. Columns with n < 2 x min_off + 1 keep their own mask."""
    out = mask.copy()
    fin = np.isfinite(SIG)
    gs = [rows] if groups is None else [rows & (groups == g) for g in np.unique(groups[rows])]
    for r in gs:
        for k in range(mask.shape[1]):
            ix = np.flatnonzero(r & fin[:, k])
            n = len(ix)
            if n < 2 * min_off + 1:
                continue
            out[ix, k] = np.roll(mask[ix, k], int(rng.integers(min_off, n - min_off)))
    return out


def risk_matched(SIG: np.ndarray, rm: np.ndarray, mask: np.ndarray, rows: np.ndarray,
                 groups: np.ndarray | None = None) -> np.ndarray:
    """Risk-matched random-flatten world (PREMISE FIX): the shifted mask rm's cells are scaled by (1 - rho_k) instead of set to
    0, rho_k = sum of |SIGNAL| over the market's real dead-zone cells / sum over its shifted cells (per group; capped at 1), so
    the world touches the same share of cells with the same run structure AND removes the same forecast mass (the target is
    linear in SIGNAL, so the same gross risk up to sigma), at timings unrelated to forecast weakness."""
    A = np.abs(np.where(np.isfinite(SIG), SIG, 0.0))
    scale = np.ones_like(A)
    gs = [rows] if groups is None else [rows & (groups == g) for g in np.unique(groups[rows])]
    for r in gs:
        num = np.where(mask & r[:, None], A, 0.0).sum(axis=0)
        den = np.where(rm & r[:, None], A, 0.0).sum(axis=0)
        rho = np.where(den > 0, np.minimum(num / np.where(den > 0, den, 1.0), 1.0), 0.0)
        scale = np.where(rm & r[:, None], 1.0 - rho[None, :], scale)
    return SIG * scale


def weekly(net: pd.Series) -> pd.Series:
    x = net.dropna()
    return (1.0 + x).groupby(pd.DatetimeIndex(x.index).to_period("W-FRI")).prod() - 1.0


def window(s: pd.Series, a, b) -> pd.Series:
    return s[(s.index >= pd.Timestamp(a)) & (s.index <= pd.Timestamp(b))]


def pair_weeks(x: pd.Series, y: pd.Series, a, b) -> tuple[np.ndarray, np.ndarray]:
    j = pd.concat({"x": weekly(window(x, a, b)), "y": weekly(window(y, a, b))}, axis=1).dropna()
    return j["x"].to_numpy(), j["y"].to_numpy()


def d_sr(x: pd.Series, y: pd.Series, a, b) -> float:
    """Weekly (W-FRI, compounded) net Sharpe of x minus y on the window's common weeks."""
    u, v = pair_weeks(x, y, a, b)
    return sharpe_w(u) - sharpe_w(v)


def _sr_rows(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, X.mean(axis=1) / sd * math.sqrt(52.0), np.nan)


def pair_boot_dsr(u: np.ndarray, v: np.ndarray, B: int, rng, block: float = PAIR_BLOCK_W) -> np.ndarray:
    """Centred paired stationary bootstrap of the weekly Sharpe difference."""
    d0 = sharpe_w(u) - sharpe_w(v)
    ix = sb_index(len(u), B, block, rng)
    return _sr_rows(u[ix]) - _sr_rows(v[ix]) - d0


def traded_risk(N: np.ndarray, sigma: np.ndarray, rows: np.ndarray, sel: np.ndarray | None = None) -> float:
    """Sum over the window's rows of |N_t - N_{t-1}| x sigma_t (the contract's currency vol): positions only, no P&L."""
    dN = np.abs(np.diff(N, axis=0, prepend=0.0))
    sg = np.where(np.isfinite(sigma), sigma, 0.0)
    x = dN * sg
    m = rows[:, None] if sel is None else (rows[:, None] & sel)
    return float(np.where(m, x, 0.0).sum())


def gross_risk(N: np.ndarray, sigma: np.ndarray, rows: np.ndarray) -> float:
    sg = np.where(np.isfinite(sigma), sigma, 0.0)
    return float(np.where(rows[:, None], np.abs(N) * sg, 0.0).sum())


FWD_Q_LO, FWD_Q_HI = 0.025, 0.975              # PREMISE FIX (disclosed): q975 support line (q95 held-out false support 7.2 % / 5.6 %)


def overlay_window(pre, M, SIG, a, b, n_rf: int, n_boot: int, rng, groups: np.ndarray | None = None) -> dict:
    """The registered overlay read on sessions a .. b: D = weekly SR(dead zone) - SR(V11). Registered lines (PREMISE FIX) =
    widest q025 / q975 over risk-matched random-flatten worlds (common.risk_matched on each world's shifted mask; raw; n_rf
    engine runs) and the paired week bootstrap (centred); supports iff D > hi, contradicts iff D < lo. The ideation's plain
    random-flatten worlds (the same shifted masks set to 0; raw; n_rf runs) are reported as an arm with their own q025 / q975
    lines (they remove about five times the dead zone's gross risk, so they answer 'beats zeroing the same share at random').
    Turnover (traded risk per unit of mean gross risk) and the traded / gross risk ratios reported (positions only)."""
    rows = np.asarray((pre.dates >= pd.Timestamp(a)) & (pre.dates <= pd.Timestamp(b)))
    mask = dz_mask(SIG, rows)
    s0 = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    s1 = F.simulate(pre, M, SIGNAL=flatten(SIG, mask), keep_inst=True)
    v11, dz = s0["net"], s1["net"]
    D = d_sr(dz, v11, a, b)
    u, v = pair_weeks(dz, v11, a, b)
    rf, rmv = [], []
    for _ in range(n_rf):
        rm = rand_mask(mask, SIG, rows, rng, groups=groups)
        rmv.append(d_sr(F.simulate(pre, M, SIGNAL=risk_matched(SIG, rm, mask, rows, groups=groups))["net"], v11, a, b))
        rf.append(d_sr(F.simulate(pre, M, SIGNAL=flatten(SIG, rm))["net"], v11, a, b))
    bt = pair_boot_dsr(u, v, n_boot, rng)
    lo_m, hi_m = q(rmv, FWD_Q_LO), q(rmv, FWD_Q_HI)
    lo_b, hi_b = q(bt, FWD_Q_LO), q(bt, FWD_Q_HI)
    lo, hi = min(lo_m, lo_b), max(hi_m, hi_b)
    lo_r, hi_r = q(rf, FWD_Q_LO), q(rf, FWD_Q_HI)
    fin = np.isfinite(SIG) & rows[:, None]
    tr0, tr1 = traded_risk(s0["N"], pre.sigma, rows), traded_risk(s1["N"], pre.sigma, rows)
    g0, g1 = gross_risk(s0["N"], pre.sigma, rows), gross_risk(s1["N"], pre.sigma, rows)
    nd = max(int(rows.sum()), 1)
    dd = pd.concat({"x": window(dz, a, b), "y": window(v11, a, b)}, axis=1).dropna()
    rf_lo, rf_hi = min(lo_r, lo_b), max(hi_r, hi_b)
    out = {"window": [str(pd.Timestamp(a).date()), str(pd.Timestamp(b).date())], "sessions": int(rows.sum()), "weeks": int(len(u)),
           "D": D, "sr_dz": sharpe_w(u), "sr_v11": sharpe_w(v), "dSR_daily": sharpe_d(dd["x"]) - sharpe_d(dd["y"]),
           "lo": lo, "hi": hi, "riskmatched": {"q025": lo_m, "q50": q(rmv, 0.5), "q975": hi_m, "n": len(rmv)},
           "boot": {"q025": lo_b, "q975": hi_b, "n": len(bt)},
           "p_hi": max(float(np.mean(np.asarray(rmv) >= D)), float(np.mean(bt >= D))),
           "arm_plain_randflat": {"q025": lo_r, "q50": q(rf, 0.5), "q975": hi_r, "n": len(rf), "lo": rf_lo, "hi": rf_hi,
                                  "verdict": "supports" if D > rf_hi else ("contradicts" if D < rf_lo else "inconclusive")},
           "flat_share_live": float(mask.sum() / max(fin.sum(), 1)),
           "turnover_v11": tr0 / (g0 / nd) if g0 > 0 else float("nan"), "turnover_dz": tr1 / (g1 / nd) if g1 > 0 else float("nan"),
           "traded_risk_ratio": tr1 / tr0 if tr0 > 0 else float("nan"), "gross_risk_ratio": g1 / g0 if g0 > 0 else float("nan"),
           "verdict": "supports" if D > hi else ("contradicts" if D < lo else "inconclusive")}
    return out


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
