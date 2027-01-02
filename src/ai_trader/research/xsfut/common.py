"""XSFUT common layer (IDEATION-26 2027-01-02e, programme 3; spec research/ideation/2027-01-02e_candidates.md section 6 items 4,
11 and 14, section 7 row 5 (D-XSFUT-P), section 1 PS-1(d) / RB-1 rows).

Questions (V11's frozen engine inputs: v11hrp.common.setup = fastv11.precompute on U47, the official 46 in every year):
  * MEC-FUT-XS121-CLS: the within-class cross-sectional 12-1 term. Target = V11SIG's weekly panel z (v11sig/panel.npz, sha16
    bbba91f754cd5876: next week's open-to-close move in the engine's ex-ante price-point vol, live markets = finite SIGNAL in the
    engine's universe at the week end), clipped +-ZCAP. Regressor = the within-class rank of the 12-1 cumulative z, scaled to
    [-0.5, 0.5]; week x class fixed effects (both sides demeaned within each (week, class) cell over the used rows).
  * DIR-FUT-XSSLV: a weekly within-class 12-1 sleeve (long the top third, short the bottom third of each class by the same 12-1
    level, equal risk per leg, classes at equal risk, trailing vol target, the engine's per-side cost fraction and roll costs).
  * OVL-V11-XSTILT: V11 with the forecast blend's XS weight 0.75 (vs 0.50), re-normalised by the engine's own normaliser.

Constructions (fixed in the premise, before any outcome):
  * weeks: the engine grid's W-FRI week ends (identical in FUTHZ's weekly panel and V11SIG's panel; premise check);
  * 12-1 level at week w: L121[w] = sum of FUTHZ's realised weekly z (futhz.common.weekly_panel: close-to-close weekly log return /
    (the engine's daily vol at the previous week end x sqrt 5), clipped +-10) over weeks w-51 .. w-4 (48 weeks), valid with >= 39
    finite weeks, divided by sqrt(count). Everything in it is known at the week-w close;
  * ranks: average ranks of L121 over the week's ranked set (live: finite SIGNAL and finite L121) inside each class, scaled
    (r - 1) / (n - 1) - 0.5; classes with fewer than MIN_CLASS ranked markets that week are dropped (Crypto has 2 and is always
    dropped; disclosed);
  * cells by forecast week d and target week end e (v11sig.common.week_cells): PRE 2005-09 (decisive), IS 2010-26H1 (P1 2010-18,
    P2 2019-22, P3 2023-26H1), HO 2026-07 .. 2026-12-22; PRE_X08 = PRE without weeks whose d or e falls in 2008 (the 2008 arm).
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
OUT = ROOT / "data" / "research" / "xsfut"
CAP = OUT / "append"
SCR = Path(os.environ.get("XSFUT_SCRATCH") or (Path(tempfile.gettempdir()) / "xsfut_scratch"))
VERSION = "xsfut.v1"
PROGRAMME = "XSFUT"
SEED = 20270110
SQ = math.sqrt(252.0)
IS0 = pd.Timestamp("2010-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PRE0, PRE1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")
PERIODS = {"P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
XCELLS = ("PRE", "PRE_X08", "IS", "P1", "P2", "P3", "HO")
LOOK, SKIP = 52, 4
COVER = 0.8
MIN_CLASS = 3
ZCAP = 10.0
BLOCK_W = 13.0
MIN_SHIFT_W = 52
N_BOOT = 2000
HAIRCUT = 0.5                                  # DCHK22
TAU = 0.20
LEV_CAP = 4.0
XS_TILT = 0.75
RW_DELTA = 0.25                                # random-reweight worlds: w_k = 0.5 +- 0.25 per market
SLEEVE_IS0 = pd.Timestamp("2005-01-01")
SCELLS = ("ISS", "E05", "P1", "P2", "P3", "HO", "ISS_X08")
SPER = ("E05", "P1", "P2", "P3")
RB1_IS_SHARPE = 0.566309                       # V11U OFFICIAL 2005-01-04 .. 2026-06-30 (MACRODEC premise 375138c)
RB1_V11_2010 = 0.379
RB1_V11_VOL = 0.1255
RB1_SHA16 = "1392e4c88ee00ff1"
RB1_PANEL_SHA16 = "bbba91f754cd5876"           # v11sig/panel.npz sha256[:16]
FAM = "V11U"                                   # registry label (ledger: TREND)
FAM_D = "DESKAUD"                              # descriptive ids (no trial count)
PRIOR = {"MEC-FUT-XS121-CLS": 0.200, "DIR-FUT-XSSLV": 0.030, "OVL-V11-XSTILT": 0.030}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}

q = FH.q
sharpe_d = FH.sharpe_d
sharpe_w = FH.sharpe_w
sb_index = FH.sb_index
counts_from_index = FH.counts_from_index
holm = FH.holm
lines_from = FH.lines_from
tail_p = FH.tail_p


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/xsfut" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/xsfut/ or the scratch dir)")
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


# ============================================================================ engine and panel
def base():
    return FH.base()


def cum_level(Z: np.ndarray, L: int, skip: int, cover: float = COVER) -> np.ndarray:
    """Sum of Z over weeks w-L+1 .. w-skip (finite weeks), / sqrt(count); valid with >= ceil(cover (L - skip)) finite weeks."""
    fin = np.isfinite(Z)
    cz = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(np.where(fin, Z, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(fin, axis=0)])
    W = Z.shape[0]
    S = np.full(Z.shape, np.nan)
    N = np.zeros(Z.shape)
    w = np.arange(W)
    ok = w - L + 1 >= 0
    a = np.clip(w - L + 1, 0, None)
    b = w - skip + 1                              # exclusive end in cz coordinates
    S[ok] = cz[b[ok]] - cz[a[ok]]
    N[ok] = cn[b[ok]] - cn[a[ok]]
    need = max(1, math.ceil(cover * (L - skip)))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(N >= need, S / np.sqrt(np.maximum(N, 1)), np.nan)
    return out


def week_cells(d: pd.DatetimeIndex, e: pd.DatetimeIndex, end: pd.Timestamp | None = None) -> dict:
    from ai_trader.research.v11sig import common as VS

    c = VS.week_cells(d, e, end)
    yr_d = np.asarray(d.year)
    yr_e = np.asarray(pd.DatetimeIndex(e).year)
    c["PRE_X08"] = c["PRE"] & (yr_d != 2008) & (yr_e != 2008)
    return c


def panel(pre: F.Pre, V: dict | None = None) -> dict:
    """The XSFUT weekly panel: V11SIG's frozen panel (S, Z, Z4, d, e, names, cls) + FUTHZ's weekly panel on the same 47 columns
    (realised z, returns, vols, cost fractions, roll flags) + the 12-1 and 52-week levels."""
    from ai_trader.research.v11sig import common as VS

    V = V or VS.load_panel()
    names = list(V["names"])
    P = FH.weekly_panel(pre, names=names)
    if not (len(P["dates"]) == len(V["d"]) and (pd.DatetimeIndex(P["dates"]) == V["d"]).all()):
        raise RuntimeError("XSFUT: FUTHZ and V11SIG week grids differ")
    Y = V["Z"].copy()
    Y4 = V["Z4"].copy()
    n_clip = int((np.abs(Y[np.isfinite(Y)]) > ZCAP).sum())
    Y = np.clip(Y, -ZCAP, ZCAP)
    Y4 = np.clip(Y4, -ZCAP, ZCAP)
    L121 = cum_level(P["Z"], LOOK, SKIP)
    L52 = cum_level(P["Z"], LOOK, 0)
    out = dict(P)
    out.update({"d": V["d"], "e": V["e"], "e4": V["e4"], "S": V["S"], "Y": Y, "Y4": Y4, "XSN": V.get("XSN"), "names": names,
                "cls": np.asarray(V["cls"]).astype(str), "L121": L121, "L52": L52, "n_clip_y": n_clip})
    out["live"] = np.isfinite(V["S"])
    out["cells"] = week_cells(V["d"], V["e"])
    return out


def ranks(Lv: np.ndarray, live: np.ndarray, grp: np.ndarray, min_n: int = MIN_CLASS) -> np.ndarray:
    """Scaled average ranks (r - 1) / (n - 1) - 0.5 of Lv over live & finite entries within each group label (per row);
    groups with fewer than min_n ranked entries in a row are NaN."""
    X = np.full(Lv.shape, np.nan)
    A = np.where(live & np.isfinite(Lv), Lv, np.nan)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        sub = A[:, cols]
        r = pd.DataFrame(sub).rank(axis=1, method="average").to_numpy()
        n = np.isfinite(sub).sum(1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = (r - 1.0) / (n[:, None] - 1.0) - 0.5
        x = np.where((n[:, None] >= min_n) & np.isfinite(sub), x, np.nan)
        X[:, cols] = x
    return X


def class_demeaned_level(Lv: np.ndarray, live: np.ndarray, grp: np.ndarray, min_n: int = MIN_CLASS) -> np.ndarray:
    """Level arm: Lv within (week, class) demeaned (same ranked set as ranks())."""
    X = np.full(Lv.shape, np.nan)
    A = np.where(live & np.isfinite(Lv), Lv, np.nan)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        sub = A[:, cols]
        n = np.isfinite(sub).sum(1)
        s = np.where(np.isfinite(sub), sub, 0.0).sum(1)
        m = s / np.maximum(n, 1)
        x = sub - m[:, None]
        X[:, cols] = np.where(n[:, None] >= min_n, x, np.nan)
    return X


# ============================================================================ (week x group) fixed-effects regression
def fe_weekly(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, grp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-week numerator / denominator of the within-(week, group) OLS slope, summed over groups: (W,), (W,)."""
    W = X.shape[0]
    num = np.zeros(W)
    den = np.zeros(W)
    m_all = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        m = m_all[:, cols]
        x = np.where(m, X[:, cols], 0.0)
        y = np.where(m, Y[:, cols], 0.0)
        n = m.sum(1).astype(float)
        sx, sy = x.sum(1), y.sum(1)
        sxx, sxy = (x * x).sum(1), (x * y).sum(1)
        ok = n > 1
        with np.errstate(invalid="ignore", divide="ignore"):
            num += np.where(ok, sxy - sx * sy / np.where(ok, n, 1.0), 0.0)
            den += np.where(ok, sxx - sx * sx / np.where(ok, n, 1.0), 0.0)
    return num, den


def fe_b(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, grp: np.ndarray) -> float:
    num, den = fe_weekly(X, Y, rows, grp)
    d = den.sum()
    return float(num.sum() / d) if d > 0 else float("nan")


def week_boot(X, Y, rows, grp, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    """Stationary bootstrap of the cell's weeks (whole cross-sections move together); b* - b (centred)."""
    ix = np.flatnonzero(rows)
    if len(ix) < 10:
        return np.full(B, np.nan)
    num, den = fe_weekly(X, Y, rows, grp)
    b0 = num.sum() / den.sum()
    idx = sb_index(len(ix), B, block, rng)
    G = counts_from_index(idx, len(ix))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (G @ num[ix]) / (G @ den[ix]) - b0


def market_boot(X, Y, rows, grp, B: int, rng) -> np.ndarray:
    """Market-block bootstrap stratified by group: each group's markets (those with used rows in the cell) resampled with
    replacement, each with all its weeks; the within-(week, group) slope recomputed with the copy counts as weights; b* - b."""
    m_all = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
    b0 = fe_b(X, Y, rows, grp)
    NUM = np.zeros(B)
    DEN = np.zeros(B)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        used = cols[m_all[:, cols].any(0)]
        if len(used) < 2:
            continue
        m = m_all[:, used].astype(float)
        x = np.where(m > 0, X[:, used], 0.0)
        y = np.where(m > 0, Y[:, used], 0.0)
        D = rng.multinomial(len(used), np.full(len(used), 1.0 / len(used)), size=B).T.astype(float)   # (k, B)
        n = m @ D
        sx, sy = x @ D, y @ D
        sxx, sxy = (x * x) @ D, (x * y) @ D
        ok = n > 1.0 + 1e-12
        with np.errstate(invalid="ignore", divide="ignore"):
            NUM += np.where(ok, sxy - sx * sy / np.where(ok, n, 1.0), 0.0).sum(0)
            DEN += np.where(ok, sxx - sx * sx / np.where(ok, n, 1.0), 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return NUM / DEN - b0


def fe_diag(X, Y, rows, grp, lag: int = 13) -> dict:
    """Diagnostics only (never a rule): iid OLS t, market-clustered t, Driscoll-Kraay t (week sums, Newey-West lag 13)."""
    m_all = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
    xt = np.zeros(X.shape)
    yt = np.zeros(X.shape)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        m = m_all[:, cols]
        n = m.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            xb = np.where(n > 0, np.where(m, X[:, cols], 0).sum(1) / np.maximum(n, 1), 0)
            yb = np.where(n > 0, np.where(m, Y[:, cols], 0).sum(1) / np.maximum(n, 1), 0)
        xt[:, cols] = np.where(m, X[:, cols] - xb[:, None], 0.0)
        yt[:, cols] = np.where(m, Y[:, cols] - yb[:, None], 0.0)
    sxx = (xt * xt).sum()
    if sxx <= 0:
        return {"b": float("nan"), "t_ols": float("nan"), "t_mkt": float("nan"), "t_dk": float("nan"), "n_obs": 0}
    b = (xt * yt).sum() / sxx
    e = np.where(m_all, yt - b * xt, 0.0)
    N = int(m_all.sum())
    s2 = (e * e).sum() / max(N - 1, 1)
    t_ols = b / math.sqrt(s2 / sxx)
    h_i = (xt * e).sum(0)
    t_mkt = b / math.sqrt((h_i @ h_i) / sxx ** 2)
    hw = (xt * e).sum(1)[rows]
    s = hw @ hw
    for j in range(1, min(lag, len(hw) - 1) + 1):
        s += 2 * (1 - j / (lag + 1)) * (hw[j:] @ hw[:-j])
    t_dk = b / math.sqrt(max(s, 1e-300) / sxx ** 2)
    return {"b": float(b), "t_ols": float(t_ols), "t_mkt": float(t_mkt), "t_dk": float(t_dk), "n_obs": N}


# ============================================================================ null worlds for the XS term
def shifted_ranks(Lv, live, grp, s: int) -> np.ndarray:
    """Own-series shift: the level panel circularly shifted by a common s weeks, re-ranked on week w's real live set."""
    return ranks(np.roll(Lv, int(s), axis=0), live, grp)


def block_signs(W: int, B: int, rng, block: int = int(BLOCK_W)) -> np.ndarray:
    nb = W // block + 1
    g = rng.choice([-1.0, 1.0], size=(B, nb))
    return np.repeat(g, block, axis=1)[:, :W]


def perm_within(X: np.ndarray, grp: np.ndarray, rng) -> np.ndarray:
    """Within-(week, class) rank permutation: the finite values of each (row, group) shuffled among themselves."""
    out = np.full(X.shape, np.nan)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        sub = X[:, cols]
        fin = np.isfinite(sub)
        keys = np.where(fin, rng.random(sub.shape), np.inf)
        src = np.argsort(keys, axis=1)                          # finite positions in random order first
        dst = np.argsort(np.where(fin, 0, 1), axis=1, kind="stable")   # finite positions in column order first
        vals = np.take_along_axis(sub, src, axis=1)
        res = np.full(sub.shape, np.nan)
        np.put_along_axis(res, dst, vals, axis=1)
        out[:, cols] = np.where(fin, res, np.nan)
    return out


def live_start(Y: np.ndarray) -> int:
    """First week with any finite target (the engine's universe starts in 2005; V11SIG's targets are NaN before)."""
    return int(np.argmax(np.isfinite(Y).any(1)))


def planted_Y(X: np.ndarray, Y: np.ndarray, s: int, beta: float) -> np.ndarray:
    """y* = beta x + the real target panel circularly shifted by s weeks WITHIN the live span (weeks >= live_start; real
    cross-section and vol clustering, no alignment). PREMISE FIX (disclosed): the first version rolled over the whole 2000-26
    grid, so a shift could bring the all-NaN 2000-04 stretch into a cell and leave it a handful of rows; that fattened the planted
    family's tails (2005-09 centred q95 +0.130 vs about +0.06 for the other families)."""
    i0 = live_start(Y)
    Yn = np.full(Y.shape, np.nan)
    Yn[i0:] = np.roll(Y[i0:], int(s), axis=0)
    return np.where(np.isfinite(X) & np.isfinite(Yn), beta * np.nan_to_num(X) + Yn, np.nan)


def xs_rule(b_pre: float, b_is: float, L_pre: tuple, L_is: tuple) -> str:
    """The registered MEC-FUT-XS121-CLS rule: supports iff b_PRE > hi_PRE and b_IS > hi_IS; contradicts iff b_PRE < lo_PRE and
    b_IS < 0; inconclusive otherwise."""
    if b_pre > L_pre[1] and b_is > L_is[1]:
        return "supports"
    if b_pre < L_pre[0] and b_is < 0:
        return "contradicts"
    return "inconclusive"


# ============================================================================ the XS sleeve
def sleeve_weights(Lv: np.ndarray, live: np.ndarray, grp: np.ndarray, ann: np.ndarray, min_n: int = MIN_CLASS) -> np.ndarray:
    """Signed risk weights (W, K): per class with n >= min_n ranked markets (live, finite level and ann vol), long the top
    floor(n/3) and short the bottom floor(n/3) by level (ties by column order), each leg market +-1 / (2 floor(n/3)); classes at
    equal risk (divided by the number of active classes that week)."""
    W, K = Lv.shape
    ok = live & np.isfinite(Lv) & np.isfinite(ann) & (ann > 0)
    Wt = np.zeros((W, K))
    ncls = np.zeros(W)
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        sub = np.where(ok[:, cols], Lv[:, cols], np.nan)
        r = pd.DataFrame(sub).rank(axis=1, method="first").to_numpy()
        n = np.isfinite(sub).sum(1)
        leg = n // 3
        act = n >= min_n
        with np.errstate(invalid="ignore", divide="ignore"):
            lw = np.where(act, 1.0 / (2.0 * np.maximum(leg, 1)), 0.0)
        long_ = np.isfinite(r) & (r > (n - leg)[:, None])
        short = np.isfinite(r) & (r <= leg[:, None])
        Wt[:, cols] = np.where(act[:, None], long_ * lw[:, None] - short * lw[:, None], 0.0)
        ncls += act
    with np.errstate(invalid="ignore", divide="ignore"):
        Wt = np.where(ncls[:, None] > 0, Wt / np.maximum(ncls, 1)[:, None], 0.0)
    return Wt


def xs_book(P: dict, Wt: np.ndarray, cost_mult: float = 1.0, every: int = 1, warm: int = 26, look: int = 52) -> dict:
    """futhz.common.wkrev_book's mechanics with a signed risk-weight matrix: notional for week w+1 = Wt[w] x TAU / annual vol
    (the engine's daily vol at the week end x 16), scaled by a trailing realised-vol scalar of the unscaled book (past `look`
    weeks, min `warm`, cap LEV_CAP; 1 before); gross = notional x simple weekly return; cost = |change in notional| x the
    engine's per-side cost fraction (+ both legs in a roll week). every > 1: weights refreshed every `every` weeks (held between)."""
    R, SD = P["R"], P["SD"]
    W, K = R.shape
    if every > 1:
        keep = np.arange(W) // every * every
        Wt = Wt[keep]
    ann = SD * 16.0
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where((Wt != 0) & np.isfinite(ann) & (ann > 0), Wt * TAU / ann, 0.0)
    Rs = np.where(np.isfinite(R), np.expm1(R), 0.0)
    gross_u = np.zeros(W)
    gross_u[1:] = (v[:-1] * Rs[1:]).sum(1)
    k = np.ones(W)
    for w in range(1, W):
        past = gross_u[max(1, w - look):w]
        past = past[past != 0]
        if len(past) >= warm:
            sd = past.std(ddof=1) * math.sqrt(52.0)
            k[w] = min(LEV_CAP, TAU / sd) if sd > 0 else 1.0
    pos = v * k[:, None]
    gross = np.zeros(W)
    gross[1:] = (pos[:-1] * Rs[1:]).sum(1)
    cf = np.where(np.isfinite(P["cfrac"]), P["cfrac"], 0.0) * cost_mult
    prevpos = np.vstack([np.zeros((1, K)), pos[:-1]])
    traded = np.abs(pos - prevpos)
    cost_dec = (traded * cf).sum(1)
    rollc = np.zeros(W)
    rollc[1:] = (2.0 * np.abs(pos[:-1]) * cf[1:] * P["roll"][1:]).sum(1)
    cost = np.zeros(W)
    cost[1:] = cost_dec[:-1] + rollc[1:]
    net = gross - cost
    n = (Wt != 0).sum(1)
    first = int(np.argmax(n > 0)) + 1 if (n > 0).any() else W
    net[:first] = np.nan
    gross[:first] = np.nan
    idx = pd.DatetimeIndex(P["dates"])
    return {"net": pd.Series(net, index=idx), "gross": pd.Series(gross, index=idx),
            "cost": pd.Series(np.where(np.isnan(net), np.nan, cost), index=idx),
            "turnover": pd.Series(traded.sum(1), index=idx), "k": k, "n": n}


def s_cell(idx: pd.DatetimeIndex, c: str) -> np.ndarray:
    d = pd.DatetimeIndex(idx)
    if c == "ISS":
        return np.asarray((d >= SLEEVE_IS0) & (d <= IS1))
    if c == "ISS_X08":
        return np.asarray((d >= SLEEVE_IS0) & (d <= IS1) & (d.year != 2008))
    if c == "E05":
        return np.asarray((d >= PRE0) & (d <= PRE1))
    if c == "HO":
        return np.asarray(d >= CUT)
    a, b = PERIODS[c]
    return np.asarray((d >= a) & (d <= b))


def sleeve_sharpes(net: pd.Series, cells=SCELLS) -> dict:
    x = net.dropna()
    return {c: sharpe_w(x[s_cell(x.index, c)].to_numpy()) for c in cells}


def block_perm_level(Lv: np.ndarray, grp: np.ndarray, rng, block: int = 52) -> np.ndarray:
    """Turnover-matched label permutation: within each class the market labels of the level panel permuted, the permutation held
    for `block`-week blocks (keeps the signal's persistence and the class's cross-section; destroys the market alignment)."""
    W, K = Lv.shape
    out = np.full(Lv.shape, np.nan)
    for a in range(0, W, block):
        sl = slice(a, min(W, a + block))
        for g in np.unique(grp):
            cols = np.flatnonzero(grp == g)
            out[sl, cols] = Lv[sl][:, cols[rng.permutation(len(cols))]]
    return out


def sleeve_rule(S: dict, L: dict) -> str:
    """The registered DIR-FUT-XSSLV rule: supports iff S_ISS > 0 and S_ISS > hi_ISS and S_p >= lo_p for E05, P1, P2, P3;
    contradicts iff S_ISS < lo_ISS; inconclusive otherwise."""
    if S["ISS"] > 0 and S["ISS"] > L["ISS"][1] and all(S[p] >= L[p][0] for p in SPER):
        return "supports"
    if S["ISS"] < L["ISS"][0]:
        return "contradicts"
    return "inconclusive"


def boot_sharpe_centred(x: np.ndarray, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    return FH.boot_sharpe_centred(x, B, rng, block)


# ============================================================================ the tilt
def signals_w(pre: F.Pre, C: np.ndarray, w_xs) -> np.ndarray:
    """fastv11.signals with the TS / XS blend (1 - w) tsn + w xsn (w scalar or per-market (K,)); everything else verbatim."""
    E = F.E
    M = pre.M
    fin = np.isfinite(M)
    w = np.where(fin, C, 0).astype(np.float64)
    n = w.sum(axis=1)
    Mz = np.where(fin, M, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (w * Mz).sum(axis=1) / n
        var = (w * (Mz - mean[:, None]) ** 2).sum(axis=1) / (n - 1)
    std = np.sqrt(var)
    good = (n >= max(E.XS_MIN_INSTS, 2)) & np.isfinite(std) & (std != 0)
    Z = np.full(M.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        Zg = (M - mean[:, None]) / std[:, None]
    Z[good] = Zg[good]
    T, K = M.shape
    wv = np.broadcast_to(np.asarray(w_xs, float), (K,))
    S = np.full((T, K), np.nan)
    for k in range(K):
        r = pre.rows[k]
        xs = Z[r, k]
        xsn = E.normalise_signal(xs, cap=None)
        trend = np.clip((1.0 - wv[k]) * pre.tsn[k] + wv[k] * xsn, -E.SIGNAL_CAP, E.SIGNAL_CAP)
        master = E.normalise_signal(trend)
        sm = E.ewm_alpha_noadjust_nan(master, 0.5)
        S[r, k] = np.clip(sm, -E.SIGNAL_CAP, E.SIGNAL_CAP)
    return S


def tilt_stream(pre, M, w_xs, cost_mult: float = 1.0) -> pd.Series:
    SIG = signals_w(pre, M, w_xs)
    if cost_mult == 1.0:
        return F.simulate(pre, M, SIGNAL=SIG)["net"]
    from ai_trader.research.v11hrp import common as H

    return H.simulate_w(pre, M, SIG, cost_mult=cost_mult)


def d_cells(t: pd.Series, v: pd.Series, cells=("IS", "P1", "P2", "P3", "HO")) -> dict:
    j = pd.concat({"t": t, "v": v}, axis=1).dropna()
    return {c: sharpe_d(j["t"][FH.in_cell(j.index, c)]) - sharpe_d(j["v"][FH.in_cell(j.index, c)]) for c in cells}


def pair_boot(t: pd.Series, v: pd.Series, cell: str, B: int, rng, block: float = 65.0) -> np.ndarray:
    """Centred stationary bootstrap of daily (tilt, V11) pairs (mean block 65 sessions = 13 weeks); D* - D."""
    j = pd.concat({"t": t, "v": v}, axis=1).dropna()
    a = j[FH.in_cell(j.index, cell)].to_numpy()
    D = sharpe_d(a[:, 0]) - sharpe_d(a[:, 1])
    idx = sb_index(len(a), B, block, rng)
    X = a[idx]                                        # (B, n, 2)
    m = X.mean(1)
    s = X.std(1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = m / s * SQ
    return sh[:, 0] - sh[:, 1] - D


# ============================================================================ bookkeeping (captured appends)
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
