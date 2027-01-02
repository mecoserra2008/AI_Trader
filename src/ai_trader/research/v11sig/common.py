"""V11SIG common layer (IDEATION-25 2027-01-02d, programme 4; spec research/ideation/2027-01-02d_candidates.md section 6 items 5
and 17, section 7 row 6).

Questions (on V11's frozen engine, v11u.fastv11 on the official 46 markets, V11U's OFFICIAL run):
  * MEC-V11-RESPCURVE: does the mean forecast-signed next-week vol-standardised return per unit of |SIGNAL| fall from the
    [5, 10) bin to the top bin [15, 20] (concave response; V11 sizes linearly up to the cap at 20)?
  * OSA-V11-RESPML: does a flexible model of next-week z (family chosen inside walk-forward training folds) beat V11's linear
    forecast (z = b x SIGNAL) out of sample?

Constructions fixed in the premise (before any outcome):
  * engine: v11hrp.common.setup (fastv11.precompute on U47, the official 46 in every year), fastv11.signals (SIGNAL, capped at
    +-20, normalised so that its trailing mean |SIGNAL| is 10), the engine's universe mask (v11hrp.common.universe);
  * weeks: W-FRI weeks of the engine's union grid; the forecast of week w is market k's SIGNAL at its last own bar on or before
    the week's last grid session t_w (in the engine's universe at t_w, last own bar at most 10 sessions old);
  * target: z_{k,w+1} = (adjusted close of k's last own bar in week w+1 - adjusted open of its first own bar in week w+1) /
    (daily_vol_abs_k at t_w x sqrt(own sessions in week w+1)): the engine's execution (a position set on the close of t_w fills
    at the next open; the old position carries the weekend gap) in units of the engine's own ex-ante price-point vol
    (daily_vol_abs = sigma / (mult x sqrt(256) x FX)); the adjusted open falls back to the previous adjusted close if missing;
    the grid's final (partial) week is never a target; z4 is the same over weeks w+1 .. w+4;
  * response per unit in bin b: r_b = sum_b sign(S) z / sum_b |S| over the bin's market-weeks; bins |S| in [0, 5), [5, 10),
    [10, 15), [15, 20]; D = r_[15,20] - r_[5,10) (negative = concave);
  * ML features at t_w: SIGNAL; the three EWMAC speed components (each pair's difference normalised as the engine normalises
    TS_trend, cap none, clipped +-20); the cross-sectional component (the engine's xsn); the market's class; its vol
    percentile (daily_vol_abs / raw close at t_w ranked within its own previous 260 weekly values, min 52, else 0.5).

Segments (by the forecast date t_w; the target week must end inside the segment): IS 2010-01-01 .. 2026-06-30 (P1 2010-18, P2
2019-22, P3 2023-26H1); HO 2026-07-01 .. 2026-12-22 (the frozen panel end). PRE 2005-09 (outside every cell; training only).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "v11sig"
CAP = OUT / "append"
SCR = Path(os.environ.get("V11SIG_SCRATCH") or (ROOT / "data" / "research" / "v11sig" / "_scratch"))
VERSION = "v11sig.v1"
PROGRAMME = "V11SIG"
SEED = 20270104
SQ = math.sqrt(252.0)
IS0 = pd.Timestamp("2010-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PRE0, PRE1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")
PERIODS = {"P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
EDGES = (0.0, 5.0, 10.0, 15.0, 20.0 + 1e-9)
BIN_NAMES = ("[0,5)", "[5,10)", "[10,15)", "[15,20]")
TOP, MID = 3, 1
STALE = 10                                     # sessions: max age of the last own bar at the week end
VP_WIN, VP_MIN = 260, 52
RB1_IS_SHARPE = 0.566                          # V11U OFFICIAL 2005-01-04 .. 2026-06-30
RB1_V11_2010 = 0.379                           # V11HRP: V11 net Sharpe IS 2010-26H1
RB1_V11_VOL = 0.126                            # V11HRP: V11 realised vol IS
RB1_SHA16 = "1392e4c88ee00ff1"                 # the official stream's sha256[:16]
RB1_VR5 = 0.966                                # V11VT: the official book's VR5 on 2010-26H1 (stored res.json)
BOOT_BLOCK_W = 13.0
N_BOOT = 2000
HAIRCUT = 0.5                                  # DCHK22
B0 = 0.004                                     # planted response per unit of SIGNAL (weekly z): 0.04 at |S| = 10
PURGE_W = 13
FAM_V11 = "V11U"                               # registry label (ledger: TREND)
FAM_AUD = "DESKAUD"                            # registry label (ledger: FORECAST)
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/v11sig" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/v11sig/ or the scratch dir)")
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


def sb_index(n: int, B: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap index (B, n), mean block `block`, circular."""
    p = 1.0 / block
    idx = np.empty((B, n), np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    fresh = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


# ============================================================================ engine and the weekly panel
def base():
    """(pre, M, SIG): V11HRP's setup (V11U's OFFICIAL engine inputs) and V11's signals."""
    from ai_trader.research.v11hrp import common as H

    pre, M = H.setup()
    return pre, M, F.signals(pre, M)


def week_end_rows(dates: pd.DatetimeIndex) -> np.ndarray:
    wk = dates.to_period("W-FRI").asi8
    st = np.r_[0, np.flatnonzero(np.diff(wk) != 0) + 1]
    return np.r_[st[1:] - 1, len(dates) - 1]


def _ffill_rows(T: int, rows: np.ndarray, vals: np.ndarray) -> np.ndarray:
    out = np.full(T, np.nan)
    out[rows] = vals
    s = pd.Series(out).ffill().to_numpy()
    return s


def speed_components(pre: F.Pre) -> list[np.ndarray]:
    """Per market (own rows): (n_rows, 3) normalised EWMAC components (engine.normalise_signal, cap None, clipped +-20)."""
    E = F.E
    out = []
    for k in range(len(pre.names)):
        p = pre.contc[pre.rows[k], k]
        cols = []
        for a, b in E.EWMAC_PAIRS:
            d = E.ewm_mean_noadjust(p, 2.0 / (a + 1)) - E.ewm_mean_noadjust(p, 2.0 / (b + 1))
            cols.append(np.clip(E.normalise_signal(d, cap=None), -E.SIGNAL_CAP, E.SIGNAL_CAP))
        out.append(np.column_stack(cols))
    return out


def xs_component(pre: F.Pre, M: np.ndarray) -> list[np.ndarray]:
    """Per market (own rows): the engine's normalised cross-sectional component xsn (fastv11.signals internals)."""
    E = F.E
    Mr = pre.M
    fin = np.isfinite(Mr)
    w = np.where(fin, M, 0).astype(np.float64)
    n = w.sum(axis=1)
    Mz = np.where(fin, Mr, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (w * Mz).sum(axis=1) / n
        var = (w * (Mz - mean[:, None]) ** 2).sum(axis=1) / (n - 1)
    std = np.sqrt(var)
    good = (n >= max(E.XS_MIN_INSTS, 2)) & np.isfinite(std) & (std != 0)
    Z = np.full(Mr.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        Zg = (Mr - mean[:, None]) / std[:, None]
    Z[good] = Zg[good]
    return [E.normalise_signal(Z[pre.rows[k], k], cap=None) for k in range(len(pre.names))]


def build_panel(pre: F.Pre, M: np.ndarray, SIG: np.ndarray, with_features: bool = True) -> dict:
    """The weekly (W, K) panel (module doc). Arrays: S, Z, Z4, N (own target sessions), GV (vol gate at t_w), and with
    features SP (W, K, 3), XSN, VP; plus week-end dates `d`, target-week end dates `e`, e4, names, cls."""
    from ai_trader.research.v11hrp import common as H

    T, K = SIG.shape
    rw = week_end_rows(pre.dates)
    W = len(rw)
    uni = H.universe(pre, M, SIG)
    ppy = pre.cfg.ppy
    S = np.full((W, K), np.nan)
    Z = np.full((W, K), np.nan)
    Z4 = np.full((W, K), np.nan)
    N = np.zeros((W, K), np.int32)
    GV = np.full((W, K), np.nan)
    PV = np.full((W, K), np.nan)
    SP = np.full((W, K, 3), np.nan) if with_features else None
    XSN = np.full((W, K), np.nan) if with_features else None
    sp = speed_components(pre) if with_features else None
    xs = xs_component(pre, M) if with_features else None
    # targets never end in the grid's final week (possibly partial)
    nxt = np.r_[rw[1:], -1]
    nxt4 = np.r_[rw[4:], np.full(4, -1)]
    last_full = W - 2                           # index of the last week that may be a target week
    for k in range(K):
        r = pre.rows[k]
        if len(r) < 10:
            continue
        sig_k = SIG[r, k]
        vol_k = pre.sigma[r, k] / (pre.mult[k] * math.sqrt(ppy) * pre.fx[r, k])
        pv_k = vol_k / pre.raw[r, k]
        gv_k = pre.gvol[r, k]
        cc = pre.contc[r, k]
        oo = pre.conto[r, k]
        oo = np.where(np.isfinite(oo), oo, np.r_[np.nan, cc[:-1]])
        j = np.searchsorted(r, rw, side="right") - 1         # own index of the last bar <= t_w
        okj = j >= 0
        jj = np.maximum(j, 0)
        age = rw - r[jj]
        v = okj & (age <= STALE) & uni[rw, k] & np.isfinite(sig_k[jj]) & np.isfinite(vol_k[jj]) & (vol_k[jj] > 0)
        S[v, k] = sig_k[jj][v]
        GV[v, k] = gv_k[jj][v]
        PV[v, k] = pv_k[jj][v]
        if with_features:
            SP[v, k, :] = sp[k][jj][v]
            XSN[v, k] = xs[k][jj][v]
        for nx, ZZ, h in ((nxt, Z, 1), (nxt4, Z4, 4)):
            ok_t = v & (nx >= 0) & (np.arange(W) + h <= last_full)
            fi = j + 1
            li = np.searchsorted(r, np.where(nx >= 0, nx, 0), side="right") - 1
            n = li - fi + 1
            g = ok_t & (n >= 1) & (fi < len(r))
            fi_, li_ = np.minimum(fi, len(r) - 1), np.clip(li, 0, len(r) - 1)
            num = cc[li_] - oo[fi_]
            with np.errstate(invalid="ignore", divide="ignore"):
                zz = num / (vol_k[jj] * np.sqrt(np.maximum(n, 1)))
            g = g & np.isfinite(zz)
            ZZ[g, k] = zz[g]
            if h == 1:
                N[g, k] = n[g]
    # vol percentile within the market's own previous 260 weekly values (min 52; else 0.5)
    VP = np.full((W, K), 0.5)
    for k in range(K):
        x = PV[:, k]
        for w in range(W):
            if not np.isfinite(x[w]):
                continue
            h = x[max(0, w - VP_WIN):w]
            h = h[np.isfinite(h)]
            if len(h) >= VP_MIN:
                VP[w, k] = float((h < x[w]).mean())
    d = pre.dates[rw]
    e = pd.DatetimeIndex([pre.dates[i] if i >= 0 else pd.NaT for i in nxt])
    e4 = pd.DatetimeIndex([pre.dates[i] if i >= 0 else pd.NaT for i in nxt4])
    out = {"S": S, "Z": Z, "Z4": Z4, "N": N, "GV": GV, "VP": VP, "d": d, "e": e, "e4": e4, "names": list(pre.names),
           "cls": np.asarray(pre.cls), "rw": rw}
    if with_features:
        out.update({"SP": SP, "XSN": XSN})
    return out


def save_panel(P: dict, name: str = "panel.npz") -> Path:
    p = guard(OUT / name)
    arrs = {k: v for k, v in P.items() if isinstance(v, np.ndarray)}
    arrs["d"] = P["d"].to_numpy().astype("datetime64[ns]")
    arrs["e"] = P["e"].to_numpy().astype("datetime64[ns]")
    arrs["e4"] = P["e4"].to_numpy().astype("datetime64[ns]")
    arrs["names"] = np.array(P["names"])
    np.savez_compressed(p, **arrs)
    return p


def load_panel(name: str = "panel.npz") -> dict:
    z = np.load(OUT / name, allow_pickle=False)
    P = {k: z[k] for k in z.files}
    for k in ("d", "e", "e4"):
        P[k] = pd.DatetimeIndex(P[k])
    P["names"] = [str(x) for x in P["names"]]
    return P


def week_cells(d: pd.DatetimeIndex, e: pd.DatetimeIndex, end: pd.Timestamp | None = None) -> dict[str, np.ndarray]:
    """(W,) masks per cell by forecast date d, with the target week ending inside the segment."""
    e_ok = np.asarray(~e.isna())
    end = end or pd.Timestamp("2100-01-01")
    out = {"IS": np.asarray(d >= IS0) & e_ok & np.asarray(e <= IS1),
           "HO": np.asarray(d >= CUT) & e_ok & np.asarray(e <= end),
           "PRE": np.asarray((d >= PRE0) & (d <= PRE1)) & e_ok & np.asarray(e < IS0)}
    for p, (a, b) in PERIODS.items():
        out[p] = np.asarray((d >= a) & (d <= b)) & out["IS"]
    return out


# ============================================================================ the response statistic
def resp_bins(S: np.ndarray, Z: np.ndarray, m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(r (4,), n (4,)): r_b = sum sign(S) z / sum |S| per |S| bin over finite (S, Z) in the week mask m (W,)."""
    A = np.abs(S)
    ok = np.isfinite(S) & np.isfinite(Z)
    if m is not None:
        ok &= m[:, None] if S.ndim == 2 else m
    sz = np.where(ok, np.sign(S) * Z, 0.0)
    r = np.full(4, np.nan)
    n = np.zeros(4, np.int64)
    for b in range(4):
        sel = ok & (A >= EDGES[b]) & (A < EDGES[b + 1])
        n[b] = int(sel.sum())
        den = A[sel].sum()
        if den > 0:
            r[b] = float(sz[sel].sum() / den)
    return r, n


def d_stat(S: np.ndarray, Z: np.ndarray, m: np.ndarray | None = None) -> float:
    r, _ = resp_bins(S, Z, m)
    return float(r[TOP] - r[MID])


def d_cells(S: np.ndarray, Z: np.ndarray, cells: dict, names=CELLS) -> dict[str, float]:
    return {c: d_stat(S, Z, cells[c]) for c in names}


# ============================================================================ null worlds
def valid_idx(S: np.ndarray, Z: np.ndarray) -> list[np.ndarray]:
    ok = np.isfinite(S) & np.isfinite(Z)
    return [np.flatnonzero(ok[:, k]) for k in range(S.shape[1])]


def shift_world(X: np.ndarray, vix: list[np.ndarray], rng, min_lag: int = 52, extra: list[np.ndarray] | None = None):
    """Each market's forecast (and any `extra` arrays of the same market, jointly) circularly shifted along its own valid weeks by
    a lag in [min_lag, n - min_lag]; markets with fewer than 3 x min_lag valid weeks keep their own series."""
    Xs = X.copy()
    ex = [a.copy() for a in (extra or [])]
    for k, v in enumerate(vix):
        n = len(v)
        if n < 3 * min_lag:
            continue
        L = int(rng.integers(min_lag, n - min_lag))
        Xs[v, k] = np.roll(X[v, k], L)
        for a0, a in zip(extra or [], ex):
            a[v, k] = np.roll(a0[v, k], L, axis=0)
    return (Xs, ex) if extra is not None else Xs


def shift_common(X: np.ndarray, rng, min_lag: int = 52, extra: list[np.ndarray] | None = None):
    """All markets' forecasts (and `extra` arrays) circularly shifted by the same lag along the calendar weeks (keeps the
    cross-market alignment of the forecasts and of the targets; pairs where either side is missing drop out)."""
    W = X.shape[0]
    L = int(rng.integers(min_lag, W - min_lag))
    Xs = np.roll(X, L, axis=0)
    if extra is None:
        return Xs
    return Xs, [np.roll(a, L, axis=0) for a in extra]


def shuffle_world(X: np.ndarray, vix: list[np.ndarray], rng) -> np.ndarray:
    Xs = X.copy()
    for k, v in enumerate(vix):
        Xs[v, k] = X[rng.permutation(v), k]
    return Xs


def sign_world(Z: np.ndarray, rng, block: int = 13) -> np.ndarray:
    """One random sign per 13-week block (random phase) for all markets jointly."""
    W = Z.shape[0]
    off = int(rng.integers(0, block))
    b = (np.arange(W) + off) // block
    eps = rng.choice([-1.0, 1.0], size=int(b.max()) + 1)
    return Z * eps[b][:, None]


def g_plant(S: np.ndarray, kind: str, b: float) -> np.ndarray:
    if kind == "linear":
        return b * S
    if kind == "tanh10":
        return b * 10.0 * np.tanh(S / 10.0)
    if kind == "cap10":
        return b * np.clip(S, -10.0, 10.0)
    if kind == "sign":
        return b * 10.0 * np.sign(S)
    raise ValueError(kind)


def boot_weeks(S, Z, m, B, rng, block=BOOT_BLOCK_W) -> np.ndarray:
    """Centred stationary week-block bootstrap of D within the cell's weeks (all markets jointly)."""
    w = np.flatnonzero(m)
    Sc, Zc = S[w], Z[w]
    d0 = d_stat(Sc, Zc)
    ix = sb_index(len(w), B, block, rng)
    return np.array([d_stat(Sc[i], Zc[i]) for i in ix]) - d0


def boot_markets(S, Z, m, B, rng) -> np.ndarray:
    """Centred market bootstrap of D (markets drawn with replacement, whole series)."""
    w = np.flatnonzero(m)
    Sc, Zc = S[w], Z[w]
    keep = np.flatnonzero(np.isfinite(Sc).any(axis=0))
    d0 = d_stat(Sc, Zc)
    out = np.empty(B)
    for i in range(B):
        c = keep[rng.integers(0, len(keep), len(keep))]
        out[i] = d_stat(Sc[:, c], Zc[:, c])
    return out - d0


def verdict_curve(D: dict, lines: dict) -> dict:
    """The registered MEC-V11-RESPCURVE rule from per-cell D and per-cell lines {cell: {lo, hi}}."""
    s_is = bool(D["IS"] < 0 and D["IS"] < lines["IS"]["lo"] and all(D[p] < 0 for p in PERIODS))
    c_is = bool(D["IS"] > lines["IS"]["hi"])
    out = {"llm_in_sample": "supports" if s_is else ("contradicts" if c_is else "inconclusive")}
    dh = D.get("HO", float("nan"))
    s_ho = bool(s_is and np.isfinite(dh) and dh < 0 and dh < lines["HO"]["lo"])
    c_ho = bool(np.isfinite(dh) and dh > lines["HO"]["hi"])
    out["clean_holdout"] = "supports" if s_ho else ("contradicts" if c_ho else "inconclusive")
    return out


# ============================================================================ curve-shape arms
def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted (natural) cubic spline basis (Harrell), k knots -> x plus k - 2 nonlinear columns."""
    k = len(knots)
    t = knots
    cols = [x]
    den = (t[-1] - t[0]) ** 2
    for j in range(k - 2):
        a = np.clip(x - t[j], 0, None) ** 3
        b = np.clip(x - t[-2], 0, None) ** 3 * (t[-1] - t[j]) / (t[-1] - t[-2])
        c = np.clip(x - t[-1], 0, None) ** 3 * (t[-2] - t[j]) / (t[-1] - t[-2])
        cols.append((a - b + c) / den)
    return np.column_stack(cols)


def shape_arms(S: np.ndarray, Z: np.ndarray, m: np.ndarray) -> dict:
    """Isotonic, natural spline (4 knots on |S|) and linear-plus-cap fits of the signed response on |S| (market-weeks of the
    cell). Per-unit fitted responses at |S| = 7.5 and 17.5 and their difference (the D analogue)."""
    from sklearn.isotonic import IsotonicRegression

    ok = np.isfinite(S) & np.isfinite(Z) & m[:, None]
    a = np.abs(S[ok])
    y = np.sign(S[ok]) * Z[ok]
    out = {}
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(a, y)
    f = iso.predict(np.array([7.5, 17.5]))
    out["isotonic"] = {"per_unit_7.5": float(f[0] / 7.5), "per_unit_17.5": float(f[1] / 17.5), "d": float(f[1] / 17.5 - f[0] / 7.5)}
    kn = np.quantile(a, [0.05, 0.35, 0.65, 0.95])
    X = np.column_stack([np.ones_like(a), rcs_basis(a, kn)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    xq = np.array([7.5, 17.5])
    fq = np.column_stack([np.ones(2), rcs_basis(xq, kn)]) @ beta
    out["spline4"] = {"knots": kn, "per_unit_7.5": float(fq[0] / 7.5), "per_unit_17.5": float(fq[1] / 17.5), "d": float(fq[1] / 17.5 - fq[0] / 7.5)}
    sse = {}
    for c in (5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0):
        xc = np.minimum(a, c)
        b = float(xc @ y / (xc @ xc))
        sse[c] = float(((y - b * xc) ** 2).sum())
    c_hat = min(sse, key=sse.get)
    out["linear_plus_cap"] = {"c_hat": c_hat, "sse_rel": {str(k): v - sse[20.0] for k, v in sse.items()}}
    Xq = np.column_stack([np.ones_like(a), a, a * a])
    bq, *_ = np.linalg.lstsq(Xq, y, rcond=None)
    out["quadratic"] = {"a": float(bq[0]), "b": float(bq[1]), "c": float(bq[2])}
    return out


# ============================================================================ OSA-V11-RESPML pipeline
ML_FEATS = ("S", "SP1", "SP2", "SP3", "XSN", "VP")


def long_rows(P: dict, S: np.ndarray | None = None, Z: np.ndarray | None = None, SP=None, XSN=None, VP=None) -> pd.DataFrame:
    """Long table of market-weeks with finite forecast, target and features (optionally overridden arrays, e.g. null worlds)."""
    S = P["S"] if S is None else S
    Z = P["Z"] if Z is None else Z
    SP = P["SP"] if SP is None else SP
    XSN = P["XSN"] if XSN is None else XSN
    VP = P["VP"] if VP is None else VP
    W, K = S.shape
    ok = np.isfinite(S) & np.isfinite(Z) & np.isfinite(XSN) & np.isfinite(SP).all(axis=2)
    w, k = np.nonzero(ok)
    cls_codes = pd.Categorical(P["cls"]).codes
    df = pd.DataFrame({"w": w, "k": k, "S": S[w, k], "SP1": SP[w, k, 0], "SP2": SP[w, k, 1], "SP3": SP[w, k, 2], "XSN": XSN[w, k],
                       "VP": VP[w, k], "cls": cls_codes[k], "y": Z[w, k]})
    df["d"] = P["d"][w]
    df["e"] = P["e"][w]
    return df


def _design(df: pd.DataFrame, n_cls: int) -> np.ndarray:
    X = np.column_stack([df["S"] / 10.0, df["SP1"] / 10.0, df["SP2"] / 10.0, df["SP3"] / 10.0, df["XSN"] / 10.0, df["VP"] - 0.5])
    oh = np.zeros((len(df), n_cls))
    oh[np.arange(len(df)), df["cls"].to_numpy()] = 1.0
    return np.column_stack([X, oh])


def fit_predict(fam: str, tr: pd.DataFrame, te: pd.DataFrame, n_cls: int, seed: int = 0) -> np.ndarray:
    y = tr["y"].to_numpy()
    if fam == "linear":
        s = tr["S"].to_numpy()
        b = float(s @ y / (s @ s))
        return b * te["S"].to_numpy()
    if fam == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(tr["S"].to_numpy(), y).predict(te["S"].to_numpy())
    if fam == "lgbm":
        import lightgbm as lgb

        cols = list(ML_FEATS) + ["cls"]
        mdl = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=500, subsample=1.0,
                                colsample_bytree=1.0, reg_lambda=1.0, monotone_constraints=[1, 0, 0, 0, 0, 0, 0], n_jobs=1,
                                random_state=seed, verbose=-1)
        mdl.fit(tr[cols], y, categorical_feature=["cls"])
        return mdl.predict(te[cols])
    if fam == "mlp":
        from sklearn.neural_network import MLPRegressor

        Xtr, Xte = _design(tr, n_cls), _design(te, n_cls)
        preds = []
        for s in range(5):
            m = MLPRegressor(hidden_layer_sizes=(8,), alpha=1e-3, solver="lbfgs", max_iter=200, random_state=seed * 10 + s)
            m.fit(Xtr, y)
            preds.append(m.predict(Xte))
        return np.mean(preds, axis=0)
    raise ValueError(fam)


FLEX = ("isotonic", "lgbm", "mlp")


def origins(df: pd.DataFrame) -> list[tuple[str, pd.Timestamp, np.ndarray]]:
    """(label, origin date, test-row mask): yearly origins 2010 .. 2026 on IS rows, one origin at CUT for HO rows."""
    out = []
    dd = df["d"]
    for y in range(2010, 2027):
        o = pd.Timestamp(f"{y}-01-01")
        out.append((str(y), o, (df["cell"] == "IS").to_numpy() & (dd.dt.year == y).to_numpy()))
    out.append(("HO", CUT, (df["cell"] == "HO").to_numpy()))
    return out


def tag_cells(df: pd.DataFrame, P: dict) -> pd.DataFrame:
    cells = week_cells(P["d"], P["e"])
    c = np.full(len(df), "", dtype=object)
    w = df["w"].to_numpy()
    c[cells["IS"][w]] = "IS"
    c[cells["HO"][w]] = "HO"
    df = df.copy()
    df["cell"] = c
    return df


def pipeline(df: pd.DataFrame, n_cls: int, seed: int = 0, keep_pred: bool = False, origs=None) -> dict:
    """Walk-forward (yearly origins, 13-week purge): train rows with target end < origin - 13 weeks; the flexible family chosen on
    the training window's last 3 years (inner-train targets end 13 weeks before it); refit on the whole training window; linear
    baseline z = b S. Returns per-origin choices and the pooled squared errors per cell."""
    purge = pd.Timedelta(weeks=PURGE_W)
    choice, rows = {}, []
    e = df["e"]
    for lab, o, tm in (origins(df) if origs is None else origs):
        if not tm.any():
            continue
        tr = df[(e < o - purge).to_numpy()]
        s = tr["d"].max() - pd.Timedelta(days=3 * 365)
        itr = tr[(tr["e"] < s - purge).to_numpy()]
        iva = tr[(tr["d"] >= s).to_numpy()]
        if len(itr) < 2000 or len(iva) < 500:
            choice[lab] = {"skipped": True, "n_train": int(len(tr))}
            continue
        mse = {f: float(np.mean((iva["y"].to_numpy() - fit_predict(f, itr, iva, n_cls, seed)) ** 2)) for f in FLEX}
        best = min(mse, key=mse.get)
        te = df[tm]
        pb = fit_predict(best, tr, te, n_cls, seed)
        pl = fit_predict("linear", tr, te, n_cls, seed)
        choice[lab] = {"best": best, "inner_mse": mse, "n_train": int(len(tr)), "n_test": int(len(te))}
        r = pd.DataFrame({"d": te["d"].to_numpy(), "cell": te["cell"].to_numpy(), "y": te["y"].to_numpy(), "pb": pb, "pl": pl,
                          "S": te["S"].to_numpy()})
        rows.append(r)
    R = pd.concat(rows, ignore_index=True)
    out = {"choice": choice, "dmse": dmse_cells(R)}
    if keep_pred:
        out["pred"] = R
    return out


def dmse_cells(R: pd.DataFrame) -> dict:
    out = {}
    se_b = (R["y"] - R["pb"]) ** 2
    se_l = (R["y"] - R["pl"]) ** 2
    for c in CELLS:
        if c in PERIODS:
            a, b = PERIODS[c]
            m = (R["cell"] == "IS") & (R["d"] >= a) & (R["d"] <= b)
        else:
            m = R["cell"] == c
        out[c] = float(se_b[m].mean() - se_l[m].mean()) if m.any() else float("nan")
    return out


def verdict_ml(Dm: dict, lines: dict) -> dict:
    s_is = bool(Dm["IS"] < 0 and Dm["IS"] < lines["IS"]["lo"])
    c_is = bool(Dm["IS"] > lines["IS"]["hi"])
    dh = Dm.get("HO", float("nan"))
    s_ho = bool(s_is and np.isfinite(dh) and dh < 0 and dh < lines["HO"]["lo"])
    c_ho = bool(np.isfinite(dh) and dh > lines["HO"]["hi"])
    return {"llm_in_sample": "supports" if s_is else ("contradicts" if c_is else "inconclusive"),
            "clean_holdout": "supports" if s_ho else ("contradicts" if c_ho else "inconclusive")}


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
        p = guard(root / rel)
        p.write_text(BS.origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
