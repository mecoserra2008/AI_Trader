"""HLAUD common layer (IDEATION-27 2027-01-02f, commit 9f38253, programme 2; spec research/ideation/2027-01-02f_candidates.md
section 6 item 1 (AUD-BIAS-HALFLIFE), section 7 row 3 (D-HLAUD-P), the section 1 PS-1(d) / RB-1 rows). Frozen at the premise
commit with run.py and later.py.

Question (AUD-BIAS-HALFLIFE): the biases ledger (research/biases.py, biases.v1) forgets evidence with a half-life of 60 days
in fast areas and 180 days otherwise. Is that memory shorter than the persistence of stream performance supports? At each
month-end origin t, for each half-life h in {30, 60, 180, 365, 730} days and the full-history mean (h = inf), the forecast
f_h(t) = EW mean of the stream's daily returns (half-life h, rows known at t) / the stream's EW vol (63-day half-life),
mapped to a forecast of the next-90-day annualised Sharpe by one slope k_h fitted walk-forward on the pairs whose 90-day
targets were complete at t (purged). L_h = mean over (stream, origin) pairs of (y - k_h f_h)^2. Statistic dL = L_180 - L_inf.

Units: BOOKX streams are in their producers' units (fraction of NAV, R per trade, % of cell capital); every forecast is a mean
over a vol, so only scale-free ratios enter (log1p is undefined for R units; the returns are used as recorded, disclosed).
Dates: bookx/streams.parquet and futtail's sleeve store datetime64[us]; every index is converted to ns before any comparison
(the DCHK lesson on us / ns) and rows are located by pandas searchsorted on Timestamps only.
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
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "hlaud"
CAP = OUT / "append"
SCR = Path(os.environ.get("HLAUD_SCRATCH") or (Path(tempfile.gettempdir()) / "hlaud_scratch"))
VERSION = "hlaud.v1"
PROGRAMME = "HLAUD"
SEED = 20270203
INF = float("inf")
HLS = (30.0, 60.0, 180.0, 365.0, 730.0, INF)      # TW-1 (days)
HNAMES = ("30", "60", "180", "365", "730", "inf")
I60, I180, IINF = 1, 2, 5
VOL_HL = 63.0                                     # days
TGT_D = 90                                        # days (TW-1)
HIST_Y = 3                                        # years of history before a stream enters
MIN_TGT_FRAC = 2.0 / 3.0                          # a target needs >= 2/3 of its window's rows booked (finite)
# PREMISE FIXES (disclosed before registration; the design as written blew up: no-information worlds gave losses ~1e18):
MIN_NZ = 10                                       # (1) a target needs >= min(10, 60 % of its rows) NON-ZERO bookings (BKTIER's
MIN_NZ_FRAC = 0.6                                 #     pseudo-holdout count): sparse windows gave sd ~ 0 and |Sharpe| ~ 1e9
Y_CAP = 10.0                                      # (2) targets winsorised at +-10 annualised Sharpe
VOL_FLOOR = 0.5                                   # (3) the EW vol is floored at 0.5 x the unit's expanding sd (quiet spells of
                                                  #     sparse streams made f_inf = full mean / tiny EW vol explode)
F_CAP = 10.0                                      # (5) forecasts capped at +-10 in annualised-Sharpe units (as the targets)
# (6) the null centre: no-information worlds are NOT equal-loss (full memory wins by a mechanical margin when nothing persists:
#     shorter memories are noisier forecasts); every line is centred at the no-information worlds' mean dL (registered number)
#     plus the widest centred quantile over the families. (7) panel 3 (Bybit-only, sparse closes) needs >= 3 closes per window.
MIN_K_ORIG = 12                                   # completed origins before k_h is defined
CUT = pd.Timestamp("2026-07-01")
IS_M = (pd.Timestamp("2005-01-31"), pd.Timestamp("2026-03-31"))    # IS origins (month ends); targets end by 2026-06-29
HO_M = (pd.Timestamp("2026-07-31"), pd.Timestamp("2026-09-30"))    # HO origins (thin; the last window is cut at the panel end)
BOOKX_END = pd.Timestamp("2026-12-22")
BOOKX_SHA16 = "54d7badbf0b34857"
SLEEVE = ROOT / "data" / "research" / "futtail" / "weekly_market_sleeve.parquet"
SLEEVE_SHA16 = "a5b395f81075b5e5"
BYSTREAM = ROOT / "data" / "research" / "bystream" / "stream.parquet"
DROP = ("PORT|ext_carry",)                        # BKTIER's U' (the perfect-hedge carry stream): 322 streams
FAST_TF = ("1h", "4h", "8h", "1h/1d", "weekend")  # two-speed arm: intraday-bar streams take the ledger's fast half-life
FAST_FAM = ("WKMMR",)                             # market making (the ledger's MM area)
BOOT_BLOCK_O = 6                                  # origins per bootstrap block (90-day targets overlap 3 origins; x2)
SWAP_BLOCK_O = 3                                  # origins per pair-swap block (the overlap length)
NOINFO_BLOCK_D = 63                               # days per shuffle block (spec)
HAIRCUT = 0.5                                     # DCHK22
FAM_LABEL = "DESKAUD"                             # registry label (ledger: FORECAST)
PRIOR = {"AUD-BIAS-HALFLIFE": 0.300, "AUD-BIAS-HALFLIFE-L": 0.300}
IDS = ("D-HLAUD-P", "AUD-BIAS-HALFLIFE", "AUD-BIAS-HALFLIFE-L")


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/biases" in s:
        raise PermissionError("never write to the lake or the biases ledger")
    if "/data/research/hlaud" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/hlaud/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha16_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def q(a, p) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


# ============================================================================ panels
class Panel:
    """X (T, N) returns with NaN outside each unit's span; rend = the date each row is complete (daily: the date; weekly:
    Monday + 6); ppy for annualisation; day = calendar days per row."""

    def __init__(self, X: np.ndarray, rend: pd.DatetimeIndex, names: list, fam: np.ndarray, ppy: float, day: float,
                 fast: np.ndarray | None = None, label: str = ""):
        self.X = np.asarray(X, float)
        self.rend = pd.DatetimeIndex(rend).as_unit("ns")
        self.names = list(names)
        self.fam = np.asarray(fam, dtype=object)
        self.ppy = float(ppy)
        self.day = float(day)
        self.fast = np.zeros(len(self.names), bool) if fast is None else np.asarray(fast, bool)
        self.label = label
        fin = np.isfinite(self.X)
        T = len(self.rend)
        self.first = np.where(fin.any(0), fin.argmax(0), T)

    def rows_of(self, days: float) -> float:
        return days / self.day


def load_bookx() -> Panel:
    from ai_trader.research.bookx import streams as ST

    W, meta = ST.load(False)
    W = W.drop(columns=[c for c in DROP if c in W.columns])
    W.index = pd.DatetimeIndex(W.index).as_unit("ns")
    W = W.loc[:BOOKX_END]
    m = meta.loc[W.columns]
    fast = m["tf"].isin(FAST_TF).to_numpy() | m["family"].isin(FAST_FAM).to_numpy()
    return Panel(W.to_numpy(float), W.index, list(W.columns), m["family"].to_numpy(), 365.0, 1.0, fast, "bookx")


def sleeve_panel(W: pd.DataFrame, live: np.ndarray | None = None, label: str = "v11sleeve") -> Panel:
    """V11's per-market weekly sleeve (ROBTIME's feed): NaN where the market is not live (live flags from the frozen engine)
    or, without flags, outside its first .. last non-zero week."""
    X = W.to_numpy(float).copy()
    if live is not None:
        X[~np.asarray(live, bool)] = np.nan
    else:
        nz = X != 0
        T = len(X)
        for j in range(X.shape[1]):
            if nz[:, j].any():
                a, b = int(nz[:, j].argmax()), T - 1 - int(nz[::-1, j].argmax())
                X[:a, j] = np.nan
                X[b + 1:, j] = np.nan
            else:
                X[:, j] = np.nan
    mondays = pd.DatetimeIndex(W.index).as_unit("ns")
    return Panel(X, mondays + pd.Timedelta(days=6), list(W.columns), np.array(["V11"] * X.shape[1], dtype=object), 52.0, 7.0,
                 None, label)


def load_sleeve(live: np.ndarray | None = None) -> Panel:
    return sleeve_panel(pd.read_parquet(SLEEVE), live)


BY_HIST = pd.DateOffset(days=180)                 # panel 3 entry: the stream starts 2024-07, so 3 years is impossible (disclosed)
BY_IS_M0 = pd.Timestamp("2025-01-31")
BY_END = pd.Timestamp("2026-12-29")
BY_MIN_NZ = 3                                     # premise fix (7)


def load_bystream() -> Panel:
    """Spec A's Bybit-only stream (frozen, 11,746 trades): units = coin x side (side-stratified); closed trades' net R booked on
    the exit's UTC day; 0 on days of the unit's span (first exit .. 2026-12-28) without a close. R is already risk-scaled."""
    df = pd.read_parquet(BYSTREAM, columns=["symbol", "side", "exit_ms", "net_r"])
    df = df[df["exit_ms"].notna() & df["net_r"].notna()].copy()
    df["day"] = pd.to_datetime(df["exit_ms"].astype("int64"), unit="ms").dt.floor("D").astype("datetime64[ns]")
    df["unit"] = df["symbol"].astype(str) + "|" + np.where(df["side"] > 0, "L", "S")
    days = pd.date_range(df["day"].min(), BY_END - pd.Timedelta(days=1), freq="D").as_unit("ns")
    W = df.groupby(["day", "unit"])["net_r"].sum().unstack("unit").reindex(days)
    X = np.array(W.to_numpy(float), copy=True)
    first = np.isfinite(X).argmax(0)
    for j in range(X.shape[1]):
        col = X[first[j]:, j]
        col[~np.isfinite(col)] = 0.0
        X[:first[j], j] = np.nan
    return Panel(X, days, list(W.columns), np.array(["BYBIT"] * X.shape[1], dtype=object), 365.0, 1.0, None, "bystream")


# ============================================================================ forecasts, targets, design
def ew_at(X: np.ndarray, hl_rows: float, pos: np.ndarray) -> np.ndarray:
    """EW mean (half-life hl_rows; inf = plain mean) of each column's finite rows up to and including each row in pos."""
    fin = np.isfinite(X)
    Z = np.where(fin, X, 0.0)
    if not math.isfinite(hl_rows):
        S = np.cumsum(Z, 0)[pos]
        C = np.cumsum(fin, 0)[pos].astype(float)
    else:
        lam = 0.5 ** (1.0 / hl_rows)
        S = lfilter([1.0], [1.0, -lam], Z, axis=0)[pos]
        C = lfilter([1.0], [1.0, -lam], fin.astype(float), axis=0)[pos]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(C > 1e-12, S / np.where(C > 1e-12, C, 1.0), np.nan)


def forecasts(P: Panel, pos: np.ndarray, hls=HLS) -> np.ndarray:
    """(H, O, N) f_h = EW mean (half-life h days) / EW vol (63-day half-life), rows complete at each origin."""
    vr = P.rows_of(VOL_HL)
    m1 = ew_at(P.X, vr, pos)
    m2 = ew_at(P.X ** 2, vr, pos)
    var = m2 - m1 ** 2
    e1 = ew_at(P.X, INF, pos)
    e2_ = ew_at(P.X ** 2, INF, pos)
    vexp = e2_ - e1 ** 2
    var = np.fmax(var, (VOL_FLOOR ** 2) * vexp)
    vol = np.sqrt(np.where(var > 1e-300, var, np.nan))
    out = np.empty((len(hls), len(pos), P.X.shape[1]))
    cap = F_CAP / math.sqrt(P.ppy)
    for k, h in enumerate(hls):
        out[k] = np.clip(ew_at(P.X, P.rows_of(h) if math.isfinite(h) else INF, pos) / vol, -cap, cap)
    return out


def targets(P: Panel, pos: np.ndarray, qend: np.ndarray, n_full: np.ndarray, min_nz: int = MIN_NZ) -> tuple[np.ndarray, np.ndarray]:
    """(O, N) annualised Sharpe of rows pos+1 .. qend (inclusive) and a validity mask (>= 2/3 of the window's full row
    count booked, sd > 0)."""
    fin = np.isfinite(P.X)
    Z = np.where(fin, P.X, 0.0)
    N = P.X.shape[1]
    c1 = np.vstack([np.zeros(N), np.cumsum(Z, 0)])
    c2 = np.vstack([np.zeros(N), np.cumsum(Z * Z, 0)])
    cn = np.vstack([np.zeros(N), np.cumsum(fin, 0)])
    a, b = pos + 1, qend + 1
    cz = np.vstack([np.zeros(N), np.cumsum(fin & (Z != 0), 0)])
    s1, s2, n = c1[b] - c1[a], c2[b] - c2[a], cn[b] - cn[a]
    nz = cz[b] - cz[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s1 / n
        var = (s2 - n * mu * mu) / (n - 1)
        sd = np.sqrt(np.where(var > 0, var, np.nan))
        y = np.clip(mu / sd * math.sqrt(P.ppy), -Y_CAP, Y_CAP)
    need_nz = np.minimum(min_nz, np.ceil(MIN_NZ_FRAC * n_full[:, None]))
    ok = (n >= np.ceil(MIN_TGT_FRAC * n_full[:, None])) & (nz >= need_nz) & np.isfinite(y)
    return np.where(ok, y, np.nan), ok


def month_ends(a: pd.Timestamp, b: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(a, b, freq="ME").as_unit("ns")


def design(P: Panel, tgt_days: int = TGT_D, first_month: pd.Timestamp | None = None, last_month: pd.Timestamp = HO_M[1],
           hls=HLS, hist: pd.DateOffset | None = None, min_nz: int = MIN_NZ) -> dict:
    """Every month-end origin from the first with a 3-year-old unit (burn-in for k) to last_month."""
    hist = pd.DateOffset(years=HIST_Y) if hist is None else hist
    d0 = P.rend[int(P.first.min())] + hist if first_month is None else first_month
    od = month_ends(d0, last_month)
    od = od[od <= P.rend[-1]]
    pos = P.rend.searchsorted(od, side="right") - 1
    keep = pos >= 0
    od, pos = od[keep], pos[keep]
    tend = od + pd.Timedelta(days=tgt_days)
    qend = np.minimum(P.rend.searchsorted(tend, side="right") - 1, len(P.rend) - 1)
    n_full = (P.rend.searchsorted(tend, side="right") - 1) - pos
    F = forecasts(P, pos, hls)
    Y, ok = targets(P, pos, qend, n_full, min_nz)
    fin = np.isfinite(P.X)
    first_ok = P.rend[np.minimum(P.first, len(P.rend) - 1)]
    hist_ok = np.array([(first_ok <= (t - hist)) & (P.first < len(P.rend)) for t in od])
    alive = fin[pos]
    E = alive & hist_ok & ok & np.isfinite(F).all(0)
    cut_short = tend > P.rend[-1]
    return {"F": F, "Y": Y, "E": E, "od": od, "pos": pos, "tend": tend, "cut_short": cut_short, "n_full": n_full,
            "is": (od >= IS_M[0]) & (od <= IS_M[1]) & (tend < CUT), "ho": (od >= HO_M[0]) & (od <= HO_M[1]), "hls": hls}


def walk_k(F: np.ndarray, Y: np.ndarray, E: np.ndarray, od: pd.DatetimeIndex, tend: pd.DatetimeIndex, min_orig: int = MIN_K_ORIG,
           base: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """k_h(o) = sum f (y - base) / sum f^2 over pairs of origins whose targets were complete at o (tend_s <= od_o; purged).
    Returns K (H, O) and the number of completed origins with pairs per origin."""
    Yb = Y if base is None else Y - base
    Fz = np.where(E[None], F, 0.0)
    Yz = np.where(E, Yb, 0.0)
    A = (Fz * Yz[None]).sum(2)
    B = (Fz * Fz).sum(2)
    has = E.any(1).astype(int)
    cA, cB, cH = np.cumsum(A, 1), np.cumsum(B, 1), np.cumsum(has)
    m = tend.searchsorted(od, side="right")          # origins s with tend_s <= od_o (tend is increasing)
    K = np.full(A.shape, np.nan)
    nc = np.zeros(len(od), int)
    for o in range(len(od)):
        if m[o] <= 0:
            continue
        nc[o] = cH[m[o] - 1]
        if nc[o] >= min_orig:
            with np.errstate(invalid="ignore", divide="ignore"):
                K[:, o] = cA[:, m[o] - 1] / cB[:, m[o] - 1]
    return K, nc


def fam_base(Y: np.ndarray, E: np.ndarray, fam: np.ndarray, od: pd.DatetimeIndex, tend: pd.DatetimeIndex) -> np.ndarray:
    """(O, N) the family's mean realised target over pairs complete at each origin (shrinkage arm; 0 where none)."""
    out = np.zeros(Y.shape)
    m = tend.searchsorted(od, side="right")
    for f in np.unique(fam):
        cols = fam == f
        s = np.cumsum(np.where(E[:, cols], Y[:, cols], 0.0).sum(1))
        n = np.cumsum(E[:, cols].sum(1))
        for o in range(len(od)):
            if m[o] > 0 and n[m[o] - 1] > 0:
                out[o, cols] = s[m[o] - 1] / n[m[o] - 1]
    return out


def errors(D: dict, K: np.ndarray, base: np.ndarray | None = None) -> np.ndarray:
    """(H, O, N) squared errors on scored pairs (E and every k_h finite), NaN elsewhere."""
    b = 0.0 if base is None else base[None]
    e2 = (D["Y"][None] - (b + K[:, :, None] * D["F"])) ** 2
    ok = D["E"][None] & np.isfinite(K).all(0)[None, :, None]
    return np.where(ok, e2, np.nan)


def seg_stats(e2: np.ndarray, seg: np.ndarray) -> dict:
    """L_h on the segment's scored pairs; dL = L_180 - L_inf, G = L_60 - L_180; per-origin sums for the run-time nulls."""
    E = np.isfinite(e2[0]) & seg[:, None]
    n_o = E.sum(1)
    L = np.array([float(np.nansum(np.where(E, e2[h], 0.0)) / max(E.sum(), 1)) for h in range(e2.shape[0])])
    d = np.where(E, e2[I180] - e2[IINF], 0.0)
    g = np.where(E, e2[I60] - e2[I180], 0.0)
    so = n_o > 0
    return {"L": L, "dL": float(L[I180] - L[IINF]), "G": float(L[I60] - L[I180]), "n_pairs": int(E.sum()), "n_orig": int(so.sum()),
            "sd_o": d.sum(1)[so], "sg_o": g.sum(1)[so], "n_o": n_o[so]}


def boot_F2(sd_o: np.ndarray, n_o: np.ndarray, B: int, rng, block: int = BOOT_BLOCK_O) -> np.ndarray:
    """Circular block bootstrap of origins (all units of an origin together; blocks cover the target overlap), centred."""
    O = len(sd_o)
    real = sd_o.sum() / n_o.sum()
    nb = int(math.ceil(O / block))
    out = np.empty(B)
    for b in range(B):
        st = rng.integers(0, O, nb)
        idx = ((st[:, None] + np.arange(block)[None]) % O).ravel()[:O]
        out[b] = sd_o[idx].sum() / n_o[idx].sum() - real
    return out


def swap_F3(sd_o: np.ndarray, n_o: np.ndarray, B: int, rng, block: int = SWAP_BLOCK_O) -> np.ndarray:
    """Equal-accuracy pair swap: the two forecasts' errors exchanged (sign of the loss differential flipped) in blocks of
    consecutive origins; centred at 0 by construction."""
    O = len(sd_o)
    blk = np.arange(O) // block
    nb = int(blk.max()) + 1
    s = rng.choice([-1.0, 1.0], size=(B, nb))[:, blk]
    return (s * sd_o[None]).sum(1) / n_o.sum()


def dm_t(sd_o: np.ndarray, n_o: np.ndarray, lags: int = 6) -> float:
    """Diagnostic only: Newey-West t of the per-origin mean loss differential."""
    d = sd_o / n_o
    d = d - 0.0
    x = d - d.mean()
    T = len(x)
    if T < 3:
        return float("nan")
    s = x @ x / T
    for L in range(1, min(lags, T - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * (x[L:] @ x[:-L]) / T
    return float(d.mean() / math.sqrt(s / T)) if s > 0 else float("nan")


def verdict(dL: float, G: float, lo: float, hi: float) -> str:
    if dL > hi and G > 0:
        return "supports"
    if dL < lo:
        return "contradicts"
    return "inconclusive"


# ============================================================================ worlds (PS-1(d))
def noinfo_world(P: Panel, rng, demean: bool = True, block_days: int = NOINFO_BLOCK_D) -> np.ndarray:
    """Each unit's span (first .. last finite row) cut into blocks of 63 days, block order permuted (independently per unit).
    demean=True (the registered family, premise fix): the unit's mean is removed first, so every memory is equally
    uninformative; demean=False is the spec as written (keeps each unit's constant mean: a planted-constant world)."""
    X = P.X
    out = np.full_like(X, np.nan)
    br = max(1, int(round(block_days / P.day)))
    fin = np.isfinite(X)
    T = len(X)
    for j in range(X.shape[1]):
        if not fin[:, j].any():
            continue
        a, b = int(fin[:, j].argmax()), T - 1 - int(fin[::-1, j].argmax())
        v = X[a:b + 1, j].copy()
        if demean:
            nzm = np.isfinite(v) & (v != 0)       # premise fix (4): demean the bookings only, so zero days stay zero
            if nzm.any():
                v[nzm] = v[nzm] - np.nansum(v) / nzm.sum()
        nb = int(math.ceil(len(v) / br))
        order = rng.permutation(nb)
        out[a:b + 1, j] = np.concatenate([v[k * br:(k + 1) * br] for k in order])
    return out


def planted(P: Panel, rng, kind: str, tau: float, hl_days: float = 60.0) -> np.ndarray:
    """No-information residuals plus a planted mean in Sharpe units (annualised): 'const' = tau * z_j per unit (full memory
    should win); 'ar' = an AR(1) path with a 60-day half-life and stationary sd tau (short memory should win)."""
    R = noinfo_world(P, rng, True)
    fin = np.isfinite(R)
    sd = np.nanstd(P.X, axis=0, ddof=1)
    scale = sd / math.sqrt(P.ppy)
    T, N = R.shape
    if kind == "const":
        mu = np.broadcast_to(tau * rng.standard_normal(N) * scale, (T, N))
    else:
        phi = 0.5 ** (1.0 / P.rows_of(hl_days))
        e = rng.standard_normal((T, N)) * tau * math.sqrt(1 - phi * phi)
        e[0] = rng.standard_normal(N) * tau
        mu = lfilter([1.0], [1.0, -phi], e, axis=0) * scale[None]
    # premise fix (8): the mean is planted on booking (non-zero) days only, scaled by span rows / bookings, so zero days stay zero
    # and tau -> 0 is exactly the no-information world (planting on every day changed the sparsity and the null centre)
    bk = fin & (R != 0)
    fac = np.where(bk.sum(0) > 0, fin.sum(0) / np.maximum(bk.sum(0), 1), 0.0)
    return np.where(fin, np.where(bk, R + mu * fac[None, :], R), np.nan)


def world_panel(P: Panel, X: np.ndarray) -> Panel:
    Q = Panel.__new__(Panel)
    Q.__dict__.update(P.__dict__)
    Q.X = X
    return Q


def run_world(P: Panel, X: np.ndarray, rng, B: int = 300, first_month=None) -> dict:
    """The registered statistic on one world, with its own run-time families (F2 / F3 quantiles) and the DM diagnostic."""
    Q = world_panel(P, X)
    D = design(Q, first_month=first_month)
    K, _ = walk_k(D["F"], D["Y"], D["E"], D["od"], D["tend"])
    e2 = errors(D, K)
    s = seg_stats(e2, D["is"])
    f2 = boot_F2(s["sd_o"], s["n_o"], B, rng)
    f3 = swap_F3(s["sd_o"], s["n_o"], B, rng)
    return {"dL": s["dL"], "G": s["G"], "L": s["L"].tolist(), "dm_t": dm_t(s["sd_o"], s["n_o"]), "n_pairs": s["n_pairs"],
            "f2": {p: q(f2, p) for p in (0.025, 0.05, 0.95, 0.975)}, "f3": {p: q(f3, p) for p in (0.025, 0.05, 0.95, 0.975)}}


# ============================================================================ bookkeeping (captured appends)
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict_: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.record(hid, segment, verdict_, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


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
