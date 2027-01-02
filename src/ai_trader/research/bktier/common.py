"""BKTIER shared pieces: the 3a rule replayed at an origin, equal-ex-ante-risk books, the stability filter and the null
families (IDEATION-26 2027-01-02e, 6f68ac1, section 6 items 1 and 10; charter v4).

Point in time. At origin T a stream's eligibility, its IS statistic (history to T - 6 months), its pseudo-holdout (the 6
months to T) and its ex-ante scale (trailing 365 calendar days to T, = 252 trading days on BOOKX's calendar grid) read
only rows dated before T. The forward window is read only to score a book whose membership and scalars were fixed at T.
Statistics reuse BOOKX's frozen functions (bookx.book.nw_t / p_one / sharpe / _sb_index). Outputs go to
data/research/bktier/ only (guarded); nothing is downloaded and nothing is written to the lake.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookx import book as B
from ai_trader.research.bookx import streams as ST

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "bktier"
SEED = 20270102
HAIRCUT = 0.5                                    # DCHK22 default power haircut
STREAMS_SHA = "54d7badbf0b34857"                 # bookx/streams.parquet sha256 prefix (IDEATION-26 section 2)
XVB_SHA = "3f947bf397b6004f"
DROP = ("PORT|ext_carry",)                       # U' (BOOKX addendum 0300e71): the perfect-hedge carry stream
CUT = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2026-12-22")
ORIGINS_IS = [pd.Timestamp(f"{y}-07-01") for y in range(2019, 2026)]
ORIGIN_HO = pd.Timestamp("2026-01-01")
PHO_M, ELIG_M, FWD_M = 6, 36, 12
VOL_DAYS = 365
BLOCK = 60.0
ALIVE_DAYS = 31
P15, P05 = 0.15, 0.05
RF_M0, RF_M1 = pd.Timestamp("2012-01-01"), pd.Timestamp("2026-06-01")     # ROBFILT IS months (month starts)
RF_H0, RF_H1 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-01")     # ROBFILT HO months


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s:
        raise PermissionError("never write to the lake or raw")
    if "/data/research/bktier/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/bktier/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1) + "\n", encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prefix(sid: str) -> str:
    return sid.split("|")[0]


def sharpe_cols(Y: np.ndarray, ppy: float = 365) -> np.ndarray:
    """Column-wise annualised Sharpe (ddof 1), NaN where sd = 0; the same formula as bookx.book.sharpe."""
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    mu = Y.mean(0)
    sd = Y.std(0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, mu / sd * math.sqrt(ppy), np.nan)


def sr(x: np.ndarray) -> float:
    return float(sharpe_cols(np.asarray(x, float))[0])


# ============================================================================ panel
class Panel:
    """Wide daily raw stream returns (NaN outside each stream's span), first / last booking dates and family prefixes."""

    def __init__(self, W: pd.DataFrame | None = None, drop: tuple = DROP, extra: bool = False):
        if W is None:
            W, _ = ST.load(extra)
        W = W.drop(columns=[c for c in drop if c in W.columns]).loc[:END]
        self.W = W
        self.X = W.to_numpy(float)
        self.idx = W.index
        self.sids = list(W.columns)
        act = np.isfinite(self.X)
        n = len(self.idx)
        self.i_first = np.array([int(np.argmax(a)) if a.any() else n for a in act.T])
        self.i_last = np.array([n - 1 - int(np.argmax(a[::-1])) if a.any() else -1 for a in act.T])
        self.first = np.array([self.idx[i] if i < n else pd.NaT for i in self.i_first])
        self.last = np.array([self.idx[i] if i >= 0 else pd.NaT for i in self.i_last])
        self.fam = np.array([prefix(s) for s in self.sids])

    def pos(self, t: pd.Timestamp) -> int:
        """Row index of the first date >= t (rows before it are dated < t)."""
        return int(self.idx.searchsorted(pd.Timestamp(t)))

    def sigma(self, t: pd.Timestamp, days: int = VOL_DAYS) -> np.ndarray:
        i = self.pos(t)
        Y = self.X[max(0, i - days):i]
        with np.errstate(invalid="ignore"):
            cnt = np.isfinite(Y).sum(0)
            s = np.nanstd(Y, axis=0, ddof=1) if len(Y) > 1 else np.full(Y.shape[1], np.nan)
        return np.where(cnt >= 20, s, np.nan)

    def fwd(self, a: pd.Timestamp, b: pd.Timestamp, cols: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Rows a <= date <= b of the chosen columns divided by their ex-ante scalars; NaN (not investable) -> 0."""
        i, j = self.pos(a), int(self.idx.searchsorted(pd.Timestamp(b), side="right"))
        F = self.X[i:j][:, cols] / scale[None, :]
        return np.nan_to_num(F, nan=0.0)

    def dates(self, a: pd.Timestamp, b: pd.Timestamp) -> pd.DatetimeIndex:
        i, j = self.pos(a), int(self.idx.searchsorted(pd.Timestamp(b), side="right"))
        return self.idx[i:j]


# ============================================================================ the 3a rule at an origin
def screen_at(P: Panel, h0: pd.Timestamp, T: pd.Timestamp) -> pd.DataFrame:
    """BOOKX's 3a cells (bookx.book.screen) with IS = rows < h0 and (pseudo-)holdout = h0 <= rows < T, plus eligibility at T.

    With h0 = 2026-07-01 and T = 2026-12-23 the cells are BOOKX's own screen (RB-1)."""
    i0, iT = P.pos(h0), P.pos(T)
    sig = P.sigma(T)
    e0 = h0 - pd.DateOffset(months=ELIG_M)
    rows = []
    for j, sid in enumerate(P.sids):
        x = P.X[:i0, j]
        a = x[np.isfinite(x)]
        y = P.X[i0:iT, j]
        b = y[np.isfinite(y)]
        t_is = B.nw_t(a) if (a != 0).sum() >= 20 else float("nan")
        p_is = B.p_one(t_is, len(a))
        m_is = float(a.mean()) if len(a) else float("nan")
        nb = int((b != 0).sum())
        m_ho = float(b.mean()) if len(b) else float("nan")
        elig = bool(pd.notna(P.first[j]) and P.first[j] <= e0 and P.last[j] >= T - pd.Timedelta(days=ALIVE_DAYS)
                    and np.isfinite(sig[j]) and sig[j] > 0)
        rows.append({"sid": sid, "fam": P.fam[j], "eligible": elig, "is_days": len(a), "is_nz": int((a != 0).sum()),
                     "is_t": t_is, "is_p": p_is, "is_mean": m_is, "is_sr": B.sharpe(a) if (a != 0).sum() >= 20 else np.nan,
                     "is_sd": float(a.std(ddof=1)) if len(a) > 2 else np.nan, "ho_nz": nb, "ho_mean": m_ho, "sigma": sig[j]})
    df = pd.DataFrame(rows).set_index("sid")
    df["cell15"] = cells(df, P15)
    df["cell05"] = cells(df, P05)
    return df


def cells(df: pd.DataFrame, thr: float) -> pd.Series:
    """bookx.book.screen's cell logic at threshold thr."""
    pass_is = np.isfinite(df["is_p"]) & (df["is_p"] < thr) & (df["is_mean"] > 0)
    out = np.where(~pass_is, "no", np.where(df["ho_nz"] < 10, "candidate_IS_only",
                                            np.where(df["ho_mean"] > 0, "candidate", "fails_HO_sign")))
    return pd.Series(out, index=df.index)


def select(scr: pd.DataFrame, rule: str, k: int | None = None) -> list[str]:
    """Selected set among eligible streams.

    R15s (primary, the tier as written): IS p < 0.15 and IS mean > 0 and a same-sign pseudo-holdout (>= 10 bookings,
    mean > 0). R15io: also the 'candidate_IS_only' cells (fewer than 10 pseudo-holdout bookings). R05s: p < 0.05 (the
    pre-tier rule). TOPK: the k eligible streams with the highest IS Sharpe (VAR 2)."""
    e = scr[scr["eligible"]]
    if rule == "R15s":
        return list(e.index[e["cell15"] == "candidate"])
    if rule == "R15io":
        return list(e.index[e["cell15"].isin(["candidate", "candidate_IS_only"])])
    if rule == "R05s":
        return list(e.index[e["cell05"] == "candidate"])
    if rule == "TOPK":
        if not k:
            return []
        return list(e["is_sr"].dropna().sort_values(ascending=False, kind="mergesort").index[:k])
    raise ValueError(rule)


def window(T: pd.Timestamp, months: int = FWD_M) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Forward window of an origin: T .. T + months - 1 day, truncated to the IS end for IS origins; the HO origin's
    window is 2026-07-01 .. 2026-12-22 (IDEATION-26 section 6 item 1)."""
    if T == ORIGIN_HO:
        return CUT, END
    return T, min(T + pd.DateOffset(months=months) - pd.Timedelta(days=1), CUT - pd.Timedelta(days=1))


class Origin:
    """One origin: the eligible set E (columns), the selection S (indices into E), the forward matrix F (days x |E|)."""

    def __init__(self, P: Panel, T: pd.Timestamp, rule: str = "R15s", months: int = FWD_M, scr: pd.DataFrame | None = None,
                 k: int | None = None):
        self.T = T
        h0 = T - pd.DateOffset(months=PHO_M)
        self.scr = scr if scr is not None else screen_at(P, h0, T)
        e = self.scr[self.scr["eligible"]]
        self.E = list(e.index)
        col = {s: i for i, s in enumerate(P.sids)}
        self.cols = np.array([col[s] for s in self.E], dtype=int)
        self.scale = e["sigma"].to_numpy(float)
        self.fam = e["fam"].to_numpy()
        sel = select(self.scr, rule, k)
        pos = {s: i for i, s in enumerate(self.E)}
        self.S = np.array([pos[s] for s in sel], dtype=int)
        self.a, self.b = window(T, months)
        self.F = P.fwd(self.a, self.b, self.cols, self.scale)
        with np.errstate(invalid="ignore", divide="ignore"):       # IS daily Sharpe (planted worlds: F columns have ~unit ex-ante vol)
            self.mu_is = np.where(e["is_sd"].to_numpy(float) > 0, e["is_mean"].to_numpy(float) / e["is_sd"].to_numpy(float), 0.0)

    @property
    def k(self) -> int:
        return len(self.S)

    def books(self) -> tuple[np.ndarray, np.ndarray]:
        bE = self.F.mean(1)
        bS = self.F[:, self.S].mean(1) if self.k else np.zeros(len(self.F))
        return bS, bE

    def D(self) -> float:
        bS, bE = self.books()
        return sr(bS) - sr(bE)


# ============================================================================ null families (AUD-BOOKTIER-WF)
def _sel_matrix(n: int, picks: list[np.ndarray]) -> np.ndarray:
    M = np.zeros((n, len(picks)))
    for r, ix in enumerate(picks):
        if len(ix):
            M[ix, r] = 1.0 / len(ix)
    return M


def boot_pair(bS: np.ndarray, bE: np.ndarray, reps: int, rng, block: float = BLOCK) -> np.ndarray:
    """(iii) stationary block bootstrap (mean block `block` days) of the paired daily books: D* per replication."""
    n = len(bS)
    x = np.column_stack([bS, bE])
    out = np.empty(reps)
    for r in range(reps):
        ix = B._sb_index(n, block, rng)
        y = x[ix]
        out[r] = sr(y[:, 0]) - sr(y[:, 1])
    return out


def null_boot_centred(origins: list[Origin], reps: int, rng) -> np.ndarray:
    """(iii) centred: D*_T - D_T per origin (reps x n_origins); origins' windows are disjoint, so draws are independent."""
    out = np.empty((reps, len(origins)))
    for j, o in enumerate(origins):
        bS, bE = o.books()
        out[:, j] = boot_pair(bS, bE, reps, rng) - (sr(bS) - sr(bE))
    return out


def pick_mats(origins: list[Origin], reps: int, rng) -> list[dict[str, np.ndarray]]:
    """Selection-weight matrices (|E| x reps) of the three selection families per origin: 'random' (same size, fresh per
    origin), 'random_persistent' (one random score per stream per replication, top-k eligible at every origin) and
    'famperm' (same count per family prefix as S)."""
    allsid = sorted({s for o in origins for s in o.E})
    gpos = {s: i for i, s in enumerate(allsid)}
    score = rng.random((reps, len(allsid)))
    out = []
    for o in origins:
        n = len(o.E)
        if o.k == 0:
            out.append({f: np.zeros((n, reps)) for f in ("random", "random_persistent", "famperm")})
            continue
        g = np.array([gpos[s] for s in o.E])
        groups = {f: np.where(o.fam == f)[0] for f in np.unique(o.fam)}
        need = {f: int((o.fam[o.S] == f).sum()) for f in groups}
        rnd = [rng.choice(n, o.k, replace=False) for _ in range(reps)]
        per = [np.argsort(-score[r, g], kind="mergesort")[:o.k] for r in range(reps)]
        fam = [np.concatenate([rng.choice(groups[f], need[f], replace=False) for f in groups if need[f]]) for _ in range(reps)]
        out.append({"random": _sel_matrix(n, rnd), "random_persistent": _sel_matrix(n, per), "famperm": _sel_matrix(n, fam)})
    return out


def weight_block(o: Origin, mats: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Columns: S book, E book, then each family's replications (in the order of `mats`)."""
    n = len(o.E)
    wS = np.zeros((n, 1))
    if o.k:
        wS[o.S, 0] = 1.0 / o.k
    wE = np.full((n, 1), 1.0 / n)
    names = list(mats)
    return np.hstack([wS, wE] + [mats[f] for f in names]), names


def family_D(Bk: np.ndarray, names: list[str], reps: int) -> tuple[float, dict[str, np.ndarray], float]:
    """From a book matrix (days x (2 + reps x families)): D of S, the families' D_null, and SR(S)."""
    s = sharpe_cols(Bk)
    D = s[0] - s[1]
    return D, {f: s[2 + i * reps:2 + (i + 1) * reps] - s[1] for i, f in enumerate(names)}, s[0]


def world_calib(origins: list[Origin], mats: list[dict], k: float | None, draws: int, rng, boot_hi: float, boot_lo: float,
                common: bool = False, q: float = 0.95) -> dict:
    """Planted-persistence worlds with the selection families recomputed inside each world draw.

    Each origin's forward matrix is demeaned per stream and given k x its IS daily Sharpe (columns have ~unit ex-ante vol;
    the IS mean carried forward in risk units; common=True: every stream gets the
    eligible-average IS Sharpe, zero selection effect); the book matrix of S, E and the families' replications is formed
    once and its rows are block-resampled (60-day mean blocks, independent per origin: windows are disjoint). Per draw
    the mean over origins of D and of each family's D_null (replications aligned across origins) gives the rule's
    decision with in-world lines."""
    blocks = []
    for o, M in zip(origins, mats):
        mu = np.full_like(o.mu_is, float(np.nanmean(o.mu_is))) if common else o.mu_is
        R = o.F - o.F.mean(0) + (k if k is not None else 1.0) * np.nan_to_num(mu)[None, :]
        W, names = weight_block(o, M)
        blocks.append(R @ W)
    reps = next(iter(mats[0].values())).shape[1]
    no = len(origins)
    Dm = np.zeros(draws)
    srS = np.zeros(draws)
    hi_w = np.zeros(draws)
    lo_w = np.zeros(draws)
    for d in range(draws):
        Ds, nul, ss = 0.0, None, []
        for Bk in blocks:
            ix = B._sb_index(len(Bk), BLOCK, rng)
            D, nd, s0 = family_D(Bk[ix], names, reps)
            Ds += D / no
            ss.append(s0)
            nul = {f: v / no for f, v in nd.items()} if nul is None else {f: nul[f] + v / no for f, v in nd.items()}
        Dm[d] = Ds
        srS[d] = float(np.nanmean(ss))
        hi_w[d] = max(max(float(np.nanquantile(v, q)) for v in nul.values()), boot_hi)
        lo_w[d] = min(min(float(np.nanquantile(v, 1 - q)) for v in nul.values()), boot_lo)
    sup = (Dm > 0) & (Dm > hi_w) & (srS > 0)
    return {"supports_rate": float(sup.mean()), "contradicts_rate": float((Dm < lo_w).mean()), "bare_D_gt0": float((Dm > 0).mean()),
            "D_q05": float(np.quantile(Dm, 0.05)), "D_q50": float(np.median(Dm)), "D_q95": float(np.quantile(Dm, 0.95)),
            "hi_median": float(np.median(hi_w)), "lo_median": float(np.median(lo_w)), "draws": draws, "reps": reps}


def lines(nulls: dict[str, np.ndarray], lo_q: float = 0.05, hi_q: float = 0.95) -> dict:
    """Per family q05 / q50 / q95 and the widest lines (lo = min q05, hi = max q95)."""
    fam = {}
    for k, v in nulls.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        fam[k] = {"q05": float(np.quantile(v, lo_q)), "q50": float(np.median(v)), "q95": float(np.quantile(v, hi_q)), "n": int(len(v))}
    return {"families": fam, "lo": min(f["q05"] for f in fam.values()), "hi": max(f["q95"] for f in fam.values())}


def pvals(stat: float, nulls: dict[str, np.ndarray]) -> dict:
    """One-sided p (upper) per family: share of null draws >= stat; 'max' is the most conservative."""
    out = {k: float((np.asarray(v)[np.isfinite(v)] >= stat).mean()) for k, v in nulls.items()}
    out["max"] = max(out.values())
    return out


def verdict(D: float, L: dict, sr_sel: float | None = None) -> str:
    """Supports iff D > 0 and D > hi (widest) [and the selected book's pooled forward Sharpe > 0]; contradicts iff D < lo."""
    if not np.isfinite(D):
        return "inconclusive"
    if D > 0 and D > L["hi"] and (sr_sel is None or sr_sel > 0):
        return "supports"
    if D < L["lo"]:
        return "contradicts"
    return "inconclusive"


# ============================================================================ OVL-BOOKX-ROBFILT
def months(a: pd.Timestamp, b: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(a, b, freq="MS"))


def robfilt_month(P: Panel, m: pd.Timestamp) -> dict:
    """Eligibility (36 months of history before m, alive, a trailing-365-day scalar) and the stability flag at month m:
    trailing-36-month Sharpe > 0 and Sharpe > 0 in at least 2 of the 3 trailing 12-month sub-blocks (rows < m only)."""
    im = P.pos(m)
    sig = P.sigma(m)
    e0 = m - pd.DateOffset(months=36)
    cuts = [P.pos(m - pd.DateOffset(months=36)), P.pos(m - pd.DateOffset(months=24)), P.pos(m - pd.DateOffset(months=12)), im]
    elig = np.array([bool(pd.notna(P.first[j]) and P.first[j] <= e0 and P.last[j] >= m - pd.Timedelta(days=ALIVE_DAYS)
                          and np.isfinite(sig[j]) and sig[j] > 0) for j in range(len(P.sids))])
    Y = P.X[cuts[0]:im]
    s36 = _nan_sharpe(Y)
    blocks = np.column_stack([_nan_sharpe(P.X[cuts[q]:cuts[q + 1]]) for q in range(3)])
    npos = (np.nan_to_num(blocks, nan=-1.0) > 0).sum(1)
    flag = elig & (np.nan_to_num(s36, nan=-1.0) > 0) & (npos >= 2)
    return {"m": m, "elig": np.where(elig)[0], "flag": np.where(flag)[0], "sigma": sig}


def _nan_sharpe(Y: np.ndarray) -> np.ndarray:
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        x = Y[:, j]
        x = x[np.isfinite(x)]
        if len(x) > 2:
            s = B.sharpe(x)
            out[j] = s
    return out


class RobFilt:
    """Monthly robfilt sets and their forward month matrices; books are daily series over the months' rows."""

    def __init__(self, P: Panel, m0: pd.Timestamp, m1: pd.Timestamp, end: pd.Timestamp | None = None):
        self.months = []
        for m in months(m0, m1):
            d = robfilt_month(P, m)
            b = min(m + pd.DateOffset(months=1) - pd.Timedelta(days=1), end or END)
            E = d["elig"]
            F = P.fwd(m, b, E, d["sigma"][E])
            pos = {c: i for i, c in enumerate(E)}
            S = np.array([pos[c] for c in d["flag"]], dtype=int)
            self.months.append({"m": m, "E": E, "S": S, "F": F, "fam": P.fam[E]})

    def books(self) -> tuple[np.ndarray, np.ndarray]:
        bS, bE = [], []
        for x in self.months:
            F = x["F"]
            bE.append(F.mean(1) if F.shape[1] else np.zeros(len(F)))
            bS.append(F[:, x["S"]].mean(1) if len(x["S"]) else np.zeros(len(F)))
        return np.concatenate(bS), np.concatenate(bE)

    def D(self) -> float:
        bS, bE = self.books()
        return sr(bS) - sr(bE)

    def counts(self) -> dict:
        k = np.array([len(x["S"]) for x in self.months])
        n = np.array([len(x["E"]) for x in self.months])
        sw = []
        prev = None
        for x in self.months:
            cur = set(x["E"][x["S"]].tolist())
            if prev is not None:
                sw.append(len(cur ^ prev))
            prev = cur
        return {"n_months": len(k), "eligible_mean": float(n.mean()), "eligible_min": int(n.min()), "selected_mean": float(k.mean()),
                "selected_min": int(k.min()), "selected_max": int(k.max()), "months_empty": int((k == 0).sum()),
                "switches_per_month_mean": float(np.mean(sw)) if sw else 0.0,
                "switch_rate": float(np.mean(sw) / max(k.mean(), 1e-9)) if sw else 0.0}

    NAMES = ("rand", "rand12", "fam")

    def book_matrix(self, reps: int, rng, P: Panel | None = None, k: float | None = None) -> np.ndarray:
        """Daily books (rows) of S, E and each family's `reps` replications (columns 2.., family-major: rand, rand12, fam).

        (i) 'rand' random inclusion at the month's count; (i-b) 'rand12' random scores keyed by stream and redrawn every
        calendar year (about as persistent as a trailing-window filter); (ii) 'fam' family-stratified label permutation
        (the month's selected count per family prefix). Picks are drawn month by month (no dense matrices are kept).
        k given: planted world, each stream's month mean replaced by k x its trailing-36-month daily Sharpe (P needed)."""
        rows = []
        score, year = None, None
        for x in self.months:
            F = x["F"]
            n, kk = len(x["E"]), len(x["S"])
            if score is None or x["m"].year != year:
                score = rng.random((reps, 4096))
                year = x["m"].year
            if k is not None and n:
                im = P.pos(x["m"])
                Y = P.X[P.pos(x["m"] - pd.DateOffset(months=36)):im][:, x["E"]]
                with np.errstate(invalid="ignore"):
                    mu = np.nan_to_num(np.nanmean(Y, axis=0) / np.nanstd(Y, axis=0, ddof=1), nan=0.0, posinf=0.0, neginf=0.0)
                F = F - F.mean(0) + k * mu[None, :]
            out = np.zeros((len(F), 2 + 3 * reps))
            if n:
                out[:, 1] = F.mean(1)
            if kk and n:
                out[:, 0] = F[:, x["S"]].mean(1)
                groups = {f: np.where(x["fam"] == f)[0] for f in np.unique(x["fam"])}
                need = {f: int((x["fam"][x["S"]] == f).sum()) for f in groups}
                rnd = [rng.choice(n, kk, replace=False) for _ in range(reps)]
                per = [np.argsort(-score[r, x["E"]], kind="mergesort")[:kk] for r in range(reps)]
                fam = [np.concatenate([rng.choice(groups[f], need[f], replace=False) for f in groups if need[f]]) for _ in range(reps)]
                out[:, 2:] = F @ np.hstack([_sel_matrix(n, rnd), _sel_matrix(n, per), _sel_matrix(n, fam)])
            rows.append(out)
        return np.vstack(rows)

    def world_calib(self, P: Panel, reps: int, k: float, draws: int, rng, boot_hi: float, boot_lo: float) -> dict:
        Bk = self.book_matrix(reps, rng, P, k)
        Dm, hi_w, lo_w = np.zeros(draws), np.zeros(draws), np.zeros(draws)
        for d in range(draws):
            ix = B._sb_index(len(Bk), BLOCK, rng)
            D, nul, _ = family_D(Bk[ix], list(self.NAMES), reps)
            Dm[d] = D
            hi_w[d] = max(max(float(np.nanquantile(v, 0.95)) for v in nul.values()), boot_hi)
            lo_w[d] = min(min(float(np.nanquantile(v, 0.05)) for v in nul.values()), boot_lo)
        sup = (Dm > 0) & (Dm > hi_w)
        return {"supports_rate": float(sup.mean()), "contradicts_rate": float((Dm < lo_w).mean()), "bare_D_gt0": float((Dm > 0).mean()),
                "D_q05": float(np.quantile(Dm, 0.05)), "D_q50": float(np.median(Dm)), "D_q95": float(np.quantile(Dm, 0.95)),
                "hi_median": float(np.median(hi_w)), "lo_median": float(np.median(lo_w)), "draws": draws, "reps": reps}
