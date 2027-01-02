"""TIERSHR shared pieces (IDEATION-27 2027-01-02f, 9f38253, section 6 items 2, 5 and 12; section 7 rows 1-2; charter v4).

MEC-TIER-SHRINK-1218: at each of the nine unprinted origins T = 1 July 2010 .. 2018, BKTIER's eligible streams (its frozen
rule: >= 36 months of history before T - 6 months, alive at T, a trailing-365-day scalar), IS Sharpe s_i = BOOKX's Sharpe
(bookx.book.sharpe: finite rows, ppy 365) on history before T - 6 months, winsorised at +-3; forward Sharpe y_i = the same
estimator on the stream's finite rows T .. T + 12 months - 1 day (windows end by 2019-06-30); per origin OLS
y = a_T + b_T s (equal weights); b = mean_T b_T.

Units check (premise): BKTIER's books set non-investable days to 0 before scoring; a zero-filled Sharpe of a weekday-only
stream would be sqrt(5 / 7) of its finite-row Sharpe and would plant a mechanical haircut in the slope. The premise found no
weekday-only stream (BOOKX books 0 on closed days), so both bases agree; the slope uses the finite-row estimator on both
sides regardless.

Lines (PS-1(d), centred, widest): (i) family-clustered bootstrap with families as clusters ACROSS origins (one multiset of
families per draw applied at every origin: keeps the overlap of IS histories across origins), (ii) within-family
permutation of IS Sharpes at each origin (b = 0 by construction; keeps the family mix), (iii) origin bootstrap (the nine
b_T resampled), (iv) stationary block bootstrap of each origin's forward rows (mean block 60 days; windows are disjoint).
upper = b + max_f q95(dev_f), lower = b + min_f q05(dev_f). Supports iff upper < 0.50; contradicts iff lower > 0.50.
Planted worlds (premise): each origin's forward rows demeaned per stream, block-resampled, and given a mean of
b_true x s_i in Sharpe units; the rule must support in <= 5 % of worlds at b_true = 0.5.

Point in time: every quantity that selects or scores at T reads rows dated before T (BKTIER's Origin); the forward rows
are read only to score. Outputs go to data/research/tiershr/ only; nothing is downloaded and nothing touches the lake.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bktier import common as BK
from ai_trader.research.bookx import book as B

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tiershr"
SEED = 20270109
HAIRCUT = 0.5
ORIGINS = [pd.Timestamp(f"{y}-07-01") for y in range(2010, 2019)]
SEEN_ORIGINS = list(BK.ORIGINS_IS)                           # 2019-07 .. 2025-07 (BKTIER, printed)
END_U = pd.Timestamp("2019-06-30")                           # last forward day of the unprinted part
SPEC_E = [88, 158, 163, 178, 180, 191, 193, 196, 196]        # IDEATION-27 section 2 (BOOKX stream file)
WINS = 3.0
BOUND = 0.50
BLOCK = 60.0
KEYFAMS = ("COTX", "TRENDSR", "XTA", "XSEQ")
PPY = 365
SD_MIN = 1e-10                                               # constant columns (float residue after demeaning) score NaN


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s or "/data/research/tiershr/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tiershr/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(BK.jsonable(obj), indent=1) + "\n", encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ============================================================================ estimators
def nansharpe(Y: np.ndarray, min_n: int = 20) -> np.ndarray:
    """Column-wise annualised Sharpe over finite rows (bookx.book.sharpe's estimator, ppy 365); NaN if < min_n rows or sd 0."""
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    fin = np.isfinite(Y)
    n = fin.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(n > 0, np.nansum(Y, 0) / np.maximum(n, 1), np.nan)
        d = np.where(fin, Y - mu[None, :], 0.0)
        sd = np.sqrt((d * d).sum(0) / np.maximum(n - 1, 1))
        out = np.where((n >= min_n) & (sd > SD_MIN), mu / sd * math.sqrt(PPY), np.nan)
    return out


def zerofill_sharpe(Y: np.ndarray) -> np.ndarray:
    """BKTIER's scoring basis: NaN -> 0 over the whole window (bktier.common.sharpe_cols)."""
    return BK.sharpe_cols(np.nan_to_num(np.asarray(Y, float), nan=0.0))


def ols(s: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slope and intercept of each column of Y (n x k) on s (n); equal weights."""
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    sc = s - s.mean()
    v = sc @ sc
    b = (sc @ (Y - Y.mean(0))) / v if v > 0 else np.full(Y.shape[1], np.nan)
    return b, Y.mean(0) - b * s.mean()


def ols_S(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Slope of y (n) on each column of S (n x k)."""
    Sc = S - S.mean(0)
    v = (Sc * Sc).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, (Sc * (y - y.mean())[:, None]).sum(0) / v, np.nan)


def wols(s: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted slope of y on s for each weight column of W (n x k); NaN where the weighted variance of s is 0."""
    sw = W.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ms = (W * s[:, None]).sum(0) / sw
        my = (W * y[:, None]).sum(0) / sw
        ds = s[:, None] - ms[None, :]
        cov = (W * ds * (y[:, None] - my[None, :])).sum(0)
        var = (W * ds * ds).sum(0)
        return np.where(var > 1e-12, cov / var, np.nan)


def perm_within(s: np.ndarray, codes: np.ndarray, reps: int, rng) -> np.ndarray:
    """(n x reps) copies of s permuted at random within each family code."""
    base = np.argsort(codes, kind="stable")
    keys = rng.random((len(s), reps)) + codes[:, None] * 10.0
    perm = np.argsort(keys, axis=0)
    out = np.empty((len(s), reps))
    out[base, :] = s[perm]
    return out


# ============================================================================ one origin of the slope
class SlopeOrigin:
    """Eligible streams at T with winsorised IS Sharpe s, IS t, family codes and the raw forward rows R (NaN kept)."""

    def __init__(self, P: BK.Panel, T: pd.Timestamp, months: int = 12, o: BK.Origin | None = None, end: pd.Timestamp = END_U):
        o = o if o is not None else BK.Origin(P, T, months=months)
        a, b = o.a, min(o.b, end)
        e = o.scr[o.scr["eligible"]]
        self.T, self.a, self.b, self.origin = T, a, b, o
        self.E = list(e.index)
        self.fam = e["fam"].to_numpy()
        self.s_raw = e["is_sr"].to_numpy(float)
        self.t = e["is_t"].to_numpy(float)
        i, j = P.pos(a), int(P.idx.searchsorted(b, side="right"))
        self.R = P.X[i:j][:, o.cols]
        self.y = nansharpe(self.R)
        self.y0 = zerofill_sharpe(self.R)
        self.sel = np.zeros(len(self.E), bool)
        self.sel[o.S] = True
        self.sd = np.nanstd(self.R, axis=0, ddof=1)
        self.s = np.clip(self.s_raw, -WINS, WINS)
        self.ok = np.isfinite(self.s) & np.isfinite(self.y) & np.isfinite(self.sd) & (self.sd > 0)

    def xy(self, x: str = "s") -> tuple[np.ndarray, np.ndarray]:
        v = {"s": self.s, "t": np.clip(self.t, -10, 10)}[x]
        m = self.ok & np.isfinite(v)
        return v[m], self.y[m]


def codes_for(fams: np.ndarray, universe: list[str]) -> np.ndarray:
    pos = {f: i for i, f in enumerate(universe)}
    return np.array([pos[f] for f in fams], dtype=int)


# ============================================================================ the statistic and its lines
def slope_stat(origs: list[SlopeOrigin], x: str = "s") -> dict:
    bs, as_, ns = [], [], []
    for o in origs:
        s, y = o.xy(x)
        b, a = ols(s, y)
        bs.append(float(b[0]))
        as_.append(float(a[0]))
        ns.append(len(s))
    return {"b": float(np.nanmean(bs)), "a": float(np.nanmean(as_)), "b_T": bs, "a_T": as_, "n_T": ns}


def dev_famclus(origs: list[SlopeOrigin], ys: list[np.ndarray] | None, reps: int, rng, x: str = "s") -> np.ndarray:
    """(i) families as clusters across origins: per draw one multiset of families (size = the universe), weights = counts."""
    uni = sorted({f for o in origs for f in o.fam})
    draws = np.stack([np.bincount(rng.integers(len(uni), size=len(uni)), minlength=len(uni)) for _ in range(reps)], axis=1)
    acc = np.zeros(reps)
    cnt = np.zeros(reps)
    b0 = []
    for k, o in enumerate(origs):
        s, y = o.xy(x)
        if ys is not None:
            y = ys[k]
        m = o.ok if x == "s" else o.ok & np.isfinite(o.t)
        c = codes_for(o.fam[m], uni)
        bT = float(ols(s, y)[0][0])
        b0.append(bT)
        bb = wols(s, y, draws[c, :].astype(float))
        f = np.isfinite(bb)
        acc[f] += bb[f] - bT
        cnt[f] += 1
    return acc / np.maximum(cnt, 1)


def dev_perm(origs: list[SlopeOrigin], ys: list[np.ndarray] | None, reps: int, rng, x: str = "s") -> np.ndarray:
    """(ii) within-family permutation of s at each origin (b = 0 by construction); returned centred on its own mean."""
    acc = np.zeros(reps)
    for k, o in enumerate(origs):
        s, y = o.xy(x)
        if ys is not None:
            y = ys[k]
        m = o.ok if x == "s" else o.ok & np.isfinite(o.t)
        c = codes_for(o.fam[m], sorted(set(o.fam[m])))
        acc += ols_S(perm_within(s, c, reps, rng), y) / len(origs)
    return acc - acc.mean()


def dev_origin(bT: list[float], reps: int, rng) -> np.ndarray:
    """(iii) the b_T resampled with replacement (origins as units)."""
    v = np.asarray([b for b in bT if np.isfinite(b)])
    ix = rng.integers(len(v), size=(reps, len(v)))
    return v[ix].mean(1) - v.mean()


def dev_time(origs: list[SlopeOrigin], reps: int, rng, x: str = "s", R_override: list[np.ndarray] | None = None) -> np.ndarray:
    """(iv) stationary block bootstrap (mean 60 days) of each origin's forward rows; b*_T - b_T averaged over origins."""
    acc = np.zeros(reps)
    for k, o in enumerate(origs):
        R = o.R if R_override is None else R_override[k]
        m = o.ok if x == "s" else o.ok & np.isfinite(o.t)
        s = (o.s if x == "s" else np.clip(o.t, -10, 10))[m]
        Rm = R[:, m]
        bT = float(ols(s, nansharpe(Rm))[0][0])
        for r in range(reps):
            ix = B._sb_index(len(Rm), BLOCK, rng)
            y = nansharpe(Rm[ix])
            f = np.isfinite(y)
            acc[r] += (float(ols(s[f], y[f])[0][0]) - bT) / len(origs)
    return acc


def lines_from(b: float, devs: dict[str, np.ndarray], q: float = 0.95) -> dict:
    fam = {}
    for k, v in devs.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        fam[k] = {"q05": float(np.quantile(v, 1 - q)), "q95": float(np.quantile(v, q)), "sd": float(v.std()), "n": int(len(v))}
    hi = b + max(f["q95"] for f in fam.values())
    lo = b + min(f["q05"] for f in fam.values())
    return {"families": fam, "upper": hi, "lower": lo, "widest_up": max(fam, key=lambda k: fam[k]["q95"]),
            "widest_lo": min(fam, key=lambda k: fam[k]["q05"])}


def verdict(L: dict, bound: float = BOUND) -> str:
    if not (np.isfinite(L["upper"]) and np.isfinite(L["lower"])):
        return "inconclusive"
    if L["upper"] < bound:
        return "supports"
    if L["lower"] > bound:
        return "contradicts"
    return "inconclusive"


# ============================================================================ planted worlds
def world_rows(o: SlopeOrigin) -> np.ndarray:
    """Forward rows demeaned per stream (finite rows only), for the planted worlds."""
    with np.errstate(invalid="ignore"):
        return o.R - np.nanmean(o.R, axis=0)[None, :]


def world_draw(o: SlopeOrigin, R0: np.ndarray, b_true: float, rng, a0: float = 0.0, u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One world: rows block-resampled, each stream given a daily mean with Sharpe a0 + b_true x s_i (+ u_i, a persistent
    stream effect unrelated to s: the heterogeneity variant); returns (y, rows)."""
    ix = B._sb_index(len(R0), BLOCK, rng)
    m = np.nan_to_num((a0 + b_true * o.s + (0.0 if u is None else u)) / math.sqrt(PPY) * o.sd, nan=0.0)
    Rw = R0[ix] + m[None, :]
    return nansharpe(Rw), Rw


def world_calib(origs: list[SlopeOrigin], b_true: float, worlds: int, reps: int, rng, tw: dict, q: float = 0.95,
                het: tuple[float, float] | None = None) -> dict:
    """Rule's decisions in planted worlds: in-world (i)-(iii) lines, (iv) from the fixed time-block width `tw` (q05 / q95).

    het = (sd_family, sd_stream): each world also draws persistent effects u_i = u_family + u_stream (Sharpe units, the same
    draw at every origin, unrelated to s), i.e. true dispersion the IS Sharpe does not capture."""
    sids = sorted({s for o in origs for s in o.E})
    fams = sorted({f for o in origs for f in o.fam})
    R0s = [world_rows(o) for o in origs]
    sup = con = 0
    bw, up = [], []
    for _ in range(worlds):
        ys = []
        if het is not None:
            uf = dict(zip(fams, rng.standard_normal(len(fams)) * het[0]))
            us = dict(zip(sids, rng.standard_normal(len(sids)) * het[1]))
        for o, R0 in zip(origs, R0s):
            u = None if het is None else np.array([uf[f] + us[s] for f, s in zip(o.fam, o.E)])
            y, _ = world_draw(o, R0, b_true, rng, u=u)
            yy = y[o.ok]
            ys.append(np.where(np.isfinite(yy), yy, np.nanmean(yy)))
        bT = [float(ols(o.s[o.ok], y)[0][0]) for o, y in zip(origs, ys)]
        b = float(np.nanmean(bT))
        devs = {"famclus": dev_famclus(origs, ys, reps, rng), "perm": dev_perm(origs, ys, reps, rng), "origin": dev_origin(bT, reps, rng)}
        L = lines_from(b, devs, q)
        hi = max(L["upper"], b + tw["q95"])
        lo = min(L["lower"], b + tw["q05"])
        sup += hi < BOUND
        con += lo > BOUND
        bw.append(b)
        up.append(hi)
    return {"b_true": b_true, "supports_rate": sup / worlds, "contradicts_rate": con / worlds, "b_q05": float(np.quantile(bw, 0.05)),
            "b_q50": float(np.median(bw)), "b_q95": float(np.quantile(bw, 0.95)), "upper_median": float(np.median(up)),
            "worlds": worlds, "reps": reps, "q": q}
