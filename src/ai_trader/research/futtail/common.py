"""FUTTAIL common layer (block FUTTAIL, registered 11dea6d): paths, segments, the V11 panel and official run, the
monthly correlation / cluster objects, risk units and the 16 ex-ante features, weeks and labels, the book plumbing
(a FUT stream through the frozen BOOKX vol scaling and bookv1 compose), and the statistics (fixed-direction AUC with a
week-block bootstrap, BH, the paired book bootstrap, the TRADE-OFF RULE).

Loaders only read (data/research/* parquet, trendsr cached frames); outputs go to data/research/futtail only.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "futtail"
SEED = 20261227
# sleeve segments
S_IS0, S_IS1, S_HO0, S_HO1 = pd.Timestamp("2005-01-04"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
# book segments
B_IS0, B_IS1, B_HO0, B_HO1 = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
W_IS_END, W_HO0, W_HO_END = pd.Timestamp("2026-06-28"), pd.Timestamp("2026-07-06"), pd.Timestamp("2026-12-20")
SUBPERIODS = (("2005-09", 2005, 2009), ("2010-14", 2010, 2014), ("2015-19", 2015, 2019), ("2020-26H1", 2020, 2026))
FEATURES = ("gross", "exvol", "pcr", "ccr", "kcr", "xcc", "hhi", "topcls", "mature", "sigext", "inprofit", "r4w", "dd", "vix", "dvix", "d2y")
DIRECTION = {f: (-1 if f == "dd" else 1) for f in FEATURES}
CORR_WIN, CORR_MIN, CUT = 252, 126, 0.5
REPS, BLOCK = 4000, 20.0
AUC_REPS, AUC_BLOCK = 2000, 8.0
SR_FLOOR = -0.05


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s:
        raise PermissionError(f"refusing to write {p}")
    return Path(p)


# ====================================================================== V11 panel
def setup():
    """(pre, meta, cls) for the 46 official V11 markets (fastv11.precompute on trendsr futures_frames('cal', 'FS'), base costs)."""
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as R
    from ai_trader.research.v11u import fastv11 as F

    fr, meta0 = R.futures_frames("cal", "FS")
    assert len(fr) == 46, sorted(fr)
    meta = R.set_costs(meta0, "base")
    pre = F.precompute(fr, meta, R.fx_dict(), D.irx())
    cls = np.array([meta[n]["cls"] for n in pre.names])
    return pre, meta, cls


def official_ref() -> pd.Series:
    return pd.read_parquet(ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet")["V11_trendonly"].dropna()


def sharpe(x, ppy: float = 252.0) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


# ====================================================================== correlation months and groups
def month_corr(pre, win: int = CORR_WIN) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """(month_of_session (T,), list of (K, K) correlation matrices per month index, included mask per month (M, K)).
    C_m = sample corr over the CORR_WIN sessions ending at the last session of the previous month (NaN -> 0; markets with
    < CORR_MIN finite returns excluded: identity rows)."""
    d = pre.dates
    ym = (d.year * 12 + d.month).to_numpy()
    uniq, mon = np.unique(ym, return_inverse=True)
    T, K = pre.ret.shape
    mats, incl = [], np.zeros((len(uniq), K), bool)
    first = np.searchsorted(ym, uniq, "left")
    for m in range(len(uniq)):
        hi = first[m]                       # sessions < hi belong to earlier months
        lo = max(0, hi - win)
        Rw = pre.ret[lo:hi]
        Cm = np.eye(K)
        if hi - lo >= CORR_MIN:
            fin = np.isfinite(Rw)
            ok = fin.sum(axis=0) >= CORR_MIN
            X = np.where(fin, Rw, 0.0)[:, ok]
            if ok.sum() >= 2:
                sd = X.std(axis=0, ddof=1)
                good = sd > 0
                idx = np.flatnonzero(ok)[good]
                c = np.corrcoef(X[:, good], rowvar=False)
                Cm[np.ix_(idx, idx)] = c
                incl[m, idx] = True
        mats.append(Cm)
    return mon, mats, incl


def clusters_of(Cm: np.ndarray, incl: np.ndarray, cut: float = CUT) -> np.ndarray:
    """Average-linkage clusters on 1 - |rho| cut at `cut` over included markets; excluded markets are singletons."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    K = len(incl)
    lab = -np.arange(1, K + 1)              # singletons by default (negative ids)
    idx = np.flatnonzero(incl)
    if len(idx) >= 2:
        D = 1.0 - np.abs(Cm[np.ix_(idx, idx)])
        np.fill_diagonal(D, 0.0)
        D = np.clip((D + D.T) / 2, 0.0, None)
        Z = linkage(squareform(D, checks=False), method="average")
        lab[idx] = fcluster(Z, t=cut, criterion="distance")
    elif len(idx) == 1:
        lab[idx] = 1
    return lab


def group_lists(lab: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(lab == g) for g in np.unique(lab)]


class Groups:
    """Per-month correlation and groups (statistical clusters or classes) for the scale hook and the features."""

    def __init__(self, pre, cls: np.ndarray, cut: float = CUT, win: int = CORR_WIN):
        self.mon, self.mats, self.incl = month_corr(pre, win)
        self.cls = cls
        self.cl_groups = [group_lists(clusters_of(self.mats[m], self.incl[m], cut)) for m in range(len(self.mats))]
        cu = np.unique(cls)
        self.k_groups = [np.flatnonzero(cls == c) for c in cu]

    def cap_fn(self, kind: str):
        """scale_fn for the engine: kind 'cluster' (S1) or 'class' (S3)."""
        def fn(t: int, u: np.ndarray):
            m = self.mon[t]
            Cm = self.mats[m]
            groups = self.cl_groups[m] if kind == "cluster" else self.k_groups
            s = np.ones(len(u))
            for g in groups:
                if len(g) < 2:
                    continue
                ug = u[g]
                ss = float(ug @ ug)
                if ss <= 0:
                    continue
                R2 = float(ug @ Cm[np.ix_(g, g)] @ ug)
                if R2 > ss:
                    s[g] = math.sqrt(ss / R2)
            num = float((s * u) @ Cm @ (s * u))
            den = float(u @ Cm @ u)
            ph = math.sqrt(num / den) if den > 0 else 1.0
            return s, ph
        return fn


# ====================================================================== risk units and features
def risk_units(pre, run: dict) -> np.ndarray:
    sig = np.where(np.isfinite(pre.sigma), pre.sigma, 0.0)
    nav = np.asarray(run["nav"], float)
    return run["N"] * sig / nav[:, None]


def daily_structure(pre, run: dict, G: Groups) -> pd.DataFrame:
    """Per-session ex-ante structure from HELD positions: gross, exvol, pcr, ccr, kcr, xcc, hhi, topcls."""
    u = risk_units(pre, run)
    T, K = u.shape
    cls = G.cls
    cu = np.unique(cls)
    out = np.full((T, 8), np.nan)
    for t in range(T):
        ut = u[t]
        uu = float(ut @ ut)
        if uu <= 0:
            continue
        m = G.mon[t]
        Cm = G.mats[m]
        tot = float(ut @ Cm @ ut)
        rc = sum(float(ut[g] @ Cm[np.ix_(g, g)] @ ut[g]) for g in G.cl_groups[m])
        rk = sum(float(ut[g] @ Cm[np.ix_(g, g)] @ ut[g]) for g in G.k_groups)
        a = np.abs(ut)
        sa = a.sum()
        out[t] = (run["gross"][t], math.sqrt(max(tot, 0)), math.sqrt(max(tot, 0) / uu), math.sqrt(max(rc, 0) / uu), math.sqrt(max(rk, 0) / uu),
                  (tot - rk) / uu, float(((a / sa) ** 2).sum()), max(float(a[cls == c].sum()) / sa for c in cu))
    return pd.DataFrame(out, index=pre.dates, columns=["gross", "exvol", "pcr", "ccr", "kcr", "xcc", "hhi", "topcls"])


def age_profit(run: dict, dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(age (T, K) sessions since the sign of N last changed; inprof (T, K) bool cumulative inst P&L since then > 0)."""
    N = run["N"]
    T, K = N.shape
    inst = run["inst"].reindex(dates).fillna(0.0).to_numpy()
    age = np.zeros((T, K))
    cum = np.zeros((T, K))
    sgn_prev = np.zeros(K)
    a = np.zeros(K)
    c = np.zeros(K)
    for t in range(T):
        s = np.sign(N[t])
        ch = s != sgn_prev
        a = np.where(ch, 0.0, a + 1.0)
        # P&L of session t accrues to the position held into t (decided at t-1); reset on change at t
        c = np.where(ch, 0.0, c + inst[t])
        age[t], cum[t] = a, c
        sgn_prev = s
    return age, cum > 0


def fred(series: str) -> pd.DataFrame:
    d = pd.read_parquet(ROOT / "data" / "research" / "macro" / f"{series}.parquet", columns=["obs_date", "value", "effective_ts"])
    d = d.dropna(subset=["value"]).sort_values("effective_ts")
    return d


def fred_asof(d: pd.DataFrame, ts: pd.DatetimeIndex) -> np.ndarray:
    eff = pd.to_datetime(d["effective_ts"]).dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    j = np.searchsorted(eff, pd.DatetimeIndex(ts).to_numpy(), "right") - 1
    v = d["value"].to_numpy(float)
    return np.where(j >= 0, v[np.clip(j, 0, None)], np.nan)


# ====================================================================== weeks
def week_start(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return (idx - pd.to_timedelta(idx.day_of_week, unit="D")).normalize()


def sleeve_weeks(net: pd.Series) -> pd.DataFrame:
    """Monday-indexed sleeve weeks (>= 3 sessions): value, n sessions, seg (IS / HO / ''), t_start (last session index before Monday)."""
    x = net.loc[S_IS0:S_HO1]
    ws = week_start(x.index)
    g = x.groupby(ws)
    w = pd.DataFrame({"v": g.sum(), "n": g.size()})
    w = w[w["n"] >= 3]
    we = w.index + pd.Timedelta(days=6)
    w["seg"] = np.where(we <= W_IS_END, "IS", np.where((w.index >= W_HO0) & (we <= W_HO_END), "HO", ""))
    w = w[(w["seg"] != "") & (w.index > S_IS0)]
    return w


def week_state_index(dates: pd.DatetimeIndex, mondays: pd.DatetimeIndex) -> np.ndarray:
    """Index of the last session strictly before each Monday."""
    return np.searchsorted(dates.to_numpy(), pd.DatetimeIndex(mondays).to_numpy(), "left") - 1


def label_bottom(v: pd.Series, seg: pd.Series, q: float = 0.10) -> tuple[pd.Series, float]:
    thr = float(v[seg == "IS"].quantile(q))
    return v <= thr, thr


# ====================================================================== AUC statistics
def auc(score: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sb_idx(n: int, reps: int, block: float, seed: int) -> np.ndarray:
    from ai_trader.research.volmon import sizing as Z

    return Z.sb_indices(n, reps, block, seed)


def auc_boot(score: np.ndarray, y: np.ndarray, reps: int = AUC_REPS, block: float = AUC_BLOCK, seed: int = SEED) -> dict:
    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    a = auc(s, y)
    if not np.isfinite(a) or len(s) < 20:
        return {"auc": a, "n": int(len(s)), "n_bad": int(y.sum())}
    idx = sb_idx(len(s), reps, block, seed)
    bs = np.array([auc(s[i], y[i]) for i in idx])
    bs = bs[np.isfinite(bs)]
    return {"auc": a, "n": int(len(s)), "n_bad": int(y.sum()), "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))],
            "p_le05": float(np.mean(bs <= 0.5)), "p_ge05": float(np.mean(bs >= 0.5))}


def mw_auc_p(score: np.ndarray, y: np.ndarray) -> dict:
    from scipy.stats import mannwhitneyu

    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return {"auc": float("nan"), "n": int(len(s)), "n_bad": int(y.sum())}
    r = mannwhitneyu(s[y], s[~y], alternative="greater")
    return {"auc": auc(s, y), "n": int(len(s)), "n_bad": int(y.sum()), "p_greater": float(r.pvalue)}


def bh(p: dict[str, float], q: float = 0.10) -> dict[str, float]:
    keys = [k for k, v in p.items() if v is not None and np.isfinite(v)]
    m = len(keys)
    if m == 0:
        return {}
    order = sorted(keys, key=lambda k: p[k])
    qv, prev = {}, 1.0
    for rank in range(m, 0, -1):
        k = order[rank - 1]
        prev = min(prev, p[k] * m / rank)
        qv[k] = float(prev)
    return qv


# ====================================================================== book plumbing
def load_book():
    """(W, V, meta) BOOKX streams and the reconciled v1c compose frame."""
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.metals import book as MB

    W, V, meta = BT.load_v()
    comp = MB.compose_book(V, W, SP.clusters("v1"))
    ref = pd.read_parquet(ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    rc = float((comp["v1c"].reindex(ref.index) - ref["v1c"]).abs().max())
    if not rc < 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    return W, V, meta, comp, rc


def to_calendar(x: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Trading-day sleeve stream -> calendar days 0-filled inside its span (the BOOKX FUT convention), on `index`."""
    x = x.dropna()
    nz = x[x != 0]
    if len(nz):
        x = x.loc[nz.index[0]:]
    idx = pd.date_range(x.index[0], max(x.index[-1], index.max()), freq="D")
    return x.reindex(idx).fillna(0.0).reindex(index)


def book_with_fut(W: pd.DataFrame, V: pd.DataFrame, stream: pd.Series, g: pd.Series | None = None) -> pd.DataFrame:
    """v1c compose with the FUT stream replaced by `stream` (trading days), vol-scaled by the frozen BOOKX rule; with g (calendar
    multipliers on FUT) also the overlay book (raw L, M, e)."""
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as B

    raw = to_calendar(stream, W.index)
    W2, V2 = W.copy(), V.copy()
    W2[SP.FUT] = raw
    V2[SP.FUT] = B.vol_scale(raw.to_frame("x"), pd.Series("daily", index=["x"]))["x"]
    G = None if g is None else pd.DataFrame({SP.FUT: g.reindex(W.index).fillna(1.0)})
    bk = SP.compose(V2, SP.clusters("v1"), crypto_cap=SP.CRYPTO_CAP, g=G, notional=("CARRY",), raw=W2)
    bk["v1c"] = bk["book"] - bk["contrib_CARRY"]
    if g is not None:
        bk["v1c_ov"] = bk["book_ov"] - bk["contrib_CARRY_ov"]
    bk["fut_scale"] = (V2[SP.FUT] / W2[SP.FUT].where(W2[SP.FUT] != 0)).ffill()
    return bk


# ====================================================================== book / sleeve comparison and the trade-off rule
def stats_of(x: np.ndarray, ppy: float) -> dict:
    from ai_trader.research.volmon import sizing as Z

    return {"sharpe": sharpe(x, ppy), "es5": Z.es(x, 0.05), "mdd": Z.max_dd_comp(x), "mean_ann": float(np.mean(x) * ppy),
            "vol_ann": float(np.std(x, ddof=1) * math.sqrt(ppy))}


def paired_cmp(x: np.ndarray, y: np.ndarray, idx: np.ndarray, ppy: float) -> dict:
    """Paired stationary bootstrap of dSR, dES5, dMDD (x - y); one-sided percentile p as volmon.sizing.paired."""
    from ai_trader.research.volmon import sizing as Z

    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = {"dSR": sharpe(x, ppy) - sharpe(y, ppy), "dES5": Z.es(x, 0.05) - Z.es(y, 0.05), "dMDD": Z.max_dd_comp(x) - Z.max_dd_comp(y)}
    ds, de = np.empty(len(idx)), np.empty(len(idx))
    for r, i in enumerate(idx):
        a, b = x[i], y[i]
        ds[r] = sharpe(a, ppy) - sharpe(b, ppy)
        de[r] = Z.es(a, 0.05) - Z.es(b, 0.05)
    return {**obs, "dSR_ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))], "p_sr_le0": float(np.mean(ds <= 0)),
            "p_sr_ge0": float(np.mean(ds >= 0)), "dES5_ci90": [float(np.quantile(de, 0.05)), float(np.quantile(de, 0.95))],
            "p_es_ge0": float(np.mean(de >= 0)), "p_es_le0": float(np.mean(de <= 0)), "corr": float(np.corrcoef(x, y)[0, 1]),
            "x": stats_of(x, ppy), "y": stats_of(y, ppy)}


def size_cut(x: np.ndarray, y: np.ndarray) -> dict:
    from ai_trader.research.volmon import sizing as Z

    k = float(np.mean(x) / np.mean(y)) if np.mean(y) != 0 else float("nan")
    yk = (k if (np.isfinite(k) and k < 1) else 1.0) * y
    return {"k": k, "es5_x": Z.es(x), "es5_cut": Z.es(yk), "mdd_x": Z.max_dd_comp(x), "mdd_cut": Z.max_dd_comp(yk),
            "beats_cut": bool(Z.es(x) < Z.es(yk) and Z.max_dd_comp(x) < Z.max_dd_comp(yk))}


def tradeoff(cis: dict, cho: dict, uni_is: dict, cut_is: dict, prand_sr: float, prand_es: float, alpha: float = 0.15) -> dict:
    """The registered TRADE-OFF RULE. cis / cho = paired_cmp of X vs base (IS / HO); uni_is = paired_cmp of P-UNI vs base (IS);
    cut_is = size_cut(X, base) IS; prand_* = random-date placebo p values."""
    sharpe_route = bool(cis["dSR"] > 0 and cis["p_sr_le0"] < alpha and cho["dSR"] > 0 and cis["dSR"] > uni_is["dSR"] and prand_sr < alpha)
    beats_uni = bool(cis["x"]["es5"] < uni_is["x"]["es5"] and cis["x"]["mdd"] < uni_is["x"]["mdd"])
    tail_route = bool(cis["dES5"] < 0 and cis["p_es_ge0"] < alpha and cis["dMDD"] <= 0 and cho["dES5"] < 0 and cis["dSR"] >= SR_FLOOR
                      and beats_uni and cut_is["beats_cut"] and prand_es < alpha)
    contra = bool(cis["dSR"] < 0 and cis["p_sr_ge0"] < alpha and cho["dSR"] < 0 and not tail_route)
    v = "supports" if (sharpe_route or tail_route) else ("contradicts" if contra else "inconclusive")
    seg_is = ("supports" if ((cis["dSR"] > 0 and cis["p_sr_le0"] < alpha) or (cis["dES5"] < 0 and cis["p_es_ge0"] < alpha and cis["dSR"] >= SR_FLOOR))
              else ("contradicts" if (cis["dSR"] < 0 and cis["p_sr_ge0"] < alpha) else "inconclusive"))
    seg_ho = ("supports" if ((cho["dSR"] > 0 and cho["p_sr_le0"] < alpha) or (cho["dES5"] < 0 and cho["p_es_ge0"] < alpha))
              else ("contradicts" if (cho["dSR"] < 0 and cho["p_sr_ge0"] < alpha) else "inconclusive"))
    strict = bool((sharpe_route and cis["p_sr_le0"] < 0.05 and cho["p_sr_le0"] < 0.05) or (tail_route and cis["p_es_ge0"] < 0.05 and cho["p_es_ge0"] < 0.05))
    return {"verdict": v, "llm_in_sample": seg_is, "clean_holdout": seg_ho, "sharpe_route": sharpe_route, "tail_route": tail_route,
            "beats_uni_tail": beats_uni, "beats_plain_cut": bool(cut_is["beats_cut"]), "tier3a": bool(sharpe_route or tail_route), "strict": strict,
            "p_for_bh": float(min(1.0, 2 * min(cis["p_sr_le0"], cis["p_es_ge0"])))}
