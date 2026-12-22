"""BOOKX statistics: 3a stream screen, walk-forward books, controls, correlation structure (registered 509a68d).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookx.book screen     # C ids -> res/screen.json
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookx.book wf         # 72-config grid + H-1..3
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookx.book controls [reps]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookx.book corr       # D-BOOKX-1 + static book
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookx.book freeze     # frozen book for H-BOOKX-F1

Every definition follows the registration (research/hypotheses.yaml block BOOKX). Research only: no orders, no venue
calls, no live paths; reads data/research/bookx/streams.parquet only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from ai_trader.research.bookx import streams as ST

OUT = ST.OUT / "res"
CUT = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2026-12-22")
OOS0 = pd.Timestamp("2021-01-01")
TGT = 0.10 / math.sqrt(365)
LAG = 10
SEED = 20261222
ALLOCS = ("ERF", "ER", "HRP", "MVLW")
RULES = ("R15", "R15s", "R05")
FREQS = ("A", "Q")
UNIVS = ("P", "A", "ALL")
PRIMARY = ("ERF", "R15", "A", "ALL")
DROP = {"U": (), "Ub": ("PORT|ext_carry",), "Uc": ("PORT|ext_carry",)}   # Ub = U' (0300e71); Uc = U'' = U' + XVB (c5755b1)
EXTRA = {"U": False, "Ub": False, "Uc": True}
N_BOOK = 216                                        # 3 universes x 72 configs (addendum c)


# ====================================================================== basic statistics
def nw_t(x: np.ndarray, lag: int = LAG) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_one(t: float, n: int) -> float:
    return float(1 - sst.t.cdf(t, max(n - 1, 1))) if np.isfinite(t) else float("nan")


def sharpe(x: np.ndarray, ppy: float = 365) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan")


def book_stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30 or r.std() == 0:
        return {"days": int(len(r))}
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    yrs = len(r) / 365
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1) if eq.iloc[-1] > 0 else -1.0
    t = nw_t(r.to_numpy())
    mon = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    yr = {str(y): sharpe(g.to_numpy()) for y, g in r.groupby(r.index.year) if len(g) > 30}
    return {"start": str(r.index[0].date()), "end": str(r.index[-1].date()), "days": int(len(r)), "sharpe": sharpe(r.to_numpy()),
            "cagr": cagr, "vol": float(r.std() * math.sqrt(365)), "max_dd": float(dd.min()),
            "calmar": float(cagr / -dd.min()) if dd.min() < 0 else None, "worst_month": float(mon.min()), "nw_t": t,
            "p_one": p_one(t, len(r)), "per_year_sharpe": yr}


def max_dd(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


# ====================================================================== data
def kind_of(meta: pd.DataFrame) -> pd.Series:
    return meta["calendar"].map(lambda c: "monthly" if c == "monthly" else ("weekly" if c == "weekly" else "daily"))


WIN = {"daily": 90, "weekly": 182, "monthly": 730}


def vol_scale(W: pd.DataFrame, kinds: pd.Series) -> pd.DataFrame:
    """Registered ex-ante scaling to 10 % annual vol (trailing W days lagged one day, CMP floors)."""
    out = {}
    for k, win in WIN.items():
        cols = kinds.index[kinds == k]
        if len(cols) == 0:
            continue
        X = W[cols]
        s = X.rolling(win, min_periods=win // 2).std().shift(1)
        med = s.expanding(min_periods=1).median()
        allv = X.expanding(min_periods=win // 2).std().shift(1)
        sf = np.fmax(np.fmax(s, 0.25 * med), 0.5 * allv.fillna(0.0))
        lev = TGT / sf.where(sf > 0)
        out.update({c: (X[c] * lev[c]) for c in cols})
    return pd.DataFrame(out)[W.columns]


class Data:
    def __init__(self, W: pd.DataFrame | None = None, meta: pd.DataFrame | None = None, drop: tuple = (), extra: bool = False):
        if W is None:
            W, meta = ST.load(extra)
        W = W.drop(columns=[c for c in drop if c in W.columns])
        meta = meta.loc[W.columns]
        W = W.loc[:END]
        self.W, self.meta = W, meta
        self.kinds = kind_of(meta)
        self.V = vol_scale(W, self.kinds)
        self.X = W.to_numpy()
        self.idx = W.index
        act = np.isfinite(self.X)
        self.first = np.array([self.idx[np.argmax(a)] if a.any() else pd.NaT for a in act.T])
        self.last = np.array([self.idx[len(a) - 1 - np.argmax(a[::-1])] if a.any() else pd.NaT for a in act.T])
        self.sids = list(W.columns)
        self.fam = meta.loc[self.sids, "family"].to_numpy()
        self.scope = meta.loc[self.sids, "scope"].to_numpy()
        self.Vw = self.V.fillna(0.0).resample("W-SUN").sum()
        self._cache: dict = {}

    def past_stats(self, tau: pd.Timestamp) -> pd.DataFrame:
        if tau in self._cache:
            return self._cache[tau]
        i = self.idx.searchsorted(tau)
        X = self.X[:i]
        rows = []
        for j, sid in enumerate(self.sids):
            x = X[:, j]
            x = x[np.isfinite(x)]
            nz = int((x != 0).sum())
            t = nw_t(x) if nz >= 20 else float("nan")
            tail = X[max(0, i - 730):i, j]
            tail = tail[np.isfinite(tail)]
            rows.append({"sid": sid, "n": len(x), "nz": nz, "t": t, "p": p_one(t, len(x)), "mean": float(x.mean()) if len(x) else np.nan,
                         "sr": sharpe(x) if nz >= 20 else np.nan, "tail_mean": float(tail.mean()) if len(tail) else np.nan})
        df = pd.DataFrame(rows).set_index("sid")
        first = pd.Series(self.first, index=self.sids)
        last = pd.Series(self.last, index=self.sids)
        df["eligible"] = (first <= tau - pd.Timedelta(days=365)) & (last >= tau - pd.Timedelta(days=31)) & (df["nz"] >= 20)
        self._cache[tau] = df
        return df


# ====================================================================== selection and allocation
def taus(freq: str) -> list[pd.Timestamp]:
    t = pd.date_range(OOS0, END, freq="YS" if freq == "A" else "QS")
    return list(t)


def select(D: Data, tau: pd.Timestamp, rule: str, univ: str, exclude_fam: str | None = None) -> list[str]:
    s = D.past_stats(tau)
    ok = s["eligible"] & (s["mean"] > 0)
    ok &= s["p"] < (0.05 if rule == "R05" else 0.15)
    if rule == "R15s":
        ok &= s["tail_mean"] > 0
    scope = pd.Series(D.scope, index=D.sids)
    if univ == "P":
        ok &= scope == "pooled"
    elif univ == "A":
        ok &= scope != "pooled"
    if exclude_fam is not None:
        ok &= pd.Series(D.fam, index=D.sids) != exclude_fam
    return list(s.index[ok])


def hrp_weights(C: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(C))
    sd = np.where(sd > 0, sd, np.nan)
    rho = np.clip(C / np.outer(sd, sd), -1, 1)
    rho = np.nan_to_num(rho, nan=0.0)
    np.fill_diagonal(rho, 1.0)
    n = len(C)
    if n == 1:
        return np.ones(1)
    dist = np.sqrt(np.clip(0.5 * (1 - rho), 0, 1))
    order = leaves_list(linkage(squareform(dist, checks=False), "single"))
    w = np.ones(n)
    clusters = [list(order)]
    var = np.nan_to_num(np.diag(C), nan=1.0)
    var = np.where(var > 0, var, np.nanmedian(var[var > 0]) if (var > 0).any() else 1.0)

    def cvar(ix):
        iv = 1 / var[ix]
        ww = iv / iv.sum()
        return float(ww @ C[np.ix_(ix, ix)] @ ww)

    while clusters:
        nxt = []
        for c in clusters:
            if len(c) <= 1:
                continue
            h = len(c) // 2
            a, b = c[:h], c[h:]
            va, vb = cvar(a), cvar(b)
            al = 1 - va / (va + vb) if (va + vb) > 0 else 0.5
            w[a] *= al
            w[b] *= 1 - al
            nxt += [a, b]
        clusters = nxt
    return w / w.sum()


def ledoit_wolf(X: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage to the scaled identity; X = (T, N) demeaned inside."""
    T, N = X.shape
    X = X - X.mean(0)
    S = X.T @ X / T
    mu = np.trace(S) / N
    d2 = np.sum((S - mu * np.eye(N)) ** 2) / N
    b2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in X) / N / T ** 2
    b2 = min(b2, d2)
    sh = b2 / d2 if d2 > 0 else 1.0
    return sh * mu * np.eye(N) + (1 - sh) * S


def weights(D: Data, sel: list[str], alloc: str, tau: pd.Timestamp) -> pd.Series:
    if not sel:
        return pd.Series(dtype=float)
    if alloc == "ER" or len(sel) == 1:
        return pd.Series(1 / len(sel), index=sel)
    if alloc == "ERF":
        fam = pd.Series(D.fam, index=D.sids)[sel]
        nf = fam.nunique()
        return (1 / nf) / fam.map(fam.value_counts())
    Wk = D.Vw.loc[:tau - pd.Timedelta(days=1), sel].iloc[-156:]
    Wk = Wk.loc[:, sel]
    X = Wk.to_numpy()
    if alloc == "HRP":
        return pd.Series(hrp_weights(np.cov(X.T) if len(sel) > 1 else np.array([[X.var()]])), index=sel)
    S = ledoit_wolf(X)
    mu = 0.5 * X.mean(0)
    if (mu <= 0).all():
        return pd.Series(1 / len(sel), index=sel)
    try:
        w = np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(S, mu, rcond=None)[0]
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return pd.Series(1 / len(sel), index=sel)
    w = w / w.sum()
    for _ in range(50):
        over = w > 0.25
        if not over.any():
            break
        ex = (w[over] - 0.25).sum()
        w[over] = 0.25
        free = ~over & (w > 0)
        if not free.any():
            break
        w[free] += ex * w[free] / w[free].sum()
    return pd.Series(w / w.sum(), index=sel)


def run_wf(D: Data, alloc: str, rule: str, freq: str, univ: str, exclude_fam: str | None = None) -> dict:
    """Returns the raw (un-targeted) and vol-targeted OOS daily books, the best-single book and the selections."""
    T = taus(freq)
    bounds = T + [END + pd.Timedelta(days=1)]
    raw, vt, best = [], [], []
    sels = {}
    prev = pd.Series(dtype=float)
    turn = []
    for k, tau in enumerate(T):
        nxt = bounds[k + 1]
        sel = select(D, tau, rule, univ, exclude_fam)
        w = weights(D, sel, alloc, tau)
        sels[str(tau.date())] = {"n": len(sel), "families": sorted(set(pd.Series(D.fam, index=D.sids)[sel])) if sel else [],
                                 "weights": {s: round(float(v), 5) for s, v in w.items()}}
        allk = prev.index.union(w.index)
        turn.append(float((w.reindex(allk).fillna(0) - prev.reindex(allk).fillna(0)).abs().sum()))
        prev = w
        span = D.V.loc[tau - pd.Timedelta(days=90):nxt - pd.Timedelta(days=1)]
        if len(sel):
            pf = span[w.index].fillna(0.0) @ w.to_numpy()
        else:
            pf = pd.Series(0.0, index=span.index)
        sd = pf.rolling(60, min_periods=20).std().shift(1)
        m = (TGT / sd.where(sd > 0)).clip(upper=4.0).fillna(0.0)
        cur = slice(tau, nxt - pd.Timedelta(days=1))
        raw.append(pf.loc[cur])
        vt.append((pf * m).loc[cur])
        s = D.past_stats(tau)
        if sel:
            b = s.loc[sel, "sr"].idxmax()
            best.append(D.V.loc[cur, b].fillna(0.0))
            sels[str(tau.date())]["best_single"] = b
        else:
            best.append(pd.Series(0.0, index=span.loc[cur].index))
    return {"raw": pd.concat(raw), "vt": pd.concat(vt), "best": pd.concat(best), "sel": sels, "turnover": turn}


def seg(r: pd.Series, s: str) -> pd.Series:
    return r.loc[:CUT - pd.Timedelta(days=1)] if s == "IS" else r.loc[CUT:]


def paired_boot(a: pd.Series, b: pd.Series, reps: int = 2000, block: float = 20.0, seed: int = SEED) -> dict:
    """Stationary block bootstrap of the paired daily series; one-sided p = share of Sharpe differences <= 0."""
    x = pd.concat([a, b], axis=1).dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    obs = sharpe(x[:, 0]) - sharpe(x[:, 1])
    d = np.empty(reps)
    for r in range(reps):
        ix = _sb_index(n, block, rng)
        y = x[ix]
        d[r] = sharpe(y[:, 0]) - sharpe(y[:, 1])
    return {"diff": obs, "p_le0": float((d <= 0).mean()), "n": n, "reps": reps}


def _sb_index(n: int, block: float, rng) -> np.ndarray:
    ix = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        s = rng.integers(n)
        L = rng.geometric(1 / block)
        k = min(L, n - i)
        ix[i:i + k] = (s + np.arange(k)) % n
        i += k
    return ix


def dsr(x: np.ndarray, n_trials: int, var_sr: float) -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe

    return deflated_sharpe(x, n_trials, var_sr, periods=365)


def _js(o):
    if isinstance(o, dict):
        return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(_js(obj), indent=1), encoding="utf-8")


# ====================================================================== C ids: 3a screen
C_GROUPS = {
    "H-BOOKX-C0": lambda m: m["scope"] == "pooled",
    "H-BOOKX-C1": lambda m: (m["family"] == "TRENDSR-FUT") & (m["scope"] == "class"),
    "H-BOOKX-C2": lambda m: (m["family"] == "TRENDSR-FUT") & (m["scope"] == "asset"),
    "H-BOOKX-C3": lambda m: (m["family"] == "TRENDSR-ETF") & (m["scope"] == "class"),
    "H-BOOKX-C4": lambda m: (m["family"] == "XTA-ETF") & (m["scope"] == "asset"),
    "H-BOOKX-C5": lambda m: (m["family"] == "XTA-CFD") & (m["scope"] == "asset"),
    "H-BOOKX-C6": lambda m: (m["family"] == "XTA-CRYPTO") & (m["scope"] == "asset"),
    "H-BOOKX-C7": lambda m: (m["family"] == "WS16-SPEC") & (m["scope"] == "asset"),
    "H-BOOKX-C8": lambda m: m["family"].isin(["OPTX-SHORTVOL", "OPTX-TREND"]),
    "H-BOOKX-C9": lambda m: (m["family"] == "COTX") & (m["scope"] == "class"),
    "H-BOOKX-C10": lambda m: m["family"] == "VOLX",
    "H-BOOKX-C11": lambda m: m["family"] == "XVB",
}


def screen(D: Data | None = None) -> dict:
    D = D or Data(extra=True)
    rows = {}
    for j, sid in enumerate(D.sids):
        x = D.W[sid]
        a, b = x.loc[:CUT - pd.Timedelta(days=1)].dropna(), x.loc[CUT:].dropna()
        t_is = nw_t(a.to_numpy()) if (a != 0).sum() >= 20 else float("nan")
        p_is = p_one(t_is, len(a))
        nb = int((b != 0).sum())
        t_ho = nw_t(b.to_numpy()) if nb >= 20 else float("nan")
        pass_is = bool(np.isfinite(p_is) and p_is < 0.15 and a.mean() > 0)
        if not pass_is:
            cell = "no"
        elif nb < 10:
            cell = "candidate_IS_only"
        else:
            cell = "candidate" if b.mean() > 0 else "fails_HO_sign"
        rows[sid] = {"family": D.fam[j], "scope": D.scope[j], "asset": D.meta.loc[sid, "asset"], "is_days": len(a),
                     "is_bookings": int((a != 0).sum()), "is_sharpe": sharpe(a.to_numpy()), "is_t": t_is, "is_p": p_is,
                     "ho_bookings": nb, "ho_mean": float(b.mean()) if len(b) else None, "ho_sharpe": sharpe(b.to_numpy()) if nb >= 5 else None,
                     "ho_t": t_ho, "ho_p": p_one(t_ho, len(b)) if np.isfinite(t_ho) else None, "cell": cell}
    S = pd.DataFrame(rows).T
    fams = {}
    for hid, f in C_GROUPS.items():
        g = S[f(D.meta.loc[S.index])]
        n = len(g)
        k = int((g["cell"] != "no").sum())
        p_bin = float(sst.binom.sf(k - 1, n, 0.15)) if n else float("nan")
        v_is = "contradicts" if k == 0 else ("supports" if p_bin < 0.15 else "inconclusive")
        ho = g[g["cell"].isin(["candidate", "fails_HO_sign"])]
        m = len(ho)
        kp = int((ho["cell"] == "candidate").sum())
        if m == 0:
            v_ho, p_ho = "inconclusive", None
        else:
            p_up = float(sst.binom.sf(kp - 1, m, 0.5))
            p_dn = float(sst.binom.cdf(kp, m, 0.5))
            v_ho = "supports" if (kp / m > 0.5 and p_up < 0.15) else ("contradicts" if (kp / m < 0.5 and p_dn < 0.15) else "inconclusive")
            p_ho = {"p_up": p_up, "p_down": p_dn}
        fams[hid] = {"n": n, "k_is_pass": k, "expected_null": 0.15 * n, "p_binom": p_bin, "verdict_is": v_is,
                     "ho_cells": m, "ho_same_sign": kp, "ho_binom": p_ho, "verdict_ho": v_ho,
                     "candidates": sorted(g.index[g["cell"] == "candidate"]), "candidates_is_only": sorted(g.index[g["cell"] == "candidate_IS_only"]),
                     "fails_ho_sign": sorted(g.index[g["cell"] == "fails_HO_sign"])}
    out = {"cells": S.to_dict(orient="index"), "families": fams}
    save("screen", out)
    print(json.dumps({h: {k: v for k, v in f.items() if k in ("n", "k_is_pass", "p_binom", "verdict_is", "ho_cells", "ho_same_sign", "verdict_ho")}
                      for h, f in fams.items()}, indent=1, default=str))
    return out


# ====================================================================== walk-forward grid and H-BOOKX-1..3
def wf(var: str = "Ub") -> dict:
    D = Data(drop=DROP[var], extra=EXTRA[var])
    t0 = time.time()
    grid, series = {}, {}
    for a in ALLOCS:
        for r in RULES:
            for f in FREQS:
                for u in UNIVS:
                    res = run_wf(D, a, r, f, u)
                    key = f"{a}|{r}|{f}|{u}"
                    series[key] = res
                    grid[key] = {"vt_IS": book_stats(seg(res["vt"], "IS")), "vt_HO": book_stats(seg(res["vt"], "HO")),
                                 "raw_IS": book_stats(seg(res["raw"], "IS")), "raw_HO": book_stats(seg(res["raw"], "HO")),
                                 "best_IS": book_stats(seg(res["best"], "IS")), "best_HO": book_stats(seg(res["best"], "HO")),
                                 "mean_turnover": float(np.mean(res["turnover"])),
                                 "n_selected": {k: v["n"] for k, v in res["sel"].items()}}
        print(f"alloc {a} done {time.time() - t0:.0f}s", flush=True)
    pk = "|".join(PRIMARY)
    P = series[pk]
    srs = np.array([sharpe(seg(series[k]["vt"], "IS").to_numpy()) / math.sqrt(365) for k in grid])
    var_sr = float(np.nanvar(srs, ddof=1))
    book_dsr = dsr(seg(P["vt"], "IS").to_numpy(), N_BOOK, var_sr)
    # H-2: R15 vs R05 in the primary configuration
    r05 = series["ERF|R05|A|ALL"]
    er15, er05 = series["ERF|R15|A|ALL"], r05
    h2 = {"IS": paired_boot(seg(er15["vt"], "IS"), seg(er05["vt"], "IS")), "HO": paired_boot(seg(er15["vt"], "HO"), seg(er05["vt"], "HO"), seed=SEED + 1),
          "maxdd_R15": max_dd(seg(er15["vt"], "IS")), "maxdd_R05": max_dd(seg(er05["vt"], "IS")),
          "vol_ER_raw_R15": float(seg(series["ER|R15|A|ALL"]["raw"], "IS").std() * math.sqrt(365)),
          "vol_ER_raw_R05": float(seg(series["ER|R05|A|ALL"]["raw"], "IS").std() * math.sqrt(365))}
    # H-3: ALL vs P
    h3 = {"IS": paired_boot(seg(P["vt"], "IS"), seg(series["ERF|R15|A|P"]["vt"], "IS")),
          "HO": paired_boot(seg(P["vt"], "HO"), seg(series["ERF|R15|A|P"]["vt"], "HO"), seed=SEED + 1),
          "A_vs_P_IS": paired_boot(seg(series["ERF|R15|A|A"]["vt"], "IS"), seg(series["ERF|R15|A|P"]["vt"], "IS"), seed=SEED + 2)}
    h1 = {"IS": book_stats(seg(P["vt"], "IS")), "HO": book_stats(seg(P["vt"], "HO")),
          "best_single_IS": book_stats(seg(P["best"], "IS")), "best_single_HO": book_stats(seg(P["best"], "HO")),
          "book_minus_best_IS": paired_boot(seg(P["vt"], "IS"), seg(P["best"], "IS")), "dsr": book_dsr, "var_sr_configs": var_sr,
          "selections": P["sel"]}
    # marginal contribution (leave one family out, primary configuration)
    marg = {}
    base_raw, base_vt = seg(P["raw"], "IS"), seg(P["vt"], "IS")
    fams = sorted(set(f for v in P["sel"].values() for f in v["families"]))
    for fm in fams:
        x = run_wf(D, *PRIMARY[:2], PRIMARY[2], PRIMARY[3], exclude_fam=fm)
        xr, xv = seg(x["raw"], "IS"), seg(x["vt"], "IS")
        marg[fm] = {"sharpe_with": sharpe(base_vt.to_numpy()), "sharpe_without": sharpe(xv.to_numpy()),
                    "d_sharpe": sharpe(base_vt.to_numpy()) - sharpe(xv.to_numpy()),
                    "vol_raw_with": float(base_raw.std() * math.sqrt(365)), "vol_raw_without": float(xr.std() * math.sqrt(365)),
                    "maxdd_with": max_dd(base_vt), "maxdd_without": max_dd(xv),
                    "ho_sharpe_with": sharpe(seg(P["vt"], "HO").to_numpy()), "ho_sharpe_without": sharpe(seg(x["vt"], "HO").to_numpy())}
    out = {"grid": grid, "primary": pk, "H1": h1, "H2": h2, "H3": h3, "marginal": marg}
    out["variant"] = var
    save(f"wf_{var}", out)
    pd.DataFrame({k: v["vt"] for k, v in series.items()}).to_parquet(OUT / f"wf_vt_{var}.parquet")
    pd.DataFrame({k: v["raw"] for k, v in series.items()}).to_parquet(OUT / f"wf_raw_{var}.parquet")
    pd.DataFrame({k: v["best"] for k, v in series.items()}).to_parquet(OUT / f"wf_best_{var}.parquet")
    print(json.dumps(_js({"H1_IS": {k: h1["IS"].get(k) for k in ("sharpe", "nw_t", "p_one", "max_dd", "cagr")},
                          "H1_HO": {k: h1["HO"].get(k) for k in ("sharpe", "nw_t", "p_one")},
                          "best_IS": h1["best_single_IS"].get("sharpe"), "dsr": book_dsr.get("dsr"),
                          "H2": {k: h2[k] for k in ("maxdd_R15", "maxdd_R05", "vol_ER_raw_R15", "vol_ER_raw_R05")}, "H2_IS": h2["IS"], "H3_IS": h3["IS"]}), indent=1))
    return out


# ====================================================================== controls
def _null_data(D: Data, kind: str, rng) -> Data:
    X = D.W.to_numpy().copy()
    act = np.isfinite(X)
    if kind == "C1":
        nz = act & (X != 0)
        mu = np.nanmean(np.where(nz, X, np.nan), axis=0)
        Y = np.where(nz, X - mu, np.where(act, 0.0, np.nan))
        ix = _sb_index(len(Y), 20.0, rng)
        Z = Y[ix]
        Z = np.where(act, np.nan_to_num(Z, nan=0.0), np.nan)
    else:
        q = D.idx.to_period("Q")
        uq, inv = np.unique(q.astype(str), return_inverse=True)
        sg = rng.choice([-1.0, 1.0], size=(len(uq), X.shape[1]))
        Z = X * sg[inv]
    W2 = pd.DataFrame(Z, index=D.idx, columns=D.sids)
    return Data(W2, D.meta)


def controls(reps: int = 200, var: str = "Ub") -> dict:
    D = Data(drop=DROP[var], extra=EXTRA[var])
    obs = {a: sharpe(seg(run_wf(D, a, "R15", "A", "ALL")["vt"], "IS").to_numpy()) for a in ("ERF", "ER")}
    rng = np.random.default_rng(SEED)
    res = {"observed": obs, "reps": reps, "variant": var}
    t0 = time.time()
    for kind in ("C1", "C2"):
        nul = {a: [] for a in obs}
        for r in range(reps):
            N = _null_data(D, kind, rng)
            for a in obs:
                nul[a].append(sharpe(seg(run_wf(N, a, "R15", "A", "ALL")["vt"], "IS").to_numpy()))
            if r % 20 == 0:
                print(kind, r, f"{time.time() - t0:.0f}s", flush=True)
        res[kind] = {a: {"null_mean": float(np.nanmean(v)), "null_p85": float(np.nanpercentile(v, 85)),
                         "null_p95": float(np.nanpercentile(v, 95)), "p_null": float(np.mean(np.array(v) >= obs[a])),
                         "values": [round(float(z), 4) for z in v]} for a, v in nul.items()}
    save(f"controls_{var}", res)
    print(json.dumps({k: ({a: {kk: vv for kk, vv in d.items() if kk != "values"} for a, d in v.items()} if isinstance(v, dict) and k != "observed" else v)
                      for k, v in res.items()}, indent=1, default=str))
    return res


# ====================================================================== D-BOOKX-1: correlation structure + static book
def corr() -> dict:
    D = Data(drop=DROP["Ub"])
    wfres = json.loads((OUT / "wf_Ub.json").read_text(encoding="utf-8"))
    sel = sorted(set(s for v in wfres["H1"]["selections"].values() for s in v["weights"]))
    Vw = D.Vw.loc[OOS0:END]
    fam = pd.Series(D.fam, index=D.sids)
    famw = pd.DataFrame({f: Vw[sel][[s for s in sel if fam[s] == f]].mean(axis=1) for f in sorted(set(fam[sel]))})
    C = famw.corr()
    ewU = D.Vw.loc[OOS0:END].where(D.V.notna().resample("W-SUN").max().loc[OOS0:END]).mean(axis=1)
    worst = ewU <= ewU.quantile(0.10)
    Ct = famw[worst].corr()
    iu = np.triu_indices(len(C), 1)

    def avg(M):
        return float(np.nanmean(M.to_numpy()[iu])) if len(M) > 1 else None

    roll = {}
    X = Vw[sel]
    for end in pd.date_range(OOS0 + pd.Timedelta(days=364), END, freq="QE"):
        w = X.loc[end - pd.Timedelta(days=364):end]
        w = w.loc[:, w.std() > 0]
        if w.shape[1] > 1:
            m = w.corr().to_numpy()
            roll[str(end.date())] = float(np.nanmean(m[np.triu_indices(len(m), 1)]))
    stress = {}
    for name, (a, b) in {"2020-03 covid": ("2020-02-20", "2020-03-31"), "2022-05 luna": ("2022-05-01", "2022-05-31"),
                         "2022-11 ftx": ("2022-11-01", "2022-11-30"), "2008-09..12 gfc": ("2008-09-01", "2008-12-31"),
                         "2025-04 tariff": ("2025-04-01", "2025-04-30")}.items():
        d = D.V.loc[a:b]
        fr = {f: float(d[[s for s in D.sids if fam[s] == f]].fillna(0).mean(axis=1).sum()) for f in sorted(set(fam))
              if d[[s for s in D.sids if fam[s] == f]].notna().any().any()}
        stress[name] = fr
    # static full-sample book (IN-SAMPLE / OPTIMISTIC)
    sc = json.loads((OUT / "screen.json").read_text(encoding="utf-8"))["cells"]
    ssel = [s for s, c in sc.items() if c["cell"] != "no" and s in D.sids]
    w = weights(D, ssel, "ERF", OOS0)
    pf = D.V.loc[OOS0 - pd.Timedelta(days=90):END, w.index].fillna(0.0) @ w.to_numpy()
    sd = pf.rolling(60, min_periods=20).std().shift(1)
    st = (pf * (TGT / sd.where(sd > 0)).clip(upper=4.0).fillna(0.0)).loc[OOS0:]
    out = {"selected_ever": sel, "family_corr": C.round(3).to_dict(), "family_corr_tail": Ct.round(3).to_dict(),
           "avg_pairwise_family_corr": avg(C), "avg_pairwise_family_corr_tail": avg(Ct), "rolling_52w_avg_pairwise_stream_corr": roll,
           "worst_decile_weeks": int(worst.sum()), "stress_window_family_returns_volscaled_sum": stress,
           "static_book": {"label": "IN-SAMPLE / OPTIMISTIC (full-sample IS p<0.15 picks)", "n": len(ssel),
                           "IS": book_stats(seg(st, "IS")), "HO": book_stats(seg(st, "HO"))}}
    save("corr", out)
    print(json.dumps(_js({"avg_corr": out["avg_pairwise_family_corr"], "tail": out["avg_pairwise_family_corr_tail"],
                          "static_IS": out["static_book"]["IS"].get("sharpe"), "static_HO": out["static_book"]["HO"].get("sharpe")}), indent=1))
    return out


def _last_lev(D: Data, s: str) -> float | None:
    r = (D.V[s] / D.W[s]).replace([np.inf, -np.inf], np.nan).dropna()
    return float(r.iloc[-1]) if len(r) else None


def freeze() -> dict:
    D = Data(drop=DROP["Ub"])
    tau = END + pd.Timedelta(days=1)
    sel = select(D, tau, "R15", "ALL")
    w = weights(D, sel, "ERF", tau)
    out = {"as_of": str(END.date()), "config": "|".join(PRIMARY), "n": len(sel),
           "families": pd.Series(D.fam, index=D.sids)[sel].value_counts().to_dict(),
           "weights": {s: float(v) for s, v in w.sort_values(ascending=False).items()},
           "lev_vol_scale_asof": {s: _last_lev(D, s) for s in sel},
           "rule": "weights fixed; each stream vol-scaled ex ante (registered W, floors); book vol target 10 % (trailing 60 d, cap 4)"}
    p = ST.OUT / "forward"
    p.mkdir(parents=True, exist_ok=True)
    (p / "frozen_book.json").write_text(json.dumps(_js(out), indent=1), encoding="utf-8")
    print(json.dumps({"n": out["n"], "families": out["families"]}, indent=1))
    return out


# ====================================================================== verdicts and result rows
DATA = ("BOOKX: 323 persisted daily net streams (data/research/bookx/streams.parquet sha256 54d7badb...; manifest b597f1da...), "
        "src/ai_trader/research/bookx; results data/research/bookx/res")


def verdicts() -> dict:
    sc = json.loads((OUT / "screen.json").read_text(encoding="utf-8"))
    out = {"C": {}, "book": {}}
    for hid, f in sc["families"].items():
        cells = {s: {k: c[k] for k in ("is_sharpe", "is_t", "is_p", "ho_bookings", "ho_sharpe", "cell")}
                 for s, c in sc["cells"].items() if s in set(f["candidates"] + f["candidates_is_only"] + f["fails_ho_sign"])}
        out["C"][hid] = {"IS": (f["verdict_is"], {k: f[k] for k in ("n", "k_is_pass", "expected_null", "p_binom")} | {"passing_cells": cells}),
                         "HO": (f["verdict_ho"], {k: f[k] for k in ("ho_cells", "ho_same_sign", "ho_binom", "candidates", "candidates_is_only", "fails_ho_sign")})}
    vt = {var: pd.read_parquet(OUT / f"wf_vt_{var}.parquet").loc[:CUT - pd.Timedelta(days=1)] for var in ("U", "Ub", "Uc")}
    srs = np.concatenate([(x.mean() / x.std()).to_numpy() for x in vt.values()])
    var144 = float(np.var(srs, ddof=1))                     # cross-config variance over all 216 book trials (addenda b, c)
    for var, suf in (("U", ""), ("Ub", "b"), ("Uc", "c")):
        w = json.loads((OUT / f"wf_{var}.json").read_text(encoding="utf-8"))
        w["H1"]["dsr"] = dsr(vt[var]["|".join(PRIMARY)].to_numpy(), N_BOOK, var144) | {"var_sr_216_configs": var144}
        gsr = (vt[var].mean() / vt[var].std() * math.sqrt(365))
        w["H1"]["grid_summary"] = {"n_configs": int(len(gsr)), "median_is_sharpe": float(gsr.median()), "share_gt0": float((gsr > 0).mean()),
                                   "best_config": str(gsr.idxmax()), "best_is_sharpe": float(gsr.max()),
                                   "best_dsr": dsr(vt[var][gsr.idxmax()].to_numpy(), N_BOOK, var144).get("dsr")}
        cp = OUT / f"controls_{var}.json"
        ctl = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None
        h1 = w["H1"]
        sh, p = h1["IS"]["sharpe"], h1["IS"]["p_one"]
        best = h1["best_single_IS"]["sharpe"]
        c_ok = None
        if ctl:
            c_ok = all(ctl[k]["ERF"]["null_p85"] < sh for k in ("C1", "C2"))
        a, b = (sh > 0 and p < 0.15), (sh > best)
        v_is = "contradicts" if sh <= 0 else ("supports" if (a and b and c_ok) else "inconclusive")
        sho, pho = h1["HO"]["sharpe"], h1["HO"]["p_one"]
        v_ho = "supports" if (sho > 0 and pho < 0.15) else ("contradicts" if (sho < 0 and pho > 0.85) else "inconclusive")
        ctl_s = {k: {kk: vv for kk, vv in ctl[k]["ERF"].items() if kk != "values"} for k in ("C1", "C2")} if ctl else "not run"
        out["book"][f"H-BOOKX-1{suf}"] = {
            "IS": (v_is, {"segment_def": "walk-forward OOS 2021-01-01..2026-06-30", "book": {k: h1["IS"].get(k) for k in ("sharpe", "nw_t", "p_one", "cagr", "vol", "max_dd", "calmar", "worst_month", "per_year_sharpe")},
                          "cond_a_sharpe_gt0_p015": a, "best_single_wf_sharpe": best, "cond_b_beats_best_single": b, "book_minus_best": h1["book_minus_best_IS"],
                          "controls_ERF": ctl_s, "cond_c_beats_nulls_p85": c_ok, "dsr": h1["dsr"], "n_book_trials": N_BOOK,
                          "grid_summary": h1["grid_summary"]}),
            "HO": (v_ho, {"book": {k: h1["HO"].get(k) for k in ("sharpe", "nw_t", "p_one", "cagr", "vol", "max_dd")}, "best_single_HO_sharpe": h1["best_single_HO"].get("sharpe")})}
        h2 = w["H2"]
        d, pl = h2["IS"]["diff"], h2["IS"]["p_le0"]
        ok2 = d > 0 and pl < 0.15 and h2["maxdd_R15"] >= h2["maxdd_R05"] and h2["vol_ER_raw_R15"] <= h2["vol_ER_raw_R05"]
        v2 = "supports" if ok2 else ("contradicts" if (d < 0 and pl > 0.85) else "inconclusive")
        d2, p2 = h2["HO"]["diff"], h2["HO"]["p_le0"]
        v2h = "supports" if (d2 > 0 and p2 < 0.15) else ("contradicts" if (d2 < 0 and p2 > 0.85) else "inconclusive")
        out["book"][f"H-BOOKX-2{suf}"] = {"IS": (v2, h2 | {"marginal_leave_one_family_out": w["marginal"]}), "HO": (v2h, {"HO": h2["HO"]})}
        h3 = w["H3"]
        d, pl = h3["IS"]["diff"], h3["IS"]["p_le0"]
        v3 = "supports" if (d > 0 and pl < 0.15) else ("contradicts" if (d < 0 and pl > 0.85) else "inconclusive")
        d3, p3 = h3["HO"]["diff"], h3["HO"]["p_le0"]
        v3h = "supports" if (d3 > 0 and p3 < 0.15) else ("contradicts" if (d3 < 0 and p3 > 0.85) else "inconclusive")
        out["book"][f"H-BOOKX-3{suf}"] = {"IS": (v3, h3 | {"P_book_IS": w["grid"]["ERF|R15|A|P"]["vt_IS"].get("sharpe"),
                                                          "ALL_book_IS": h1["IS"]["sharpe"], "A_book_IS": w["grid"]["ERF|R15|A|A"]["vt_IS"].get("sharpe")}),
                                          "HO": (v3h, {"HO": h3["HO"]})}
    save("verdicts", out)
    return out


_ADD_NOTE = {**{h: " / addendum 0300e71 (U' = U without PORT|ext_carry)" for h in ("H-BOOKX-1b", "H-BOOKX-2b", "H-BOOKX-3b")},
             **{h: " / addendum c5755b1 (U'' = U' + 7 XVB streams)" for h in ("H-BOOKX-1c", "H-BOOKX-2c", "H-BOOKX-3c", "H-BOOKX-C11")}}


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    v = verdicts()
    for grp in ("C", "book"):
        for hid, d in v[grp].items():
            for segname, segkey in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
                verdict, metrics = d[segkey]
                note = "mechanical verdict per registration 509a68d" + _ADD_NOTE.get(hid, "")
                if grp == "book" and segkey == "IS":
                    note += "; segment = walk-forward OOS (selection on data before each Jan 1)"
                rec(hid, segname, verdict, _js(metrics), note=note, data=DATA)
            rec(hid, "pooled", d["IS"][0] if d["IS"][0] == d["HO"][0] else "inconclusive",
                {"llm_in_sample": d["IS"][0], "clean_holdout": d["HO"][0]}, note="pooled per protocol", data=DATA)
    print(json.dumps({h: (d["IS"][0], d["HO"][0]) for g in v.values() for h, d in g.items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "screen"
    if cmd == "screen":
        screen()
    elif cmd == "wf":
        wf(sys.argv[2] if len(sys.argv) > 2 else "Ub")
    elif cmd == "controls":
        controls(int(sys.argv[2]) if len(sys.argv) > 2 else 200, sys.argv[3] if len(sys.argv) > 3 else "Ub")
    elif cmd == "corr":
        corr()
    elif cmd == "freeze":
        freeze()
    elif cmd == "verdicts":
        print(json.dumps({h: (d["IS"][0], d["HO"][0]) for g in verdicts().values() for h, d in g.items()}, indent=1))
    elif cmd == "record":
        record()
