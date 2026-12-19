"""FUNDX-M: point-in-time US macro state, compression (hierarchical clustering + block PCA), scenarios, persistence,
scenario-conditional factor / industry / signal returns, and the current scenario read.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_macro run

Registered: research/hypotheses_pending/FUNDX.yaml (H-FUNDX-M1..M9). Every variable at month-end D uses only rows with
knowledge_date <= D (vintage values where the scanner holds ALFRED vintages, release-lag-dated latest values otherwise).
Block loadings are refit each December on data <= D; scores are expanding-window z-scores (min 60 months).
Ken French factor / industry returns are used only as realised outcomes of the month after D.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ai_trader.research.fundx_data import OUT, RAW
from ai_trader.research.fundx_signals import holm, nw_t

START = date(1960, 1, 31)
CLUSTER_END = date(2005, 12, 31)      # variable blocks are fixed on data up to here (no full-sample look-ahead)
MIN_Z = 60
ROLL = 120                            # FUNDX-A1: rolling 120-month window for scenario z-scores (min MIN_Z)
HOLDOUT_D = date(2026, 6, 30)         # D >= this -> outcome month starts in the clean holdout
VARS = {
    # name: (series, transform, block hint)
    "g_ip": ("fred:INDPRO", "yoy", "growth"),
    "g_pay": ("fred:PAYEMS", "ann6", "growth"),
    "g_ur": ("fred:UNRATE", "neg_d12", "growth"),
    "g_cfnai": ("fred:CFNAIMA3", "level", "growth"),
    "g_rs": ("fred:RRSFS", "yoy", "growth"),
    "i_cpi": ("fred:CPIAUCSL", "yoy", "inflation"),
    "i_core6": ("fred:CPILFESL", "ann6", "inflation"),
    "i_pce": ("fred:PCEPILFE", "yoy", "inflation"),
    "i_mich": ("fred:MICH", "level", "inflation"),
    "r_ff12": ("cb:fed_policy", "d12", "rates"),
    "r_2y12": ("fred:DGS2", "d12", "rates"),
    "r_slope": ("fred:DGS10-DGS3MO", "level", "rates"),
    "c_baa": ("fred:BAA10Y", "level", "credit"),
    "c_nfci": ("fred:NFCI", "level", "credit"),
    "c_stl": ("fred:STLFSI4", "level", "credit"),
    "u_neer": ("bis:WS_EER.M.N.B.US", "yoy", "usd"),
    "o_wti": ("fred:DCOILWTICO", "yoy", "oil"),
}
QSTATES = ["Goldilocks", "Overheat", "Stagflation", "Slowdown"]
FF_FACT = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
FF_IND = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]


# ------------------------------------------------------------------ PIT series


def month_end(y: int, m: int) -> date:
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return nxt - timedelta(days=1)


def month_ends(d0: date, d1: date) -> list[date]:
    out, y, m = [], d0.year, d0.month
    while True:
        d = month_end(y, m)
        if d > d1:
            break
        if d >= d0:
            out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


class PIT:
    """Point-in-time accessor over the scanner macro observations (vintages kept)."""

    def __init__(self) -> None:
        obs = pl.read_parquet(RAW / "macro_obs.parquet").select("series_id", "date", "value", "knowledge_date", "knowledge_date_estimated")
        obs = obs.filter(pl.col("value").is_finite())
        # Series with real ALFRED vintages also carry release-lag-estimated rows holding the LATEST vintage (often on a
        # different index base, e.g. CPI 1967=100 vs 1982-84=100). Never mix them within one as-of date: at D use the
        # real vintages if any is known by D, else the estimated rows (revision look-ahead, stated).
        self.s: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.est: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for (sid, est), g in obs.group_by(["series_id", "knowledge_date_estimated"]):
            g = g.sort("knowledge_date", "date")
            arr = (np.array(g["date"].to_list(), dtype="datetime64[D]"), np.array(g["knowledge_date"].to_list(), dtype="datetime64[D]"),
                   g["value"].to_numpy().astype(float))
            (self.est if est else self.s)[sid] = arr
        for sid, arr in self.est.items():
            if sid not in self.s:
                self.s[sid] = arr
        cb = pl.read_parquet(RAW / "cb_rates.parquet").select("date", "policy_rate").drop_nulls().sort("date")
        d = np.array(cb["date"].to_list(), dtype="datetime64[D]")
        self.s["cb:fed_policy"] = (d, d + 1, cb["policy_rate"].to_numpy().astype(float))
        self.est.pop("cb:fed_policy", None)

    def series_asof(self, sid: str, D: date) -> tuple[np.ndarray, np.ndarray]:
        """(obs dates, values) known at D: latest vintage per observation date."""
        dt, kd, v = self.s[sid]
        m = kd <= np.datetime64(D, "D")
        # real vintages only when they cover >= 24 observation dates known by D (a few stray vintage rows on a
        # latest-only series, e.g. WTI, must not replace its history)
        if sid in self.est and self.est[sid] is not self.s[sid] and len(np.unique(dt[m])) < 24:
            dt, kd, v = self.est[sid]
            m = kd <= np.datetime64(D, "D")
        if not m.any():
            return np.array([], dtype="datetime64[D]"), np.array([])
        dt, v = dt[m], v[m]
        # rows are sorted by knowledge_date: keep the last row per obs date
        order = np.lexsort((np.arange(len(dt)), dt))
        dt, v = dt[order], v[order]
        last = np.r_[dt[1:] != dt[:-1], True]
        return dt[last], v[last]

    def monthly_asof(self, sid: str, D: date) -> tuple[np.ndarray, np.ndarray]:
        """Known-at-D series collapsed to calendar months (last observation of each month)."""
        if "-" in sid.split(":", 1)[1]:
            a, b = sid.split(":", 1)[1].split("-")
            da, va = self.monthly_asof(f"fred:{a}", D)
            db, vb = self.monthly_asof(f"fred:{b}", D)
            common = np.intersect1d(da, db)
            return common, va[np.searchsorted(da, common)] - vb[np.searchsorted(db, common)]
        dt, v = self.series_asof(sid, D)
        if len(dt) == 0:
            return dt, v
        mo = dt.astype("datetime64[M]")
        last = np.r_[mo[1:] != mo[:-1], True]
        return mo[last], v[last]


def transform(mo: np.ndarray, v: np.ndarray, how: str) -> float:
    """Latest transformed reading from a monthly series (last month known)."""
    if len(v) == 0:
        return float("nan")
    i = len(v) - 1

    def at(tgt) -> float:
        j = np.searchsorted(mo, tgt)
        return v[j] if j < len(mo) and mo[j] == tgt else float("nan")

    def back(k: int) -> float:
        tgt = mo[i] - np.timedelta64(k, "M")
        x0 = at(tgt)
        if np.isfinite(x0):
            return x0
        # a month never published (e.g. the Oct-2025 shutdown CPI / payroll gap): mean of the two neighbours
        a_, b_ = at(tgt - np.timedelta64(1, "M")), at(tgt + np.timedelta64(1, "M"))
        return float((a_ + b_) / 2) if np.isfinite(a_) and np.isfinite(b_) else float("nan")
    x = v[i]
    if how == "level":
        return float(x)
    if how == "yoy":
        b = back(12)
        return float(100 * math.log(x / b)) if b and b > 0 and x > 0 else float("nan")
    if how == "ann6":
        b = back(6)
        return float(200 * math.log(x / b)) if b and b > 0 and x > 0 else float("nan")
    if how == "d12":
        return float(x - back(12))
    if how == "neg_d12":
        return float(-(x - back(12)))
    raise ValueError(how)


def build_state(d1: date | None = None) -> pl.DataFrame:
    pit = PIT()
    d1 = d1 or date(2026, 11, 30)
    Ds = month_ends(START, d1)
    if Ds and Ds[-1] < d1:
        Ds.append(d1)                                       # partial month: state as of d1 itself (current read)
    rows = []
    for D in Ds:
        r = {"D": D}
        for name, (sid, how, _) in VARS.items():
            mo, v = pit.monthly_asof(sid, D)
            stale = len(mo) and (np.datetime64(D, "M") - mo[-1]).astype(int) > 4
            x = float("nan") if (len(mo) == 0 or stale) else transform(mo, v, how)
            # implausible readings from vintage-base splices (e.g. CPI yoy 114 % in 1971-06): dropped
            r[name] = float("nan") if (name != "o_wti" and abs(x) > 40) else x
        rows.append(r)
    return pl.DataFrame(rows)


# ------------------------------------------------------------------ diagnostics and compression


def adf_kpss(x: np.ndarray) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss
    x = x[np.isfinite(x)]
    if len(x) < 60:
        return {"n": len(x)}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(x, autolag="AIC")[1]
        k = kpss(x, regression="c", nlags="auto")[1]
    return {"n": len(x), "adf_p": float(a), "kpss_p": float(k), "stationary": bool(a < 0.05 and k > 0.05)}


def vif_cond(X: np.ndarray) -> dict:
    X = X[np.all(np.isfinite(X), axis=1)]
    Z = (X - X.mean(0)) / X.std(0)
    c = np.corrcoef(Z, rowvar=False)
    vif = np.diag(np.linalg.inv(c))
    return {"n": len(Z), "vif_max": float(vif.max()), "vif_median": float(np.median(vif)), "cond": float(np.linalg.cond(Z))}


def clusters(state: pl.DataFrame, cut: float = 0.5) -> dict[str, list[str]]:
    sub = state.filter(pl.col("D") <= CLUSTER_END).select(list(VARS)).to_pandas()
    c = np.nan_to_num(sub.corr(min_periods=60).to_numpy(), nan=0.0)   # pairwise-complete (series start at different dates)
    dist = 1 - np.abs(c)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    lab = fcluster(Z, t=cut, criterion="distance")
    out: dict[int, list[str]] = {}
    for v, l_ in zip(VARS, lab, strict=True):
        out.setdefault(int(l_), []).append(v)
    # name each cluster after the majority block hint of its members
    named = {}
    for members in out.values():
        hints = [VARS[m][2] for m in members]
        nm = max(set(hints), key=hints.count)
        k, base = nm, nm
        i = 2
        while k in named:
            k = f"{base}{i}"
            i += 1
        named[k] = members
    return named


ANCHOR = {"growth": "g_ip", "inflation": "i_cpi", "rates": "r_ff12", "credit": "c_baa", "usd": "u_neer", "oil": "o_wti", "stress": "c_baa"}
STRESS = ["c_baa", "c_nfci", "c_stl"]      # registered credit / stress variables: fixed composite for R (risk-off)


def block_scores(state: pl.DataFrame, blocks: dict[str, list[str]]) -> pl.DataFrame:
    """Expanding-window standardised variables -> block PC1 (loadings refit each December on data <= D) -> rolling z.

    The data-driven clusters may merge credit into the growth (cycle) block; R is always defined on the fixed registered
    credit / stress composite STRESS (its own PC1), added here as block 'stress'."""
    blocks = dict(blocks) | {"stress": STRESS}
    Ds = state["D"].to_list()
    X = state.select(list(VARS)).to_numpy()
    n = len(Ds)
    names = list(VARS)
    Zx = np.full_like(X, np.nan)
    for j in range(X.shape[1]):
        for i in range(n):
            h = X[: i + 1, j]
            h = h[np.isfinite(h)]
            if len(h) >= 36 and np.isfinite(X[i, j]):
                Zx[i, j] = (X[i, j] - h.mean()) / (h.std() + 1e-12)
    raw = {b: np.full(n, np.nan) for b in blocks}
    load_hist = {}
    for b, members in blocks.items():
        idx = [names.index(m) for m in members]
        anchor = ANCHOR.get(b.rstrip("0123456789"), members[0])
        a_i = members.index(anchor) if anchor in members else 0
        w = None
        for i in range(n):
            D = Ds[i]
            if w is None or D.month == 12:
                hist = Zx[: i + 1][:, idx]
                avail = np.isfinite(hist).sum(0) >= 36            # members with >= 36 months of history at D
                if avail.any():
                    sub = hist[:, avail]
                    ok = np.all(np.isfinite(sub), axis=1)
                    if ok.sum() >= 36:
                        w = np.zeros(len(idx))
                        if avail.sum() == 1:
                            w[avail] = 1.0
                        else:
                            ev, evec = np.linalg.eigh(np.cov(sub[ok], rowvar=False))
                            w[avail] = evec[:, -1]
                        ref = a_i if avail[a_i] else int(np.argmax(np.abs(w)))
                        if w[ref] < 0:
                            w = -w
                        load_hist[(b, str(D))] = w.tolist()
            if w is None:
                continue
            x = Zx[i, idx]
            okx = np.isfinite(x) & (w != 0)
            if okx.sum() >= max(1, (w != 0).sum() // 2) and (w[okx] ** 2).sum() > 0:
                raw[b][i] = float(x[okx] @ w[okx] / math.sqrt((w[okx] ** 2).sum()))
    out = {"D": Ds}
    for b in blocks:
        out[f"z_{b}"] = roll_z(raw[b], ROLL)               # primary (FUNDX-A1)
        out[f"ze_{b}"] = roll_z(raw[b], None)              # registered original: expanding window
    last = {b: v for (b, d), v in load_hist.items()}
    df = pl.DataFrame(out)
    df = df.with_columns(pl.lit(json.dumps(last)).alias("_loadings"))
    return df


def roll_z(s: np.ndarray, window: int | None) -> np.ndarray:
    """z-score of s[i] against s over the trailing `window` months (None = expanding), min MIN_Z finite values."""
    n = len(s)
    z = np.full(n, np.nan)
    for i in range(n):
        h = s[: i + 1] if window is None else s[max(0, i + 1 - window): i + 1]
        h = h[np.isfinite(h)]
        if len(h) >= MIN_Z and np.isfinite(s[i]):
            z[i] = (s[i] - h.mean()) / (h.std() + 1e-12)
    return z


def quadrant(g: float, i: float) -> str | None:
    if not (np.isfinite(g) and np.isfinite(i)):
        return None
    return "Goldilocks" if g >= 0 and i < 0 else "Overheat" if g >= 0 else "Stagflation" if i >= 0 else "Slowdown"


def scenarios(bs: pl.DataFrame, state: pl.DataFrame) -> pl.DataFrame:
    cyc = pl.read_parquet(RAW / "cb_cycle.parquet").select("date", "phase").sort("date")
    cd = np.array(cyc["date"].to_list(), dtype="datetime64[D]")
    ph = cyc["phase"].to_list()
    gz, iz = bs["z_growth"].to_numpy(), bs["z_inflation"].to_numpy()
    cz = bs["z_stress"].to_numpy()
    q = [quadrant(g, i) for g, i in zip(gz, iz, strict=True)]
    q_exp = [quadrant(g, i) for g, i in zip(bs["ze_growth"].to_numpy(), bs["ze_inflation"].to_numpy(), strict=True)]
    phase = []
    for D in bs["D"].to_list():
        j = np.searchsorted(cd, np.datetime64(D, "D"), side="right") - 1
        p = ph[j] if j >= 0 else None
        phase.append({"cutting": "easing", "hiking": "tightening"}.get(p, "hold") if p else None)
    oz = roll_z(state["o_wti"].to_numpy(), ROLL)
    shock = [bool(x > 1.5) if np.isfinite(x) else None for x in oz]
    risk = [bool(c > 1) if np.isfinite(c) else None for c in cz]
    return bs.select("D", *[c for c in bs.columns if c.startswith(("z_", "ze_"))]).with_columns(
        pl.Series("Q", q, dtype=pl.Utf8), pl.Series("Q_exp", q_exp, dtype=pl.Utf8), pl.Series("C", phase, dtype=pl.Utf8), pl.Series("E", shock, dtype=pl.Boolean),
        pl.Series("R", risk, dtype=pl.Boolean))


def transitions(lab: list, states: list) -> dict:
    idx = {s: i for i, s in enumerate(states)}
    T = np.zeros((len(states), len(states)))
    for a, b in zip(lab[:-1], lab[1:], strict=True):
        if a in idx and b in idx:
            T[idx[a], idx[b]] += 1
    P = T / np.maximum(T.sum(1, keepdims=True), 1)
    return {"counts": T.tolist(), "P": P.tolist(), "stay": {s: float(P[idx[s], idx[s]]) for s in states},
            "months": {s: int(T[idx[s]].sum()) for s in states},
            "exp_duration_m": {s: float(1 / (1 - P[idx[s], idx[s]])) if P[idx[s], idx[s]] < 1 else float("inf") for s in states}}


def boot_stay(lab: list, states: list, block: int = 12, B: int = 1000, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    n = len(lab)
    out = {s: [] for s in states}
    for _ in range(B):
        starts = rng.integers(0, n - block, size=n // block + 1)
        seq = []
        for s0 in starts:
            seq.extend(lab[s0:s0 + block] + [None])        # break transitions between blocks
        tr = transitions(seq, states)
        for s in states:
            if tr["months"][s] > 0:
                out[s].append(tr["stay"][s])
    return {s: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] if v else [float("nan")] * 2 for s, v in out.items()}


# ------------------------------------------------------------------ outcomes


def french() -> pl.DataFrame:
    f = pl.read_parquet(RAW / "french_monthly.parquet")
    f = f.with_columns(pl.col("yyyymm").map_elements(lambda x: month_end(x // 100, x % 100), return_dtype=pl.Date).alias("M"))
    for ind in FF_IND:
        f = f.with_columns((pl.col(ind) - pl.col("RF")).alias(f"x_{ind}"), (pl.col(ind) - pl.col("RF") - pl.col("Mkt-RF")).alias(f"a_{ind}"))
    return f


def hac(y: np.ndarray, x: np.ndarray, lags: int = 3) -> tuple[float, float, int]:
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 12 or np.std(x[ok]) == 0:
        return float("nan"), float("nan"), int(ok.sum())
    fit = sm.OLS(y[ok], sm.add_constant(x[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.params[1]), float(fit.tvalues[1]), int(ok.sum())


def hmm_challenger(sc: pl.DataFrame, zcols: list[str]) -> pl.DataFrame:
    """3-state Gaussian HMM on block z-scores, refit each December on data <= D, filtered (forward) probabilities."""
    from hmmlearn.hmm import GaussianHMM
    X = sc.select(zcols).to_numpy()
    Ds = sc["D"].to_list()
    ok = np.all(np.isfinite(X), axis=1)
    first = int(np.argmax(ok))
    probs = np.full((len(Ds), 3), np.nan)
    model = None
    for i in range(first, len(Ds)):
        if not ok[i]:
            continue
        if model is None or (Ds[i].month == 12 and i - first >= 60):
            if i - first < 60:
                continue
            m = GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, random_state=11)
            m.fit(X[first:i + 1][ok[first:i + 1]])
            # order states by growth-block mean (0 = weakest)
            g = zcols.index("z_growth")
            order = np.argsort(m.means_[:, g])
            model = (m, order)
        m, order = model
        Xi = X[first:i + 1][ok[first:i + 1]]
        # filtered probability at i: forward pass only
        logp = m._compute_log_likelihood(Xi)
        a = np.log(m.startprob_ + 1e-300) + logp[0]
        la = np.log(m.transmat_ + 1e-300)
        for t in range(1, len(Xi)):
            a = logp[t] + np.logaddexp.reduce(a[:, None] + la, axis=0)
        p = np.exp(a - np.logaddexp.reduce(a))
        probs[i] = p[order]
    return pl.DataFrame({"D": Ds, "hmm_p_weak": probs[:, 0], "hmm_p_mid": probs[:, 1], "hmm_p_strong": probs[:, 2]})


def run() -> dict:
    state = build_state()
    state.write_parquet(OUT / "macro_state.parquet")
    res: dict = {"stationarity": {v: adf_kpss(state[v].to_numpy()) for v in VARS}}
    blocks = clusters(state)
    res["blocks"] = blocks
    # global factor count on the common sample
    Xc = state.filter(pl.col("D") >= date(1995, 1, 1)).select(list(VARS)).to_numpy()
    Xc = Xc[np.all(np.isfinite(Xc), axis=1)]
    Zc = (Xc - Xc.mean(0)) / Xc.std(0)
    ev = np.linalg.eigvalsh(np.corrcoef(Zc, rowvar=False))[::-1]
    rng = np.random.default_rng(0)
    null = np.array([np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(Zc.shape), rowvar=False))[::-1] for _ in range(200)])
    res["pca"] = {"eigen": ev.tolist(), "explained": (ev / ev.sum()).tolist(), "parallel_analysis_k": int((ev > np.percentile(null, 95, axis=0)).sum())}
    try:
        from ai_trader.research.macrosp_data import bai_ng_icp2
        res["pca"]["bai_ng_icp2"] = int(bai_ng_icp2(Zc, rmax=8))
    except Exception as e:  # noqa: BLE001
        res["pca"]["bai_ng_icp2"] = f"n/a ({e!r})"
    bs = block_scores(state, blocks)
    zcols = [c for c in bs.columns if c.startswith("z_")]
    zecols = [c for c in bs.columns if c.startswith("ze_")]
    res["vif_raw"] = vif_cond(Xc)
    res["vif_blocks"] = vif_cond(bs.filter(pl.col("D") >= date(1995, 1, 1)).select(zcols).to_numpy())
    res["loadings_last"] = json.loads(bs["_loadings"][0])
    sc = scenarios(bs.drop("_loadings"), state)
    hmm = hmm_challenger(sc, zcols)
    sc = sc.join(hmm, on="D", how="left")
    sc.write_parquet(OUT / "scenarios.parquet")
    # persistence
    pers = {}
    for k, states in (("Q", QSTATES), ("Q_exp", QSTATES), ("C", ["easing", "tightening", "hold"]), ("E", [True, False]), ("R", [True, False])):
        lab = sc.filter(pl.col("D") < HOLDOUT_D)[k].to_list()
        tr = transitions(lab, states)
        tr["boot90"] = boot_stay(lab, states)
        pers[k] = tr
    res["persistence"] = json.loads(json.dumps(pers, default=str))
    # outcomes: month after D
    ff = french()
    ffd = {m: i for i, m in enumerate(ff["M"].to_list())}
    nxt = [month_end(D.year + (D.month == 12), D.month % 12 + 1) for D in sc["D"].to_list()]
    take = [ffd.get(m) for m in nxt]
    cols = FF_FACT + [f"x_{i}" for i in FF_IND] + [f"a_{i}" for i in FF_IND]
    outc = {c: np.array([ff[c][t] if t is not None else np.nan for t in take]) for c in cols}
    Dn = np.array(sc["D"].to_list())
    ins = np.array([d < HOLDOUT_D for d in sc["D"].to_list()])
    hol = ~ins
    Q = np.array(sc["Q"].to_list(), dtype=object)
    C = np.array(sc["C"].to_list(), dtype=object)
    E = np.array(sc["E"].to_list(), dtype=object)
    R = np.array(sc["R"].to_list(), dtype=object)
    # conditional means tables (in-sample)
    tables = {}
    for name, lab, states in (("Q", Q, QSTATES), ("C", C, ["easing", "tightening", "hold"]), ("E", E, [True, False]), ("R", R, [True, False])):
        t = {}
        for s in states:
            m_ = ins & (lab == s)
            t[str(s)] = {"months": int(m_.sum())}
            for c in cols:
                mm, tt, n = nw_t(outc[c][m_], 3)
                t[str(s)][c] = {"mean": mm, "t": tt}
        tables[name] = t
    res["conditional"] = tables
    # registered hypotheses M1..M7
    infl_up = np.isin(Q, ["Overheat", "Stagflation"]).astype(float)
    grow_dn = np.isin(Q, ["Stagflation", "Slowdown"]).astype(float)
    qok = np.array([x is not None for x in Q])
    defensive = (outc["x_Utils"] + outc["x_NoDur"] + outc["x_Hlth"]) / 3 - (outc["x_Durbl"] + outc["x_Manuf"] + outc["x_BusEq"]) / 3
    riskoff = np.array([x is True for x in R], float)
    rok = np.array([x is not None for x in R])
    shock = np.array([x is True for x in E], float)
    eok = np.array([x is not None for x in E])
    tight = np.array([x == "tightening" for x in C])
    ease = np.array([x == "easing" for x in C])
    after = np.zeros(len(R))
    last_ro = -10**6
    for k in range(len(R)):
        if R[k] is True:
            last_ro = k
        elif 1 <= k - last_ro <= 6:
            after[k] = 1.0
    nro = rok & (riskoff == 0)
    specs = {
        "H-FUNDX-M1": (outc["HML"], infl_up, qok, 1),
        "H-FUNDX-M2": (outc["Mkt-RF"], riskoff, rok, 0),
        "H-FUNDX-M3": (defensive, grow_dn, qok, 1),
        "H-FUNDX-M4": (outc["a_Enrgy"], shock, eok, 1),
        "H-FUNDX-M5": (outc["a_BusEq"], tight.astype(float), tight | ease, -1),
        "H-FUNDX-M6": (outc["RMW"], grow_dn, qok, 1),
        "H-FUNDX-M7": (outc["UMD"], after, nro, -1),
    }
    mres = {}
    for h, (y, x, ok, sign) in specs.items():
        r = {}
        for seg, segm in (("llm_in_sample", ins), ("clean_holdout", hol)):
            sel = ok & segm
            b, t, n = hac(y[sel], x[sel], 3)
            n1 = int((x[sel] == 1).sum())
            n0 = int((x[sel] == 0).sum())
            if sign == 0:
                p = float(2 * stats.t.sf(abs(t), df=max(n - 2, 1))) if np.isfinite(t) else float("nan")
            else:
                p = float(stats.t.sf(sign * t, df=max(n - 2, 1))) if np.isfinite(t) else float("nan")
            r[seg] = {"diff": b, "t": t, "p": p, "months": n, "months_in_state": n1, "months_other": n0}
        mres[h] = r
    res["M"] = mres
    # robustness: registered-original expanding-window quadrant (FUNDX-A1 keeps it as a reported variant)
    Qe = np.array(sc["Q_exp"].to_list(), dtype=object)
    qeok = np.array([x is not None for x in Qe])
    up_e = np.isin(Qe, ["Overheat", "Stagflation"]).astype(float)
    dn_e = np.isin(Qe, ["Stagflation", "Slowdown"]).astype(float)
    mexp = {}
    for h, (y, x, ok) in {"H-FUNDX-M1": (outc["HML"], up_e, qeok), "H-FUNDX-M3": (defensive, dn_e, qeok), "H-FUNDX-M6": (outc["RMW"], dn_e, qeok)}.items():
        b, t, n = hac(y[ok & ins], x[ok & ins], 3)
        mexp[h] = {"diff": b, "t": t, "months": n, "months_in_state": int(x[ok & ins].sum())}
    res["M_exp"] = mexp
    res["holm_M"] = holm({h: v["llm_in_sample"]["p"] for h, v in mres.items()})
    # signal x regime (in-house decile spreads and IC, 2011+)
    try:
        icm = pl.read_parquet(OUT / "ic_monthly.parquet")
        # panel D = last trading day, scenario D = calendar month-end: match on the month
        qd = {(d.year, d.month): q for d, q in zip(sc["D"].to_list(), sc["Q"].to_list(), strict=True)}
        icm = icm.with_columns(pl.col("D").map_elements(lambda d: qd.get((d.year, d.month)), return_dtype=pl.Utf8).alias("Q"))
        sig_tab = {}
        for (s,), g in icm.filter(pl.col("D") < HOLDOUT_D).group_by(["signal"]):
            sig_tab[s] = {q: {"ic": nw_t(g.filter(pl.col("Q") == q)["ic"].to_numpy(), 3)[0], "spread": nw_t(g.filter(pl.col("Q") == q)["spread"].to_numpy(), 3)[0],
                              "t_spread": nw_t(g.filter(pl.col("Q") == q)["spread"].to_numpy(), 3)[1], "months": g.filter(pl.col("Q") == q).height} for q in QSTATES}
        res["signal_by_Q"] = sig_tab
        g = icm.filter(pl.col("signal") == "S1_bm").drop_nulls("Q")
        up = g["Q"].is_in(["Overheat", "Stagflation"]).to_numpy().astype(float)
        m9 = {}
        for seg, sub_m in (("llm_in_sample", (g["D"] < HOLDOUT_D).to_numpy()), ("clean_holdout", (g["D"] >= HOLDOUT_D).to_numpy())):
            b, t, n = hac(g["ic"].to_numpy()[sub_m], up[sub_m], 3)
            m9[seg] = {"diff": b, "t": t, "p": float(stats.t.sf(t, df=max(n - 2, 1))) if np.isfinite(t) else float("nan"), "months": n,
                       "months_up": int(up[sub_m].sum())}
        res["M9"] = m9
    except FileNotFoundError:
        res["signal_by_Q"] = "ic_monthly.parquet missing"
    (OUT / "macro.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def current_read(as_of: date = date(2026, 12, 18)) -> dict:
    """Scenario probabilities as of `as_of` (PIT): block z-scores with month-ahead uncertainty -> quadrant probabilities."""
    sc = pl.read_parquet(OUT / "scenarios.parquet")
    state = build_state(as_of)
    blocks = json.loads(json.dumps(clusters(pl.read_parquet(OUT / "macro_state.parquet"))))
    bs = block_scores(state, blocks)
    last = bs.drop("_loadings").tail(1).to_dicts()[0]
    # month-to-month changes of the z-scores (history) -> uncertainty of the sign over the next month
    z = sc.select("D", "z_growth", "z_inflation").filter(pl.col("z_growth").is_finite() & pl.col("z_inflation").is_finite())
    sg = float(np.std(np.diff(z["z_growth"].to_numpy())))
    si = float(np.std(np.diff(z["z_inflation"].to_numpy())))
    gz, iz = last["z_growth"], last["z_inflation"]
    pg = float(stats.norm.cdf(gz / sg)) if np.isfinite(gz) else float("nan")
    pi = float(stats.norm.cdf(iz / si)) if np.isfinite(iz) else float("nan")
    probs = {"Goldilocks": pg * (1 - pi), "Overheat": pg * pi, "Stagflation": (1 - pg) * pi, "Slowdown": (1 - pg) * (1 - pi)}
    cyc = pl.read_parquet(RAW / "cb_cycle.parquet").filter(pl.col("date") <= as_of).sort("date").tail(1).to_dicts()[0]
    tone = pl.read_parquet(RAW / "cb_tone.parquet").filter(pl.col("date") <= as_of).sort("date").tail(3).to_dicts()
    paths = pl.read_parquet(RAW / "cb_paths.parquet").filter(pl.col("as_of") <= as_of)
    pa = paths.filter(pl.col("as_of") == paths["as_of"].max()).sort("target_date").select("label", "target_date", "implied_rate", "change_bp", "moves_priced").to_dicts()
    reg = pl.read_parquet(RAW / "scanner_regimes.parquet").filter(pl.col("date") <= as_of).sort("date").tail(1).to_dicts()
    st = state.tail(1).to_dicts()[0]
    out = {"as_of": str(as_of), "state_month_end": str(last["D"]), "z": {k: v for k, v in last.items() if k.startswith("z_")},
           "raw": {k: v for k, v in st.items() if k != "D"}, "sign_sd": {"growth": sg, "inflation": si}, "p_quadrant": probs,
           "fed_cycle": {k: str(v) for k, v in cyc.items()}, "fed_tone_last3": [{k: str(v) for k, v in t.items()} for t in tone],
           "fed_implied_path": [{k: str(v) for k, v in r.items()} for r in pa[:8]], "scanner_hmm4_us": [{k: str(v) for k, v in r.items()} for r in reg]}
    out["risk_off"] = bool(last["z_stress"] > 1) if np.isfinite(last.get("z_stress", np.nan)) else None
    oil = state["o_wti"].to_numpy()
    h = oil[np.isfinite(oil)]
    out["energy_shock"] = bool(oil[-1] > h.mean() + 1.5 * h.std()) if np.isfinite(oil[-1]) else None
    (OUT / "current_read.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["run"]
    if a[0] == "run":
        run()
    elif a[0] == "current":
        print(json.dumps(current_read(), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
