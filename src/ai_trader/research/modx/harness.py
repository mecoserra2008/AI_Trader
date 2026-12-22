"""MODX common evaluation harness: one set of splits, targets, scores, tests and assumption checks for every model.

Every model in program MODX is scored through this module so that variants are comparable:

* splits      purged walk-forward (expanding, purge = label horizon, embargo) and CPCV paths (Lopez de Prado), every
              split respecting the segment boundary llm_in_sample < CUTOFF <= clean_holdout (the holdout is never used
              for fitting or selection: walk-forward folds stop at CUTOFF, the holdout fold is fitted once on < CUTOFF).
* targets     TARGETS registry: one definition per target so every model sees identical labels.
* forecasts   a predictive distribution is a finite mixture (weights w, loc m, scale s, df nu; nu = inf -> Gaussian)
              per forecast origin, shape (T, K). Kalman = K 1, HMM = K states, Kim = K 4, climatology = K 1 Student-t.
* scores      log score, CRPS-free Brier / log loss for event probabilities, reliability + Murphy decomposition, PIT
              histogram + Berkowitz LR test.
* inference   Newey-West HAC t, Diebold-Mariano (HAC + Harvey-Leybourne-Newbold correction), Holm within a family,
              deflated Sharpe (Bailey-Lopez de Prado) counting every variant run, PBO by CSCV.
* assumptions ADF + KPSS, Ljung-Box (levels and squares), ARCH-LM, Jarque-Bera, Hill tail index; residual diagnostics
              on the normal-transformed PIT so they apply to any predictive model.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Callable

import numpy as np
from scipy import stats

CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
CUTOFF_MS = int(CUTOFF.timestamp() * 1000)
EPS = 1e-12


# ====================================================================================================== segments / splits
def segment_of(ms: np.ndarray, cutoff_ms: int = CUTOFF_MS) -> np.ndarray:
    """'llm_in_sample' / 'clean_holdout' per timestamp (ms) - the timestamp of the LABEL (target known time)."""
    return np.where(np.asarray(ms) < cutoff_ms, "llm_in_sample", "clean_holdout")


@dataclass
class Fold:
    """One walk-forward fold: fit on rows `train`, score rows `test` (row = forecast origin t; label at t + horizon)."""

    name: str
    train: np.ndarray            # row indices used to fit
    test: np.ndarray             # row indices scored
    segment: str                 # segment of the test rows
    meta: dict = field(default_factory=dict)


def walk_forward(label_ms: np.ndarray, test_starts: list[datetime], *, horizon: int = 1, embargo: int = 0,
                 min_train: int = 250, cutoff_ms: int = CUTOFF_MS, holdout: bool = True) -> list[Fold]:
    """Expanding-window purged walk-forward.

    label_ms[t] = known time of the label of origin row t (row t forecasts t + horizon). Test block k = rows whose label
    falls in [test_starts[k], test_starts[k+1]) (the last IS block ends at the cutoff). Training rows for block k =
    rows whose label is known strictly before the block's first origin (purge: a row whose label interval reaches into
    the test block is dropped - with labels at t + horizon that removes the last `horizon` rows before the block), and
    nothing after the block (expanding, forward-only; `embargo` extra rows are dropped before the block as a guard).
    The holdout fold (labels >= cutoff) is fitted on every row whose label is < cutoff minus the purge, once.
    """
    label_ms = np.asarray(label_ms, dtype=np.int64)
    n = len(label_ms)
    starts = sorted(int(d.timestamp() * 1000) for d in test_starts)
    starts = [s for s in starts if s < cutoff_ms]
    edges = starts + [cutoff_ms]
    folds: list[Fold] = []
    idx = np.arange(n)
    for k in range(len(starts)):
        test = idx[(label_ms >= edges[k]) & (label_ms < edges[k + 1])]
        if len(test) == 0:
            continue
        first_origin = test[0]
        last_train = first_origin - horizon - embargo      # row r's label is at r + horizon <= first_origin - embargo
        train = idx[: max(last_train + 1, 0)]
        train = train[label_ms[train] < edges[k]]
        if len(train) < min_train:
            continue
        folds.append(Fold(f"wf{k}", train, test, "llm_in_sample",
                          {"test_start_ms": edges[k], "test_end_ms": edges[k + 1]}))
    if holdout:
        test = idx[label_ms >= cutoff_ms]
        if len(test):
            last_train = test[0] - horizon - embargo
            train = idx[: max(last_train + 1, 0)]
            train = train[label_ms[train] < cutoff_ms]
            if len(train) >= min_train:
                folds.append(Fold("holdout", train, test, "clean_holdout", {"test_start_ms": cutoff_ms}))
    return folds


def cpcv_paths(n: int, n_groups: int = 6, k_test: int = 2, *, horizon: int = 1, embargo: int = 0,
               label_ms: np.ndarray | None = None, cutoff_ms: int = CUTOFF_MS) -> list[Fold]:
    """Combinatorial purged CV (Lopez de Prado 2018 ch. 12) on the llm_in_sample rows only.

    Rows are split into n_groups contiguous groups; every combination of k_test groups is a test set; training rows are
    the rest minus a purge of `horizon` rows before each test group and an embargo of `embargo` rows after it.
    Rows with labels >= cutoff (clean holdout) are excluded entirely.
    """
    idx = np.arange(n)
    if label_ms is not None:
        idx = idx[np.asarray(label_ms) < cutoff_ms]
    groups = np.array_split(idx, n_groups)
    folds = []
    for comb in itertools.combinations(range(n_groups), k_test):
        test = np.concatenate([groups[g] for g in comb])
        bad = np.zeros(n, dtype=bool)
        for g in comb:
            lo, hi = groups[g][0], groups[g][-1]
            bad[max(lo - horizon, 0): min(hi + 1 + embargo, n)] = True
        train = idx[~bad[idx]]
        folds.append(Fold("cpcv" + "".join(map(str, comb)), train, test, "llm_in_sample", {"groups": comb}))
    return folds


# ====================================================================================================== target registry
@dataclass(frozen=True)
class Target:
    name: str
    horizon: int
    kind: str                     # 'density' (real-valued z) / 'event' (binary)
    describe: str
    fn: Callable[[dict], np.ndarray]


def _z_next(d: dict) -> np.ndarray:
    """z_{t+1} = r_{t+1} / sigma_{t+1|t} (EWMA 0.94 known at the close of t) - frame.enrich_bars fwd_ret / sigma_next."""
    return np.asarray(d["fwd_ret"], float) / np.asarray(d["sigma_next"], float)


def _sign_next(d: dict) -> np.ndarray:
    z = _z_next(d)
    return np.where(np.isfinite(z), (z > 0).astype(float), np.nan)


TARGETS: dict[str, Target] = {
    "z_next": Target("z_next", 1, "density", "next-bar vol-standardised log return r_{t+1}/sigma_{t+1|t}", _z_next),
    "sign_next": Target("sign_next", 1, "event", "1{r_{t+1} > 0}", _sign_next),
}


# ====================================================================================================== mixtures
@dataclass
class Mixture:
    """Per-origin predictive mixture: arrays (T, K). nu = np.inf -> Gaussian component."""

    w: np.ndarray
    m: np.ndarray
    s: np.ndarray
    nu: np.ndarray

    def __post_init__(self):
        self.w, self.m, self.s, self.nu = (np.atleast_2d(np.asarray(a, float)) for a in (self.w, self.m, self.s, self.nu))
        if self.w.shape[0] == 1 and self.m.shape[0] > 1:
            self.w = np.broadcast_to(self.w, self.m.shape).copy()
        self.nu = np.broadcast_to(self.nu, self.m.shape).copy()
        self.s = np.maximum(self.s, 1e-8)

    def take(self, rows: np.ndarray) -> Mixture:
        return Mixture(self.w[rows], self.m[rows], self.s[rows], self.nu[rows])

    def _comp(self, fn: str, y: np.ndarray) -> np.ndarray:
        x = (np.asarray(y, float)[:, None] - self.m) / self.s
        g = ~np.isfinite(self.nu)
        out = np.empty_like(x)
        nu = np.where(g, 30.0, self.nu)
        if fn == "logpdf":
            out = np.where(g, stats.norm.logpdf(x), stats.t.logpdf(x, nu)) - np.log(self.s)
        else:
            out = np.where(g, stats.norm.cdf(x), stats.t.cdf(x, nu))
        return out

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        lp = self._comp("logpdf", y) + np.log(np.maximum(self.w, EPS))
        mx = lp.max(axis=1, keepdims=True)
        return (mx + np.log(np.exp(lp - mx).sum(axis=1, keepdims=True)))[:, 0]

    def cdf(self, y: np.ndarray) -> np.ndarray:
        return np.clip((self.w * self._comp("cdf", y)).sum(axis=1), 0.0, 1.0)

    def p_up(self) -> np.ndarray:
        return 1.0 - self.cdf(np.zeros(self.m.shape[0]))

    def mean(self) -> np.ndarray:
        return (self.w * self.m).sum(axis=1)

    def var(self) -> np.ndarray:
        cv = np.where(np.isfinite(self.nu) & (self.nu > 2), self.s**2 * self.nu / np.maximum(self.nu - 2, 1e-6),
                      np.where(np.isfinite(self.nu), np.inf, self.s**2))
        mu = self.mean()
        return (self.w * (cv + self.m**2)).sum(axis=1) - mu**2


def gaussian(m: np.ndarray, v: np.ndarray) -> Mixture:
    m = np.asarray(m, float)[:, None]
    return Mixture(np.ones_like(m), m, np.sqrt(np.maximum(np.asarray(v, float)[:, None], 1e-12)), np.full_like(m, np.inf))


def student(m, s, nu, n: int | None = None) -> Mixture:
    m = np.broadcast_to(np.asarray(m, float), (n,) if n else np.shape(m))[:, None]
    s = np.broadcast_to(np.asarray(s, float), m.shape[:1])[:, None]
    return Mixture(np.ones_like(m), m, s, np.full_like(m, float(nu)))


# ====================================================================================================== scores
def log_score(mix: Mixture, y: np.ndarray) -> np.ndarray:
    """Per-row log predictive density (higher is better)."""
    return mix.logpdf(y)


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability table, ECE and the Murphy decomposition Brier = REL - RES + UNC (equal-width bins)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if len(p) == 0:
        return {"n": 0}
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ybar = y.mean()
    rel = res = 0.0
    rows = []
    for k in range(n_bins):
        mk = b == k
        if mk.any():
            pk, ok_ = p[mk].mean(), y[mk].mean()
            rel += mk.sum() * (pk - ok_) ** 2
            res += mk.sum() * (ok_ - ybar) ** 2
            rows.append([k, int(mk.sum()), float(pk), float(ok_)])
    n = len(p)
    return {"n": n, "brier": float(np.mean((p - y) ** 2)), "rel": rel / n, "res": res / n, "unc": float(ybar * (1 - ybar)),
            "ece": float(sum(r[1] * abs(r[2] - r[3]) for r in rows) / n), "table": rows}


def pit_hist(u: np.ndarray, n_bins: int = 10) -> dict:
    """PIT histogram counts, chi-square uniformity p-value, KS p-value and the Berkowitz (2001) LR test of N(0,1) iid
    on Phi^-1(PIT) against an AR(1) Gaussian alternative (3 df)."""
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    if len(u) < 20:
        return {"n": int(len(u))}
    c, _ = np.histogram(np.clip(u, 0, 1), bins=n_bins, range=(0, 1))
    chi = stats.chisquare(c)
    zz = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    return {"n": int(len(u)), "counts": c.tolist(), "chi2_p": float(chi.pvalue), "ks_p": float(stats.kstest(u, "uniform").pvalue),
            "berkowitz_p": berkowitz(zz)}


def berkowitz(zz: np.ndarray) -> float:
    x, y = zz[:-1], zz[1:]
    X = np.c_[np.ones_like(x), x]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    s2 = e.var()
    ll1 = np.sum(stats.norm.logpdf(e, scale=math.sqrt(max(s2, 1e-12))))
    ll0 = np.sum(stats.norm.logpdf(y))
    return float(stats.chi2.sf(2 * (ll1 - ll0), 3))


# ====================================================================================================== inference
def nw_lags(n: int) -> int:
    return int(math.floor(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def hac_se(x: np.ndarray, lags: int | None = None) -> float:
    """Newey-West (Bartlett) standard error of the mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    L = nw_lags(n) if lags is None else int(lags)
    e = x - x.mean()
    g0 = e @ e / n
    s = g0
    for k in range(1, min(L, n - 1) + 1):
        s += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return math.sqrt(max(s, 1e-300) / n)


def hac_t(x: np.ndarray, lags: int | None = None) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    se = hac_se(x, lags)
    return float(x.mean() / se) if se and np.isfinite(se) and se > 0 else float("nan")


def diebold_mariano(d: np.ndarray, horizon: int = 1, lags: int | None = None) -> dict:
    """DM test on a loss/score differential series d_t (mean > 0 = first model better if d = score_A - score_B).
    HAC variance; Harvey-Leybourne-Newbold small-sample factor; one-sided p for mean > 0 from t(n-1)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"n": n, "mean": float(d.mean()) if n else float("nan"), "t": float("nan"), "p_gt0": float("nan")}
    t = hac_t(d, lags if lags is not None else max(horizon - 1, nw_lags(n)))
    h = horizon
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t *= hln
    return {"n": n, "mean": float(d.mean()), "t": float(t), "p_gt0": float(stats.t.sf(t, n - 1)), "p_lt0": float(stats.t.cdf(t, n - 1))}


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(((v if np.isfinite(v) else 1.0), k) for k, v in p.items())
    m = len(items)
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def dsr(x: np.ndarray, n_trials: int, sr_var: float) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) of per-period returns x, given the number of trials N run
    in the program and the cross-trial variance of per-period Sharpe ratios sr_var. Returns P(true SR > SR0)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 10:
        return {"dsr": float("nan"), "T": T, "N": n_trials}
    sr = sharpe(x)
    g = 0.5772156649
    N = max(int(n_trials), 2)
    sr0 = math.sqrt(max(sr_var, 1e-12)) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * math.e)))
    sk, ku = stats.skew(x), stats.kurtosis(x, fisher=False)
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr**2, 1e-12))
    z = (sr - sr0) * math.sqrt(T - 1) / den
    return {"dsr": float(stats.norm.cdf(z)), "sr": sr, "sr0": sr0, "T": T, "N": N, "sr_var": sr_var}


def pbo_cscv(M: np.ndarray, n_blocks: int = 10, higher_is_better: bool = True) -> dict:
    """Probability of backtest overfitting by CSCV (Bailey, Borwein, Lopez de Prado, Zhu 2017).

    M: (T, V) per-period performance of V variants (e.g. per-day score differences). Rows are cut into n_blocks
    contiguous blocks; for every split into n_blocks/2 IS blocks and the complement OOS, pick the IS-best variant and
    record its OOS relative rank w in (0,1); logit = ln(w/(1-w)); PBO = share of logits <= 0."""
    M = np.asarray(M, float)
    T, V = M.shape
    if V < 2 or T < n_blocks * 2:
        return {"pbo": float("nan"), "n_splits": 0}
    blocks = np.array_split(np.arange(T), n_blocks)
    sgn = 1.0 if higher_is_better else -1.0
    perf_b = np.vstack([np.nanmean(M[b], axis=0) for b in blocks]) * sgn       # (n_blocks, V)
    logits = []
    for comb in itertools.combinations(range(n_blocks), n_blocks // 2):
        isb = np.array(comb)
        oos = np.setdiff1d(np.arange(n_blocks), isb)
        is_perf = perf_b[isb].mean(axis=0)
        oos_perf = perf_b[oos].mean(axis=0)
        best = int(np.nanargmax(is_perf))
        rank = stats.rankdata(oos_perf)[best]
        w = rank / (V + 1)
        logits.append(math.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float(np.mean(logits <= 0)), "n_splits": len(logits), "logit_median": float(np.median(logits))}


def block_bootstrap_mean(x: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 4000, block: int = 5,
                         seed: int = 20261222) -> dict:
    """One-sided bootstrap of the mean: stationary (geometric-length) block bootstrap over the ordered groups
    (e.g. entry days) - every group keeps all its rows. Returns p(mean <= 0) and a 95% CI."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(x))
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    sums = np.bincount(inv, weights=x, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(float)
    if G < 5 or cnts.sum() == 0:
        return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else float("nan"), "p_le0": float("nan")}
    p = 1.0 / max(block, 1)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(G, dtype=np.int64)
        i = 0
        while i < G:
            start = rng.integers(G)
            L = rng.geometric(p)
            seg = (start + np.arange(L)) % G
            take = min(L, G - i)
            idx[i:i + take] = seg[:take]
            i += take
        c = cnts[idx].sum()
        means[b] = sums[idx].sum() / c if c else np.nan
    m = float(x.mean())
    return {"n": int(len(x)), "mean": m, "p_le0": float(np.mean(means <= 0)), "ci95": [float(np.nanpercentile(means, 2.5)),
            float(np.nanpercentile(means, 97.5))]}


# ====================================================================================================== assumption checks
def adf_kpss(x: np.ndarray, regression: str = "c") -> dict:
    """House rule 1.3: stationary iff ADF rejects a unit root (p < 0.05) AND KPSS fails to reject stationarity (p > 0.05)."""
    from statsmodels.tsa.stattools import adfuller, kpss

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 30 or np.std(x) == 0:
        return {"n": int(len(x))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(x, autolag="AIC", regression=regression)
        k = kpss(x, regression=regression, nlags="auto")
    return {"n": int(len(x)), "adf_p": float(a[1]), "kpss_p": float(k[1]), "stationary": bool(a[1] < 0.05 and k[1] > 0.05)}


def ljung_box(x: np.ndarray, lags: int = 10) -> float:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) <= lags + 5:
        return float("nan")
    return float(acorr_ljungbox(x, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])


def arch_lm(x: np.ndarray, lags: int = 10) -> float:
    from statsmodels.stats.diagnostic import het_arch

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) <= lags + 10:
        return float("nan")
    return float(het_arch(x - x.mean(), nlags=lags)[1])


def hill_alpha(x: np.ndarray, q: float = 0.05) -> float:
    """Hill tail-index estimate on |x| using the top q share (alpha < 4: fourth moment may not exist)."""
    a = np.sort(np.abs(np.asarray(x, float)[np.isfinite(x)]))[::-1]
    k = max(int(len(a) * q), 10)
    if len(a) <= k + 1 or a[k] <= 0:
        return float("nan")
    return float(1.0 / np.mean(np.log(a[:k] / a[k])))


def series_checks(x: np.ndarray, lags: int = 10) -> dict:
    """Assumption card for an input series: stationarity, serial dependence (levels, squares), ARCH, normality, tails."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    out = adf_kpss(x)
    if len(x) < 30:
        return out
    jb = stats.jarque_bera(x)
    out.update({"lb_p": ljung_box(x, lags), "lb2_p": ljung_box(x**2, lags), "arch_p": arch_lm(x, lags), "jb_p": float(jb.pvalue),
                "skew": float(stats.skew(x)), "exkurt": float(stats.kurtosis(x)), "hill_alpha": hill_alpha(x)})
    return out


def residual_checks(mix: Mixture, y: np.ndarray, lags: int = 10) -> dict:
    """Model-agnostic residual diagnostics: PIT u = F(y), e = Phi^-1(u) should be iid N(0,1) if the model is right."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    u = mix.take(np.flatnonzero(ok)).cdf(y[ok])
    e = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    out = pit_hist(u)
    if len(e) >= 30:
        out.update({"lb_p": ljung_box(e, lags), "lb2_p": ljung_box(e**2, lags), "arch_p": arch_lm(e, lags),
                    "jb_p": float(stats.jarque_bera(e).pvalue), "e_std": float(e.std())})
    return out


# ====================================================================================================== utilities
def fit_student_t(x: np.ndarray, nu_floor: float = 3.0) -> tuple[float, float, float]:
    """(nu, loc, scale) MLE with the house floor nu >= 3."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    nu, loc, sc = stats.t.fit(x)
    if nu < nu_floor:
        loc, sc = stats.t.fit(x, fix_df=nu_floor)[1:]
        nu = nu_floor
    return float(nu), float(loc), float(sc)


def climatology(y_train: np.ndarray, n: int, dist: str = "t") -> Mixture:
    """Unconditional predictive fitted on training labels: Student-t (default) or Gaussian."""
    y = np.asarray(y_train, float)
    y = y[np.isfinite(y)]
    if dist == "t":
        nu, loc, sc = fit_student_t(y)
        return student(np.full(n, loc), np.full(n, sc), nu)
    return gaussian(np.full(n, y.mean()), np.full(n, y.var()))


def rank_gauss(x_train: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rank-Gauss transform fitted on training data only (empirical CDF -> Phi^-1), applied to x."""
    xt = np.sort(np.asarray(x_train, float)[np.isfinite(x_train)])
    u = (np.searchsorted(xt, x, side="right") + 0.5) / (len(xt) + 1.0)
    return stats.norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))


def frac_diff_weights(d: float, thresh: float = 1e-4, max_len: int = 2000) -> np.ndarray:
    w = [1.0]
    k = 1
    while k < max_len:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thresh:
            break
        w.append(w_)
        k += 1
    return np.array(w)


def frac_diff(x: np.ndarray, d: float, thresh: float = 1e-4) -> np.ndarray:
    """Fixed-width-window fractional differencing (Lopez de Prado 2018 ch. 5); leading values NaN."""
    w = frac_diff_weights(d, thresh)
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    L = len(w)
    for t in range(L - 1, len(x)):
        out[t] = w @ x[t - L + 1: t + 1][::-1]
    return out


def min_frac_d(x_train: np.ndarray, grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)) -> float:
    """Smallest d on the grid whose fractionally differenced TRAINING series passes ADF (p < 0.05)."""
    from statsmodels.tsa.stattools import adfuller

    for d in grid:
        y = frac_diff(x_train, d) if d > 0 else np.asarray(x_train, float)
        y = y[np.isfinite(y)]
        if len(y) > 50 and adfuller(y, autolag="AIC")[1] < 0.05:
            return d
    return 1.0
