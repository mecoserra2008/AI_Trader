"""ECON gate: the standard econometric battery every candidate signal must pass before a registered test counts.

Why: most false discoveries in this registry would come from three classic traps, not from bad ideas:
  1. spurious regressions (persistent / I(1) series regressed on each other: Granger-Newbold 1974),
  2. overlapping-horizon labels that inflate t-stats by ~sqrt(h) (Hansen-Hodrick 1980, Richardson-Stock 1989),
  3. edges that live in one sub-period, one parameter or one of many tries (breaks, instability, multiple testing).
The gate turns each trap into a mechanical check and writes a JSON verdict card. It never judges the economics, but it
does record the mechanism text ("who pays and why"): a missing mechanism halves the prior.

Two entry points
----------------
predictive_gate(y, X, ...)  a point-in-time feature (or several) vs a target over `horizon` base periods, sampled every
                            `step` base periods (rows are `step` apart; consecutive targets overlap when horizon > step).
                            Optional controls (e.g. HAR terms) enter the regression but are never shifted by placebos.
strategy_gate(pnl, ...)     a strategy-level return series (daily P&L in risk units). Optional positions / returns
                            matrices enable the signal placebos; an optional variants matrix enables PBO (CSCV).
finalize_family(cards)      Holm (and optionally Romano-Wolf) across a hypothesis family; updates each card.

The battery (ARCHITECTURE.md section 1 house rules)
---------------------------------------------------
stationarity   ADF (H0 unit root, AIC lags) + KPSS (H0 level stationarity, auto lags) on the target and every regressor.
               Joint verdict: stationary = ADF rejects AND KPSS does not; unit_root = ADF does not AND KPSS rejects;
               both_reject / neither_reject = ambiguous. Order of integration 1 = not stationary in levels, stationary
               after one difference. Balance: an I(1) regressor with an I(0) target (or vice versa) = "unbalanced";
               I(1) on I(1) without Engle-Granger cointegration = "spurious_regression". Both fail the gate. An ambiguous
               ADF/KPSS verdict with lag-1 autocorrelation >= 0.95 (and stationary differences) counts as I(1).
               Granger-Newbold symptom (R^2 > Durbin-Watson) is reported as a flag.
inference      OLS slope of the primary feature with (a) naive OLS SE, (b) Newey-West Bartlett HAC with
               lag = max(NW automatic lag, 2 * (ceil(horizon / step) - 1)) and (c) Hansen-Hodrick (uniform kernel,
               lag = ceil(horizon / step) - 1; if the HH variance is not positive it falls back to Bartlett with twice
               the lag, flagged). The t on the non-overlapping subsample is reported. p_inference = the larger of the
               HAC and HH p-values (one-sided in the registered direction when expected_sign != 0).
bootstrap      Politis-Romano stationary block bootstrap of the slope (rows resampled jointly, mean block length
               max(2 * ceil(horizon / step), n^(1/3))). Percentile CI and the bootstrap p-value.
placebo        (a) circular shift of the feature(s) against the target (shifts at least max(2h, n/10) rows from 0,
               keeps the autocorrelation of both series, breaks the alignment). (b) sign-randomised target: the base
               returns get i.i.d. random signs and the target is rebuilt (only for signed targets with base returns
               supplied; skipped for vol targets, where it is meaningless). p = (1 + #{placebo >= observed}) / (1 + K).
breaks         on the non-overlapping subsample (block-averaged to <= 600 rows): CUSUM and CUSUM-of-squares of the
               recursive residuals (Brown-Durbin-Evans; CUSUMSQ bound = 1.358 / sqrt((n - k) / 2), the asymptotic 5%
               Kolmogorov-type approximation), and Bai-Perron sup-F(m) for m = 1..3 breaks (dynamic programming over the
               exact segment SSRs, trimming 15%, 5% critical values from Bai-Perron 2003 Table 1 for q <= 3; UDmax).
               Breaks only warn: they say where an edge lives, not whether it exists.
stability      Spearman IC of the primary feature vs the target per calendar quarter (>= 20 rows), the share of quarters
               with the registered (else full-sample) sign, and the IC half-life (IC of the feature vs the base return at
               lags 1..K; the first lag where |IC| <= |IC_1| / 2), or the feature's own AR(1) half-life without returns.
multiple tests Holm per family (finalize_family), Romano-Wolf step-down when bootstrap t-matrices are supplied, deflated
               Sharpe with an honest trial count, PBO via CSCV for strategy-level series.
mechanism      required free text; recorded verbatim. Missing -> prior multiplier 0.5 and a warning.

Verdict: "fail" if any check fails; "pass" if stationarity, inference, bootstrap and placebo pass (and the multiple-testing
check once a family is finalised); otherwise "pass_with_warnings". A card is evidence for a registered test, not a
replacement for the registered success criterion.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

GATE_VERSION = "econ-gate-v1"
NEAR_UNIT_ROOT = 0.95  # lag-1 autocorrelation above which an ambiguous ADF/KPSS verdict is treated as I(1)

# Bai & Perron (2003, Econometrics Journal) Table 1, trimming 0.15, 5% critical values of sup-F_T(k) for k = 1..3 breaks
# and UDmax, by q = number of regressors whose coefficients may break.
BP_CRIT_05 = {
    1: {"supF": {1: 8.58, 2: 7.22, 3: 5.96}, "UDmax": 8.88},
    2: {"supF": {1: 11.47, 2: 9.75, 3: 8.36}, "UDmax": 11.70},
    3: {"supF": {1: 13.98, 2: 11.99, 3: 10.39}, "UDmax": 14.23},
}


@dataclass
class GateSpec:
    name: str
    horizon: int = 1  # target horizon in base periods
    step: int = 1  # base periods between consecutive rows
    mechanism: str = ""  # who pays and why (required text; recorded, not judged)
    expected_sign: int = 0  # registered direction of the primary coefficient: +1, -1 or 0 (two-sided)
    target_kind: str = "return"  # "return" (signed) or "vol" (unsigned: no sign-randomisation placebo)
    family: str = ""
    hypothesis: str = ""
    n_trials: int = 1  # honest number of variants tried for this family (deflated Sharpe)
    alpha: float = 0.05
    n_boot: int = 999
    n_placebo: int = 499
    seed: int = 20261207
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def overlap(self) -> int:
        """ceil(horizon / step) - 1: the MA order of the overlap in the target."""
        return max(math.ceil(self.horizon / max(self.step, 1)) - 1, 0)


# ====================================================================== stationarity

def adf_kpss(x: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """ADF + KPSS joint verdict (house rule 1.3) and the order of integration."""
    from statsmodels.tsa.stattools import adfuller, kpss

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    out: dict[str, Any] = {"n": int(len(x))}
    if len(x) < 30 or np.nanstd(x) == 0:
        out.update(verdict="insufficient", order=None)
        return out
    if len(np.unique(x)) <= 2:  # an event indicator is bounded and I(0) by construction (unit-root tests degenerate)
        out.update(verdict="stationary", order=0, note="indicator")
        return out

    def one(v: np.ndarray) -> tuple[float, float, float, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS p-values are table-interpolated and clipped to [0.01, 0.10]
            a = adfuller(v, autolag="AIC")
            k = kpss(v, regression="c", nlags="auto")
        return float(a[0]), float(a[1]), float(k[0]), float(k[1])

    def joint(p_adf: float, p_kpss: float) -> str:
        a, k = p_adf < alpha, p_kpss < alpha
        return "stationary" if a and not k else "unit_root" if k and not a else "both_reject" if a and k else "neither_reject"

    try:
        s_adf, p_adf, s_kpss, p_kpss = one(x)
    except (OverflowError, ValueError, np.linalg.LinAlgError) as e:
        out.update(verdict="error", order="ambiguous", error=str(e)[:120])
        return out
    v = joint(p_adf, p_kpss)
    out.update(adf_stat=s_adf, adf_p=p_adf, kpss_stat=s_kpss, kpss_p=p_kpss, verdict=v)
    if v == "stationary":
        out["order"] = 0
    else:
        d = np.diff(x)
        try:
            _, p_adf_d, _, p_kpss_d = one(d) if np.std(d) > 0 else (0, 1.0, 0, 0.0)
        except (OverflowError, ValueError, np.linalg.LinAlgError):
            p_adf_d, p_kpss_d = 1.0, 0.0
        out.update(diff_adf_p=p_adf_d, diff_kpss_p=p_kpss_d, diff_verdict=joint(p_adf_d, p_kpss_d))
        rho1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        out["rho1"] = rho1
        if p_adf >= alpha and joint(p_adf_d, p_kpss_d) == "stationary":
            out["order"] = 1  # no evidence against a unit root in levels; differences are stationary
        elif rho1 >= NEAR_UNIT_ROOT and joint(p_adf_d, p_kpss_d) == "stationary":
            out["order"] = 1  # ambiguous tests but near-unit-root persistence: treat as I(1) for balance (conservative)
            out["near_unit_root"] = True
        else:
            out["order"] = "ambiguous"  # e.g. ADF and KPSS both reject: long memory, breaks or slow mean reversion
    return out


def balance(y_st: dict, x_st: dict[str, dict], y: np.ndarray, X: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Flags unbalanced and spurious regressions from the integration orders."""
    flags: list[str] = []
    detail: dict[str, Any] = {}
    oy = y_st.get("order")
    for name, st in x_st.items():
        ox = st.get("order")
        if oy == 0 and ox == 1:
            flags.append(f"unbalanced:{name}")
        elif oy == 1 and ox == 0:
            flags.append(f"unbalanced_target_I1:{name}")
        elif oy == 1 and ox == 1:
            from statsmodels.tsa.stattools import coint

            j = list(x_st).index(name)
            ok = np.isfinite(y) & np.isfinite(X[:, j])
            p = float(coint(y[ok], X[ok, j])[1])
            detail[f"eg_coint_p:{name}"] = p
            flags.append(f"spurious_regression:{name}" if p >= alpha else f"cointegrated_needs_ecm:{name}")
        elif "ambiguous" in (oy, ox):
            flags.append(f"ambiguous_order:{name}")
    if oy == 1 and not x_st:
        flags.append("target_I1")
    return {"flags": flags, **detail}


# ====================================================================== OLS, HAC, Hansen-Hodrick

def nw_auto_lag(n: int) -> int:
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def ols(y: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    n, k = X.shape
    s2 = float(e @ e / max(n - k, 1))
    yc = y - y.mean()
    r2 = 1 - float(e @ e) / float(yc @ yc) if yc @ yc > 0 else float("nan")
    dw = float(np.sum(np.diff(e) ** 2) / (e @ e)) if e @ e > 0 else float("nan")
    return {"beta": b, "resid": e, "XtX_inv": XtX_inv, "se_ols": np.sqrt(np.maximum(np.diag(XtX_inv) * s2, 0)), "r2": r2, "dw": dw, "n": n, "k": k}


def hac_cov(X: np.ndarray, e: np.ndarray, XtX_inv: np.ndarray, lag: int, kernel: str = "bartlett",
            t_ids: np.ndarray | None = None) -> np.ndarray:
    """Sandwich covariance with a Bartlett (Newey-West) or uniform (Hansen-Hodrick) kernel, small-sample factor n/(n-k).
    With t_ids (integer time rank per row, 0..T-1) the scores are first summed per period: Driscoll-Kraay (1998), robust
    to cross-sectional correlation (clustering by time) and to serial correlation up to `lag` periods."""
    n, k = X.shape
    u = X * e[:, None]
    if t_ids is not None:
        U = np.zeros((int(t_ids.max()) + 1, k))
        np.add.at(U, t_ids, u)
        u = U  # empty periods stay as zero rows so that lags remain in time order
    m = len(u)
    S = u.T @ u
    for j in range(1, min(lag, m - 1) + 1):
        w = 1.0 - j / (lag + 1) if kernel == "bartlett" else 1.0
        G = u[j:].T @ u[:-j]
        S += w * (G + G.T)
    return XtX_inv @ S @ XtX_inv * n / max(n - k, 1)


def _p_from_t(t: float, sign: int, dof: int | None = None) -> float:
    from scipy.stats import norm

    if not np.isfinite(t):
        return float("nan")
    if sign == 0:
        return float(2 * norm.sf(abs(t)))
    return float(norm.sf(sign * t))


def inference(y: np.ndarray, X: np.ndarray, j: int, horizon: int, step: int, sign: int = 0,
              t_ids: np.ndarray | None = None) -> dict[str, Any]:
    """Slope j: naive OLS, Newey-West HAC and Hansen-Hodrick t-stats and p-values; non-overlapping subsample t.
    Panels (t_ids given): Driscoll-Kraay versions of both (scores summed per period), lags counted in periods."""
    L = max(math.ceil(horizon / max(step, 1)) - 1, 0)
    o = ols(y, X)
    n = o["n"]
    n_t = int(t_ids.max()) + 1 if t_ids is not None else n
    b = float(o["beta"][j])
    t_naive = b / o["se_ols"][j] if o["se_ols"][j] > 0 else float("nan")
    nw_lag = max(nw_auto_lag(n_t), 2 * L)
    V_nw = hac_cov(X, o["resid"], o["XtX_inv"], nw_lag, "bartlett", t_ids)
    t_nw = b / math.sqrt(V_nw[j, j]) if V_nw[j, j] > 0 else float("nan")
    hh_fallback = False
    if L > 0:
        V_hh = hac_cov(X, o["resid"], o["XtX_inv"], L, "uniform", t_ids)
        if not (np.all(np.diag(V_hh) > 0)):
            hh_fallback = True
            V_hh = hac_cov(X, o["resid"], o["XtX_inv"], 2 * L, "bartlett", t_ids)
    else:
        V_hh = hac_cov(X, o["resid"], o["XtX_inv"], 0, "uniform", t_ids)  # White (clustered by period for panels)
    t_hh = b / math.sqrt(V_hh[j, j]) if V_hh[j, j] > 0 else float("nan")
    # non-overlapping subsample (every L+1-th row), plain OLS SE
    sub = np.arange(0, n, L + 1) if t_ids is None else np.where(t_ids % (L + 1) == 0)[0]
    t_no = float("nan")
    if len(sub) > X.shape[1] + 5:
        o2 = ols(y[sub], X[sub])
        if t_ids is None:
            t_no = float(o2["beta"][j] / o2["se_ols"][j]) if o2["se_ols"][j] > 0 else float("nan")
        else:  # clustered by period on the non-overlapping periods
            tt = np.unique(t_ids[sub], return_inverse=True)[1]
            V2 = hac_cov(X[sub], o2["resid"], o2["XtX_inv"], 0, "uniform", tt)
            t_no = float(o2["beta"][j] / math.sqrt(V2[j, j])) if V2[j, j] > 0 else float("nan")
    p_nw, p_hh = _p_from_t(t_nw, sign), _p_from_t(t_hh, sign)
    return {
        "beta": b, "beta_all": [float(v) for v in o["beta"]], "n": n, "n_periods": n_t, "panel": t_ids is not None, "overlap_L": L, "nw_lag": nw_lag, "hh_lag": L,
        "hh_fallback": hh_fallback, "t_naive": float(t_naive), "t_nw": float(t_nw), "t_hh": float(t_hh), "t_nonoverlap": t_no,
        "n_nonoverlap": int(len(sub)), "p_naive": _p_from_t(t_naive, sign), "p_nw": p_nw, "p_hh": p_hh,
        "p_inference": float(np.nanmax([p_nw, p_hh])), "r2": o["r2"], "dw": o["dw"],
        "t_all_nw": [float(o["beta"][i] / math.sqrt(V_nw[i, i])) if V_nw[i, i] > 0 else float("nan") for i in range(X.shape[1])],
    }


# ====================================================================== bootstrap

def stationary_bootstrap_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano (1994) stationary bootstrap indices: geometric block lengths, circular wrap."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=np.int64)
    starts = rng.integers(0, n, n)
    new = rng.random(n) < p
    idx[0] = starts[0]
    for t in range(1, n):
        idx[t] = starts[t] if new[t] else (idx[t - 1] + 1) % n
    return idx


def _slope(y: np.ndarray, X: np.ndarray, j: int) -> float:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(b[j])


def bootstrap_slope(y: np.ndarray, X: np.ndarray, j: int, spec: GateSpec, rng: np.random.Generator,
                    t_ids: np.ndarray | None = None) -> dict[str, Any]:
    """Stationary block bootstrap of the slope; panels resample whole periods (all rows of a period move together)."""
    n = len(y) if t_ids is None else int(t_ids.max()) + 1
    mb = max(2 * (spec.overlap + 1), n ** (1 / 3))
    b0 = _slope(y, X, j)
    if t_ids is None:
        draws = (stationary_bootstrap_idx(n, mb, rng) for _ in range(spec.n_boot))
    else:
        order = np.argsort(t_ids, kind="stable")
        starts = np.searchsorted(t_ids[order], np.arange(n + 1))
        rows_of = [order[starts[t]: starts[t + 1]] for t in range(n)]
        draws = (np.concatenate([rows_of[t] for t in stationary_bootstrap_idx(n, mb, rng)]) for _ in range(spec.n_boot))
    bs = np.array([_slope(y[ix], X[ix], j) for ix in draws if len(ix) > X.shape[1] + 2])
    lo, hi = np.quantile(bs, [spec.alpha / 2, 1 - spec.alpha / 2])
    if spec.expected_sign == 0:
        p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        excl = bool(lo > 0 or hi < 0)
    else:
        p = float((spec.expected_sign * bs <= 0).mean())
        bound = np.quantile(spec.expected_sign * bs, spec.alpha)
        excl = bool(bound > 0)
    return {"beta": b0, "ci": [float(lo), float(hi)], "p_boot": p, "excludes_zero": excl, "mean_block": float(mb), "n_boot": spec.n_boot}


# ====================================================================== placebos

def _tstat(y: np.ndarray, X: np.ndarray, j: int, lag: int, t_ids: np.ndarray | None = None) -> float:
    o = ols(y, X)
    V = hac_cov(X, o["resid"], o["XtX_inv"], lag, "bartlett", t_ids)
    return float(o["beta"][j] / math.sqrt(V[j, j])) if V[j, j] > 0 else float("nan")


def placebo_shift(y: np.ndarray, X: np.ndarray, feat_cols: list[int], j: int, spec: GateSpec, rng: np.random.Generator,
                  t_ids: np.ndarray | None = None, g_ids: np.ndarray | None = None) -> dict[str, Any]:
    """Circularly shift the feature columns against the target (controls stay aligned). Panels: every group's feature
    is rolled by the same offset along its own time order."""
    n_t = len(y) if t_ids is None else int(t_ids.max()) + 1
    lag = max(nw_auto_lag(n_t), 2 * spec.overlap)
    t0 = _tstat(y, X, j, lag, t_ids)
    groups = [np.arange(len(y))] if g_ids is None else [np.where(g_ids == g)[0] for g in np.unique(g_ids)]
    if t_ids is not None:
        groups = [g[np.argsort(t_ids[g], kind="stable")] for g in groups]
    n_ref = int(np.median([len(g) for g in groups]))
    m = max(2 * (spec.overlap + 1), n_ref // 10)
    cand = np.arange(m, n_ref - m)
    if len(cand) == 0:
        return {"p": float("nan"), "reason": "series too short"}
    ks = cand if len(cand) <= spec.n_placebo else rng.choice(cand, spec.n_placebo, replace=False)
    ts = []
    for k in ks:
        Xs = X.copy()
        for g in groups:
            Xs[np.ix_(g, feat_cols)] = np.roll(X[np.ix_(g, feat_cols)], int(k) % max(len(g), 1), axis=0)
        ts.append(_tstat(y, Xs, j, lag, t_ids))
    ts = np.array(ts)
    ts = ts[np.isfinite(ts)]
    s = spec.expected_sign
    hits = (np.abs(ts) >= abs(t0)) if s == 0 else (s * ts >= s * t0)
    return {"t_obs": t0, "p": float((1 + hits.sum()) / (1 + len(ts))), "n": int(len(ts)), "t_placebo_q95": float(np.quantile(np.abs(ts), 0.95))}


def forward_sum(ret: np.ndarray, rows: np.ndarray, horizon: int) -> np.ndarray:
    """y_i = sum of ret[rows_i + 1 .. rows_i + horizon] (NaN where the window runs off the end)."""
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(ret))])
    out = np.full(len(rows), np.nan)
    ok = rows + horizon < len(ret)
    out[ok] = c[rows[ok] + horizon + 1] - c[rows[ok] + 1]
    return out


def placebo_sign(y: np.ndarray, X: np.ndarray, j: int, spec: GateSpec, ret: np.ndarray, rows: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Sign-randomised base returns -> rebuilt forward-sum target; the features are left untouched."""
    n = len(y)
    lag = max(nw_auto_lag(n), 2 * spec.overlap)
    t0 = _tstat(y, X, j, lag)
    ts = []
    for _ in range(spec.n_placebo):
        r = ret * rng.choice([-1.0, 1.0], len(ret))
        ys = forward_sum(r, rows, spec.horizon)
        ok = np.isfinite(ys)
        ts.append(_tstat(ys[ok], X[ok], j, lag))
    ts = np.array(ts)
    ts = ts[np.isfinite(ts)]
    s = spec.expected_sign
    hits = (np.abs(ts) >= abs(t0)) if s == 0 else (s * ts >= s * t0)
    return {"t_obs": t0, "p": float((1 + hits.sum()) / (1 + len(ts))), "n": int(len(ts))}


# ====================================================================== structural breaks

def _block_mean(a: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return a
    m = len(a) // size
    return a[: m * size].reshape(m, size, *a.shape[1:]).mean(axis=1)


def cusum_tests(y: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    """Brown-Durbin-Evans CUSUM (statsmodels bounds, 5%) and CUSUM-of-squares (asymptotic KS-type bound)."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import recursive_olsresiduals

    n, k = X.shape
    if n < 3 * k + 10:
        return {"skip": "too short"}
    res = sm.OLS(y, X).fit()
    skip = next((m for m in range(k + 1, n - 10) if np.linalg.matrix_rank(X[:m]) == k), None)
    if skip is None:
        return {"skip": "regressors never reach full rank (sparse feature)"}
    try:
        rr = recursive_olsresiduals(res, skip=skip, alpha=0.95)
    except (ValueError, np.linalg.LinAlgError) as e:
        return {"skip": f"recursive residuals failed: {str(e)[:80]}"}
    rresid = np.asarray(rr[0])[skip:]
    cus, ci = np.asarray(rr[5]), np.asarray(rr[6])
    m = min(len(cus), ci.shape[1]) if ci.ndim == 2 else len(cus)
    lo, hi = (ci[0][:m], ci[1][:m]) if ci.ndim == 2 else (-np.inf, np.inf)
    cross = np.where((cus[:m] < lo) | (cus[:m] > hi))[0]
    w2 = rresid[np.isfinite(rresid)] ** 2
    nn = len(w2)
    S = np.cumsum(w2) / w2.sum() if w2.sum() > 0 else np.zeros(nn)
    expd = np.arange(1, nn + 1) / nn
    dev = np.abs(S - expd)
    c0 = 1.358 / math.sqrt(max(nn / 2, 1))
    return {
        "skip_rows": skip, "cusum_break": bool(len(cross) > 0), "cusum_first_cross": int(cross[0] + skip) if len(cross) else None,
        "cusumsq_max_dev": float(dev.max()) if nn else float("nan"), "cusumsq_bound": c0,
        "cusumsq_break": bool(nn and dev.max() > c0), "cusumsq_argmax": int(dev.argmax() + skip) if nn else None,
    }


def _segment_ssr(y: np.ndarray, X: np.ndarray, h: int) -> np.ndarray:
    """SSR[i, j] of OLS on rows i..j-1 for every segment with length >= h (inf otherwise)."""
    n, q = X.shape
    Cxx = np.concatenate([np.zeros((1, q, q)), np.cumsum(X[:, :, None] * X[:, None, :], axis=0)])
    Cxy = np.concatenate([np.zeros((1, q)), np.cumsum(X * y[:, None], axis=0)])
    Cyy = np.concatenate([[0.0], np.cumsum(y * y)])
    ssr = np.full((n + 1, n + 1), np.inf)
    for i in range(0, n - h + 1):
        js = np.arange(i + h, n + 1)
        A = Cxx[js] - Cxx[i]
        bvec = Cxy[js] - Cxy[i]
        yy = Cyy[js] - Cyy[i]
        A = A + np.eye(q)[None] * 1e-12
        sol = np.linalg.solve(A, bvec[..., None])[..., 0]
        ssr[i, js] = np.maximum(yy - np.einsum("ij,ij->i", bvec, sol), 0.0)
    return ssr


def bai_perron(y: np.ndarray, X: np.ndarray, max_breaks: int = 3, trim: float = 0.15) -> dict[str, Any]:
    """Global SSR-minimising partitions with 1..max_breaks breaks (pure structural change, all coefficients break) via
    dynamic programming; sup-F(m) statistics, UDmax, and the BIC-selected number of breaks."""
    n, q = X.shape
    h = max(int(math.ceil(trim * n)), q + 2)
    if n < (max_breaks + 1) * h:
        max_breaks = max(n // h - 1, 0)
    if max_breaks < 1:
        return {"skip": "too short"}
    ssr = _segment_ssr(y, X, h)
    ssr0 = float(ssr[0, n])
    # opt[m][j] = min SSR of rows 0..j-1 split into m+1 segments; arg for back-tracking
    opt = [ssr[0].copy()]
    arg: list[np.ndarray] = [np.zeros(n + 1, dtype=int)]
    for m in range(1, max_breaks + 1):
        cur = np.full(n + 1, np.inf)
        a = np.zeros(n + 1, dtype=int)
        for j in range((m + 1) * h, n + 1):
            cand = opt[m - 1][: j - h + 1] + ssr[: j - h + 1, j]
            i = int(np.argmin(cand))
            cur[j], a[j] = cand[i], i
        opt.append(cur)
        arg.append(a)
    out: dict[str, Any] = {"n": n, "q": q, "trim": trim, "h_min": h, "ssr0": ssr0, "m": {}}
    crit = BP_CRIT_05.get(q)
    bic = {0: n * math.log(ssr0 / n) + q * math.log(n)}
    fstats = []
    for m in range(1, max_breaks + 1):
        ssr_m = float(opt[m][n])
        brk, j = [], n
        for mm in range(m, 0, -1):
            j = int(arg[mm][j])
            brk.append(j)
        brk = sorted(brk)
        F = ((n - (m + 1) * q) / (m * q)) * (ssr0 - ssr_m) / ssr_m if ssr_m > 0 else float("inf")
        fstats.append(F)
        cv = crit["supF"][m] if crit else None
        out["m"][m] = {"ssr": ssr_m, "breaks": brk, "supF": float(F), "crit05": cv, "significant": bool(cv is not None and F > cv)}
        bic[m] = n * math.log(ssr_m / n) + ((m + 1) * q + m) * math.log(n)
    ud = float(max(fstats))
    out["UDmax"] = ud
    out["UDmax_crit05"] = crit["UDmax"] if crit else None
    out["UDmax_significant"] = bool(crit is not None and ud > crit["UDmax"])
    out["bic_m"] = int(min(bic, key=bic.get))
    return out


def breaks(y: np.ndarray, X: np.ndarray, spec: GateSpec, dates: list | None = None, max_rows: int = 600) -> dict[str, Any]:
    """CUSUM / CUSUMSQ / Bai-Perron on the non-overlapping subsample, block-averaged to <= max_rows rows."""
    sub = np.arange(0, len(y), spec.overlap + 1)
    ys, Xs = y[sub], X[sub]
    blk = int(math.ceil(len(ys) / max_rows)) if len(ys) > max_rows else 1
    ys, Xs = _block_mean(ys, blk), _block_mean(Xs, blk)
    ds = None
    if dates is not None:
        dsub = [dates[i] for i in sub]
        ds = [dsub[min(i * blk, len(dsub) - 1)] for i in range(len(ys))]
    out: dict[str, Any] = {"rows": int(len(ys)), "block": blk}
    out["cusum"] = cusum_tests(ys, Xs)
    bp = bai_perron(ys, Xs)
    if ds is not None and "m" in bp:
        for m, v in bp["m"].items():
            v["break_dates"] = [str(ds[min(b, len(ds) - 1)]) for b in v["breaks"]]
    out["bai_perron"] = bp
    c = out["cusum"]
    out["any_break"] = bool(c.get("cusum_break") or c.get("cusumsq_break") or bp.get("UDmax_significant"))
    return out


# ====================================================================== stability

def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok])[0])


def _quarter(d: Any) -> str:
    if isinstance(d, (datetime, date)):
        return f"{d.year}Q{(d.month - 1) // 3 + 1}"
    d = np.datetime64(d, "D").astype(object)
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def stability(x: np.ndarray, y: np.ndarray, dates: list | None, spec: GateSpec, ret: np.ndarray | None = None,
              rows: np.ndarray | None = None, min_rows: int = 20) -> dict[str, Any]:
    ic_full = _spearman(x, y)
    out: dict[str, Any] = {"ic_full": ic_full}
    if dates is not None:
        q = np.array([_quarter(d) for d in dates])
        per = {}
        for k in sorted(set(q)):
            m = q == k
            if m.sum() >= min_rows:
                per[k] = _spearman(x[m], y[m])
        per = {k: v for k, v in per.items() if np.isfinite(v)}
        sgn = spec.expected_sign or (np.sign(ic_full) if np.isfinite(ic_full) and ic_full != 0 else 1)
        share = float(np.mean([np.sign(v) == sgn for v in per.values()])) if per else float("nan")
        out.update(ic_by_quarter=per, n_quarters=len(per), share_right_sign=share, sign_used=int(sgn))
    # half-life of the IC across lags of the base return, else of the feature's own persistence
    if ret is not None and rows is not None:
        K = max(4 * max(spec.horizon, 1), 20)
        ics = []
        for k in range(1, K + 1):
            pos = rows + k
            ok = pos < len(ret)
            tgt = ret[pos[ok]] if spec.target_kind == "return" else np.abs(ret[pos[ok]])
            ics.append(_spearman(x[ok], tgt))
        ics = np.array(ics)
        out["ic_by_lag"] = [float(v) for v in ics[: min(K, 30)]]
        if np.isfinite(ics[0]) and ics[0] != 0:
            hl = next((k + 1 for k in range(len(ics)) if np.isfinite(ics[k]) and abs(ics[k]) <= abs(ics[0]) / 2), None)
            out["ic_half_life"] = hl
        else:
            out["ic_half_life"] = None
    xx = x[np.isfinite(x)]
    if len(xx) > 10 and np.std(xx) > 0:
        rho = float(np.corrcoef(xx[:-1], xx[1:])[0, 1])
        out["feature_ar1"] = rho
        out["feature_half_life_rows"] = float(-math.log(2) / math.log(rho)) if 0 < rho < 1 else None
    return out


# ====================================================================== multiple testing

def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(((k, v) for k, v in pvals.items() if np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {k: float("nan") for k in pvals}
    run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def romano_wolf(t_obs: np.ndarray, t_boot: np.ndarray) -> np.ndarray:
    """Romano-Wolf (2005) step-down adjusted p-values for H0: theta_k <= 0 (one-sided, larger t = stronger).
    t_boot: (B, K) bootstrap t-statistics CENTRED at the observed estimates (i.e. drawn under the null)."""
    t_obs = np.asarray(t_obs, float)
    K = len(t_obs)
    order = np.argsort(-t_obs)
    adj = np.empty(K)
    prev = 0.0
    for r, k in enumerate(order):
        rest = order[r:]
        mx = t_boot[:, rest].max(axis=1)
        p = float((1 + (mx >= t_obs[k]).sum()) / (1 + len(mx)))
        prev = max(prev, p)
        adj[k] = prev
    return adj


def deflated_sharpe(x: np.ndarray, n_trials: int, var_sr: float, periods: int = 365) -> dict[str, Any]:
    """Bailey & Lopez de Prado (2014). SR and V[SR] per period (not annualised)."""
    from scipy.stats import kurtosis, norm, skew

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 20 or x.std(ddof=1) == 0:
        return {"dsr": float("nan"), "T": T}
    sr = float(x.mean() / x.std(ddof=1))
    g3, g4 = float(skew(x)), float(kurtosis(x, fisher=False))
    em = 0.5772156649
    N = max(int(n_trials), 1)
    sr0 = 0.0 if N == 1 else math.sqrt(max(var_sr, 0.0)) * ((1 - em) * norm.ppf(1 - 1 / N) + em * norm.ppf(1 - 1 / (N * math.e)))
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return {"sr": sr, "sr_ann": sr * math.sqrt(periods), "sr0_ann": sr0 * math.sqrt(periods), "T": T, "N": N, "var_sr": var_sr,
            "skew": g3, "kurt": g4, "psr0": float(norm.cdf(sr * math.sqrt(T - 1) / den)), "dsr": float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / den))}


def pbo_cscv(M: np.ndarray, blocks: int = 16) -> dict[str, Any]:
    """Combinatorially symmetric cross-validation PBO (Bailey, Borwein, Lopez de Prado, Zhu 2017) on a (T, K) matrix."""
    M = np.asarray(M, float)
    M = M[np.all(np.isfinite(M), axis=1)]
    T, K = M.shape
    if K < 2 or T < blocks * 5:
        return {"pbo": float("nan"), "reason": "need K >= 2 and T >= 5 * blocks"}
    edges = np.linspace(0, T, blocks + 1).astype(int)
    parts = [M[edges[i]: edges[i + 1]] for i in range(blocks)]
    sums = np.array([p.sum(0) for p in parts])
    sq = np.array([(p**2).sum(0) for p in parts])
    cnt = np.array([len(p) for p in parts])

    def sr(mask: np.ndarray) -> np.ndarray:
        n = cnt[mask].sum()
        m = sums[mask].sum(0) / n
        v = sq[mask].sum(0) / n - m**2
        return m / np.sqrt(np.maximum(v, 1e-18))

    logits = []
    for c in combinations(range(blocks), blocks // 2):
        ins = np.zeros(blocks, dtype=bool)
        ins[list(c)] = True
        a, b = sr(ins), sr(~ins)
        best = int(np.argmax(a))
        rank = (b < b[best]).sum() + 0.5 * ((b == b[best]).sum() - 1) + 1
        w = rank / (K + 1)
        logits.append(math.log(w / (1 - w)))
    lg = np.array(logits)
    return {"pbo": float((lg <= 0).mean()), "n_splits": int(len(lg)), "median_logit": float(np.median(lg)), "K": int(K), "T": int(T)}


# ====================================================================== the cards

def _mechanism(spec: GateSpec) -> dict[str, Any]:
    txt = (spec.mechanism or "").strip()
    return {"text": txt, "present": bool(txt), "prior_multiplier": 1.0 if txt else 0.5}


def _verdict(checks: dict[str, str]) -> str:
    if "fail" in checks.values():
        return "fail"
    core = ("stationarity", "inference", "bootstrap", "placebo")
    if all(checks.get(c) == "pass" for c in core) and checks.get("multiple_testing") in ("pass", "pending", None):
        return "pass" if all(v in ("pass", "pending", "skip") for v in checks.values()) else "pass_with_warnings"
    return "pass_with_warnings" if all(checks.get(c) in ("pass", "warn") for c in core) else "fail"


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    return o


def _resid_on(v: np.ndarray, Z: np.ndarray) -> np.ndarray:
    b, *_ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ b


def _panel_stationarity(y: np.ndarray, X: np.ndarray, C: np.ndarray | None, names: list[str], cnames: list[str],
                        g_ids: np.ndarray, t_ids: np.ndarray, alpha: float) -> tuple[dict, dict, dict, dict]:
    """ADF/KPSS per group (each group in time order); the panel order of a variable is its most common group order
    (ties -> ambiguous); balance flags are kept when they occur in more than half of the groups."""
    from collections import Counter

    per: dict[str, list] = {"__y__": [], **{n: [] for n in names}, **{n: [] for n in cnames}}
    flag_count: Counter = Counter()
    gs = np.unique(g_ids)
    used = 0
    for g in gs:
        r = np.where(g_ids == g)[0]
        r = r[np.argsort(t_ids[r], kind="stable")]
        if len(r) < 60:
            continue
        used += 1
        ys = adf_kpss(y[r], alpha)
        xs = {n: adf_kpss(X[r, i], alpha) for i, n in enumerate(names)}
        cs = {n: adf_kpss(C[r, i], alpha) for i, n in enumerate(cnames)} if C is not None else {}
        per["__y__"].append(ys)
        for n, v in {**xs, **cs}.items():
            per[n].append(v)
        R = np.column_stack([X[r], *([C[r]] if C is not None else [])])
        for f in balance(ys, {**xs, **cs}, y[r], R, alpha)["flags"]:
            flag_count[f] += 1

    def agg(lst: list) -> dict:
        if not lst:
            return {"order": None, "groups": 0}
        orders = Counter(str(v.get("order")) for v in lst)
        top = orders.most_common()
        o = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "ambiguous"
        o = int(o) if o in ("0", "1") else o
        return {"order": o, "groups": len(lst), "order_counts": dict(orders),
                "share_stationary": float(np.mean([v.get("verdict") == "stationary" for v in lst]))}

    y_st = agg(per["__y__"])
    x_st = {n: agg(per[n]) for n in names}
    c_st = {n: agg(per[n]) for n in cnames}
    bal = {"flags": [f for f, c in flag_count.items() if c > used / 2], "flag_counts": dict(flag_count), "groups": used}
    return y_st, x_st, c_st, bal


def predictive_gate(y: np.ndarray, X: np.ndarray, spec: GateSpec, feature_names: list[str] | None = None,
                    controls: np.ndarray | None = None, control_names: list[str] | None = None, dates: list | None = None,
                    ret: np.ndarray | None = None, rows: np.ndarray | None = None, run_breaks: bool = True,
                    time_ids: np.ndarray | None = None, group_ids: np.ndarray | None = None) -> dict[str, Any]:
    """Run the battery on y_i (target over `horizon` base periods after row i) vs features X_i known at row i.

    y, X, controls, dates and rows are row-aligned. `ret` (base-period returns) and `rows` (each row's base index, so
    y_i = sum ret[rows_i + 1 .. rows_i + horizon]) enable the sign-randomisation placebo and the IC half-life.
    The primary coefficient is the first feature column.

    Panels: pass time_ids (integer period rank, 0..T-1, shared across groups) and group_ids. Inference becomes
    Driscoll-Kraay (scores summed per period), the bootstrap resamples whole periods, the circular-shift placebo rolls every
    group's feature by the same offset, stationarity is tested per group, and breaks run on the per-period means.
    With controls, the stability and break diagnostics use the Frisch-Waugh partialled target and feature (both
    residualised on the constant and the controls), so they describe the incremental effect that is being tested."""
    rng = np.random.default_rng(spec.seed)
    y = np.asarray(y, float)
    X = np.atleast_2d(np.asarray(X, float).T).T if np.asarray(X).ndim == 1 else np.asarray(X, float)
    k_f = X.shape[1]
    feature_names = feature_names or [f"x{i}" for i in range(k_f)]
    C = None if controls is None else (np.asarray(controls, float).reshape(len(y), -1))
    control_names = control_names or ([f"c{i}" for i in range(C.shape[1])] if C is not None else [])
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1) & (np.all(np.isfinite(C), axis=1) if C is not None else True)
    y, X = y[ok], X[ok]
    C = C[ok] if C is not None else None
    d = [dates[i] for i in np.where(ok)[0]] if dates is not None else None
    rws = rows[ok] if rows is not None else None
    t_ids = None if time_ids is None else np.unique(np.asarray(time_ids)[ok], return_inverse=True)[1].astype(np.int64)
    g_ids = None if group_ids is None else np.asarray(group_ids)[ok]
    n = len(y)
    card: dict[str, Any] = {"gate": GATE_VERSION, "kind": "predictive", "spec": asdict(spec), "n": n,
                            "features": feature_names, "controls": control_names, "panel": t_ids is not None,
                            "n_groups": int(len(np.unique(g_ids))) if g_ids is not None else 1,
                            "start": str(min(d)) if d else None, "end": str(max(d)) if d else None}
    if n < 60:
        card.update(checks={"data": "fail"}, verdict="fail", reason="fewer than 60 usable rows")
        return _clean(card)
    D = np.column_stack([np.ones(n), *([C] if C is not None else []), X])
    j = D.shape[1] - k_f  # primary feature column in the design
    feat_cols = list(range(j, j + k_f))

    # stationarity and balance
    if g_ids is not None and t_ids is not None:
        y_st, x_st, c_st, bal = _panel_stationarity(y, X, C, feature_names, control_names, g_ids, t_ids, spec.alpha)
    else:
        y_st = adf_kpss(y, spec.alpha)
        x_st = {nm: adf_kpss(X[:, i], spec.alpha) for i, nm in enumerate(feature_names)}
        c_st = {nm: adf_kpss(C[:, i], spec.alpha) for i, nm in enumerate(control_names)} if C is not None else {}
        R = np.column_stack([X, *([C] if C is not None else [])])
        bal = balance(y_st, {**x_st, **c_st}, y, R, spec.alpha)
    inf = inference(y, D, j, spec.horizon, spec.step, spec.expected_sign, t_ids)
    if t_ids is None and np.isfinite(inf["r2"]) and np.isfinite(inf["dw"]) and inf["r2"] > inf["dw"]:
        bal["flags"].append("granger_newbold_r2_gt_dw")
    card["stationarity"] = {"target": y_st, "features": x_st, "controls": c_st, "balance": bal}
    card["inference"] = inf
    card["bootstrap"] = bootstrap_slope(y, D, j, spec, rng, t_ids)
    pl_shift = placebo_shift(y, D, feat_cols, j, spec, rng, t_ids, g_ids)
    pl_sign: dict[str, Any] = {"skip": "vol target" if spec.target_kind != "return" else "no base returns supplied"}
    if spec.target_kind == "return" and ret is not None and rws is not None and t_ids is None:
        pl_sign = placebo_sign(y, D, j, spec, np.asarray(ret, float), rws, rng)
    elif spec.target_kind == "return" and t_ids is not None:
        pl_sign = {"skip": "panel: use the circular shift (and the study's own date-shuffle placebo)"}
    card["placebo"] = {"circular_shift": pl_shift, "sign_randomised": pl_sign}

    # partialled series for the diagnostics
    if C is not None:
        Z = np.column_stack([np.ones(n), C])
        y_p, x_p = _resid_on(y, Z), _resid_on(X[:, 0], Z)
    else:
        y_p, x_p = y, X[:, 0]
    if run_breaks:
        if t_ids is not None:
            T = int(t_ids.max()) + 1
            cnt = np.bincount(t_ids, minlength=T).astype(float)
            ym = np.bincount(t_ids, y_p, minlength=T) / np.maximum(cnt, 1)
            xm = np.bincount(t_ids, x_p, minlength=T) / np.maximum(cnt, 1)
            keep = cnt > 0
            dm = None
            if d is not None:
                first = {}
                for i, t in enumerate(t_ids):
                    first.setdefault(int(t), d[i])
                dm = [first[t] for t in range(T) if keep[t]]
            card["breaks"] = breaks(ym[keep], np.column_stack([np.ones(keep.sum()), xm[keep]]), spec, dm)
            card["breaks"]["on"] = "per-period means of the partialled target and feature"
        else:
            card["breaks"] = breaks(y_p, np.column_stack([np.ones(n), x_p]), spec, d)
    else:
        card["breaks"] = {"skip": "disabled"}
    card["stability"] = stability(x_p, y_p, d, spec, None if (ret is None or t_ids is not None) else np.asarray(ret, float),
                                  None if t_ids is not None else rws)
    card["mechanism"] = _mechanism(spec)
    card["multiple_testing"] = {"status": "pending (finalize_family)"}

    a = spec.alpha
    fl = bal["flags"]
    hard = [f for f in fl if f.startswith(("unbalanced", "spurious_regression"))]
    soft = [f for f in fl if f.startswith(("ambiguous_order", "cointegrated_needs_ecm", "granger_newbold"))]
    checks = {
        "stationarity": "fail" if hard or y_st.get("order") == 1 else "warn" if soft or y_st.get("order") != 0 else "pass",
        "inference": "pass" if inf["p_inference"] < a else "fail",
        "bootstrap": "pass" if card["bootstrap"]["excludes_zero"] else "fail",
        "placebo": "pass" if (pl_shift.get("p", 1) < a and (pl_sign.get("p", 0) < a if "p" in pl_sign else True)) else "fail",
        "breaks": "warn" if card["breaks"].get("any_break") else "pass",
        "stability": _stab_check(card["stability"]),
        "mechanism": "pass" if card["mechanism"]["present"] else "warn",
        "multiple_testing": "pending",
    }
    card["checks"] = checks
    card["verdict"] = _verdict(checks)
    return _clean(card)


def _stab_check(st: dict) -> str:
    s, nq = st.get("share_right_sign"), st.get("n_quarters", 0)
    if s is None or not np.isfinite(s) or nq < 4:
        return "warn"
    return "pass" if s >= 0.6 else "warn" if s >= 0.5 else "fail"


def strategy_gate(pnl: np.ndarray, spec: GateSpec, dates: list | None = None, positions: np.ndarray | None = None,
                  returns: np.ndarray | None = None, variants: np.ndarray | None = None, var_sr: float | None = None,
                  periods: int = 365) -> dict[str, Any]:
    """Battery on a strategy return stream (one row per period, risk units, net of costs).

    positions / returns: (T, K) panels with gross_t = mean_k positions[t, k] * returns[t, k] (returns already shifted so
    that row t is the return earned by the position held at t). They enable the signal placebos (circular shift of the
    positions per column by a common offset; one random sign per period applied to every column, so cross-sectional
    co-movement is kept) and the edge half-life. variants: (T, V) matrix of sibling configurations for PBO / V[SR]."""
    rng = np.random.default_rng(spec.seed)
    x = np.asarray(pnl, float)
    ok = np.isfinite(x)
    x = x[ok]
    d = [dates[i] for i in np.where(ok)[0]] if dates is not None else None
    n = len(x)
    card: dict[str, Any] = {"gate": GATE_VERSION, "kind": "strategy", "spec": asdict(spec), "n": n,
                            "start": str(d[0]) if d else None, "end": str(d[-1]) if d else None}
    if n < 60:
        card.update(checks={"data": "fail"}, verdict="fail", reason="fewer than 60 usable rows")
        return _clean(card)
    D = np.ones((n, 1))
    st = adf_kpss(x, spec.alpha)
    card["stationarity"] = {"target": st, "balance": {"flags": [] if st.get("order") == 0 else [f"stream_order:{st.get('order')}"]}}
    inf = inference(x, D, 0, spec.horizon, spec.step, spec.expected_sign or 1)
    inf["sharpe_ann"] = float(x.mean() / x.std(ddof=1) * math.sqrt(periods)) if x.std(ddof=1) > 0 else float("nan")
    card["inference"] = inf
    sp = GateSpec(**{**asdict(spec), "expected_sign": spec.expected_sign or 1})
    bs = bootstrap_slope(x, D, 0, sp, rng)
    # bootstrap of the annualised Sharpe as well
    mb = bs["mean_block"]
    shs = []
    for _ in range(spec.n_boot):
        ix = stationary_bootstrap_idx(n, mb, rng)
        v = x[ix]
        shs.append(v.mean() / v.std(ddof=1) * math.sqrt(periods) if v.std(ddof=1) > 0 else np.nan)
    shs = np.array(shs)
    bs["sharpe_ci"] = [float(np.nanquantile(shs, spec.alpha / 2)), float(np.nanquantile(shs, 1 - spec.alpha / 2))]
    card["bootstrap"] = bs

    placebo: dict[str, Any] = {"skip": "no positions / returns supplied"}
    edge: dict[str, Any] = {}
    if positions is not None and returns is not None:
        P = np.asarray(positions, float)[ok] if len(positions) == len(ok) else np.asarray(positions, float)
        Rt = np.asarray(returns, float)[ok] if len(returns) == len(ok) else np.asarray(returns, float)
        placebo, edge = _strategy_placebos(P, Rt, spec, rng)
    card["placebo"] = placebo
    card["breaks"] = breaks(x, D, spec, d)
    # per-quarter Sharpe sign rather than an IC (the stream is its own target)
    stab: dict[str, Any] = {"n_quarters": 0}
    if d is not None:
        q = np.array([_quarter(v) for v in d])
        per = {k: float(x[q == k].mean() / x[q == k].std(ddof=1) * math.sqrt(periods)) for k in sorted(set(q)) if (q == k).sum() >= 20 and x[q == k].std(ddof=1) > 0}
        stab = {"sharpe_by_quarter": per, "n_quarters": len(per), "share_right_sign": float(np.mean([v > 0 for v in per.values()])) if per else float("nan")}
    stab.update(edge)
    card["stability"] = stab
    mt: dict[str, Any] = {}
    vs = var_sr
    if variants is not None:
        V = np.asarray(variants, float)
        srs = [np.nanmean(V[:, i]) / np.nanstd(V[:, i], ddof=1) for i in range(V.shape[1]) if np.nanstd(V[:, i], ddof=1) > 0]
        vs = float(np.var(srs, ddof=1)) if vs is None and len(srs) > 1 else vs
        mt["pbo"] = pbo_cscv(V)
    mt["dsr"] = deflated_sharpe(x, spec.n_trials, vs if vs is not None else 0.0, periods)
    card["multiple_testing"] = mt
    card["mechanism"] = _mechanism(spec)
    a = spec.alpha
    pbo = mt.get("pbo", {}).get("pbo")
    checks = {
        "stationarity": "pass" if st.get("order") == 0 else "warn" if st.get("order") == "ambiguous" else "fail",
        "inference": "pass" if inf["p_inference"] < a else "fail",
        "bootstrap": "pass" if bs["excludes_zero"] else "fail",
        "placebo": "skip" if "skip" in placebo else ("pass" if placebo.get("p_shift", 1) < a and placebo.get("p_sign", 1) < a else "fail"),
        "breaks": "warn" if card["breaks"].get("any_break") else "pass",
        "stability": _stab_check(stab),
        "multiple_testing": "pass" if (mt["dsr"].get("dsr", 0) or 0) > 0.95 and (pbo is None or not np.isfinite(pbo) or pbo < 0.5) else "fail",
        "mechanism": "pass" if card["mechanism"]["present"] else "warn",
    }
    if checks["placebo"] == "skip":
        checks["placebo"] = "warn"
    card["checks"] = checks
    card["verdict"] = _verdict(checks)
    return _clean(card)


def _strategy_placebos(P: np.ndarray, R: np.ndarray, spec: GateSpec, rng: np.random.Generator) -> tuple[dict, dict]:
    T, K = P.shape

    def gross_t(Pm: np.ndarray, Rm: np.ndarray) -> float:
        g = np.nanmean(Pm * Rm, axis=1)
        g = g[np.isfinite(g)]
        if len(g) < 20 or g.std(ddof=1) == 0:
            return float("nan")
        m, s = g.mean(), g.std(ddof=1)
        L = max(nw_auto_lag(len(g)), 2 * spec.overlap)
        e = g - m
        var = e @ e / len(g)
        for k in range(1, L + 1):
            var += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / len(g)
        return float(m / math.sqrt(max(var, 1e-300) / len(g))) if s > 0 else float("nan")

    t0 = gross_t(P, R)
    m = max(10, T // 10)
    ks = rng.choice(np.arange(m, T - m), min(spec.n_placebo, T - 2 * m), replace=False)
    t_shift = np.array([gross_t(np.roll(P, int(k), axis=0), R) for k in ks])
    t_sign = np.array([gross_t(P, R * rng.choice([-1.0, 1.0], T)[:, None]) for _ in range(spec.n_placebo)])
    t_shift, t_sign = t_shift[np.isfinite(t_shift)], t_sign[np.isfinite(t_sign)]
    plc = {"t_gross": t0, "p_shift": float((1 + (t_shift >= t0).sum()) / (1 + len(t_shift))), "n_shift": int(len(t_shift)),
           "p_sign": float((1 + (t_sign >= t0).sum()) / (1 + len(t_sign))), "n_sign": int(len(t_sign))}
    # edge decay: mean of positions[t] * returns[t + k], k = 0..K (k = 0 is the actual holding period)
    lags = list(range(0, 61))
    e = []
    for k in lags:
        e.append(float(np.nanmean(P[: T - k] * R[k:])) if k < T else float("nan"))
    e = np.array(e)
    hl = next((k for k in lags[1:] if np.isfinite(e[k]) and abs(e[k]) <= abs(e[0]) / 2), None) if e[0] != 0 else None
    return plc, {"edge_by_lag": [float(v) for v in e[:31]], "edge_half_life": hl}


def finalize_family(cards: dict[str, dict], alpha: float = 0.05, t_boot: np.ndarray | None = None) -> dict[str, dict]:
    """Holm across the family on p_inference (and Romano-Wolf when centred bootstrap t's (B, K) are given, K in the
    order of `cards`). Updates checks / verdicts in place and returns the cards."""
    ps = {k: c.get("inference", {}).get("p_inference", float("nan")) for k, c in cards.items()}
    ps = {k: (v if v is not None else float("nan")) for k, v in ps.items()}
    adj = holm(ps)
    rw = None
    if t_boot is not None:
        t_obs = np.array([cards[k]["inference"]["t_nw"] * (cards[k]["spec"]["expected_sign"] or 1) for k in cards])
        rw = dict(zip(cards, romano_wolf(t_obs, t_boot), strict=True))
    for k, c in cards.items():
        mt = {"family": list(cards), "method": "holm", "p_raw": ps[k], "p_holm": adj[k]}
        if rw is not None:
            mt["p_romano_wolf"] = float(rw[k])
        c["multiple_testing"] = _clean(mt)
        if "checks" in c and c.get("kind") == "predictive":
            c["checks"]["multiple_testing"] = "pass" if np.isfinite(adj[k]) and adj[k] < alpha else "fail"
            c["verdict"] = _verdict(c["checks"])
    return cards


def write_card(card: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(card), indent=1, default=str), encoding="utf-8")
    return path


def summary_line(card: dict) -> str:
    """One line per card for reports: verdict and the key numbers."""
    inf = card.get("inference", {})
    ch = card.get("checks", {})
    bad = ",".join(f"{k}={v}" for k, v in ch.items() if v not in ("pass", "pending"))
    return (f"{card.get('spec', {}).get('name')}: {card.get('verdict')} | n={card.get('n')} t_naive={_f(inf.get('t_naive'))} "
            f"t_NW={_f(inf.get('t_nw'))} t_HH={_f(inf.get('t_hh'))} p={_f(inf.get('p_inference'), 4)} | {bad}")


def _f(v: Any, nd: int = 2) -> str:
    return "nan" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"
