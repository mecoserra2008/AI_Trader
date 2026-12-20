"""HFFX statistics: DM tests, Holm, trade / day aggregation in risk units, purged walk-forward selection, CPCV PBO, deflated
Sharpe, block-bootstrap Sharpe differences, Cochran Q / I^2, Clopper-Pearson. Shared by every HFFX family.

Conventions (registered block HFFX): trades are booked on their ENTRY day (UTC), segment by entry (llm_in_sample before
2026-07-01); R = net / risk at entry; daily R sums -> Sharpe x sqrt(365); NW lag 5; trade means clustered by entry day.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import polars as pl
from scipy import stats

DAY = 86_400_000
LAGS = 5


def nw_t(x: np.ndarray, lags: int = LAGS) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_upper(t: float) -> float:
    """One-sided p for H1: mean > 0."""
    return float(stats.norm.sf(t)) if np.isfinite(t) else float("nan")


def holm(p: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def sharpe(x: np.ndarray, periods: int = 365) -> float:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def dm(loss_model: np.ndarray, loss_ref: np.ndarray, day: np.ndarray) -> dict:
    """Diebold-Mariano on per-day mean loss differentials d = loss_ref - loss_model (> 0: the model is better), NW lag 5,
    one-sided p for H1: the model is better."""
    d = np.asarray(loss_ref, float) - np.asarray(loss_model, float)
    ok = np.isfinite(d)
    if ok.sum() < 20:
        return {"n": int(ok.sum()), "days": 0, "mean_d": float("nan"), "t": float("nan"), "p": float("nan")}
    df = pl.DataFrame({"day": np.asarray(day)[ok], "d": d[ok]}).group_by("day").agg(pl.col("d").mean()).sort("day")
    t = nw_t(df["d"].to_numpy())
    return {"n": int(ok.sum()), "days": df.height, "mean_d": float(d[ok].mean()), "t": t, "p": p_upper(t)}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def cochran_q(means: np.ndarray, ses: np.ndarray) -> dict:
    m, s = np.asarray(means, float), np.asarray(ses, float)
    ok = np.isfinite(m) & np.isfinite(s) & (s > 0)
    m, s = m[ok], s[ok]
    k = len(m)
    if k < 2:
        return {"k": k, "Q": float("nan"), "p": float("nan"), "I2": float("nan")}
    w = 1 / s ** 2
    mu = float((w * m).sum() / w.sum())
    q = float((w * (m - mu) ** 2).sum())
    p = float(stats.chi2.sf(q, k - 1))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return {"k": k, "Q": q, "p": p, "I2": i2, "pooled": mu, "pooled_se": float(1 / math.sqrt(w.sum()))}


# ------------------------------------------------------------------ trades -> stats


def with_r(tr: pl.DataFrame, cost_mult: float = 1.0) -> pl.DataFrame:
    """Adds net, R, R_sig (net / per-bar sigma), day (entry day index), seg (0 IS / 1 HO)."""
    cut = 1_782_864_000_000  # 2026-07-01 00:00 UTC
    return tr.with_columns(
        (pl.col("gross") - cost_mult * pl.col("cost") - pl.col("fund")).alias("net"),
    ).with_columns(
        (pl.col("net") / pl.col("risk")).alias("R"),
        (pl.col("gross") / pl.col("risk")).alias("gR"),
        (cost_mult * pl.col("cost") / pl.col("risk")).alias("cR"),
        (pl.col("net") / pl.col("sig")).alias("R_sig"),
        (pl.col("entry_ts") // DAY).cast(pl.Int64).alias("day"),
        (pl.col("entry_ts") >= cut).cast(pl.Int8).alias("seg"),
    )


def trade_mean(tr: pl.DataFrame, col: str = "R") -> dict:
    """Mean per trade with an entry-day clustered SE; one-sided p for mean > 0."""
    n = tr.height
    if n < 2:
        return {"n": n, "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    g = tr.group_by("day").agg(pl.len().alias("k"), pl.col(col).sum().alias("s"))
    m = float(tr[col].mean())
    k, s = g["k"].to_numpy(), g["s"].to_numpy()
    se = math.sqrt(float(np.sum((s - k * m) ** 2))) / n
    t = m / se if se > 0 else float("nan")
    return {"n": n, "mean": m, "se": se, "t": t, "p": p_upper(t), "days": g.height}


def daily(tr: pl.DataFrame, days: np.ndarray, col: str = "R") -> np.ndarray:
    """Daily sums over the given calendar days (zeros on days without trades)."""
    g = tr.group_by("day").agg(pl.col(col).sum())
    out = np.zeros(len(days))
    if g.height:
        idx = np.searchsorted(days, g["day"].to_numpy())
        ok = (idx < len(days)) & (days[np.minimum(idx, len(days) - 1)] == g["day"].to_numpy())
        np.add.at(out, idx[ok], g[col].to_numpy()[ok])
    return out


def summary(tr: pl.DataFrame, days: np.ndarray) -> dict:
    """Per-trade and per-day metrics of one book (already filtered to a segment)."""
    tm = trade_mean(tr)
    d = daily(tr, days)
    out = {"trades": tr.height, "R_mean": tm["mean"], "R_se": tm["se"], "t_trade": tm["t"], "p_trade": tm["p"],
           "sharpe": sharpe(d), "t_nw": nw_t(d), "days": len(days)}
    if tr.height:
        out.update({"gross_R": float(tr["gR"].mean()), "cost_R": float(tr["cR"].mean()), "gross_bp": float(tr["gross"].mean() * 1e4),
                    "cost_bp": float(tr["cost"].mean() * 1e4), "fund_bp": float(tr["fund"].mean() * 1e4), "net_bp": float(tr["net"].mean() * 1e4),
                    "hit": float((tr["net"] > 0).mean()), "R_sig_mean": float(tr["R_sig"].mean())})
    return out


# ------------------------------------------------------------------ selection, CPCV, PBO, DSR


def _sr_cols(M: np.ndarray) -> np.ndarray:
    sd = M.std(0, ddof=1)
    return np.where(sd > 0, M.mean(0) / np.where(sd > 0, sd, 1), -np.inf)


def pick(M: np.ndarray, rows: np.ndarray) -> int:
    s = _sr_cols(M[rows])
    return int(np.argmax(s))


def walk_forward(M: np.ndarray, k: int = 5, embargo: int = 1) -> tuple[np.ndarray, list[int]]:
    """Expanding purged walk-forward on a [T, K] daily matrix: fold f (1..k-1) selects on days before it (minus the
    embargo) and is scored on its own days. Returns the OOS day indices' selected column (-1 where not scored)."""
    T = M.shape[0]
    sel = np.full(T, -1)
    picks = []
    edges = np.linspace(0, T, k + 1).astype(int)
    for f in range(1, k):
        a, b = edges[f], edges[f + 1]
        tr = np.arange(0, max(a - embargo, 1))
        j = pick(M, tr)
        sel[a:b] = j
        picks.append(j)
    return sel, picks


def cpcv_pbo(M: np.ndarray, groups: int = 10, k: int = 2, embargo: int = 1) -> dict:
    """CPCV (N groups, k test groups): in each split the best train-Sharpe column is chosen; PBO = share of splits where its
    test Sharpe ranks at or below the median of the columns (logit <= 0). Also the median test Sharpe of the chosen column."""
    T, K = M.shape
    if K < 2 or T < groups * 5:
        return {"pbo": float("nan"), "splits": 0}
    G = np.array_split(np.arange(T), groups)
    lg, oos = [], []
    for c in itertools.combinations(range(groups), k):
        te = np.concatenate([G[g] for g in c])
        bad = np.zeros(T, bool)
        for g in c:
            bad[max(G[g][0] - embargo, 0): G[g][-1] + embargo + 1] = True
        j = pick(M, np.flatnonzero(~bad))
        s = _sr_cols(M[te])
        s = np.where(np.isfinite(s), s, -1e9)
        rank = (np.sum(s < s[j]) + 0.5 * (np.sum(s == s[j]) - 1) + 1) / (K + 1)
        lg.append(math.log(rank / (1 - rank)))
        oos.append(float(s[j]) * math.sqrt(365) if s[j] > -1e8 else float("nan"))
    lg = np.array(lg)
    return {"pbo": float((lg <= 0).mean()), "splits": len(lg), "oos_sharpe_median": float(np.nanmedian(oos))}


def dsr(x: np.ndarray, n_trials: int, var_sr: float) -> float:
    from ai_trader.research.econ_gate import deflated_sharpe
    r = deflated_sharpe(np.asarray(x, float), n_trials, var_sr, periods=365)
    return float(r.get("dsr", float("nan")))


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, B: int = 2000, seed: int = 11) -> dict:
    """Day-resampling bootstrap (block = 1 day) of Sharpe(a) - Sharpe(b) on aligned daily series; one-sided p for > 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n < 20:
        return {"diff": float("nan"), "p": float("nan")}
    rng = np.random.default_rng(seed)
    d0 = sharpe(a) - sharpe(b)
    ds = np.empty(B)
    for i in range(B):
        ix = rng.integers(0, n, n)
        ds[i] = sharpe(a[ix]) - sharpe(b[ix])
    ds = ds[np.isfinite(ds)]
    p = float(np.mean(ds - d0 >= d0)) if len(ds) else float("nan")       # centred bootstrap p for H1: diff > 0
    return {"diff": d0, "p": p, "boot_sd": float(ds.std(ddof=1)) if len(ds) > 1 else float("nan")}
