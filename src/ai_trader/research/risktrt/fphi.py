"""H-TRT-FPHI: is a coin's own funding decay rate a persistent trait? Does a per-coin phi (per 8 h, estimated on the coin's
earlier extreme episodes and shrunk to the pooled 0.85) forecast its later realised 24 h funding at decile extremes better
than the desk's pooled 0.85 (desk/xs.py FUNDING_PHI_8H, decay_cost)?

Origins, features and eligibility are READAUD's (readaud.fread.merged_series / origins / origin_features / eligible: 00:00 UTC
settlements with a full 90-day history, last print in its trailing-90-day top / bottom decile, last != 0, no interval switch
in [t - 7 d, t + 7 d], every expected settlement present).

Prediction of the next 24 h settled rates: decay24(phi) = sum_{j=1..n} mu + phi^(j iv / 8) (last - mu), n = round(24 / iv),
mu = the 90-day window mean (= xs.decay_cost). Error: NAE = |real24 - decay24(phi)| / (|last| n), the absolute error in units
of the last-print 24 h run-rate (defined when the payer received net funding, unlike a log error).

phi_hat(coin) = argmin over the grid 0.00, 0.01, .., 0.99 of the median NAE over the coin's estimation origins; episodes =
maximal runs of consecutive daily extreme origins on the same side; phi_coin = w phi_hat + (1 - w) 0.85, w = n_ep / (n_ep + 20)
(fixed a priori); eligible coins have >= 20 episodes in the estimation window (TW-1: >= 20 events for one parameter).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.risktrt import common as C

PHI_POOL = 0.85
PHI_GRID = np.round(np.arange(0.0, 1.0, 0.01), 2)
KAPPA = 20
MIN_EP = 20
RATIO_BAR = 0.9
B_BOOT = 2000
WIN = {"IS": {"est": (C.ms(2021, 1, 1), C.ms(2024, 1, 1)), "score": (C.ms(2024, 1, 1), C.CUT - C.DAY + 1)},
       "HO": {"est": (C.ms(2024, 12, 1), C.CUT), "score": (C.CUT, C.ms(2026, 12, 12))}}
WIN7 = 7 * C.DAY


def decay24(last: np.ndarray, mu: np.ndarray, iv: np.ndarray, phi) -> np.ndarray:
    """Vectorised xs.decay_cost(last, mu, iv, 24, phi) for arrays of origins (phi scalar or per origin)."""
    last, mu, iv = np.asarray(last, float), np.asarray(mu, float), np.asarray(iv, float)
    phi = np.broadcast_to(np.asarray(phi, float), last.shape)
    n = np.rint(24.0 / iv).astype(int)
    out = np.empty(len(last))
    for k in np.unique(n):
        m = n == k
        steps = np.arange(1, k + 1)[None, :] * iv[m][:, None] / 8.0
        out[m] = (mu[m][:, None] + phi[m][:, None] ** steps * (last[m] - mu[m])[:, None]).sum(axis=1)
    return out


def nae(df: pl.DataFrame, phi) -> np.ndarray:
    last, mu, iv, real = (df[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
    n = np.rint(24.0 / iv)
    return np.abs(real - decay24(last, mu, iv, phi)) / (np.abs(last) * n)


def origins_all(symbols: list[str] | None = None) -> pl.DataFrame:
    """Every READAUD-eligible extreme origin of every merged-series symbol (no segment filter), with real24."""
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F

    syms = symbols or crypto_symbols()
    rows = []
    for sym in syms:
        ts, r = F.merged_series(sym)
        o = F.origins(ts)
        if not len(o):
            continue
        f = F.origin_features(ts, r, o, realised=True)
        d = {"symbol": [sym] * len(o), "t": ts[o]}
        d.update(f)
        rows.append(pl.DataFrame(d))
    df = pl.concat(rows, how="vertical_relaxed")
    el = F.eligible(df).with_columns((pl.col("pct") >= F.DECILE_HI).alias("top"))
    return el.filter(pl.col("t") + WIN7 <= C.ms(2026, 12, 18, 16))


def crypto_symbols() -> list[str]:
    """Merged-series symbols (altwk + lake funding) that the latest lake instruments snapshot does not file as TradFi
    (stock / ETF / commodity / forex / innovation; readaud.common.is_tradfi). The decay line and the guard concern crypto."""
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F

    types = RC.lake_symbol_types()
    return sorted(s for s in set(RC.altwk_symbols()) | set(F._lake_series()) if not RC.is_tradfi(s, types))


def episodes(t: np.ndarray, top: np.ndarray) -> int:
    """Maximal runs of consecutive daily origins (1-day steps) on the same side."""
    if len(t) == 0:
        return 0
    o = np.argsort(t)
    t, top = np.asarray(t)[o], np.asarray(top)[o]
    new = np.r_[True, (np.diff(t) != C.DAY) | (top[1:] != top[:-1])]
    return int(new.sum())


def fit(est: pl.DataFrame) -> pl.DataFrame:
    """Per coin: episodes, phi_hat (grid argmin of the median NAE), phi_coin (shrunk). Grid-edge choices are flagged."""
    out = []
    for (sym,), g in est.group_by(["symbol"]):
        n_ep = episodes(g["t"].to_numpy(), g["top"].to_numpy())
        if n_ep < MIN_EP:
            continue
        med = np.array([np.median(nae(g, p)) for p in PHI_GRID])
        ph = float(PHI_GRID[int(np.argmin(med))])
        w = n_ep / (n_ep + KAPPA)
        out.append({"symbol": sym, "n_ep": n_ep, "n_origins": g.height, "phi_hat": ph, "w": w, "phi_coin": w * ph + (1 - w) * PHI_POOL,
                    "edge": ph in (float(PHI_GRID[0]), float(PHI_GRID[-1]))})
    return pl.DataFrame(out)


def fit_pool(est: pl.DataFrame, coins: list[str]) -> float:
    g = est.filter(pl.col("symbol").is_in(coins))
    med = np.array([np.median(nae(g, p)) for p in PHI_GRID])
    return float(PHI_GRID[int(np.argmin(med))])


def window(df: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    return df.filter((pl.col("t") >= lo) & (pl.col("t") < hi))


def counts(df: pl.DataFrame) -> dict:
    out = {}
    for sg, w in WIN.items():
        est = window(df, *w["est"])
        sc = window(df, *w["score"])
        ep = {s: episodes(g["t"].to_numpy(), g["top"].to_numpy()) for (s,), g in est.group_by(["symbol"])}
        coins = sorted(s for s, n in ep.items() if n >= MIN_EP)
        out[sg] = {"est_origins": est.height, "est_symbols": len(ep), "eligible_coins": len(coins),
                   "score_origins_eligible_coins": sc.filter(pl.col("symbol").is_in(coins)).height,
                   "score_coins": sc.filter(pl.col("symbol").is_in(coins))["symbol"].n_unique(),
                   "episodes_median": float(np.median([ep[s] for s in coins])) if coins else None}
    return out


def ratio_boot(e_c: np.ndarray, e_p: np.ndarray, coin: np.ndarray, B: int = B_BOOT, seed: int = C.SEED) -> np.ndarray:
    """Coin-cluster bootstrap of median(e_c) / median(e_p) over origins (whole coins resampled)."""
    uc, inv = np.unique(coin, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    ec, ep = e_c[order], e_p[order]
    st = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(uc)))]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(uc), len(uc))
        idx = np.concatenate([np.arange(st[k], st[k + 1]) for k in pick])
        out[b] = np.median(ec[idx]) / np.median(ep[idx])
    return out


def seg_stats(df: pl.DataFrame, sg: str, B: int = B_BOOT) -> dict:
    from scipy.stats import t as tdist

    w = WIN[sg]
    est = window(df, *w["est"])
    sc = window(df, *w["score"])
    fits = fit(est)
    if fits.height < 6:
        return {"coins": fits.height, "pass": False, "fail": False}
    coins = fits["symbol"].to_list()
    phi_pool_hat = fit_pool(est, coins)
    sc = sc.filter(pl.col("symbol").is_in(coins)).join(fits.select("symbol", "phi_coin"), on="symbol")
    e_c = nae(sc, sc["phi_coin"].to_numpy())
    e_p = nae(sc, PHI_POOL)
    e_q = nae(sc, phi_pool_hat)
    coin = sc["symbol"].to_numpy()
    R = float(np.median(e_c) / np.median(e_p))
    draws = ratio_boot(e_c, e_p, coin, B)
    R_ctrl = float(np.median(e_c) / np.median(e_q))
    d_ctrl = ratio_boot(e_c, e_q, coin, B, seed=C.SEED + 1)
    # analytic companion: per-coin ln(median NAE_coin / median NAE_pooled), one-sample t across coins (H1 mean < 0)
    lr = np.array([math.log(np.median(e_c[coin == s]) / np.median(e_p[coin == s])) for s in np.unique(coin)
                   if np.median(e_p[coin == s]) > 0 and np.median(e_c[coin == s]) > 0])
    t = float(lr.mean() / (lr.std(ddof=1) / math.sqrt(len(lr)))) if len(lr) > 2 and lr.std(ddof=1) > 0 else float("nan")
    ub95, lb95 = float(np.quantile(draws, 0.95)), float(np.quantile(draws, 0.05))
    return {"coins": fits.height, "score_coins": int(len(np.unique(coin))), "score_origins": sc.height,
            "R": R, "lb95": lb95, "ub95": ub95, "p_lt1": C.p_le_boot(draws, 1.0), "p_ge_bar": C.p_ge_boot(draws, RATIO_BAR),
            "median_nae_coin": float(np.median(e_c)), "median_nae_pooled": float(np.median(e_p)),
            "pass": bool(R < RATIO_BAR and ub95 < 1.0), "fail": bool(lb95 > RATIO_BAR),
            "control": {"phi_pool_hat": phi_pool_hat, "R_ctrl": R_ctrl, "lb95": float(np.quantile(d_ctrl, 0.05)), "ub95": float(np.quantile(d_ctrl, 0.95)),
                        "median_nae_pool_hat": float(np.median(e_q)), "trait": bool(R_ctrl < 1.0 and np.quantile(d_ctrl, 0.95) < 1.0)},
            "analytic": {"coins": int(len(lr)), "mean_log_ratio": float(lr.mean()) if len(lr) else None, "t": t,
                         "p": float(tdist.cdf(t, len(lr) - 1)) if np.isfinite(t) else None},
            "phi": {"median_phi_hat": float(fits["phi_hat"].median()), "median_phi_coin": float(fits["phi_coin"].median()),
                    "edge_share": float(fits["edge"].mean()), "q10_phi_hat": float(fits["phi_hat"].quantile(0.1)),
                    "q90_phi_hat": float(fits["phi_hat"].quantile(0.9)), "median_w": float(fits["w"].median())}}


def study(df: pl.DataFrame | None = None) -> dict:
    df = df if df is not None else origins_all()
    df.write_parquet(C.out("fphi_origins.parquet"))
    res = {sg: seg_stats(df, sg) for sg in ("IS", "HO")}
    C.save("res_fphi.json", res)
    return res
