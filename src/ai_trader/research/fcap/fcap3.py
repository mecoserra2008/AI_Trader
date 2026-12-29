"""H-FCAP-3: duration dependence of extreme-funding episodes, discrete-time hazard with gamma frailty (Meyer / Han-Hausman
form) and a Weibull-type ln-age term. Block FCAP (00a45f7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name fcap_f3 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcap.fcap3
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import optimize, stats

from ai_trader.research.fcap import common as C


def episodes(Dd: pl.DataFrame) -> pl.DataFrame:
    """One row per episode: sym, onset day, segment, duration k (days observed after onset), ended flag, covariates."""
    rows = []
    for (sym,), g in Dd.group_by("sym", maintain_order=True):
        g = g.sort("d")
        d, obs, E, tv = g["d"].to_numpy(), g["obs"].to_numpy(), g["E"].to_numpy(), g["turn"].to_numpy()
        lake = bool(g["lake23"][0])
        last_src = C.LAKE_LAST_D if lake else C.BROAD_LAST_D
        aE = np.abs(np.nan_to_num(E))
        ext = obs & (aE >= C.THR)
        n = len(d)
        for i in range(7, n):
            if not ext[i]:
                continue
            w = slice(i - 7, i)
            if obs[w].sum() < 5 or ext[w].any():
                continue
            d0 = int(d[i])
            seg = "IS" if d0 < C.CUT_D else "HO"
            seg_end = C.CUT_D - 1 if seg == "IS" else last_src
            k, ended, miss = 0, False, 0
            j = i + 1
            while j < n and d[j] <= seg_end:
                if not obs[j]:
                    miss += 1
                    if miss >= 2:
                        break
                    j += 1
                    continue
                miss = 0
                k = int(d[j] - d0)
                if aE[j] < C.THR_END:
                    ended = True
                    break
                j += 1
            if k == 0:
                continue                      # no observed day after onset inside the segment: no risk time
            lt = np.nanmean(tv[max(0, i - 30):i]) if i > 0 else np.nan
            rows.append({"sym": sym, "d0": d0, "seg": seg, "k": k, "ended": ended, "pos": float(E[i] > 0), "lnE": float(math.log(aE[i])),
                         "lake23": float(lake), "lturn": float(math.log(lt)) if np.isfinite(lt) and lt > 0 else np.nan,
                         "week": int((d0 + 3) // 7)})
    return pl.DataFrame(rows)


def _design(Ep: pl.DataFrame, mu=None, sd=None):
    lt = Ep["lturn"].to_numpy()
    med = np.nanmedian(lt)
    lt = np.where(np.isfinite(lt), lt, med)
    if mu is None:
        mu, sd = lt.mean(), lt.std() or 1.0
    X = np.column_stack([Ep["pos"].to_numpy(), Ep["lnE"].to_numpy(), Ep["lake23"].to_numpy(), (lt - mu) / sd])
    return X, mu, sd


def ep_loglik(theta: np.ndarray, k: np.ndarray, ended: np.ndarray, X: np.ndarray, frailty: bool = True) -> np.ndarray:
    """Per-episode log likelihood. theta = (b0, b_age, g (4), ln v)."""
    b0, ba = theta[0], theta[1]
    g = theta[2:2 + X.shape[1]]
    lv = theta[-1] if frailty else -30.0
    v = math.exp(lv)
    K = int(k.max())
    lnk = np.log(np.arange(1, K + 1))
    base = np.exp(np.clip(b0 + ba * lnk, -30, 30))                 # psi_k without covariates
    cum = np.r_[0.0, np.cumsum(base)]                                # Lambda0(k), k = 0 .. K
    ex = np.exp(np.clip(X @ g, -30, 30))
    Lk, Lk1 = cum[k] * ex, cum[k - 1] * ex
    if frailty and v > 1e-8:
        lS = lambda L: -np.log1p(v * L) / v                          # noqa: E731
    else:
        lS = lambda L: -L                                            # noqa: E731
    s_k, s_k1 = lS(Lk), lS(Lk1)
    with np.errstate(all="ignore"):
        ll_end = s_k1 + np.log(-np.expm1(s_k - s_k1))
    return np.where(ended, ll_end, s_k)


def fit(Ep: pl.DataFrame, frailty: bool = True) -> dict:
    X, mu, sd = _design(Ep)
    k = Ep["k"].to_numpy().astype(int)
    e = Ep["ended"].to_numpy().astype(bool)
    p = 2 + X.shape[1] + 1

    def nll(th):
        v = -ep_loglik(th, k, e, X, frailty).sum()
        return v if np.isfinite(v) else 1e300

    x0 = np.zeros(p)
    x0[0] = math.log(max(e.mean(), 0.05))
    x0[-1] = -1.0
    r = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=[(None, None)] * (p - 1) + [(-12.0, 5.0) if frailty else (-30.0, -30.0)])
    th = r.x
    # numerical per-episode scores and Hessian (central differences)
    h = 1e-4
    free = list(range(p if frailty else p - 1))
    S = np.zeros((len(k), len(free)))
    for a, i in enumerate(free):
        tp, tm = th.copy(), th.copy()
        tp[i] += h
        tm[i] -= h
        S[:, a] = (ep_loglik(tp, k, e, X, frailty) - ep_loglik(tm, k, e, X, frailty)) / (2 * h)
    Hm = np.zeros((len(free), len(free)))
    for a, i in enumerate(free):
        tp, tm = th.copy(), th.copy()
        tp[i] += h
        tm[i] -= h
        gp = np.array([((ep_loglik(_bump(tp, jj, h), k, e, X, frailty) - ep_loglik(_bump(tp, jj, -h), k, e, X, frailty)) / (2 * h)).sum() for jj in free])
        gm = np.array([((ep_loglik(_bump(tm, jj, h), k, e, X, frailty) - ep_loglik(_bump(tm, jj, -h), k, e, X, frailty)) / (2 * h)).sum() for jj in free])
        Hm[a] = (gp - gm) / (2 * h)
    Hm = (Hm + Hm.T) / 2
    Ainv = np.linalg.pinv(-Hm)
    wk = Ep["week"].to_numpy()
    u, inv = np.unique(wk, return_inverse=True)
    Sg = np.zeros((len(u), len(free)))
    np.add.at(Sg, inv, S)
    G = len(u)
    Bm = Sg.T @ Sg * (G / (G - 1))
    V = Ainv @ Bm @ Ainv
    se_cl = np.sqrt(np.maximum(np.diag(V), 0))
    se_mle = np.sqrt(np.maximum(np.diag(Ainv), 0))
    ba, s_ba = th[1], se_cl[1]
    z = ba / s_ba if s_ba > 0 else float("nan")
    return {"ok": bool(r.success), "nll": float(r.fun), "theta": th.tolist(), "names": ["b0", "b_age", "g_pos", "g_lnE", "g_lake23", "g_lturn", "ln_v"],
            "b_age": float(ba), "se_cluster": float(s_ba), "se_mle": float(se_mle[1]), "z": float(z), "p_lt": float(stats.norm.cdf(z)),
            "p_gt": float(stats.norm.sf(z)), "shape": float(1 + ba), "v": float(math.exp(th[-1])) if frailty else 0.0, "clusters": int(G),
            "episodes": int(len(k)), "ended": int(e.sum()), "se_all_cluster": se_cl.tolist()}


def _bump(th: np.ndarray, i: int, h: float) -> np.ndarray:
    t = th.copy()
    t[i] += h
    return t


def km_median(Ep: pl.DataFrame) -> float | None:
    k = Ep["k"].to_numpy()
    e = Ep["ended"].to_numpy()
    S = 1.0
    for t in range(1, int(k.max()) + 1):
        at_risk = (k >= t).sum()
        d = ((k == t) & e).sum()
        if at_risk == 0:
            break
        S *= 1 - d / at_risk
        if S <= 0.5:
            return float(t)
    return None


def run() -> dict:
    Dd = pl.read_parquet(C.out("daily.parquet"))
    Ep = episodes(Dd)
    Ep.write_parquet(C.out("episodes.parquet"))
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        E = Ep.filter(pl.col("seg") == lab)
        o = {"frailty": fit(E, True), "no_frailty": fit(E, False), "km_median_days": km_median(E), "episodes": E.height,
             "ended_share": float(E["ended"].mean()), "mean_k": float(E["k"].mean())}
        for sg, val in (("positive", 1.0), ("negative", 0.0)):
            Es = E.filter(pl.col("pos") == val)
            if Es.height > 50:
                f = fit(Es, True)
                o[f"shape_{sg}"] = {"b_age": f["b_age"], "se_cluster": f["se_cluster"], "shape": f["shape"], "episodes": f["episodes"]}
        res[nm] = o
    C.save("fcap3.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({s: {"b_age": r[s]["frailty"]["b_age"], "se": r[s]["frailty"]["se_cluster"], "p_lt": r[s]["frailty"]["p_lt"],
                                     "v": r[s]["frailty"]["v"], "nf_b_age": r[s]["no_frailty"]["b_age"], "episodes": r[s]["episodes"],
                                     "km": r[s]["km_median_days"]} for s in ("llm_in_sample", "clean_holdout")}), indent=1))
