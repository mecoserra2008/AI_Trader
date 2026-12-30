"""SIGNAT statistics (frozen at the premise commit).

QLIKE (MRA-SIG-2-QL's normalised form, >= 0): QL(RV, F) = RV / F - ln(RV / F) - 1, on rows with RV > 0 and F > 0.
Day cluster: per UTC origin day, the mean over coins of each forecaster's QL (equal weight per day, as modelrisk.sig.ql_stat).
Non-inferiority of A (corrected house) to B (native), margin m = 1 %:
  z_d = QLbar_A(d) - (1 + m) QLbar_B(d);  zbar and its Newey-West (Bartlett, lag 7 days) SE;
  ub95 = zbar + 1.96 SE, lb95 = zbar - 1.96 SE (two-sided 95 % limits; ub95 is the one-sided 97.5 % bound).
  An era PASSES iff ub95 < 0 (A's QLIKE is below 1.01 x B's with 97.5 % confidence); CONTRADICTS iff lb95 > 0 (A is worse
  than B by more than 1 %); else neither. p_ni = Phi(zbar / SE) (H0: zbar >= 0).
Reported: rel = QLbar_A / QLbar_B - 1 with a delta-method NW 95 % interval (influence (QL_A - R QL_B) / QLbar_B per day).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.signat import common as C


def ql(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    x = np.asarray(rv, float) / np.asarray(f, float)
    return x - np.log(x) - 1.0


def day_means(t_ms: np.ndarray, cols: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Per UTC day (ascending): mean of each column over the day's rows; and the row count per day."""
    d = np.asarray(t_ms, np.int64) // C.DAY
    u, inv = np.unique(d, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    out = {k: np.bincount(inv, weights=np.asarray(v, float), minlength=len(u)) / cnt for k, v in cols.items()}
    return u, out, cnt


def ni_rule(qa: np.ndarray, qb: np.ndarray, margin: float = C.MARGIN, lag: int = C.NW_LAG) -> dict:
    from ai_trader.research.modelrisk.common import nw_var_mean

    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    z = qa - (1.0 + margin) * qb
    m = float(z.mean())
    se = math.sqrt(nw_var_mean(z, lag))
    ub, lb = m + C.Z95 * se, m - C.Z95 * se
    ma, mb = float(qa.mean()), float(qb.mean())
    R = ma / mb
    psi = (qa - R * qb) / mb
    se_r = math.sqrt(nw_var_mean(psi, lag))
    p_ni = C.norm_cdf(m / se) if se > 0 else (0.0 if m < 0 else 1.0)
    return {"days": len(z), "ql_a": ma, "ql_b": mb, "rel": R - 1.0, "rel_ci95": [R - 1.0 - C.Z95 * se_r, R - 1.0 + C.Z95 * se_r], "se_rel": se_r,
            "zbar": m, "se_z": se, "ub95": ub, "lb95": lb, "p_ni": p_ni, "p_worse": 1.0 - p_ni, "pass": bool(ub < 0), "contra": bool(lb > 0)}


def era_eval(t_ms: np.ndarray, rv: np.ndarray, fa: np.ndarray, fb: np.ndarray, margin: float = C.MARGIN) -> dict:
    """One era: rows with finite RV > 0 and both forecasts finite > 0; QL per row; day means; ni_rule."""
    rv, fa, fb = (np.asarray(x, float) for x in (rv, fa, fb))
    ok = np.isfinite(rv) & (rv > 0) & np.isfinite(fa) & (fa > 0) & np.isfinite(fb) & (fb > 0)
    if ok.sum() < 30:
        return {"n": int(ok.sum()), "pass": False, "contra": False}
    _, dm, cnt = day_means(np.asarray(t_ms)[ok], {"a": ql(rv[ok], fa[ok]), "b": ql(rv[ok], fb[ok])})
    r = ni_rule(dm["a"], dm["b"], margin)
    return {"n": int(ok.sum()), "n_dropped_rv0": int((np.isfinite(rv) & (rv <= 0)).sum()), "coins_per_day_mean": float(cnt.mean()), **r}


def verdict(cells: dict) -> dict:
    """llm_in_sample: supports iff E1-E3 all pass; contradicts iff any contradicts; else inconclusive. clean_holdout: HO's own
    era rule. Decisive p = the largest IS-era p_ni."""
    isv = ("supports" if all(cells[e]["pass"] for e in C.IS_ERAS) else
           "contradicts" if any(cells[e]["contra"] for e in C.IS_ERAS) else "inconclusive")
    ho = "supports" if cells["HO"]["pass"] else ("contradicts" if cells["HO"]["contra"] else "inconclusive")
    return {"llm_in_sample": isv, "clean_holdout": ho, "decisive_p_IS": max(cells[e].get("p_ni", 1.0) for e in C.IS_ERAS),
            "p_HO": cells["HO"].get("p_ni", 1.0)}


# ============================================================================ PS-1(d) null simulation on the real design
def rv_noise_pool(n: int, rng: np.random.Generator, nu: float = 5.0) -> np.ndarray:
    """RV / true daily variance for 24 iid unit-variance Student-t(nu) hourly returns."""
    t = rng.standard_t(nu, size=(n, 24)) / math.sqrt(nu / (nu - 2.0))
    return (t * t).mean(axis=1)


def ar1_field(nd: int, nc: int, phi: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """(nd, nc) stationary AR(1) over days with marginal sd `sd`."""
    e = rng.standard_normal((nd, nc)) * sd
    x = np.empty((nd, nc))
    x[0] = e[0]
    c = math.sqrt(max(1.0 - phi * phi, 0.0))
    for d in range(1, nd):
        x[d] = phi * x[d - 1] + c * e[d]
    return x


def sim_world(grid: dict, prm: dict, rng: np.random.Generator, pool: np.ndarray, shift_a: float = 0.0, oracle_a: bool = False) -> dict:
    """One synthetic world on the real (day, coin) grid. True log variance l = lmid + g_d + e (g: common AR(1) day shock, sd
    prm['sg'], phi prm['phig']; e: idiosyncratic iid, sd prm['se']; neither forecaster sees g or e); forecasters
    A = lmid + a + shift_a (or l itself if oracle_a) and B = lmid + b, a, b independent AR(1) over days per coin with the same
    law (sd prm['tau'], phi prm['phi']), both centred so that E[RV / F] = 1 (log offset tau^2 / 2, the truth offset
    -(sg^2 + se^2) / 2): two equally good forecasters, each at its own QLIKE optimum in level, when shift_a = 0. RV = exp(l) x a
    draw of the 24-hour t(5) noise pool. Returns the era rule."""
    di, ci, lmid, t_ms = grid["di"], grid["ci"], grid["lmid"], grid["t_ms"]
    nd, nc = int(di.max()) + 1, int(ci.max()) + 1
    g = ar1_field(nd, 1, prm["phig"], prm["sg"], rng)[:, 0]
    a = ar1_field(nd, nc, prm["phi"], prm.get("tau_a", prm["tau"]), rng)[di, ci]
    b = ar1_field(nd, nc, prm["phi"], prm["tau"], rng)[di, ci]
    lt = lmid + g[di] + rng.standard_normal(len(di)) * prm["se"] - 0.5 * (prm["sg"] ** 2 + prm["se"] ** 2)   # E[exp(l) | lmid] = exp(lmid)
    rv = np.exp(lt) * pool[rng.integers(0, len(pool), len(di))]
    c = 0.5 * prm["tau"] ** 2                       # E[RV / F] = 1 for both: each forecaster's QLIKE minimum is at shift 0
    ca = 0.5 * prm.get("tau_a", prm["tau"]) ** 2    # a better A (prm['tau_a'] < tau, power scenarios) keeps E[RV / F] = 1
    fa = np.exp(lt + shift_a) if oracle_a else np.exp(lmid + a + ca + shift_a)
    fb = np.exp(lmid + b + c)
    return era_eval(t_ms, rv, fa, fb)
