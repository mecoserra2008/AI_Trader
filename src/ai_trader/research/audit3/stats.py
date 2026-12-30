"""AUDIT3 statistics (frozen at the premise commit): the lower-tail exceedance rule (stationary day bootstrap, mean block 3
days, with a CR1 day-cluster normal companion), the perp-bootstrap median-ratio rule (with an exact sign-test companion),
the both-parts verdict logic, Holm and Sidak. The bootstrap engine, Christoffersen's LR and the CR1 SE are SIGAUD's
(sigaud.stats, imported read-only)."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.sigaud.stats import boot_ratio, christoffersen, cluster_se_mean, day_totals, holm, norm_sf, sidak  # noqa: F401

from .common import SEED

N_BOOT = 2_000
MEAN_BLOCK_D = 3
# AUD-XSV4-Q90 (registered)
XS_H0 = 0.10            # nominal q90 exceedance
XS_TARGET = 0.07        # over-coverage claim
XS_CAL = (0.08, 0.12)   # 'calibrated' label band for a failing part
# MEC-TFSTOPSLIP-SESS (registered)
TF_H0 = math.log(1.1)
TF_TARGET = math.log(1.5)


def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k), X ~ Binomial(n, p) (exact)."""
    if k <= 0:
        return 1.0
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def share_arm(y, day, nominal: float, mean_block: float = MEAN_BLOCK_D, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Exceedance / miss share e = mean(y) over token-windows with the stationary day bootstrap (one-sided 95 % bounds =
    5 / 95 % quantiles of e*), p_lo = (1 + #{e* - e <= e - nominal}) / (B + 1) (e below nominal), p_hi = (1 + #{e* - e >=
    e - nominal}) / (B + 1) (e above nominal); analytic companions with the CR1 day-cluster SE (normal), the design effect."""
    y, day = np.asarray(y, float), np.asarray(day)
    m = np.isfinite(y)
    y, day = y[m], day[m]
    if len(y) == 0:
        return {"n": 0, "e": None, "lb95": None, "ub95": None, "p_lo": None, "p_hi": None}
    e = float(y.mean())
    _, s, n = day_totals(day, y)
    bs = boot_ratio(s, n, mean_block, n_boot, seed)
    bs = bs[np.isfinite(bs)]
    se = cluster_se_mean(day, y)
    se_bin = math.sqrt(e * (1 - e) / len(y)) if 0 < e < 1 else None
    return {"n": int(len(y)), "days": int(len(s)), "e": e, "lb95": float(np.quantile(bs, 0.05)), "ub95": float(np.quantile(bs, 0.95)),
            "p_lo": (1 + int(np.sum(bs - e <= e - nominal))) / (len(bs) + 1), "p_hi": (1 + int(np.sum(bs - e >= e - nominal))) / (len(bs) + 1),
            "se_cluster": se, "deff": (se / se_bin) ** 2 if se and se_bin else None,
            "p_lo_an": norm_sf((nominal - e) / se) if se else None, "p_hi_an": norm_sf((e - nominal) / se) if se else None, "nominal": nominal}


def xs_rule(y, day, seed: int = SEED) -> dict:
    """AUD-XSV4-Q90 part rule: passes iff e <= 0.07, ub95 < 0.10 and p_lo < 0.05 (p of e < 0.10); fails iff lb95 > 0.07
    (label 'calibrated' if 0.08 <= e <= 0.12, 'under-covers' if e > 0.12, else 'over-covers-weakly')."""
    r = share_arm(y, day, XS_H0, seed=seed)
    if r["e"] is None:
        return {**r, "pass": False, "fail": False, "label": "empty"}
    r["pass"] = bool(r["e"] <= XS_TARGET and r["ub95"] < XS_H0 and r["p_lo"] < 0.05)
    r["fail"] = bool(r["lb95"] > XS_TARGET)
    r["label"] = ("over-covers" if r["pass"] else "calibrated" if XS_CAL[0] <= r["e"] <= XS_CAL[1] else
                  "under-covers" if r["e"] > XS_CAL[1] else "between")
    return r


def ratio_rule(lr, n_boot: int = N_BOOT, seed: int = SEED, h0: float = TF_H0, target: float = TF_TARGET) -> dict:
    """MEC-TFSTOPSLIP-SESS part rule on per-perp lr = ln(Q cash / Q off): m = median(lr); perp bootstrap (resample perps
    with replacement, B 2,000); lb95 / ub95 = exp of the 5 / 95 % quantiles of m*; p = (1 + #{m* - m >= m - ln 1.1}) /
    (B + 1); analytic companion: exact sign test of #{lr > ln 1.1} against Binomial(n, 1/2). Passes iff exp(m) >= 1.5,
    lb95 > 1.1 and p < 0.05; fails iff ub95 < 1.5."""
    lr = np.asarray(lr, float)
    lr = lr[np.isfinite(lr)]
    n = len(lr)
    if n < 5:
        return {"n": n, "ratio": None, "pass": False, "fail": False}
    m = float(np.median(lr))
    rng = np.random.default_rng(seed)
    bs = np.array([np.median(lr[rng.integers(n, size=n)]) for _ in range(n_boot)])
    k = int((lr > h0).sum())
    lb, ub = float(np.exp(np.quantile(bs, 0.05))), float(np.exp(np.quantile(bs, 0.95)))
    p = (1 + int(np.sum(bs - m >= m - h0))) / (n_boot + 1)
    return {"n": n, "ratio": math.exp(m), "median_lr": m, "lb95": lb, "ub95": ub, "p": p, "sign_k": k, "p_an": binom_sf(k, n),
            "share_gt_1": float((lr > 0).mean()), "share_gt_1p1": k / n, "share_ge_1p5": float((lr >= target).mean()),
            "pass": bool(math.exp(m) >= math.exp(target) - 1e-12 and lb > math.exp(h0) and p < 0.05), "fail": bool(ub < math.exp(target))}


def both_parts(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """Part labels pass / fail / neither; overall supports iff both pass, contradicts iff both fail, else inconclusive."""
    lab = lambda p, f: "supports" if p else ("contradicts" if f else "inconclusive")  # noqa: E731
    va, vb = lab(a_pass, a_fail), lab(b_pass, b_fail)
    ov = "supports" if (a_pass and b_pass) else ("contradicts" if (a_fail and b_fail) else "inconclusive")
    return va, vb, ov


# ------------------------------------------------------------------------------------------------------ power
def norm_cdf(z: float) -> float:
    return 1.0 - norm_sf(z)


def power_xs(e_true: float, se: float) -> float:
    """P(pass) for one part at a true exceedance e_true with the estimate ~ N(e_true, se): e_hat <= 0.07 and e_hat +
    1.645 se < 0.10 (the bootstrap bound approximated by the normal one)."""
    cut = min(XS_TARGET, XS_H0 - 1.6449 * se)
    return norm_cdf((cut - e_true) / se)


def power_ratio(r_true: float, se_lr: float) -> float:
    """P(pass) for one part: median lr ~ N(ln r_true, se_lr); needs m >= ln 1.5 and m - 1.645 se > ln 1.1."""
    cut = max(TF_TARGET, TF_H0 + 1.6449 * se_lr)
    return norm_sf((cut - math.log(r_true)) / se_lr)
