"""SIGHAR statistics (frozen at the premise commit).

QLIKE (MRA-SIG-2-QL's normalised form, >= 0): QL(RV, F) = RV / F - ln(RV / F) - 1, on rows with RV > 0 and F > 0.
Day cluster: per UTC origin day, the mean over coins of each forecaster's QL (equal weight per day, as SIGNAT).
Superiority of H (the house HAR-1d) over A (the corrected house 1.33 x 24 sigma_1h^2) by at least m = 1 %:
  z_d = QLbar_H(d) - (1 - m) QLbar_A(d);  zbar and its Newey-West (Bartlett, lag 7 days) SE; ub95 = zbar + 1.96 SE.
  A segment PASSES iff ub95(z) < 0 (H's QLIKE below 0.99 x A's with 97.5 % one-sided confidence).
  It CONTRADICTS iff lb95 of d_d = QLbar_H(d) - QLbar_A(d) is above 0 (H worse than A); else neither.
  p_sup = Phi(1.96 zbar / (m_pass SE)) (H0: zbar >= 0; p_sup_nominal = Phi(zbar / SE)).
  CALIBRATED MULTIPLIERS (premise amendment before registration, disclosed): the PS-1(d) worlds built from real bn1h QLIKE
  rows showed that the nominal 1.96 NW limits give false contradictions at equal skill in 10-19 % of worlds (QLIKE day-level
  differences are strongly skewed: rare days where one forecaster is far too low dominate the mean, and worlds without such
  days look like the other forecaster is worse with a small SE; the NW SE also under-covers by up to 1.37x). The registered
  rule therefore uses ub = zbar + m_pass SE and lb = dbar - m_contra SE_d with m_pass / m_contra from the premise
  (common.M_PASS / M_CONTRA: the largest simulated 2.5 % tail quantile over the designs and both null constructions, floored
  at 1.96). The nominal limits are reported beside them.
Reported: rel = QLbar_H / QLbar_A - 1 with a delta-method NW 95 % interval (negative = H better).
The same rule serves OSA-SIGFAC-AGE with H = the age-factor variance and A = the single 1.33 factor.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.sighar import common as C


def ql(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    x = np.asarray(rv, float) / np.asarray(f, float)
    return x - np.log(x) - 1.0


def day_means(t_ms: np.ndarray, cols: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    d = np.asarray(t_ms, np.int64) // C.DAY
    u, inv = np.unique(d, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    out = {k: np.bincount(inv, weights=np.asarray(v, float), minlength=len(u)) / cnt for k, v in cols.items()}
    return u, out, cnt


def sup_rule(qh: np.ndarray, qa: np.ndarray, margin: float = C.MARGIN, lag: int = C.NW_LAG, m_pass: float = C.Z95, m_contra: float = C.Z95) -> dict:
    from ai_trader.research.modelrisk.common import nw_var_mean

    qh, qa = np.asarray(qh, float), np.asarray(qa, float)
    z = qh - (1.0 - margin) * qa
    d = qh - qa
    m, md = float(z.mean()), float(d.mean())
    se, se_d = math.sqrt(nw_var_mean(z, lag)), math.sqrt(nw_var_mean(d, lag))
    mh, ma = float(qh.mean()), float(qa.mean())
    R = mh / ma
    se_r = math.sqrt(nw_var_mean((qh - R * qa) / ma, lag))
    p = C.norm_cdf(m / se) if se > 0 else (0.0 if m < 0 else 1.0)
    p_cal = C.norm_cdf(m / se * C.Z95 / m_pass) if se > 0 else p      # p on the calibrated scale (decisive p, Holm / Sidak)
    return {"days": len(z), "ql_h": mh, "ql_a": ma, "rel": R - 1.0, "rel_ci95": [R - 1.0 - C.Z95 * se_r, R - 1.0 + C.Z95 * se_r], "se_rel": se_r,
            "zbar": m, "se_z": se, "ub95": m + m_pass * se, "dbar": md, "se_d": se_d, "lb95_d": md - m_contra * se_d, "p_sup_nominal": p, "p_sup": p_cal,
            "t_z": m / se if se > 0 else float("-inf") if m < 0 else float("inf"), "t_d": md / se_d if se_d > 0 else 0.0,
            "m_pass": m_pass, "m_contra": m_contra, "ub95_nominal": m + C.Z95 * se, "lb95_d_nominal": md - C.Z95 * se_d,
            "pass_nominal": bool(m + C.Z95 * se < 0), "contra_nominal": bool(md - C.Z95 * se_d > 0),
            "pass": bool(m + m_pass * se < 0), "contra": bool(md - m_contra * se_d > 0)}


def seg_eval(t_ms: np.ndarray, rv: np.ndarray, fh: np.ndarray, fa: np.ndarray, margin: float = C.MARGIN, m_pass: float = C.Z95,
             m_contra: float = C.Z95) -> dict:
    """One segment: rows with finite RV > 0 and both forecasts finite > 0; QL per row; day means; sup_rule."""
    rv, fh, fa = (np.asarray(x, float) for x in (rv, fh, fa))
    ok = np.isfinite(rv) & (rv > 0) & np.isfinite(fh) & (fh > 0) & np.isfinite(fa) & (fa > 0)
    if ok.sum() < 30:
        return {"n": int(ok.sum()), "pass": False, "contra": False, "p_sup": 1.0}
    _, dm, cnt = day_means(np.asarray(t_ms)[ok], {"h": ql(rv[ok], fh[ok]), "a": ql(rv[ok], fa[ok])})
    if len(cnt) < 30:
        return {"n": int(ok.sum()), "days": len(cnt), "pass": False, "contra": False, "p_sup": 1.0}
    r = sup_rule(dm["h"], dm["a"], margin, m_pass=m_pass, m_contra=m_contra)
    return {"n": int(ok.sum()), "n_dropped_rv0": int((np.isfinite(rv) & (rv <= 0)).sum()), "coins_per_day_mean": float(cnt.mean()), **r}


def seg_verdict(cell: dict) -> str:
    return "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
