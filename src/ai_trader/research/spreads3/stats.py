"""SPREADS3 stationarity battery on the theory spread (Johansen-beta spread for the 'johansen' candidates).

Per segment (llm_in_sample < 2026-07-01 <= clean_holdout, and the full sample): ADF / KPSS joint verdict
(econ_gate.adf_kpss), Engle-Granger p (u_A on u_B), Johansen trace (r = 0) vs its 5 % critical value, AR(1) half-life with a
Newey-West 95 % CI, deviation size (bp), zero crossings a day, the rolling 250-bar ADF stationarity share and CUSUM /
Bai-Perron on the spread mean (econ_gate.breaks, block-averaged). Bybit 5m spreads are sampled hourly (every 12th bar)
before testing, as PAIRS did.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from ai_trader.research import econ_gate as G
from ai_trader.research.spreads3.panels import CUT, P3, johansen_d


def half_life(d: np.ndarray) -> dict:
    """dd_t = a + b d_{t-1}: HL = ln 0.5 / ln(1 + b) bars; 95 % CI from the NW (HAC) SE of b (inf if b + 1.96 se >= 0)."""
    import statsmodels.api as sm

    d = d[np.isfinite(d)]
    if len(d) < 30:
        return {"hl": float("nan"), "lo": float("nan"), "hi": float("nan"), "b": float("nan")}
    y, x = np.diff(d), d[:-1]
    lag = int(math.floor(4 * (len(y) / 100) ** (2 / 9)))
    r = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    b, se = float(r.params[1]), float(r.bse[1])

    def hl(phi: float) -> float:  # phi = 1 + b; |phi| < 1 reverts (phi <= 0: overshoots, i.e. within one bar)
        a = abs(phi)
        return 0.0 if a == 0 else float(math.log(0.5) / math.log(a)) if a < 1 else float("inf")

    lo_phi, hi_phi = 1 + b - 1.96 * se, 1 + b + 1.96 * se
    grid = [lo_phi, hi_phi] + ([0.0] if lo_phi < 0 < hi_phi else [])
    hs = [hl(v) for v in grid] + ([float("inf")] if lo_phi <= -1 or hi_phi >= 1 else [])
    return {"hl": hl(1 + b), "lo": min(hs), "hi": max(hs), "b": b, "t_b": float(r.tvalues[1])}


def rolling_share(d: np.ndarray, w: int = 250, step: int = 25) -> dict:
    from statsmodels.tsa.stattools import adfuller

    d = d[np.isfinite(d)]
    if len(d) < w + step:
        return {"windows": 0, "share": float("nan")}
    ps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(0, len(d) - w + 1, step):
            v = d[s:s + w]
            if np.std(v) > 0:
                ps.append(adfuller(v, maxlag=2, autolag=None)[1])
    ps = np.array(ps)
    return {"windows": int(len(ps)), "share": float(np.mean(ps < 0.05)) if len(ps) else float("nan")}


def eg_johansen(uA: np.ndarray, uB: np.ndarray) -> dict:
    from statsmodels.tsa.stattools import coint
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    ok = np.isfinite(uA) & np.isfinite(uB)
    a, b = uA[ok], uB[ok]
    if len(a) < 50 or np.std(a) == 0 or np.std(b) == 0:
        return {}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["eg_p"] = float(coint(a, b, maxlag=5, autolag=None)[1])
        except (ValueError, np.linalg.LinAlgError):
            out["eg_p"] = float("nan")
        try:
            j = coint_johansen(np.column_stack([a, b]), det_order=0, k_ar_diff=1)
            out["joh_trace"], out["joh_crit5"] = float(j.lr1[0]), float(j.cvt[0, 1])
            out["joh_reject"] = bool(j.lr1[0] > j.cvt[0, 1])
            v = j.evec[:, 0]
            out["joh_beta"] = float(-v[1] / v[0])
        except (ValueError, np.linalg.LinAlgError):
            pass
    return out


def crossings_per_day(d: np.ndarray, days: np.ndarray) -> float:
    e = d - np.nanmean(d)
    s = np.sign(e)
    ok = np.isfinite(s)
    s, dd = s[ok], days[ok]
    if len(s) < 3:
        return float("nan")
    n = int(np.sum(s[1:] != s[:-1]))
    return n / max(len(np.unique(dd)), 1)


def segment_stats(P: P3, mask: np.ndarray, beta_mask: np.ndarray) -> dict:
    beta, dj = johansen_d(P, beta_mask)
    m = mask & P.hist & P.p.live
    idx = np.flatnonzero(m)[:: P.stat_step]
    out: dict = {"bars": int(len(idx)), "beta": beta}
    if len(idx) < 60:
        out["skip"] = "fewer than 60 bars"
        return out
    d = dj[idx]
    out["adf_kpss"] = G.adf_kpss(d)
    out["adf_reject"] = bool(out["adf_kpss"].get("adf_p", 1.0) < 0.05)
    out["half_life_bars"] = half_life(d)
    days_per_bar = {"yfd": 1.0, "h1": 1.0 / 7.0}.get(P.cand.src, 1.0 / 24.0)
    out["half_life_days"] = {k: (v * days_per_bar if np.isfinite(v) else v) for k, v in out["half_life_bars"].items()
                             if k in ("hl", "lo", "hi")}
    out.update(eg_johansen(P.L.uA[idx], P.L.uB[idx]))
    dev = (d - np.mean(d)) * 1e4
    out["dev_sd_bp"] = float(np.std(dev))
    out["dev_q99_bp"] = float(np.quantile(np.abs(dev), 0.99))
    out["mean_bp"] = float(np.mean(d) * 1e4)
    out["crossings_per_day"] = crossings_per_day(d, P.p.day[idx])
    out["rolling"] = rolling_share(d)
    spec = G.GateSpec(name=P.cand.pid)
    try:
        br = G.breaks(d, np.ones((len(d), 1)), spec, None, max_rows=300)
        bp = br.get("bai_perron", {})
        out["breaks"] = {"any": br.get("any_break"), "cusum": br.get("cusum", {}).get("cusum_break"),
                         "cusumsq": br.get("cusum", {}).get("cusumsq_break"), "bp_UDmax_sig": bp.get("UDmax_significant"),
                         "bp_bic_m": bp.get("bic_m")}
        m_sel = bp.get("bic_m") or 0
        if m_sel and "m" in bp:
            blk = br["block"]
            dts = P.p.idx[idx]
            out["breaks"]["dates"] = [str(dts[min(b * blk, len(dts) - 1)].date()) for b in bp["m"][m_sel]["breaks"]]
    except Exception as e:  # noqa: BLE001
        out["breaks"] = {"error": str(e)[:100]}
    sa, sb = P.stale_a[mask & P.hist], P.stale_b[mask & P.hist]
    out["stale_a"], out["stale_b"] = float(np.mean(sa)) if len(sa) else None, float(np.mean(sb)) if len(sb) else None
    return out


def battery(P: P3) -> dict:
    t = P.p.idx
    is_m, ho_m = np.asarray(t < CUT), np.asarray(t >= CUT)
    full = np.ones(len(t), bool)
    is_beta = is_m if (is_m & P.hist).sum() >= 250 * P.stat_step else full
    return {"llm_in_sample": segment_stats(P, is_m, is_beta), "clean_holdout": segment_stats(P, ho_m, is_beta),
            "full": segment_stats(P, full, full)}
