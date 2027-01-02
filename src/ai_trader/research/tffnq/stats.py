"""TFFNQ statistics (pure; unit-tested): OLS slope with a Bartlett HAC t (lag min(13, n // 3)), the registered cell rule and
the IS / HO verdicts. Surrogates and Newey-West come from TFFBTC's frozen stats (aaft, shift_offsets, nw_ols)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.tffbtc.stats import aaft, nw_ols, shift_offsets  # noqa: F401  (frozen, re-exported)

from . import common as C


def hac_cell(x: np.ndarray, y: np.ndarray, lines: dict | None = None, lag: int | None = None) -> dict:
    """OLS slope of y on x (with intercept), Bartlett HAC se; with lines, pass iff b > 0 and t > pass line, contra iff b < 0 and
    t < contra line."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 10 or np.std(x) == 0:
        return {"n": n, "b": None}
    L = C.nw_lag(n) if lag is None else lag
    X = np.column_stack([np.ones(n), x])
    b, se = nw_ols(X, y, L)
    t = float(b[1] / se[1]) if se[1] > 0 else float("nan")
    out = {"n": n, "b": float(b[1]), "se": float(se[1]), "t": t, "lag": L, "corr": float(np.corrcoef(x, y)[0, 1]),
           "pass_bare": bool(b[1] > 0 and t > 1.645), "contra_bare": bool(b[1] < 0 and t < -1.645)}
    if lines is not None:
        out["pass"] = bool(b[1] > 0 and t > lines["pass"])
        out["contra"] = bool(b[1] < 0 and t < lines["contra"])
    return out


def is_cells(x: np.ndarray, y: np.ndarray, seg: np.ndarray, lines: dict | None = None, keep: np.ndarray | None = None) -> dict:
    """Pooled and period cells; with keep (rows not spanning a positioning step), also the steps-out pooled cell whose slope
    sign the IS rule requires (premise amendment)."""
    out = {"pooled": hac_cell(x, y, (lines or {}).get("pooled"))}
    for k in C.PERIODS:
        m = seg == k
        out[k] = hac_cell(x[m], y[m], (lines or {}).get(k))
    if keep is not None:
        out["steps_out"] = hac_cell(x[keep], y[keep])
    return out


def is_verdict(cells: dict, key_pass: str = "pass", key_contra: str = "contra") -> str:
    """supports iff the pooled cell passes (n >= 200), no period (n >= 40) contradicts and (when present) the steps-out pooled
    slope is > 0; contradicts iff the pooled cell contradicts; inconclusive otherwise."""
    po = cells["pooled"]
    if po.get("b") is None or po["n"] < C.MIN_N["pooled"]:
        return "inconclusive"
    per = [cells[k] for k in C.PERIODS if cells[k].get("b") is not None and cells[k]["n"] >= C.MIN_N["period"]]
    so = cells.get("steps_out")
    robust = so is None or (so.get("b") is not None and so["b"] > 0)
    if po.get(key_pass) and not any(c.get(key_contra) for c in per) and robust:
        return "supports"
    if po.get(key_contra):
        return "contradicts"
    return "inconclusive"


def ho_verdict(v_is: str, h: dict) -> str:
    ok = h.get("b") is not None and h["n"] >= C.MIN_N["HO"]
    if v_is == "supports" and ok and h.get("pass"):
        return "supports"
    if ok and h.get("contra"):
        return "contradicts"
    return "inconclusive"


def std(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return (a - a.mean()) / a.std(ddof=1)


def q(a, p: float) -> float:
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)])
    return float(np.quantile(a, p)) if len(a) else float("nan")


def p_cal(t: float, line: float) -> float | None:
    """Calibrated one-sided p: norm_sf(t x 1.645 / pass line) (TFFBTC's convention)."""
    return C.norm_sf(t * 1.645 / line) if C.finite(t) else None
