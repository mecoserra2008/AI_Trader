"""TFFNQ data (frozen at the premise commit). Read-only.

TFF. One row per report week for a CFTC code (TFFBTC's reader conventions: the largest-OI row per report date, then
cotx_data.weekly_keep; release = cotx_data.release_date (Friday 15:30 ET, one business day later in holiday weeks); reports
released after the fetch date are dropped; shutdown reports (unknown catch-up release dates, cotx_data.SHUTDOWNS) are out of the
primary). Shares of open interest: A = asset managers' long, W = asset managers' net long, LS = leveraged money's short,
L = leveraged money's net short.

DAILY. btcnq2.data.daily (frozen): common CME trade dates of BTC_F and NQ_F (ES_F arm) before 2026-12-22, log returns on
consecutive common rows, > 5-day gaps dropped, the expiry-row and next-row returns removed per future (roll QA), z = r / sd of
the previous 60 rows (>= 50 finite).

WEEKLY SERIES. For each usable report k, the known date is its release date R_k. beta_k = OLS slope (with intercept) of BTC_F's
z on NQ_F's z over the last 63 common rows dated <= R_k (>= 50 finite pairs). The 13-week change pairs report k with the usable
report j whose report date is 91 +- 3 days earlier (nearest): y_k = beta_k - beta_j, x_k = A_k - A_j. Period = the period of
R_k (the known date of the later endpoint).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import common as C

NUM = ("open_interest_all", "lev_money_positions_long", "lev_money_positions_short", "asset_mgr_positions_long",
       "asset_mgr_positions_short", "dealer_positions_long_all", "dealer_positions_short_all")


# ============================================================================ TFF
def tff_raw(code: str = C.CODE_BTC) -> pd.DataFrame:
    d = pd.read_parquet(C.TFF_FILE)
    d = d[d.cftc_contract_market_code == code].copy()
    d["report"] = pd.to_datetime(d.report_date_as_yyyy_mm_dd).dt.date
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.sort_values("report").reset_index(drop=True)


def tff_weekly(code: str = C.CODE_BTC, include_shutdown: bool = False) -> pd.DataFrame:
    """report, release, shifted, shutdown, oi, A, W, LS, L (shares of OI)."""
    from ai_trader.research import cotx_data as X

    d = tff_raw(code).sort_values(["report", "open_interest_all"]).drop_duplicates("report", keep="last")
    oi = d.open_interest_all.replace(0, np.nan)
    out = pd.DataFrame({"report": d.report.values, "oi": d.open_interest_all.values,
                        "A": (d.asset_mgr_positions_long / oi).values,
                        "W": ((d.asset_mgr_positions_long - d.asset_mgr_positions_short) / oi).values,
                        "LS": (d.lev_money_positions_short / oi).values,
                        "L": ((d.lev_money_positions_short - d.lev_money_positions_long) / oi).values})
    out = X.weekly_keep(out)
    rel = [X.release_date(r) for r in out.report]
    out["release"] = [a for a, _ in rel]
    out["shifted"] = [b for _, b in rel]
    out["shutdown"] = [X.in_shutdown(r) for r in out.report]
    out = out[out.release <= C.FETCH_DATE]
    if not include_shutdown:
        out = out[~out.shutdown]
    return out.reset_index(drop=True)


# ============================================================================ daily
def daily(b: str = C.NQF, a: str = C.BTCF, qa: bool = True) -> dict:
    from ai_trader.research.btcnq2 import data as BD

    if a in C.EXCLUDED or b in C.EXCLUDED:
        raise ValueError("excluded symbol")
    return BD.daily(a, b, qa=qa, end=C.HO[1])


def rolling_beta(D: dict, n: int = C.BETA_N, nmin: int = C.BETA_MIN, kind: str = "beta", raw: bool = False) -> np.ndarray:
    """Per common row i: slope (or correlation) of a's z on b's z over rows i-n+1 .. i where both are finite (>= nmin)."""
    ya = D["ra"] if raw else D["za"]
    xb = D["rb"] if raw else D["zb"]
    f = np.isfinite(ya) & np.isfinite(xb)
    Y, X = np.where(f, ya, 0.0), np.where(f, xb, 0.0)

    def cs(v):
        return np.concatenate([[0.0], np.cumsum(v)])

    c0, cx, cy, cxx, cyy, cxy = cs(f.astype(float)), cs(X), cs(Y), cs(X * X), cs(Y * Y), cs(X * Y)
    T = len(Y)
    i = np.arange(T)
    lo = np.maximum(i - n + 1, 0)
    m = c0[i + 1] - c0[lo]
    sx, sy = cx[i + 1] - cx[lo], cy[i + 1] - cy[lo]
    sxx, syy, sxy = cxx[i + 1] - cxx[lo], cyy[i + 1] - cyy[lo], cxy[i + 1] - cxy[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        vx = sxx - sx * sx / m
        vy = syy - sy * sy / m
        cv = sxy - sx * sy / m
        out = cv / vx if kind == "beta" else cv / np.sqrt(vx * vy)
    out[(m < nmin) | (i < n - 1)] = np.nan
    return out


def value_at(ds: np.ndarray, v: np.ndarray, d: date) -> float:
    """v on the last common row dated <= d."""
    k = int(np.searchsorted(ds, d.isoformat(), side="right")) - 1
    return float(v[k]) if k >= 0 else float("nan")


def changes(t: pd.DataFrame, ds: np.ndarray, beta: np.ndarray, xcol: str = "A", anchor: str = "release",
            h_days: int = C.H_DAYS, tol: int = C.H_TOL) -> pd.DataFrame:
    """13-week changes on the usable report grid: y = beta(anchor_k) - beta(anchor_j), x = xcol_k - xcol_j."""
    t = t.sort_values("report").reset_index(drop=True)
    reps = list(t.report)
    ordn = np.array([r.toordinal() for r in reps])
    bv = np.array([value_at(ds, beta, getattr(t, anchor)[k]) for k in range(len(t))])
    rows = []
    for k in range(len(t)):
        want = ordn[k] - h_days
        j = int(np.argmin(np.abs(ordn - want)))
        if abs(int(ordn[j]) - want) > tol or j >= k:
            continue
        y = bv[k] - bv[j]
        x = float(t[xcol][k] - t[xcol][j])
        if not (np.isfinite(y) and np.isfinite(x)):
            continue
        known = t.release[k]
        rows.append({"report": reps[k], "prev": reps[j], "known": known, "gap": int(ordn[k] - ordn[j]), "y": float(y), "x": x,
                     "beta": float(bv[k]), "beta_prev": float(bv[j]), "lvl": float(t[xcol][k]), "seg": C.period_of(str(known))})
    return pd.DataFrame(rows)


def panel(xcol: str = "A", code: str = C.CODE_BTC, fut: str = C.NQF, kind: str = "beta", raw: bool = False,
          anchor: str = "release", include_shutdown: bool = False, D: dict | None = None, t: pd.DataFrame | None = None) -> pd.DataFrame:
    """The primary weekly panel (defaults) or an arm."""
    D = D if D is not None else daily(fut)
    t = t if t is not None else tff_weekly(code, include_shutdown=include_shutdown)
    if anchor == "report_plus3":
        t = t.assign(rp3=[r + timedelta(days=3) for r in t.report])
        anchor = "rp3"
    beta = rolling_beta(D, kind=kind, raw=raw)
    p = changes(t, D["ds"], beta, xcol=xcol, anchor=anchor)
    return p[p.seg.notna()].reset_index(drop=True)


def step_reports(t: pd.DataFrame, col: str = "A", thr: float = C.STEP_DA) -> list[date]:
    """Reports whose share moved by more than thr against the previous usable report (positioning only; no y)."""
    t = t.sort_values("report").reset_index(drop=True)
    d = t[col].diff().abs().to_numpy()
    return [t.report[i] for i in range(1, len(t)) if d[i] > thr]


def spans_step(p: pd.DataFrame, steps: list[date]) -> np.ndarray:
    """True where the change (prev, report] contains a step report."""
    return np.array([any(a < s <= b for s in steps) for a, b in zip(p.prev, p.report, strict=True)], dtype=bool)


def segments(p: pd.DataFrame) -> dict:
    I = p[p.seg.isin(list(C.PERIODS))].reset_index(drop=True)
    H = p[p.seg == "HO"].reset_index(drop=True)
    return {"IS": I, "HO": H}
