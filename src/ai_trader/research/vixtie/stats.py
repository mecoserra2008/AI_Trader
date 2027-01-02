"""VIXTIE statistics (frozen at the premise commit).

STATE SPLIT. Within a segment, b_hi / b_lo = OLS slopes with intercept of the crypto z on the futures z over the days (hours)
whose VIX state is 'hi' / 'lo'; diff = b_hi - b_lo; se = sqrt(se_hi^2 + se_lo^2) with HC1 sandwich SEs (disjoint day sets);
t = diff / se. Slopes, never correlations (Forbes-Rigobon: a correlation rises with the x variance of the state even under a
constant slope). POOLING over eras (daily) or sessions (1h) is inverse-variance on the within-cell differences: D = sum(w d) /
sum(w), w = 1 / se^2, se_D = sum(w)^-1/2, t = D / se_D, so a beta level that differs between eras cannot leak into the state
contrast through the eras' different state mixes (premise c: a single pooled regression does; Simpson).

NULL WORLDS (x = the real futures z and the real VIX state throughout; PS-1(d)):
  shift   y* = b0 x + z_y(d - 7k days), the crypto series' own z shifted by k whole weeks (circular over the span);
  hetero  as shift with the noise scaled by sqrt((1 + x^2) / 2);
  flip    y* = b0 x + eta_d z_y(d), eta iid +-1 (the joint crypto / futures vol path and the state's vol kept day by day);
  raw     constant beta in raw returns with both real vol paths: r* = b0 (med s_y / med s_x) r_x + eta r_y, re-standardised
          on its own trailing 60 rows (b0 does not cancel; a state-dependent vol ratio shows up here);
  era     shift noise with constant but era-varying betas (E1, E3) (the Simpson world).
Planted worlds add delta x 1{state == hi} x x. Registered lines = the max q95 / min q05 of t over every family and b0.

TRIG. beta20(s) = OLS slope of BTC_F z on NQ_F z over rows s + 1 .. s + 20 (>= 15 finite pairs). At monthly origins o,
expanding OLS of beta20 on features over sub-origins s with s + 20 <= o (targets complete at o), >= 250 of them; forecast
at o; e = forecast - beta20(o). d = e_B^2 - e_A^2; DM = mean(d) / NW se (lag 3); positive = A (VIX state) better.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


# ============================================================================ slopes
def slope_m(x: np.ndarray, Y: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masked OLS slope with intercept and HC1 SE per row of Y (rows = worlds), M a boolean (W, T) or (T,) mask."""
    x = np.asarray(x, float)
    Y = np.atleast_2d(np.asarray(Y, float))
    M = np.broadcast_to(np.atleast_2d(M), Y.shape) & np.isfinite(Y) & np.isfinite(x)[None, :]
    w = M.astype(float)
    n = w.sum(1)
    X = np.where(M, x[None, :], 0.0)
    Yv = np.where(M, Y, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        xb = X.sum(1) / n
        yb = Yv.sum(1) / n
        xc = np.where(M, x[None, :] - xb[:, None], 0.0)
        yc = np.where(M, Y - yb[:, None], 0.0)
        sxx = (xc * xc).sum(1)
        b = (xc * yc).sum(1) / sxx
        e = yc - b[:, None] * xc
        v = n / (n - 2) * ((e * e) * (xc * xc)).sum(1) / sxx ** 2
    bad = n < 3
    b[bad] = np.nan
    v[bad] = np.nan
    return b, np.sqrt(v), n


def split(x: np.ndarray, Y: np.ndarray, state: np.ndarray, mask: np.ndarray) -> dict:
    """hi - lo slope contrast inside mask (Y 1-D or 2-D)."""
    hi = mask & (state == "hi")
    lo = mask & (state == "lo")
    bh, sh, nh = slope_m(x, Y, hi)
    bl, sl, nl = slope_m(x, Y, lo)
    d = bh - bl
    se = np.sqrt(sh * sh + sl * sl)
    return {"b_hi": bh, "b_lo": bl, "se_hi": sh, "se_lo": sl, "diff": d, "se": se, "t": d / se, "n_hi": nh, "n_lo": nl}


def pool(cells: list[dict]) -> dict:
    """Inverse-variance pooled difference of split() cells (arrays per world)."""
    w = [1.0 / (c["se"] ** 2) for c in cells]
    W = np.sum(w, 0)
    D = np.sum([wi * c["diff"] for wi, c in zip(w, cells, strict=True)], 0) / W
    se = 1.0 / np.sqrt(W)
    return {"diff": D, "se": se, "t": D / se}


def one(c: dict) -> dict:
    return {k: (float(np.ravel(v)[0]) if isinstance(v, np.ndarray) else v) for k, v in c.items()}


def corr_split(x: np.ndarray, y: np.ndarray, state: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Correlations in the hi / lo states (the Forbes-Rigobon companion; never the registered contrast)."""
    out = []
    for s in ("hi", "lo"):
        m = mask & (state == s) & np.isfinite(y) & np.isfinite(x)
        out.append(float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 2 else float("nan"))
    return out[0], out[1]


# ============================================================================ daily ALT statistic
def alt_stat(x: np.ndarray, Y: np.ndarray, state: np.ndarray, masks: dict) -> dict:
    """Per era / HO / L cells, the pooled E1 + E3 contrast and the naive single-regression pooled contrast (arm)."""
    out = {k: split(x, Y, state, m) for k, m in masks.items()}
    out["POOL"] = pool([out[e] for e in C.VERDICT_ERAS])
    naive = masks[C.VERDICT_ERAS[0]] | masks[C.VERDICT_ERAS[1]]
    out["NAIVE"] = split(x, Y, state, naive)
    return out


def alt_verdict_is(c_eth: dict, c_bsk: dict, L: dict) -> tuple[str, dict]:
    n_ok = all(min(c_eth[e]["n_hi"], c_eth[e]["n_lo"]) >= C.MIN_STATE["era"] for e in C.VERDICT_ERAS)
    era_ok = {e: bool(c_eth[e]["t"] >= L["era_q05"][e]) for e in C.VERDICT_ERAS}
    basket_ok = bool(c_bsk["POOL"]["diff"] > 0)
    t = c_eth["POOL"]["t"]
    if not n_ok or not np.isfinite(t):
        return "inconclusive", {"era_ok": era_ok, "basket_ok": basket_ok, "n_ok": n_ok}
    if t > L["IS"]["pass"] and all(era_ok.values()) and basket_ok:
        return "supports", {"era_ok": era_ok, "basket_ok": basket_ok, "n_ok": n_ok}
    if t < L["IS"]["contra"]:
        return "contradicts", {"era_ok": era_ok, "basket_ok": basket_ok, "n_ok": n_ok}
    return "inconclusive", {"era_ok": era_ok, "basket_ok": basket_ok, "n_ok": n_ok}


def one_verdict(t: float, lines: dict, n_hi: float, n_lo: float, nmin: int) -> str:
    if min(n_hi, n_lo) < nmin or not np.isfinite(t):
        return "inconclusive"
    return "supports" if t > lines["pass"] else ("contradicts" if t < lines["contra"] else "inconclusive")


def p_cal(t: float, t_pass: float) -> float:
    """Calibrated one-sided p (BTCEQ / BTCNQ2 convention): norm_sf(t x 1.645 / t_pass)."""
    return 0.5 * math.erfc((t * 1.6448536269514722 / t_pass) / math.sqrt(2.0))


# ============================================================================ worlds (daily)
def shift_ks(od_all: np.ndarray, n: int) -> list[int]:
    from ai_trader.research.btcnq2 import stats as S2

    return S2.shift_ks(od_all, n)


def world_y(Dv: dict, fam: str, slope: np.ndarray, ks: list[int], seed: int) -> np.ndarray:
    """(W, T) simulated crypto z on the panel grid; slope = per-row planted z-beta (b0 [+ era] [+ delta 1{hi}])."""
    from ai_trader.research.btcnq2 import stats as S2
    from ai_trader.research.btcnq2.data import zscore

    x, od = Dv["zb"], Dv["od"]
    T = len(od)
    rng = np.random.default_rng(seed)
    W = len(ks)
    if fam in ("shift", "hetero", "era"):
        fin = np.isfinite(Dv["za"])
        e = S2.shift_values(od, od[fin], Dv["za"][fin], ks)
        if fam == "hetero":
            e = e * np.sqrt((1.0 + x * x) / 2.0)[None, :]
        return slope[None, :] * x[None, :] + e
    eta = rng.choice(np.array([-1.0, 1.0]), size=(W, T))
    if fam == "flip":
        return slope[None, :] * x[None, :] + eta * Dv["za"][None, :]
    if fam == "raw":
        k = float(np.nanmedian(Dv["sa"]) / np.nanmedian(Dv["sb"]))
        rstar = (slope * k)[None, :] * Dv["rb"][None, :] + eta * Dv["ra"][None, :]
        z, _ = zscore(rstar)
        return z
    raise ValueError(fam)


def world_raw(Vr: dict, fam: str, slope: np.ndarray, ks: list[int], seed: int) -> np.ndarray:
    """(W, T) simulated crypto log returns for the registered raw-slope statistic; x = the real futures log return.
    shift / era: r* = slope x + the crypto series' own returns shifted by whole weeks; hetero: the same noise scaled by
    sqrt((1 + z_x^2) / 2); flip: r* = slope x + eta r_y (same day); zconst (sensitivity, not a null for the raw claim): a
    constant z-beta, r* = slope (s_y / s_x)_day x / k + eta r_y with k = med s_y / med s_x, so the dollar beta moves with the
    day's trailing vol ratio."""
    from ai_trader.research.btcnq2 import stats as S2

    x, od = Vr["rb"], Vr["od"]
    T = len(od)
    rng = np.random.default_rng(seed)
    W = len(ks)
    if fam in ("shift", "hetero", "era"):
        fin = np.isfinite(Vr["ra"])
        e = S2.shift_values(od, od[fin], Vr["ra"][fin], ks)
        if fam == "hetero":
            e = e * np.sqrt((1.0 + Vr["zb"] ** 2) / 2.0)[None, :]
        return slope[None, :] * x[None, :] + e
    eta = rng.choice(np.array([-1.0, 1.0]), size=(W, T))
    if fam == "flip":
        return slope[None, :] * x[None, :] + eta * Vr["ra"][None, :]
    if fam == "zconst":
        k = float(np.nanmedian(Vr["sa"]) / np.nanmedian(Vr["sb"]))
        ratio = (Vr["sa"] / Vr["sb"]) / k
        return (slope * ratio)[None, :] * x[None, :] + eta * Vr["ra"][None, :]
    raise ValueError(fam)


# ============================================================================ 1h
def h1_stat(x: np.ndarray, Y: np.ndarray, state: np.ndarray, session: np.ndarray, masks: dict) -> dict:
    """Per segment: cash and glob cells and their inverse-variance pool."""
    out = {}
    for sg, m in masks.items():
        cells = {s: split(x, Y, state, m & (session == s)) for s in C.SESSIONS}
        out[sg] = cells | {"POOL": pool([cells[s] for s in C.SESSIONS])}
    return out


def h1_verdict_is(c: dict, L: dict) -> tuple[str, dict]:
    n_ok = all(min(c["IS"][s]["n_hi"], c["IS"][s]["n_lo"]) >= C.MIN_STATE_1H["IS"] for s in C.SESSIONS)
    ses_ok = {s: bool(c["IS"][s]["t"] >= L["ses_q05"][s]) for s in C.SESSIONS}
    t = c["IS"]["POOL"]["t"]
    if not n_ok or not np.isfinite(t):
        return "inconclusive", {"ses_ok": ses_ok, "n_ok": n_ok}
    if t > L["IS"]["pass"] and all(ses_ok.values()):
        return "supports", {"ses_ok": ses_ok, "n_ok": n_ok}
    if t < L["IS"]["contra"]:
        return "contradicts", {"ses_ok": ses_ok, "n_ok": n_ok}
    return "inconclusive", {"ses_ok": ses_ok, "n_ok": n_ok}


# ============================================================================ TRIG
def fwd_beta(za: np.ndarray, zb: np.ndarray, h: int = C.TRIG_H, hmin: int = C.TRIG_HMIN) -> np.ndarray:
    """beta20(s): OLS slope of za on zb over rows s + 1 .. s + h (>= hmin finite pairs); NaN otherwise."""
    f = np.isfinite(za) & np.isfinite(zb)
    a = np.where(f, za, 0.0)
    b = np.where(f, zb, 0.0)
    cs = [np.r_[0.0, np.cumsum(v)] for v in (f.astype(float), a, b, a * b, b * b)]
    T = len(za)
    s = np.arange(T)
    lo, hi = s + 1, np.minimum(s + 1 + h, T)
    n, sa, sb, sab, sbb = (c[hi] - c[lo] for c in cs)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sab - sa * sb / n
        var = sbb - sb * sb / n
        out = np.where((n >= hmin) & (s + h < T) & (var > 0), cov / var, np.nan)
    return out


def expanding_forecast(F: np.ndarray, y: np.ndarray, origins: np.ndarray, h: int = C.TRIG_H, nmin: int = C.TRAIN_MIN) -> np.ndarray:
    """Forecast of y at each origin from OLS of y on [1, F] over rows s with s + h <= o and finite data (>= nmin rows)."""
    F = np.asarray(F, float)
    F = F[:, None] if F.ndim == 1 else F
    X = np.column_stack([np.ones(len(y)), F])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    k = X.shape[1]
    Xo = np.where(ok[:, None], X, 0.0)
    yo = np.where(ok, y, 0.0)
    cxx = np.concatenate([np.zeros((1, k, k)), np.cumsum(Xo[:, :, None] * Xo[:, None, :], 0)], 0)
    cxy = np.concatenate([np.zeros((1, k)), np.cumsum(Xo * yo[:, None], 0)], 0)
    cn = np.r_[0, np.cumsum(ok)]
    out = np.full(len(origins), np.nan)
    for j, o in enumerate(origins):
        m = o - h + 1                                  # rows 0 .. o - h
        if m <= 0 or cn[m] < nmin or not np.isfinite(X[o]).all():
            continue
        A = cxx[m]
        if np.linalg.cond(A) > 1e12:
            continue
        out[j] = float(X[o] @ np.linalg.solve(A, cxy[m]))
    return out


def nw_mean_t(d: np.ndarray, lag: int = C.NW_LAG) -> tuple[float, float]:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return float("nan"), float("nan")
    u = d - d.mean()
    lrv = float(u @ u) / n
    for L in range(1, min(lag, n - 1) + 1):
        lrv += 2.0 * (1.0 - L / (lag + 1.0)) * float(u[L:] @ u[:-L]) / n
    se = math.sqrt(max(lrv, 1e-300) / n)
    return float(d.mean()), float(d.mean() / se)


def dm(eA: np.ndarray, eB: np.ndarray, lag: int = C.NW_LAG) -> dict:
    d = eB * eB - eA * eA
    m, t = nw_mean_t(d, lag)
    ok = np.isfinite(d)
    return {"dm": t, "mean_d": m, "mse_A": float(np.mean(eA[ok] ** 2)) if ok.any() else float("nan"),
            "mse_B": float(np.mean(eB[ok] ** 2)) if ok.any() else float("nan"), "n": int(ok.sum())}


def state_features(state: np.ndarray) -> np.ndarray:
    return np.column_stack([(state == "hi").astype(float), (state == "lo").astype(float)]).astype(float) * np.where(state == "", np.nan, 1.0)[:, None]


def circ(v: np.ndarray, k: int) -> np.ndarray:
    return np.roll(v, k, axis=0)
