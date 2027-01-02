"""WKDGAP statistics (frozen at the premise commit).

gap rows     g(a) = ln(RV_08 / w1)(a) - mean ln(RV_08 / w1)(matched(s(a)) minus a) via wkiev.stats.lev on the ratio dict.
             Anchors: 'sun' (s = a - 1), 'fri' (s = a + 1; CPI / NFP / FOMC Fridays dropped), 'mon' (arm, s = a - 2; NYSE-holiday
             Mondays dropped), 'tue' / 'thu' (relabel worlds; ordinary days only).
cell lines   wkiev.stats.level_lines: A the centred 4-week block bootstrap, S studentized (t(0.95, n_blocks - 1) x A's se),
             W 13-week block worlds, B the relabelled-Tuesday design null (the cell's demeaned ordinary-Tuesday gaps, n draws in
             4-week blocks). Pooled over E1-E3 by count: wkiev.stats.pooled_lines (A, W, B combined; S on the combined se at
             t(0.95, total blocks - 1), the studentized version registered here instead of WKIEV's 1.645). Registered line = the
             most conservative over the families.
gap rule     pass iff every period has >= 3 rows, pooled g < 0 and < the pooled lower line, and no period mean > its upper
             line; contra iff pooled g > the pooled upper line. HO: pass iff mean < 0 and < the HO lower line; fail iff > upper,
             the HO lines at the 0.025 / 0.975 quantiles (ho_lines; premise fix).
learn        weekly Saturdays from 2021: y = lev_sat (w1), r = the realised Saturday log ratio (lev on RV_08); xb(w) = mean r
             over w-13 .. w-1, xf(w) = mean r over w+1 .. w+13 (each >= 8 of 13 present; xf inside the same side of the cut,
             xb may reach back across it); OLS y = a + b_back xb + b_fwd xf; D = b_back - b_fwd. Null families (D = 0 by
             construction): F1 both series AAFT phase-randomised independently (autocorrelation and marginals kept), F2
             symmetric planted worlds (r AAFT-surrogated, y = c m_sym(r) + AR(1) noise with c, phi, sd from y on the symmetric
             +-13-week mean), F3 independent AR(1)-matched y and r. Lines = min q05 / max q95 over the families.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from scipy import stats as SS

from ai_trader.research.wkiev import stats as WS

from . import common as C


# ============================================================================ gap rows
def anchors(kind: str, b: dict, start: date = date(2020, 1, 4), end: date = C.LAST) -> list[tuple[date, date]]:
    hol, rel = b["hol"], b["rel"]
    if kind == "mon":
        out = []
        for s in WS.saturdays(start - timedelta(days=7), end):
            a = s + timedelta(days=2)
            if start <= a <= end and a not in hol:
                out.append((a, s))
        return out
    if kind in ("tue", "thu"):
        return WS.anchors(kind, start=start, end=end, hol=hol, excl=rel)
    a = WS.anchors(kind, start=start, end=end)
    if kind == "fri":
        a = [(d, s) for d, s in a if d not in rel]
    return a


def gap_rows(kind: str, b: dict, val_key: str = "ratio", read_event: bool = True, start: date = date(2020, 1, 4),
             end: date = C.LAST) -> list[dict]:
    return WS.lev(anchors(kind, b, start, end), b[val_key], b["hol"], b["near"], read_event=read_event)


def cells(ev: list[dict], segs) -> dict:
    return WS.cells(ev, segs)


# ============================================================================ lines
def cell_lines(x: np.ndarray, rng, tue: np.ndarray | None, reps: int = C.N_BOOT) -> dict:
    return WS.level_lines(x, rng, tue=tue, reps=reps)


def ho_lines(x: np.ndarray, rng, tue: np.ndarray | None, q: float = C.HO_Q, reps: int = C.N_BOOT) -> dict:
    """HO lines (premise fix): the same four families at the q / 1 - q quantiles (t(1 - q) for S); ~20 HO rows made the
    0.05 lines too narrow on Thursday worlds (size 0.061 > 0.06, single families 11-24 %)."""
    ll = WS.level_lines(x, rng, tue=tue, reps=reps)
    fam = {k: (float(np.quantile(d, q)), float(np.quantile(d, 1 - q))) for k, d in ll["_draws"].items()}
    nb = max(2, int(np.ceil(len(x) / C.BLOCK_LEVEL)))
    tq = float(SS.t.ppf(1 - q, nb - 1))
    fam["S"] = (-tq * ll["se_block"], tq * ll["se_block"])
    return {**ll, "families": fam, "lo": min(v[0] for v in fam.values()), "hi": max(v[1] for v in fam.values()), "t_q": tq, "q": q}


def pooled_lines(per: dict, n: dict) -> dict:
    """wkiev.stats.pooled_lines with S studentized at t(0.95, total blocks - 1)."""
    p = WS.pooled_lines(per, n)
    nb = sum(max(2, int(np.ceil(n[s] / C.BLOCK_LEVEL))) for s in per)
    tq = float(SS.t.ppf(0.95, nb - 1))
    p["families"]["S"] = (-tq * p["se"], tq * p["se"])
    p["lo"] = min(v[0] for v in p["families"].values())
    p["hi"] = max(v[1] for v in p["families"].values())
    p["t_q95"] = tq
    return p


def gap_rule(means: dict, n: dict, lines: dict, pooled_mean: float, pooled: dict, segs=C.GAP_SEGS) -> dict:
    all_eval = all(n.get(s, 0) >= C.MIN_CELL for s in segs)
    above = {s: bool(s in lines and means[s] > lines[s]["hi"]) for s in segs}
    passed = bool(all_eval and pooled_mean < 0 and pooled_mean < pooled["lo"] and not any(above.values()))
    contra = bool(pooled_mean > pooled["hi"])
    return {"pass": passed, "contra": contra, "period_above_q95": above, "all_evaluable": all_eval,
            "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def ho_rule(m: float, ln: dict) -> dict:
    return {"pass": bool(m < 0 and m < ln["lo"]), "fail": bool(m > ln["hi"])}


def p_low(null: np.ndarray, est: float) -> float:
    return WS.p_low(null, est)


def p_high(null: np.ndarray, est: float) -> float:
    return WS.p_high(null, est)


def two_part(is_pass: bool, is_contra: bool, ho_pass: bool, ho_fail: bool) -> tuple[str, str]:
    return WS.two_part(is_pass, is_contra, ho_pass, ho_fail)


def strip(d):
    return WS.strip(d)


# ============================================================================ fast per-world rule (premise size / power)
def _world_lines(X: np.ndarray, rng, reps: int, tue_c: np.ndarray | None, q: float = 0.05):
    """Per-world most-conservative (lo, hi) for the mean of each row of X (worlds x n): A, S, W, B families with `reps` draws
    at the q / 1 - q quantiles."""
    nw, n = X.shape
    Xc = X - X.mean(1, keepdims=True)
    iA = WS.mbb_idx(n, C.BLOCK_LEVEL, reps, rng)
    iW = WS.mbb_idx(n, C.BLOCK_WORLD, reps, rng)
    A = Xc[:, iA].mean(2)                                   # (nw, reps)
    W = Xc[:, iW].mean(2)
    nb = max(2, int(np.ceil(n / C.BLOCK_LEVEL)))
    se = A.std(1, ddof=1)
    tq = float(SS.t.ppf(1 - q, nb - 1))
    lo = np.minimum.reduce([np.quantile(A, q, axis=1), -tq * se, np.quantile(W, q, axis=1)])
    hi = np.maximum.reduce([np.quantile(A, 1 - q, axis=1), tq * se, np.quantile(W, 1 - q, axis=1)])
    fam = {"A": (np.quantile(A, q, axis=1), np.quantile(A, 1 - q, axis=1)), "S": (-tq * se, tq * se),
           "W": (np.quantile(W, q, axis=1), np.quantile(W, 1 - q, axis=1))}
    if tue_c is not None:
        B = tue_c[WS.mbb_idx(len(tue_c), C.BLOCK_LEVEL, reps, rng, n_out=n)].mean(1)
        blo, bhi = float(np.quantile(B, q)), float(np.quantile(B, 1 - q))
        lo = np.minimum(lo, blo)
        hi = np.maximum(hi, bhi)
        fam["B"] = (np.full(nw, blo), np.full(nw, bhi))
    return lo, hi, fam, A, W, se


def world_rule(worlds: dict, tue_c: dict | None, rng, reps: int = C.N_BOOT_WORLD, segs=C.GAP_SEGS, eff: float = 0.0) -> dict:
    """worlds: {seg: (nw, n_seg) arrays with true mean 0}; eff planted in every cell. Lines are recomputed in every world.
    Returns pass / contra rates of the registered gap rule and of each single family's pooled rule."""
    per = {}
    for s in segs:
        X = worlds[s] + eff
        lo, hi, fam, A, W, se = _world_lines(X, rng, reps, None if tue_c is None else tue_c[s])
        per[s] = {"X": X, "lo": lo, "hi": hi, "fam": fam, "A": A, "W": W, "se": se, "n": X.shape[1]}
    N = sum(per[s]["n"] for s in segs)
    wt = {s: per[s]["n"] / N for s in segs}
    pm = sum(wt[s] * per[s]["X"].mean(1) for s in segs)
    pA = sum(wt[s] * per[s]["A"] for s in segs)
    pW = sum(wt[s] * per[s]["W"] for s in segs)
    se = np.sqrt(sum(wt[s] ** 2 * per[s]["se"] ** 2 for s in segs))
    nb = sum(max(2, int(np.ceil(per[s]["n"] / C.BLOCK_LEVEL))) for s in segs)
    tq = float(SS.t.ppf(0.95, nb - 1))
    fam = {"A": (np.quantile(pA, 0.05, axis=1), np.quantile(pA, 0.95, axis=1)), "W": (np.quantile(pW, 0.05, axis=1), np.quantile(pW, 0.95, axis=1)),
           "S": (-tq * se, tq * se), "z1.645": (-1.645 * se, 1.645 * se)}
    if tue_c is not None:
        pB = sum(wt[s] * tue_c[s][WS.mbb_idx(len(tue_c[s]), C.BLOCK_LEVEL, reps, rng, n_out=per[s]["n"])].mean(1) for s in segs)
        fam["B"] = (np.full(len(pm), float(np.quantile(pB, 0.05))), np.full(len(pm), float(np.quantile(pB, 0.95))))
    reg = [k for k in fam if k != "z1.645"]
    plo = np.minimum.reduce([fam[k][0] for k in reg])
    phi = np.maximum.reduce([fam[k][1] for k in reg])
    above = np.zeros(len(pm), bool)
    for s in segs:
        above |= per[s]["X"].mean(1) > per[s]["hi"]
    passed = (pm < 0) & (pm < plo) & ~above
    contra = pm > phi
    single = {k: float(np.mean((pm < 0) & (pm < v[0]))) for k, v in fam.items()}
    single_c = {k: float(np.mean(pm > v[1])) for k, v in fam.items()}
    return {"pass": float(passed.mean()), "contra": float(contra.mean()), "single_family_pass": single,
            "single_family_contra": single_c, "worlds": int(len(pm))}


def world_rule_ho(X: np.ndarray, tue_c: np.ndarray | None, rng, reps: int = C.N_BOOT_WORLD, eff: float = 0.0,
                  q: float = C.HO_Q) -> dict:
    Xe = X + eff
    lo, hi, fam, *_ = _world_lines(Xe, rng, reps, tue_c, q)
    m = Xe.mean(1)
    return {"pass": float(np.mean((m < 0) & (m < lo))), "fail": float(np.mean(m > hi)),
            "single_family_pass": {k: float(np.mean((m < 0) & (m < v[0]))) for k, v in fam.items()}}


# ============================================================================ WKLEARN
def weekly(b: dict, start: date = C.LEARN_START, end: date = C.LAST) -> dict:
    """Weekly Saturday grid with y = lev_sat (w1) and r = the realised Saturday log ratio (RV_08), NaN where not usable."""
    sats = [s for s in WS.saturdays(start, end)]
    ey = {e["date"]: e["x"] for e in WS.lev([(s, s) for s in sats], b["w1"], b["hol"], b["near"])}
    er = {e["date"]: e["x"] for e in WS.lev([(s, s) for s in sats], b["rv"], b["hol"], b["near"])}
    y = np.array([ey.get(s, np.nan) for s in sats])
    r = np.array([er.get(s, np.nan) for s in sats])
    ho = np.array([s >= C.CUT for s in sats])
    return {"dates": sats, "y": y, "r": r, "ho": ho}


def windows(R: np.ndarray, ho: np.ndarray, win: int = C.WIN, minw: int = C.MIN_WIN) -> tuple[np.ndarray, np.ndarray]:
    """R: (k, n) realised series (NaN allowed). xb = mean over w-win .. w-1 (any side), xf = mean over w+1 .. w+win restricted
    to weeks on w's side of the cut; NaN unless >= minw values."""
    R = np.atleast_2d(R)
    k, n = R.shape
    v = np.where(np.isfinite(R), R, 0.0)
    c = np.isfinite(R).astype(float)
    cs = np.concatenate([np.zeros((k, 1)), np.cumsum(v, 1)], 1)
    cc = np.concatenate([np.zeros((k, 1)), np.cumsum(c, 1)], 1)
    xb = np.full((k, n), np.nan)
    xf = np.full((k, n), np.nan)
    last_is = int(np.sum(~ho))                             # index of the first HO week
    for w in range(n):
        a0 = max(0, w - win)
        cnt = cc[:, w] - cc[:, a0]
        s = cs[:, w] - cs[:, a0]
        ok = cnt >= minw
        xb[ok, w] = s[ok] / cnt[ok]
        lim = last_is if not ho[w] else n
        b1 = min(w + 1 + win, lim)
        if b1 <= w + 1:
            continue
        cnt = cc[:, b1] - cc[:, w + 1]
        s = cs[:, b1] - cs[:, w + 1]
        ok = cnt >= minw
        xf[ok, w] = s[ok] / cnt[ok]
    return xb, xf


def sym_mean(R: np.ndarray, ho: np.ndarray, win: int = C.WIN, minw: int = 2 * C.MIN_WIN) -> np.ndarray:
    xb, xf = windows(R, ho, win, C.MIN_WIN)
    return np.where(np.isfinite(xb) & np.isfinite(xf), 0.5 * (xb + xf), np.nan)


def ols_D(Y: np.ndarray, XB: np.ndarray, XF: np.ndarray, rows: np.ndarray) -> dict:
    """Batched OLS y = a + b_back xb + b_fwd xf on rows (bool (n,)) where all three are finite; Y / XB / XF (k, n)."""
    Y, XB, XF = np.atleast_2d(Y), np.atleast_2d(XB), np.atleast_2d(XF)
    m = np.isfinite(Y) & np.isfinite(XB) & np.isfinite(XF) & rows[None, :]
    w = m.astype(float)
    y = np.where(m, Y, 0.0)
    b = np.where(m, XB, 0.0)
    f = np.where(m, XF, 0.0)
    n = w.sum(1)
    S = lambda u, v: (u * v).sum(1)  # noqa: E731
    XtX = np.stack([np.stack([n, S(w, b), S(w, f)], -1), np.stack([S(w, b), S(b, b), S(b, f)], -1),
                    np.stack([S(w, f), S(b, f), S(f, f)], -1)], -2)
    Xty = np.stack([S(w, y), S(b, y), S(f, y)], -1)
    ok = n >= 8
    beta = np.full((len(n), 3), np.nan)
    if ok.any():
        det = np.linalg.det(XtX[ok])
        good = np.abs(det) > 1e-12
        idx = np.flatnonzero(ok)[good]
        beta[idx] = np.linalg.solve(XtX[idx], Xty[idx][..., None])[..., 0]
    return {"a": beta[:, 0], "b_back": beta[:, 1], "b_fwd": beta[:, 2], "D": beta[:, 1] - beta[:, 2], "n": n}


def _interp(x: np.ndarray) -> np.ndarray:
    i = np.arange(len(x))
    ok = np.isfinite(x)
    return np.interp(i, i[ok], x[ok])


def aaft(x: np.ndarray, reps: int, rng) -> np.ndarray:
    """Amplitude-adjusted Fourier-transform surrogates of x (NaNs interpolated first, then put back): (reps, n)."""
    mask = np.isfinite(x)
    z = _interp(x)
    n = len(z)
    srt = np.sort(z)
    g = np.sort(rng.standard_normal((reps, n)), 1)
    rk = np.argsort(np.argsort(z))
    gz = g[:, rk]                                          # Gaussianised in x's rank order
    F = np.fft.rfft(gz - gz.mean(1, keepdims=True), axis=1)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, F.shape))
    ph[:, 0] = 1.0
    if n % 2 == 0:
        ph[:, -1] = 1.0
    s = np.fft.irfft(F * ph, n=n, axis=1)
    out = srt[np.argsort(np.argsort(s, 1), 1)]
    out[:, ~mask] = np.nan
    return out


def ar1_fit(x: np.ndarray) -> tuple[float, float, float]:
    z = x[np.isfinite(x)]
    z0, z1 = z[:-1] - z.mean(), z[1:] - z.mean()
    phi = float(np.clip((z0 @ z1) / max(z0 @ z0, 1e-300), -0.99, 0.99))
    return float(z.mean()), phi, float(np.std(z, ddof=1))


def ar1_sim(mu: float, phi: float, sd: float, n: int, reps: int, rng, mask: np.ndarray | None = None) -> np.ndarray:
    e = rng.standard_normal((reps, n)) * sd * np.sqrt(1 - phi ** 2)
    x = np.empty((reps, n))
    x[:, 0] = rng.standard_normal(reps) * sd
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    x = x + mu
    if mask is not None:
        x[:, ~mask] = np.nan
    return x


def learn_null(y: np.ndarray, r: np.ndarray, ho: np.ndarray, rows: np.ndarray, reps: int, rng) -> dict:
    """The three null families' D draws for rows (see module doc)."""
    my, mr = np.isfinite(y), np.isfinite(r)
    n = len(y)
    out = {}
    # F1: independent AAFT surrogates of both
    Ys, Rs = aaft(y, reps, rng), aaft(r, reps, rng)
    xb, xf = windows(Rs, ho)
    out["F1"] = ols_D(Ys, xb, xf, rows)["D"]
    # F2: symmetric planted worlds
    ms = sym_mean(r[None, :], ho)[0]
    ok = my & np.isfinite(ms) & rows
    if ok.sum() >= 10:
        X = np.column_stack([np.ones(ok.sum()), ms[ok]])
        coef = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        res = np.full(n, np.nan)
        res[ok] = y[ok] - X @ coef
        mu_e, phi_e, sd_e = ar1_fit(res)
    else:
        coef, (mu_e, phi_e, sd_e) = np.array([np.nanmean(y), 0.0]), ar1_fit(y)
    Rs2 = aaft(r, reps, rng)
    ms2 = sym_mean(Rs2, ho)
    E = ar1_sim(0.0, phi_e, sd_e, n, reps, rng)
    Y2 = coef[0] + coef[1] * np.where(np.isfinite(ms2), ms2, np.nanmean(ms2)) + E
    Y2[:, ~my] = np.nan
    xb2, xf2 = windows(Rs2, ho)
    out["F2"] = ols_D(Y2, xb2, xf2, rows)["D"]
    # F3: independent AR(1)-matched
    Y3 = ar1_sim(*ar1_fit(y), n, reps, rng, mask=my)
    R3 = ar1_sim(*ar1_fit(r), n, reps, rng, mask=mr)
    xb3, xf3 = windows(R3, ho)
    out["F3"] = ols_D(Y3, xb3, xf3, rows)["D"]
    fam = {k: (float(np.nanquantile(v, 0.05)), float(np.nanquantile(v, 0.95))) for k, v in out.items()}
    return {"families": fam, "lo": min(v[0] for v in fam.values()), "hi": max(v[1] for v in fam.values()),
            "sym_coef": [float(c) for c in coef], "resid_ar1": [float(mu_e), float(phi_e), float(sd_e)], "_draws": out}


def learn_stat(y: np.ndarray, r: np.ndarray, ho: np.ndarray, rows: np.ndarray) -> dict:
    xb, xf = windows(r[None, :], ho)
    o = ols_D(y[None, :], xb, xf, rows)
    return {k: float(v[0]) for k, v in o.items()} | {"corr_xb_xf": float(_corr(xb[0], xf[0], rows))}


def _corr(a, b, rows) -> float:
    m = np.isfinite(a) & np.isfinite(b) & rows
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 else float("nan")


def learn_rule(st: dict, ln: dict) -> dict:
    passed = bool(st["D"] > ln["hi"] and st["b_back"] > 0)
    contra = bool(st["D"] < ln["lo"])
    return {"pass": passed, "contra": contra, "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def one_break(x: np.ndarray, trim: int = 13) -> dict:
    """Least-squares single mean-break index (descriptive; Bai-Perron with m = 1) on the finite values."""
    i = np.flatnonzero(np.isfinite(x))
    z = x[i]
    best, k_best = np.inf, None
    for k in range(trim, len(z) - trim):
        s = ((z[:k] - z[:k].mean()) ** 2).sum() + ((z[k:] - z[k:].mean()) ** 2).sum()
        if s < best:
            best, k_best = s, k
    return {"index": int(i[k_best]) if k_best is not None else None, "mean_before": float(z[:k_best].mean()) if k_best else None,
            "mean_after": float(z[k_best:].mean()) if k_best else None}
