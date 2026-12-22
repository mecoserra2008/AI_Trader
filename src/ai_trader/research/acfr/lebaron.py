"""ACFR H-ACFR-4: LeBaron effect. Pooled panel OLS z_t = a + b z_{t-1} + c z_{t-1} v + d v + e (v = standardised log
sigma_{t|t-1} vs its trailing 365-day mean / sd), Driscoll-Kraay SEs from daily-aggregated scores (NW over days);
variant on raw r_ds; LeBaron's exponential form at 1h by profile NLS.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.lebaron     -> res/lebaron.json
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy import stats as st

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import stats as S

RES = D.OUT / "res"
FREQS = ("5m", "15m", "1h", "4h", "1d")
NDAY = int((D.CUTOFF_MS + 200 * S.DAY - D.T0_MS) // S.DAY) + 1
THETAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def rows(b: dict, kind: str):
    y = b["z"].astype(float) if kind == "z" else b["r_ds"].astype(float)
    v = b["v"].astype(float)
    yl = np.r_[np.nan, y[:-1]]
    X = np.column_stack([np.ones(len(y)), yl, yl * v, v])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    if kind == "r":
        ok &= np.isfinite(b["z"])                         # same rows as the z regression (post burn-in)
    return X, y, ok


def panel(freq: str, kind: str) -> dict:
    out = {}
    G = {s: (np.zeros((4, 4)), np.zeros(4)) for s in (0, 1)}
    for sym in D.A20:
        b = D.load(sym, freq, ("ts", "z", "r_ds", "v"))
        X, y, ok = rows(b, kind)
        seg = (b["ts"] >= D.CUTOFF_MS).astype(int)
        for s in (0, 1):
            m = ok & (seg == s)
            G[s][0][:] += X[m].T @ X[m]
            G[s][1][:] += X[m].T @ y[m]
    for s, nm in ((0, "llm_in_sample"), (1, "clean_holdout")):
        XtX, Xy = G[s]
        if XtX[0, 0] < 1000:
            continue
        beta = np.linalg.solve(XtX, Xy)
        sc = np.zeros((NDAY, 4))
        for sym in D.A20:
            b = D.load(sym, freq, ("ts", "z", "r_ds", "v"))
            X, y, ok = rows(b, kind)
            m = ok & ((b["ts"] >= D.CUTOFF_MS).astype(int) == s)
            e = y[m] - X[m] @ beta
            d = ((b["ts"][m] - D.T0_MS) // S.DAY).astype(np.int64)
            for j in range(4):
                sc[:, j] += np.bincount(d, X[m, j] * e, minlength=NDAY)[:NDAY]
        used = np.abs(sc).sum(1) > 0
        Sm = S.nw_cov(sc[used], max(S.nw_auto(int(used.sum())), 7))
        Ai = np.linalg.inv(XtX)
        V = Ai @ Sm @ Ai
        se = np.sqrt(np.diag(V))
        t = beta / se
        out[nm] = {"n": float(XtX[0, 0]), "beta": beta.tolist(), "se": se.tolist(), "t": t.tolist(),
                   "c_p_lt0": float(st.norm.cdf(t[2])), "c_p_gt0": float(st.norm.sf(t[2])), "days": int(used.sum())}
    return out


def exp_form(freq: str = "1h") -> dict:
    """z_t = a + (phi0 + phi1 exp(-s_t / theta)) z_{t-1}, s_t = sigma^2_{t|t-1} / trailing-365d mean (IS rows); theta by
    profile SSE over THETAS, (a, phi0, phi1) by OLS."""
    acc = {th: (np.zeros((3, 3)), np.zeros(3), 0.0) for th in THETAS}
    for sym in D.A20:
        b = D.load(sym, freq, ("ts", "z", "lsig"))
        z = b["z"].astype(float)
        sig2 = np.exp(2 * b["lsig"].astype(float))
        bpd = D.BPD[freq]
        m365, _ = D.trailing_std(sig2, 365 * bpd)
        s = sig2 / m365
        zl = np.r_[np.nan, z[:-1]]
        ok = np.isfinite(z) & np.isfinite(zl) & np.isfinite(s) & (b["ts"] < D.CUTOFF_MS)
        for th in THETAS:
            X = np.column_stack([np.ones(ok.sum()), zl[ok], zl[ok] * np.exp(-s[ok] / th)])
            A, c, yy = acc[th]
            acc[th] = (A + X.T @ X, c + X.T @ z[ok], yy + float(z[ok] @ z[ok]))
    best = None
    for th, (A, c, yy) in acc.items():
        bb = np.linalg.solve(A, c)
        sse = yy - 2 * bb @ c + bb @ A @ bb
        if best is None or sse < best[0]:
            best = (sse, th, bb)
    return {"theta": best[1], "a_phi0_phi1": best[2].tolist(), "rho_at_s1": float(best[2][1] + best[2][2] * math.exp(-1 / best[1])),
            "rho_at_s3": float(best[2][1] + best[2][2] * math.exp(-3 / best[1])),
            "rho_at_s0.3": float(best[2][1] + best[2][2] * math.exp(-0.3 / best[1]))}


def run() -> dict:
    out = {"z": {}, "r": {}}
    for fq in FREQS:
        out["z"][fq] = panel(fq, "z")
        out["r"][fq] = panel(fq, "r")
        print(fq, out["z"][fq].get("llm_in_sample", {}).get("t"), flush=True)
    out["exp_1h"] = exp_form("1h")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "lebaron.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
