"""RELX-R2a state-space and quantile relationships: H-RELX-9 (Kalman alt-on-BTC betas), H-RELX-10 (QAR asymmetry),
H-RELX-11 (BTC -> alt tail spillover, cross-quantilogram). Registered c2fbbe6.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_fg h9 | h10 | h11
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy import optimize, stats

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research.relx_r2a_acf import save
from ai_trader.research.relx_r2a_factor import wide

T0 = R.START_MS
FIT_END = 1751328000000
NU = 5.0


# ------------------------------------------------------------------ H-RELX-9


def kalman_panel(Y: np.ndarray, x: np.ndarray, q: np.ndarray, r: np.ndarray, ll_masks: list[np.ndarray], use: np.ndarray,
                 nu: float | None, keep_pred: bool = False):
    """2-state (alpha, beta random walks; Q = diag(q var_x, q)) Kalman filter vectorised over columns of Y (N) and a grid
    of (q, r) per column: q, r have shape (N, G). Updates on every finite (x, y); log likelihood accumulated only where
    use[t, i] and per time mask in ll_masks. Returns ll list (each (N, G)) and, if keep_pred, predictions for G = 1."""
    T, N = Y.shape
    G = q.shape[1]
    vx = np.nanvar(x)
    a = np.zeros((N, G))
    b = np.ones((N, G))
    P00 = np.full((N, G), 1e-4)
    P01 = np.zeros((N, G))
    P11 = np.full((N, G), 1.0)
    qa, qb = q * vx * 1e-2, q
    lls = [np.zeros((N, G)) for _ in ll_masks]
    pm = pf = None
    if keep_pred:
        pm = np.full((T, N), np.nan, np.float32)
        pf = np.full((T, N), np.nan, np.float32)
    c_t = (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * nu)) if nu else 0.0
    for t in range(T):
        P00 += qa
        P11 += qb
        xt = x[t]
        if not np.isfinite(xt):
            continue
        yt = Y[t][:, None]
        ok = np.isfinite(yt)
        F = P00 + 2 * xt * P01 + xt * xt * P11 + r
        mu = a + b * xt
        v = np.where(ok, yt - mu, 0.0)
        if keep_pred:
            pm[t] = mu[:, 0]
            pf[t] = F[:, 0]
        if nu is None:
            l_ = -0.5 * (np.log(2 * np.pi * F) + v * v / F)
            w = 1.0
        else:
            s2 = F * (nu - 2) / nu
            l_ = c_t - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(v * v / (nu * s2))
            w = (nu + 1) / (nu + v * v / s2)
        um = (ok & use[t][:, None])
        for j, msk in enumerate(ll_masks):
            if msk[t]:
                lls[j] += np.where(um, l_, 0.0)
        K0 = (P00 + xt * P01) / F
        K1 = (P01 + xt * P11) / F
        wk = np.where(ok, w, 0.0)
        a = a + wk * K0 * v
        b = b + wk * K1 * v
        P00 = P00 - wk * K0 * K0 * F
        P01 = P01 - wk * K0 * K1 * F
        P11 = np.maximum(P11 - wk * K1 * K1 * F, 1e-10)
        P00 = np.maximum(P00, 1e-14)
    return lls, pm, pf


def rolling_beta(Y: np.ndarray, x: np.ndarray, w: int):
    """alpha, beta, residual variance from OLS on rows t-w .. t-1 (per column), NaN-aware."""
    T, N = Y.shape
    X = np.repeat(x[:, None], N, 1)
    ok = np.isfinite(Y) & np.isfinite(X)
    Xo, Yo = np.where(ok, X, 0), np.where(ok, Y, 0)

    def cs(a):
        return np.vstack([np.zeros((1, N)), np.cumsum(a, 0)])

    n, sx, sy, sxx, sxy, syy = (cs(a) for a in (ok.astype(float), Xo, Yo, Xo * Xo, Xo * Yo, Yo * Yo))
    lo = np.maximum(np.arange(T) - w, 0)
    hi = np.arange(T)

    def win(c):
        return c[hi] - c[lo]

    nn, mx, my = win(n), win(sx), win(sy)
    cxx = win(sxx) - mx * mx / np.maximum(nn, 1)
    cxy = win(sxy) - mx * my / np.maximum(nn, 1)
    cyy = win(syy) - my * my / np.maximum(nn, 1)
    beta = np.where((nn >= w // 2) & (cxx > 0), cxy / np.where(cxx > 0, cxx, 1), np.nan)
    alpha = (my - beta * mx) / np.maximum(nn, 1)
    rv = (cyy - beta * cxy) / np.maximum(nn - 2, 1)
    return alpha, beta, rv


def ewma_beta(Y: np.ndarray, x: np.ndarray, hl: float):
    from scipy.signal import lfilter

    lam = 0.5 ** (1 / hl)
    T, N = Y.shape
    X = np.repeat(x[:, None], N, 1)
    ok = np.isfinite(Y) & np.isfinite(X)

    def ew(a):
        f = lfilter([1 - lam], [1, -lam], np.where(ok, a, 0.0), axis=0)
        return np.vstack([np.full((1, N), np.nan), f[:-1]])            # known at t: uses rows <= t-1

    wsum = ew(np.ones_like(Y))
    mx, my = ew(X) / wsum, ew(Y) / wsum
    cxx = ew(X * X) / wsum - mx * mx
    cxy = ew(X * Y) / wsum - mx * my
    cyy = ew(Y * Y) / wsum - my * my
    beta = cxy / np.where(cxx > 0, cxx, np.nan)
    alpha = my - beta * mx
    rv = np.maximum(cyy - beta * cxy, 1e-12)
    return alpha, beta, rv


def h9() -> dict:
    out = {"id": "H-RELX-9", "cells": [], "tables": {}}
    for tf in ("1h", "4h"):
        Wd = wide(tf)
        names = Wd["names"]
        step = Wd["step"]
        T = Wd["T"]
        tms = T0 + np.arange(T) * step
        bi = int(np.flatnonzero(names == "BTCUSDT")[0])
        x = Wd["r"][:, bi].astype(float)
        alts = np.array([i for i in range(len(names)) if i != bi])
        Y = Wd["r"][:, alts].astype(float)
        mem = Wd["mem"][:, alts]
        del Wd                                              # memory: only Y, x, mem are needed below
        tiers = []
        for i in alts:
            s = names[i]
            tt = R.tier_of(s, tms[tms >= R.PIT_MS])
            tt = tt[(tt >= 1) & (tt <= 3)]
            tiers.append(int(np.bincount(tt).argmax()) if len(tt) else 0)
        tiers = np.array(tiers)
        fitm = {"IS": tms < FIT_END, "HO": tms < R.CUTOFF_MS}
        evm = {"IS": (tms >= FIT_END) & (tms < R.CUTOFF_MS), "HO": tms >= R.CUTOFF_MS}
        okn = {k: ((mem & np.isfinite(Y) & np.isfinite(x)[:, None]) & m[:, None]).sum(0) >= 2000 for k, m in fitm.items()}
        # residual variance scale per column from fit-sample OLS
        rv0 = np.array([np.nanvar(Y[:, j] - np.nanmean(Y[:, j])) * 0.5 for j in range(len(alts))])
        qg = np.logspace(-9, -2, 15)
        rg = np.array([0.4, 0.6, 0.8, 1.0, 1.3])
        Q = np.tile(np.repeat(qg, len(rg))[None, :], (len(alts), 1))
        Rr = rv0[:, None] * np.tile(rg, len(qg))[None, :]
        best = {}
        for dist, nu in (("g", None), ("t", NU)):
            lls, _, _ = kalman_panel(Y, x, Q, Rr, [fitm["IS"], fitm["HO"]], mem, nu)
            for k, ll in zip(("IS", "HO"), lls):
                j = ll.argmax(1)
                best[(dist, k)] = (Q[np.arange(len(alts)), j], Rr[np.arange(len(alts)), j], ll.max(1))
        res_tf = {}
        for k in ("IS", "HO"):
            preds = {}
            for dist, nu in (("g", None), ("t", NU)):
                q_, r_, ll_ = best[(dist, k)]
                _, pm, pf = kalman_panel(Y, x, q_[:, None], r_[:, None], [], mem, nu, keep_pred=True)
                preds[dist] = (pm, pf, ll_)
            use_t = preds["t"][2] > preds["g"][2]
            pm = np.where(use_t[None, :], preds["t"][0], preds["g"][0])
            pf = np.where(use_t[None, :], preds["t"][1], preds["g"][1])
            del preds
            # comparators and losses, evaluated in column chunks (memory); per-time sums of loss differentials per tier
            w = int(30 * 24 * 3_600_000 // step)
            hl = 7 * 24 * 3_600_000 / step
            fm_all = fitm[k][:, None] & np.isfinite(Y) & np.isfinite(x)[:, None] & mem
            keys = [(nm, loss) for nm in ("rolling", "ewma", "const") for loss in ("mse", "logs")]
            dsum = {(tl, kk): np.zeros(T) for tl in (1, 2, 3) for kk in keys}
            dcnt = {tl: np.zeros(T) for tl in (1, 2, 3)}
            xx = x[:, None]
            for c0 in range(0, len(alts), 32):
                cs_ = slice(c0, min(c0 + 32, len(alts)))
                Yc, mc = Y[:, cs_], mem[:, cs_]
                pmc, pfc = pm[:, cs_].astype(float), pf[:, cs_].astype(float)
                ra, rb, rr_ = rolling_beta(Yc, x, w)
                ea, eb, er = ewma_beta(Yc, x, hl)
                nc = Yc.shape[1]
                ca, cb, cr = np.zeros(nc), np.zeros(nc), np.ones(nc)
                for j in range(nc):
                    mm = fm_all[:, c0 + j]
                    if mm.sum() > 50:
                        cb[j], ca[j] = np.polyfit(x[mm], Yc[mm, j], 1)
                        cr[j] = np.var(Yc[mm, j] - ca[j] - cb[j] * x[mm])
                e_k = (Yc - pmc) ** 2
                s2 = pfc * (NU - 2) / NU
                lt = -(math.lgamma((NU + 1) / 2) - math.lgamma(NU / 2) - 0.5 * np.log(math.pi * NU * s2)
                       - (NU + 1) / 2 * np.log1p(e_k / (NU * s2)))
                lg = 0.5 * (np.log(2 * np.pi * pfc) + e_k / pfc)
                ls_k = np.where(use_t[cs_][None, :], lt, lg)
                comps = {"rolling": (ra + rb * xx, rr_), "ewma": (ea + eb * xx, er),
                         "const": (ca + cb * xx, np.broadcast_to(cr, Yc.shape))}
                ev = evm[k][:, None] & mc & np.isfinite(Yc) & np.isfinite(xx) & np.isfinite(pmc) & okn[k][cs_][None, :]
                for mu, var in comps.values():
                    ev &= np.isfinite(mu) & np.isfinite(var) & (var > 0)
                tc = tiers[cs_]
                for tl in (1, 2, 3):
                    cols = tc == tl
                    if not cols.any():
                        continue
                    E = ev[:, cols]
                    dcnt[tl] += E.sum(1)
                    for nm, (mu, var) in comps.items():
                        mse_c = (Yc[:, cols] - mu[:, cols]) ** 2
                        ls_c = 0.5 * (np.log(2 * np.pi * var[:, cols]) + mse_c / var[:, cols])
                        dsum[(tl, (nm, "mse"))] += np.where(E, mse_c - e_k[:, cols], 0.0).sum(1)
                        dsum[(tl, (nm, "logs"))] += np.where(E, ls_c - ls_k[:, cols], 0.0).sum(1)
            cell_res = {}
            for tl in (1, 2, 3):
                rows = dcnt[tl] > 0
                if not rows.any():
                    cell_res[tl] = None
                    continue
                info, ps = {}, []
                for kk in keys:
                    dm = S.dm_hln(dsum[(tl, kk)][rows] / dcnt[tl][rows], 1)
                    ps.append(dm["p"])
                    info[f"{kk[0]}_{kk[1]}"] = {"mean": dm["mean"], "t": dm["t"], "p": dm["p"]}
                cell_res[tl] = {"p": max(ps), "t_min": min(v["t"] for v in info.values()), "detail": info,
                                "n_sym": int(((tiers == tl) & okn[k]).sum()), "n_rows": int(rows.sum()),
                                "share_t": float(use_t[tiers == tl].mean())}
            res_tf[k] = cell_res
        for tl in (1, 2, 3):
            cell = {"cell": f"{tf}_T{tl}", "sign": 1, "claim": True}
            for k in ("IS", "HO"):
                cr_ = res_tf[k][tl]
                if cr_ is None:
                    cell[k] = {"est": np.nan, "p": np.nan, "p_opp": np.nan, "n": 0}
                else:
                    opp = max(1 - v["p"] for v in cr_["detail"].values())
                    cell[k] = {"est": cr_["t_min"], "z": cr_["t_min"], "p": cr_["p"], "p_opp": opp, "n": cr_["n_rows"],
                               "n_sym": cr_["n_sym"], "share_t": cr_["share_t"], "detail": cr_["detail"]}
            out["cells"].append(cell)
        print(tf, "done", flush=True)
        del Y
    save("H-RELX-9", out)
    return out


# ------------------------------------------------------------------ H-RELX-10


TAUS = (0.05, 0.25, 0.5, 0.75, 0.95)


def qar_rows(tf: str):
    Wd = wide(tf)
    z, mem = Wd["z"].astype(float), Wd["mem"]
    T, N = z.shape
    zl = np.vstack([np.full((1, N), np.nan), z[:-1]])
    tt = np.repeat(np.arange(T)[:, None], N, 1)
    ok = mem & np.isfinite(z) & np.isfinite(zl) & (np.abs(z) < 50) & (np.abs(zl) < 50)
    return z[ok], zl[ok], tt[ok], T0 + tt[ok].astype(np.int64) * Wd["step"]


def skewt_fit(e: np.ndarray):
    from arch.univariate import SkewStudent

    d = SkewStudent()
    sd = e.std()
    u = e / sd

    def nll(p):
        try:
            return -d.loglikelihood(np.array(p), u, np.ones_like(u))
        except Exception:
            return 1e12

    res = optimize.minimize(nll, x0=[6.0, 0.0], bounds=[(2.1, 100), (-0.99, 0.99)], method="L-BFGS-B")
    return d, res.x, sd


def h10() -> dict:
    out = {"id": "H-RELX-10", "cells": [], "tables": {}}
    for tf in ("1h", "4h"):
        z, zl, tt, tms = qar_rows(tf)
        seg = R.segment(tms)
        X = np.column_stack([np.ones(len(z)), zl])
        cell = {"cell": tf, "sign": 1, "claim": True}
        for sg, segn in enumerate(("IS", "HO")):
            m = seg == sg
            betas = {tau: S.qr_fit(z[m], X[m], tau) for tau in TAUS}
            V = S.qr_cluster_cov(z[m], X[m], betas, tt[m])
            k = 2
            sl = np.array([betas[t][1] for t in TAUS])
            idx = [i * k + 1 for i in range(len(TAUS))]
            Vs = V[np.ix_(idx, idx)]
            Rm = np.zeros((len(TAUS) - 1, len(TAUS)))
            for i in range(len(TAUS) - 1):
                Rm[i, 0], Rm[i, i + 1] = -1, 1
            d = Rm @ sl
            wald = float(d @ np.linalg.pinv(Rm @ Vs @ Rm.T) @ d)
            p_w = float(stats.chi2.sf(wald, len(TAUS) - 1))
            diff = sl[-1] - sl[0]                                   # claim: b_0.05 < b_0.95  <=> diff > 0
            vd = Vs[0, 0] + Vs[-1, -1] - 2 * Vs[0, -1]
            zd = diff / math.sqrt(vd)
            cell[segn] = {"slopes": dict(zip(map(str, TAUS), sl.tolist())), "wald": wald, "p_wald": p_w, "diff_95_05": float(diff),
                          "z_diff": float(zd), "p_diff": S.p_one(zd, 1), "p_diff_opp": S.p_one(zd, -1), "n": int(m.sum())}
        # pinball DM: QAR vs OLS + skew-t (fit < FIT_END -> IS eval; all IS -> HO)
        for segn, fm, em in (("IS", tms < FIT_END, (tms >= FIT_END) & (seg == 0)), ("HO", seg == 0, seg == 1)):
            bq = {tau: S.qr_fit(z[fm], X[fm], tau) for tau in TAUS}
            bo = np.linalg.lstsq(X[fm], z[fm], rcond=None)[0]
            e = z[fm] - X[fm] @ bo
            dist, par, sd = skewt_fit(e)
            lq = np.zeros(em.sum())
            lb = np.zeros(em.sum())
            for tau in TAUS:
                lq += S.pinball(z[em], X[em] @ bq[tau], tau)
                lb += S.pinball(z[em], X[em] @ bo + sd * float(dist.ppf(np.array([tau]), par)[0]), tau)
            uq, inv = np.unique(tt[em], return_inverse=True)
            dd = np.bincount(inv, lb - lq) / np.bincount(inv)
            dm = S.dm_hln(dd, 1)
            cell[segn].update({"pinball_qar": float(lq.mean()), "pinball_olsskt": float(lb.mean()), "dm_t": dm["t"], "dm_p": dm["p"],
                               "skewt": par.tolist()})
        for segn in ("IS", "HO"):
            c = cell[segn]
            ps = [c["p_wald"], c["p_diff"], c["dm_p"]]
            c.update({"est": c["diff_95_05"], "z": c["z_diff"], "p": max(ps), "p_opp": c["p_diff_opp"], "parts_p": ps})
        out["cells"].append(cell)
        print(tf, json.dumps(cell, default=float)[:600], flush=True)
    save("H-RELX-10", out)
    return out


# ------------------------------------------------------------------ H-RELX-11


def h11() -> dict:
    Wd = wide("1h")
    names, r, mem = Wd["names"], Wd["r"].astype(float), Wd["mem"]
    T = Wd["T"]
    tms = T0 + np.arange(T) * Wd["step"]
    bi = int(np.flatnonzero(names == "BTCUSDT")[0])
    b = r[:, bi]
    seg = R.segment(tms)
    rng = np.random.default_rng(20261221)
    out = {"id": "H-RELX-11", "cells": [{"cell": "lower_tail_sum>0", "sign": 1, "claim": True},
                                        {"cell": "lower_minus_upper>0", "sign": 1, "claim": True}], "tables": {}}
    for sg, segn in enumerate(("IS", "HO")):
        rows = np.flatnonzero(seg == sg)
        rows = rows[rows >= 3]
        bl = np.column_stack([b[rows - k] for k in (1, 2, 3)])
        hb = {tau: np.column_stack([tau - (bl[:, k] < np.nanquantile(b[rows], tau)) for k in range(3)]) for tau in (0.05, 0.95)}
        for tau in hb:
            hb[tau][~np.isfinite(bl)] = np.nan
        cols, ha = [], {0.05: [], 0.95: []}
        for i in range(len(names)):
            if i == bi:
                continue
            a = np.where(mem[rows, i], r[rows, i], np.nan)
            ok = np.isfinite(a) & np.isfinite(bl).all(1)
            if ok.sum() < 1000:
                continue
            Xo = np.column_stack([np.ones(ok.sum()), bl[ok]])
            e = np.full(len(a), np.nan)
            e[ok] = a[ok] - Xo @ np.linalg.lstsq(Xo, a[ok], rcond=None)[0]
            for tau in ha:
                q = np.nanquantile(e, tau)
                h = tau - (e < q)
                h[~ok] = np.nan
                ha[tau].append(h)
            cols.append(i)
        HA = {tau: np.column_stack(v) for tau, v in ha.items()}

        def stat(idx):
            rho = {}
            for tau in (0.05, 0.95):
                A = HA[tau][idx]
                vals = []
                for k in range(3):
                    Bk = hb[tau][idx, k][:, None]
                    ok = np.isfinite(A) & np.isfinite(Bk)
                    Ao, Bo = np.where(ok, A, 0), np.where(ok, Bk, 0)
                    num = (Ao * Bo).sum(0)
                    den = np.sqrt((Ao * Ao).sum(0) * (Bo * Bo).sum(0))
                    vals.append(np.nanmean(num / np.where(den > 0, den, np.nan)))
                rho[tau] = np.array(vals)
            return rho

        base = stat(np.arange(len(rows)))
        S1, S2 = base[0.05].sum(), (base[0.05] - base[0.95]).sum()
        bs1, bs2 = [], []
        for _ in range(499):
            ii = S.stationary_boot_idx_fast(len(rows), 24, rng)
            rb = stat(ii)
            bs1.append(rb[0.05].sum())
            bs2.append((rb[0.05] - rb[0.95]).sum())
        bs1, bs2 = np.array(bs1), np.array(bs2)
        for ci, (st, bs) in enumerate(((S1, bs1), (S2, bs2))):
            se = float(np.std(bs))
            out["cells"][ci][segn] = {"est": float(st), "se": se, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                      "z": float(st / se), "p": float((1 + np.sum(bs - st >= st)) / (len(bs) + 1)),
                                      "p_opp": float((1 + np.sum(bs - st <= st)) / (len(bs) + 1)), "n_alts": len(cols), "T": int(len(rows))}
        out["tables"][segn] = {"rho_05": base[0.05].tolist(), "rho_95": base[0.95].tolist()}
    save("H-RELX-11", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h9", "h10", "h11"])
    a = ap.parse_args()
    {"h9": h9, "h10": h10, "h11": h11}[a.cmd]()


if __name__ == "__main__":
    main()
