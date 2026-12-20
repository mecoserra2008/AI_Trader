"""INTX H-INTX-7 (power-law leverage kernel -> quantiles) and H-INTX-8 (funding x OI distributional regression).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_dist h7    -> data/research/intx/h7.json
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_dist h8    -> data/research/intx/h8.json

Target: z_{t+1} = r_{t+1} / sigma_{t+1|t} (L panel, 1h / 4h / 1d bars), pooled per class (T23 rows only on tier-2/3
days). Walk-forward origins 2024-01-01, 2025-01-01, 2026-01-01 (IS test), 2026-07-01 (holdout, fit on rows < cutoff),
training rows end 1 day before each origin. Baseline / H-INTX-8 family: Fernandez-Steel skew-t,
f(z) = 2 / (g + 1/g) t_nu(u) / sigma, u = x / g (x >= 0) or g x (x < 0), x = (z - mu) / sigma.
"""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import optimize, stats
from scipy.special import digamma, gammaln

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import L_UNIV, T1, load_panel

ORIGINS = [datetime(2024, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC),
           datetime(2026, 7, 1, tzinfo=UTC)]
ORIGIN_MS = [int(o.timestamp() * 1000) for o in ORIGINS]
EMB = 86_400_000
TAUS = (0.05, 0.25, 0.5, 0.75, 0.95)
BETAS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
KMAX = {"1h": 168, "4h": 84, "1d": 60}
CLASSES = {"T1": list(T1), "T23": [s for s in L_UNIV if s not in T1]}
QGRID49 = np.arange(1, 50) / 50


# ------------------------------------------------------------------ skew-t (pure, tested)


def fs_logpdf(z, mu, lsig, lg, eta):
    sig, g = np.exp(lsig), np.exp(lg)
    nu = 2.0 + np.exp(eta)
    x = (z - mu) / sig
    u = np.where(x >= 0, x / g, x * g)
    lt = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(u * u / nu)
    return math.log(2.0) - np.log(g + 1 / g) + lt - lsig


def fs_grad(z, mu, lsig, lg, eta):
    """d log f / d (mu, log sigma, log g, eta)."""
    sig, g = np.exp(lsig), np.exp(lg)
    nu = 2.0 + np.exp(eta)
    x = (z - mu) / sig
    pos = x >= 0
    sg = np.where(pos, 1.0, -1.0)
    gs = np.where(pos, 1 / g, g)
    u = x * gs
    gu = -(nu + 1) * u / (nu + u * u)
    d_mu = gu * (-gs / sig)
    d_ls = gu * (-u) - 1.0
    d_lg = gu * (-sg * u) - (g - 1 / g) / (g + 1 / g)
    d_nu = (0.5 * digamma((nu + 1) / 2) - 0.5 * digamma(nu / 2) - 0.5 / nu - 0.5 * np.log1p(u * u / nu)
            + (nu + 1) * u * u / (2 * nu * (nu + u * u)))
    d_eta = d_nu * (nu - 2.0)
    return d_mu, d_ls, d_lg, d_eta


def fs_ppf(p, mu, lsig, lg, eta):
    sig, g = np.exp(lsig), np.exp(lg)
    nu = 2.0 + np.exp(eta)
    p0 = 1 / (1 + g * g)
    lo = p < p0
    q_lo = stats.t.ppf(np.clip(p * (1 + g * g) / 2, 1e-12, 1 - 1e-12), nu) / g
    q_hi = g * stats.t.ppf(np.clip(0.5 + (p - p0) * (1 + g * g) / (2 * g * g), 1e-12, 1 - 1e-12), nu)
    return mu + sig * np.where(lo, q_lo, q_hi)


def _unpack(theta, k):
    return theta[:k], theta[k:2 * k], theta[2 * k:3 * k], theta[3 * k:]


def fs_fit(z: np.ndarray, X: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
    """Distributional regression: (mu, log sigma, log g, eta) = X @ beta_j; L-BFGS on the analytic gradient."""
    k = X.shape[1]
    n = len(z)

    def f(theta):
        b1, b2, b3, b4 = _unpack(theta, k)
        mu, ls, lg, et = X @ b1, np.clip(X @ b2, -5, 5), np.clip(X @ b3, -2, 2), np.clip(X @ b4, -3, 5)
        ll = fs_logpdf(z, mu, ls, lg, et)
        g = fs_grad(z, mu, ls, lg, et)
        grad = np.concatenate([X.T @ gi for gi in g])
        return -ll.sum() / n, -grad / n

    if start is None:
        start = np.zeros(4 * k)
        start[0] = np.median(z)
        start[k] = np.log(np.std(z) * 0.8)
        start[3 * k] = np.log(3.0)
    r = optimize.minimize(f, start, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return r.x


def fs_params(theta, X):
    k = X.shape[1]
    b1, b2, b3, b4 = _unpack(theta, k)
    return X @ b1, np.clip(X @ b2, -5, 5), np.clip(X @ b3, -2, 2), np.clip(X @ b4, -3, 5)


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def crps_q(y, Q):
    """CRPS from quantiles at QGRID49 (2 x mean pinball)."""
    return 2 * np.mean([pinball(y, Q[:, i], t) for i, t in enumerate(QGRID49)], axis=0)


def zumbach(z: np.ndarray, beta: float, kmax: int) -> np.ndarray:
    """K_t = sum_{k=1..kmax} k^-beta z_{t-k+1} / sum k^-beta (NaN if any z missing in the window)."""
    w = np.arange(1, kmax + 1, dtype=float) ** (-beta)
    w /= w.sum()
    zz = np.where(np.isfinite(z), z, 0.0)
    full = np.convolve(zz, w)[:len(z)]
    bad = np.convolve((~np.isfinite(z)).astype(float), np.ones(kmax))[:len(z)] > 0
    full[bad] = np.nan
    full[:kmax - 1] = np.nan
    return full


# ------------------------------------------------------------------ data


def class_frame(tf: str, cls: str) -> dict[str, np.ndarray]:
    df = load_panel(tf)
    rows = {k: [] for k in ("ts", "sym", "z", "y", "fpct", "dloi", "rsign")}
    zfull = {}
    for i, s in enumerate(CLASSES[cls]):
        g = df.filter(pl.col("symbol") == s).sort("ts")
        num = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()   # noqa: E731
        z = num("z")
        r = num("r")
        member = np.ones(len(z), bool) if s in T1 else g["in_t23"].to_numpy().astype(bool)
        y = np.r_[z[1:], np.nan]
        tsn = np.r_[g["ts"].to_numpy()[1:], 0]                         # target bar close
        keep = member & np.isfinite(y)
        rows["ts"].append(tsn[keep])
        rows["sym"].append(np.full(keep.sum(), i))
        rows["z"].append(z[keep])
        rows["y"].append(y[keep])
        rows["fpct"].append(num("fund_pct")[keep])
        rows["dloi"].append(num("dloi")[keep])
        rows["rsign"].append(np.sign(r)[keep])
        zfull[i] = (z, keep)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["zfull"] = zfull
    return out


def kernel_feature(d: dict, beta: float, kmax: int) -> np.ndarray:
    parts = []
    for i in sorted(d["zfull"]):
        z, keep = d["zfull"][i]
        parts.append(zumbach(z, beta, kmax)[keep])
    return np.concatenate(parts)


def folds(ts: np.ndarray):
    bounds = ORIGIN_MS + [int(ts.max()) + 1]
    for f, (o, o2) in enumerate(zip(bounds[:-1], bounds[1:])):
        yield f, ts < o - EMB, (ts >= o) & (ts < o2)


# ------------------------------------------------------------------ H-INTX-7


def h7_cell(tf: str, cls: str) -> dict:
    import statsmodels.api as sm
    d = class_frame(tf, cls)
    kmax = KMAX[tf]
    Ks = {b: kernel_feature(d, b, kmax) for b in BETAS}
    y, ts = d["y"], d["ts"]
    loss_q = {t: np.full(len(y), np.nan) for t in TAUS}
    loss_b = {t: np.full(len(y), np.nan) for t in TAUS}
    info = []
    for f, tr, te in folds(ts):
        ok = np.isfinite(Ks[BETAS[0]])
        for b in BETAS:
            ok &= np.isfinite(Ks[b])
        tr, te = tr & ok & np.isfinite(y), te & ok & np.isfinite(y)
        if te.sum() == 0 or tr.sum() < 500:
            continue
        # baseline skew-t on training z (intercept-only distributional fit)
        th0 = fs_fit(y[tr], np.ones((tr.sum(), 1)))
        p0 = fs_params(th0, np.ones((1, 1)))
        # beta by mean training pinball over tau 0.05 / 0.95
        best = None
        for b in BETAS:
            X = np.column_stack([np.ones(tr.sum()), Ks[b][tr]])
            pl_ = 0.0
            for t in (0.05, 0.95):
                m = sm.QuantReg(y[tr], X).fit(q=t, max_iter=2000)
                pl_ += pinball(y[tr], X @ m.params, t).mean()
            if best is None or pl_ < best[0]:
                best = (pl_, b)
        b = best[1]
        Xtr = np.column_stack([np.ones(tr.sum()), Ks[b][tr]])
        Xte = np.column_stack([np.ones(te.sum()), Ks[b][te]])
        coefs = {}
        for t in TAUS:
            m = sm.QuantReg(y[tr], Xtr).fit(q=t, max_iter=2000)
            loss_q[t][te] = pinball(y[te], Xte @ m.params, t)
            qb = float(fs_ppf(np.array([t]), *[np.asarray(x) for x in p0])[0])
            loss_b[t][te] = pinball(y[te], qb, t)
            coefs[str(t)] = m.params.tolist()
        info.append({"fold": f, "beta": b, "n_train": int(tr.sum()), "n_test": int(te.sum()), "qr": coefs,
                     "skewt": [float(np.asarray(x).ravel()[0]) for x in p0]})
        print(f"  h7 {tf} {cls} fold {f} beta {b}", flush=True)
    cells = {}
    for t in TAUS:
        dd = loss_b[t] - loss_q[t]                                     # > 0: kernel QR better
        c = {}
        for seg, m in C.seg_mask(ts).items():
            u, dp = C.pool_ts(ts[m], dd[m])
            if len(dp) >= 30:
                c["is" if seg == "llm_in_sample" else "ho"] = C.dm(dp)
        cells[str(t)] = c
    return {"tf": tf, "cls": cls, "folds": info, "taus": cells}


def run_h7() -> dict:
    out = {"cells": []}
    for tf in ("1h", "4h", "1d"):
        for cls in CLASSES:
            out["cells"].append(h7_cell(tf, cls))
    fc = []
    for c in out["cells"]:
        for t in ("0.05", "0.95"):
            fc.append({"tf": c["tf"], "cls": c["cls"], "tau": t, **c["taus"][t]})
    out["fc_cells"] = fc
    out.update(C.fc_verdict(fc))
    C.save_json("h7.json", out)
    return out


# ------------------------------------------------------------------ H-INTX-8


def h8_design(d: dict, mu_d: float, sd_d: float, inter: bool) -> np.ndarray:
    fp = d["fpct"] - 0.5
    dl = (d["dloi"] - mu_d) / sd_d
    rs = d["rsign"]
    cols = [np.ones(len(fp)), fp, dl, rs]
    if inter:
        cols += [fp * dl, fp * rs, dl * rs]
    return np.column_stack(cols)


def h8_cell(tf: str, cls: str) -> dict:
    d = class_frame(tf, cls)
    y, ts = d["y"], d["ts"]
    ok = np.isfinite(y) & np.isfinite(d["fpct"]) & np.isfinite(d["dloi"]) & np.isfinite(d["rsign"])
    ls = {k: np.full(len(y), np.nan) for k in ("uncond", "main", "inter")}
    cr = {k: np.full(len(y), np.nan) for k in ("uncond", "main", "inter")}
    info = []
    for f, tr, te in folds(ts):
        tr, te = tr & ok, te & ok
        if te.sum() == 0 or tr.sum() < 500:
            continue
        mu_d, sd_d = float(np.mean(d["dloi"][tr])), float(np.std(d["dloi"][tr]) or 1.0)
        X0tr, X0te = np.ones((tr.sum(), 1)), np.ones((te.sum(), 1))
        th0 = fs_fit(y[tr], X0tr)
        Xm = h8_design(d, mu_d, sd_d, False)
        Xi = h8_design(d, mu_d, sd_d, True)
        st_m = np.zeros(4 * Xm.shape[1])
        for j in range(4):
            st_m[j * Xm.shape[1]] = th0[j]
        thm = fs_fit(y[tr], Xm[tr], st_m)
        st_i = np.zeros(4 * Xi.shape[1])
        for j in range(4):
            st_i[j * Xi.shape[1]:j * Xi.shape[1] + Xm.shape[1]] = thm[j * Xm.shape[1]:(j + 1) * Xm.shape[1]]
        thi = fs_fit(y[tr], Xi[tr], st_i)
        for name, th, X in (("uncond", th0, X0te), ("main", thm, Xm[te]), ("inter", thi, Xi[te])):
            pars = fs_params(th, X)
            ls[name][te] = fs_logpdf(y[te], *pars)
            Q = np.column_stack([fs_ppf(np.full(te.sum(), p), *pars) for p in QGRID49])
            cr[name][te] = crps_q(y[te], Q)
        info.append({"fold": f, "n_train": int(tr.sum()), "n_test": int(te.sum()), "theta_inter": thi.tolist(),
                     "theta_main": thm.tolist(), "theta_uncond": th0.tolist()})
        print(f"  h8 {tf} {cls} fold {f}", flush=True)
    res = {"tf": tf, "cls": cls, "folds": info}
    for seg, m in C.seg_mask(ts).items():
        key = "is" if seg == "llm_in_sample" else "ho"
        o = {}
        for b in ("main", "uncond"):
            u, dp = C.pool_ts(ts[m], (ls["inter"] - ls[b])[m])
            o[f"ls_vs_{b}"] = C.dm(dp) if len(dp) >= 30 else None
            u, dc = C.pool_ts(ts[m], (cr[b] - cr["inter"])[m])
            o[f"crps_vs_{b}"] = C.dm(dc) if len(dc) >= 30 else None
        u, dmu = C.pool_ts(ts[m], (ls["main"] - ls["uncond"])[m])
        o["ls_main_vs_uncond"] = C.dm(dmu) if len(dmu) >= 30 else None
        if o["ls_vs_main"] and o["ls_vs_uncond"]:
            a, b_ = o["ls_vs_main"], o["ls_vs_uncond"]
            res[key] = {"mean": min(a["mean"], b_["mean"]), "p_gt": max(a["p_gt"], b_["p_gt"]),
                        "p_lt": min(a["p_lt"], b_["p_lt"]), "n": a["n"]}
        res[f"{key}_detail"] = o
    return res


def run_h8() -> dict:
    out = {"cells": [h8_cell(tf, cls) for tf in ("1h", "4h", "1d") for cls in CLASSES]}
    out.update(C.fc_verdict(out["cells"]))
    C.save_json("h8.json", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h7", "h8"])
    a = ap.parse_args(argv)
    r = run_h7() if a.cmd == "h7" else run_h8()
    print(r["verdict"])


if __name__ == "__main__":
    main()
