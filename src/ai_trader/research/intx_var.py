"""INTX H-INTX-1 / H-INTX-2: linear VAR vs 2-regime threshold VAR vs logistic smooth-transition VAR on system L.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_var run --tf 1h     -> data/research/intx/var/<tf>_<SYM>.npz
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_var eval            -> data/research/intx/var_eval.json

Registered design (research/hypotheses.yaml, INTX clarifications): Y = (z, log RV, [d log OI at 4h], basis, log
turnover), exogenous lagged funding (ann.) [+ d log OI at 1h]; every Y component de-meaned / scaled by its hour-of-week
mean / sd from the training window (all models share it, so the Jacobian cancels in log-score differences); multivariate
Student-t errors (nu by ML on training residuals); p by BIC on the first training window. TVAR: regime 1 iff
q_{t-1} <= c, regime-specific B and covariance, c on the training-quantile grid 0.15..0.85 by the concentrated Gaussian
likelihood. STVAR: G = logistic(gamma (s_{t-1} - c) / sd(s)), B and covariance mixed by G. Semiannual expanding origins
from 2023-01-01; the 2026-07-01 origin (fit on all rows < cutoff) forecasts the holdout. Hansen (1996) sup-LR with the
fixed-regressor bootstrap (common covariance, Gaussian) on the full IS sample, reported only.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import CUT_MS, OUT, T1, L_UNIV, load_panel

VDIR = OUT / "var"
TF_CFG = {
    "1h": {"bar_h": 1, "Y": ["z", "logrv", "basis", "logturn"], "EX": ["fund_ann", "dloi"], "pmax": 4, "nb": 168},
    "4h": {"bar_h": 4, "Y": ["z", "logrv", "dloi", "basis", "logturn"], "EX": ["fund_ann"], "pmax": 3, "nb": 42},
}
QVARS = {"fpct": "fund_pct", "lrv": "logrv", "dloi": "dloi"}
ORIGINS = [datetime(y, m, 1, tzinfo=UTC) for y in (2023, 2024, 2025, 2026) for m in (1, 7)]
ORIGIN_MS = [int(o.timestamp() * 1000) for o in ORIGINS]
MIN_TRAIN = 4000
QGRID = np.round(np.arange(0.15, 0.851, 0.05), 2)
GAMMAS = (1.0, 2.5, 5.0, 10.0, 25.0)
H = 3_600_000


# ------------------------------------------------------------------ pure pieces (tested)


def how_bucket(ts_close: np.ndarray, bar_h: int) -> np.ndarray:
    start = ts_close - bar_h * H
    day = (start // 86_400_000 + 3) % 7                        # 1970-01-01 was a Thursday -> Monday = 0
    hour = (start % 86_400_000) // H
    return ((day * 24 + hour) // bar_h).astype(int)


def how_scale(Y: np.ndarray, hb: np.ndarray, train: np.ndarray, nb: int, kappa: float = 20.0) -> np.ndarray:
    """(Y - m_h) / s_h with per-bucket mean / sd from training rows, shrunk toward the pooled values (kappa obs)."""
    out = np.full_like(Y, np.nan)
    for j in range(Y.shape[1]):
        y = Y[:, j]
        ok = train & np.isfinite(y)
        mu, sd = y[ok].mean(), y[ok].std()
        n = np.bincount(hb[ok], minlength=nb).astype(float)
        s1 = np.bincount(hb[ok], weights=y[ok], minlength=nb)
        s2 = np.bincount(hb[ok], weights=y[ok] ** 2, minlength=nb)
        m = (s1 + kappa * mu) / (n + kappa)
        v = (s2 + kappa * (sd ** 2 + mu ** 2)) / (n + kappa) - m ** 2
        s = np.sqrt(np.maximum(v, 1e-12))
        out[:, j] = (y - m[hb]) / s[hb]
    return out


def design(Ys: np.ndarray, EX: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows t >= p with finite Y_t, Y_{t-1..t-p}, EX_{t-1}: returns (rows, X, Yt); X = [1, Y_{t-1}, .., Y_{t-p}, EX_{t-1}]."""
    T = len(Ys)
    rows = np.arange(p, T)
    X = np.hstack([np.ones((len(rows), 1))] + [Ys[rows - k] for k in range(1, p + 1)] + [EX[rows - 1]])
    Yt = Ys[rows]
    ok = np.isfinite(X).all(1) & np.isfinite(Yt).all(1)
    return rows[ok], X[ok], Yt[ok]


def ols(X: np.ndarray, Y: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    A = X.T @ X
    A[np.diag_indices_from(A)] += ridge * np.trace(A) / A.shape[0]
    return np.linalg.solve(A, X.T @ Y)


def fit_var(X: np.ndarray, Y: np.ndarray) -> dict:
    B = ols(X, Y)
    E = Y - X @ B
    S = E.T @ E / len(E)
    return {"kind": "var", "B": B, "S": S, "nu": C.fit_nu(E, S)}


def _chunk_sums(X: np.ndarray, Y: np.ndarray, cuts: np.ndarray):
    """Prefix X'X, X'Y, Y'Y at row counts `cuts` (rows already sorted)."""
    k, n = X.shape[1], Y.shape[1]
    XX, XY, YY = np.zeros((len(cuts), k, k)), np.zeros((len(cuts), k, n)), np.zeros((len(cuts), n, n))
    a = 0
    accXX, accXY, accYY = np.zeros((k, k)), np.zeros((k, n)), np.zeros((n, n))
    for i, b in enumerate(cuts):
        if b > a:
            accXX = accXX + X[a:b].T @ X[a:b]
            accXY = accXY + X[a:b].T @ Y[a:b]
            accYY = accYY + Y[a:b].T @ Y[a:b]
            a = b
        XX[i], XY[i], YY[i] = accXX, accXY, accYY
    return XX, XY, YY


def threshold_grid(q: np.ndarray, min_share: float = 0.10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted order, unique candidate thresholds c (training quantiles 0.15..0.85) and their split counts (q <= c)."""
    order = np.argsort(q, kind="stable")
    qs = q[order]
    cs = np.unique(np.quantile(q, QGRID))
    cuts = np.searchsorted(qs, cs, side="right")
    n = len(q)
    keep = (cuts >= min_share * n) & (cuts <= (1 - min_share) * n)
    return order, cs[keep], cuts[keep]


def _ssr(XX, XY, YY, ridge: float = 1e-8):
    k = XX.shape[-1]
    A = XX + ridge * np.trace(XX, axis1=-2, axis2=-1)[..., None, None] / k * np.eye(k)
    B = np.linalg.solve(A, XY)
    return YY - np.swapaxes(XY, -1, -2) @ B, B


def fit_tvar(X: np.ndarray, Y: np.ndarray, q: np.ndarray) -> dict | None:
    order, cs, cuts = threshold_grid(q)
    if len(cs) == 0:
        return None
    Xs, Ys = X[order], Y[order]
    XX, XY, YY = _chunk_sums(Xs, Ys, np.r_[cuts, len(q)])
    tot = (XX[-1], XY[-1], YY[-1])
    R1, _ = _ssr(XX[:-1], XY[:-1], YY[:-1])
    R2, _ = _ssr(tot[0] - XX[:-1], tot[1] - XY[:-1], tot[2] - YY[:-1])
    n1 = cuts.astype(float)
    n2 = len(q) - n1
    ll = -0.5 * (n1 * np.linalg.slogdet(R1 / n1[:, None, None])[1] + n2 * np.linalg.slogdet(R2 / n2[:, None, None])[1])
    i = int(np.argmax(ll))
    c = float(cs[i])
    r1 = q <= c
    B1, B2 = ols(X[r1], Y[r1]), ols(X[~r1], Y[~r1])
    E = np.where(r1[:, None], Y - X @ B1, Y - X @ B2)
    S1, S2 = E[r1].T @ E[r1] / r1.sum(), E[~r1].T @ E[~r1] / (~r1).sum()
    St = np.where(r1[:, None, None], S1, S2)
    return {"kind": "tvar", "c": c, "B1": B1, "B2": B2, "S1": S1, "S2": S2, "nu": C.fit_nu(E, St),
            "share1": float(r1.mean())}


def logistic_G(s: np.ndarray, gamma: float, c: float, sd: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(gamma * (s - c) / sd, -50, 50)))


def _stvar_fit_at(X, Y, G):
    X2 = np.hstack([X * (1 - G)[:, None], X * G[:, None]])
    B = ols(X2, Y)
    E = Y - X2 @ B
    w1, w2 = (1 - G), G
    S1 = (E * w1[:, None]).T @ E / max(w1.sum(), 1e-9)
    S2 = (E * w2[:, None]).T @ E / max(w2.sum(), 1e-9)
    St = w1[:, None, None] * S1 + w2[:, None, None] * S2
    sign, ld = np.linalg.slogdet(St)
    delta = np.einsum("ti,ti->t", E, np.linalg.solve(St, E[..., None])[..., 0])
    return B, E, S1, S2, St, float(-0.5 * (ld + delta).sum())


def fit_stvar(X: np.ndarray, Y: np.ndarray, s: np.ndarray) -> dict:
    sd = float(np.std(s)) or 1.0
    cs = np.unique(np.quantile(s, QGRID))
    best = None
    for g in GAMMAS:
        for c in cs:
            G = logistic_G(s, g, float(c), sd)
            if min(G.mean(), 1 - G.mean()) < 0.05:
                continue
            B, E, S1, S2, St, ll = _stvar_fit_at(X, Y, G)
            if best is None or ll > best[0]:
                best = (ll, g, float(c), B, E, S1, S2, St)
    ll, g, c, B, E, S1, S2, St = best
    return {"kind": "stvar", "gamma": g, "c": c, "sd": sd, "B": B, "S1": S1, "S2": S2, "nu": C.fit_nu(E, St)}


def predict_ll(m: dict, X: np.ndarray, Y: np.ndarray, q: np.ndarray | None = None) -> np.ndarray:
    if m["kind"] == "var":
        return C.mvt_logpdf(Y - X @ m["B"], m["S"], m["nu"])
    if m["kind"] == "tvar":
        r1 = q <= m["c"]
        E = np.where(r1[:, None], Y - X @ m["B1"], Y - X @ m["B2"])
        St = np.where(r1[:, None, None], m["S1"], m["S2"])
        return C.mvt_logpdf(E, St, m["nu"])
    G = logistic_G(q, m["gamma"], m["c"], m["sd"])
    X2 = np.hstack([X * (1 - G)[:, None], X * G[:, None]])
    E = Y - X2 @ m["B"]
    St = (1 - G)[:, None, None] * m["S1"] + G[:, None, None] * m["S2"]
    return C.mvt_logpdf(E, St, m["nu"])


def choose_p(Ys: np.ndarray, EX: np.ndarray, train: np.ndarray, pmax: int) -> int:
    rows_max, _, _ = design(Ys, EX, pmax)
    rows_max = rows_max[train[rows_max]]
    best, bp = np.inf, 1
    for p in range(1, pmax + 1):
        rows, X, Y = design(Ys, EX, p)
        sel = np.isin(rows, rows_max)
        X, Y = X[sel], Y[sel]
        B = ols(X, Y)
        E = Y - X @ B
        T = len(E)
        bic = T * np.linalg.slogdet(E.T @ E / T)[1] + B.size * np.log(T)
        if bic < best:
            best, bp = bic, p
    return bp


def sup_lr_boot(X: np.ndarray, Y: np.ndarray, q: np.ndarray, reps: int = 199, seed: int = 0) -> dict:
    """Hansen (1996) sup-LR for a 2-regime threshold (common covariance), fixed-regressor bootstrap."""
    order, cs, cuts = threshold_grid(q)
    Xs, Ys = X[order], Y[order]
    T = len(q)
    XXc, _, _ = _chunk_sums(Xs, Ys, np.r_[cuts, T])
    XXt = XXc[-1]
    XX1 = XXc[:-1]
    XX2 = XXt - XX1

    def lr(Yb):
        _, XY, YY = _chunk_sums(Xs, Yb, np.r_[cuts, T])
        R0, _ = _ssr(XXt, XY[-1], YY[-1])
        R1, _ = _ssr(XX1, XY[:-1], YY[:-1])
        R2, _ = _ssr(XX2, XY[-1] - XY[:-1], YY[-1] - YY[:-1])
        ld0 = np.linalg.slogdet(R0 / T)[1]
        ld = np.linalg.slogdet((R1 + R2) / T)[1]
        return float(np.max(T * (ld0 - ld)))

    obs = lr(Ys)
    B = ols(Xs, Ys)
    E = Ys - Xs @ B
    rng = np.random.default_rng(seed)
    boot = np.array([lr(E * rng.standard_normal(T)[:, None]) for _ in range(reps)])
    return {"lr": obs, "p": float((1 + (boot >= obs).sum()) / (reps + 1)), "reps": reps}


# ------------------------------------------------------------------ driver


def symbol_arrays(df: pl.DataFrame, cfg: dict, sym: str) -> dict:
    g = df.filter(pl.col("symbol") == sym).sort("ts")
    ts = g["ts"].to_numpy()
    num = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()   # noqa: E731
    Y = np.column_stack([num(c) for c in cfg["Y"]])
    EX = np.column_stack([num(c) for c in cfg["EX"]])
    Q = {k: num(v) for k, v in QVARS.items()}
    member = np.ones(len(ts), bool) if sym in T1 else g["in_t23"].to_numpy().astype(bool)
    return {"ts": ts, "Y": Y, "EX": EX, "Q": Q, "member": member, "hb": how_bucket(ts, cfg["bar_h"])}


def run_symbol(df: pl.DataFrame, tf: str, sym: str, boot_reps: int = 199) -> dict | None:
    cfg = TF_CFG[tf]
    a = symbol_arrays(df, cfg, sym)
    ts, Y, EX = a["ts"], a["Y"], a["EX"]
    valid = np.isfinite(Y).all(1)
    origins = []
    for o in ORIGIN_MS:
        if (valid & (ts < o)).sum() >= MIN_TRAIN:
            origins.append(o)
    if not origins:
        return None
    first = origins[0]
    # lag order on the first training window
    tr0 = ts < first
    Ys0 = how_scale(Y, a["hb"], tr0, cfg["nb"])
    EXs0 = (EX - np.nanmean(EX[tr0], 0)) / np.nanstd(EX[tr0], 0)
    p = choose_p(Ys0, EXs0, tr0, cfg["pmax"])
    names = ["var"] + [f"tvar_{k}" for k in QVARS] + [f"stvar_{k}" for k in QVARS]
    LL = {k: np.full(len(ts), np.nan) for k in names}
    fold = np.full(len(ts), -1)
    params = []
    bounds = origins + [ts[-1] + 1]
    for f, (o, o2) in enumerate(zip(bounds[:-1], bounds[1:])):
        tr = ts < o
        Ys = how_scale(Y, a["hb"], tr, cfg["nb"])
        mu, sd = np.nanmean(EX[tr], 0), np.nanstd(EX[tr], 0)
        EXs = (EX - mu) / np.where(sd > 0, sd, 1.0)
        rows, X, Yt = design(Ys, EXs, p)
        trr = ts[rows] < o
        te = (ts[rows] >= o) & (ts[rows] < o2)
        if te.sum() == 0:
            continue
        qlag = {k: v[rows - 1] for k, v in a["Q"].items()}
        okq = np.all([np.isfinite(v) for v in qlag.values()], axis=0)
        trr &= okq
        te &= okq
        mv = fit_var(X[trr], Yt[trr])
        LL["var"][rows[te]] = predict_ll(mv, X[te], Yt[te])
        pr = {"fold": f, "origin": o, "n_train": int(trr.sum()), "n_test": int(te.sum()), "var_nu": mv["nu"]}
        for k in QVARS:
            mt = fit_tvar(X[trr], Yt[trr], qlag[k][trr])
            if mt is not None:
                LL[f"tvar_{k}"][rows[te]] = predict_ll(mt, X[te], Yt[te], qlag[k][te])
                pr[f"tvar_{k}"] = {"c": mt["c"], "share1": mt["share1"], "nu": mt["nu"]}
            ms = fit_stvar(X[trr], Yt[trr], qlag[k][trr])
            LL[f"stvar_{k}"][rows[te]] = predict_ll(ms, X[te], Yt[te], qlag[k][te])
            pr[f"stvar_{k}"] = {"gamma": ms["gamma"], "c": ms["c"], "nu": ms["nu"]}
        fold[rows[te]] = f
        params.append(pr)
        print(f"  {tf} {sym} fold {f} n_tr {pr['n_train']} n_te {pr['n_test']}", flush=True)
    # Hansen sup-LR on the full IS sample
    boot = {}
    if boot_reps:
        tr = ts < CUT_MS
        Ys = how_scale(Y, a["hb"], tr, cfg["nb"])
        mu, sd = np.nanmean(EX[tr], 0), np.nanstd(EX[tr], 0)
        EXs = (EX - mu) / np.where(sd > 0, sd, 1.0)
        rows, X, Yt = design(Ys, EXs, p)
        trr = ts[rows] < CUT_MS
        for k, v in a["Q"].items():
            qq = v[rows - 1]
            m = trr & np.isfinite(qq)
            boot[k] = sup_lr_boot(X[m], Yt[m], qq[m], reps=boot_reps)
    VDIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(VDIR / f"{tf}_{sym}.npz", ts=ts, member=a["member"], fold=fold, **{f"ll_{k}": v for k, v in LL.items()})
    C.save_json(f"var/{tf}_{sym}.json", {"p": p, "origins": origins, "params": params, "suplr": boot})
    return {"p": p, "folds": len(params)}


def run(tf: str, symbols: list[str] | None = None, boot_reps: int = 199) -> None:
    df = load_panel(tf)
    for s in symbols or list(L_UNIV):
        if (VDIR / f"{tf}_{s}.npz").exists():
            print("skip", tf, s, flush=True)
            continue
        print(tf, s, run_symbol(df, tf, s, boot_reps), flush=True)


# ------------------------------------------------------------------ evaluation


def _load(tf: str) -> dict[str, dict]:
    out = {}
    for s in L_UNIV:
        p = VDIR / f"{tf}_{s}.npz"
        if p.exists():
            z = np.load(p)
            out[s] = {k: z[k] for k in z.files}
    return out


def cell(data: dict[str, dict], syms: list[str], a: str, b: str) -> dict:
    """DM of ll_a - ll_b pooled per timestamp over syms (member rows only), IS / HO."""
    ts_all, d_all = [], []
    for s in syms:
        if s not in data:
            continue
        z = data[s]
        d = z[f"ll_{a}"] - z[f"ll_{b}"]
        ok = np.isfinite(d) & z["member"]
        ts_all.append(z["ts"][ok])
        d_all.append(d[ok])
    if not ts_all:
        return {}
    u, d = C.pool_ts(np.concatenate(ts_all), np.concatenate(d_all))
    out = {}
    for seg, m in C.seg_mask(u).items():
        if m.sum() >= 30:
            out["is" if seg == "llm_in_sample" else "ho"] = C.dm(d[m])
    out["n_sym"] = int(sum(1 for s in syms if s in data))
    return out


def evaluate() -> dict:
    classes = {"T1": list(T1), "T23": [s for s in L_UNIV if s not in T1]}
    data = {tf: _load(tf) for tf in TF_CFG}
    res: dict = {"h1": {"cells": []}, "h2": {"cells": []}}
    for k in QVARS:
        for tf in TF_CFG:
            for cl, syms in classes.items():
                c = cell(data[tf], syms, f"tvar_{k}", "var")
                c.update({"qvar": k, "tf": tf, "cls": cl})
                res["h1"]["cells"].append(c)
    res["h1"].update(C.fc_verdict(res["h1"]["cells"]))
    # best transition variable: largest pooled IS mean gain over the 4 TF x class cells
    gains = {k: float(np.mean([c["is"]["mean"] for c in res["h1"]["cells"] if c["qvar"] == k and c.get("is")]))
             for k in QVARS}
    best = max(gains, key=gains.get)
    res["h2"]["best_qvar"], res["h2"]["is_gains"] = best, gains
    for tf in TF_CFG:
        for cl, syms in classes.items():
            c = cell(data[tf], syms, f"stvar_{best}", f"tvar_{best}")
            c.update({"tf": tf, "cls": cl})
            res["h2"]["cells"].append(c)
            # descriptive: STVAR vs VAR
            d = cell(data[tf], syms, f"stvar_{best}", "var")
            res["h2"].setdefault("stvar_vs_var", []).append({"tf": tf, "cls": cl, **d})
    res["h2"].update(C.fc_verdict(res["h2"]["cells"]))
    # sup-LR summaries
    sl = {}
    for tf in TF_CFG:
        for s in L_UNIV:
            p = OUT / "var" / f"{tf}_{s}.json"
            if p.exists():
                j = C.load_json(f"var/{tf}_{s}.json")
                for k, v in j.get("suplr", {}).items():
                    sl.setdefault(f"{tf}_{k}", []).append({"sym": s, "lr": v["lr"], "p": v["p"], "p_lag": j["p"]})
    res["suplr"] = {k: {"n": len(v), "n_p05": sum(1 for x in v if x["p"] < 0.05), "rows": v} for k, v in sl.items()}
    C.save_json("var_eval.json", res)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--tf", default="1h")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--boot", type=int, default=199)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.tf, a.symbols, a.boot)
    else:
        r = evaluate()
        print(r["h1"]["verdict"], r["h2"]["verdict"], r["h2"]["best_qvar"])


if __name__ == "__main__":
    main()
