"""INTX H-INTX-9: compressed interaction model (hierarchical clustering at |rho| = 0.7 + pairwise interactions, ridge)
vs main effects for next-bar vol-standardised returns.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_ml run    -> data/research/intx/h9.json

Features (L panel, known at t): z_t, sum z_{t-1..t-3}, sum z_{t-4..t-23}, log RV_t, log RV_t minus its 7-day mean,
d log OI (last), d log OI 24 h, funding (ann.), funding pct, basis, d log turnover, BTC z_t (T23), DVOL change over
24 h (T1). Standardised on the training rows; clustering (average linkage on 1 - |rho|, cut at 0.3) on the training
correlation, representative = member with the highest mean |rho| to its cluster. Ridge alpha by 5-fold blocked CV in
training. Folds as intx_dist. The transformer challenger is not run (RAM budget).
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy import stats

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import L_UNIV, T1, load_panel
from ai_trader.research.intx_dist import CLASSES, folds

BARS_DAY = {"1h": 24, "4h": 6, "1d": 1}
ALPHAS = np.logspace(-2, 5, 15)


def roll_sum(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """sum_{k=a..b} x_{t-k} (NaN if any missing)."""
    out = np.zeros(len(x))
    bad = np.zeros(len(x), bool)
    for k in range(a, b + 1):
        s = np.r_[np.full(k, np.nan), x[:-k]] if k else x
        bad |= ~np.isfinite(s)
        out += np.where(np.isfinite(s), s, 0)
    out[bad] = np.nan
    return out


def features(tf: str, cls: str) -> dict:
    df = load_panel(tf)
    nb = BARS_DAY[tf]
    btc = df.filter(pl.col("symbol") == "BTCUSDT").sort("ts").select("ts", pl.col("z").alias("zb"))
    rows = []
    for s in CLASSES[cls]:
        g = df.filter(pl.col("symbol") == s).sort("ts").join(btc, on="ts", how="left")
        num = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).fill_nan(np.nan).to_numpy()   # noqa: E731
        z = num("z")
        lrv = num("logrv")
        lrv_m = pl.Series(lrv).fill_nan(None).rolling_mean(7 * nb, min_samples=max(1, 7 * nb // 2)).fill_null(np.nan).to_numpy()
        lt = num("logturn")
        F = {"z0": z, "z1_3": roll_sum(z, 1, 3), "z4_23": roll_sum(z, 4, 23),
             "lrv": lrv, "lrv_dev": lrv - lrv_m, "dloi": num("dloi"), "dloi24": num("dloi24"), "fund": num("fund_ann"),
             "fpct": num("fund_pct"), "basis": num("basis"), "dturn": np.r_[np.nan, np.diff(lt)]}
        if cls == "T23":
            F["zbtc"] = num("zb")
        else:
            dv = num("dvol")
            F["ddvol"] = np.r_[np.full(nb, np.nan), dv[nb:] - dv[:-nb]] if nb else dv
        y = np.r_[z[1:], np.nan]
        tsn = np.r_[g["ts"].to_numpy()[1:], 0]
        member = np.ones(len(z), bool) if s in T1 else g["in_t23"].to_numpy().astype(bool)
        Xs = np.column_stack(list(F.values()))
        keep = member & np.isfinite(y) & np.isfinite(Xs).all(1)
        rows.append((tsn[keep], y[keep], Xs[keep], np.full(keep.sum(), len(rows))))
    names = list(F.keys())
    ts = np.concatenate([r[0] for r in rows])
    o = np.argsort(ts, kind="stable")
    return {"ts": ts[o], "y": np.concatenate([r[1] for r in rows])[o], "X": np.vstack([r[2] for r in rows])[o],
            "names": names, "sym": np.concatenate([r[3] for r in rows])[o]}


def compress(X: np.ndarray, cut: float = 0.7) -> tuple[list[int], list[list[int]]]:
    R = np.corrcoef(X.T)
    R = np.nan_to_num(R)
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=1 - cut, criterion="distance")
    reps, clusters = [], []
    for c in np.unique(lab):
        mem = np.flatnonzero(lab == c).tolist()
        clusters.append(mem)
        if len(mem) == 1:
            reps.append(mem[0])
        else:
            sc = [np.mean([abs(R[i, j]) for j in mem if j != i]) for i in mem]
            reps.append(mem[int(np.argmax(sc))])
    return sorted(reps), clusters


def interactions(X: np.ndarray) -> np.ndarray:
    k = X.shape[1]
    cols = [X]
    for i in range(k):
        for j in range(i + 1, k):
            cols.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(cols)


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    Xc = np.column_stack([np.ones(len(X)), X])
    A = Xc.T @ Xc
    A[1:, 1:] += alpha * np.eye(X.shape[1])
    return np.linalg.solve(A, Xc.T @ y)


def ridge_cv(X: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    n = len(y)
    edges = np.linspace(0, n, k + 1).astype(int)
    best = None
    for a in ALPHAS:
        sse = 0.0
        for i in range(k):
            te = np.zeros(n, bool)
            te[edges[i]:edges[i + 1]] = True
            b = ridge_fit(X[~te], y[~te], a)
            sse += float(((y[te] - np.column_stack([np.ones(te.sum()), X[te]]) @ b) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, a)
    return float(best[1])


def vif(X: np.ndarray) -> list[float]:
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        if others.shape[1] == 0:
            out.append(1.0)
            continue
        A = np.column_stack([np.ones(len(X)), others])
        b, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
        r2 = 1 - ((X[:, j] - A @ b) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        out.append(float(1 / max(1 - r2, 1e-9)))
    return out


def cell(tf: str, cls: str) -> dict:
    d = features(tf, cls)
    y, ts, X = d["y"], d["ts"], d["X"]
    se_main = np.full(len(y), np.nan)
    se_int = np.full(len(y), np.nan)
    info = []
    for f, tr, te in folds(ts):
        if te.sum() == 0 or tr.sum() < 500:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        Xs = np.clip((X - mu) / sd, -10, 10)
        reps, clusters = compress(Xs[tr])
        Xr = Xs[:, reps]
        XI = interactions(Xr)
        a_m = ridge_cv(Xr[tr], y[tr])
        a_i = ridge_cv(XI[tr], y[tr])
        bm = ridge_fit(Xr[tr], y[tr], a_m)
        bi = ridge_fit(XI[tr], y[tr], a_i)
        pm = np.column_stack([np.ones(te.sum()), Xr[te]]) @ bm
        pi = np.column_stack([np.ones(te.sum()), XI[te]]) @ bi
        se_main[te] = (y[te] - pm) ** 2
        se_int[te] = (y[te] - pi) ** 2
        # assumption checks on the training residuals of the main-effects model
        res = y[tr] - np.column_stack([np.ones(tr.sum()), Xr[tr]]) @ bm
        sy = d["sym"][tr]                                              # serial ACF per symbol (rows are time-sorted)
        acf = []
        for k in (1, 2, 3, 4, 5):
            vals = []
            for u in np.unique(sy):
                e = res[sy == u]
                if len(e) > k + 30:
                    vals.append(np.corrcoef(e[k:], e[:-k])[0, 1])
            acf.append(float(np.mean(vals)) if vals else float("nan"))
        bp = np.column_stack([np.ones(tr.sum()), Xr[tr]])
        g, *_ = np.linalg.lstsq(bp, res ** 2, rcond=None)
        r2 = 1 - ((res ** 2 - bp @ g) ** 2).sum() / ((res ** 2 - (res ** 2).mean()) ** 2).sum()
        lm = tr.sum() * r2
        info.append({"fold": f, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "reps": [d["names"][i] for i in reps],
                     "clusters": [[d["names"][i] for i in c] for c in clusters if len(c) > 1],
                     "alpha_main": a_m, "alpha_inter": a_i, "vif_max": float(max(vif(Xr[tr]))),
                     "resid_acf_1_5": acf, "bp_lm": float(lm), "bp_p": float(stats.chi2.sf(lm, Xr.shape[1])),
                     "r2_oos_main": float(1 - se_main[te].sum() / ((y[te] - y[tr].mean()) ** 2).sum()),
                     "r2_oos_inter": float(1 - se_int[te].sum() / ((y[te] - y[tr].mean()) ** 2).sum())})
        print(f"  h9 {tf} {cls} fold {f} reps {len(reps)}", flush=True)
    res = {"tf": tf, "cls": cls, "folds": info}
    dd = se_main - se_int                                              # > 0: interactions better
    for seg, m in C.seg_mask(ts).items():
        u, dp = C.pool_ts(ts[m], dd[m])
        if len(dp) >= 30:
            res["is" if seg == "llm_in_sample" else "ho"] = C.dm(dp)
    return res


def run() -> dict:
    out = {"cells": [cell(tf, cls) for tf in ("1h", "4h", "1d") for cls in CLASSES],
           "transformer_challenger": "not run (RAM budget with live desk processes; registered as challenger only)"}
    out.update(C.fc_verdict(out["cells"]))
    C.save_json("h9.json", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    print(run()["verdict"])


if __name__ == "__main__":
    main()
