"""TRX stage-1 models: OLS as attention (Goulet Coulombe 2025, arXiv:2504.09663), its sharpened Attention Regression, kNN analogs,
the linear probability model and the L2 logit, fitted in a purged quarterly walk-forward (block TRX, registered 2bddfde).

OLS as attention: with X the (n x p) training design (intercept included), the OLS forecast at a query x_q is
    y_hat_q = x_q' (X'X)^-1 X'y = sum_t w_qt y_t,   w_qt = x_q' (X'X)^-1 x_t,
i.e. an attention head with W_Q = W_K = (X'X)^-1/2 (the paper's U Lambda^-1/2), value = y, and NO softmax: the weights are
signed and sum to x_q'(X'X)^-1 X'1 (= 1 when an intercept is in X). The paper's nonlinear Attention Regression replaces the
identity by a softmax over x_q' Omega x_t (learned Omega, ridge-initialised heads). The registered TRX variant (H-TRX-3b) keeps
Omega = tau (X'X)^-1 scaled by the query's similarity sd, restricted to the top-m most similar training rows:
    w_qt = softmax_{t in top-m(q)} ( tau s_qt / sd_t(s_q.) ),   s_qt = x_q'(X'X)^-1 x_t,
with tau and m chosen per walk-forward fold by an inner purged hold-out. Predictions are convex combinations of past outcomes,
so the weights say which historical periods the forecast leans on.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from ai_trader.research import trx_data as D
from ai_trader.research import trx_features as F

TAUS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
MS = (25, 100, 400, 1600, 0)            # 0 = all training rows
KS = (25, 100, 400, 1600)
CHUNK = 32
VAL_MAX = 4000
SEED = 20261220
P_CLIP = (0.01, 0.99)


# ------------------------------------------------------------------ design


def standardise(Xtr: np.ndarray, *Xs: np.ndarray) -> tuple[np.ndarray, ...]:
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    f = lambda X: np.clip((X - mu) / sd, -5, 5)
    return (f(Xtr), *[f(X) for X in Xs])


def add1(X: np.ndarray) -> np.ndarray:
    return np.c_[np.ones(len(X)), X]


def gram_inv(X1: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(X1.T @ X1)


# ------------------------------------------------------------------ OLS / attention


def ols_beta(X1: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X1, y, rcond=None)[0]


def attention_weights(Xq1: np.ndarray, X1: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    """w (q x n): w_qt = x_q'(X'X)^-1 x_t."""
    A = gram_inv(X1) if A is None else A
    return (Xq1 @ A) @ X1.T


def attention_predict(Xq1: np.ndarray, X1: np.ndarray, Y: np.ndarray, A: np.ndarray | None = None) -> np.ndarray:
    A = gram_inv(X1) if A is None else A
    QA = Xq1 @ A
    out = np.empty((len(Xq1), Y.shape[1]))
    for i in range(0, len(Xq1), CHUNK):
        out[i:i + CHUNK] = (QA[i:i + CHUNK] @ X1.T) @ Y
    return out


def ar_grid(Xq1: np.ndarray, X1: np.ndarray, Y: np.ndarray, A: np.ndarray, taus=TAUS, ms=MS) -> dict[tuple[float, int], np.ndarray]:
    """Sharpened attention regression predictions for every (tau, m): {(tau, m): (q x targets)}."""
    n = len(X1)
    pos = [m for m in ms if m]
    mtop = min(max(pos), n) if pos else 1
    ms_ok = [m for m in ms if m == 0 or m <= n]
    out = {(t, m): np.empty((len(Xq1), Y.shape[1])) for t in taus for m in ms_ok}
    QA = Xq1 @ A
    for i in range(0, len(Xq1), CHUNK):
        S = QA[i:i + CHUNK] @ X1.T
        sd = S.std(axis=1, keepdims=True)
        sd = np.where(sd > 1e-15, sd, 1.0)
        Z = S / sd
        if not pos:
            idx = np.zeros((len(Z), 1), dtype=np.int64)
        elif mtop < n:
            idx = np.argpartition(-Z, mtop - 1, axis=1)[:, :mtop]
        else:
            idx = np.tile(np.arange(n), (len(Z), 1))
        zt = np.take_along_axis(Z, idx, axis=1)
        o = np.argsort(-zt, axis=1)
        idx = np.take_along_axis(idx, o, axis=1)
        zt = np.take_along_axis(zt, o, axis=1)
        Yt = Y[idx]                                        # (c x mtop x targets)
        for t in taus:
            for m in ms_ok:
                if m == 0:
                    e = np.exp(t * (Z - Z.max(axis=1, keepdims=True)))
                    w = e / e.sum(axis=1, keepdims=True)
                    out[(t, m)][i:i + CHUNK] = w @ Y
                else:
                    z = t * zt[:, :m]
                    e = np.exp(z - z[:, :1])
                    w = e / e.sum(axis=1, keepdims=True)
                    out[(t, m)][i:i + CHUNK] = np.einsum("cm,cmk->ck", w, Yt[:, :m])
    return out


def ar_weights(xq1: np.ndarray, X1: np.ndarray, A: np.ndarray, tau: float, m: int) -> np.ndarray:
    """AR weights of one query over all training rows (zeros outside the top-m)."""
    s = (xq1 @ A) @ X1.T
    sd = s.std() if s.std() > 1e-15 else 1.0
    z = tau * s / sd
    w = np.zeros(len(s))
    keep = np.argsort(-z)[:m] if m and m < len(s) else np.arange(len(s))
    e = np.exp(z[keep] - z[keep].max())
    w[keep] = e / e.sum()
    return w


# ------------------------------------------------------------------ kNN


def knn_grid(Xq: np.ndarray, X: np.ndarray, Y: np.ndarray, ks=KS) -> dict[int, np.ndarray]:
    n = len(X)
    ks_ok = [k for k in ks if k <= n]
    kt = max(ks_ok)
    out = {k: np.empty((len(Xq), Y.shape[1])) for k in ks_ok}
    x2 = (X ** 2).sum(axis=1)
    for i in range(0, len(Xq), CHUNK):
        q = Xq[i:i + CHUNK]
        D2 = (q ** 2).sum(axis=1)[:, None] + x2[None, :] - 2 * q @ X.T
        idx = np.argpartition(D2, kt - 1, axis=1)[:, :kt] if kt < n else np.tile(np.arange(n), (len(q), 1))
        d = np.take_along_axis(D2, idx, axis=1)
        o = np.argsort(d, axis=1)
        idx = np.take_along_axis(idx, o, axis=1)
        Yt = Y[idx]
        for k in ks_ok:
            out[k][i:i + CHUNK] = Yt[:, :k].mean(axis=1)
    return out


# ------------------------------------------------------------------ logit


def logit_fit_predict(Xtr: np.ndarray, g: np.ndarray, Xq: np.ndarray) -> np.ndarray:
    if len(np.unique(g)) < 2:
        return np.full(len(Xq), float(g.mean()))
    m = LogisticRegression(C=1.0, max_iter=500)
    m.fit(Xtr, g)
    return m.predict_proba(Xq)[:, 1]


# ------------------------------------------------------------------ inner CV


def inner_select(Xs: np.ndarray, Y: np.ndarray, cts: np.ndarray, lab_end: np.ndarray, purge_ms: int, rng) -> dict:
    """Validation = training origins in the last 25 % of the training span; keys = rows whose labels end > purge_ms
    before the validation start. Returns the chosen (tau, m) and k per target (0 = y by MSE, 1 = GOOD by Brier)."""
    t0, t1 = cts.min(), cts.max()
    vs = t0 + 0.75 * (t1 - t0)
    val = np.flatnonzero(cts >= vs)
    keys = np.flatnonzero(lab_end + purge_ms < vs)
    if len(val) < 100 or len(keys) < 200:
        return {"ar": [(4.0, 400), (4.0, 400)], "knn": [400, 400], "n_val": len(val), "n_keys": len(keys), "fallback": True}
    if len(val) > VAL_MAX:
        val = np.sort(rng.choice(val, VAL_MAX, replace=False))
    Xk, Xv = Xs[keys], Xs[val]
    Xk1, Xv1 = add1(Xk), add1(Xv)
    A = gram_inv(Xk1)
    g = ar_grid(Xv1, Xk1, Y[keys], A)
    kn = knn_grid(Xv, Xk, Y[keys])
    Yv = Y[val]
    ar_best, kn_best = [], []
    for j in range(Y.shape[1]):
        loss = {c: float(np.mean((p[:, j] - Yv[:, j]) ** 2)) for c, p in g.items()}
        ar_best.append(min(loss, key=loss.get))
        lk = {k: float(np.mean((p[:, j] - Yv[:, j]) ** 2)) for k, p in kn.items()}
        kn_best.append(min(lk, key=lk.get))
    return {"ar": ar_best, "knn": kn_best, "n_val": len(val), "n_keys": len(keys), "fallback": False}


# ------------------------------------------------------------------ walk-forward


def quarter_starts(lo_ms: int, hi_ms: int) -> list[int]:
    from datetime import UTC, datetime

    d = datetime.fromtimestamp(lo_ms / 1000, UTC)
    y, q = d.year, (d.month - 1) // 3
    out = []
    while True:
        t = int(datetime(y, 3 * q + 1, 1, tzinfo=UTC).timestamp() * 1000)
        if t > hi_ms:
            break
        if t >= lo_ms:
            out.append(t)
        q += 1
        if q == 4:
            y, q = y + 1, 0
    return out


def walk_forward(df: pl.DataFrame, tf: str, feats: list[str], models: tuple[str, ...] = ("logit", "ols", "knn", "ar"),
                 min_train_days: int = 365, log=print, extra: tuple[str, ...] = ()) -> tuple[pl.DataFrame, list[dict]]:
    """Purged expanding walk-forward over calendar quarters. Returns per-origin forecasts and fold diagnostics."""
    K = F.K_OF[tf]
    purge = K * D.TF_MS[tf]
    df = df.sort("cts", "sym", maintain_order=True)
    X = df.select(feats).to_numpy().astype(float)
    y, g = df["y"].to_numpy(), df["good"].to_numpy()
    cts, le = df["cts"].to_numpy(), df["label_end"].to_numpy()
    lab = np.isfinite(y)
    first = int(cts.min())
    folds = [q for q in quarter_starts(first + min_train_days * D.DAY, int(cts.max()))]
    folds = folds + [None]
    rng = np.random.default_rng(SEED)
    cols = {k: np.full(len(df), np.nan) for k in ("base", "p_logit", "p_lpm", "p_knn", "p_ar", "y_ols", "y_knn", "y_ar", "fold")}
    diags = []
    for fi in range(len(folds) - 1):
        fs, fe = folds[fi], folds[fi + 1]
        test = np.flatnonzero((cts >= fs) & ((cts < fe) if fe is not None else True))
        tr = np.flatnonzero(lab & (le >= 0) & (le + purge < fs))
        if len(test) == 0 or len(tr) < 500:
            continue
        Xtr, Xte = standardise(X[tr], X[test])
        Y = np.c_[y[tr], g[tr]]
        X1, Xq1 = add1(Xtr), add1(Xte)
        A = gram_inv(X1)
        beta = ols_beta(X1, Y)
        ols = Xq1 @ beta
        dg = {"fold_start": fs, "n_train": len(tr), "n_test": len(test), "base": float(g[tr].mean())}
        if "ar" in models or "ols" in models:
            att = attention_predict(Xq1, X1, Y, A)
            dg["att_ols_maxdiff"] = float(np.max(np.abs(att - ols)))
        cols["base"][test] = g[tr].mean()
        cols["fold"][test] = fi
        if "ols" in models:
            cols["y_ols"][test] = ols[:, 0]
            cols["p_lpm"][test] = np.clip(ols[:, 1], *P_CLIP)
        if "logit" in models:
            cols["p_logit"][test] = logit_fit_predict(Xtr, g[tr], Xte)
        if "ar" in models or "knn" in models:
            sel = inner_select(Xtr, Y, cts[tr], le[tr], purge, rng)
            dg.update({"ar_y": sel["ar"][0], "ar_g": sel["ar"][1], "knn_y": sel["knn"][0], "knn_g": sel["knn"][1],
                       "n_val": sel["n_val"], "inner_fallback": sel["fallback"]})
            if "ar" in models:
                need = sorted(set(sel["ar"]))
                taus = tuple(sorted({t for t, _ in need}))
                ms_ = tuple(sorted({m for _, m in need}))
                pr = ar_grid(Xq1, X1, Y, A, taus, ms_)
                cols["y_ar"][test] = pr[sel["ar"][0]][:, 0]
                cols["p_ar"][test] = np.clip(pr[sel["ar"][1]][:, 1], *P_CLIP)
            if "knn" in models:
                kn = knn_grid(Xte, Xtr, Y, tuple(sorted(set(sel["knn"]))))
                cols["y_knn"][test] = kn[sel["knn"][0]][:, 0]
                cols["p_knn"][test] = np.clip(kn[sel["knn"][1]][:, 1], *P_CLIP)
        diags.append(dg)
        log(f"fold {fi} n_tr {len(tr)} n_te {len(test)} {dg.get('ar_y')} {dg.get('ar_g')} {dg.get('knn_y')} {dg.get('knn_g')} "
            f"att {dg.get('att_ols_maxdiff')}")
    out = df.select("sym", "ts", "cts", "label_end", "seg", "y", "good", *extra).with_columns([pl.Series(k, v) for k, v in cols.items()])
    return out, diags
