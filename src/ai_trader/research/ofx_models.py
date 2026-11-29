"""OFX models for 5+-class targets: ordinal next-window return class, nominal next flow state, plus ln RV / jump (H-OFX-2..8).

    uv run python -m ai_trader.research.ofx_models all     # -> data/research/ofx/models/*.json

Linear first: cumulative (ordered) logit with proportional odds, partial proportional odds (Brant-flagged variables get
threshold-specific slopes), multinomial logit, nested logit (direction nests); challengers LightGBM multiclass and a
softmax MLP; baselines climatology, persistence, Markov transitions, volatility-only. Validation: expanding walk-forward by
date on FIT (llm_in_sample), FIT -> HOLD once (clean_holdout). Tests: DM with Newey-West HAC on the per-window loss
differential averaged across symbols per window start, HLN correction, one-sided; MDE = 2.486 x SE.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

from ai_trader.research.ofx_data import DAY_MS, OUT, SEED
from ai_trader.research.ofx_windows import H_MS, load_windows, state_proba, two_sided

MOD = OUT / "models"
CUTS = (-1.5, -0.5, 0.5, 1.5)
K5 = 5
NW_LAG = {"5m": 12, "1h": 6}
L_TRAIL = {"5m": 12, "1h": 4}
EPS = 1e-6


def _log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    MOD.mkdir(parents=True, exist_ok=True)
    with (MOD / "log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# panel
# ----------------------------------------------------------------------------------------------------------------------

def k_types() -> int:
    return int(json.loads((OUT / "types" / "select.json").read_text(encoding="utf-8"))["k"])


def drop_type() -> int:
    """The type with the largest FIT notional share (dropped from the s_j block)."""
    st = json.loads((OUT / "types" / "stability.json").read_text(encoding="utf-8"))
    return int(np.argmax(st["notional_share_fit"]))


VOL_F = ["v_rv", "v_rvL", "v_absz", "hs", "hc"]


def panel(h: str, k: int | None = None) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    k = k or k_types()
    w = load_windows(h)
    sc = 12.0 if h == "5m" else 1.0
    L = L_TRAIL[h]
    g = ["symbol", "date"]
    hrs = ((pl.col("t0") + H_MS[h]) % DAY_MS) / 3_600_000
    w = w.with_columns(
        (pl.col("sigma_1h") / np.sqrt(sc)).alias("sig"), (pl.col("buy_not") + pl.col("sell_not")).alias("tot"),
        (2 * np.pi * hrs / 24).sin().alias("hs"), (2 * np.pi * hrs / 24).cos().alias("hc"),
    ).with_columns(
        (pl.col("r") / pl.col("sig")).alias("z"),
        (((pl.col("rv") + 0.01 * pl.col("sig") ** 2) / pl.col("sig") ** 2).log()).alias("v_rv"),
        ((((pl.col("rv").rolling_sum(L, min_samples=1).over(g)) + 0.01 * L * pl.col("sig") ** 2) / (L * pl.col("sig") ** 2)).log()).alias("v_rvL"),
        ((pl.col("tot") + 1).log()).alias("lntot"),
        ((pl.col("buy_not") - pl.col("sell_not")) / pl.col("tot")).alias("imb"),
        (pl.col("maxabs1m") > 4 * pl.col("sigma_1h") / np.sqrt(60)).cast(pl.Int8).alias("jump"),
    ).with_columns(
        pl.col("z").abs().alias("v_absz"),
        (pl.col("lntot") - pl.col("lntot").shift(1).rolling_mean(12, min_samples=1).over(g)).fill_null(0.0).alias("act"),
    )
    drop = drop_type()
    comp_s = [f"sh{t}" for t in range(k) if t != drop]
    comp_a = [f"as{t}" for t in range(k)]
    w = w.with_columns([((pl.col(f"b{t}") + pl.col(f"s{t}")) / pl.col("tot")).alias(f"sh{t}") for t in range(k)]
                       + [((pl.col(f"b{t}") - pl.col(f"s{t}")) / pl.col("tot")).alias(f"as{t}") for t in range(k)])
    w = w.with_columns(
        pl.col("z").shift(-1).over(g).alias("z_next"), pl.col("v_rv").shift(-1).over(g).alias("lnrv_next"),
        pl.col("jump").shift(-1).over(g).alias("jump_next"),
    )
    w = w.filter((pl.col("tot") > 0) & pl.col("sig").is_not_null() & pl.col("sig").is_finite() & (pl.col("sig") > 0))
    zn = w["z_next"].to_numpy()
    y5 = np.where(np.isfinite(zn), np.digitize(zn, CUTS), -1)
    w = w.with_columns(pl.Series("y5", y5.astype(np.int8)))
    blocks = {"VOL": VOL_F, "FLOW": VOL_F + ["z", "act"], "FLOWIMB": VOL_F + ["z", "act", "imb"],
              "COMP": VOL_F + ["z", "act"] + comp_s + comp_a, "ASYM": VOL_F + ["z", "act"] + comp_a, "comp_s": comp_s, "comp_a": comp_a}
    return w, blocks


# ----------------------------------------------------------------------------------------------------------------------
# preprocessing / models
# ----------------------------------------------------------------------------------------------------------------------

class Prep:
    """Clip at the train 0.5 / 99.5 percentiles, then z-score with train moments."""

    def fit(self, X: np.ndarray) -> Prep:
        self.lo, self.hi = np.nanpercentile(X, 0.5, 0), np.nanpercentile(X, 99.5, 0)
        Xc = np.clip(X, self.lo, self.hi)
        self.m, self.s = np.nanmean(Xc, 0), np.nanstd(Xc, 0)
        self.s = np.where(self.s > 1e-9, self.s, 1.0)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num((np.clip(X, self.lo, self.hi) - self.m) / self.s)


def _torch():
    import torch

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    return torch


def _lbfgs(params, closure_fn, iters: int = 300):
    torch = _torch()
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-10, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = closure_fn()
        loss.backward()
        return loss

    opt.step(closure)


class CumLogit:
    """Cumulative logit P(y <= j) = sigmoid(theta_j - x b - x_np g_j); np_idx = columns with threshold-specific slopes
    (partial proportional odds; empty = PO). Probabilities floored at 1e-6 and renormalised (gologit can cross)."""

    def __init__(self, K: int = K5, np_idx: list[int] | None = None, l2: float = 1e-4):
        self.K, self.np_idx, self.l2 = K, list(np_idx or []), l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> CumLogit:
        torch = _torch()
        Xt = torch.tensor(X, dtype=torch.float64)
        yt = torch.tensor(y, dtype=torch.long)
        cf = np.clip(np.cumsum(np.bincount(y, minlength=self.K))[:-1] / len(y), 1e-3, 1 - 1e-3)
        th0 = np.log(cf / (1 - cf))
        a = torch.tensor(np.r_[th0[0], np.log(np.maximum(np.diff(th0), 1e-3))], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        g = torch.zeros((len(self.np_idx), self.K - 1), dtype=torch.float64, requires_grad=True)
        self._p = (a, b, g)

        def nll():
            P = self._probs_t(Xt)
            return -torch.log(P.gather(1, yt[:, None]).clamp_min(EPS)).mean() + self.l2 * ((b ** 2).sum() + (g ** 2).sum())

        _lbfgs([a, b, g], nll)
        return self

    def _probs_t(self, Xt):
        torch = _torch()
        a, b, g = self._p
        th = torch.cumsum(torch.cat([a[:1], torch.exp(a[1:])]), 0)
        eta = th[None, :] - (Xt @ b)[:, None]
        if self.np_idx:
            eta = eta - Xt[:, self.np_idx] @ g
        F = torch.sigmoid(eta)
        n = Xt.shape[0]
        Fc = torch.cat([torch.zeros(n, 1, dtype=F.dtype), F, torch.ones(n, 1, dtype=F.dtype)], 1)
        P = (Fc[:, 1:] - Fc[:, :-1]).clamp_min(EPS)
        return P / P.sum(1, keepdim=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            return self._probs_t(torch.tensor(X, dtype=torch.float64)).numpy()


class NestedLogit:
    """Two-level nested logit: V = X B (class 0 reference), nests with dissimilarity lambda_m in (0.05, 1]."""

    def __init__(self, K: int, nests: list[list[int]], l2: float = 1e-4):
        self.K, self.nests, self.l2 = K, nests, l2

    def _logp(self, Xt):
        torch = _torch()
        B, lam_raw = self._p
        V = Xt @ B
        V = V - V[:, :1]
        lam = 0.05 + 0.95 * torch.sigmoid(lam_raw)
        n = Xt.shape[0]
        logp = torch.zeros((n, self.K), dtype=V.dtype)
        ivs = []
        for m, idx in enumerate(self.nests):
            Vm = V[:, idx] / lam[m]
            iv = torch.logsumexp(Vm, 1)
            ivs.append(lam[m] * iv)
            logp[:, idx] = Vm - iv[:, None]
        top = torch.stack(ivs, 1)
        lse = torch.logsumexp(top, 1)
        for m, idx in enumerate(self.nests):
            logp[:, idx] = logp[:, idx] + (top[:, m] - lse)[:, None]
        return logp

    def fit(self, X: np.ndarray, y: np.ndarray) -> NestedLogit:
        torch = _torch()
        Xt = torch.tensor(np.c_[np.ones(len(X)), X], dtype=torch.float64)
        yt = torch.tensor(y, dtype=torch.long)
        B = torch.zeros((Xt.shape[1], self.K), dtype=torch.float64, requires_grad=True)
        lam = torch.full((len(self.nests),), 2.0, dtype=torch.float64, requires_grad=True)
        self._p = (B, lam)
        _lbfgs([B, lam], lambda: -self._logp(Xt).gather(1, yt[:, None]).mean() + self.l2 * (B[1:] ** 2).sum())
        self.lam_ = (0.05 + 0.95 * torch.sigmoid(lam)).detach().numpy().tolist()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            P = torch.exp(self._logp(torch.tensor(np.c_[np.ones(len(X)), X], dtype=torch.float64))).numpy()
        P = np.maximum(P, EPS)
        return P / P.sum(1, keepdims=True)


def full_proba(model, X: np.ndarray, K: int) -> np.ndarray:
    """predict_proba aligned to classes 0..K-1 (sklearn drops absent classes)."""
    P = model.predict_proba(X)
    cl = getattr(model, "classes_", np.arange(K))
    out = np.full((len(X), K), EPS)
    out[:, np.asarray(cl, int)] = P
    return out / out.sum(1, keepdims=True)


def mnl(X, y, K):
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=10.0, max_iter=2000, tol=1e-6).fit(X, y)
    return lambda Z: full_proba(m, Z, K)


def lgbm(X, y, K):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(objective="multiclass", num_class=K, max_depth=3, num_leaves=7, n_estimators=200, learning_rate=0.05,
                           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=SEED, n_jobs=int(os.environ.get("OMP_NUM_THREADS", "2")), verbose=-1).fit(X, y)
    return lambda Z: full_proba(m, Z, K)


def mlp(X, y, K):
    from sklearn.neural_network import MLPClassifier

    m = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, early_stopping=True, validation_fraction=0.15, max_iter=300,
                      n_iter_no_change=15, random_state=SEED).fit(X, y)
    return lambda Z: full_proba(m, Z, K)


def clim(y, K):
    p = (np.bincount(y, minlength=K) + 1.0) / (len(y) + K)
    return lambda Z: np.tile(p, (len(Z), 1))


# ----------------------------------------------------------------------------------------------------------------------
# scores and tests
# ----------------------------------------------------------------------------------------------------------------------

def log_score(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.maximum(P[np.arange(len(y)), y], EPS))


def rps(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    K = P.shape[1]
    F = np.cumsum(P, 1)[:, :-1]
    O = (y[:, None] <= np.arange(K - 1)[None, :]).astype(float)
    return ((F - O) ** 2).sum(1) / (K - 1)


def brier(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    O = np.zeros_like(P)
    O[np.arange(len(y)), y] = 1
    return ((P - O) ** 2).sum(1)


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, Any]:
    K = P.shape[1]
    out, rel = [], []
    for j in range(K):
        p, o = P[:, j], (y == j).astype(float)
        b = np.minimum((p * bins).astype(int), bins - 1)
        e, r = 0.0, []
        for q in range(bins):
            i = b == q
            if i.any():
                e += i.mean() * abs(p[i].mean() - o[i].mean())
                r.append([q, int(i.sum()), float(p[i].mean()), float(o[i].mean())])
        out.append(float(e))
        rel.append(r)
    return {"ece": out, "reliability": rel}


def confusion(P: np.ndarray, y: np.ndarray) -> list[list[int]]:
    K = P.shape[1]
    c = np.zeros((K, K), dtype=int)
    np.add.at(c, (y, P.argmax(1)), 1)
    return c.tolist()


def nw_var(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    T = len(x)
    v = x @ x / T
    for l in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - l / (lag + 1)) * (x[l:] @ x[:-l]) / T
    return float(v)


def dm_test(loss_base: np.ndarray, loss_model: np.ndarray, ts: np.ndarray, lag: int) -> dict[str, float]:
    """d = base - model (> 0: model better), averaged across symbols per timestamp; NW HAC; HLN; one-sided p."""
    from scipy import stats

    df = pl.DataFrame({"ts": ts, "d": loss_base - loss_model}).group_by("ts").agg(pl.col("d").mean()).sort("ts")
    d = df["d"].to_numpy()
    T = len(d)
    if T < 10:
        return {"T": T}
    se = np.sqrt(max(nw_var(d, lag), 1e-300) / T)
    t = d.mean() / se
    t_hln = t * np.sqrt((T - 1) / T)
    p = float(1 - stats.t.cdf(t_hln, T - 1))
    return {"T": int(T), "mean_d": float(d.mean()), "se": float(se), "t": float(t_hln), "p_one": p, "mde": float(2.486 * se),
            "base_mean": float(loss_base.mean()), "model_mean": float(loss_model.mean()),
            "rel_improvement": float(d.mean() / max(abs(loss_base.mean()), 1e-12))}


def mcs(df: pl.DataFrame, y: np.ndarray, preds: dict[str, np.ndarray], score: str, h: str, seg: str = "HOLD") -> dict[str, Any]:
    """Hansen-Lunde-Nason model confidence set (arch, stationary block bootstrap) on the per-timestamp cross-symbol mean
    loss of every model, alpha 0.10."""
    from arch.bootstrap import MCS

    fn = {"rps": rps, "log": log_score, "brier": brier}[score]
    sp = df["split"].to_numpy()
    ok = (sp == seg) & (y >= 0) & np.all([np.isfinite(P).all(1) for P in preds.values()], 0)
    ts = df["t0"].to_numpy()[ok]
    cols = {nm: fn(P[ok], y[ok]) for nm, P in preds.items()}
    L = pl.DataFrame({"ts": ts, **cols}).group_by("ts").agg([pl.col(c).mean() for c in cols]).sort("ts").drop("ts").to_pandas()
    m = MCS(L, size=0.10, block_size=NW_LAG[h], method="R", reps=1000, seed=SEED)
    m.compute()
    return {"included": list(m.included), "excluded": list(m.excluded), "pvalues": {str(k): float(v) for k, v in m.pvalues.iloc[:, 0].items()}}


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, m, stop = {}, len(items), False
    for i, (key, p) in enumerate(items):
        if not stop and p <= alpha / (m - i):
            out[key] = True
        else:
            stop = True
            out[key] = False
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Brant test
# ----------------------------------------------------------------------------------------------------------------------

def brant(X: np.ndarray, y: np.ndarray, K: int, names: list[str]) -> dict[str, Any]:
    """Brant (1990) Wald test of parallel slopes from the K-1 binary logits 1{y > j} with their joint covariance."""
    import statsmodels.api as sm
    from scipy import stats

    Xc = np.c_[np.ones(len(X)), X]
    p = X.shape[1]
    betas, pis, inv = [], [], []
    for j in range(K - 1):
        yy = (y > j).astype(float)
        r = sm.Logit(yy, Xc).fit(disp=0, maxiter=200)
        betas.append(r.params)
        pi = r.predict(Xc)
        pis.append(pi)
        inv.append(np.linalg.inv((Xc * (pi * (1 - pi))[:, None]).T @ Xc))
    J = K - 1
    V = np.zeros((J * (p + 1), J * (p + 1)))
    for j in range(J):
        for m in range(j, J):
            if j == m:
                c = inv[j]
            else:
                wjm = pis[m] - pis[j] * pis[m]
                c = inv[j] @ ((Xc * wjm[:, None]).T @ Xc) @ inv[m]
            V[j * (p + 1):(j + 1) * (p + 1), m * (p + 1):(m + 1) * (p + 1)] = c
            V[m * (p + 1):(m + 1) * (p + 1), j * (p + 1):(j + 1) * (p + 1)] = c.T
    bstar = np.concatenate(betas)
    slope_idx = [j * (p + 1) + 1 + q for j in range(J) for q in range(p)]
    b = bstar[slope_idx]
    Vs = V[np.ix_(slope_idx, slope_idx)]

    def wald(cols: list[int]) -> tuple[float, int, float]:
        rows = []
        for q in cols:
            for j in range(1, J):
                r = np.zeros(J * p)
                r[q] = 1
                r[j * p + q] = -1
                rows.append(r)
        D = np.array(rows)
        Db = D @ b
        W = float(Db @ np.linalg.pinv(D @ Vs @ D.T) @ Db)
        df = len(rows)
        return W, df, float(1 - stats.chi2.cdf(W, df))

    W, df, pv = wald(list(range(p)))
    per = {}
    for q, nm in enumerate(names):
        w_, d_, p_ = wald([q])
        per[nm] = {"wald": w_, "df": d_, "p": p_, "slopes": [float(b[j * p + q]) for j in range(J)]}
    return {"omnibus": {"wald": W, "df": df, "p": pv}, "per_var": per}


# ----------------------------------------------------------------------------------------------------------------------
# walk-forward engine
# ----------------------------------------------------------------------------------------------------------------------

def folds(df: pl.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """[(name, train_mask, test_mask)]: 8 expanding FIT folds by date (first 4 FIT dates train) + FIT -> HOLD."""
    dates = sorted(df.filter(pl.col("split") == "FIT")["date"].unique().to_list())
    dd = df["date"].to_numpy()
    sp = df["split"].to_numpy()
    out = []
    for d in dates[4:]:
        out.append((f"WF:{d}", (sp == "FIT") & (dd < d), dd == d))
    out.append(("HOLD", sp == "FIT", sp == "HOLD"))
    return out


def run_family(df: pl.DataFrame, y: np.ndarray, K: int, specs: dict[str, tuple[list[str] | None, Callable]],
               extra: dict[str, Callable] | None = None) -> dict[str, np.ndarray]:
    """Out-of-sample probabilities for every spec on every fold's test rows (NaN elsewhere).
    specs: name -> (feature columns or None, fitter(Xtrain, ytrain, K) -> predict(X)).
    extra: name -> fn(train_mask, test_mask) -> probabilities for the test rows (baselines needing raw columns)."""
    n = df.height
    preds = {nm: np.full((n, K), np.nan) for nm in list(specs) + list(extra or {})}
    for fname, tr, te in folds(df):
        tr, te = tr & (y >= 0), te & (y >= 0)
        if tr.sum() < 200 or te.sum() == 0:
            continue
        for nm, (cols, fitter) in specs.items():
            if cols is None:
                X = np.zeros((n, 1))
            else:
                X = df.select(cols).to_numpy().astype(float)
            prep = Prep().fit(X[tr])
            f = fitter(prep(X[tr]), y[tr], K)
            preds[nm][te] = f(prep(X[te]))
        for nm, fn in (extra or {}).items():
            preds[nm][te] = fn(tr, te)
    return preds


def score_family(df: pl.DataFrame, y: np.ndarray, preds: dict[str, np.ndarray], h: str, comparisons: list[tuple[str, str]],
                 scores: tuple[str, ...]) -> dict[str, Any]:
    fn = {"rps": rps, "log": log_score, "brier": brier}
    sp = df["split"].to_numpy()
    ts = df["t0"].to_numpy()
    out: dict[str, Any] = {"models": {}, "dm": {}}
    for seg, mask_seg in (("FIT", sp == "FIT"), ("HOLD", sp == "HOLD")):
        ok = mask_seg & (y >= 0) & np.all([np.isfinite(P).all(1) for P in preds.values()], 0)
        out["models"][seg] = {}
        for nm, P in preds.items():
            row = {s: float(fn[s](P[ok], y[ok]).mean()) for s in ("log", "rps", "brier") if s in fn}
            row["n"] = int(ok.sum())
            if nm in [c[1] for c in comparisons] or nm in [c[0] for c in comparisons]:
                row.update(ece(P[ok], y[ok]))
                row["confusion"] = confusion(P[ok], y[ok])
                row["mean_p"] = P[ok].mean(0).tolist()
            out["models"][seg][nm] = row
        out["models"][seg]["_freq"] = (np.bincount(y[ok], minlength=preds[next(iter(preds))].shape[1]) / max(ok.sum(), 1)).tolist()
        for base, model in comparisons:
            for s in scores:
                key = f"{model}>{base}:{s}"
                out["dm"].setdefault(seg, {})[key] = dm_test(fn[s](preds[base][ok], y[ok]), fn[s](preds[model][ok], y[ok]), ts[ok], NW_LAG[h])
    return out


# ----------------------------------------------------------------------------------------------------------------------
# families
# ----------------------------------------------------------------------------------------------------------------------

def ordinal_family(h: str) -> dict[str, Any]:
    df, bl = panel(h)
    y = df["y5"].to_numpy().astype(int)
    comp = bl["COMP"]
    # Brant on all FIT rows (COMP ordered logit)
    fit_m = (df["split"].to_numpy() == "FIT") & (y >= 0)
    Xall = df.select(comp).to_numpy().astype(float)
    prep = Prep().fit(Xall[fit_m])
    br = brant(prep(Xall[fit_m]), y[fit_m], K5, comp)
    flagged = [comp.index(v) for v, r in br["per_var"].items() if r["p"] < 0.05]
    _log(f"ordinal {h}: Brant omnibus p={br['omnibus']['p']:.3g}, flagged {len(flagged)}/{len(comp)}")
    specs = {
        "CLIM": (None, lambda X, yy, K: clim(yy, K)),
        "VOL_OL": (bl["VOL"], lambda X, yy, K: CumLogit(K).fit(X, yy).predict_proba),
        "FLOW_OL": (bl["FLOW"], lambda X, yy, K: CumLogit(K).fit(X, yy).predict_proba),
        "FLOWIMB_OL": (bl["FLOWIMB"], lambda X, yy, K: CumLogit(K).fit(X, yy).predict_proba),
        "COMP_OL": (comp, lambda X, yy, K: CumLogit(K).fit(X, yy).predict_proba),
        "COMP_PPO": (comp, lambda X, yy, K: CumLogit(K, np_idx=flagged).fit(X, yy).predict_proba),
        "VOL_MNL": (bl["VOL"], mnl),
        "COMP_MNL": (comp, mnl),
        "COMP_LGBM": (comp, lgbm),
        "COMP_MLP": (comp, mlp),
    }
    preds = run_family(df, y, K5, specs)
    comps = [("CLIM", "COMP_OL"), ("VOL_OL", "COMP_OL"), ("FLOW_OL", "COMP_OL"), ("FLOWIMB_OL", "COMP_OL"), ("CLIM", "VOL_OL"),
             ("COMP_OL", "COMP_PPO"), ("COMP_OL", "COMP_MNL"), ("VOL_OL", "VOL_MNL"), ("CLIM", "COMP_MNL"), ("VOL_OL", "COMP_MNL")]
    # challengers vs the best linear model on the FIT walk-forward RPS
    sc = score_family(df, y, preds, h, comps, ("rps", "log"))
    lin = ["COMP_OL", "COMP_PPO", "COMP_MNL"]
    best = min(lin, key=lambda m: sc["models"]["FIT"][m]["rps"])
    sc2 = score_family(df, y, preds, h, [(best, "COMP_LGBM"), (best, "COMP_MLP")], ("rps", "log"))
    for seg in sc2["dm"]:
        sc["dm"][seg].update(sc2["dm"][seg])
    sc["best_linear"] = best
    sc["mcs_rps_HOLD"] = mcs(df, y, preds, "rps", h)
    sc["mcs_rps_FIT"] = mcs(df, y, preds, "rps", h, "FIT")
    sc["brant"] = br
    sc["brant_flagged"] = [comp[i] for i in flagged]
    # by symbol group (core vs rest), HOLD, main comparison
    from ai_trader.research.ofx_data import CORE

    grp = {}
    sym = df["symbol"].to_numpy()
    for gname, gm in (("core", np.isin(sym, CORE)), ("rest", ~np.isin(sym, CORE))):
        m = gm & (df["split"].to_numpy() == "HOLD") & (y >= 0) & np.isfinite(preds["COMP_OL"]).all(1)
        grp[gname] = {nm: {"rps": float(rps(preds[nm][m], y[m]).mean()), "log": float(log_score(preds[nm][m], y[m]).mean())}
                      for nm in ("CLIM", "VOL_OL", "FLOW_OL", "COMP_OL")}
        grp[gname]["dm_COMP>VOL:rps"] = dm_test(rps(preds["VOL_OL"][m], y[m]), rps(preds["COMP_OL"][m], y[m]), df["t0"].to_numpy()[m], NW_LAG[h])
    sc["by_group_HOLD"] = grp
    # COMP ordered-logit coefficients on all FIT (sign / size reading)
    olm = CumLogit(K5).fit(prep(Xall[fit_m]), y[fit_m])
    sc["comp_ol_coef_fit"] = dict(zip(comp, olm._p[1].detach().numpy().tolist()))
    np.savez_compressed(MOD / f"ordinal_{h}_preds.npz", y=y, **{k: v.astype(np.float32) for k, v in preds.items()})
    return sc


def markov_fn(df: pl.DataFrame, s_cur: np.ndarray, y: np.ndarray, K: int):
    def fn(tr, te):
        c = np.ones((K, K))
        np.add.at(c, (s_cur[tr], y[tr]), 1)
        T = c / c.sum(1, keepdims=True)
        return T[s_cur[te]]
    return fn


def persist_fn(s_cur: np.ndarray, y: np.ndarray, K: int):
    def fn(tr, te):
        cl = (np.bincount(y[tr], minlength=K) + 1.0) / (tr.sum() + K)
        best, ba = np.inf, 0.0
        for a in np.arange(0, 1.0, 0.05):
            P = a * np.eye(K)[s_cur[tr]] + (1 - a) * cl
            ls = log_score(P, y[tr]).mean()
            if ls < best:
                best, ba = ls, a
        return ba * np.eye(K)[s_cur[te]] + (1 - ba) * cl
    return fn


def state_family(h: str) -> dict[str, Any]:
    df, bl = panel(h)
    k = k_types()
    with open(OUT / f"states_{h}.pkl", "rb") as f:
        import pickle

        sm = pickle.load(f)
    Ks = int(sm["k_s"])
    Pst = state_proba(df, h, k)
    s_cur = Pst.argmax(1)
    g = ["symbol", "date"]
    df = df.with_columns(pl.Series("s_cur", s_cur))
    df = df.with_columns(
        pl.when(pl.col("w").shift(-1).over(g) == pl.col("w") + 1).then(pl.col("s_cur").shift(-1).over(g)).otherwise(None).alias("s_next"),
        pl.when(pl.col("w").shift(1).over(g) == pl.col("w") - 1).then(pl.col("s_cur").shift(1).over(g)).otherwise(None).alias("s_prev"))
    y = df["s_next"].fill_null(-1).to_numpy().astype(int)
    s_prev = df["s_prev"].fill_null(-1).to_numpy().astype(int)
    oh = np.eye(Ks)[s_cur][:, 1:]
    ohp = np.where(s_prev[:, None] >= 0, np.eye(Ks)[np.clip(s_prev, 0, None)], 0)[:, 1:]
    Z = sm["pca"].transform(two_sided(df, k))
    names_oh = [f"st{j}" for j in range(1, Ks)] + [f"sp{j}" for j in range(1, Ks)]
    names_z = [f"pc{j}" for j in range(Z.shape[1])]
    df = df.with_columns([pl.Series(nm, col) for nm, col in zip(names_oh, np.c_[oh, ohp].T, strict=True)]
                         + [pl.Series(nm, col) for nm, col in zip(names_z, Z.T, strict=True)]
                         + [pl.Series(f"sp_prob{j}", Pst[:, j]) for j in range(1, Ks)])
    feats = names_oh + VOL_F + ["z", "act"] + names_z
    # natural hierarchy: direction nests from FIT centroid buy fraction
    fitm = df["split"].to_numpy() == "FIT"
    bf = (df["buy_not"] / df["tot"]).to_numpy()
    cen = np.array([np.nanmean(bf[fitm & (s_cur == j)]) if (fitm & (s_cur == j)).any() else 0.5 for j in range(Ks)])
    nests_d = {"sell": [j for j in range(Ks) if cen[j] < 0.4], "bal": [j for j in range(Ks) if 0.4 <= cen[j] <= 0.6],
               "buy": [j for j in range(Ks) if cen[j] > 0.6]}
    nests = [v for v in nests_d.values() if v]
    use_nested = sum(len(v) >= 2 for v in nests) >= 2
    specs = {"CLIM": (None, lambda X, yy, K: clim(yy, K)), "MNL_S": (feats, mnl), "LGBM_S": (feats, lgbm), "MLP_S": (feats, mlp),
             "MNL_ST": (names_oh[:Ks - 1], mnl)}
    if use_nested:
        specs["NESTED_S"] = (feats, lambda X, yy, K: NestedLogit(K, nests).fit(X, yy).predict_proba)
    extra = {"MARKOV": markov_fn(df, s_cur, y, Ks), "PERSIST": persist_fn(s_cur, y, Ks)}
    preds = run_family(df, y, Ks, specs, extra)
    comps = [("MARKOV", "MNL_S"), ("PERSIST", "MNL_S"), ("CLIM", "MARKOV"), ("CLIM", "PERSIST"), ("MARKOV", "MNL_ST")]
    if use_nested:
        comps += [("MNL_S", "NESTED_S"), ("MARKOV", "NESTED_S")]
    sc = score_family(df, y, preds, h, comps, ("log", "brier"))
    lin = ["MNL_S"] + (["NESTED_S"] if use_nested else [])
    best = min(lin, key=lambda m: sc["models"]["FIT"][m]["log"])
    sc2 = score_family(df, y, preds, h, [(best, "LGBM_S"), (best, "MLP_S")], ("log",))
    for seg in sc2["dm"]:
        sc["dm"][seg].update(sc2["dm"][seg])
    sc["best_linear"] = best
    sc["mcs_log_HOLD"] = mcs(df, y, preds, "log", h)
    sc["mcs_log_FIT"] = mcs(df, y, preds, "log", h, "FIT")
    sc["k_s"] = Ks
    sc["nests"] = nests_d
    sc["use_nested"] = use_nested
    sc["centroid_buy_frac"] = cen.tolist()
    # state profiles (FIT and HOLD): share of windows, mean buy / sell composition, next ln RV, jump rate
    prof = {}
    for seg in ("FIT", "HOLD"):
        m = df["split"].to_numpy() == seg
        rows = []
        for j in range(Ks):
            i = m & (s_cur == j)
            sub = df.filter(pl.Series(i))
            r = {"state": j, "share": float(i.sum() / max(m.sum(), 1)), "buy_frac": float(np.nanmean(bf[i])) if i.any() else None}
            if i.any():
                for t in range(k):
                    r[f"buy_sh{t}"] = float((sub[f"b{t}"] / sub["buy_not"]).fill_nan(None).mean() or 0)
                    r[f"sell_sh{t}"] = float((sub[f"s{t}"] / sub["sell_not"]).fill_nan(None).mean() or 0)
                r["mean_lnrv_next"] = float(sub["lnrv_next"].drop_nulls().mean() or np.nan)
                r["jump_next"] = float(sub["jump_next"].drop_nulls().mean() or 0)
                r["mean_v_rv"] = float(sub["v_rv"].mean())
                r["mean_lntot"] = float(sub["lntot"].mean())
                r["stay"] = float(np.mean(y[i & (y >= 0)] == j)) if (i & (y >= 0)).any() else None
            rows.append(r)
        prof[seg] = rows
    sc["profiles"] = prof
    np.savez_compressed(MOD / f"state_{h}_preds.npz", y=y, s_cur=s_cur, **{k_: v.astype(np.float32) for k_, v in preds.items()})
    # vol / jump family (H-OFX-6) uses the same panel
    sc["voljump"] = voljump_family(df, h, Ks, bl)
    return sc


def ols_pred(X, y):
    Xc = np.c_[np.ones(len(X)), X]
    b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return lambda Z: np.c_[np.ones(len(Z)), Z] @ b


def logit_pred(X, y):
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=10.0, max_iter=2000).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


def regression_family(df: pl.DataFrame, target: str, h: str, specs: dict[str, list[str]], kind: str,
                      comparisons: list[tuple[str, str]]) -> dict[str, Any]:
    yv = df[target].to_numpy().astype(float)
    ok_y = np.isfinite(yv)
    n = df.height
    preds = {nm: np.full(n, np.nan) for nm in specs}
    for _, tr, te in folds(df):
        tr, te = tr & ok_y, te & ok_y
        if tr.sum() < 200 or te.sum() == 0:
            continue
        for nm, cols in specs.items():
            X = df.select(cols).to_numpy().astype(float)
            prep = Prep().fit(X[tr])
            f = (ols_pred if kind == "ols" else logit_pred)(prep(X[tr]), yv[tr])
            preds[nm][te] = f(prep(X[te]))
    sp, ts = df["split"].to_numpy(), df["t0"].to_numpy()

    def loss(p, yy):
        if kind == "ols":
            return (yy - p) ** 2
        p = np.clip(p, EPS, 1 - EPS)
        return -(yy * np.log(p) + (1 - yy) * np.log(1 - p))

    out: dict[str, Any] = {"models": {}, "dm": {}}
    for seg in ("FIT", "HOLD"):
        m = (sp == seg) & ok_y & np.all([np.isfinite(p) for p in preds.values()], 0)
        out["models"][seg] = {nm: {"loss": float(loss(p[m], yv[m]).mean()), "n": int(m.sum())} for nm, p in preds.items()}
        if kind == "ols":
            v = yv[m].var()
            for nm, p in preds.items():
                out["models"][seg][nm]["r2_oos"] = float(1 - loss(p[m], yv[m]).mean() / v)
        else:
            out["models"][seg]["_rate"] = float(yv[m].mean())
        out["dm"][seg] = {f"{b}>{a}": dm_test(loss(preds[a][m], yv[m]), loss(preds[b][m], yv[m]), ts[m], NW_LAG[h]) for a, b in comparisons}
    return out


def voljump_family(df: pl.DataFrame, h: str, Ks: int, bl: dict[str, list[str]]) -> dict[str, Any]:
    st = [f"sp_prob{j}" for j in range(1, Ks)]
    specs = {"VOL": VOL_F, "VOL+STATE": VOL_F + st, "VOL+COMP": VOL_F + bl["comp_s"] + bl["comp_a"] + ["act"]}
    cmp = [("VOL", "VOL+STATE"), ("VOL", "VOL+COMP")]
    return {"lnrv": regression_family(df, "lnrv_next", h, specs, "ols", cmp),
            "jump": regression_family(df.with_columns(pl.col("jump_next").cast(pl.Float64)), "jump_next", h, specs, "logit", cmp)}


def asym_family(h: str) -> dict[str, Any]:
    """H-OFX-2 (b1) permutation excess and (b2) asymmetry block vs FLOW + imb."""
    df, bl = panel(h)
    out: dict[str, Any] = {}
    E = (df["D"] - df["D0"]).to_numpy()
    ok = np.isfinite(E)
    sp, ts, sym = df["split"].to_numpy(), df["t0"].to_numpy(), df["symbol"].to_numpy()
    from scipy import stats

    for seg in ("FIT", "HOLD"):
        m = ok & (sp == seg)
        g = pl.DataFrame({"ts": ts[m], "e": E[m]}).group_by("ts").agg(pl.col("e").mean()).sort("ts")["e"].to_numpy()
        se = np.sqrt(nw_var(g, NW_LAG[h]) / len(g))
        t = g.mean() / se
        per_sym = {}
        for s in np.unique(sym[m]):
            i = m & (sym == s)
            e = E[i]
            per_sym[s] = {"mean_E": float(e.mean()), "mean_D": float(df["D"].to_numpy()[i].mean()), "mean_D0": float(df["D0"].to_numpy()[i].mean())}
        out[f"b1_{seg}"] = {"mean_E": float(g.mean()), "t": float(t), "p_one": float(1 - stats.t.cdf(t, len(g) - 1)), "T": len(g),
                            "mean_D": float(np.nanmean(df["D"].to_numpy()[m])), "mean_D0": float(np.nanmean(df["D0"].to_numpy()[m])),
                            "share_symbols_E_pos": float(np.mean([v["mean_E"] > 0 for v in per_sym.values()])), "per_symbol": per_sym}
    specs = {"FLOWIMB": bl["FLOWIMB"], "ASYM": bl["ASYM"]}
    out["b2_z"] = regression_family(df, "z_next", h, specs, "ols", [("FLOWIMB", "ASYM")])
    out["b2_lnrv"] = regression_family(df, "lnrv_next", h, specs, "ols", [("FLOWIMB", "ASYM")])
    return out


def run_all() -> None:
    MOD.mkdir(parents=True, exist_ok=True)
    for h in ("5m", "1h"):
        t0 = time.time()
        r = asym_family(h)
        (MOD / f"asym_{h}.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        _log(f"asym {h} done ({time.time() - t0:.0f}s)")
        r = ordinal_family(h)
        (MOD / f"ordinal_{h}.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        _log(f"ordinal {h} done ({time.time() - t0:.0f}s)")
        r = state_family(h)
        (MOD / f"state_{h}.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        _log(f"state {h} done ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------------------------------------------------
# dossier: empirical properties of targets and features (point in time, per symbol-day series)
# ----------------------------------------------------------------------------------------------------------------------

def psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    pa = np.histogram(np.clip(a, q[0], q[-1]), q)[0] / len(a) + 1e-4
    pb = np.histogram(np.clip(b, q[0], q[-1]), q)[0] / len(b) + 1e-4
    return float(((pa - pb) * np.log(pa / pb)).sum())


def run_props() -> dict[str, Any]:
    import warnings

    from scipy import stats
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller, kpss

    warnings.filterwarnings("ignore")
    res: dict[str, Any] = {}
    for h in ("5m", "1h"):
        df, bl = panel(h)
        cols = ["z", "v_rv", "v_rvL", "act", "imb"] + bl["comp_s"] + bl["comp_a"]
        out: dict[str, Any] = {"features": {}, "targets": {}}
        keys = df.select("symbol", "date").unique().sort("symbol", "date").rows()
        rng = np.random.default_rng(SEED)
        pick = [keys[i] for i in rng.choice(len(keys), size=min(60, len(keys)), replace=False)]
        for c in cols + ["lnrv_next"]:
            adf_rej, kpss_ok, lb, lb2 = [], [], [], []
            for sym, d in pick:
                x = df.filter((pl.col("symbol") == sym) & (pl.col("date") == d))[c].drop_nulls().drop_nans().to_numpy()
                if len(x) < 20 or np.std(x) < 1e-12:
                    continue
                adf_rej.append(adfuller(x, autolag="AIC")[1] < 0.05)
                kpss_ok.append(kpss(x, regression="c", nlags="auto")[1] > 0.05)
                lag = 12 if h == "5m" else 4
                lb.append(float(acorr_ljungbox(x, lags=[lag])["lb_pvalue"].iloc[0]))
                lb2.append(float(acorr_ljungbox((x - x.mean()) ** 2, lags=[lag])["lb_pvalue"].iloc[0]))
            fit = df.filter(pl.col("split") == "FIT")[c].drop_nulls().drop_nans().to_numpy()
            hold = df.filter(pl.col("split") == "HOLD")[c].drop_nulls().drop_nans().to_numpy()
            out["features" if c != "lnrv_next" else "targets"][c] = {
                "adf_reject_share": float(np.mean(adf_rej)) if adf_rej else None, "kpss_ok_share": float(np.mean(kpss_ok)) if kpss_ok else None,
                "lb_p_median": float(np.median(lb)) if lb else None, "lb_sq_p_median": float(np.median(lb2)) if lb2 else None,
                "lb_reject_share": float(np.mean(np.array(lb) < 0.05)) if lb else None,
                "mean_fit": float(fit.mean()), "sd_fit": float(fit.std()), "skew_fit": float(stats.skew(fit)), "exkurt_fit": float(stats.kurtosis(fit)),
                "mean_hold": float(hold.mean()), "sd_hold": float(hold.std()), "psi_fit_hold": psi(fit, hold)}
        zn = df["z_next"].drop_nulls().drop_nans().to_numpy()
        zf = df.filter(pl.col("split") == "FIT")["z_next"].drop_nulls().drop_nans().to_numpy()
        zh = df.filter(pl.col("split") == "HOLD")["z_next"].drop_nulls().drop_nans().to_numpy()
        tfit = stats.t.fit(zf)
        out["targets"]["z_next"] = {"n": len(zn), "mean_fit": float(zf.mean()), "sd_fit": float(zf.std()), "sd_hold": float(zh.std()),
                                    "skew_fit": float(stats.skew(zf)), "exkurt_fit": float(stats.kurtosis(zf)), "t_nu_fit": float(tfit[0]),
                                    "t_scale_fit": float(tfit[2]), "share_abs_gt_3_fit": float(np.mean(np.abs(zf) > 3)),
                                    "q01_q99_fit": [float(np.quantile(zf, 0.01)), float(np.quantile(zf, 0.99))]}
        y = df["y5"].to_numpy()
        sp = df["split"].to_numpy()
        out["targets"]["y5_freq"] = {seg: (np.bincount(y[(sp == seg) & (y >= 0)], minlength=5) / ((sp == seg) & (y >= 0)).sum()).tolist() for seg in ("FIT", "HOLD")}
        out["targets"]["jump_rate"] = {seg: float(df.filter(pl.col("split") == seg)["jump_next"].drop_nulls().mean()) for seg in ("FIT", "HOLD")}
        out["n_rows"] = {seg: int((sp == seg).sum()) for seg in ("FIT", "HOLD")}
        out["n_symbol_days"] = {seg: int(df.filter(pl.col("split") == seg).select(pl.struct("symbol", "date").n_unique()).item()) for seg in ("FIT", "HOLD")}
        res[h] = out
    (MOD / "props.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


class LocScaleLogit(CumLogit):
    """Location-scale (heteroskedastic) ordered logit: P(y <= j) = sigmoid((theta_j - x b) / exp(w g)), w = scale columns.
    Post-hoc extra trial (not registered): PO fails because volatility widens both tails."""

    def __init__(self, K: int = K5, scale_idx: list[int] | None = None, l2: float = 1e-4):
        super().__init__(K, None, l2)
        self.scale_idx = list(scale_idx or [])

    def fit(self, X: np.ndarray, y: np.ndarray) -> LocScaleLogit:
        torch = _torch()
        Xt = torch.tensor(X, dtype=torch.float64)
        yt = torch.tensor(y, dtype=torch.long)
        cf = np.clip(np.cumsum(np.bincount(y, minlength=self.K))[:-1] / len(y), 1e-3, 1 - 1e-3)
        th0 = np.log(cf / (1 - cf))
        a = torch.tensor(np.r_[th0[0], np.log(np.maximum(np.diff(th0), 1e-3))], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        g = torch.zeros(len(self.scale_idx), dtype=torch.float64, requires_grad=True)
        self._p = (a, b, g)

        def nll():
            P = self._probs_t(Xt)
            return -torch.log(P.gather(1, yt[:, None]).clamp_min(EPS)).mean() + self.l2 * ((b ** 2).sum() + (g ** 2).sum())

        _lbfgs([a, b, g], nll)
        return self

    def _probs_t(self, Xt):
        torch = _torch()
        a, b, g = self._p
        th = torch.cumsum(torch.cat([a[:1], torch.exp(a[1:])]), 0)
        sc = torch.exp(Xt[:, self.scale_idx] @ g)[:, None]
        F = torch.sigmoid((th[None, :] - (Xt @ b)[:, None]) / sc)
        n = Xt.shape[0]
        Fc = torch.cat([torch.zeros(n, 1, dtype=F.dtype), F, torch.ones(n, 1, dtype=F.dtype)], 1)
        P = (Fc[:, 1:] - Fc[:, :-1]).clamp_min(EPS)
        return P / P.sum(1, keepdim=True)


def run_extra() -> dict[str, Any]:
    """Post-hoc extra trials (labelled, not registered verdicts): composition on top of the right ordinal spec."""
    res = {}
    for h in ("5m", "1h"):
        df, bl = panel(h)
        y = df["y5"].to_numpy().astype(int)
        comp, vol = bl["COMP"], bl["VOL"]
        sidx = [comp.index(c) for c in ("v_rv", "v_rvL", "v_absz", "hs", "hc")]
        specs = {
            "VOL_MNL": (vol, mnl), "FLOW_MNL": (bl["FLOW"], mnl), "COMP_MNL": (comp, mnl),
            "VOL_LS": (vol, lambda X, yy, K: LocScaleLogit(K, scale_idx=list(range(5))).fit(X, yy).predict_proba),
            "COMP_LS": (comp, lambda X, yy, K, sidx=sidx: LocScaleLogit(K, scale_idx=sidx).fit(X, yy).predict_proba),
            "CLIM": (None, lambda X, yy, K: clim(yy, K)),
        }
        preds = run_family(df, y, K5, specs)
        comps = [("VOL_MNL", "COMP_MNL"), ("FLOW_MNL", "COMP_MNL"), ("VOL_MNL", "FLOW_MNL"), ("VOL_LS", "COMP_LS"), ("COMP_MNL", "COMP_LS"),
                 ("CLIM", "VOL_LS"), ("CLIM", "VOL_MNL")]
        sc = score_family(df, y, preds, h, comps, ("rps", "log"))
        # direction-only reading: P(up classes) - P(down classes) skill vs climatology, HOLD
        sp = df["split"].to_numpy()
        m = (sp == "HOLD") & (y >= 0) & np.isfinite(preds["COMP_MNL"]).all(1)
        up = (y[m] >= 3).astype(float)
        dn = (y[m] <= 1).astype(float)
        dirs = {}
        for nm in ("CLIM", "VOL_MNL", "COMP_MNL"):
            P = preds[nm][m]
            pu = P[:, 3:].sum(1) / np.maximum(P[:, [0, 1, 3, 4]].sum(1), EPS)
            o = up[(up + dn) > 0]
            q = pu[(up + dn) > 0]
            dirs[nm] = {"brier_dir": float(((q - o) ** 2).mean()), "n": len(o), "mean_p_up": float(q.mean()), "rate_up": float(o.mean())}
        sc["direction_given_move_HOLD"] = dirs
        res[h] = sc
        _log(f"extra {h} done")
    (MOD / "extra_ordinal.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def run_extra_states(h: str = "5m") -> dict[str, Any]:
    """Post-hoc extra trials for the nominal state target: a per-symbol Markov matrix (Dirichlet prior = pooled matrix x 10)
    as the honest baseline when states are partly symbol identity, and a nested logit on the observed tape nests
    (states persisting > 0.9 vs the rest)."""
    import pickle

    df, _ = panel(h)
    k = k_types()
    with open(OUT / f"states_{h}.pkl", "rb") as f:
        sm = pickle.load(f)
    Ks = int(sm["k_s"])
    Pst = state_proba(df, h, k)
    s_cur = Pst.argmax(1)
    g = ["symbol", "date"]
    df = df.with_columns(pl.Series("s_cur", s_cur))
    df = df.with_columns(
        pl.when(pl.col("w").shift(-1).over(g) == pl.col("w") + 1).then(pl.col("s_cur").shift(-1).over(g)).otherwise(None).alias("s_next"),
        pl.when(pl.col("w").shift(1).over(g) == pl.col("w") - 1).then(pl.col("s_cur").shift(1).over(g)).otherwise(None).alias("s_prev"))
    y = df["s_next"].fill_null(-1).to_numpy().astype(int)
    s_prev = df["s_prev"].fill_null(-1).to_numpy().astype(int)
    oh = np.eye(Ks)[s_cur][:, 1:]
    ohp = np.where(s_prev[:, None] >= 0, np.eye(Ks)[np.clip(s_prev, 0, None)], 0)[:, 1:]
    Z = sm["pca"].transform(two_sided(df, k))
    names_oh = [f"st{j}" for j in range(1, Ks)] + [f"sp{j}" for j in range(1, Ks)]
    names_z = [f"pc{j}" for j in range(Z.shape[1])]
    df = df.with_columns([pl.Series(nm, col) for nm, col in zip(names_oh, np.c_[oh, ohp].T, strict=True)]
                         + [pl.Series(nm, col) for nm, col in zip(names_z, Z.T, strict=True)])
    feats = names_oh + VOL_F + ["z", "act"] + names_z
    sym = df["symbol"].to_numpy()

    def markov_sym(tr, te):
        c = np.ones((Ks, Ks))
        np.add.at(c, (s_cur[tr], y[tr]), 1)
        T = c / c.sum(1, keepdims=True)
        out = np.zeros((te.sum(), Ks))
        idx_te = np.flatnonzero(te)
        for sname in np.unique(sym[te]):
            cs = 10 * T.copy()
            m = tr & (sym == sname)
            np.add.at(cs, (s_cur[m], y[m]), 1)
            Ts = cs / cs.sum(1, keepdims=True)
            j = sym[idx_te] == sname
            out[j] = Ts[s_cur[idx_te[j]]]
        return out

    fitm = (df["split"].to_numpy() == "FIT") & (y >= 0)
    stay = np.array([np.mean(y[fitm & (s_cur == j)] == j) for j in range(Ks)])
    nests = [[j for j in range(Ks) if stay[j] > 0.9], [j for j in range(Ks) if stay[j] <= 0.9]]
    nests = [n_ for n_ in nests if n_]
    specs = {"MNL_S": (feats, mnl)}
    if len(nests) >= 2 and sum(len(n_) >= 2 for n_ in nests) >= 1:
        specs["NESTED_TAPE"] = (feats, lambda X, yy, K: NestedLogit(K, nests).fit(X, yy).predict_proba)
    extra = {"MARKOV": markov_fn(df, s_cur, y, Ks), "MARKOV_SYM": markov_sym}
    preds = run_family(df, y, Ks, specs, extra)
    comps = [("MARKOV", "MARKOV_SYM"), ("MARKOV_SYM", "MNL_S")] + ([("MNL_S", "NESTED_TAPE"), ("MARKOV_SYM", "NESTED_TAPE")] if "NESTED_TAPE" in specs else [])
    sc = score_family(df, y, preds, h, comps, ("log",))
    sc["nests"] = nests
    sc["stay_fit"] = stay.tolist()
    # transitions only: rows where the state changes (how well each model predicts the destination of a switch)
    sp = df["split"].to_numpy()
    for seg in ("FIT", "HOLD"):
        m = (sp == seg) & (y >= 0) & (y != s_cur) & np.all([np.isfinite(P).all(1) for P in preds.values()], 0)
        sc.setdefault("switch_rows", {})[seg] = {nm: {"log": float(log_score(P[m], y[m]).mean()), "n": int(m.sum())} for nm, P in preds.items()}
    # symbol composition of each state (share of each state's windows by symbol group), HOLD
    from ai_trader.research.ofx_data import CORE

    hm = sp == "HOLD"
    sc["state_symbols_HOLD"] = {int(j): {"share_core": float(np.isin(sym[hm & (s_cur == j)], CORE).mean()) if (hm & (s_cur == j)).any() else None,
                                         "top_symbols": pl.Series(sym[hm & (s_cur == j)]).value_counts(sort=True).head(5).rows()} for j in range(Ks)}
    (MOD / f"extra_states_{h}.json").write_text(json.dumps(sc, indent=1, default=float), encoding="utf-8")
    _log(f"extra states {h} done")
    return sc


if __name__ == "__main__":
    import sys

    {"all": run_all, "props": run_props, "extra": run_extra, "extra_states": lambda: [run_extra_states(h) for h in ("5m", "1h")]}[sys.argv[1]]()
