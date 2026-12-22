"""MODX stage 2B: classifier grid for next-bar and next-6-bar sign (H-MODX-25..29; research/hypotheses_pending/MODX_S2.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage2_clf <group> <SYM>

Per series, per target (sign_next h 1, sign6 h 6), per stage-1 yearly fold (purge h + embargo 1): features known at the
close of t, three transforms for scale-sensitive models (raw / causal rolling-250 z / rank-Gauss fitted on training rows),
43 cells, hyperparameters and calibrator chosen on an inner split (last 20 % of training, purged), never on OOS rows.
"""

from __future__ import annotations

import pickle
import sys
import time
import traceback
import warnings
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import special, stats

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage1 as S

OUT = D.OUT / "stage2" / "clf"
SEED = 20261222
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
SCALE_MODELS = ("LOGIT-L2", "LOGIT-L1", "LOGIT-EN", "LDA", "QDA", "GNB", "KNN", "LINSVM", "RBF", "GAM", "MNL-Q5", "QR-LIN")
TREES = ("RF", "ET", "HGB", "LGBM", "XGB", "HGB-T")
TRANSFORMS = ("raw", "rz", "rg")
LINEAR = {"LOGIT-L2", "LOGIT-L1", "LOGIT-EN", "LDA", "GNB", "LINSVM", "GAM", "MNL-Q5", "QR-LIN"}
TARGETS = {"sign_next": 1, "sign6": 6}
STACK = ("st_msar", "st_t3_0", "st_t3_1", "st_t3_2")


def cells() -> list[tuple[str, str, str]]:
    """(cell id, model, transform)."""
    out = [(f"{m}-{t}", m, t) for m in SCALE_MODELS for t in TRANSFORMS]
    out += [(f"{m}-raw", m, "raw") for m in TREES]
    out.append(("LOGIT-L2-rg-nostack", "LOGIT-L2", "rg"))
    return out


def family(cell: str) -> str:
    m = cell.rsplit("-", 1)[0] if not cell.endswith("nostack") else "LOGIT-L2"
    return "linear" if m in LINEAR else "nonlinear"


# ====================================================================================================== features
def _ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1)
    out = np.full_like(x, np.nan)
    m = np.nan
    for i, v in enumerate(x):
        if np.isfinite(v):
            m = v if not np.isfinite(m) else a * v + (1 - a) * m
        out[i] = m
    return out


def base_features(d: pl.DataFrame) -> dict[str, np.ndarray]:
    z = d["z"].to_numpy()
    c, hi, lo = (d[k].to_numpy() for k in ("close", "high", "low"))
    lc = np.log(c)
    sn = d["sigma_next"].to_numpy()
    f = {f"z_l{k}": np.r_[np.full(k, np.nan), z[: len(z) - k]] for k in range(6)}
    az = pl.Series(np.abs(z)).rolling_mean(6).to_numpy()
    f["absz6"] = az
    f["s_zoo"] = d["s_zoo"].to_numpy()
    for k in (6, 30, 180):
        f[f"mom{k}"] = np.r_[np.full(k, np.nan), lc[k:] - lc[:-k]] / (sn * np.sqrt(k))
    for k in (20, 100):
        f[f"emadev{k}"] = (lc - _ema(lc, k)) / sn
        hh = pl.Series(hi).rolling_max(k).to_numpy()
        ll = pl.Series(lo).rolling_min(k).to_numpy()
        f[f"donch{k}"] = (c - (hh + ll) / 2) / np.maximum(hh - ll, 1e-12)
    f["lvr"] = np.log(sn / S.ewma_sigma(d["ret"].to_numpy(), 0.99))
    return f


def rolling_z(x: np.ndarray, w: int = 250) -> np.ndarray:
    s = pl.Series(x)
    m, sd = s.rolling_mean(w, min_samples=w // 2).to_numpy(), s.rolling_std(w, min_samples=w // 2).to_numpy()
    return (x - m) / np.where(sd > 0, sd, np.nan)


def rank_gauss_cols(Xtr: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([H.rank_gauss(Xtr[:, j], X[:, j]) for j in range(X.shape[1])])


# ====================================================================================================== calibration
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit_cal(kind: str, p: np.ndarray, y: np.ndarray):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    p = np.clip(p, 1e-6, 1 - 1e-6)
    if kind == "none":
        return lambda q: np.clip(q, 1e-6, 1 - 1e-6)
    if kind == "platt":
        lr = LogisticRegression(C=1e4).fit(_logit(p)[:, None], y)
        return lambda q: lr.predict_proba(_logit(q)[:, None])[:, 1]
    if kind == "beta":
        F = lambda q: np.c_[np.log(np.clip(q, 1e-6, 1)), -np.log(np.clip(1 - q, 1e-6, 1))]
        lr = LogisticRegression(C=1e4).fit(F(p), y)
        return lambda q: lr.predict_proba(F(q))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
    return lambda q: iso.predict(np.clip(q, 1e-6, 1 - 1e-6))


def choose_calibrator(p: np.ndarray, y: np.ndarray) -> tuple[str, object, dict]:
    """Cross-fitted (2 contiguous halves) log loss of each calibrator on the inner-validation predictions; the winner is
    refitted on all inner-validation rows."""
    n = len(p)
    h = n // 2
    scores = {}
    for k in ("none", "platt", "isotonic", "beta"):
        try:
            a = _fit_cal(k, p[:h], y[:h])(p[h:])
            b = _fit_cal(k, p[h:], y[h:])(p[:h])
            scores[k] = float(np.mean(np.r_[H.log_loss(b, y[:h]), H.log_loss(a, y[h:])]))
        except Exception:
            scores[k] = float("inf")
    best = min(scores, key=scores.get)
    return best, _fit_cal(best, p, y), scores


# ====================================================================================================== models
class MNLQ5:
    def fit(self, X, yc):
        from sklearn.linear_model import LogisticRegression

        self.edges = np.quantile(yc, [0.2, 0.4, 0.6, 0.8])
        cls = np.searchsorted(self.edges, yc)
        lo = np.r_[-np.inf, self.edges]
        hi = np.r_[self.edges, np.inf]
        self.w_up = np.array([1.0 if l >= 0 else (0.0 if h <= 0 else float(np.mean(yc[(cls == k)] > 0))) for k, (l, h) in enumerate(zip(lo, hi))])
        self.lr = LogisticRegression(C=1.0, max_iter=500).fit(X, cls)
        return self

    def p_up(self, X):
        P = self.lr.predict_proba(X)
        w = self.w_up[self.lr.classes_]
        return P @ w


class QRLin:
    QS = np.linspace(0.1, 0.9, 9)

    def fit(self, X, yc, seed=SEED):
        import statsmodels.api as sm

        rng = np.random.default_rng(seed)
        idx = rng.choice(len(yc), size=min(20000, len(yc)), replace=False)
        Xc = sm.add_constant(X[idx], has_constant="add")
        self.B = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for q in self.QS:
                self.B.append(sm.QuantReg(yc[idx], Xc).fit(q=q, max_iter=2000).params)
        self.B = np.array(self.B)
        return self

    def p_up(self, X):
        import statsmodels.api as sm

        Q = sm.add_constant(X, has_constant="add") @ self.B.T
        Q = np.sort(Q, axis=1)
        return np.array([1.0 - np.interp(0.0, q, self.QS, left=0.05, right=0.95) for q in Q])


class HGBT:
    """Distributional HistGB: mean and log-variance of the vol-unit target return, Student-t predictive."""

    def fit(self, X, yc):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=200, random_state=SEED).fit(X, yc)
        e = yc - self.m.predict(X)
        self.v = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=100, random_state=SEED).fit(X, np.log(e * e + 1e-6))
        fv = np.exp(self.v.predict(X))
        self.c = float(np.mean(e * e) / np.mean(fv))
        u = e / np.sqrt(self.c * fv)
        self.nu = max(float(stats.t.fit(u, floc=0)[0]), 3.0) if len(u) > 50 else 5.0
        return self

    def dist(self, X):
        m = self.m.predict(X)
        var = self.c * np.exp(self.v.predict(X))
        sc = np.sqrt(var * (self.nu - 2) / self.nu)
        return m, sc

    def p_up(self, X):
        m, sc = self.dist(X)
        return 1.0 - stats.t.cdf(-m / sc, self.nu)


def _sk(model: str, hp, nf: int, n: int):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer
    from sklearn.svm import LinearSVC

    if model == "LOGIT-L2":
        return LogisticRegression(C=hp, max_iter=1000)
    if model == "LOGIT-L1":
        return LogisticRegression(penalty="l1", solver="liblinear", C=hp, max_iter=1000)
    if model == "LOGIT-EN":
        return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=hp, max_iter=300)
    if model == "LDA":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if model == "QDA":
        return QuadraticDiscriminantAnalysis(reg_param=0.5)
    if model == "GNB":
        return GaussianNB()
    if model == "KNN":
        return KNeighborsClassifier(n_neighbors=200)
    if model == "LINSVM":
        return LinearSVC(C=0.1, max_iter=5000)
    if model == "RBF":
        return make_pipeline(Nystroem(gamma=1.0 / nf, n_components=200, random_state=SEED), LogisticRegression(C=hp, max_iter=1000))
    if model == "GAM":
        return make_pipeline(SplineTransformer(n_knots=5, degree=3), LogisticRegression(C=hp, max_iter=1000))
    if model == "RF":
        return RandomForestClassifier(100, max_depth=6, min_samples_leaf=200, max_samples=min(20000, n), n_jobs=1, random_state=SEED)
    if model == "ET":
        return ExtraTreesClassifier(100, max_depth=6, min_samples_leaf=200, bootstrap=True, max_samples=min(20000, n), n_jobs=1, random_state=SEED)
    if model == "HGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=hp, early_stopping=False, random_state=SEED)
    if model == "LGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(num_leaves=7, max_depth=3, learning_rate=0.03, n_estimators=hp, n_jobs=1, verbose=-1, random_state=SEED)
    if model == "XGB":
        from xgboost import XGBClassifier

        return XGBClassifier(max_depth=3, learning_rate=0.03, n_estimators=hp, tree_method="hist", n_jobs=1, random_state=SEED,
                             eval_metric="logloss")
    raise KeyError(model)


def _proba(est, X) -> np.ndarray:
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    return special.expit(est.decision_function(X))


def fit_cell(model: str, Xi: np.ndarray, yi: np.ndarray, yci: np.ndarray, Xv: np.ndarray, yv: np.ndarray,
             Xf: np.ndarray, yf: np.ndarray, ycf: np.ndarray, Xt: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Inner fit on (Xi, yi) -> hyperparameters + inner-validation probabilities; final fit on (Xf, yf) -> test
    probabilities. Returns (p_val, p_test, info)."""
    nf = Xi.shape[1]
    info: dict = {}
    rng = np.random.default_rng(SEED)
    if model in ("MNL-Q5", "QR-LIN", "HGB-T"):
        cls = {"MNL-Q5": MNLQ5, "QR-LIN": QRLin, "HGB-T": HGBT}[model]
        pv = cls().fit(Xi, yci).p_up(Xv)
        fin = cls().fit(Xf, ycf)
        info = {"nu": getattr(fin, "nu", None)}
        return pv, fin.p_up(Xt), info
    if model == "KNN":
        sub = lambda n: rng.choice(n, size=min(30000, n), replace=False)
        a = sub(len(yi))
        pv = _proba(_sk(model, None, nf, len(yi)).fit(Xi[a], yi[a]), Xv)
        b = sub(len(yf))
        return pv, _proba(_sk(model, None, nf, len(yf)).fit(Xf[b], yf[b]), Xt), info
    if model in ("LOGIT-L2", "LOGIT-L1", "LOGIT-EN", "RBF", "GAM"):
        best, bl, pv = None, np.inf, None
        for C in C_GRID:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = _proba(_sk(model, C, nf, len(yi)).fit(Xi, yi), Xv)
            l = float(np.mean(H.log_loss(p, yv)))
            if l < bl:
                best, bl, pv = C, l, p
        info["C"] = best
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pv, _proba(_sk(model, best, nf, len(yf)).fit(Xf, yf), Xt), info
    if model in ("HGB", "LGBM", "XGB"):
        nmax = 300
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model == "HGB":
                est = _sk(model, nmax, nf, len(yi)).fit(Xi, yi)
                ll = [float(np.mean(H.log_loss(p[:, 1], yv))) for p in est.staged_predict_proba(Xv)]
                best = int(np.argmin(ll)) + 1
                pv = list(est.staged_predict_proba(Xv))[best - 1][:, 1]
            elif model == "LGBM":
                est = _sk(model, nmax, nf, len(yi)).fit(Xi, yi, eval_set=[(Xv, yv)], eval_metric="binary_logloss")
                ll = est.evals_result_["valid_0"]["binary_logloss"]
                best = int(np.argmin(ll)) + 1
                pv = est.predict_proba(Xv, num_iteration=best)[:, 1]
            else:
                est = _sk(model, nmax, nf, len(yi)).fit(Xi, yi, eval_set=[(Xv, yv)], verbose=False)
                ll = est.evals_result()["validation_0"]["logloss"]
                best = int(np.argmin(ll)) + 1
                pv = est.predict_proba(Xv, iteration_range=(0, best))[:, 1]
            best = max(best, 20)
            info["n_iter"] = best
            return pv, _proba(_sk(model, best, nf, len(yf)).fit(Xf, yf), Xt), info
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pv = _proba(_sk(model, None, nf, len(yi)).fit(Xi, yi), Xv)
        return pv, _proba(_sk(model, None, nf, len(yf)).fit(Xf, yf), Xt), info


# ====================================================================================================== runner
def _rows_frame(rows: list) -> pl.DataFrame:
    """Compact assembly of the per-cell row blocks (numpy concat, categorical strings, float32) - the earlier per-block
    DataFrame + concat path exceeded the 600 MB cap on the largest series (BTCUSDT 4h)."""
    n = np.array([len(r[2]) for r in rows])

    def cat(name, vals):
        u = sorted(set(vals))
        m = {v: i for i, v in enumerate(u)}
        codes = np.repeat(np.array([m[v] for v in vals], np.uint32), n)
        return pl.Series(name, codes).replace_strict(list(range(len(u))), u, return_dtype=pl.String).cast(pl.Categorical)
    return pl.DataFrame([
        cat("group", [r[0]["group"] for r in rows]), cat("sym", [r[0]["sym"] for r in rows]), cat("target", [r[0]["target"] for r in rows]),
        cat("fold", [r[0]["fold"] for r in rows]), cat("segment", [r[0]["segment"] for r in rows]), cat("cell", [r[1] for r in rows]),
        pl.Series("row", np.concatenate([r[2] for r in rows]).astype(np.int64)),
        pl.Series("label_ms", np.concatenate([r[3] for r in rows]).astype(np.int64)),
        pl.Series("y", np.concatenate([r[4] for r in rows]).astype(np.float32)),
        pl.Series("p_raw", np.concatenate([r[5] for r in rows]).astype(np.float32)),
        pl.Series("p_cal", np.concatenate([r[6] for r in rows]).astype(np.float32)),
        cat("cal", [r[7] for r in rows]),
    ])



def run(group: str, sym: str) -> None:
    fq = "4h" if group == "crypto_4h" else "1d"
    OUT.mkdir(parents=True, exist_ok=True)
    p_out = OUT / f"{sym}_{fq}_rows.parquet"
    if p_out.exists():
        print("skip (done)", sym, fq, flush=True)
        return
    t_start = time.time()
    d = D.load(sym, fq)
    with open(S.OUT / f"{sym}_{fq}.pkl", "rb") as fh:
        st1 = pickle.load(fh)
    F0 = base_features(d)
    names0 = list(F0)
    cms = d["close_ms"].to_numpy()
    lc = np.log(d["close"].to_numpy())
    sn = d["sigma_next"].to_numpy()
    T = len(cms)
    warm = np.isfinite(d["s_zoo"].to_numpy())
    rows, info = [], {"folds": [], "cells": {}, "features": names0 + ["lhar"] + list(STACK)}
    ys1 = S.H.TARGETS["sign_next"].fn({"fwd_ret": d["fwd_ret"].to_numpy(), "sigma_next": sn})
    for tname, h in TARGETS.items():
        fwd = np.full(T, np.nan)
        fwd[: T - h] = lc[h:] - lc[: T - h]
        yc = fwd / (sn * np.sqrt(h))
        y = np.where(np.isfinite(fwd), (fwd > 0).astype(float), np.nan)
        label_ms = np.r_[cms[h:], np.full(h, np.iinfo(np.int64).max)]
        folds = H.walk_forward(label_ms, S.TEST_STARTS[group], horizon=h, embargo=S.EMBARGO, min_train=S.MIN_TRAIN[fq])
        for f in folds:
            st_msar = st1["full"].get(("R-MSAR1-z", f.name))
            st_t3 = st1["full"].get(("R-HMM-T3-z", f.name))
            if st_msar is None or st_t3 is None:
                info["folds"].append({"target": tname, "fold": f.name, "skipped": "no stage-1 fold"})
                continue
            har = S.har_mixture(d, fq, f.train[np.isfinite(ys1[f.train])], 5.0)
            nu = har.nu[:, 0]
            lhar = np.log(har.s[:, 0] ** 2 * nu / (nu - 2))
            state = st_t3["state"].astype(int)
            oh = np.column_stack([(state == k).astype(float) for k in range(3)])
            oh[state < 0] = np.nan
            Xall = np.column_stack([F0[k] for k in names0] + [lhar, st_msar["drift"].astype(float), oh])
            ok = warm & np.isfinite(Xall).all(1) & np.isfinite(y)
            tr = f.train[ok[f.train]]
            te = f.test[ok[f.test]]
            if len(tr) < S.MIN_TRAIN[fq] // 2 or len(te) == 0:
                info["folds"].append({"target": tname, "fold": f.name, "skipped": f"rows tr {len(tr)} te {len(te)}"})
                continue
            n_in = int(0.8 * len(tr))
            itr, iva = tr[: max(n_in - h, 10)], tr[n_in:]
            Xrz = np.column_stack([rolling_z(Xall[:, j]) if j < len(names0) + 2 else Xall[:, j] for j in range(Xall.shape[1])])
            Xrz = np.where(np.isfinite(Xrz), Xrz, 0.0)
            info["folds"].append({"target": tname, "fold": f.name, "segment": f.segment, "n_train": int(len(tr)), "n_test": int(len(te)),
                                  "train_end": datetime.fromtimestamp(int(label_ms[tr[-1]]) / 1000, UTC).isoformat()[:16]})
            base_p = float(np.mean(y[tr]))
            common = {"group": group, "sym": sym, "target": tname, "fold": f.name, "segment": f.segment}
            rows.append((common, "BASE", te, label_ms[te], y[te], np.full(len(te), base_p), np.full(len(te), base_p), "none"))
            Xrg_cache = {}
            t_f = time.time()
            for cid, model, tf in cells():
                nost = cid.endswith("nostack")
                cols = slice(0, len(names0) + 1) if nost else slice(None)
                if tf == "raw":
                    X = Xall[:, cols]
                elif tf == "rz":
                    X = Xrz[:, cols]
                else:
                    if "rg" not in Xrg_cache:
                        Xrg_cache["rg"] = rank_gauss_cols(Xall[tr], Xall)
                    X = Xrg_cache["rg"][:, cols]
                t0 = time.time()
                try:
                    pv, pt, ci = fit_cell(model, X[itr], y[itr], yc[itr], X[iva], y[iva], X[tr], y[tr], yc[tr], X[te])
                    cal, fn, sc = choose_calibrator(np.asarray(pv, float), y[iva])
                    pc = fn(np.asarray(pt, float))
                except MemoryError:
                    raise
                except Exception as e:
                    info["cells"].setdefault(cid, []).append({"target": tname, "fold": f.name, "error": f"{type(e).__name__}: {e}",
                                                              "trace": traceback.format_exc()[-600:]})
                    continue
                info["cells"].setdefault(cid, []).append({"target": tname, "fold": f.name, "secs": round(time.time() - t0, 2),
                                                          "cal": cal, "cal_scores": sc, **{k: v for k, v in ci.items() if v is not None}})
                rows.append((common, cid, te, label_ms[te], y[te], np.clip(np.asarray(pt, float), 1e-6, 1 - 1e-6), np.clip(pc, 1e-6, 1 - 1e-6), cal))
            print(f"  {sym} {fq} {tname} {f.name}: {len(te)} test rows, {time.time() - t_f:.0f}s", flush=True)
    out = _rows_frame(rows)
    del rows
    out.write_parquet(p_out)
    info["secs"] = time.time() - t_start
    with open(OUT / f"{sym}_{fq}_info.pkl", "wb") as fh:
        pickle.dump(info, fh)
    print(f"{sym} {fq} done in {info['secs']:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
