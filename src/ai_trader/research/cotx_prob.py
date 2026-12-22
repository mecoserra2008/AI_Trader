"""COTX Stage 3: probabilistic models on positioning (H-COTX-8) and walk-forward PCA of macro + positioning panels
(H-COTX-9). Ordered logit / probit, multinomial L2 logit, linear quantile regression, HGB and MLP challengers; scores
RPS / log score / pinball vs climatology, Diebold-Mariano with HAC on per-report-date loss differences, reliability.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cotx_prob
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ai_trader.research.cotx_data import CUTOFF, OUT
from ai_trader.research.cotx_stats import CLASSES, holm, lag_for

warnings.filterwarnings("ignore")
OWN = ["L", "D1", "D4", "HL"]
TAUS = (0.05, 0.25, 0.5, 0.75, 0.95)
YEARS = list(range(2016, 2027))
H_LIST = (5, 21)


# ------------------------------------------------------------------------------------------------------- features
def macro_weekly(dates: pd.Series) -> pd.DataFrame:
    m = pd.read_parquet(OUT / "macro_pit.parquet")
    m["TS"] = m.DGS10 - m.DGS3MO
    m["lVIX"] = np.log(m.VIXCLS)
    m["lDXY"] = np.log(m.DTWEXBGS)
    wk = m[m.index.day_of_week == 0]                           # Monday snapshots for the 156-week z
    z = {}
    for c in ("TS", "BAA10Y", "lVIX"):
        s = wk[c]
        z[c] = (s - s.rolling(156, min_periods=104).mean()) / s.rolling(156, min_periods=104).std()
    out = pd.DataFrame(index=pd.DatetimeIndex(dates.unique()).sort_values())
    d = out.index
    lag = d - pd.Timedelta(days=28)
    get = lambda c, ix: m[c].reindex(ix).to_numpy()  # noqa: E731
    for c in ("DGS3MO", "DGS2", "DGS10", "DFF", "BAA10Y", "T10YIE", "DFII10"):
        out[f"d4_{c}"] = get(c, d) - get(c, lag)
    out["d4_lDXY"] = get("lDXY", d) - get("lDXY", lag)
    out["d4_lVIX"] = get("lVIX", d) - get("lVIX", lag)
    for c in ("TS", "BAA10Y", "lVIX"):
        out[f"z_{c}"] = z[c].reindex(d, method="ffill").to_numpy()
    return out


MACRO_COLS = ["d4_DGS3MO", "d4_DGS2", "d4_DGS10", "d4_DFF", "d4_BAA10Y", "d4_T10YIE", "d4_DFII10", "d4_lDXY", "d4_lVIX",
              "z_TS", "z_BAA10Y", "z_lVIX"]


def bai_ng_k(X: np.ndarray, kmax: int = 6) -> int:
    T, N = X.shape
    U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    best, bk = np.inf, 1
    for k in range(1, min(kmax, N) + 1):
        F = U[:, :k] * s[:k]
        resid = X - X.mean(0) - F @ Vt[:k]
        V = (resid ** 2).sum() / (N * T)
        ic = math.log(V) + k * (N + T) / (N * T) * math.log(min(N, T))
        if ic < best:
            best, bk = ic, k
    return bk


class PCAFit:
    def __init__(self, X: np.ndarray, kmax: int = 6):
        self.mu = np.nanmean(X, 0)
        self.sd = np.nanstd(X, 0)
        self.sd[self.sd == 0] = 1.0
        Z = np.nan_to_num((X - self.mu) / self.sd)
        self.k = bai_ng_k(Z, kmax)
        _, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        self.V = Vt[: self.k].T
        self.evr = (s ** 2 / (s ** 2).sum())[: self.k]
        self.zm = Z.mean(0)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = np.nan_to_num((X - self.mu) / self.sd)
        return (Z - self.zm) @ self.V


def cluster_blocks(C: np.ndarray, cut: float = 0.5) -> np.ndarray:
    D = 1 - np.abs(C)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=cut, criterion="distance")


def vif_cond(X: np.ndarray) -> dict:
    X = X[np.all(np.isfinite(X), axis=1)]
    if len(X) < 50:
        return {}
    C = np.corrcoef(X, rowvar=False)
    try:
        v = np.diag(np.linalg.inv(C))
    except np.linalg.LinAlgError:
        v = np.full(C.shape[0], np.inf)
    return {"vif_max": float(np.max(v)), "vif_median": float(np.median(v)), "cond": float(np.linalg.cond(C))}


# ----------------------------------------------------------------------------------------------------------- models
def tercile_cut(y: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(y, 1 / 3)), float(np.quantile(y, 2 / 3))


def to_bucket(y: np.ndarray, c: tuple[float, float]) -> np.ndarray:
    return np.where(y <= c[0], 0, np.where(y <= c[1], 1, 2))


def rps(P: np.ndarray, b: np.ndarray) -> np.ndarray:
    O = np.zeros_like(P)
    O[np.arange(len(b)), b] = 1
    return ((np.cumsum(P, 1) - np.cumsum(O, 1)) ** 2)[:, :2].sum(1) / 2


def logs(P: np.ndarray, b: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(b)), b], 1e-6, 1))


def pinball(Q: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros(len(y))
    for j, t in enumerate(TAUS):
        u = y - Q[:, j]
        out += np.maximum(t * u, (t - 1) * u)
    return out


def standardize(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[sd == 0] = 1
    return np.nan_to_num((Xtr - mu) / sd), np.nan_to_num((Xte - mu) / sd)


def fit_predict(kind: str, Xtr: np.ndarray, btr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    if kind in ("ologit", "oprobit"):
        from statsmodels.miscmodels.ordinal_model import OrderedModel

        m = OrderedModel(btr, Xtr, distr="logit" if kind == "ologit" else "probit").fit(method="bfgs", disp=False, maxiter=200)
        return np.asarray(m.predict(Xte))
    if kind == "mlogit":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=1.0, max_iter=500).fit(Xtr, btr).predict_proba(Xte)
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_depth=3, max_iter=200, l2_regularization=1.0, learning_rate=0.05,
                                              random_state=0).fit(Xtr, btr).predict_proba(Xte)
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-2, max_iter=300, early_stopping=True, random_state=0).fit(Xtr, btr).predict_proba(Xte)
    raise ValueError(kind)


def qr_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    A, B = sm.add_constant(Xtr, has_constant="add"), sm.add_constant(Xte, has_constant="add")
    Q = np.column_stack([B @ sm.QuantReg(ytr, A).fit(q=t, max_iter=3000).params for t in TAUS])
    return np.sort(Q, axis=1)


def dm(loss_model: np.ndarray, loss_ref: np.ndarray, dates: np.ndarray, h: int) -> dict:
    d = pd.Series(loss_ref - loss_model, index=dates).groupby(level=0).mean().sort_index()
    if len(d) < 20:
        return {"n_dates": int(len(d))}
    r = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": math.ceil(h / 5) + 1})
    t = float(r.tvalues[0])
    return {"n_dates": int(len(d)), "mean_gain": float(d.mean()), "t": t, "p_one_sided": float(stats.norm.sf(t)),
            "skill": float(d.mean() / np.mean(loss_ref)) if np.mean(loss_ref) else np.nan}


def reliability(p_top: np.ndarray, top: np.ndarray, bins: int = 10) -> dict:
    ok = np.isfinite(p_top)
    p_top, top = p_top[ok], top[ok]
    if len(p_top) < 100:
        return {}
    q = np.quantile(p_top, np.linspace(0, 1, bins + 1))
    ix = np.clip(np.searchsorted(q, p_top, side="right") - 1, 0, bins - 1)
    ece, rows = 0.0, []
    for b in range(bins):
        m = ix == b
        if m.sum():
            rows.append([float(p_top[m].mean()), float(top[m].mean()), int(m.sum())])
            ece += m.mean() * abs(p_top[m].mean() - top[m].mean())
    slope = sm.OLS(top.astype(float), sm.add_constant(p_top)).fit().params[1] if p_top.std() > 0 else np.nan
    return {"ece": float(ece), "slope": float(slope), "bins": rows}


# --------------------------------------------------------------------------------------------------- walk-forward
def wf_run(df: pd.DataFrame, h: int, feats: list[str], models: list[str], qr: bool = True,
           extra: callable | None = None) -> dict:
    """Expanding walk-forward by calendar year; returns per-row predictions for each model and climatology."""
    rows = []
    for yr in YEARS:
        y0 = pd.Timestamp(f"{yr}-01-01")
        tr = df[(df[f"exit{h}"] < y0) & (df.report >= "2006-06-01")]
        te = df[(df.entry >= y0) & (df.entry < pd.Timestamp(f"{yr + 1}-01-01"))]
        if extra is not None:
            tr, te, fcols = extra(tr, te, yr)
        else:
            fcols = feats
        tr = tr.dropna(subset=[f"y{h}", *fcols])
        te = te.dropna(subset=[f"y{h}", *fcols])
        te = te[te[f"seg{h}"] != "purged"]
        if len(tr) < 500 or te.empty:
            continue
        ytr, yte = tr[f"y{h}"].to_numpy(float), te[f"y{h}"].to_numpy(float)
        cut = tercile_cut(ytr)
        btr, bte = to_bucket(ytr, cut), to_bucket(yte, cut)
        Xtr, Xte = standardize(tr[fcols].to_numpy(float), te[fcols].to_numpy(float))
        clim = np.bincount(btr, minlength=3) / len(btr)
        rec = {"date": te.report.to_numpy(), "seg": te[f"seg{h}"].to_numpy(), "cls": te.cls.to_numpy(), "b": bte, "y": yte,
               "P_clim": np.tile(clim, (len(te), 1)), "Q_clim": np.tile(np.quantile(ytr, TAUS), (len(te), 1))}
        for mk in models:
            try:
                P = fit_predict(mk, Xtr, btr, Xte)
                rec[f"P_{mk}"] = P
                if mk == "ologit":
                    from sklearn.isotonic import IsotonicRegression

                    Ptr = fit_predict(mk, Xtr, btr, Xtr)
                    iso = IsotonicRegression(out_of_bounds="clip").fit(Ptr[:, 2], (btr == 2).astype(float))
                    rec["ptop_iso"] = iso.predict(P[:, 2])
            except Exception as e:  # noqa: BLE001
                print("fit fail", mk, yr, str(e)[:80], flush=True)
        if qr:
            try:
                rec["Q_qr"] = qr_predict(Xtr, ytr, Xte)
            except Exception as e:  # noqa: BLE001
                print("qr fail", yr, str(e)[:80], flush=True)
        rows.append(rec)
    out = {}
    if not rows:
        return out
    keys = set.intersection(*[set(r) for r in rows])
    for k in keys:
        out[k] = np.concatenate([r[k] for r in rows])
    return out


def score(pred: dict, h: int, ref: str = "clim", ref_q: str = "Q_clim") -> dict:
    res = {}
    if not pred:
        return res
    for seg_name, m in (("WF", pred["seg"] == "llm_in_sample"), ("HO", pred["seg"] == "clean_holdout")):
        b, y, d = pred["b"][m], pred["y"][m], pred["date"][m]
        r = {"n": int(m.sum())}
        if m.sum() < 30:
            res[seg_name] = r
            continue
        Pref = pred[f"P_{ref}"][m] if f"P_{ref}" in pred else pred["P_clim"][m]
        for k in pred:
            if k.startswith("P_") and k != f"P_{ref}":
                P = pred[k][m]
                r[k[2:]] = {"rps": float(rps(P, b).mean()), "logscore": float(logs(P, b).mean()),
                            "dm_rps": dm(rps(P, b), rps(Pref, b), d, h), "dm_log": dm(logs(P, b), logs(Pref, b), d, h),
                            "reliability_top": reliability(P[:, 2], (b == 2).astype(int))}
        r["ref_rps"] = float(rps(Pref, b).mean())
        if "ptop_iso" in pred:
            r["ologit_isotonic_reliability_top"] = reliability(pred["ptop_iso"][m], (b == 2).astype(int))
        for k in pred:
            if k.startswith("Q_") and k != ref_q:
                Q = pred[k][m]
                r[k] = {"pinball": float(pinball(Q, y).mean()), "dm": dm(pinball(Q, y), pinball(pred[ref_q][m], y), d, h),
                        "coverage": [float((y <= Q[:, j]).mean()) for j in range(len(TAUS))]}
        r["ref_pinball"] = float(pinball(pred[ref_q][m], y).mean())
        res[seg_name] = r
    return res


# ----------------------------------------------------------------------------------------------------------- H-8 / H-9
def run() -> dict:
    p = pd.read_parquet(OUT / "panel.parquet")
    p = p[p.cls != "crypto"].copy()
    R = {"H8": {}, "H9": {}, "H9_diag": {}}
    # ---------------- H-COTX-8 pooled + per class
    for h in H_LIST:
        pred = wf_run(p, h, OWN, ["ologit", "oprobit", "mlogit", "hgb", "mlp"])
        R["H8"][f"all|h{h}"] = score(pred, h)
        # residual distribution of the median QR (full IS fit, info)
        is_ = p[p[f"seg{h}"] == "llm_in_sample"].dropna(subset=[f"y{h}", *OWN])
        q = sm.QuantReg(is_[f"y{h}"].to_numpy(), sm.add_constant(is_[OWN].to_numpy())).fit(q=0.5)
        e = is_[f"y{h}"].to_numpy() - q.predict(sm.add_constant(is_[OWN].to_numpy()))
        sub = np.random.default_rng(0).choice(e, min(6000, len(e)), replace=False)
        R["H8"][f"all|h{h}"]["median_qr_IS"] = {"coef": dict(zip(["const", *OWN], map(float, q.params))),
                                                "t": dict(zip(["const", *OWN], map(float, q.tvalues))),
                                                "resid_t_df": float(stats.t.fit(sub)[0])}
        # quantile slopes (IS, full) for the tails story
        tails = {}
        for t in TAUS:
            qq = sm.QuantReg(is_[f"y{h}"].to_numpy(), sm.add_constant(is_[OWN].to_numpy())).fit(q=t, max_iter=3000)
            tails[str(t)] = {nm: (float(qq.params[i + 1]), float(qq.tvalues[i + 1])) for i, nm in enumerate(OWN)}
        R["H8"][f"all|h{h}"]["quantile_slopes_IS"] = tails
        for c in CLASSES:
            pc = wf_run(p[p.cls == c], h, OWN, ["ologit"])
            R["H8"][f"{c}|h{h}"] = score(pc, h)
        print("H8", h, flush=True)

    # ---------------- H-COTX-9 macro + positioning PCA
    mw = macro_weekly(p.entry)
    p = p.merge(mw, left_on="entry", right_index=True, how="left")
    pos_wide = p.pivot_table(index="report", columns="ticker", values="L")
    tickers = list(pos_wide.columns)

    def make_extra(mode: str):
        def extra(tr, te, yr):
            y0 = pd.Timestamp(f"{yr}-01-01")
            # PCA fitted on training-window DATES only (report dates whose rows are in the training set)
            trd = tr.report.unique()
            Mtr = tr.drop_duplicates("report")[["report", *MACRO_COLS]].set_index("report")
            mp = PCAFit(Mtr[MACRO_COLS].to_numpy(float))
            Ptr = pos_wide.reindex(trd).fillna(0.0)
            pp = PCAFit(Ptr.to_numpy(float))
            tr, te = tr.copy(), te.copy()
            for df_ in (tr, te):
                Mx = mp.transform(df_[MACRO_COLS].to_numpy(float))
                for j in range(mp.k):
                    df_[f"MPC{j + 1}"] = Mx[:, j]
                Px = pp.transform(pos_wide.reindex(df_.report.unique()).fillna(0.0).reindex(df_.report).to_numpy(float))
                for j in range(pp.k):
                    df_[f"PPC{j + 1}"] = Px[:, j]
                df_["MPC1xL"] = df_["MPC1"] * df_.L
                df_["MPC2xL"] = (df_["MPC2"] if mp.k > 1 else 0.0) * df_.L
                df_["PPC1xL"] = df_["PPC1"] * df_.L
            mcols = [f"MPC{j + 1}" for j in range(mp.k)]
            pcols = [f"PPC{j + 1}" for j in range(pp.k)]
            R["H9_diag"].setdefault(f"{mode}|{yr}", {"k_macro": mp.k, "k_pos": pp.k, "evr_macro": mp.evr.round(3).tolist(),
                                                      "evr_pos": pp.evr.round(3).tolist()})
            if mode == "MACRO":
                return tr, te, mcols
            if mode == "POSPC":
                return tr, te, pcols
            if mode == "OWN+M":
                return tr, te, OWN + mcols
            if mode == "OWN+M+P":
                return tr, te, OWN + mcols + pcols
            if mode == "OWN+M+P+INT":
                return tr, te, OWN + mcols + pcols + ["MPC1xL", "MPC2xL", "PPC1xL"]
            if mode == "CLUST":
                comb = pd.concat([tr.drop_duplicates("report").set_index("report")[MACRO_COLS],
                                  pos_wide.reindex(trd).fillna(0.0)], axis=1).dropna()
                C = np.corrcoef(comb.to_numpy(float), rowvar=False)
                C = np.nan_to_num(C)
                lab = cluster_blocks(C)
                cols = list(comb.columns)
                ccols = []
                Wd = pos_wide.copy()
                for g in np.unique(lab):
                    mem = [cols[i] for i in range(len(cols)) if lab[i] == g]
                    Xg = comb[mem].to_numpy(float)
                    mu, sd = Xg.mean(0), Xg.std(0)
                    sd[sd == 0] = 1
                    _, _, Vt = np.linalg.svd((Xg - mu) / sd, full_matrices=False)
                    v = Vt[0]
                    nm = f"CL{g}"
                    for df_ in (tr, te):
                        mm = [c for c in mem if c in MACRO_COLS]
                        pm = [c for c in mem if c not in MACRO_COLS]
                        parts = []
                        if mm:
                            parts.append(df_[mm].to_numpy(float))
                        if pm:
                            parts.append(Wd.reindex(df_.report)[pm].fillna(0.0).to_numpy(float))
                        Xd = np.column_stack(parts)
                        df_[nm] = np.nan_to_num((Xd - mu) / sd) @ v
                    ccols.append(nm)
                if yr in (2016, 2026):
                    R["H9_diag"][f"CLUST|{yr}"] = {"n_vars": len(cols), "n_clusters": int(len(np.unique(lab))),
                                                   "before": vif_cond(comb.to_numpy(float)),
                                                   "after": vif_cond(tr.drop_duplicates("report")[ccols].to_numpy(float))}
                return tr, te, OWN + ccols
            raise ValueError(mode)
        return extra

    for h in H_LIST:
        base = wf_run(p, h, OWN, ["ologit", "hgb", "mlp"])
        R["H9"][f"OWN|h{h}"] = score(base, h)
        for mode in ("MACRO", "POSPC", "OWN+M", "OWN+M+P", "OWN+M+P+INT", "CLUST"):
            models = ["ologit", "hgb", "mlp"] if mode == "OWN+M+P+INT" else ["ologit"]
            pr = wf_run(p, h, OWN, models, extra=make_extra(mode))
            sc = score(pr, h)
            # direct comparison vs OWN on the common rows (same order: same test rows when features are complete)
            cmp = {}
            if pr and base and len(pr["y"]) == len(base["y"]):
                for seg_name, m in (("WF", pr["seg"] == "llm_in_sample"), ("HO", pr["seg"] == "clean_holdout")):
                    if m.sum() < 30:
                        continue
                    b, y, d = pr["b"][m], pr["y"][m], pr["date"][m]
                    cmp[seg_name] = {"ologit_rps_vs_OWN": dm(rps(pr["P_ologit"][m], b), rps(base["P_ologit"][m], b), d, h),
                                     "qr_pinball_vs_OWN": dm(pinball(pr["Q_qr"][m], y), pinball(base["Q_qr"][m], y), d, h)}
            else:
                cmp["note"] = f"row mismatch {len(pr.get('y', []))} vs {len(base.get('y', []))}"
            sc["vs_OWN"] = cmp
            R["H9"][f"{mode}|h{h}"] = sc
            print("H9", mode, h, flush=True)
    (OUT / "stage3.json").write_text(json.dumps(R, indent=1, default=float))
    return R


if __name__ == "__main__":
    run()
