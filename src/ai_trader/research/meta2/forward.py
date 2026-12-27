"""META2 forward test (D-META2-1..7): META's frozen M2 model, its predictors and the registry priors scored on the ids first
tested after META's cutoff."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.meta2.common import B_BOOT, META_BASE_RATE, META_RESULTS, SEED, cluster_boot, meta, wilson

CHARTER_TABLE = {"direction": 0.05, "vol_risk": 0.18, "relative_value": 0.15, "cost_exec": 0.08}
CHARTER_EXTERNAL = 0.03
META_CAL = (-1.36, 1.23)  # META section 7: logit Y = a + b logit(prior)
H9_KEYS = ["C", "persistent", "payer", "source_external", "turnover_high", "breadth_nonsingle"]


# ---------------------------------------------------------------------------------------------------------- frozen M2
def fit_m2(S_old: pd.DataFrame) -> dict:
    """Refit META's M2 on S_old exactly as META did (L2, C = 1, lbfgs) and keep the intercept and C's moments."""
    from sklearn.linear_model import LogisticRegression

    M = meta()
    d = S_old.reset_index(drop=True)
    X, names = M.design(d, "M2")
    y = d["y_strict"].to_numpy(int)
    m = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5000).fit(X, y)
    return {"names": names, "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
            "c_mean": float(d["complexity"].mean()), "c_sd": float(d["complexity"].std(ddof=0) or 1.0), "n": int(len(d))}


def check_reproduction(fit: dict, path=META_RESULTS) -> dict:
    """Max |difference| between the refit and META's committed M2 point estimates."""
    ref = json.loads(path.read_text(encoding="utf-8"))["models"]["M2"]["coef"]
    diffs = {k: abs(fit["coef"][i] - ref[k]["est"]) for i, k in enumerate(fit["names"])}
    return {"max_abs_diff": max(diffs.values()), "n_ref": json.loads(path.read_text(encoding="utf-8"))["n_S"],
            "n_refit": fit["n"]}


def design_frozen(df: pd.DataFrame, fit: dict) -> np.ndarray:
    """M2 design on new rows with C standardised by S_old's moments (frozen)."""
    X, names = meta().design(df.reset_index(drop=True), "M2")
    assert names == fit["names"]
    X = X.copy()
    X[:, names.index("C")] = (df["complexity"].to_numpy(float) - fit["c_mean"]) / fit["c_sd"]
    return X


def predict_frozen(df: pd.DataFrame, fit: dict) -> np.ndarray:
    z = fit["intercept"] + design_frozen(df, fit) @ np.asarray(fit["coef"])
    return 1 / (1 + np.exp(-z))


def charter_forecast(df: pd.DataFrame) -> np.ndarray:
    p = df["target"].map(CHARTER_TABLE).fillna(META_BASE_RATE).to_numpy(float).copy()
    ext = df["source"].isin(["practitioner_social", "external_strategy"]).to_numpy()
    p[ext] = CHARTER_EXTERNAL
    return p


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan


def forecast_scores(df: pd.DataFrame, pcol: str, y: str = "y_strict", B: int = B_BOOT, seed: int = SEED) -> dict:
    """AUC (cluster bootstrap, p = share of draws <= 0.5), calibration in the large, Brier skill vs META's base rate."""
    d = df[df[y].notna()].reset_index(drop=True)
    yy, p = d[y].to_numpy(int), d[pcol].to_numpy(float)
    auc = _auc(yy, p)
    brier = float(np.mean((p - yy) ** 2))
    brier0 = float(np.mean((META_BASE_RATE - yy) ** 2))
    brier_own = float(np.mean((yy.mean() - yy) ** 2))
    a_draws = cluster_boot(d, lambda g: _auc(g[y].to_numpy(int), g[pcol].to_numpy(float)), B, seed)
    g_draws = cluster_boot(d, lambda g: float(g[pcol].mean() - g[y].mean()), B, seed + 1)
    s_draws = cluster_boot(d, lambda g: 1 - np.mean((g[pcol] - g[y]) ** 2) / np.mean((META_BASE_RATE - g[y]) ** 2), B, seed + 2)
    a_ok = a_draws[np.isfinite(a_draws)]
    return {"n": int(len(d)), "clusters": int(d["cluster"].nunique()), "rate": float(yy.mean()), "mean_pred": float(p.mean()),
            "auc": auc, "auc_lo": float(np.percentile(a_ok, 2.5)) if len(a_ok) else np.nan,
            "auc_hi": float(np.percentile(a_ok, 97.5)) if len(a_ok) else np.nan,
            "p_auc_le_half": float(np.mean(a_ok <= 0.5)) if len(a_ok) else np.nan,
            "cal_gap": float(p.mean() - yy.mean()), "cal_gap_lo": float(np.nanpercentile(g_draws, 2.5)),
            "cal_gap_hi": float(np.nanpercentile(g_draws, 97.5)),
            "brier": brier, "brier_meta_base": brier0, "brier_own_base": brier_own,
            "brier_skill_vs_meta_base": float(1 - brier / brier0),
            "brier_skill_vs_meta_base_lo": float(np.nanpercentile(s_draws, 2.5)),
            "brier_skill_vs_meta_base_hi": float(np.nanpercentile(s_draws, 97.5))}


def classify_m2(sc: dict) -> str:
    if not np.isfinite(sc["p_auc_le_half"]) or sc["p_auc_le_half"] >= 0.05:
        return "FAILS"
    return "PREDICTS" if sc["brier_skill_vs_meta_base"] > 0 else "RANKS-ONLY"


def h9_signs(S_old: pd.DataFrame, S_new: pd.DataFrame) -> dict:
    M = meta()
    out = {}
    for part, d in (("old", S_old), ("new", S_new)):
        d = d.reset_index(drop=True)
        X, names = M.design(d, "M2")
        out[part] = dict(zip(names, M.fit_l2(X, d["y_strict"].to_numpy(int)).tolist()))
    out["agree"] = {k: bool(np.sign(out["old"][k]) == np.sign(out["new"][k])) for k in H9_KEYS}
    out["n_agree"] = int(sum(out["agree"].values()))
    return out


def refit_m2_boot(S_new: pd.DataFrame, B: int = 500) -> dict:
    """M2 refit on S_new with the family-cluster bootstrap (information; few clusters)."""
    b = meta().cluster_boot(S_new, "M2", "y_strict", B=B, seed=SEED)
    return {k: v for k, v in b.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------------------------------- predictor tests
PREDICTORS = {
    # name: (column builder, level A, level B, META direction: +1 = A survives more than B; subset filter)
    "persistence": (lambda d: d["persistence"], "persistent", "near_martingale", +1, None),
    "payer": (lambda d: d["mechanism"], "payer", "pattern", +1, lambda d: d["turnover"] != "na"),
    "external": (lambda d: np.where(d["source"].isin(["practitioner_social", "external_strategy"]), "external", "rest"),
                 "external", "rest", -1, None),
    "complexity": (lambda d: np.where(d["complexity_tier"] == "low", "low", "mid_high"), "mid_high", "low", +1, None),
    "stage": (lambda d: d["stage2"], "measure", "monetise", +1, None),
}


def _diff(d: pd.DataFrame, a: str, b: str, y: str) -> float:
    ga, gb = d[d["_lev"] == a], d[d["_lev"] == b]
    if len(ga) == 0 or len(gb) == 0:
        return np.nan
    return float(ga[y].mean() - gb[y].mean())


def classify_predictor(est: float, p_dir: float, p_opp: float, direction: int, testable: bool) -> str:
    if not testable:
        return "UNTESTABLE"
    if not np.isfinite(est):
        return "UNTESTABLE"
    if np.sign(est) == direction and est != 0:
        return "HOLDS" if p_dir < 0.05 else "CONSISTENT"
    return "REVERSED" if p_opp < 0.05 else "FLAT"


def predictor_test(df: pd.DataFrame, name: str, B: int = B_BOOT, seed: int = SEED) -> dict:
    """The block's forward classification for one predictor on a sample (S_new primary)."""
    build, a, b, direction, sub = PREDICTORS[name]
    d = df.copy()
    if sub is not None:
        d = d[sub(d)]
    d["_lev"] = build(d)
    out = {"predictor": name, "level_a": a, "level_b": b, "meta_direction": direction}
    for y in ("y_strict", "y_soft"):
        dy = d[d[y].notna()].reset_index(drop=True)
        levels = {}
        for lev, g in dy.groupby("_lev"):
            k, n = int(g[y].sum()), len(g)
            levels[str(lev)] = {"n": n, "k": k, "rate": wilson(k, n), "clusters": int(g["cluster"].nunique())}
        est = _diff(dy, a, b, y)
        draws = cluster_boot(dy, lambda g: _diff(g, a, b, y), B, seed)
        ok = draws[np.isfinite(draws)]
        if direction > 0:
            p_dir, p_opp = float(np.mean(ok <= 0)), float(np.mean(ok >= 0))
        else:
            p_dir, p_opp = float(np.mean(ok >= 0)), float(np.mean(ok <= 0))
        la, lb = levels.get(a, {"n": 0, "clusters": 0}), levels.get(b, {"n": 0, "clusters": 0})
        testable = min(la["n"], lb["n"]) >= 10 and min(la["clusters"], lb["clusters"]) >= 3
        out[y] = {"levels": levels, "diff": est, "lo": float(np.percentile(ok, 2.5)) if len(ok) else np.nan,
                  "hi": float(np.percentile(ok, 97.5)) if len(ok) else np.nan, "p_dir": p_dir, "p_opp": p_opp,
                  "draws": int(len(ok)), "testable": bool(testable),
                  "classification": classify_predictor(est, p_dir, p_opp, direction, testable)}
    out["classification"] = out["y_strict"]["classification"]
    return out


def charter_verdict(m2_class: str, pred_classes: dict[str, str]) -> str:
    if any(c == "REVERSED" for c in pred_classes.values()):
        return "failed"
    return "held" if m2_class in ("PREDICTS", "RANKS-ONLY") else "partly"


# ---------------------------------------------------------------------------------------------------- priors (D-META2-7)
PRIOR_BINS = [0.0, 0.05, 0.10, 0.20, 0.30, 1.0001]


def prior_calibration_new(df: pd.DataFrame, y: str = "y_strict", B: int = B_BOOT, seed: int = SEED) -> dict:
    d = df[df[y].notna() & df["prior"].notna()].reset_index(drop=True).copy()
    p = d["prior"].astype(float).clip(0.005, 0.995).to_numpy()
    yy = d[y].to_numpy(int)
    lp = np.log(p / (1 - p))
    d["_p"] = p
    d["_p_meta_cal"] = 1 / (1 + np.exp(-(META_CAL[0] + META_CAL[1] * lp)))
    d["_p_base"] = META_BASE_RATE
    d["_p_charter"] = charter_forecast(d)
    brier = {k: float(np.mean((d[c].to_numpy(float) - yy) ** 2)) for k, c in
             (("raw_prior", "_p"), ("meta_recalibrated", "_p_meta_cal"), ("constant_0.105", "_p_base"),
              ("charter_table", "_p_charter"))}
    gaps = cluster_boot(d, lambda g: float(g["_p"].mean() - g[y].mean()), B, seed + 3)
    aucs = cluster_boot(d, lambda g: _auc(g[y].to_numpy(int), g["_p"].to_numpy(float)), B, seed + 4)
    a_ok = aucs[np.isfinite(aucs)]
    rel = []
    for lo, hi in zip(PRIOR_BINS[:-1], PRIOR_BINS[1:]):
        mk = (p >= lo) & (p < hi)
        if mk.sum():
            rel.append({"bin": f"[{lo:.2f},{min(hi, 1):.2f})", "n": int(mk.sum()), "mean_prior": float(p[mk].mean()),
                        "rate": wilson(int(yy[mk].sum()), int(mk.sum()))})
    gap = float(p.mean() - yy.mean())
    ratio = float(p.mean() / yy.mean()) if yy.mean() > 0 else np.inf
    lo, hi = float(np.nanpercentile(gaps, 2.5)), float(np.nanpercentile(gaps, 97.5))
    p_gap_le0 = float(np.nanmean(gaps <= 0))
    if (lo <= 0 <= hi) or (0.67 <= ratio <= 1.5):
        cls = "CALIBRATED"
    elif gap > 0 and p_gap_le0 < 0.05 and ratio > 1.5:
        cls = "STILL-OPTIMISTIC"
    elif gap < 0 and (1 - p_gap_le0) < 0.05 and ratio < 0.67:
        cls = "NOW-PESSIMISTIC"
    else:
        cls = "UNDETERMINED"
    return {"n": int(len(d)), "clusters": int(d["cluster"].nunique()), "mean_prior": float(p.mean()), "rate": float(yy.mean()),
            "gap": gap, "gap_lo": lo, "gap_hi": hi, "p_gap_le0": p_gap_le0, "ratio": ratio,
            "auc": _auc(yy, p), "auc_lo": float(np.percentile(a_ok, 2.5)) if len(a_ok) else np.nan,
            "auc_hi": float(np.percentile(a_ok, 97.5)) if len(a_ok) else np.nan,
            "p_auc_le_half": float(np.mean(a_ok <= 0.5)) if len(a_ok) else np.nan,
            "brier": brier, "reliability": rel, "classification": cls}
