"""H-LIFE-1 (primary), its sensitivities and frozen fit for H-LIFE-1L, and H-LIFE-2A / 2B (registered ee63330).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name life_l1 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.life1
        -> data/research/life/{life1.json, life2.json, hazards.parquet, frozen_life1.json}
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ai_trader.research.life import common as C
from ai_trader.research.life.data import FEATS_BASE, FEATS_FULL

warnings.filterwarnings("ignore")


def load_panel() -> pd.DataFrame:
    P = pd.read_parquet(C.out("panel.parquet"))
    return P.sort_values(["t", "sym"]).reset_index(drop=True)


class Model:
    """Median imputation + standardisation (training window) + L2 logit (lbfgs; intercept unpenalised)."""

    def __init__(self, feats: list[str], c: float):
        self.feats, self.c = feats, c

    def fit(self, D: pd.DataFrame) -> "Model":
        X = D[self.feats].to_numpy(float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        X = np.where(np.isfinite(X), X, self.med)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd = np.where(self.sd > 1e-12, self.sd, 1.0)
        Z = (X - self.mu) / self.sd
        y = D["y"].to_numpy(int)
        self.lr = LogisticRegression(C=self.c, solver="lbfgs", max_iter=5000)
        self.lr.fit(Z, y)
        return self

    def predict(self, D: pd.DataFrame) -> np.ndarray:
        X = D[self.feats].to_numpy(float)
        X = np.where(np.isfinite(X), X, self.med)
        return self.lr.predict_proba((X - self.mu) / self.sd)[:, 1]

    def frozen(self) -> dict:
        return {"feats": self.feats, "C": self.c, "median": self.med, "mean": self.mu, "sd": self.sd,
                "coef": self.lr.coef_[0], "intercept": float(self.lr.intercept_[0])}


def cv_choose(P: pd.DataFrame, feats: list[str]) -> dict:
    """Blocked 4-fold time CV on origins 2022-07-04 .. 2023-11-06, 8-week purge either side of the test block."""
    W = P[(P["t"] >= C.T0_TRAIN) & (P["t"] <= C.CV1)]
    ts = np.sort(W["t"].unique())
    blocks = np.array_split(ts, 4)
    res = {}
    for c in C.C_GRID:
        ll = []
        for b in blocks:
            lo, hi = b[0], b[-1]
            te = W[(W["t"] >= lo) & (W["t"] <= hi)]
            tr = W[(W["t"] < lo - C.H56) | (W["t"] > hi + C.H56)]
            if tr["y"].sum() < 2 or te.empty:
                ll.append(np.nan)
                continue
            m = Model(feats, c).fit(tr)
            ll.append(float(C.logloss(te["y"].to_numpy(), m.predict(te)).mean()))
        res[c] = float(np.nanmean(ll))
    best = min(res, key=lambda k: res[k])
    return {"grid": {str(k): v for k, v in res.items()}, "C": best,
            "events_in_cv_rows": int(W["y"].sum()), "cv_origins": int(len(ts))}


def walk_forward(P: pd.DataFrame, cb: float, cf: float, last_origin: int) -> pd.DataFrame:
    refits = np.arange(C.IS0, last_origin + 1, C.REFIT_W * 7 * C.DAY)
    out = []
    for R in refits:
        te = P[(P["t"] >= R) & (P["t"] < R + C.REFIT_W * 7 * C.DAY) & (P["t"] <= last_origin)]
        if te.empty:
            continue
        tr = P[(P["t"] >= C.T0_TRAIN) & (P["t"] + C.H56 <= R)]
        mb = Model(FEATS_BASE, cb).fit(tr)
        mf = Model(FEATS_FULL, cf).fit(tr)
        o = te[["sym", "t", "y", "src", "unmatched_stop", "last_day", "mig_any", "y_mig", "lt30", "spot90", "x90"]].copy()
        o["p_base"] = mb.predict(te)
        o["p_full"] = mf.predict(te)
        o["refit"] = int(R)
        o["train_rows"] = len(tr)
        o["train_events"] = int(tr["y"].sum())
        out.append(o)
    H = pd.concat(out, ignore_index=True)
    H["ll_base"] = C.logloss(H["y"], H["p_base"])
    H["ll_full"] = C.logloss(H["y"], H["p_full"])
    return H


def block_boot_dauc(H: pd.DataFrame, reps: int = 2000, block: int = 8) -> list:
    ts = np.sort(H["t"].unique())
    groups = [ts[i:i + block] for i in range(0, len(ts), block)]
    idx = {t: np.where(H["t"].to_numpy() == t)[0] for t in ts}
    y, pf, pb = H["y"].to_numpy(), H["p_full"].to_numpy(), H["p_base"].to_numpy()
    rng = np.random.default_rng(C.SEED)
    v = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        ii = np.concatenate([idx[t] for g in pick for t in groups[g]])
        v.append(C.auc(y[ii], pf[ii]) - C.auc(y[ii], pb[ii]))
    v = np.array(v)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.mean(v <= 0))]


def evaluate(H: pd.DataFrame, lo: int, hi: int, boot: bool = True) -> dict:
    S = H[(H["t"] >= lo) & (H["t"] <= hi)]
    if S.empty:
        return {"n": 0}
    g = S.assign(d=S["ll_base"] - S["ll_full"]).groupby("t")
    d = g["d"].mean()
    r = {"origins": int(len(d)), "coin_origins": int(len(S)), "event_rows": int(S["y"].sum()),
         "events": int(S[S["y"] == 1].groupby("sym")["t"].min().shape[0]),
         "base_rate": float(S["y"].mean()), "ll_base": float(S["ll_base"].mean()), "ll_full": float(S["ll_full"].mean()),
         "dm": C.dm(d.to_numpy(), 8),
         "delong": C.delong(S["y"].to_numpy(), S["p_full"].to_numpy(), S["p_base"].to_numpy()),
         "brier_base": float(np.mean((S["p_base"] - S["y"]) ** 2)), "brier_full": float(np.mean((S["p_full"] - S["y"]) ** 2)),
         "rel_full": C.reliability(S["y"].to_numpy(), S["p_full"].to_numpy()),
         "rel_base": C.reliability(S["y"].to_numpy(), S["p_base"].to_numpy())}
    if boot:
        r["dauc_block_ci"] = block_boot_dauc(S)
    return r


def life2(P: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    from scipy import stats

    res = {}
    segs = {"llm_in_sample": (C.ms(2023, 3, 6), C.IS1), "clean_holdout": (C.HO0, C.HO1)}
    for arm, ind in (("H-LIFE-2A", "x90"), ("H-LIFE-2B", "spot90")):
        res[arm] = {}
        for seg, (lo, hi) in segs.items():
            S = P[(P["t"] >= lo) & (P["t"] <= hi)].copy()
            S["dlt90"] = S["dlt90"].fillna(S["dlt90"].median())
            ts = np.sort(S["t"].unique())
            blk = {t: i // 8 for i, t in enumerate(ts)}
            S["blk"] = S["t"].map(blk)
            X = sm.add_constant(S[["lt30", "dlt90", "rk", ind]].to_numpy(float))
            y = S["y"].to_numpy(int)
            G = int(S["blk"].nunique())
            ex = S[S[ind] == 1]
            info = {"rows": len(S), "origins": len(ts), "events_rows": int(y.sum()), "exposed_rows": int(len(ex)),
                    "exposed_event_rows": int(ex["y"].sum()), "exposed_syms": int(ex["sym"].nunique()),
                    "exposed_event_syms": int(ex[ex["y"] == 1]["sym"].nunique()), "G": G,
                    "rate_exposed": float(ex["y"].mean()) if len(ex) else None, "rate_unexposed": float(S[S[ind] == 0]["y"].mean())}
            try:
                m = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": S["blk"].to_numpy()})
                b, se = float(m.params[4]), float(m.bse[4])
                t = b / se
                info.update({"beta": b, "se": se, "t": t, "hr": float(np.exp(b)),
                             "p_gt": float(stats.t.sf(t, max(G - 1, 1))), "p_lt": float(stats.t.cdf(t, max(G - 1, 1))),
                             "coef_all": m.params.tolist()})
            except Exception as e:  # noqa: BLE001
                info.update({"error": str(e), "beta": None, "p_gt": None, "p_lt": None, "hr": None})
            res[arm][seg] = info
    return res


def run() -> dict:
    P = load_panel()
    cvb = cv_choose(P, FEATS_BASE)
    cvf = cv_choose(P, FEATS_FULL)
    last = int(P["t"].max())
    H = walk_forward(P, cvb["C"], cvf["C"], last)
    H.to_parquet(C.out("hazards.parquet"), index=False)
    res = {"cv_base": cvb, "cv_full": cvf, "refits": int(H["refit"].nunique()),
           "first_refit_train_events": int(H.loc[H["refit"] == H["refit"].min(), "train_events"].iloc[0])}
    res["llm_in_sample"] = evaluate(H, C.IS0, C.IS1)
    res["clean_holdout"] = evaluate(H, C.HO0, C.HO1)
    # sensitivities (rescored walk-forward forecasts; no refit)
    sens = {}
    sens["S1_IS_from_2024"] = evaluate(H, C.ms(2024, 1, 1), C.IS1, boot=False)
    keep2 = ~((H["unmatched_stop"] == 1) & (H["t"] >= H["last_day"] * C.DAY - 77 * C.DAY))
    keep3 = H["mig_any"] == 0
    keep4 = H["src"] == "trendx"
    for nm, k in (("S2_no_unmatched_stoppers", keep2), ("S3_no_migrations", keep3), ("S4_trendx_only", keep4)):
        sens[nm] = {"llm_in_sample": evaluate(H[k], C.IS0, C.IS1, boot=False), "clean_holdout": evaluate(H[k], C.HO0, C.HO1, boot=False)}
    for v in sens.values():
        for kk in ("rel_full", "rel_base"):
            for seg in (v, v.get("llm_in_sample", {}), v.get("clean_holdout", {})):
                if isinstance(seg, dict):
                    seg.pop(kk, None)
    res["sensitivities"] = sens
    # frozen object for H-LIFE-1L: all origins with targets observed (<= HO1)
    F = P[(P["t"] >= C.T0_TRAIN) & (P["t"] <= C.HO1)]
    fb = Model(FEATS_BASE, cvb["C"]).fit(F)
    ff = Model(FEATS_FULL, cvf["C"]).fit(F)
    frozen = {"id": "H-LIFE-1L", "registered": C.REG_COMMIT, "fit_origins": ["2022-07-04", "2026-09-28"], "rows": len(F),
              "events_rows": int(F["y"].sum()), "base": fb.frozen(), "full": ff.frozen(),
              "title_filter": r"updated|relisting|migration|swap|inverse|\bUSDC Perpetual|termination|grid bot|\bUSD\b",
              "read_origins": ["2026-11-30", "2027-05-31"], "read_on_or_after": "2027-08-02"}
    C.save("frozen_life1.json", frozen)
    res["frozen_coef_full"] = dict(zip(FEATS_FULL, ff.lr.coef_[0].tolist()))
    res["frozen_coef_base"] = dict(zip(FEATS_BASE, fb.lr.coef_[0].tolist()))
    res["life2"] = life2(P)
    C.save("life1.json", res)
    return res


if __name__ == "__main__":
    r = run()
    for seg in ("llm_in_sample", "clean_holdout"):
        x = r[seg]
        print(seg, json.dumps(C.jsonable({k: x[k] for k in ("origins", "events", "base_rate", "ll_base", "ll_full", "dm", "delong", "dauc_block_ci") if k in x}), default=str))
    print("cv", r["cv_base"]["C"], r["cv_full"]["C"])
    print(json.dumps(C.jsonable(r["life2"]), indent=0)[:2500])
    sys.exit(0)
