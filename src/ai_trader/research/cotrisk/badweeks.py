"""COTRISK H-COTR-4 (block COTR, registered f54827f): does a common speculator-positioning factor aligned with V11's
positions improve FUT-TAIL's walk-forward ranking of the futures sleeve's bottom-decile weeks?

First reproduces FUT-TAIL's pooled walk-forward AUC (0.665 on L-SLV, IS test weeks 2010 .. 2026H1) with a copy of its
model that takes the feature list and an extra training-fitted feature (D-COTR-0 (d)).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1400 --slots light --threads 1 --name cotrisk -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.badweeks        # -> data/research/cotrisk/badweeks.json
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.cotrisk import common as C
from ai_trader.research.cotrisk import v11 as V

FUTTAIL = C.ROOT / "data" / "research" / "futtail"
FEATS16 = ("gross", "exvol", "pcr", "ccr", "kcr", "xcc", "hhi", "topcls", "mature", "sigext", "inprofit", "r4w", "dd", "vix", "dvix", "d2y")


def wf_model(F: pd.DataFrame, v: pd.Series, seg: pd.Series, feats: list[str], extra=None, years=range(2010, 2027)):
    """FUT-TAIL's walk-forward L2 logistic (copied; futtail.stage0.wf_model) with a feature list and an optional extra
    feature extra(train_index) -> Series over all weeks, fitted on the training weeks only. Returns (OOS scores, all-IS
    scorer for any index)."""
    from sklearn.linear_model import LogisticRegression

    is_ = seg == "IS"
    scores = pd.Series(np.nan, index=F.index)

    def design(tr_idx):
        X = F[feats].copy()
        if extra is not None:
            X["_extra"] = extra(tr_idx)
        return X

    def fit(tr_idx):
        X = design(tr_idx)
        Xt = X.loc[tr_idx]
        med = Xt.median()
        Xt = Xt.fillna(med)
        mu, sd = Xt.mean(), Xt.std(ddof=0).replace(0, 1.0)
        y = (v.loc[tr_idx] <= v.loc[tr_idx].quantile(0.10)).astype(int)
        mdl = LogisticRegression(C=0.1, max_iter=2000).fit(((Xt - mu) / sd).to_numpy(), y.to_numpy())
        return mdl, med, mu, sd, X

    for y in years:
        jan = pd.Timestamp(f"{y}-01-01")
        tr = F.index[is_ & (F.index + pd.Timedelta(days=6) < jan - pd.Timedelta(days=7))]
        te = F.index[is_ & (F.index.year == y)]
        if len(tr) < 100 or len(te) == 0:
            continue
        mdl, med, mu, sd, X = fit(tr)
        scores.loc[te] = mdl.decision_function(((X.loc[te].fillna(med) - mu) / sd).to_numpy())
    mdl, med, mu, sd, X = fit(F.index[is_])

    def score_all(idx):
        return pd.Series(mdl.decision_function(((X.loc[idx].fillna(med) - mu) / sd).to_numpy()), index=idx)

    return scores, score_all


def aligned_matrix(weeks: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """(A, wmean, rec): aligned crowding a_i = z_i x sign(N_i at the state session) for the 27 COT markets of V11 at each
    Monday (usable iff release < Monday; 0 if flat or missing); wmean = the |u|-weighted mean of a over markets with a."""
    from ai_trader.research.futtail import common as FC
    from ai_trader.research.futtail import engine as EN

    pre, _meta, _cls = FC.setup()
    off = EN.simulate(pre)
    ts = weeks["t_state"].to_numpy(int)
    mondays = pd.DatetimeIndex(weeks.index)
    Zm = V.usable_z(V.cot_z_table(), pre.names, mondays)
    cot = [k for k, n in enumerate(pre.names) if n in C.V11_COT]
    sg = np.sign(off["N"][ts][:, cot])
    a = Zm[:, cot] * sg
    u = np.abs(FC.risk_units(pre, off)[ts][:, cot])
    has = np.isfinite(a) & (sg != 0)
    wmean = np.where(has, a * u, 0.0).sum(axis=1) / np.where(has, u, 0.0).sum(axis=1)
    A = pd.DataFrame(np.where(has, a, 0.0), index=weeks.index, columns=[pre.names[k] for k in cot])
    rec = {"markets": len(cot), "mean_markets_with_a": float(has.sum(axis=1).mean()), "share_weeks_any": float((has.sum(axis=1) > 0).mean())}
    return A, pd.Series(wmean, index=weeks.index), rec


def pc1_factory(A: pd.DataFrame):
    def extra(tr_idx):
        At = A.loc[tr_idx]
        mu = At.mean()
        _u, _s, vt = np.linalg.svd((At - mu).to_numpy(), full_matrices=False)
        load = vt[0]
        if load.sum() < 0:
            load = -load
        return pd.Series((A - mu).to_numpy() @ load, index=A.index)
    return extra


def boot_diff(s1: np.ndarray, s0: np.ndarray, y: np.ndarray, reps: int = 2000, block: float = 8.0) -> dict:
    idx = C.sb_idx(len(y), reps, block, C.SEED)
    d = np.array([C.auc(s1[i], y[i]) - C.auc(s0[i], y[i]) for i in idx])
    d = d[np.isfinite(d)]
    return {"ci90": [float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))], "p_le0": float(np.mean(d <= 0))}


def run() -> dict:
    from ai_trader.research.futtail import common as FC

    t0 = time.time()
    w = pd.read_parquet(FUTTAIL / "weeks_sleeve.parquet")
    w.index = pd.DatetimeIndex(w.index)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    feats = list(FEATS16)
    # D-COTR-0 (d): reproduce FUT-TAIL's 0.665
    s16, sc16 = wf_model(w, w["v"], w["seg"], feats)
    oos = s16[(w.seg == "IS")].dropna()
    y = w.loc[oos.index, "bad"].to_numpy(bool)
    a16 = C.auc(oos.to_numpy(), y)
    ref = pd.read_parquet(FUTTAIL / "wf_scores.parquet")["wf_score"].reindex(oos.index)
    res["D-COTR-0_d"] = {"auc_reproduced": a16, "futtail_published": 0.665, "max_abs_score_diff_vs_futtail": float((ref - oos).abs().max()),
                         "pass": bool(abs(a16 - 0.665) < 0.001)}
    print("repro", res["D-COTR-0_d"], flush=True)
    if not res["D-COTR-0_d"]["pass"]:
        C.out("badweeks.json").write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8")
        raise SystemExit("D-COTR-0 (d) failed: COTR-4 not run")
    A, wmean, rec = aligned_matrix(w)
    res["factor_coverage"] = rec
    s17, sc17 = wf_model(w, w["v"], w["seg"], feats, extra=pc1_factory(A))
    s1 = s17.reindex(oos.index).to_numpy()
    s0 = oos.to_numpy()
    dl = C.delong(y, s1, s0)
    res["H-COTR-4"] = {"IS": {**dl, "boot": boot_diff(s1, s0, y), "n_weeks": int(len(y)), "n_bad": int(y.sum())}}
    # HO: all-IS models on the HO weeks
    ho = w.index[w.seg == "HO"]
    yh = w.loc[ho, "bad"].to_numpy(bool)
    h1, h0 = sc17(ho).to_numpy(), sc16(ho).to_numpy()
    res["H-COTR-4"]["HO"] = {"auc_with": C.auc(h1, yh), "auc_without": C.auc(h0, yh), "diff": C.auc(h1, yh) - C.auc(h0, yh),
                             "mw_with": FC.mw_auc_p(h1, yh), "n_bad": int(yh.sum()), "n_weeks": int(len(yh))}
    # information: L-SLVZ, factor alone, weighted-mean alternative
    info = {}
    yz = w.loc[oos.index, "badz"].to_numpy(bool)
    info["L-SLVZ"] = C.delong(yz, s1, s0)
    pc_all = pc1_factory(A)(w.index[w.seg == "IS"])
    info["factor_alone_auc_IS"] = C.auc(pc_all.reindex(oos.index).to_numpy(), y)
    info["factor_alone_auc_IS_SLVZ"] = C.auc(pc_all.reindex(oos.index).to_numpy(), yz)
    info["wmean_alone_auc_IS"] = C.auc(wmean.reindex(oos.index).to_numpy(), y)
    sw, _ = wf_model(w.assign(_wm=wmean), w["v"], w["seg"], feats + ["_wm"])
    info["wmean_added"] = C.delong(y, sw.reindex(oos.index).to_numpy(), s0)
    corr_path = C.ROOT / "data" / "research" / "corr"
    info["corr4_control"] = "CORR-4 scores not found on the test date" if not any(Path(corr_path).glob("*corr4*")) else "present (not used: registered as information only; see report)"
    res["info"] = info
    res["compute_s"] = round(time.time() - t0)
    C.out("badweeks.json").write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8")
    print("COTR-4", json.dumps(C.jsonable(res["H-COTR-4"]))[:900], flush=True)
    print("info", json.dumps(C.jsonable(info))[:900], flush=True)
    return res


if __name__ == "__main__":
    run()
