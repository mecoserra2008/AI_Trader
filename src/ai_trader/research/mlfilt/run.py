"""MLFILT run (frozen at the registration commit): the registered statistic of OVL-MLFILT-BY on BYSTREAM's frozen stream, read
against the premise's stored null t samples plus the run-time whole-block bootstrap on the real kept set, and the arms (no verdict
weight): hedged R, the liquid tercile, side mix, LightGBM / MLP (5 seeds each) and ridge LPM with their own nominal shuffled-label
lines, calibration, coefficient stability, in-fold permutation importance and training cost.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.mlfilt.run

Refuses to start unless the upstream gates and the MLFILT premise gate pass (RB-1). Writes data/research/mlfilt/res.json.
"""

from __future__ import annotations

import time

import numpy as np

from . import common as C
from . import premise as P

METS = ("net", "hed", "liq")


def _y(ds: dict, met: str, R: np.ndarray | None = None) -> np.ndarray:
    return ds["F"]["hR"] if met == "hed" else (ds["R"] if R is None else R)


def _cells(ds: dict, kept: np.ndarray, tested: np.ndarray, prem_t: dict, prem_lines: dict, rng, registered: bool) -> dict:
    """Per segment and metric: D, se, t, the run-time block bootstrap on this kept set, the widest lines and the t cell."""
    out = {}
    for sg in C.SEG_LIST:
        mm = P.metric_masks(ds, tested, sg)
        for met in METS:
            ix = np.flatnonzero(mm[met])
            y = _y(ds, met)[ix]
            k = kept[ix]
            blk = ds["dz"]["blk"][ix]
            st = C.dstat(y, k, np.ones(len(ix), bool), blk)
            tn = {f: np.asarray(v, float) for f, v in prem_t[f"{sg}_{met}"].items()}
            for sgn, fam in ((1.0, "run_blockboot+"), (-1.0, "run_blockboot-")):
                tn[fam] = C.blockboot(y, k, blk, rng, C.N_BOOT, sgn)["t"]
            thr = C.lines(tn)
            pl = prem_lines[f"{sg}_{met}"]
            thr = {"hi": max(thr["hi"], pl["hi"]), "lo": min(thr["lo"], pl["lo"])}
            c = C.t_cell(st["D"], st["se"], thr, tn)
            c.update({"nK": st["nK"], "nA": st["nA"], "G": st["G"], "mean_kept": float(y[k].mean()), "mean_all": float(y.mean()),
                      "mean_dropped": float(y[~k].mean()) if (~k).any() else None, "keep_share": float(k.mean()),
                      "short_share_kept": float(np.mean(ds["X"][ix][k, 4] < 0)), "short_share_all": float(np.mean(ds["X"][ix][:, 4] < 0))})
            out[f"{sg}_{met}"] = c
    return out


def _side_split(ds: dict, kept: np.ndarray, tested: np.ndarray) -> dict:
    out = {}
    for sg in C.SEG_LIST:
        mm = P.metric_masks(ds, tested, sg)
        for sd, name in ((-1, "short"), (1, "long")):
            a = mm["net"] & (ds["X"][:, 4] == sd)
            ix = np.flatnonzero(a)
            if len(ix) < 30 or kept[ix].sum() < 5:
                out[f"{sg}_{name}"] = {"n": int(len(ix))}
                continue
            st = C.dstat(ds["R"][ix], kept[ix], np.ones(len(ix), bool), ds["dz"]["blk"][ix])
            st.update({"mean_kept": float(ds["R"][ix][kept[ix]].mean()), "mean_all": float(ds["R"][ix].mean()), "keep_share": float(kept[ix].mean())})
            out[f"{sg}_{name}"] = st
    return out


def _calib(ds: dict, score: np.ndarray, tested: np.ndarray) -> dict:
    y = (ds["R"] > 0).astype(float)
    out = {}
    for sg in C.SEG_LIST:
        m = P.metric_masks(ds, tested, sg)["net"]
        p, yy = np.clip(score[m], 0, 1), y[m]
        q = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
        b = np.searchsorted(q, p)
        rel = [{"p_mean": float(p[b == i].mean()), "hit": float(yy[b == i].mean()), "n": int((b == i).sum())} for i in range(5) if (b == i).any()]
        base = yy.mean()
        out[sg] = {"brier": float(np.mean((p - yy) ** 2)), "brier_base_rate": float(np.mean((base - yy) ** 2)), "hit_rate": float(base),
                   "auc": _auc(score[m], yy), "reliability": rel}
    return out


def _auc(s: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def _perm_importance(ds: dict, rng) -> dict:
    """In-fold permutation importance: per origin, the test month's AUC drop when one feature is permuted within the test month
    (the model is fitted on the training fold only)."""
    X, e, ex, closed, orgs, R = ds["X"], ds["e"], ds["ex"], ds["dz"]["closed"], ds["orgs"], ds["R"]
    y = (R > 0).astype(float)
    drops = {f: [] for f in C.FEATS}
    for k, o in enumerate(orgs):
        o1 = orgs[k + 1] if k + 1 < len(orgs) else C.INF
        te = closed & (e >= o) & (e < o1)
        tr = C.train_mask(e, ex, closed, o)
        a, b = C.standardise(X[tr], X[te])
        p, _, m = C.fit_predict("logit", a, y[tr], b)
        base = _auc(p, y[te])
        for j, f in enumerate(C.FEATS):
            bb = b.copy()
            bb[:, j] = bb[rng.permutation(len(bb)), j]
            drops[f].append(base - _auc(m.predict_proba(bb)[:, 1], y[te]))
    return {f: {"mean_auc_drop": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for f, v in drops.items()}


def _coef_stability(info: list[dict]) -> dict:
    Cf = np.asarray([r["coef"] for r in info], float)
    return {f: {"mean": float(Cf[:, j].mean()), "sd": float(Cf[:, j].std(ddof=1)), "share_positive": float(np.mean(Cf[:, j] > 0)),
                "IS_origins_mean": float(Cf[[r["origin"] < "2026-07" for r in info], j].mean())} for j, f in enumerate(C.FEATS)}


def _arm_nulls(ds: dict, model: str, n_world: int, rng) -> dict:
    """Nominal lines for an arm: the arm's pipeline on labels permuted within entry months (seed = world), read on permuted R
    (centred) and on real R; t* per segment x metric."""
    closed = ds["dz"]["closed"]
    ci = np.flatnonzero(closed)
    mon = ds["dz"]["month"][ci]
    R, hR = ds["R"], ds["F"]["hR"]
    keys = [(sg, met) for sg in C.SEG_LIST for met in METS]
    res = {f: {k: [] for k in keys} for f in ("perm_month", "shufm_real")}
    for w in range(n_world):
        p = C.perm_within(np.arange(len(ci)), mon, rng)
        Rp, hRp = R.copy(), hR.copy()
        Rp[ci], hRp[ci] = R[ci][p], hR[ci][p]
        wk = C.walk(ds["X"], Rp, ds["e"], ds["ex"], closed, ds["orgs"], model=model, seed=1000 + w)
        ev_p = P.eval_world(ds, wk["kept"], wk["tested"], Rp, hRp)
        ev_r = P.eval_world(ds, wk["kept"], wk["tested"], R, hR)
        for k in keys:
            res["perm_month"][k].append(ev_p[k])
            res["shufm_real"][k].append(ev_r[k])
    out = {}
    for k in keys:
        a = np.asarray(res["perm_month"][k], float)
        D = a[:, 0] - np.nanmean(a[:, 0])
        b = np.asarray(res["shufm_real"][k], float)
        out[f"{k[0]}_{k[1]}"] = {"perm_month": D / a[:, 1], "shufm_real": b[:, 2]}
    return out


def main() -> dict:
    pr = C.gate()
    ds = P.setup()
    rng = np.random.default_rng(C.SEED + 2000)
    prem_t = C.load("premise_nulls_t.json")
    prem_lines = pr["registered"]["lines"]
    cost = {}
    # ---------------- primary: logistic
    t0 = time.time()
    w = C.walk(ds["X"], ds["R"], ds["e"], ds["ex"], ds["dz"]["closed"], ds["orgs"], model="logit", keep_info=True)
    cost["logit"] = {"seconds_per_pipeline": time.time() - t0, "fits": len(ds["orgs"])}
    cells = _cells(ds, w["kept"], w["tested"], prem_t, prem_lines, rng, True)
    prim = {"cells": {sg: cells[f"{sg}_net"] for sg in C.SEG_LIST}}
    prim["verdicts"] = C.seg_verdicts(prim["cells"])
    prim["decisive_p"] = prim["cells"]["IS"]["p_hi"]
    prim["p_contra"] = prim["cells"]["IS"]["p_lo"]
    prim["arms"] = {"hedged_R": {sg: cells[f"{sg}_hed"] for sg in C.SEG_LIST}, "liquid_tercile": {sg: cells[f"{sg}_liq"] for sg in C.SEG_LIST},
                    "side_split": _side_split(ds, w["kept"], w["tested"]), "calibration": _calib(ds, w["score"], w["tested"]),
                    "coef_stability": _coef_stability(w["info"]), "perm_importance": _perm_importance(ds, rng), "origins": w["info"]}
    C.log("[run] logit", {k: {kk: c[kk] for kk in ("D", "t", "hi", "lo", "mean_kept", "mean_all")} for k, c in cells.items()})
    # ---------------- model-family arms (no verdict weight)
    arms = {}
    for model in ("ridge", "lgbm", "mlp"):
        seeds = (0,) if model == "ridge" else C.SEEDS
        per, scores = {}, []
        t0 = time.time()
        for s in seeds:
            ww = C.walk(ds["X"], ds["R"], ds["e"], ds["ex"], ds["dz"]["closed"], ds["orgs"], model=model, seed=s)
            scores.append(ww["score"])
            per[str(s)] = ww
        cost[model] = {"seconds_per_pipeline": (time.time() - t0) / len(seeds), "fits": len(ds["orgs"]) * len(seeds)}
        t0 = time.time()
        an = _arm_nulls(ds, model, C.N_WORLD_ARM[model], rng)
        cost[model]["null_seconds"] = time.time() - t0
        cost[model]["null_worlds"] = C.N_WORLD_ARM[model]
        res = {"seeds": {}}
        for s, ww in per.items():
            cc = {}
            for sg in C.SEG_LIST:
                for met in METS:
                    mm = P.metric_masks(ds, ww["tested"], sg)
                    ix = np.flatnonzero(mm[met])
                    st = C.dstat(_y(ds, met)[ix], ww["kept"][ix], np.ones(len(ix), bool), ds["dz"]["blk"][ix])
                    cc[f"{sg}_{met}"] = {"D": st["D"], "se": st["se"], "t": st["t"], "short_share_kept": float(np.mean(ds["X"][ix][ww["kept"][ix], 4] < 0))}
            res["seeds"][s] = cc
        # seed ensemble (mean score; each fold's threshold re-derived on the ensemble's training scores is not available, so the
        # ensemble keeps a trade iff a majority of seeds keep it)
        vote = np.mean([per[s]["kept"] for s in per], axis=0) > 0.5
        ens = _cells(ds, vote, per[next(iter(per))]["tested"], {k: {**v} for k, v in an.items()},
                     {k: {"hi": -np.inf, "lo": np.inf} for k in an}, rng, False)
        res["ensemble_majority_vote"] = ens
        res["seed_spread"] = {k: {"t_sd": float(np.std([res["seeds"][s][k]["t"] for s in per], ddof=1)) if len(per) > 1 else 0.0,
                                  "t_min": float(min(res["seeds"][s][k]["t"] for s in per)), "t_max": float(max(res["seeds"][s][k]["t"] for s in per)),
                                  "D_min": float(min(res["seeds"][s][k]["D"] for s in per)), "D_max": float(max(res["seeds"][s][k]["D"] for s in per))}
                              for k in res["seeds"][next(iter(per))]}
        res["calibration"] = _calib(ds, np.mean(scores, axis=0) if model != "ridge" else scores[0], per[next(iter(per))]["tested"])
        res["nominal_lines"] = {k: C.lines(v) for k, v in an.items()}
        arms[model] = res
        C.log(f"[run] {model}", {k: (round(v["D"], 4), round(v["t"], 2), round(v["hi"], 2), round(v["lo"], 2)) for k, v in ens.items()}, res["seed_spread"])
    out = {"OVL-MLFILT-BY": prim, "model_arms": arms, "training_cost": cost, "peak_rss_mb": P._rss_mb(), "stream_sha256": pr["stream_sha256"]}
    C.save("res.json", out)
    C.log("[run] verdicts", prim["verdicts"], "cost", cost)
    return out


if __name__ == "__main__":
    main()
