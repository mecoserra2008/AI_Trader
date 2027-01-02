"""OSA-CHML-R72: the registered statistic (refuses to start before D-CHML-P passed, RB-1).

    CHML_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chml.run

Panel: common.build_panel (chmom.panel.build, frozen; CHREST's cached zone series) on EDGE20's frozen stream. The purged yearly walk
(common.pipeline, all four families refitted at every origin for the arms; the chosen family is the one with the lowest log loss on
the training fold's last 180 days) against the baseline logistic on the M_* score S_M. d_i = LL_i(baseline) - LL_i(model) on every
test state; t = mean d / CR1 se over 30-day state-time blocks.
Verdict (IS = test states 2022-01-01 .. 2026-06-30 pooled; HO = 2026-07-01 .. 12-27): IS supports iff mean d > 0 and t > hi_IS;
contradicts iff mean d < 0 and t < lo_IS; HO supports iff IS supports and t_HO > hi_HO; contradicts iff t_HO < lo_HO (premise.json
nulls[seg].lines: widest over N1 shifted labels / N2 equal-accuracy pairs / N3 random-walk stop geometry, centred on N3's median).
p_sup = the largest over families of (1 + #(t_w >= t)) / (K + 1).
Arms (no verdict weight; nominal lines where the premise built them): every family alone; MLP per-seed spread; LightGBM over five
seeds; by side (pooled models scored on longs / shorts); the side baseline (logistic on S_M and side) and the model beyond it; the
fixed-horizon target (stop ignored); the BTC-hedged target (non-BTC states); per-era cells; calibration (reliability deciles, Brier
vs the training base rate, AUC); logistic coefficients per origin; permutation importance on each fold's inner validation rows only.
"""

from __future__ import annotations

import time

import numpy as np

from . import common as C

HID = "OSA-CHML-R72"


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = np.argsort(np.argsort(p, kind="stable"), kind="stable") + 1.0
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _cell(s: dict, ln: dict) -> dict:
    return {**s, "lo": ln["lo"], "hi": ln["hi"], "pass": bool(s["d"] > 0 and s["t"] > ln["hi"]), "contra": bool(s["d"] < 0 and s["t"] < ln["lo"])}


def _psup(t: float, W: dict, seg: str) -> tuple[float, float]:
    ps, pc = [], []
    for rows in W.values():
        x = np.asarray([r["stats"][seg]["t"] for r in rows], float)
        x = x[np.isfinite(x)]
        ps.append(float((1 + np.sum(x >= t)) / (len(x) + 1)))
        pc.append(float((1 + np.sum(x <= t)) / (len(x) + 1)))
    return max(ps), max(pc)


def _gain(y, pb, pm, t, mask=None) -> dict:
    s = C.seg_stats(y, pb, pm, t, mask)
    return {g: {k: s[g][k] for k in ("d", "se", "t", "n")} for g in s}


def calibration(y: np.ndarray, pb: np.ndarray, pm: np.ndarray, t: np.ndarray, base_fold: np.ndarray) -> dict:
    out = {}
    for seg, (a, b) in (("IS", (C.IS_START, C.IS_END)), ("HO", (C.HO_START, C.HO_END))):
        m = np.isfinite(y) & np.isfinite(pm) & (t >= a) & (t < b)
        yy, qb, qm, q0 = y[m], pb[m], pm[m], base_fold[m]
        edges = np.quantile(qm, np.linspace(0, 1, 11))
        k = np.clip(np.searchsorted(edges, qm, side="right") - 1, 0, 9)
        rel = [[float(qm[k == j].mean()), float(yy[k == j].mean()), int((k == j).sum())] for j in range(10) if (k == j).any()]
        out[seg] = {"brier_model": float(np.mean((qm - yy) ** 2)), "brier_base": float(np.mean((qb - yy) ** 2)), "brier_fold_rate": float(np.mean((q0 - yy) ** 2)),
                    "auc_model": _auc(yy, qm), "auc_base": _auc(yy, qb), "reliability_deciles": rel, "rate": float(yy.mean())}
    return out


def coef_and_importance(X, y, S, t) -> dict:
    """Logistic coefficients (standardised) per origin on the whole training set; permutation importance (log-loss increase) of the
    logistic and LightGBM fitted on each fold's inner training rows, measured on its inner validation rows only."""
    rng = np.random.default_rng(C.SEED + 55)
    fin = np.isfinite(y)
    th = C.thin_mask(t)
    coefs, imp = {}, {"logit": {f: [] for f in C.FEATS}, "lgbm": {f: [] for f in C.FEATS}}
    for o, _ in C.all_origins():
        tr = fin & th & C.train_mask(t, o)
        A, _ = C.prep(X[tr], [])
        coefs[C.iso(o)[:10]] = dict(zip(C.FEATS, C.fit_predict("logit", A, y[tr], [A[:1]])["coef"], strict=True))
        itr, va = C.inner_split(t, tr, o)
        Xi, (Xv,) = C.prep(X[itr], [X[va]])
        for fam in ("logit", "lgbm"):
            from sklearn.linear_model import LogisticRegression

            if fam == "logit":
                m = LogisticRegression(C=C.LOGIT_C, max_iter=500).fit(Xi, y[itr])
                pred = lambda Z, m=m: m.predict_proba(Z)[:, 1]  # noqa: E731
            else:
                import lightgbm as lgb

                m = lgb.train({**C.LGB_PARAMS, "seed": 0, "bagging_seed": 0, "feature_fraction_seed": 0}, lgb.Dataset(Xi, y[itr]), C.LGB_TREES)
                pred = m.predict
            l0 = float(C.logloss_i(y[va], pred(Xv)).mean())
            for j, f in enumerate(C.FEATS):
                Z = Xv.copy()
                Z[:, j] = Z[rng.permutation(len(Z)), j]
                imp[fam][f].append(float(C.logloss_i(y[va], pred(Z)).mean()) - l0)
    cs = {f: {"mean": float(np.mean([c[f] for c in coefs.values()])), "sd": float(np.std([c[f] for c in coefs.values()])),
              "share_pos": float(np.mean([c[f] > 0 for c in coefs.values()]))} for f in C.FEATS}
    im = {fam: {f: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for f, v in d.items()} for fam, d in imp.items()}
    return {"coef_per_origin": coefs, "coef_summary": cs, "perm_importance_inner_val": im}


def main() -> dict:
    from .premise import _worlds

    pr = C.gate()
    t_start = time.time()
    st, closed, opened = C.load_stream()
    P, F = C.build_panel(st, closed + opened)
    X, y, S, t, side = F["X"], F["y"], F["S_M"], P["t"], P["side"]
    W = _worlds("y")
    # ---- primary
    t0 = time.time()
    r = C.pipeline(X, y, S, t, C.all_origins(), all_families=True)
    sec_primary = time.time() - t0
    s = C.seg_stats(y, r["p_base"], r["p_model"], t)
    cells = {seg: _cell(s[seg], pr["nulls"][seg]["lines"]) for seg in ("IS", "HO")}
    for seg in ("IS", "HO"):
        cells[seg]["p_sup"], cells[seg]["p_con"] = _psup(s[seg]["t"], W, seg)
    v_is = "supports" if cells["IS"]["pass"] else ("contradicts" if cells["IS"]["contra"] else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and cells["HO"]["pass"]) else ("contradicts" if cells["HO"]["contra"] else "inconclusive")
    verdicts = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    C.log("[run] primary", {g: (round(s[g]["d"], 5), round(s[g]["t"], 2)) for g in s}, "chosen", r["chosen"], verdicts)
    # ---- arms
    arms: dict = {"eras": {e: {k: s[e][k] for k in ("d", "se", "t", "n", "ll_base", "ll_model")} for e in ("E1", "E2", "E3", "HO")}}
    arms["families"] = {f: _gain(y, r["p_base"], r["fam_p"][f], t) for f in C.FAMILIES}
    ms_ = r["mlp_seeds"]
    per_seed = [_gain(y, r["p_base"], ms_[k], t) for k in range(ms_.shape[0])]
    arms["mlp_seeds"] = {seg: {"d": [g[seg]["d"] for g in per_seed], "t": [g[seg]["t"] for g in per_seed],
                               "t_sd": float(np.std([g[seg]["t"] for g in per_seed])), "d_sd": float(np.std([g[seg]["d"] for g in per_seed]))} for seg in ("IS", "HO")}
    lg = []
    for sd_ in range(5):
        rl = C.pipeline(X, y, S, t, C.all_origins(), fams=("lgbm",), lgb_seed=sd_)
        lg.append(_gain(y, r["p_base"], rl["p_model"], t))
    arms["lgbm_seeds"] = {seg: {"d": [g[seg]["d"] for g in lg], "t": [g[seg]["t"] for g in lg], "t_sd": float(np.std([g[seg]["t"] for g in lg]))} for seg in ("IS", "HO")}
    arms["by_side"] = {nm: {**_gain(y, r["p_base"], r["p_model"], t, side == v), "lines": {seg: pr["nulls"][seg]["lines_side"][nm] for seg in ("IS", "HO")}}
                       for nm, v in (("long", 1), ("short", -1))}
    Xs = np.column_stack([S, side.astype(float)])
    rs = C.pipeline(Xs, y, S, t, C.all_origins(), fams=("logit",))
    arms["side_baseline"] = {"side_vs_M": _gain(y, r["p_base"], rs["p_model"], t), "model_vs_side": _gain(y, rs["p_model"], r["p_model"], t)}
    side_share = {seg: {"short_share": float(np.mean(side[np.isfinite(y) & (t >= a) & (t < b)] < 0))} for seg, (a, b) in
                  (("IS", (C.IS_START, C.IS_END)), ("HO", (C.HO_START, C.HO_END)))}
    arms["side_share"] = side_share
    for tg, key in (("y_fh", "fixed_horizon"), ("y_hed", "hedged")):
        ya = F[tg]
        ra = C.pipeline(X, ya, S, t, C.all_origins())
        g = C.seg_stats(ya, ra["p_base"], ra["p_model"], t)
        ln = pr["arms"].get(tg, {})
        arms[key] = {seg: {**{k: g[seg][k] for k in ("d", "se", "t", "n")}, "lo": ln.get(seg, {}).get("lo"), "hi": ln.get(seg, {}).get("hi")} for seg in ("IS", "HO")}
        arms[key]["chosen"] = ra["chosen"]
        arms[key]["by_side"] = {nm: {seg: C.seg_stats(ya, ra["p_base"], ra["p_model"], t, side == v)[seg]["d"] for seg in ("IS", "HO")}
                                for nm, v in (("long", 1), ("short", -1))}
    # ---- calibration and model checks
    fin = np.isfinite(y)
    base_fold = np.full(len(y), np.nan)
    for o, o1 in C.all_origins():
        te = fin & (t >= o) & (t < o1)
        tr = fin & C.thin_mask(t) & C.train_mask(t, o)
        base_fold[te] = float(y[tr].mean())
    arms["calibration"] = calibration(y, r["p_base"], r["p_model"], t, base_fold)
    arms["model_checks"] = coef_and_importance(X, y, S, t)
    arms["inner_ll"] = r["inner_ll"]
    # P(stop within 72 h) by the model's predicted-risk quintile (IS), real vs premise RW rate
    m = fin & np.isfinite(r["p_model"]) & (t >= C.IS_START) & (t < C.IS_END)
    q = np.quantile(r["p_model"][m], [0.2, 0.4, 0.6, 0.8])
    kq = np.searchsorted(q, r["p_model"][m])
    arms["p_stop_by_risk_quintile_IS"] = [float(P["stop72"][m][kq == j].mean()) for j in range(5)]
    arms["stop_sig_median_by_risk_quintile_IS"] = [float(np.nanmedian(F["X"][m][kq == j, 2])) for j in range(5)]
    res = {"id": HID, "verdicts": verdicts, "cells": cells, "segments": {g: s[g] for g in s}, "chosen": r["chosen"], "arms": arms,
           "premise_all_pass": pr["all_pass"], "rw_centre_IS": pr["nulls"]["IS"]["lines"]["centre_rw"], "rw_centre_HO": pr["nulls"]["HO"]["lines"]["centre_rw"],
           "seconds_primary_pipeline": round(sec_primary, 1), "seconds_total": round(time.time() - t_start, 1), "tier3a": False}
    C.save("res.json", res)
    C.log("[run] done", verdicts, {k: cells[k] for k in cells})
    return res


if __name__ == "__main__":
    main()
