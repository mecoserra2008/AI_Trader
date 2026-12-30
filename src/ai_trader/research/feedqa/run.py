"""FEEDQA tests of AUD-DVOL-LABEL and MEC-FNG-PRICE (frozen at the premise commit; RB-1: refuses to start unless the
premise passed and its pinned inputs are unchanged).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.feedqa.run

AUD-DVOL-LABEL: per coin and era, the share of usable days on which the DVOL word (live players.v2 rule at d 08:05 UTC) equals
the same rule on the SVI iv_atm_30, among days on which either prints a word; 20-day moving-block bootstrap (B 10,000) 95 %
interval. MEC-FNG-PRICE: per era, the OLS R^2 of the F&G level on BTC's r30, ln rv30, r7 and dd90 (closes through D - 1);
30-day moving-block bootstrap (B 4,000) 90 % interval; calibrated pass threshold = the premise's AR(1)-null q95 per era.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as DA

SEEDS = {"dvol": C.SEED + 100, "fng": C.SEED + 200}


def dvol_cells(words: dict, svi_key: str = "w_svi") -> dict:
    rng = np.random.default_rng(SEEDS["dvol"])
    out = {}
    for coin in C.COINS:
        for era, (a, b) in C.DVOL_ERAS.items():
            r = [x for x in words[coin] if x["ok"] and a.isoformat() <= x["day"] < b.isoformat()]
            wa = [x["w_dvol"] for x in r]
            wb = [x[svi_key] for x in r]
            ag, n = DA.agreement(wa, wb)
            bt = DA.boot_agreement(wa, wb, C.DVOL_BLOCK, C.N_BOOT, rng)
            lb, ub = float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))
            conf = {f"{x}|{y}": sum(1 for p, q in zip(wa, wb, strict=True) if p == x and q == y)
                    for x in ("high", "low", "") for y in ("high", "low", "")}
            out[f"{coin}_{era}"] = {"agreement": ag, "n_either": n, "days": len(r), "lb95": lb, "ub95": ub,
                                    "pass": bool(ag is not None and ag >= C.AGREE_H1 and lb > C.AGREE_H0), "fail": bool(ub < C.AGREE_H1),
                                    "kappa": DA.kappa(wa, wb), "confusion_dvol_svi": conf}
    return out


def dvol_verdicts(cells: dict) -> dict:
    is_cells = [cells[f"{c}_{e}"] for c in C.COINS for e in ("E1", "E2", "E3")]
    ho_cells = [cells[f"{c}_HO"] for c in C.COINS]
    v_is = "supports" if all(x["pass"] for x in is_cells) else "contradicts" if any(x["fail"] for x in is_cells) else "inconclusive"
    v_ho = ("supports" if v_is == "supports" and all(x["pass"] for x in ho_cells)
            else "contradicts" if any(x["fail"] for x in ho_cells) else "inconclusive")
    return {"IS": v_is, "HO": v_ho}


def dvol() -> dict:
    words = C.load("words_daily.json")
    cells = dvol_cells(words)
    arms = {}
    dv, sv = DA.load_input("dvol"), DA.load_input("svi")
    for s in ("iv_atm_7", "iv_atm_90"):
        w = {c: DA.daily_words(dv, sv, c, s) for c in C.COINS}
        arms[s] = {k: {kk: v[kk] for kk in ("agreement", "n_either", "lb95", "ub95", "kappa")} for k, v in dvol_cells(w).items()}
    return {"cells": cells, "verdict": dvol_verdicts(cells), "arms": arms}


def fng_era(design: list[dict], era: str, thr: float, rng, boot: int = C.FNG_BOOT) -> dict:
    a, b = C.FNG_ERAS[era]
    r = [x for x in design if a <= x["day"] < b]
    y = np.array([x["y"] for x in r])
    X = np.array([[x[k] for k in C.FNG_FEATURES] for x in r])
    fit = DA.ols_fit(y, X)
    bt = DA.boot_r2(y, X, C.FNG_BLOCK, boot, rng)
    lb, ub = float(np.quantile(bt, 0.05)), float(np.quantile(bt, 0.95))
    r2 = fit["r2"]
    single = {k: DA.ols_r2(y, X[:, [i]]) for i, k in enumerate(C.FNG_FEATURES)}
    dy, dX = np.diff(y), np.diff(X, axis=0)
    Xs = (X - X.mean(0)) / X.std(0)
    std_b = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Xs]), (y - y.mean()) / y.std(), rcond=None)[0][1:]
    return {"n": len(y), "r2": r2, "lb90": lb, "ub90": ub, "thr_null_q95": thr,
            "pass": bool(r2 >= C.R2_H1 and lb > C.R2_H0 and r2 > thr), "fail": bool(ub < C.R2_H1),
            "coef": dict(zip(["const", *C.FNG_FEATURES], fit["b"], strict=True)), "se_hac": dict(zip(["const", *C.FNG_FEATURES], fit["se_hac"], strict=True)),
            "std_coef": dict(zip(C.FNG_FEATURES, std_b.tolist(), strict=True)), "r2_single": single, "r2_first_differences": DA.ols_r2(dy, dX),
            "first": r[0]["day"], "last": r[-1]["day"]}


def fng(premise: dict) -> dict:
    days, close = DA.btc_daily()
    feats = DA.btc_features(days, close)
    fn = DA.load_input("fng")
    design = DA.fng_design(fn, feats, 1)
    thr = premise["thresholds"]["MEC-FNG-PRICE"]
    rng = np.random.default_rng(SEEDS["fng"])
    eras = {e: fng_era(design, e, thr[e], rng) for e in C.FNG_ERAS}
    is_ = [eras[e] for e in ("E1", "E2", "E3")]
    v_is = "supports" if all(x["pass"] for x in is_) else "contradicts" if any(x["fail"] for x in is_) else "inconclusive"
    ho = eras["HO"]
    v_ho = "supports" if v_is == "supports" and ho["pass"] else "contradicts" if ho["fail"] else "inconclusive"
    d0 = DA.fng_design(fn, feats, 0)
    arm_lag0 = {e: fng_era(d0, e, thr[e], np.random.default_rng(SEEDS["fng"] + 1), boot=500)["r2"] for e in C.FNG_ERAS}
    return {"eras": eras, "verdict": {"IS": v_is, "HO": v_ho}, "arm_same_day_features_r2": arm_lag0}


def main() -> dict:
    pr = C.gate()
    C.log("AUD-DVOL-LABEL")
    d = dvol()
    C.log("MEC-FNG-PRICE")
    f = fng(pr)
    n_f = C.n_trials(C.LEDGER_FAMILY)
    n_p = C.n_trials("PROGRAM")
    res = {"AUD-DVOL-LABEL": d, "MEC-FNG-PRICE": f, "n_trials": {C.LEDGER_FAMILY: n_f, "PROGRAM": n_p}, "multiplicity": "interval rules (no p-value): Holm / Sidak not applied"}
    C.save("res_feedqa.json", res)
    C.log("verdicts", d["verdict"], f["verdict"])
    return res


if __name__ == "__main__":
    main()
