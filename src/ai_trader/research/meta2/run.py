"""META2 driver: builds the frames, runs D-META2-1..12 and writes data/research/meta2/{results.json, codes_new.csv,
codes_old.csv}.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.meta2.run
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.meta2 import directions as DIR
from ai_trader.research.meta2 import forward as F
from ai_trader.research.meta2 import odds as OD
from ai_trader.research.meta2 import process as PR
from ai_trader.research.meta2 import rates as RT
from ai_trader.research.meta2.common import OUT, SEED, S, clean, cluster_boot, frames, git_rows, split_rows, wilson

INTAKE3_SOURCE = {**{f"H-IN3-{i:02d}": "academic" for i in range(1, 10)},
                  **{f"H-IN3-{i:02d}": "practitioner_social" for i in range(10, 14)}}
KEEP = ["id", "family", "cluster", "prior", "claim_type", "target", "target_detail", "persistence", "horizon",
        "model_class", "complexity", "complexity_tier", "mechanism", "breadth", "source", "turnover", "stage", "trading",
        "is", "ho", "pooled", "tier3a", "y_strict", "y_soft", "title"]


def m0_frozen_std(S_new: pd.DataFrame, fit: dict, B: int = 1000) -> dict:
    """M0 (Y ~ C) on S_new with C standardised by S_old's moments; cluster bootstrap."""
    from sklearn.linear_model import LogisticRegression

    def coef(d: pd.DataFrame) -> float:
        y = d["y_strict"].to_numpy(int)
        if len(np.unique(y)) < 2:
            return np.nan
        z = ((d["complexity"].to_numpy(float) - fit["c_mean"]) / fit["c_sd"]).reshape(-1, 1)
        return float(LogisticRegression(C=1.0, max_iter=5000).fit(z, y).coef_[0][0])

    est = coef(S_new)
    dr = cluster_boot(S_new, coef, B, SEED + 9)
    ok = dr[np.isfinite(dr)]
    return {"est": est, "lo": float(np.percentile(ok, 2.5)), "hi": float(np.percentile(ok, 97.5)),
            "p_pos": float(np.mean(ok <= 0)), "p_neg": float(np.mean(ok >= 0)), "draws": int(len(ok))}


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = git_rows()
    fr = frames(rows)
    df_old, df_new, reg = fr["df_old"], fr["df_new"], fr["reg"]
    _, new_rows, _, new_ids = split_rows(rows)
    S_old, S_new = S(df_old), S(df_new)
    S_all = pd.concat([S_old.assign(sample="old"), S_new.assign(sample="new")], ignore_index=True)
    res: dict = {"rows": {"total": fr["n_rows"], "old": fr["n_old_rows"], "new": fr["n_new_rows"]},
                 "new_ids": fr["n_new_ids"], "new_ids_missing_in_registry": fr["new_ids_missing_in_registry"],
                 "n_S_old": len(S_old), "n_S_new": len(S_new), "clusters_S_new": int(S_new["cluster"].nunique())}
    res["S_old_rate"] = wilson(int(S_old["y_strict"].sum()), len(S_old))
    res["S_new_rate"] = wilson(int(S_new["y_strict"].sum()), len(S_new))
    S_new_soft = df_new[(df_new["claim_type"] == "effect") & (df_new["target"] != "descriptive") & df_new["y_soft"].notna()]
    res["S_new_soft_rate"] = wilson(int(S_new_soft["y_soft"].sum()), len(S_new_soft))
    res["claim_types_new"] = df_new["claim_type"].value_counts().to_dict()
    res["verdict_combos_S_new"] = pd.Series([f"{a}|{b}" for a, b in zip(S_new["is"], S_new["ho"])]).value_counts().to_dict()

    # D-META2-1: frozen M2
    fit = F.fit_m2(S_old)
    res["m2_fit"] = {k: v for k, v in fit.items()}
    res["m2_reproduction"] = F.check_reproduction(fit)
    S_new = S_new.copy()
    S_new["p_m2"] = F.predict_frozen(S_new, fit)
    S_new["p_charter"] = F.charter_forecast(S_new)
    res["D1"] = {"m2": F.forecast_scores(S_new, "p_m2"), "charter": F.forecast_scores(S_new, "p_charter")}
    res["D1"]["classification"] = F.classify_m2(res["D1"]["m2"])
    res["D1"]["charter_classification"] = F.classify_m2(res["D1"]["charter"])
    Sns = S_new_soft.copy()
    Sns["p_m2"] = F.predict_frozen(Sns, fit)
    res["D1"]["m2_soft"] = F.forecast_scores(Sns, "p_m2", y="y_soft")
    res["D1"]["h9_signs"] = F.h9_signs(S_old, S_new)
    res["D1"]["m2_refit_new"] = F.refit_m2_boot(S_new)
    # leave-one-cluster-out AUC (information: is the ranking one program?)
    lo = {}
    for c in sorted(S_new["cluster"].unique()):
        d = S_new[S_new["cluster"] != c]
        lo[c] = F._auc(d["y_strict"].to_numpy(int), d["p_m2"].to_numpy(float))
    res["D1"]["auc_leave_one_cluster_out"] = lo

    # D-META2-2..6
    preds = {}
    for name, hid in (("persistence", "D-META2-2"), ("payer", "D-META2-3"), ("external", "D-META2-4"),
                      ("complexity", "D-META2-5"), ("stage", "D-META2-6")):
        preds[hid] = F.predictor_test(S_new, name)
    # sensitivities (information)
    alt = S_new.copy()
    alt["source"] = [INTAKE3_SOURCE.get(h, s) for h, s in zip(alt["id"], alt["source"])]
    sens = {"external_intake3_map": F.predictor_test(alt, "external")}
    alt2 = alt.copy()
    alt2["source"] = alt2["source"].replace({"academic": "external_strategy"})
    sens["external_incl_academic_intake3_map"] = F.predictor_test(alt2, "external")
    sens["persistence_S_old"] = F.predictor_test(S_old, "persistence", B=500)
    sens["stage_S_old"] = F.predictor_test(S_old, "stage", B=500)
    sens["payer_S_old"] = F.predictor_test(S_old, "payer", B=500)
    sens["complexity_m0_frozen_std"] = m0_frozen_std(S_new, fit)
    sens["stage3_new"] = RT.tables(S_new)["stage"]
    sens["persistence_new_soft"] = preds["D-META2-2"]["y_soft"]["classification"]
    res["predictors"] = preds
    res["predictor_sensitivity"] = sens
    res["charter_verdict"] = F.charter_verdict(res["D1"]["classification"], {k: v["classification"] for k, v in preds.items()})

    # outcome sensitivity (information): the 3a flag has no common schema (tier3a / tier_3a / section3a_flag / none), so
    # META's strict rule misses some 3a passes; Y_lenient = IS supports and HO not contradicting
    def y_len(df):
        ok = df["is"].notna() & df["ho"].notna()
        return np.where(ok, ((df["is"] == "supports") & (df["ho"] != "contradicts")).astype(float), np.nan)
    So, Sn = S_old.copy(), S_new.copy()
    So["y_len"], Sn["y_len"] = y_len(So), y_len(Sn)
    res["outcome_sensitivity"] = {
        "lenient_old": wilson(int(np.nansum(So["y_len"])), int(So["y_len"].notna().sum())),
        "lenient_new": wilson(int(np.nansum(Sn["y_len"])), int(Sn["y_len"].notna().sum())),
        "m2_lenient_new": F.forecast_scores(Sn, "p_m2", y="y_len", B=500),
        "persistence_lenient_new": F.predictor_test(Sn.assign(y_strict=Sn["y_len"], y_soft=Sn["y_soft"]), "persistence", B=500)["y_strict"],
        "stage_lenient_new": F.predictor_test(Sn.assign(y_strict=Sn["y_len"], y_soft=Sn["y_soft"]), "stage", B=500)["y_strict"],
        "section3a_flag_ids_new": ["H-IN3-08"],
    }

    # D-META2-7
    res["D7"] = F.prior_calibration_new(S_new)
    res["D7"]["all_claim_types_new"] = F.prior_calibration_new(df_new[df_new["y_strict"].notna()], B=500)
    res["D7"]["mean_prior_effect_old"] = float(S_old["prior"].astype(float).mean())
    res["D7"]["mean_prior_effect_new"] = float(S_new["prior"].astype(float).mean())
    res["D7"]["mean_prior_new_by_target"] = {t: {"n": int(len(g)), "mean_prior": float(g["prior"].mean()),
                                                 "rate": float(g["y_strict"].mean())} for t, g in S_new.groupby("target")}

    # D-META2-8
    res["D8"] = {"old": RT.tables(S_old), "new": RT.tables(S_new), "all": RT.tables(S_all),
                 "cells_all": RT.cell_table(S_all),
                 "replication_new": {c: RT.replication(S_new, c) for c in ("persistence", "target", "stage")},
                 "replication_all": {c: RT.replication(S_all, c) for c in ("persistence", "target", "stage", "sample")}}
    dd = S_all.copy()
    res["D8"]["detail_counts_all"] = {t: {"n": int(len(g)), "k": int(g["y_strict"].sum()),
                                          "n_new": int((g["sample"] == "new").sum()),
                                          "k_new": int(g.loc[g["sample"] == "new", "y_strict"].sum())}
                                      for t, g in dd.groupby(dd["target"] + "/" + dd["target_detail"].fillna(""))}

    # D-META2-9
    res["D9"] = DIR.table(S_all, reg, set(new_ids))

    # D-META2-10: survivors among the new ids
    surv = S_new[S_new["y_strict"] == 1]
    res["D10"] = {"survivors_new": surv[["id", "cluster", "target", "target_detail", "persistence", "stage", "is", "ho",
                                          "tier3a", "title"]].to_dict("records"),
                  "n_survivors_new": int(len(surv))}

    # D-META2-11
    res["D11"] = {"ranked": OD.score(res["D8"]["cells_all"], res["D9"])}
    res["D11"]["queue"] = OD.queue(res["D11"]["ranked"])

    # D-META2-12
    res["D12"] = {"corrections_new_rows": PR.corrections(new_rows), "diary_mistakes": PR.diary_mistakes(),
                  "post_hoc_new": PR.post_hoc_new(df_new, reg), "ledger_inconsistencies": PR.ledger_inconsistencies()}

    (OUT / "results.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    df_new[[c for c in KEEP if c in df_new.columns]].to_csv(OUT / "codes_new.csv", index=False, encoding="utf-8")
    df_old[[c for c in KEEP if c in df_old.columns]].to_csv(OUT / "codes_old.csv", index=False, encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps(clean({"n_S_new": r["n_S_new"], "S_new_rate": r["S_new_rate"], "D1": r["D1"]["classification"],
                            "auc": r["D1"]["m2"]["auc"], "preds": {k: v["classification"] for k, v in r["predictors"].items()},
                            "charter": r["charter_verdict"], "D7": r["D7"]["classification"],
                            "repro": r["m2_reproduction"]}), indent=1))
