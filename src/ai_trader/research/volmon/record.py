"""Record the VOLMON verdicts (registered 8ccdc7b) from data/research/volmon/{crypto,book,futures}.json into
research/hypotheses_results.jsonl (one row per hypothesis and segment, failures included).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.volmon.record
"""

from __future__ import annotations

import json

from ai_trader.research.hypotheses import record as rec
from ai_trader.research.volmon import crypto as C

DATA = "data/research/volmon/{crypto,book,futures}.json; crypto_daily.npz; futures_streams.parquet"


def _load(name: str) -> dict:
    return json.loads((C.OUT / f"{name}.json").read_text(encoding="utf-8"))


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> list[dict]:
    cr, bk, fu = _load("crypto"), _load("book"), _load("futures")
    rows = []
    segs = ("llm_in_sample", "clean_holdout")
    cmp_key = {"H-VOLMON-1": ("vs", "U1-ACFR"), "H-VOLMON-3": ("vs", "U3-ACFR"), "H-VOLMON-4": ("vs", "U4-ACFR")}
    for hid in ("H-VOLMON-1", "H-VOLMON-2", "H-VOLMON-3", "H-VOLMON-4", "H-VOLMON-7"):
        v = cr["verdicts"][hid]
        for sg in segs:
            S = cr["segments"][sg]
            if hid in cmp_key:
                a, b = cmp_key[hid]
                main_cmp = S[a][b]
                var = b
            elif hid == "H-VOLMON-2":
                main_cmp, var = S["U1-ACFR_vs_U1-BC"], "U1-ACFR"
            else:
                main_cmp, var = S["es_ratio_U1-ACFR_vs_A0"], "U1-ACFR"
            m = {"hypothesis_verdict": v["verdict"], "comparison": main_cmp, "variant_book": S["books"][var], "A0_book": S["books"]["A0"],
                 "six_coin": {"variant": S["books6"][var], "A0": S["books6"]["A0"], "diff": S["vs6"].get(var)},
                 "break_even": S["break_even"].get(var), "n_trials_dsr": cr["n_trials"]}
            if hid == "H-VOLMON-1":
                m.update({"placebo_shuffle": S["placebo_shuffle"], "placebo_lag_diff": S["placebo_lag_diff"], "placebo_gate": v.get("placebo_gate"),
                          "neighbourhood": {n: S["vs"][n] for n in S["vs"] if n.startswith("U1-ACFR-")},
                          "other_forecasters": {n: S["vs"][n] for n in ("U1-M2", "U1-HAR", "U1-BC")}, "dsr_is": cr["dsr_primary_is"] if sg == "llm_in_sample" else None})
            if hid == "H-VOLMON-4":
                m["theta_neighbourhood"] = {n: S["vs"][n] for n in ("U4-ACFR-t1.25", "U4-ACFR-t2.0", "U4-M2", "U4-HAR")}
            if hid == "H-VOLMON-3":
                m["other_forecasters"] = {n: S["vs"][n] for n in ("U3-M2", "U3-HAR")}
            if hid == "H-VOLMON-7":
                m["vol_cv"] = S["vol_cv_U1-ACFR_vs_A0"]
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note="VOLMON crypto L20 spec A daily R book, 2023-02-01 .. 2026-12-18; section-3a tier"))
    for hid, key in (("H-VOLMON-5", "H5"), ("H-VOLMON-6", "H6"), ("H-VOLMON-9", "H9")):
        v = bk["verdicts"][hid]
        for sg in segs:
            m = {"hypothesis_verdict": v["verdict"], "v1c": bk[key]["v1c"][sg], "v1cP": bk[key]["v1cP"][sg], "reconcile_v1c": bk["reconcile_max_abs"]}
            if key == "H5":
                m["a_summary"] = bk["H5_a_summary"]
            if key == "H6":
                m["rewalk_corr_vs_XTA"] = bk["H6_reconcile_corr_A0_vs_XTA"]
                m["rewalk_corr_vs_WS16"] = bk["H6_reconcile_corr_A0_vs_WS16"]
            if key == "H9":
                m["inc_vs_official"] = bk["H9_inc_vs_official"]["v1c"][sg]
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note="VOLMON Book v1c marginal / normaliser test (paired stationary bootstrap of daily book returns)"))
    for hid in ("H-VOLMON-F0", "H-VOLMON-8"):
        v = fu["verdicts"][hid]
        for sg in segs:
            if hid == "H-VOLMON-F0":
                m = {"hypothesis_verdict": v["verdict"], "qlike": fu["F0"][sg], "by_class_is": fu["F0"]["by_class_is"], "har_coefs_last": list(fu["har_coefs"].items())[-1]}
            else:
                m = {"hypothesis_verdict": v["verdict"], "v11": fu["V11"][sg], "reconcile": fu["reconcile_inc_vs_bookx"], "har_sigma_coverage": fu["har_sigma_coverage"],
                     "har_over_blended": fu["har_over_blended_sigma"]}
            rows.append(rec(hid, sg, v[sg], m, data=DATA, note="VOLMON futures (46 TRENDSR markets), asset class validated separately"))
    return rows


if __name__ == "__main__":
    out = main()
    print(len(out), "rows recorded")
