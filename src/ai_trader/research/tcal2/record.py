"""D-TCAL-2: assemble the descriptive row (one pooled row; verdict 'inconclusive' is the registered placeholder).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal2.record   # appends to research/hypotheses_results.jsonl
"""

from __future__ import annotations

import json

from ai_trader.research.tcal2 import common as C

HID = "D-TCAL-2"


def _r(x, n=4):
    return round(float(x), n) if x is not None else None


def metrics() -> dict:
    rep = json.loads((C.OUT / "repro.json").read_text(encoding="utf-8"))
    fi = json.loads((C.OUT / "fit_info.json").read_text(encoding="utf-8"))
    de = json.loads((C.OUT / "describe.json").read_text(encoding="utf-8"))
    dh = json.loads((C.OUT / "describe_hours.json").read_text(encoding="utf-8"))
    va = json.loads((C.OUT / "validate.json").read_text(encoding="utf-8"))
    doc = json.loads(C.MODEL_PATH.read_text(encoding="utf-8"))
    m: dict = {"tool_version": C.TOOL_VERSION, "model_sha256": fi["model_sha256"], "validated_sha256": va["model_sha256"],
               "step1_repro": rep["check"], "step3_fit": fi["info"], "validation_days": va["days"]}
    m["step2_cause"] = {c: {"cell_ln_start_over_median": _r(de[c]["cell"]["ln_start_over_median"]),
                            "cell_ln_median_over_tcal_v1": _r(de[c]["cell"]["ln_median_over_tcal_v1"]),
                            "cell_ln_median_over_optw2_v1": _r(de[c]["cell"]["ln_median_over_optw2_v1"]),
                            "all_ln_median_over_optw2_v1": _r(de[c]["all"]["ln_median_over_optw2_v1"]),
                            "h08_mean_ln_start_over_median": _r(dh[c]["08"]["mean_all"]), "h08_cell_median": _r(dh[c]["08"]["cell"]),
                            "cell_ln_median_over_optw2_v1_by_year": {y: _r(v["ln_median_over_optw2_v1"]) for y, v in de[c]["by_year_cell"].items()}}
                        for c in C.COINS}
    m["betas_2026_12"] = {c: {"v2": doc["models"][c]["2026-12"]["beta"], "v2r": doc["alternate_v2r_trailing12"][c]["2026-12"]["beta"],
                              "v2t": doc["tcal_form_v2t"][c]["beta"], "optw2_v1": doc["old"]["optw2_v1"]["2026-12"][c]["beta"],
                              "tcal_v1": doc["old"]["tcal_v1"]["beta"][c]} for c in C.COINS}
    m["oos_primary"] = {c: {k: {kk: _r(vv) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in va["primary"][c].items()}
                        for c in C.COINS}
    m["oos_all_hours"] = {c: {k: {"mae_cell": _r(v["mae_cell"]), "mae_all": _r(v["mae_all"]), "n_cell": v["n_cell"], "n_all": v["n_all"]}
                              for k, v in va["secondary_all_hours"][c].items()} for c in C.COINS}
    m["criterion"] = va["criterion"]
    m["recommendation"] = va["recommendation"]
    return m


def main() -> dict:
    from ai_trader.research.hypotheses import record

    m = metrics()
    note = ("Tool recalibration (descriptive, no prior, no trial; family TCAL). v2 "
            + ("PASSES" if m["criterion"]["v2"]["pass"] else "FAILS") + " the registered out-of-sample criterion; recommendation: "
            + m["recommendation"] + ". Shadow only: svix_fwd / H-SVIX-F1 keep OPTW2 v1.")
    return record(HID, "pooled", "inconclusive", m, note=note, data="data/research/tcal2/, data/models/tcal_v2/cost_model_v2.json")


if __name__ == "__main__":
    print(json.dumps(main()["metrics"]["criterion"]))
