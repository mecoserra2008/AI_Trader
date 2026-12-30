"""USHOL record step (bookkeeping; the registered statistics are run.py's, frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.ushol.record '{"premise": "...", "registered": "...", "ledger": "..."}'

Rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
D-USHOL-P pooled (descriptive); MEC-USHOL-CRY and OSA-USHOL-SIGMA llm_in_sample / clean_holdout; MEC-USHOL-BTCD llm_in_sample.
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.ushol import common as C

DATA = "data/research/ushol/res.json; data/research/ushol/premise.json; research/reports/ushol_2026-12-30.md"
K = ("n", "lr", "lb90", "ub90", "null_q05", "null_median", "p_low", "p_high", "pass", "contra", "verdict")


def _r(r: dict) -> dict:
    out = {k: r.get(k) for k in K}
    out["segments"] = r.get("segments")
    return out


def _f(r: dict) -> str:
    return f"lr {r['lr']:+.3f} (90 % [{r['lb90']:+.3f}, {r['ub90']:+.3f}], null q05 {r['null_q05']:+.3f}, p_low {r['p_low']:.3f}, n {r['n']})"


def main(commits: dict) -> list[dict]:
    pr, r = C.load("premise.json"), C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    M = r["multiplicity"]
    rows = [C.record("D-USHOL-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "rb": {k: pr["rb"][k] for k in ("h_w1_ho_exact", "rv_equal", "rv_equal_n", "rv_equal_max_rel")}, "calendar_gap_n": pr["calendar"]["gap_n"],
        "only_gap": pr["calendar"]["only_gap"], "only_hand": pr["calendar"]["only_hand"], "counts": pr["counts"], "registered_rule": pr["registered_rule"],
        "ps_cry": {"is": pr["ps_cry"]["is"], "ho": pr["ps_cry"].get("ho")}, "ps_btcd": pr["ps_btcd"]["is"],
        "sigma": {"m_is": [pr["sigma"]["is"]["m_pass"], pr["sigma"]["is"]["m_contra"]],
                  "m_ho": [pr["sigma"]["ho"]["m_pass"], pr["sigma"]["ho"]["m_contra"]] if pr["sigma"]["ho"] else None,
                  "is_by_scale": pr["sigma"]["is"]["by_scale"]}},
        note="USHOL premise outputs (descriptive): QQQ-gap NYSE holidays equal the rule-based list; RB-1 H-W1 exact and BTC RV24 equal SIGHAR's panel; "
             "matched rule fixed from counts; PS-1(d) design-null calibration and IP-1 power.", data=DATA, registry=reg)]
    cry, arms = r["MEC-USHOL-CRY"], r["CRY_arms"]
    arm_txt = "; ".join(f"{k} {v['is']['lr']:+.3f} [{v['is']['lb90']:+.3f}, {v['is']['ub90']:+.3f}]" for k, v in arms.items())
    common = {"family": "TRAIT", "ledger_family": "FORECAST", "n_trials": M["n_trials"], "holm": M["holm"], "block_is_verdicts": M["block_is_verdicts"],
              "decisive_p": M["decisive_p"], "sidak": M["sidak"], "rule": r["rule"]}
    for seg, key, v in (("llm_in_sample", "is", cry["verdict_is"]), ("clean_holdout", "ho", cry["verdict_ho"])):
        cell = cry.get(key)
        note = (f"BTC UTC-day RV24 (bn1h) on NYSE-holiday weekdays vs matched days ({r['rule']} rule): IS pooled 2021-26H1 {_f(cry['is'])}; per era "
                + ", ".join(f"{s} {x['lr']:+.3f} [{x['lb90']:+.3f}, {x['ub90']:+.3f}] n {x['n']}" for s, x in cry["is"]["segments"].items())
                + (f"; HO {_f(cry['ho'])}" if cry.get("ho") else "") + f". Arms (IS lr, 90 %): {arm_txt}.")
        rows.append(C.record("MEC-USHOL-CRY", seg, M["block_is_verdicts"]["MEC-USHOL-CRY"] if seg == "llm_in_sample" else v, {
            **base, **common, "kind": "mechanical", "prior": C.PRIOR["MEC-USHOL-CRY"], "cell": _r(cell) if cell else None,
            "segment_verdicts": {"llm_in_sample": cry["verdict_is"], "clean_holdout": cry["verdict_ho"]}, "arms": arms,
            "used": cry["used"], "premise_power": pr["ps_cry"]}, note=note, data=DATA, registry=reg))
    sig = r["OSA-USHOL-SIGMA"]
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        c, ru = sig[key]["cell"], sig[key]["rule"]
        v = M["block_is_verdicts"]["OSA-USHOL-SIGMA"] if seg == "llm_in_sample" else sig["verdict_ho"]
        note = (f"QLIKE of 0.64 x corrected house vs corrected house (1.33 x 24 sigma_1h^2) on holiday 00:00 UTC origins, bn1h coins: {key} ratio "
                f"{c['ratio']:.4f}, zbar {c['zbar']:+.4f} (SE {c['se_z']:.4f}, M_PASS {ru.get('m_pass')}), dbar {c['dbar']:+.4f} (SE {c['se_d']:.4f}, "
                f"M_CONTRA {ru.get('m_contra')}), {c['n_days']} days; own rule {ru['verdict']}. Arms: "
                + "; ".join(f"{k} ratio {a['cell']['ratio']:.4f} ({a['rule']['verdict']})" for k, a in sig["arms"].items()) + ".")
        rows.append(C.record("OSA-USHOL-SIGMA", seg, v, {
            **base, **{**common, "family": "DESKAUD"}, "kind": "own structural vs alternative", "prior": C.PRIOR["OSA-USHOL-SIGMA"],
            "cell": c, "rule": ru, "segment_verdicts": {"llm_in_sample": sig["verdict_is"], "clean_holdout": sig["verdict_ho"]},
            "arms": sig["arms"], "used": sig[key]["used"], "premise": {"is": pr["sigma"]["is"]["by_scale"], "ho": (pr["sigma"]["ho"] or {}).get("by_scale")}},
            note=note, data=DATA, registry=reg))
    b = r["MEC-USHOL-BTCD"]
    note = (f"BTC-USD daily ln|r| on NYSE-holiday weekdays vs matched days, 2015-2020: {_f(b['is'])}; "
            + ", ".join(f"{s} {x['lr']:+.3f} [{x['lb90']:+.3f}, {x['ub90']:+.3f}] n {x['n']}" for s, x in b["is"]["segments"].items())
            + ". No clean_holdout (the design is pre-2021 by construction).")
    rows.append(C.record("MEC-USHOL-BTCD", "llm_in_sample", M["block_is_verdicts"]["MEC-USHOL-BTCD"], {
        **base, **common, "kind": "mechanical", "prior": C.PRIOR["MEC-USHOL-BTCD"], "cell": _r(b["is"]), "own_verdict": b["verdict_is"],
        "used": b["used"], "premise_power": pr["ps_btcd"]}, note=note, data=DATA, registry=reg))
    return rows


if __name__ == "__main__":
    out = main(json.loads(sys.argv[1]))
    for row in out:
        print(row["id"], row["segment"], row["verdict"])
    sys.exit(0)
