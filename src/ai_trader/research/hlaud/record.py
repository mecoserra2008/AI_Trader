"""HLAUD bookkeeping (added after the run; not frozen): result rows via hypotheses.record (captured appends) and the
programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.hlaud.record rows diary
"""

from __future__ import annotations

import json
import sys

from . import common as C

DIARY_PATH = C.OUT / "diary_entries.json"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    r, a, pr = C.load("res_main.json"), C.load("res_arms.json"), C.load("premise.json")
    fam = C.ledger_family(C.FAM_LABEL)
    nf = C.n_trials(fam)
    out = []
    for seg, segname in (("is", "llm_in_sample"), ("ho", "clean_holdout")):
        m = r.get(seg)
        if not m:
            continue
        v = m.get("verdict", "inconclusive")
        p = m.get("p_upper_runtime") if m["dL"] > 0 else m.get("p_lower_runtime")
        metrics = {"dL": m["dL"], "G": m["G"], "L": m["L"], "lo": m.get("lo"), "hi": m.get("hi"), "families": m.get("families"),
                   "n_pairs": m["n_pairs"], "n_orig": m["n_orig"], "quantiles": r["quantiles"], "dm_t_diagnostic": m["dm_t_diagnostic"],
                   "p": p, "p_runtime_families": p, "holm": p, "noise_margin_noinfo": pr["noise_margin_noinfo"], "sidak_family": sidak(p, nf) if p is not None else None, "n_family": nf,
                   "ledger_family": fam, "registry_family": C.FAM_LABEL, "prior": C.PRIOR["AUD-BIAS-HALFLIFE"], "tier3a": False,
                   "power_x05": pr["power_support"], "premise_fix": pr["fix"]}
        if seg == "is":
            metrics["arms"] = {k: a[k] for k in ("two_speed", "shrink_family_mean", "rank_mean_spearman", "by_family", "by_period",
                                                 "target_30d", "target_365d")}
            metrics["panel2_v11_sleeves"] = a["panel2_v11_sleeves"]
            metrics["panel3_bystream"] = a["panel3_bystream"]
        lo, hi = m.get("lo"), m.get("hi")
        note = (f"HLAUD AUD-BIAS-HALFLIFE {segname}: dL = L_180 - L_inf = {m['dL']:+.4f} over {m['n_pairs']} stream-origins "
                f"({m['n_orig']} month-end origins; BOOKX 322 streams) vs lines {lo if lo is None else f'{lo:+.4f}'} / "
                f"{hi if hi is None else f'{hi:+.4f}'}; G = L_60 - L_180 = {m['G']:+.4f}; L_inf {m['L']['inf']:.4f}, L_180 "
                f"{m['L']['180']:.4f}, L_60 {m['L']['60']:.4f}; p {p:.4f}; noise margin (no-information worlds) "
                f"+{pr['noise_margin_noinfo']:.3f}"
                + ("; fragile: all of it from 2019-26H1 and XSEQ; COTX / TRENDSR-FUT lean to 180 d; family-mean shrinkage erases it"
                   if seg == "is" else "; 3 origins, power ~0"))
        out.append(C.record("AUD-BIAS-HALFLIFE", segname, v, metrics, note, data="data/research/hlaud/res_main.json"))
    b = pr["build"]
    out.append(C.record("D-HLAUD-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "biases_rb1": b["biases"],
                         "panel1": b["panel1"], "panel3": b["panel3"], "sleeve": {k: pr["sleeve"][k] for k in ("official_IS_sharpe_2005",
                         "official_sha16", "sleeve_sha16", "max_abs_diff", "panel2")}, "quantiles": pr["quantiles"],
                         "registered_F1_lines": pr["registered_F1_lines"], "fix": pr["fix"], "power_support": pr["power_support"],
                         "power_contradict": pr["power_contradict"], "later_power": pr["later_power"], "tier3a": False},
                        f"HLAUD premise descriptive (placeholder verdict); {pr['n_pass']} / {pr['n_checks']} checks; RB-1 exact "
                        "(bookx sha, biases.v1 EW weights on one slow and one fast rule, ROBTIME's sleeve rebuilt from V11U)",
                        data="data/research/hlaud/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


def diary() -> None:
    for e in json.loads(DIARY_PATH.read_text(encoding="utf-8")):
        C.diary(e["kind"], e["title"], e["body"], hyps=tuple(e.get("hyps", ("AUD-BIAS-HALFLIFE", "AUD-BIAS-HALFLIFE-L"))))
    C.log("[diary] done")


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
