"""BKTIER bookkeeping: result rows via hypotheses.record (captured appends) and one diary entry. Not frozen (added after
the run). Rows are captured LF under data/research/bktier/append/ for the commit on origin's blobs.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bktier.record
"""

from __future__ import annotations

from ai_trader.research import ledger as LG
from ai_trader.research.bystream import common as BS

from . import common as C

CAP = C.OUT / "append"
DATA = "data/research/bktier/res.json, premise.json (bookx/streams.parquet sha 54d7badbf0b34857)"
V = "bktier.v1"


def sidak(p: float, n: int) -> float:
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** n)


def main() -> None:
    pr, rs = C.load("premise.json"), C.load("res.json")
    nF, nT, nP = LG.n_trials("FORECAST"), LG.n_trials("TREND"), LG.n_trials("PROGRAM")
    common = {"premise_commit": "6c042fb", "registered_commit": "3139b92", "ledger_commit": "8961f84", "run_code": "bktier.run frozen at 6c042fb"}
    # ---------------------------------------------------------------- AUD-BOOKTIER-WF
    A = rs["AUD"]
    margin_is = A["IS"]["D"] - A["IS"]["lines"]["hi"]
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        r = A[key]
        m = {"D_mean": r["D"], "sr_selected_pooled": r["sr_S_pooled"], "sr_eligible_pooled": r["sr_E_pooled"], "lines": r["lines"],
             "p": r["p"], "p_decisive": r["p"]["max"], "sidak_FORECAST": sidak(r["p"]["max"], nF), "n_trials_FORECAST": nF,
             "sidak_PROGRAM": sidak(r["p"]["max"], nP), "n_trials_PROGRAM": nP,
             "per_origin": [{k: v for k, v in x.items() if k != "selected"} for x in r["per_origin"]],
             "power_x05_premise": pr["aud"][key]["power_k05_x05"], "size_premise": pr["aud"][key]["size"],
             "kind": "audit (measurement)", "tier3a": False} | common
        if key == "IS":
            m |= {"margin_over_hi": margin_is, "premise_expected_hi": pr["aud"]["IS"]["lines_real"]["hi_with_boot"],
                  "arms": {k: ({kk: vv for kk, vv in v.items() if kk != "per_origin"} if isinstance(v, dict) else v) for k, v in A["arms"].items()}}
        note = ("mechanical verdict per registration 3139b92 (widest of random / persistent random / family permutation / centred "
                "bootstrap; pooled selected-book Sharpe clause)")
        if key == "IS":
            note += (f"; FRAGILE: mean D {r['D']:.3f} exceeds the family-permutation q95 {r['lines']['hi']:.3f} by {margin_is:.3f} "
                     f"(decisive p {r['p']['max']:.3f}); the U (323) arm is inconclusive (p 0.059); within TRENDSR the rule adds nothing "
                     "(D 0.03, p 0.19); the gap is mostly the eligible book's loss (pooled Sharpe -1.51) and family mix")
        BS.record("AUD-BOOKTIER-WF", seg, r["verdict"], m, note, data=DATA, programme="BKTIER", version=V, cap_dir=CAP)
    BS.record("AUD-BOOKTIER-WF", "pooled", A["IS"]["verdict"] if A["IS"]["verdict"] == A["HO"]["verdict"] else "inconclusive",
              {"llm_in_sample": A["IS"]["verdict"], "clean_holdout": A["HO"]["verdict"], "tier3a": False} | common,
              "pooled per protocol", data=DATA, programme="BKTIER", version=V, cap_dir=CAP)
    # ---------------------------------------------------------------- OVL-BOOKX-ROBFILT
    R = rs["ROBFILT"]
    margin_rf = R["IS"]["D"] - R["IS"]["lines"]["hi"]
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        r = R[key]
        m = {"D": r["D"], "sr_filtered": r["sr_filtered"], "sr_all_eligible": r["sr_all"], "lines": r["lines"], "p": r["p"],
             "p_decisive": r["p"]["max"], "sidak_TREND": sidak(r["p"]["max"], nT), "n_trials_TREND": nT,
             "sidak_PROGRAM": sidak(r["p"]["max"], nP), "n_trials_PROGRAM": nP, "counts": r["counts"],
             "power_x05_premise": pr["rf"][key]["power_k05_x05"], "size_premise": pr["rf"][key]["size"],
             "kind": "overlay (edge)", "tier3a": False} | common
        if key == "IS":
            m |= {"margin_over_hi": margin_rf, "premise_expected_hi": pr["rf"]["IS"]["lines_real"]["hi_with_boot"], "periods": R["periods"]}
        note = "mechanical verdict per registration 3139b92 (widest of random at count / 12-month persistent random / family permutation / centred bootstrap)"
        if key == "IS":
            note += (f"; FRAGILE: D {r['D']:.3f} exceeds the family-permutation q95 {r['lines']['hi']:.3f} by {margin_rf:.3f} (decisive p "
                     f"{r['p']['max']:.3f}; below the premise's expected line {pr['rf']['IS']['lines_real']['hi_with_boot']:.3f}); the filtered "
                     "book itself has IS Sharpe -0.06 (it loses less than the all-eligible book, -1.04); no tier 3a (HO not passed)")
        BS.record("OVL-BOOKX-ROBFILT", seg, r["verdict"], m, note, data=DATA, programme="BKTIER", version=V, cap_dir=CAP)
    BS.record("OVL-BOOKX-ROBFILT", "pooled", R["IS"]["verdict"] if R["IS"]["verdict"] == R["HO"]["verdict"] else "inconclusive",
              {"llm_in_sample": R["IS"]["verdict"], "clean_holdout": R["HO"]["verdict"], "tier3a": False} | common,
              "pooled per protocol", data=DATA, programme="BKTIER", version=V, cap_dir=CAP)
    # ---------------------------------------------------------------- D-ids (descriptive)
    BS.record("D-BKTIER-P", "llm_in_sample", "inconclusive",
              {"checks": pr["checks"], "all_pass": pr["all_pass"], "rb1": pr["rb1"], "counts": pr["counts"],
               "origins": {k: {kk: v[kk] for kk in ("eligible", "R15s", "R15io", "R05s", "R15s_by_family", "days")} for k, v in pr["origins"].items()},
               "aud_size_power": {s: {k: v for k, v in pr["aud"][s].items() if k.startswith(("size", "power"))} for s in ("IS", "HO")},
               "rf_size_power": {s: {k: v for k, v in pr["rf"][s].items() if k.startswith(("size", "power"))} for s in ("IS", "HO")},
               "rf_counts": pr["rf_counts"], "later_proxy": {k: v for k, v in pr["later_proxy"].items() if not isinstance(v, dict)},
               "descriptive": True, "tier3a": False} | common,
              "BKTIER premise: RB-1 4 / 4 exact; in-world calibrated lines; IP-1 later reads not registrable", data=DATA,
              programme="BKTIER", version=V, cap_dir=CAP)
    BS.record("D-BKTIER-DESIGN", "llm_in_sample", "inconclusive",
              {"design": {f: {k: v[k] for k in ("commit", "date", "n_streams", "stream_start_min")} for f, v in pr["design"].items()},
               "share_before_design_IS": 1.0, "descriptive": True, "tier3a": False} | common,
              "every family first registered 2026-11-27 .. 12-22, after every IS origin's history and forward window", data=DATA,
              programme="BKTIER", version=V, cap_dir=CAP)
    body = (
        "BKTIER (IDEATION-26 programme 1) audited the book tier's 3a admission rule walk-forward and tested a stability filter on "
        "BOOKX's 322 streams (U'). Premise 6c042fb (committed alone), registration 3139b92, ledger 8961f84; run code frozen at "
        "6c042fb.\n\n"
        f"AUD-BOOKTIER-WF IS: mean D {A['IS']['D']:.3f} over 7 origins (selected minus eligible equal-risk book, 12-month forward "
        f"Sharpe) against the widest line {A['IS']['lines']['hi']:.3f} (family permutation); decisive p {A['IS']['p']['max']:.3f}; selected "
        f"book pooled Sharpe {A['IS']['sr_S_pooled']:.2f} vs eligible {A['IS']['sr_E_pooled']:.2f}: SUPPORTS mechanically, fragile "
        f"(margin {margin_is:.3f}; the U 323 arm p 0.059; within TRENDSR D 0.03). HO: D {A['HO']['D']:.2f} vs hi {A['HO']['lines']['hi']:.2f}: "
        "inconclusive (p 0.055). Top-k by IS Sharpe at matched count does worse (pooled -0.72; the p rule is ahead by 0.92 D). "
        "p < 0.05 supports (p 0.032); adding the IS-only cells is inconclusive.\n\n"
        f"OVL-BOOKX-ROBFILT IS: D {R['IS']['D']:.3f} vs hi {R['IS']['lines']['hi']:.3f}: SUPPORTS mechanically, fragile (p 0.046); the "
        f"filtered book's own Sharpe is {R['IS']['sr_filtered']:.2f} (all eligible {R['IS']['sr_all']:.2f}); HO D {R['HO']['D']:.2f}: "
        "inconclusive. No tier 3a.\n\n"
        "Reading: the tier's admissions beat random picks of eligible streams by about the width of the family-permutation line; "
        "most of the edge over the eligible book is family mix (trend) and the eligible book's losses. Every stream family was "
        "designed after every IS window (D-BKTIER-DESIGN). Book-tier admission is the user's decision; nothing applied. Report "
        "research/reports/bktier_2027-01-02.md.\n\n"
        "Mistakes: one stray bare python3 invocation with no input (no read, no write) while inspecting files; one intermediate "
        "temp file written to /tmp instead of the scratchpad; the first calibration read planted worlds against real-data lines "
        "(power 0.012) and was replaced before registration.")
    BS.diary("result", "BKTIER: the 3a tier's picks beat random eligible picks by a hair; stability filter likewise", body,
             hyps=["AUD-BOOKTIER-WF", "OVL-BOOKX-ROBFILT", "D-BKTIER-P", "D-BKTIER-DESIGN"], tags=("BKTIER",), cap_dir=CAP)
    print("recorded; FORECAST", nF, "TREND", nT, "PROGRAM", nP)


if __name__ == "__main__":
    main()
