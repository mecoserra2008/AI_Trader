"""COTRISK result rows (block COTR, registered f54827f): one pooled row per descriptive / rule id, one llm_in_sample and one
clean_holdout row per H-COTR id, failures and untested ids included. Every row carries a top-level `tier3a` boolean
(META2 rule 3; true only for a book id whose trade-off route holds). A copy of every written row goes to
data/research/cotrisk/result_rows.jsonl so the commit appends exactly these lines to the HEAD blob.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.record     # after all stages
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research import hypotheses as H
from ai_trader.research.cotrisk import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
DATA = "data/research/cotrisk/"


def _r(x, n=5):
    if isinstance(x, float):
        return round(x, n) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    return x


def _write(hid: str, seg: str, verdict: str, metrics: dict, note: str) -> dict:
    row = H.record(hid, seg, verdict, _r(C.jsonable(metrics)), note=note, data=DATA)
    with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def load() -> dict:
    j = {k: json.loads(C.out(f"{k}.json").read_text(encoding="utf-8")) for k in ("panel", "v11", "badweeks", "book")}
    j["panel_uncleaned"] = json.loads(C.out("panel_uncleaned.json").read_text(encoding="utf-8"))
    return j


def dsr_forecast(n: int) -> dict:
    """DSR of the H-COTR-1o per-date QLIKE gain series (weekly, x sqrt(52)); cross-trial variance from the 5 variants."""
    from ai_trader.research.metals import book as MB

    s = pd.read_parquet(C.out("wf_gain_primary.parquet"))["qlike_gain"].to_numpy()
    srs = []
    for nm in ("primary", "legacy_only", "side_net", "z52", "z260"):
        x = pd.read_parquet(C.out(f"wf_gain_{nm}.parquet"))["qlike_gain"].to_numpy()
        srs.append(float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(52)))
    return {**MB.dsr(s, srs, n, 52.0), "variant_sharpes": srs}


def verdicts(j: dict) -> dict:
    """All segment and overall verdicts by the registered rules."""
    P, Vv, B = j["panel"], j["v11"], j["badweeks"]
    hs = j["book"]["holm_secondaries"]
    out = {}

    def panel_like(r, p_claim: float):
        """IS verdict with the claim-direction p given (raw for the primary, Holm-adjusted for secondaries); HO per-date."""
        i, h = r["IS"], r["HO"]
        vi = C.seg_verdict(i["beta_c"], p_claim, i["p_lt0"])
        vh = C.seg_verdict(h["mean_slope"], h["p_gt0"], h["p_lt0"])
        return vi, vh, C.combine(vi, vh, h["mean_slope"])

    out["H-COTR-1"] = panel_like(P["H-COTR-1"], P["H-COTR-1"]["IS"]["p_gt0"])
    out["H-COTR-1a"] = panel_like(P["H-COTR-1a"], hs["H-COTR-1a"])
    i, h = P["H-COTR-1o"]["IS"], P["H-COTR-1o"]["HO"]
    vi = C.seg_verdict(i["mean_diff"], hs["H-COTR-1o"], i["p_lt0"])
    vh = C.seg_verdict(h["mean_diff"], h["p_gt0"], h["p_lt0"])
    out["H-COTR-1o"] = (vi, vh, C.combine(vi, vh, h["mean_diff"]))
    for hid, r in P["class"].items():
        i, h = r["IS"], r["HO"]
        vi = C.seg_verdict(i["beta_c"], i["p_gt0_holm7"], i["p_lt0_holm7"])
        vh = C.seg_verdict(h["mean_slope"], h["p_gt0"], h["p_lt0"])
        out[hid] = (vi, vh, C.combine(vi, vh, h["mean_slope"]))
    r2 = Vv["H-COTR-2"]
    best = r2["best"]
    pneg = hs["H-COTR-2"]
    vi = "supports" if (r2["IS"]["beta"][best] < 0 and pneg < 0.05) else (
        "contradicts" if (any(r2["IS"]["beta"][k] > 0 and r2["IS"]["p_gt0"][k] < 0.05 for k in r2["IS"]["beta"])
                          and not any(r2["IS"]["beta"][k] < 0 and r2["IS"]["p_lt0"][k] < 0.05 for k in r2["IS"]["beta"])) else "inconclusive")
    hb = r2["HO"][best]
    vh = C.seg_verdict(hb["mean_slope"], hb["p_gt0"], hb["p_lt0"], sign=-1)
    out["H-COTR-2"] = (vi, vh, C.combine(vi, vh, hb["mean_slope"], sign=-1))
    r3 = Vv["H-COTR-3"]
    vi = C.seg_verdict(r3["IS"]["coef_a"], hs["H-COTR-3"], r3["IS"]["p_lt0"])
    vh = C.seg_verdict(r3["HO"]["mean_diff"], r3["HO"]["p_gt0"], r3["HO"]["p_lt0"])
    out["H-COTR-3"] = (vi, vh, C.combine(vi, vh, r3["HO"]["mean_diff"]))
    r4 = B["H-COTR-4"]
    vi = C.seg_verdict(r4["IS"]["diff"], hs["H-COTR-4"], r4["IS"]["p_lt0"])
    mw = r4["HO"]["mw_with"].get("p_greater", 1.0)
    vh = "supports" if (r4["HO"]["diff"] > 0 and mw < 0.05) else "inconclusive"
    out["H-COTR-4"] = (vi, vh, C.combine(vi, vh, r4["HO"]["diff"]))
    bk = j["book"]
    for hid in ("H-COTR-5", "H-COTR-5s"):
        if hid in bk:
            out[hid] = (bk[hid]["llm_in_sample"], bk[hid]["clean_holdout"], bk[hid]["verdict"])
        else:
            out[hid] = ("inconclusive", "inconclusive", "inconclusive")
    return out


def run() -> int:
    from ai_trader.research import ledger as L

    if C.out("result_rows.jsonl").exists():
        raise SystemExit("result_rows.jsonl exists: rows were already recorded")
    j = load()
    P, Vv, B, BK, U = j["panel"], j["v11"], j["badweeks"], j["book"], j["panel_uncleaned"]
    V = verdicts(j)
    n_fc = L.n_trials("FORECAST")
    dsr = dsr_forecast(n_fc + C.K_COTR)
    j["verdicts"] = V
    C.out("verdicts.json").write_text(json.dumps({"verdicts": V, "dsr_forecast": C.jsonable(dsr), "N_FORECAST": n_fc}, indent=1), encoding="utf-8")
    d = {"descriptive": True, "tier3a": False}
    n = 0
    _write("D-COTR-0", "pooled", "inconclusive",
           {**d, "a_y21": P["D-COTR-0"]["a_y21"], "b_pit": P["D-COTR-0"]["b_pit"], "c_v11": Vv["D-COTR-0_c"], "c_v1c": "futtail.common.load_book reconciles (< 1e-10) or raises",
            "d_futtail_auc": B["D-COTR-0_d"]},
           "All reproductions pass: cotx y21 recomputed exactly (36,210 rows, max diff 0.0); 0 origins at or before their release date; V11 = trendsr V11_trendonly; v1c compose reconciles; FUT-TAIL walk-forward AUC 0.6647 with scores identical to wf_scores.parquet. 'inconclusive' is the descriptive placeholder. Data-validity rule added after the first run (diary mistake): 2 glitch pairs (6J 2001-12-17/18, PL 2000-04-25/26) and 34 gap-spanning returns set to missing.")
    n += 1
    tests = {"H-COTR-1": P["H-COTR-1"], "H-COTR-1a": P["H-COTR-1a"], "H-COTR-1o": P["H-COTR-1o"]}
    notes = {
        "H-COTR-1": "Primary. IS beta 0.0288 per unit |z| on log next-20 against-crowd RS beyond HAR-RS (DK t 2.80, p 0.0026; 2-way t 3.55; Huber t 4.57; partial r 0.026: about +6 % semivariance at |z| = 2). HO per-date slope -0.020 (t -0.50, 21 dates): inconclusive, as expected for a 4-week claim. ROBUST (D-COTR-1R) but the with-crowd side rises as much (RSw beta 0.027, t 2.61; asymmetry H-COTR-1a t 0.14): crowding predicts slightly more total volatility, not risk against the crowd. First run before the data-validity fix: beta 0.0281, t 2.69 (same verdict).",
        "H-COTR-1a": "Asymmetry (against minus with) IS beta 0.0018 (DK t 0.14): no against-the-crowd tilt. HO per-date slope +0.166 (t 2.30, p 0.016, 21 dates) supports, unconfirmed by IS: inconclusive.",
        "H-COTR-1o": "Walk-forward 2010-2026H1 (824 dates): QLIKE gain of adding |z| to HAR-RS +0.00016 (t 0.62), OOS R^2 on log +0.0006: no out-of-sample value. HO -0.0004 (t -0.69). First run before the data-validity fix showed -0.0086 (t -29.9), an artefact of one 6J price glitch inflating the smearing factor (diary mistake).",
    }
    for hid, r in tests.items():
        for s in ("IS", "HO"):
            m = {"tier3a": False, "verdict_overall": V[hid][2], **{k: v for k, v in r[s].items()}}
            if hid == "H-COTR-1" and s == "IS":
                m.update({"huber": r["huber"], "robustness": P["D-COTR-1R"]["classification"], "uncleaned_first_run": U["H-COTR-1"]["IS"]})
            if hid == "H-COTR-1o" and s == "IS":
                m.update({"holm5_p": BK["holm_secondaries"]["H-COTR-1o"], "dsr": dsr, "N": n_fc + C.K_COTR, "uncleaned_first_run": {k: U["H-COTR-1o"]["IS"][k] for k in ("mean_diff", "t", "oos_r2_log")}})
            if hid == "H-COTR-1a" and s == "IS":
                m["holm5_p"] = BK["holm_secondaries"]["H-COTR-1a"]
            _write(hid, SEG[s], V[hid][0] if s == "IS" else V[hid][1], m, f"{hid} overall {V[hid][2]}. " + notes[hid])
            n += 1
    for hid, r in P["class"].items():
        for s in ("IS", "HO"):
            m = {"tier3a": False, "verdict_overall": V[hid][2], "class": r["class"], "markets": r["markets"], **r[s]}
            if s == "IS":
                m.update({"class_p015": r["class_p015"], "parent": "H-COTR-1", "parent_class_reads": 7})
            i, h = r["IS"], r["HO"]
            _write(hid, SEG[s], V[hid][0] if s == "IS" else V[hid][1], m,
                   f"{hid} ({r['class']}) overall {V[hid][2]}. IS beta {i['beta_c']:.4f} (DK t {i['t_dk']:.2f}, Holm-7 p {i['p_gt0_holm7']:.3f}); HO slope {h['mean_slope']:.3f} (t {h['t']:.2f}, {h['T']} dates). class_p015 = {r['class_p015']} (information).")
            n += 1
    R = P["D-COTR-1R"]
    _write("D-COTR-1R", "pooled", "inconclusive", {**d, **R},
           f"Descriptive. {R['classification']}: beta > 0 in all 3 sub-periods (t 1.07 / 1.16 / 2.17); random-date placebo p {R['placebo']['p']:.3f} (500 draws, median t {R['placebo']['t_q'][1]:.2f}); report-date look-ahead alignment t 3.00 vs release-date 2.80; legacy-only 1.82, side = sign(net) 1.97, z52 2.56, z260 1.49; with-crowd target RSw t 2.61 and total RV t 3.65 (the effect is symmetric). c is stationary (ADF rejects in 28/28; KPSS in 6/28); residual t df 8.2; max VIF 3.6.")
    n += 1
    r2 = Vv["H-COTR-2"]
    for s in ("IS", "HO"):
        m = {"tier3a": False, "verdict_overall": V["H-COTR-2"][2], "best_regressor": r2["best"], **(r2["IS"] if s == "IS" else {"HO": r2["HO"]})}
        if s == "IS":
            m["holm5_p"] = BK["holm_secondaries"]["H-COTR-2"]
        _write("H-COTR-2", SEG[s], V["H-COTR-2"][0] if s == "IS" else V["H-COTR-2"][1], m,
               "H-COTR-2 overall " + V["H-COTR-2"][2] + ". IS (2005-2026H1, 46 markets, 45,321 position-weeks): stretch from the 200-session mean predicts more negative skew of position-signed next-20-bar returns (slope -0.0104 per sd unit, DK t -8.85, 2-way t -8.10); age slope -0.0096 (DK t -2.03, 2-way t -1.34). HO: stretch slope -0.0002 (t -0.02), age -0.055 (t -2.50, p 0.011; not the registered best regressor). A trend-maturity effect on skew, not positioning.")
        n += 1
    r3 = Vv["H-COTR-3"]
    for s in ("IS", "HO"):
        m = {"tier3a": False, "verdict_overall": V["H-COTR-3"][2], **r3[s]}
        if s == "IS":
            m["holm5_p"] = BK["holm_secondaries"]["H-COTR-3"]
        _write("H-COTR-3", SEG[s], V["H-COTR-3"][0] if s == "IS" else V["H-COTR-3"][1], m,
               "H-COTR-3 overall " + V["H-COTR-3"][2] + f". IS logit coefficient on aligned crowding {r3['IS']['coef_a']:.4f} (z {r3['IS']['z']:.2f}; 1,655 adverse 1.5-sigma events in 27,727 position-weeks); walk-forward AUC with vs without a {r3['IS']['wf_auc']['auc1']:.3f} vs {r3['IS']['wf_auc']['auc0']:.3f}. HO log-score gain t {r3['HO']['t']:.2f} (p {r3['HO']['p_gt0']:.3f}). Crowding on V11's side does not make its positions break more often.")
        n += 1
    r4 = B["H-COTR-4"]
    for s in ("IS", "HO"):
        m = {"tier3a": False, "verdict_overall": V["H-COTR-4"][2], **r4[s]}
        if s == "IS":
            m.update({"holm5_p": BK["holm_secondaries"]["H-COTR-4"], "info": B["info"], "factor_coverage": B["factor_coverage"]})
        _write("H-COTR-4", SEG[s], V["H-COTR-4"][0] if s == "IS" else V["H-COTR-4"][1], m,
               "H-COTR-4 overall " + V["H-COTR-4"][2] + f". Walk-forward AUC on L-SLV with the aligned-crowding PC1 {r4['IS']['auc1']:.4f} vs FUT-TAIL's 16 features {r4['IS']['auc0']:.4f} (diff {r4['IS']['diff']:.4f}, DeLong z {r4['IS']['z']:.2f}; 86 bad weeks); factor alone 0.474; on the vol-standardised label no gain (+0.001). HO diff {r4['HO']['diff']:.3f} (6 bad weeks). Co-reversals are not a COT-positioning phenomenon.")
        n += 1
    _write("D-COTR-G", "pooled", "inconclusive", {**d, **BK["D-COTR-G"], "holm_secondaries": BK["holm_secondaries"]},
           "Gate " + ("OPEN" if BK["D-COTR-G"]["open"] else "closed") + ": H-COTR-1 llm_in_sample supports (DK p 0.0026); H-COTR-3 and H-COTR-4 do not. COTR-5 tested as registered, although D-COTR-1R shows the COTR-1 effect is symmetric volatility rather than risk against the crowd.")
    n += 1
    for hid in ("H-COTR-5", "H-COTR-5s"):
        if hid not in BK:
            for s in ("IS", "HO"):
                _write(hid, SEG[s], "inconclusive", {"tier3a": False, "tested": False, "gate": BK["D-COTR-G"]}, f"Not tested: D-COTR-G closed. Recorded as registered.")
                n += 1
            continue
        r = BK[hid]
        for s in ("IS", "HO"):
            m = {"tier3a": bool(r["tier3a"]), "tested": True, "verdict_overall": r["verdict"], "strict": r["strict"], "sharpe_route": r["sharpe_route"],
                 "tail_route": r["tail_route"], "cmp": r[s]}
            if s == "IS":
                m.update({"P_UNI_IS": r["P_UNI_IS"], "plain_cut_IS": r["plain_cut_IS"], "P_RAND": r["P_RAND"], "bad_weeks": r["bad_weeks"], "beats_uni_tail": r["beats_uni_tail"],
                          "beats_plain_cut": r["beats_plain_cut"], "info": BK["info"], "neighbourhood": BK["neighbourhood"], "flags": BK["flags"]})
                if hid == "H-COTR-5":
                    m.update({"dsr": BK["dsr_book_increment"], "N": BK["N"]})
            ci = r[s]
            _write(hid, SEG[s], r["llm_in_sample"] if s == "IS" else r["clean_holdout"], m,
                   f"{hid} overall {r['verdict']} (tier3a {r['tier3a']}). {s}: dSR {ci['dSR']:+.3f} [90 % {ci['dSR_ci90'][0]:+.3f}, {ci['dSR_ci90'][1]:+.3f}], p(dSR<=0) {ci['p_sr_le0']:.3f}; dES5 {ci['dES5'] * 1e4:+.2f} bp [{ci['dES5_ci90'][0] * 1e4:+.2f}, {ci['dES5_ci90'][1] * 1e4:+.2f}]; dMDD {ci['dMDD'] * 100:+.2f} pp. P-RAND p_sr {r['P_RAND']['p_sr']:.3f}, p_es {r['P_RAND']['p_es']:.3f}.")
            n += 1
    branch = "a" if V["H-COTR-5"][2] == "supports" else ("b" if (V["H-COTR-1"][0] == "supports" and P["D-COTR-1R"]["classification"] == "ROBUST") else "c")
    _write("D-COTR-R", "pooled", "inconclusive", {**d, "rule_branch": branch},
           {"a": "Rule (a): COTR-5 supports; recommend a paper shadow of the capped sleeve (user's call, separate registration).",
            "b": "Rule (b): H-COTR-1 IS supports and ROBUST, no book route: crowding as a desk risk-context field only (no sizing change); a separate registration re-reads H-COTR-1's per-date slope on 52 new weekly origins after 2026-12-22 (registered as H-COTR-1L, passive feed).",
            "c": "Rule (c): no change; positioning closed as a futures-sleeve risk input."}[branch])
    n += 1
    print("rows", n, "branch", branch)
    return n


if __name__ == "__main__":
    run()
