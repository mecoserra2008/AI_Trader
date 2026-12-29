"""XSPIT result rows (block XSPIT, commit 392e71f). LIQ ids: one clean_holdout row each (all data post cutoff). XS ids: one
llm_in_sample row (segment verdict) and one clean_holdout row (block verdict) per H- id, one pooled row per D- id; H-PAN3
with its own registered rule. Every row carries a top-level `tier3a` boolean in its metrics (META2 rule 3; trading ids
H-XSP-7 / H-XSP-B can be true). A copy of every row goes to data/research/xspit/result_rows.jsonl.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.xspit.record
"""

from __future__ import annotations

import json

from ai_trader.research import hypotheses as Hy
from ai_trader.research.xspit import common as C
from ai_trader.research.xspit.panel import CHARS, HID, SIGN

DATA = "data/research/xspit/"


def _w(hid: str, seg: str, verdict: str, metrics: dict, note: str) -> dict:
    row = Hy.record(hid, seg, verdict, C.jsonable(metrics), note=note, data=DATA)
    with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def verdicts(m: dict) -> dict:
    v = {}
    for x in CHARS:
        a = m["A"][x]
        hr, ho = m["holm_reg"][x], m["holm_opp"][x]
        is_v = "supports" if hr < 0.05 else ("contradicts" if ho < 0.05 else "inconclusive")
        hb = a["HO"]["fm"]
        b_is = m["B"][x]["IS"]["fm"]["mean"]
        same_b = (b_is * SIGN[x]) > 0
        if is_v == "supports" and hb["p_reg"] < 0.05 and same_b:
            ho_v = "supports"
        elif is_v == "contradicts" or hb["p_opp"] < 0.05:
            ho_v = "contradicts"
        else:
            ho_v = "inconclusive"
        v[HID[x]] = (is_v, ho_v)
    iss = [v[HID[x]][0] for x in CHARS]
    hos = [v[HID[x]][1] for x in CHARS]
    v["H-XSP-0"] = ("supports" if "supports" in iss else ("contradicts" if "contradicts" in iss else "inconclusive"),
                    "supports" if "supports" in hos else ("contradicts" if "contradicts" in hos else "inconclusive"))
    return v


def main() -> list[dict]:
    rows = []
    L = C.load("liq.json")
    M = C.load("measure.json")
    Y = C.load("money.json")
    n_xs = Y["n_trials"]
    gate = M.get("_gate_open", False)
    # ------------------------------------------------------------------ Stage A
    for hid in ("H-LIQ-1", "H-LIQ-1a"):
        r = L[hid]
        rows.append(_w(hid, "clean_holdout", r["verdict"], {**r, "tier3a": False, "family_label": "LIQ (ledger OTHER today; should map to FORECAST)",
                                                            "split": "fit 2026-11-07..11-30, test 2026-12-01..12-28", "reader": "asof-v2 LAKE-TIEBREAK"},
                       f"{hid}: Spearman {r['spearman']:.3f} [{r['spearman_ci'][0]:.3f}, {r['spearman_ci'][1]:.3f}], slope {r['slope']:.3f} "
                       f"[{r['slope_ci'][0]:.3f}, {r['slope_ci'][1]:.3f}], {r['test_symbols']} symbols, zero estimates {r['n_zero_est']}. Block LIQ RULE."))
    rows.append(_w("D-LIQ-1c", "clean_holdout", "inconclusive", {**L["D-LIQ-1c"], "tier3a": False},
                   "Descriptive: alternative estimators (Corwin-Schultz, per-pair-clipped AR, TRENDX turnover model) vs the measured half-spread; "
                   "classification per estimator in the metrics."))
    rows.append(_w("D-LIQ-1r", "clean_holdout", "inconclusive", {**L["D-LIQ-1r"], "tier3a": False},
                   "Descriptive robustness: without 12-09..12-18, symbol-day slope (clustered), exchange-kline vs flow_3s AR transfer."))
    # ------------------------------------------------------------------ Stage B measurement
    v = verdicts(M)
    common = {"step0": {k: M["step0"][k] for k in M["step0"] if k != "ix_seg"}, "holm_reg": M["holm_reg"], "holm_opp": M["holm_opp"],
              "ledger_family": "XS", "n_trials_xs": n_xs, "tier3a": False}
    for x in CHARS:
        hid = HID[x]
        met = {**common, "char": x, "sign": SIGN[x], "A": M["A"][x], "B": M["B"][x]}
        a, b = M["A"][x], M["B"][x]
        rows.append(_w(hid, "llm_in_sample", v[hid][0], met,
                       f"{x} panel A IS FM slope {a['IS']['fm']['mean']:+.4f} (NW t {a['IS']['fm']['t']:+.2f}, Holm p reg {M['holm_reg'][x]:.3f}); "
                       f"panel B IS {b['IS']['fm']['mean']:+.4f} (t {b['IS']['fm']['t']:+.2f}). Segment rule."))
        rows.append(_w(hid, "clean_holdout", v[hid][1], met,
                       f"{x} panel A HO FM slope {a['HO']['fm']['mean']:+.4f} (t {a['HO']['fm']['t']:+.2f}); panel B HO {b['HO']['fm']['mean']:+.4f} "
                       f"(t {b['HO']['fm']['t']:+.2f}). Block rule (IS {v[hid][0]})."))
    bonf = {x: min(1.0, M["A"][x]["IS"]["fm"]["p_reg"] * n_xs) for x in CHARS}
    met0 = {**common, "per_char": {x: {"is": v[HID[x]][0], "ho": v[HID[x]][1]} for x in CHARS}, "bonferroni_at_N": bonf}
    rows.append(_w("H-XSP-0", "llm_in_sample", v["H-XSP-0"][0], met0, "Union of H-XSP-1..5 (Holm over five): no characteristic passes in its registered sign."
                   if v["H-XSP-0"][0] != "supports" else "Union of H-XSP-1..5: at least one passes."))
    rows.append(_w("H-XSP-0", "clean_holdout", v["H-XSP-0"][1], met0, "Union of the H-XSP-1..5 block verdicts."))
    rows.append(_w("D-XSP-DS", "pooled", "inconclusive", {**common, "double_sort": M["double_sort"]},
                   "Descriptive: control tercile x characteristic quintile, Q5 - Q1 of y averaged over terciles, NW t lag 14."))
    rows.append(_w("D-XSP-SV", "pooled", "inconclusive", {**common, "survivorship": M["survivorship"]},
                   "Descriptive: panel-A IS FM slopes on the Binance-list perps minus all perps (ILLIQ, MAX, SKEW)."))
    # H-PAN3 (own registered rule: IS mean IC < 0 with t < -2; HO same sign)
    p = M["pan3"]
    pis = "supports" if (p["IS"]["mean"] < 0 and p["IS"]["t"] < -2) else ("contradicts" if (p["IS"]["mean"] > 0 and p["IS"]["t"] > 2) else "inconclusive")
    pho = ("supports" if (pis == "supports" and p["HO"]["mean"] < 0) else
           ("contradicts" if (pis == "contradicts" or p["HO"]["p_gt"] < 0.05) else "inconclusive"))
    for seg, vv in (("llm_in_sample", pis), ("clean_holdout", pho)):
        rows.append(_w("H-PAN3", seg, vv, {**p, "tier3a": False, "operationalisation": "block XSPIT (392e71f): panel A, Mondays, config/sectors.yaml, 7d funding sum minus sector mean"},
                       f"Within-sector funding crowding weekly IC IS {p['IS']['mean']:+.4f} (t {p['IS']['t']:+.2f}), HO {p['HO']['mean']:+.4f} (t {p['HO']['t']:+.2f}); registered rule t < -2."))
    # ------------------------------------------------------------------ monetisation
    prim = Y["variants"]["WF|q5|5m"]
    i, h = prim["IS"]["net"], prim["HO"]["net"]
    is7 = "supports" if (i["mean"] > 0 and i["p_gt"] < 0.05) else ("contradicts" if (i["mean"] < 0 and i["p_lt"] < 0.05) else "inconclusive")
    ho7 = ("supports" if (is7 == "supports" and h["mean"] > 0 and h["p_gt"] < 0.05) else
           ("contradicts" if (is7 == "contradicts" or (h["mean"] < 0 and h["p_lt"] < 0.05)) else "inconclusive"))
    t3 = bool(i["mean"] > 0 and i["p_gt"] < 0.15 and h["mean"] > 0)
    met7 = {"tier3a": t3, "components": Y["components"], "use_liq1_proxy": Y["use_proxy"], "variants": Y["variants"], "dsr_primary_IS": Y["dsr_primary_IS"],
            "n_trials_xs": n_xs, "benchmark": "self-financing L/S perps: net return is the excess over cash (META2 rule 1)"}
    for seg, vv, s in (("llm_in_sample", is7, prim["IS"]), ("clean_holdout", ho7, prim["HO"])):
        rows.append(_w("H-XSP-7", seg, vv, met7,
                       f"Primary WF/q5/5m weekly net {s['net']['mean'] * 1e4:+.1f} bp (NW t {s['net']['t']:+.2f}, Sharpe {s['sharpe_ann']:+.2f}); gross "
                       f"{s['gross_mean'] * 1e4:+.1f}, cost {s['cost_mean'] * 1e4:.1f}, funding {s['fund_mean'] * 1e4:+.1f} bp/wk; tier3a {t3}; DSR {Y['dsr_primary_IS']['dsr']:.3f} at N {n_xs}."))
    for seg in ("llm_in_sample", "clean_holdout"):
        rows.append(_w("H-XSP-B", seg, "inconclusive", {"tier3a": False, "gate_open": gate, "run": False},
                       "Gate closed, not run: H-XSP-0's IS row does not support (measurement first)." if not gate else "see book.json"))
    return rows


if __name__ == "__main__":
    for r in main():
        print(r["id"], r["segment"], r["verdict"])
