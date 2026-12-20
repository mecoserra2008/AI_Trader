"""XSX: append result rows (H-XSX-1..5, S1, S2; IS and holdout) to research/hypotheses_results.jsonl from eval.json / ic.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsx_record
"""

from __future__ import annotations

import json

import numpy as np

from ai_trader.research import xsx_data as D
from ai_trader.research.hypotheses import record

DATA = "data/research/xsx (DCX PIT T1-T3 Bybit USDT perps incl. delisted, ALTWK 15m -> 1h, 2025-03-01 .. 2026-12-17; engine crates/at-xsx)"


def r(x, d: int = 4):
    if isinstance(x, float):
        return round(x, d) if np.isfinite(x) else None
    return x


def seg_verdict(pass_is: bool, pass_full: bool, contra_is: bool, ho_sign_ok: bool) -> tuple[str, str]:
    is_v = "supports" if pass_is else ("contradicts" if contra_is else "inconclusive")
    ho_v = "supports" if pass_full else "inconclusive"
    return is_v, ho_v


def main() -> None:
    e = json.loads((D.OUT / "eval.json").read_text(encoding="utf-8"))
    ic = json.loads((D.OUT / "ic.json").read_text(encoding="utf-8"))
    rows = []
    # H-XSX-1
    h1 = e["h1"]
    m = h1["matched"]
    any_is = any(m[s]["pass_is"] for s in ("mom", "rev"))
    contra = m["verdict"] == "contradicts"
    met = {"n_perm": e["n_perm"], "null": "turnover-matched (primary)"}
    for s in ("mom", "rev"):
        for seg in ("llm_in_sample", "clean_holdout"):
            c = m[s][seg]
            met[f"{s}_{seg}"] = {"median_net_sharpe": r(c["median"]), "share_pos": r(c["share_pos"]), "share_sig": r(c["share_sig"]),
                                 "p_median": r(c["p_median"]), "p_share": r(c["p_share"]),
                                 "null_median_p95": r(c["null_median_p5_p50_p95"][2]), "null_share_p95": r(c["null_share_p5_p50_p95"][2])}
        met[f"{s}_p_sign_holm"] = r(m[s]["p_sign_holm"])
    met["literal_null_verdict"] = h1["literal"]["verdict"]
    met["x1_5_cost_verdict"] = h1["matched_x1_5"]["verdict"]
    is_v = "supports" if any_is else ("contradicts" if contra else "inconclusive")
    ho_v = "supports" if m["verdict"] == "supports" else "inconclusive"
    rows.append(("H-XSX-1", "llm_in_sample", is_v, met))
    rows.append(("H-XSX-1", "clean_holdout", ho_v, met))
    # H-XSX-2
    h2 = e["h2"]
    met2 = {"n_perm": e["n_perm"], "is_significant": h2["is_significant"], "r2_is": r(h2["llm_in_sample"]["r2"]), "r2_ho": r(h2["clean_holdout"]["r2"]),
            "effects_is": {lv: r(x) for lv, x in zip(h2["levels"], h2["llm_in_sample"]["effect"], strict=True)},
            "p_holm_is": {lv: r(x) for lv, x in zip(h2["levels"], h2["llm_in_sample"]["p_holm"], strict=True)},
            "effects_ho": {lv: r(x) for lv, x in zip(h2["levels"], h2["clean_holdout"]["effect"], strict=True)},
            "p_ho": {lv: r(x) for lv, x in zip(h2["levels"], h2["clean_holdout"]["p_gt"], strict=True)},
            "pbo": r(e["pbo"]["pbo"]), "best_is": e["best_is"]["label"], "best_is_dsr": r(e["best_is"]["dsr"]["dsr"])}
    met2["significant_any_sign"] = h2["significant_any_sign"]
    met2["verdict_strict_positive_only"] = h2["verdict_strict_positive_only"]
    is_v = "supports" if h2["is_significant"] else ("inconclusive" if h2["significant_any_sign"] else "contradicts")
    ho_v = "supports" if h2["verdict"] == "supports" else "inconclusive"
    rows.append(("H-XSX-2", "llm_in_sample", is_v, met2))
    rows.append(("H-XSX-2", "clean_holdout", ho_v, met2))
    # H-XSX-3
    h3 = ic["h3"]
    cells = {k: {"is_k": v["llm_in_sample"]["k"], "is_pooled": r(v["llm_in_sample"]["pooled"]), "is_p_holm": r(v["llm_in_sample"].get("p_holm", np.nan)),
                 "is_I2": r(v["llm_in_sample"].get("I2", np.nan)), "ho_k": v["clean_holdout"]["k"], "ho_pooled": r(v["clean_holdout"].get("pooled", np.nan)),
                 "ho_I2": r(v["clean_holdout"].get("I2", np.nan)), "pass": v["pass_full"]} for k, v in h3["cells"].items()}
    met3 = {"cells": cells, "n_pass_is": h3["n_pass_is"], "n_pass_full": h3["n_pass_full"], "n_contra": h3["n_contra"]}
    is_v = "supports" if h3["n_pass_is"] >= 6 else ("contradicts" if h3["n_contra"] >= 6 else "inconclusive")
    rows.append(("H-XSX-3", "llm_in_sample", is_v, met3))
    rows.append(("H-XSX-3", "clean_holdout", "supports" if h3["verdict"] == "supports" else "inconclusive", met3))
    # H-XSX-4
    h4 = ic["h4"]
    met4 = {g: {seg: {c: {"slope": r(h4[g][seg][c]["mean"]), "t": r(h4[g][seg][c]["t"]), "p2": r(h4[g][seg][c]["p2"])} for c in ("group", "within")}
                for seg in ("llm_in_sample", "clean_holdout")} for g in ("sector", "cluster")}
    is_v = "supports" if any(h4[g]["pass_is"] for g in ("sector", "cluster")) else ("contradicts" if h4["verdict"] == "contradicts" else "inconclusive")
    rows.append(("H-XSX-4", "llm_in_sample", is_v, met4))
    rows.append(("H-XSX-4", "clean_holdout", "supports" if h4["verdict"] == "supports" else "inconclusive", met4))
    # H-XSX-5
    h5 = ic["h5"]
    met5 = {"tests": [{k: r(v) for k, v in t.items()} for t in h5["tests"]]}
    any_is = any(t["pass_is"] for t in h5["tests"])
    is_v = "supports" if any_is else ("contradicts" if h5["verdict"] == "contradicts" else "inconclusive")
    rows.append(("H-XSX-5", "llm_in_sample", is_v, met5))
    rows.append(("H-XSX-5", "clean_holdout", "supports" if h5["verdict"] == "supports" else "inconclusive", met5))
    # stage 2 gates
    s1_open = e["h1"]["verdict"] == "supports" or e["h2"]["verdict"] == "supports"
    s2_open = h5["verdict"] == "supports"
    if s1_open:
        s2 = json.loads((D.OUT / "stage2.json").read_text(encoding="utf-8"))
        for seg in ("llm_in_sample", "clean_holdout"):
            rows.append(("H-XSX-S1", seg, s2["verdict"], {k: s2[k] for k in ("region_levels", "region_n_specs", "static", "wf", "criteria", "wf_perms")}))
    else:
        g = f"needs H-XSX-1 or H-XSX-2 supports: H-XSX-1 {e['h1']['verdict']}, H-XSX-2 {e['h2']['verdict']}"
        for seg in ("llm_in_sample", "clean_holdout"):
            rows.append(("H-XSX-S1", seg, "inconclusive", {"gate": g, "note": "Not run (gate)"}))
    if not s2_open:
        g = f"needs H-XSX-5 supports: H-XSX-5 {h5['verdict']}"
        for seg in ("llm_in_sample", "clean_holdout"):
            rows.append(("H-XSX-S2", seg, "inconclusive", {"gate": g, "note": "Not run (gate)"}))
    for hid, seg, v, met in rows:
        note = "Not run (gate): " + met["gate"] if "gate" in met else "XSX run; report research/reports/xsx_2026-12-20.md"
        record(hid, seg, v, met, note=note, data=DATA)
        print(hid, seg, v)


if __name__ == "__main__":
    main()
