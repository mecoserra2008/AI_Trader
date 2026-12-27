"""STRANGE1 result rows (research/hypotheses_results.jsonl, failures included) from data/research/strange1/results.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.strange1.record
"""

from __future__ import annotations

import json

from ai_trader.research.strange1.common import OUT
from ai_trader.research.strange1.journal import record

DATA = "data/research/strange1/{results.json, fs/, ex/}; research/reports/strange1_2026-12-27.md"
NOTE = ("STRANGE1 (registered 74f1d9c before any statistic); family of 23 cells, BH q 0.10 + Romano-Wolf (studentised, day-block "
        "bootstrap B 2000); discovery also needs second venue / asset sign, walk-forward sign stability and the placebo; "
        "IS 2021-01-01..2026-06-30, HO 2026-07-01..data end (Binance funding 2026-11-30, klines 2026-12-19, Bybit 2026-12-27)")
SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def _small(d: dict) -> dict:
    keep = ("n", "mean", "se", "t", "p", "beta", "diff", "n_e", "n_p", "mean_e", "mean_p", "bp", "gross_bp", "net_bp", "maker_net_bp",
            "breakeven_bp_rt", "n_t", "n_monthly", "mean_monthly", "mean_other")
    return {k: d[k] for k in keep if k in d and d[k] is not None}


def main() -> None:
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    fam = r["family"]
    for c, f in fam.items():
        cell = r[c]
        hid = f"H-STRANGE1-{c}"
        for g in ("IS", "HO"):
            m = {"cell": c, "direction": cell.get("dir"), **_small(cell[g])}
            if g == "IS":
                m.update({k: f[k] for k in ("q_bh", "p_rw", "t_boot", "second_same_sign", "wf_ok", "wf_right", "wf_n", "placebo_ok", "discovery")})
                m["periods"] = cell.get("periods")
                if "placebo" in cell:
                    m["placebo_contrast"] = _small(cell["placebo"]["IS"])
            elif "placebo" in cell:
                m["placebo_contrast"] = _small(cell["placebo"]["HO"])
            sec = cell.get("second")
            if sec:
                if "G1" in sec:
                    m["second"] = {"G1": _small(sec["G1"][g]), "G2": _small(sec["G2"][g])}
                elif g in sec:
                    m["second"] = {"what": sec.get("what"), **_small(sec[g])}
            if c.startswith("M"):
                m["tier3a"] = cell.get("tier3a")
                v = cell.get("v1c", {}).get(g, {})
                m["v1c_wf"] = v.get("wf")
                m["v1c_static"] = v.get("static")
                if g == "IS":
                    m["dsr_N65"] = (cell.get("dsr", {}).get("N65") or {}).get("dsr")
                    m["dsr_N105"] = (cell.get("dsr", {}).get("N105") or {}).get("dsr")
                if c == "M3":
                    m["funding_received_bp"] = cell.get("funding_bp", {}).get(g)
            verdict = f["verdict_IS"] if g == "IS" else f["verdict_HO"]
            record(hid, SEG[g], verdict, m, note=NOTE, data=DATA)
    h1, h2 = r["H1"], r["H2"]
    for g in ("IS", "HO"):
        record("H-STRANGE1-1", SEG[g], h1["verdict"], {"discoveries": h1["discoveries"], "keep_sign_HO": h1["keep_sign_HO"],
                                                       "min_q_bh": min(x["q_bh"] for x in fam.values()),
                                                       "min_p_rw": min(x["p_rw"] for x in fam.values())},
               note=NOTE + "; block verdict (one row per segment, same verdict)", data=DATA)
        record("H-STRANGE1-2", SEG[g], h2["verdict"], {"pass": h2["pass"], "any_IS_net_positive": h2["any_IS_net_positive"],
                                                       "tier3a": {c: r[c]["tier3a"] for c in ("M1", "M2", "M3", "M4", "M5", "M6")}},
               note=NOTE + "; block verdict (one row per segment, same verdict); no forward read registered", data=DATA)
    record("D-STRANGE1-P", "pooled", "inconclusive", {"descriptive": True, "counts": r["counts"]},
           note=NOTE + "; descriptive (no verdict; 'inconclusive' is the placeholder); effect sizes and break-evens in the report", data=DATA)
    record("D-STRANGE1-DB", "pooled", "inconclusive", {"descriptive": True, "data_blocked": ["crypto index rebalances (no PIT constituent / "
                                                       "weight / date history)", "CME roll by contract (no CME intraday / OI by contract)"]},
           note=NOTE + "; data-blocked, not tested, nothing downloaded", data=DATA)
    print("recorded", 2 * len(fam) + 6)


if __name__ == "__main__":
    main()
