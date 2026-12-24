"""OPTW1-R result rows -> data/research/optw1/eth_result_rows.jsonl (appended to research/hypotheses_results.jsonl by the commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.eth_record
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.optw1.build import OUT

DATA = ("data/research/options_eth (eth_YYYY-MM.parquet, 2024-11 .. 2026-12); data/research/optw1 (o12_eth.parquet, eth_retest.json, "
        "eth_retest_streams.parquet); research/reports/optw1_eth_retest_2026-12-24.md")
NOTE = "registered in block OPTW1-R (865e771, draft research/hypotheses_pending/OPTW1_R.yaml); print window = Friday entries 2024-11-29 .. 2026-12-11"
UNITS = "weekly net P&L, % of USD 250k book (flat weeks = 0), NW t lag 4, print window only"


def seg(st: dict, s: str) -> dict:
    x = (st or {}).get(s, {})
    return {k: x.get(k) for k in ("n", "mean", "t", "p", "sharpe")}


def main() -> int:
    R = json.loads((OUT / "eth_retest.json").read_text())
    H = R["hypotheses"]
    ts = datetime.now(UTC).isoformat()
    rows = []

    def add(hid, verdict, is_m, ho_m, extra=None):
        for s, m in (("llm_in_sample", is_m), ("clean_holdout", ho_m)):
            rows.append({"ts": ts, "id": hid, "segment": s, "verdict": verdict,
                         "metrics": {**m, **(extra or {}), "units": UNITS, "dsr_N": R["N_dsr"], "coverage": R["coverage"]}, "data": DATA, "note": NOTE})

    def pair(v, s):
        return {"prints": seg(v["prints"], s), "svi_same_weeks": seg(v.get("svi_same_weeks") or v.get("svi_registered_same_weeks"), s)}

    v = H["H-OPTW1-8R"]
    add("H-OPTW1-8R", v["tier"]["verdict"], pair(v, "IS"), pair(v, "HO"), {"ho_pick": v["ho_pick"], "pbo_window": v["pbo_window"], "dsr": v["dsr"]})
    v = H["H-OPTW1-8Rp"]
    add("H-OPTW1-8Rp", v["tier"]["verdict"], {**pair(v, "IS"), "x15": seg(v["prints_x15"], "IS"), "forward_signal_info": seg(v["forward_signal_info"], "IS")},
        {**pair(v, "HO"), "x15": seg(v["prints_x15"], "HO"), "forward_signal_info": seg(v["forward_signal_info"], "HO")},
        {"tails_prints": v["tails_prints"], "per_year_prints": v["per_year_prints"]})
    h1 = H["H-OPTW1-1R"]
    add("H-OPTW1-1R", "inconclusive", {c: {**pair(x, "IS"), "x15": seg(x["prints_x15"], "IS"), "holm_is": x["holm_is"], "cell_verdict": x["tier"]["verdict"],
                                           "n_on_window": x["n_on_window"]} for c, x in h1.items()},
        {c: {**pair(x, "HO"), "x15": seg(x["prints_x15"], "HO")} for c, x in h1.items()})
    v = H["H-OPTW1-6R"]
    add("H-OPTW1-6R", v["tier"]["verdict"], {**pair(v, "IS"), "taker": seg(v["taker_prints"], "IS"), "x15": seg(v["x15_prints"], "IS")},
        {**pair(v, "HO"), "taker": seg(v["taker_prints"], "HO"), "x15": seg(v["x15_prints"], "HO")}, {"tails_prints": v["tails_prints"]})
    d1 = H["H-OPTW1-D1"]
    add("H-OPTW1-D1", "descriptive", d1, {"note": "descriptive over the whole print window (no segment split)"})
    p = OUT / "eth_result_rows.jsonl"
    p.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    print(len(rows), [(r["id"], r["verdict"]) for r in rows[::2]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
