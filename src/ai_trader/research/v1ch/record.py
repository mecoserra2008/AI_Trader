"""Record the V1CH descriptive rows (registered 7653dfc) from data/research/v1ch/{book,odds}.json into
research/hypotheses_results.jsonl; the rows written are also copied to `--copy <path>` (commit = HEAD blob + these lines).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.v1ch.record --copy <scratch>/rows.jsonl
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.hypotheses import record as rec
from ai_trader.research.v1ch import common as V

DATA = "data/research/v1ch/{book.json, odds.json, books.parquet, rand.npz, forward_expectation.json}; research/reports/v1ch_2026-12-27.md"
NOTE = "V1CH descriptive (no verdict; 'inconclusive' is the placeholder), registered in block V1CH (7653dfc) before any statistic; analog = TRENDX daily survivorship-safe panel through the frozen v1c construction; IS 2022-01-01..2026-06-30, HO 2026-07-01..2026-12-17 (information)"


def main(copy: str | None = None) -> list[dict]:
    bk = json.loads((V.OUT / "book.json").read_text(encoding="utf-8"))
    od = json.loads((V.OUT / "odds.json").read_text(encoding="utf-8"))
    deb = bk["debias"]
    rows = []

    def put(hid, seg, m):
        rows.append(rec(hid, seg, "inconclusive", {"descriptive": True, **m}, note=NOTE, data=DATA))

    rules = bk["rules"]
    for sg, k in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        put("D-V1CH-1", sg, {"books": {rk: {fk: rules[rk]["books"][fk][k] for fk in ("V11", "WF13", "DSR13")} for rk in rules},
                             **({"sets": {rk: rules[rk].get("sets") for rk in rules if rk != "SIX"}, "overlap_with_six": {rk: rules[rk].get("overlap_with_six") for rk in rules if rk != "SIX"},
                                 "switches": {rk: rules[rk].get("switches") for rk in rules if rk != "SIX"},
                                 "delta_and_S_d": {r: {a: e[a] for a in ("A_rule", "delta", "S_d", "ratio", "hindsight_share") if a in e} | ({"delta_boot": e["delta_boot"], "S_d_boot": e["S_d_boot"]} if "delta_boot" in e else {})
                                                   for r, e in deb["by_rule"].items()},
                                 "recon_analog": bk["recon_analog"], "dd_p95_182d_IS": bk["dd_p95_182d_IS"], "liq6_2027H1": bk["liq6_2027H1"]} if k == "IS" else {})})
        put("D-V1CH-2", sg, {"random": {rr: ({a: v[a] for a in ("IS_sharpe", "IS_mean", "IS_sd", "pct_SIX", "pct_LIQ6H", "S_d", "S_d_mean", "hindsight_share_mean")} if k == "IS"
                                             else {a: v[a] for a in ("HO_mean", "HO_q")}) for rr, v in deb["random"].items()}, "n_sets": {"Y": 500, "H": 200}})
        put("D-V1CH-3", sg, ({"futures": bk["futures"], "delta_fut_by_stream": deb["delta_fut_by_stream"], "recon_fut_stream": bk["recon_fut_stream"]} if k == "IS"
                             else {"segments_HO": {s: v["HO"] for s, v in bk["futures"]["segments"].items()}}))
        put("D-V1CH-4", sg, ({"primary": deb["primary"], "decomposition_primary": deb["decomposition_primary"], "S_off_v1cP_IS2022": deb["S_off_v1cP_IS2022"],
                              "S_off_v1cP_IS2021": deb["S_off_v1cP_IS2021"], "S_off_v1c_IS2021": deb["S_off_v1c_IS2021"], "A_six": deb["A_six"], "context_bookx_wf": 0.40} if k == "IS"
                             else {"official_HO": {o: v["HO"] for o, v in bk["official"].items()}, "analog_HO": {rk: rules[rk]["books"]["WF13"]["HO"] for rk in rules}}))
        put("D-V1CH-5", sg, ({"Fc": {n: {a: v[a] for a in v if a.startswith("P_") or a in ("S", "S_mean", "realised_sharpe", "realised_maxdd")} for n, v in od["Fc"].items()},
                              "Fb": od["Fb"], "thr_Fc": od["thr_Fc"], "thr_Fb": od["thr_Fb"], "power_curve_Fc": od["power_curve_Fc"], "S_for_P50": od["S_for_P50"],
                              "S_for_P80": od["S_for_P80"], "vol_ann_base": od["vol_ann"], "n_paths": od["n_paths"],
                              "forward_expectation_sha256": od["forward_expectation_sha256"], "H_V1CH_F1_crossover_sharpe": od["crossover_sharpe"]} if k == "IS"
                             else {"note": "simulation only; the forward Fc read is the clean_holdout evidence (2027-06-26)"}))
        put("D-V1CH-6", sg, ({"BOOKX": od["BOOKX"]} if k == "IS" else {"note": "simulation only; F1-P / F2 are read after 2027-06-22"}))
        put("D-V1CH-R", sg, ({"rule": "recommend v1c' iff hindsight share >= 0.20 OR the 2027-H1 LIQ6-H set differs from the six by >= 2 coins",
                              "hindsight_share": deb["primary"]["hindsight_share_S_off"], "liq6_2027H1": bk["liq6_2027H1"]["set"],
                              "differs_by": 6 - bk["liq6_2027H1"]["overlap_with_six"],
                              "recommend_v1c_prime": bool(deb["primary"]["hindsight_share_S_off"] >= 0.20 or 6 - bk["liq6_2027H1"]["overlap_with_six"] >= 2)} if k == "IS" else {"note": "recommendation only; nothing started"}))
    if copy:
        with open(copy, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, default=float) + "\n" for r in rows)
    return rows


if __name__ == "__main__":
    cp = sys.argv[sys.argv.index("--copy") + 1] if "--copy" in sys.argv else None
    print(len(main(cp)))
