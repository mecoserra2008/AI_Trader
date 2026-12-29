"""Record the SURF result rows (research/hypotheses_results.jsonl) from scratchpad/surf/out/results.json.

    python -m ai_trader.research.surf.record --results scratchpad/surf/out/results.json [--dry-run]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_trader.research.hypotheses import record

DATA = ("BTC/ETH daily 08:00 UTC origins; deribit_svi 7d ATM/RR25/BF25 (PIT-checked); Bybit USDT perp 1h (Deribit perp before "
        "Bybit start); fit window outcomes <= 2024-01-01; IS outcomes <= 2026-07-01; HO origins >= 2026-07-01; lake as of 2026-12-29 06:00")
SEG = {"is": "llm_in_sample", "ho": "clean_holdout"}


def rows(res: dict) -> list[tuple[str, str, str, dict, str]]:
    out = []
    T, V = res["tests"], res["verdicts"]
    common = {"tier3a": False, "N_forecast": res["N_forecast"], "params": res["params"]}
    for k in T:
        v = V[k]
        m = {"is": T[k]["is"], "ho": T[k]["ho"], "verdict_is_segment": v["is"], "block_verdict": v["block"], "p_is_used": v["p_is_used"],
             "p_is_raw": v["p_is_raw"], "holm_is": v["holm"], "bh_is": v["bh"], "tier3a": False, "N_forecast": res["N_forecast"]}
        if k == "H-SURF-1":
            m.update({"primary_bonferroni_at_N": res["primary_bonferroni_N"], "params": res["params"], "post_fit_is_2024_2026H1": res["info"]["post_fit_is_2024_2026H1"],
                      "info_pairs": {kk: vv for kk, vv in res["info"].items() if "|" in kk}})
        if k == "H-SURF-2":
            m["eh"] = res["surf2"]["eh"]
        if k == "H-SURF-3":
            m["detail"] = res["surf3"]
        note_is = f"segment rule: {v['is']} (IS p used {v['p_is_used']:.3g}); block verdict on the HO row"
        note_ho = f"block rule: {v['block']} (IS {v['is']}; HO mean {T[k]['ho']['mean']:+.4g}, p {T[k]['ho']['p_gt']:.3g})"
        out.append((k, "llm_in_sample", v["is"], m, note_is))
        out.append((k, "clean_holdout", v["block"], m, note_ho))
    cal = {h: res["calibration"][h] for h in ("7d", "1d")}
    for s in ("is", "ho"):
        pick = {h: {kk: vv for kk, vv in cal[h].items() if f"|{s}|" in kk} for h in cal}
        slim = {h: {kk: {"class": vv["class"], "berkowitz": vv["berkowitz"], "pit_hist": vv["pit_hist"]} for kk, vv in pick[h].items()} for h in pick}
        cov = {h: {kk: vv["coverage"] for kk, vv in pick[h].items() if vv["coverage"]} for h in pick}
        out.append(("D-SURF-1h", SEG[s], "inconclusive", {"descriptive": True, "tier3a": False, "cells": slim},
                    "descriptive (placeholder verdict); classification per cell in metrics"))
        out.append(("D-SURF-1i", SEG[s], "inconclusive", {"descriptive": True, "tier3a": False, "coverage": cov},
                    "descriptive (placeholder verdict); covered iff p_cc >= 0.05"))
        out.append(("D-SURF-1j", SEG[s], "inconclusive", {"descriptive": True, "tier3a": False, "mcs": {h: res["mcs"][h][s] for h in ("7d", "1d")}},
                    "descriptive (placeholder verdict): 90 % MCS sets"))
    out.append(("D-SURF-1k", "pooled", "inconclusive", {"descriptive": True, "tier3a": False, "vrp": res["vrp"], "variance_ratio": res.get("variance_ratio")},
                "descriptive (placeholder verdict): kappa and the implied variance premium"))
    out.append(("D-SURF-1m", "pooled", "inconclusive", {"descriptive": True, "tier3a": False, "smile_check": res["smile_check"], "density_diag": res["diag"]},
                "descriptive (placeholder verdict): VV 10-delta vs svi_v2, BL negative mass"))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    res = json.loads(Path(a.results).read_text())
    for hid, seg, verdict, metrics, note in rows(res):
        if a.dry_run:
            print(hid, seg, verdict, note)
        else:
            record(hid, seg, verdict, metrics, note=note, data=DATA)
            print("recorded", hid, seg, verdict)


if __name__ == "__main__":
    main()
