"""Record the LQ2 verdicts (H-LQ2-1..5) from data/research/lq2/{calib,results}.json. Run once, under the results lock:

    .venv/Scripts/python.exe scripts/ops/governor.py lock results -- .venv/Scripts/python.exe scripts/lq2_record.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ai_trader.research.hypotheses import record  # noqa: E402
from lq2_build import OUT, verdicts  # noqa: E402

calib = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
v = verdicts(calib, res)
t = calib["test"]
data = "data/lake/liquidations 2026-11-08..2026-11-29 (Bybit allLiquidation, desk collector) + Bybit public REST 1h klines / OI / account ratio"
note_split = "FIT 2026-11-08..11-20, TEST 11-20..build; coverage >= 0.9; calibrated symbols: " + ",".join(calib["calibrated"])
rows = [
    ("H-LQ2-1", "clean_holdout", {"dm": t["H1_dm"], "rho": t["rho"], "mean_dev": t["mean_dev"], "w_fit": calib["w_fit"],
                                  "w_assumed_grid": [0.0, 0.10, 0.30, 0.25, 0.15, 0.15, 0.0, 0.05], "grid": [2, 5, 10, 20, 25, 50, 75, 100],
                                  "n_symbols": len(calib["calibrated"]), "sensitivity_cov05": calib["sensitivity_cov05"]["test"]["H1_dm"]}, note_split),
    ("H-LQ2-2", "clean_holdout", {"dm": t["H2_dm"], "rho": t["rho"], "mean_dev": t["mean_dev"]}, note_split),
    ("H-LQ2-3", "clean_holdout", {"gamma_selected": calib["gamma_selected"], "gammas": calib["gammas"], "dm": t.get("H3_dm"), "trials": 4},
     note_split + ("; FIT selected g = 0, nothing to test" if calib["gamma_selected"] == 0 else "")),
    ("H-LQ2-4", "clean_holdout", {"primary_assumed_mix": res["H-LQ2-4"], "secondary_fitted_TEST": res.get("H-LQ2-4_secondary_fitted_TEST")},
     "event = trade through a 0.25% bin >= symbol 95th pct; placebo nearest ln excursion, caliper 0.25; day-clustered bootstrap B=4000"),
]
c = res["H-LQ2-5"]
for seg in ("llm_in_sample", "clean_holdout"):
    rows.append(("H-LQ2-5", seg, {**c.get(seg, {}), "other_segment": {k: c.get(k) for k in c if k != seg}},
                 "llm_in_sample row: that segment's own one-sided test; clean_holdout row: the registered combined rule"))
li = c.get("llm_in_sample", {})
v_li = ("inconclusive" if "D" not in li else "supports" if (li["D"] > 0 and li["p_one_sided"] < 0.05)
        else "contradicts" if li["ci95"][1] < 0 else "inconclusive")
for hid, seg, m, note in rows:
    verdict = v_li if (hid == "H-LQ2-5" and seg == "llm_in_sample") else v.get(hid, "inconclusive")
    r = record(hid, seg, verdict, m, note=note, data=data)
    print(hid, seg, r["verdict"])
