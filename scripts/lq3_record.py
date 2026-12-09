"""Record the LQ3 verdicts (H-LQ2-1b..5b, H-LQ2-6) from data/research/lq2/lq3_results.json. Run once, under the results lock:

    .venv/Scripts/python.exe scripts/ops/governor.py lock results -- .venv/Scripts/python.exe scripts/lq3_record.py
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ai_trader.research.hypotheses import record  # noqa: E402
from lq2_build import OUT, verdicts_lq3  # noqa: E402

rt = json.loads((OUT / "lq3_results.json").read_text(encoding="utf-8"))
v = verdicts_lq3(rt)


def day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M")


split, end = rt["split"], rt["as_of"]
data = (f"data/lake/liquidations 2026-11-08..{day(end)} UTC (Bybit allLiquidation, desk collector; Lake.read_asof) + flow_3s "
        "coverage + Bybit public REST 1h klines / OI / account ratio from 2026-09-01")
note = f"FIT2 2026-11-08..{day(split)}, TEST2 {day(split)}..{day(end)} UTC; coverage >= 0.9; research/reports/lq3_2026-12-09.md"
rows = []
cal = rt.get("calib")
if cal:
    t = cal["test"]
    syms = ",".join(cal["calibrated"])
    rows += [
        ("H-LQ2-1b", {"dm": t["H1_dm"], "rho": t["rho"], "mean_dev": t["mean_dev"], "w_fit": cal["w_fit"], "n_hours": t["n_hours"],
                      "n_symbols": len(cal["calibrated"]), "sensitivity_cov05": cal["sensitivity_cov05"]["test"]["H1_dm"]},
         note + "; calibrated: " + syms),
        ("H-LQ2-2b", {"dm": t["H2_dm"], "rho": t["rho"], "mean_dev": t["mean_dev"], "n_hours": t["n_hours"]}, note),
        ("H-LQ2-3b", {"gamma_selected": cal["gamma_selected"], "gammas": cal["gammas"], "dm": t.get("H3_dm"), "trials": 4,
                      "p_bonferroni": min(1.0, 4 * t["H3_dm"]["p_one_sided"]) if t.get("H3_dm") else None},
         note + ("; FIT2 selected g = 0, nothing to test" if cal["gamma_selected"] == 0 else "")),
    ]
rows.append(("H-LQ2-4b", {"primary_assumed_mix": rt.get("H-LQ2-4b"), "secondary_refit_mix": rt.get("H-LQ2-4b_secondary_refit")},
             note + "; event hours in TEST2 only; T_s over the sample map (2026-11-08..)"))
rows.append(("H-LQ2-5b", rt.get("H-LQ2-5b", {}).get("clean_holdout", {}), note + "; origins every 8 h from the split to build - 24 h"))
st = rt["refit"]["split_test"]
rows.append(("H-LQ2-6", {k: st[k] for k in ("split_mix", "test_hours", "test_dev_assumed", "test_dev_fitted", "dm", "rho_mean",
                                           "rho_n_symbols", "rho_better", "rho_diff_ci95", "symbols")},
             note + "; level-matched Poisson refit (0.25% bins, bankruptcy-price shift), display universe 7d"))
for hid, m, nt in rows:
    r = record(hid, "clean_holdout", v.get(hid, "inconclusive"), m, note=nt, data=data)
    print(hid, r["verdict"])
