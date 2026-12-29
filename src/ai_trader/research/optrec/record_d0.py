"""OPTREC D-OPTREC-0 row (block OPTREC, registered 54b7fd1; premise 27980ef): one `pooled` row, verdict `inconclusive` as the
descriptive placeholder, with the premise's pass / fail items and counts and the trial counts on origin's ledger at
registration. A new file: the frozen read code (svixin, gx7, record) is unchanged.

    OPTREC_REGISTRY=<origin hypotheses.yaml> OPTREC_LEDGER_ROOT=<dir holding origin's research/{hypotheses.yaml,
    hypotheses_results.jsonl,ledger}> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrec.record_d0 <registered> <premise>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import common as C


def record(registered: str, premise: str) -> dict:
    from ai_trader.research import ledger as L

    root = Path(os.environ["OPTREC_LEDGER_ROOT"]) if os.environ.get("OPTREC_LEDGER_ROOT") else None
    p = C.load("premise_D-OPTREC-P.json")
    comp, rep, px = C.load("premise_comparator.json"), C.load("premise_replay.json"), C.load("premise_proxies.json")
    pil, san, gx = C.load("premise_pilot.json"), C.load("premise_sanity.json"), C.load("premise_gx.json")
    m = {"registered": registered, "premise_commit": premise, "descriptive": True,
         "n_trials": {"OPTIONS": L.n_trials("OPTIONS", root=root), "PROGRAM": L.n_trials("PROGRAM", root=root)},
         "checks": {"comparator": comp["checks"], "replay_exact": rep["passed"], "reader_proxy": px["passed"], "pit": pil["pit_ok"],
                    "all_passed": p["all_passed"]},
         "replay": {k: {"cells": v["cells"], "fires_live": v["print_cells_vs_live"]["n_a"], "exact": v["print_cells_vs_live"]["exact"]}
                    for k, v in rep["days"].items()},
         "pilot": {k: san[k] for k in ("pilot_cells", "pilot_print_fired", "pilot_coin_days", "print_fire_rate", "two_sided_share_of_cells",
                                       "two_sided_share_of_cells_0800_only", "two_sided_share_of_fired", "ideation_metric_floor_at_equal_rates",
                                       "ideation_metric_mechanical", "projected_fired_quoted_cells_first30", "projected_fired_quoted_cells_later45",
                                       "power_pass")},
         "gx": {k: gx[k] for k in ("old_qualifying", "old_with_delivery", "new_expiries_seen", "new_qualifying", "first_new_expiry")},
         "segment_note": "clean_holdout only (forward reads; none read yet)"}
    note = ("descriptive: D-OPTREC-P all passed (11 / 11 comparator lines; svix_fwd's ledger rebuilt exactly on 12-28 / 12-29; hour-file "
            "reader equal in every decision input on 10 / 10 coin-days; PIT). Print side 7 fires / 431 cells (1.6 %), so the ideation's "
            "all-cells agreement is mechanical (floor 0.968) and AUD-SVIX-INPUT reads P on print-fired cells; quote rule latest two-sided "
            "07:59 / 08:00 (99.1 % vs 81.2 % at 08:00:00). GX: 12 / 12 old expiries qualify (not in the read); 0 new yet (first 12-30)")
    return C.record("D-OPTREC-0", "pooled", "inconclusive", m, note=note, data="data/research/optrec/premise_D-OPTREC-P.json")


if __name__ == "__main__":
    C.registry_patch()
    r = record(sys.argv[1], sys.argv[2])
    print(r["id"], r["metrics"]["n_trials"])
