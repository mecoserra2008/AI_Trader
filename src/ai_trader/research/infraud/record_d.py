"""Record the INFRAUD exact checks (block INFRAUD-D): one `pooled` row per D-id, verdict `inconclusive` (the D-id
placeholder, as DCHK9 / SENTAUD-D); the outcome is metrics.result / bug / premise / rate / fix_class.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.infraud.record_d <registration commit>
"""

from __future__ import annotations

import sys

from . import common as C

IDS = ("D-LIV-5", "D-GOV-3", "D-UPD-1", "D-COL-1")

# Premise labels and fix classes decided from the outputs (written here, after reading them; see the report).
OVERRIDE = {
    "D-UPD-1": {"premise": "wrong", "bug": False, "fix_class": None,
                "reading": "The registered rule fires (H/L/C off > 1 tick on 4.9 % of live-written bars) but the mechanism is not a "
                           "provisional bar: live bars match the archive volume on 25,218 / 25,232 (14 differ, 6 below). The bar "
                           "range is wider than the collector's trades on both sides (high above 1,269, low below 1,244 of the "
                           "H / L flags), mostly TradFi perps; on archive symbols the collector's own volume matched the archive "
                           "in 233 / 354 flagged hours. A one-bar re-fetch would not change these bars."},
    "D-GOV-3": {"bug": None},
}


def record(registered: str) -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        r = C.load(f"{hid}.json")
        r.update(OVERRIDE.get(hid, {}))
        m = {"registered": registered, "descriptive": True, "family": "DESKAUD", **r}
        rows.append(C.record(hid, "pooled", "inconclusive", m,
                             note=f"INFRAUD {hid}: {r.get('result')} ({r.get('rate_text')}); premise {r.get('premise')}"))
    return rows


if __name__ == "__main__":
    for row in record(sys.argv[1]):
        print(row["id"], row["metrics"]["result"])
