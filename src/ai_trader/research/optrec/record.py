"""OPTREC result rows for the registered forward reads (frozen with the registration; used at the read, not before).

    OPTREC_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrec.record svixin|svixin_L|gx7 <registered>

One clean_holdout row per id from data/research/optrec/{svixin_read,svixin_read_L,gx7_read}.json (written by svixin.read /
gx7.read). Harsh readings (Holm over the two primaries' decisive p; Sidak at ledger.n_trials('OPTIONS') and 'PROGRAM' on
origin's ledger on the read date) are added by the caller in `harsh` and reported, never the verdict.
"""

from __future__ import annotations

import sys

from . import common as C

IDS = {"svixin": ("AUD-SVIX-INPUT", "svixin_read.json"), "svixin_L": ("AUD-SVIX-INPUT-L", "svixin_read_L.json"),
       "gx7": ("REP-GX7-F", "gx7_read.json")}


def row(which: str, registered: str, harsh: dict | None = None) -> dict:
    hid, f = IDS[which]
    r = C.load(f)
    m = {"registered": registered, **{k: v for k, v in r.items() if k not in ("expiries", "dev_bp")}, "harsh": harsh or {}}
    if r.get("void"):
        m["run"] = False
    note = f"{hid}: {r.get('verdict')} (read {f})"
    C.registry_patch()
    return C.record(hid, "clean_holdout", r.get("verdict", "inconclusive"), m, note=note, data=f"data/research/optrec/{f}")


if __name__ == "__main__":
    print(row(sys.argv[1], sys.argv[2])["verdict"])
