"""D-KNOWNTS-RERUN: record the one pooled descriptive row (hypotheses.record, captured) from data/research/dchk19b/table.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.dchk19b.record

Refuses to run twice (a marker in data/research/dchk19b/append/).
"""

from __future__ import annotations

import hashlib

from . import common as C


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compact(t: dict) -> dict:
    out = {}
    for hid, e in t["ids"].items():
        v = e.get("views", {})
        dkey = "D" if "verdict" in v.get("D", {}) else ("Da" if "Da" in v else "D")
        out[hid] = {"programme": e.get("programme"), "recorded": e.get("recorded"),
                    "rerun": e.get("rerun", "re-run"), "B_equals_frozen": e.get("B_equals_frozen"),
                    "B": v.get("B"), "W": v.get("W"), "D_view": dkey, "D": v.get(dkey),
                    "D_refused": v.get("D", {}).get("refused"), "flip_W": e.get("flip_W"), "flip_D": e.get("flip_D"),
                    "stat_changed_W": e.get("stat_changed_W"), "stat_changed_D": e.get("stat_changed_D")}
    return out


def main() -> dict:
    mark = C.OUT / "append" / "recorded.marker"
    if mark.exists():
        raise SystemExit("D-KNOWNTS-RERUN already recorded")
    t = C.load("table.json")
    lk = C.load("late_keys.json")
    files = ["late_keys.json", "late_alt.parquet", "late_bars.parquet", "unt_analogs.json", "unt_events.json", "unt_pan6.json",
             "unt_flow.json", "feedqa.json", "dbtfund.json", "table.json"]
    m = {"ids": compact(t), "n_ids": 16, "n_rerun": sum(1 for e in t["ids"].values() if "views" in e),
         "n_identical_by_construction": sum(1 for e in t["ids"].values() if e.get("identical_by_construction")),
         "skipped_over_1p2gb": [], "missing": t["missing"],
         "n_flip_W": t["n_flip_W"], "n_flip_D": t["n_flip_D"], "n_stat_changed_W": t["n_stat_changed_W"], "n_stat_changed_D": t["n_stat_changed_D"],
         "late_keys": {"alt": lk["late_alt_by_cls"], "bars": lk["late_bars_by_cls"], "sha256": lk["sha256"]},
         "views": "B = frozen code, no adjustment (UNTESTED-1: as-run cut at the original output time; B0 = no cut); W = late rows known at "
                  "their first regular write time, removed if written after the read's as_of (and the cut); D = late rows removed; Da = D on "
                  "alt_series only (arm where the frozen code refuses D)",
         "outputs_sha256": {f: sha(C.OUT / f) for f in files if (C.OUT / f).is_file()}}
    note = ("DCHK19 part 2 exact check (descriptive; no prior, no trial count, no new claim). 16 code-confirmed alt-series readers of "
            "D-KNOWNTS-IMPACT: frozen code re-run under a read-only wrapper with live-phase late lake rows available only at their first "
            "file write time (W) and absent (D bound). See the report for the per-id table and the bearing.")
    row = C.record(m, note, data="data/research/dchk19b/ (late_keys.json, unt_*.json, feedqa.json, dbtfund.json, table.json); " + C.REPORT)
    C.guard(mark).write_text(row["ts"], encoding="utf-8")
    C.log("recorded", row["ts"])
    return row


if __name__ == "__main__":
    main()
