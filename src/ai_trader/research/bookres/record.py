"""BOOKRES bookkeeping (added after the run; not frozen): result rows via hypotheses.record (registry patched in memory to
origin's; the written lines captured) and the programme's diary entries (captured), for commits on origin's blobs.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookres.record rows diary
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ai_trader.research.bookres import common as C

CAP = Path(__file__).resolve().parents[4] / "scratchpad" / "bookres" / "cap"
PROGRAMME = "BOOKRES"
VERSION = "bookres-1"
PRIOR = {"MEC-LIQ-BOOKRES": 0.233, "MEC-LIQ-PERMIMP": 0.167}


def _cap() -> Path:
    import os

    d = Path(os.environ.get("BOOKRES_CAP", str(CAP)))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load(name: str) -> dict:
    return json.loads((C.DATA / name).read_text(encoding="utf-8"))


def rows() -> list[dict]:
    from ai_trader.research.bystream import common as BS

    r, pr = _load("res.json"), _load("premise.json")
    p2 = pr["pass2"]
    out = []
    for hid, key in (("MEC-LIQ-BOOKRES", "R10"), ("MEC-LIQ-PERMIMP", "P")):
        m = r[hid]
        st = m["stat"]
        metrics = {"statistic": st, "lines": m["lines"], "p_boot_one_sided_diagnostic": m["p_boot_one_sided"],
                   "n_events": r["n_events"], "n_symbols": r["n_symbols"], "n_event_symbol_days": r["n_event_symbol_days"],
                   "events_by_part": r["events_by_part"], "cfg": r["cfg"], "coverage": r["coverage"],
                   "premise_power_x05": p2[key]["power"], "premise_false_rates": p2[key]["false_rates"],
                   "later_power_x05": p2[key]["later_power"], "arms": r["arms"], "prior": PRIOR[hid], "tier3a": False,
                   "registry_family": "adverse_selection", "ledger_family": "MM",
                   "segment_note": "all data post-cutoff (2026-07-01): clean_holdout; Part A 2026-11-08 .. 12-05, Part B 12-06 .. 2027-01-01"}
        lo, hi = m["lines"]["lo"], m["lines"]["hi"]
        pa, pb = st["A"]["value"], st["B"]["value"]
        fm = m["lines"]["families"]
        metrics["quiet_control_offset_F2_F4"] = [fm["F2"]["mean"], fm["F4"]["mean"]]
        note = (f"BOOKRES {hid}: delta = {st['pooled']['value']:+.4f} over {st['pooled']['n']} matched events (A {pa:+.4f} / "
                f"{st['A']['n']}, B {pb:+.4f} / {st['B']['n']}) vs widest zero-centred lines {lo:+.4f} / {hi:+.4f}; verdict "
                f"{m['verdict']}; quiet-control offset (F2 / F4 centres) {fm['F2']['mean']:+.3f} / {fm['F4']['mean']:+.3f}; "
                "liquidations in the lake start 2026-11-08 (short sample); BTC / ETH have almost no quiet controls")
        out.append(BS.record(hid, "clean_holdout", m["verdict"], metrics, note, data="data/research/bookres/res.json",
                             programme=PROGRAMME, version=VERSION, cap_dir=_cap()))
    out.append(BS.record("D-BOOKRES-P", "clean_holdout", "inconclusive",
                         {"descriptive": True, "units": pr["units"], "family": pr["family"], "rb1": pr.get("rb1"),
                          "pass1": pr["pass1"], "pass1_final": pr.get("pass1_final"), "cfg0": pr["cfg0"], "cfg": pr["cfg"],
                          "fixes": pr["fixes"], "pass2": pr["pass2"], "tier3a": False},
                         "BOOKRES premise descriptive (placeholder verdict): RB-1 of H-AS2 on LIQPIT's minute cache, counts, "
                         "coverage, design fixes, null worlds, lines, false rates, power",
                         data="data/research/bookres/premise.json", programme=PROGRAMME, version=VERSION, cap_dir=_cap()))
    print("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


def diary() -> None:
    from ai_trader.research.bystream import common as BS

    for e in json.loads((_cap() / "diary_entries.json").read_text(encoding="utf-8")):
        BS.diary(e["kind"], e["title"], e["body"], hyps=tuple(e.get("hyps", ("MEC-LIQ-BOOKRES", "MEC-LIQ-PERMIMP"))),
                 tags=(PROGRAMME,), cap_dir=_cap())
    print("[diary] done")


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
