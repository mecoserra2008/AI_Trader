"""LOOPAW record step (bookkeeping): D-LOOPH-AWAKE's pooled descriptive row through hypotheses.record (origin's registry
patched in memory; the written line captured), from data/research/loopaw/d_looph_awake.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.loopaw.record
"""

from __future__ import annotations

from . import common as C


def _s(x: dict) -> dict:
    return {"slots": x["slots"], "producer_weeks": x["producer_weeks"], "false": x["false"], "rate": round(x["rate"], 4),
            "lo90": round(x["lo90"], 4), "hi90": round(x["hi90"], 4),
            "truth_runs": [[t["producer"], t["first"], t["slots"], t["latency"]] for t in x["truth_runs"]], "all_detected": x["all_detected"],
            "false_episodes": [[e["producer"], e["first"], e["last"]] for e in x["false_episodes"]]}


def _fe(lst: list[dict]) -> list[list[str]]:
    return [[e["producer"], e["first"]] for e in lst]


def metrics(d: dict) -> dict:
    keep = ("after", "next", "min", "live_nn_asleep", "ev_asleep", "awake_asleep", "awake_asleep_min")
    return {"events": d["events"], "check_times": d["check_times"], "rb1": d["rb1"],
            **{k: _s(d[k]) for k in ("w0_ln", "w0_ev", "w0_awake", "w01_ln", "w01_ev", "w01_awake", "w1_ln", "w1_ev", "w1_awake")},
            **{k: _fe(d[k]) for k in d if "_gone_vs_" in k or "_new_vs_" in k},
            "arms": {a: {w: _s(v) for w, v in x.items()} for a, x in d["arms"].items()},
            "gaps": [{k: g[k] for k in keep} for g in d["gaps"]], "gaps_agreement_awake_vs_ev": d["gaps_agreement_awake_vs_ev"],
            "gaps_agreement_awake_vs_ln": d["gaps_agreement_awake_vs_ln"],
            "gaps_60_75_read_asleep": [[g["after"], g["next"], g["min"]] for g in d["gaps_60_75_read_asleep"]], "all_check_gaps": d["all_check_gaps"]}


def main(note: str) -> dict:
    reg = C.origin_registry()
    d = C.load("d_looph_awake.json")
    return C.record("D-LOOPH-AWAKE", metrics(d), note=note, data=f"data/research/loopaw/d_looph_awake.json; {C.REPORT}", registry=reg)
