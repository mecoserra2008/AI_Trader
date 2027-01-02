"""LOOPHYB record step (bookkeeping): D-LOOPH-HYB's pooled descriptive row through hypotheses.record (origin's registry
patched in memory; the written line captured), from data/research/loophyb/d_looph_hyb.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.loophyb.record
"""

from __future__ import annotations

from . import common as C


def _s(x: dict) -> dict:
    out = {"slots": x["slots"], "producer_weeks": x["producer_weeks"], "false": x["false"], "rate": round(x["rate"], 4),
           "lo90": round(x["lo90"], 4), "hi90": round(x["hi90"], 4),
           "truth_runs": [[t["producer"], t["first"], t["slots"], t["latency"]] for t in x["truth_runs"]], "all_detected": x["all_detected"],
           "false_episodes": [[e["producer"], e["first"], e["last"]] + ([e["class"]] if "class" in e else []) for e in x["false_episodes"]]}
    for k in ("fast_slots", "slow_slots", "xinf_slots", "untagged", "mixed_loops"):
        if k in x:
            out[k] = x[k]
    return out


def _fe(lst: list[dict]) -> list[list[str]]:
    return [[e["producer"], e["first"]] for e in lst]


def metrics(d: dict) -> dict:
    hyb = {k: _s(d[k]) for k in ("w0_hyb", "w01_hyb", "w1_hyb", "w012_hyb")}
    beside = {k: _s(d[k]) for k in ("w012_ln", "w012_ev", "w012_awake", "w012_kg1")}
    rb = {k: {"false": v["false"], "slots": v["slots"], "latency": {t["producer"]: t["latency"] for t in v["truth_runs"]}}
          for k, v in d["rb1_runs"].items()}
    classes = {p: c for p, c in d["w012_hyb"].get("classes", {}).items()}
    return {"events": d["events"], "check_times": d["check_times"], "fast_max_s": d["fast_max_s"], "slow_rule": d["slow_rule"],
            "rb1": d["rb1"], "rb1_runs": rb, **hyb, **beside,
            **{k: _fe(d[k]) for k in d if "_gone_vs_" in k or "_new_vs_" in k},
            "arms": {a: {w: _s(v) for w, v in x.items()} for a, x in d["arms"].items()},
            "optx_fwd": {k: [[t["first"], t["slots"], t["latency"]] for t in v] for k, v in d["optx_fwd"].items()},
            "classes_w012": classes}


def main(note: str) -> dict:
    reg = C.origin_registry()
    d = C.load("d_looph_hyb.json")
    return C.record("D-LOOPH-HYB", metrics(d), note=note, data=f"data/research/loophyb/d_looph_hyb.json; {C.REPORT}", registry=reg)
