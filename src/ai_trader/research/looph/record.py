"""LOOPH record step (bookkeeping): D-LOOPH-REPLAY's pooled descriptive row through hypotheses.record (origin's registry
patched in memory; the written line captured), from data/research/looph/d_looph_replay.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.looph.record
"""

from __future__ import annotations

from . import common as C


def replay_metrics(d: dict) -> tuple[dict, str]:
    s = d["selected"]
    grid = [{"cfg": r["cfg"], "admissible": r["admissible"], "planted_ok": r["planted_ok"], "false": r["false"], "rate": round(r["false_rate"], 4),
             "lo90": round(r["false_rate_lo90"], 4), "hi90": round(r["false_rate_hi90"], 4), "fresh_flag_slots_per_pw": round(r["fresh_flag_slots_per_pw"], 4),
             "latency": [x["latency"] for x in r["truth_runs"]], "unjudged_episodes": r["unjudged_episodes"]} for r in d["grid"]]
    det = d["selected_detail"]
    false_eps = {p: v["false_episodes"] for p, v in det.items() if v["false"]}
    nr = {nm: {k: {"P1": x["P1"], "P2": x["P2"], "P3": x["P3"], "exits": x["exits"]} for k, x in v["hit_runs"].items()}
          for nm, v in d["notrun_lines"].items() if v["hit_runs"]}
    tonight = {p: [{"slot": x["slot"], "r": None if x["r"] is None else round(x["r"], 3), "desk_state": x["desk_state"], "c_P2": x["c"]["P2"]} for x in v["slots"]]
               for p, v in d["tonight"].items()}
    m = {"window": d["window"], "slots": d["slots"], "first_slot": d["first"], "last_slot": d["last"], "producers": len(d["producers"]),
         "producer_weeks": round(d["producer_weeks"], 2), "selected": s["cfg"], "selected_false": s["false"], "selected_rate": round(s["false_rate"], 4),
         "selected_rate_lo90": round(s["false_rate_lo90"], 4), "selected_rate_hi90": round(s["false_rate_hi90"], 4), "truth_runs": s["truth_runs"],
         "selected_false_episodes": false_eps, "planted_max_latency": d["planted"], "grid": grid, "pit_sensitivity": d["pit_sensitivity"],
         "dchk19_amber_red_xs_v3": d["dchk19_amber_red_xs_v3"], "notrun_runs_by_loop": nr, "tonight": tonight,
         "unjudged_subproducers": d["unjudged_subproducers"], "exempt_slots_E2": d["exempt_slots"]["2"]}
    note = (f"Replay of the loop-health detector on {d['slots']} desk slots ({d['first']} .. {d['last']} UTC) and the loop logs: {len(d['producers'])} producers "
            f"(5 snapshot lines, 58 feeds.json loops from 12-27 22:39), {d['producer_weeks']:.1f} producer-weeks. Truth runs (>= 3 slots with age > 2 x cadence): 2, "
            "xs v3 2026-12-20 22:09 .. 12-25 01:39 (200 slots) and forward_tests 12-27 22:39 .. 12-28 01:40 (7 slots; output 30.6 d old at the loop's start). "
            "Pattern set made no difference anywhere (P1 = P2 = P3 on every count); k 3 fails the planted check (daily cadence 48 slots late). "
            f"Registered rule selects k {s['cfg']['k']}, m {s['cfg']['m']}, P{s['cfg']['P']}, E {s['cfg']['E']} (tied at 7 false episodes with k 2 / m 2-3 / E 2; summed "
            "latency -1 vs 0 breaks it, then m 3 over m 2 by the descending tie-break): both truth runs flagged (v3 hole at 21:39, one slot before it went stale, by "
            "the artefact rule; the log rule reaches 3 consecutive 'not run' runs at 23:09; forward_tests at its first slot); false episodes 7 = 0.24 per producer-week "
            f"(90 % bounds {s['false_rate_lo90']:.2f}-{s['false_rate_hi90']:.2f}): xs v3 3, geometry 2, tape 1 (12-06 19:39-20:39 two skipped live_nn hours; 12-08 "
            "14:06 and 20:39 first slots after modern-standby sleeps that the registered live_nn proxy reads as awake), altwk_fwd 1 (2026-12-31 02:11: three exit-124 "
            "passes 00:15-01:45 inside a 117-min slot gap, one stale slot, the desk monitor RED). gx_rec's disk-stop lines (01:17, 01:27, P2) fell inside the same gap "
            "and reached c = 2 < m: not flagged (the desk monitor AMBER); carryx_fwd's exit 124 left its artefact fresh: not flagged. 'Not run' runs: live_nn xs v3 113 "
            "(all exit 0), live_nn v2 shadow 25 (exit 0, unjudged), gx_rec 2 (P2), daily_ops 3 / tsx 4 / biases 2 (P3 only). DCHK19's AMBER 1 / RED 3 on v3: 12-20 21:09 / "
            "23:09. Descriptive; no desk code edited.")
    return m, note


def main() -> dict:
    reg = C.origin_registry()
    d = C.load("d_looph_replay.json")
    m, note = replay_metrics(d)
    return C.record("D-LOOPH-REPLAY", m, note=note, data=f"data/research/looph/d_looph_replay.json; {C.REPORT}", registry=reg)


if __name__ == "__main__":
    r = main()
    print(r["id"], r["verdict"], len(r["note"]))
