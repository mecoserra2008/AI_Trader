"""LOOPW record step (bookkeeping): D-LOOPH-WAKE's pooled descriptive row through hypotheses.record (origin's registry patched
in memory; the written line captured), from data/research/loopw/d_looph_wake.json (+ d_looph_wake_kg1.json, exploration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.loopw.record
"""

from __future__ import annotations

from . import common as C


def _s(x: dict) -> dict:
    return {"slots": x["slots"], "false": x["false"], "rate": round(x["rate"], 4), "lo90": round(x["lo90"], 4), "hi90": round(x["hi90"], 4),
            "latency": {t["producer"]: t["latency"] for t in x["truth_runs"]}, "all_detected": x["all_detected"],
            "false_episodes": [[e["producer"], e["first"], e["last"]] for e in x["false_episodes"]]}


def wake_metrics(d: dict, k: dict | None) -> tuple[dict, str]:
    c7 = [{"producer": c["producer"], "first": c["first"], "gap": c["gap"] and {x: c["gap"][x] for x in ("after", "next", "min", "live_nn_inside",
           "ev_share", "standby_share", "kinds", "ev_asleep")}, "standby_ge_50": c["standby_ge_50"]} for c in d["classified_7"]]
    m = {"events": d["events"], "rb1_reproduces": d["rb1"]["reproduces"], "rb1": _s(d["rb1"]), "w0_event": _s(d["w0_event"]),
         "w0_event_grid_selected": d["w0_event_grid_selected"], "gone": d["gone"], "new": d["new"], "classified_7": c7,
         "gaps_agreement": d["gaps_agreement"], "gaps": d["gaps"], "w01_live_nn": _s(d["w01_live_nn"]), "w01_event": _s(d["w01_event"]),
         "w1_live_nn": _s(d["w1_live_nn"]), "w1_event": _s(d["w1_event"]), "new_sleep_gap": d["new_sleep_gap"],
         "new_sleep_intervals": d["new_sleep_intervals"], "new_sleep_live_nn_runs": d["new_sleep_live_nn_runs"],
         "arms": {r: {"w0": _s(v["w0"]), "w01": _s(v["w01"])} for r, v in d["arms"].items()}}
    if k:
        m["exploration_kg1_not_registered"] = {"w0": _s(k["w0"]), "w01": _s(k["w01"]), "new_sleep_share": next(
            (g["kg1_share"] for g in k["gaps"] if g["after"].startswith("2026-12-31") and g["next"].startswith("2027-01-01")), None)}
    w0, ev, nsg = d["rb1"], d["w0_event"], d["new_sleep_gap"][0]
    note = (f"RB-1: looph.replay unchanged reproduces {w0['slots']} slots, {w0['false']} false episodes and truth-run latencies xs v3 -1 / forward_tests 0 "
            f"(FROZEN k 1.5 / m 3 / P1 / E 2 selected). With the event-log wake source (System log: Power-Troubleshooter 1, Kernel-Power 506 -> 507, "
            f"EventLog 6006 -> 6005, 6008 / KP41; asleep iff >= 50 % of a > 45-min slot gap is covered or a boot falls inside) the frozen detector has "
            f"{ev['false']} false episodes on the same 848 slots ({ev['rate']:.2f} per producer-week, 90 % bounds {ev['lo90']:.2f}-{ev['hi90']:.2f}; live_nn "
            f"{w0['rate']:.2f}, {w0['lo90']:.2f}-{w0['hi90']:.2f}); the 4 episodes of 12-08 go, none is new, both truth runs keep latency -1 / 0, and the 81-grid "
            "rule still selects FROZEN. Of the 7: 2 (xs v3 and geometry at 12-08 14:06) follow a gap 95 % covered by a modern-standby span (506 -> 507); 2 "
            "(xs v3 and tape at 12-08 20:39) follow a gap 65 % covered by a hibernation (Power-Troubleshooter 1 sleep 18:03 -> wake 20:36; Kernel-Power 42 "
            "target S4), not modern standby; 3 are awake gaps (12-06 19:39 skipped live_nn hours, no slot gap; altwk_fwd 12-31 02:11, no event). Gap "
            f"agreement over W01 (32 gaps > 45 min): {d['gaps_agreement']}. The 12-31 .. 01-01 sleep (slot gap {nsg['after']} -> {nsg['next']}, "
            f"{nsg['min']:.0f} min, {nsg['live_nn_inside']} live_nn runs inside) is read asleep by live_nn but AWAKE by the registered event-log rule "
            f"(share {nsg['ev_share']:.3f}): standby 04:20 -> 07:39, then a hibernation at 07:39:53 (Kernel-Power 42 target S4) whose resume left no "
            "Power-Troubleshooter 1 and a Kernel-Power 107 stamped 07:40:18 by the stopped clock; the System log is silent 12-31 07:40 .. 01-01 17:19. "
            f"On W01 the frozen detector has {d['w01_live_nn']['false']} (live_nn) vs {d['w01_event']['false']} (event log) false episodes; the new sleep adds "
            "wkmmq_rec 01-01 (one episode under either source; it starts 2 slots earlier without the exemption) and a truth run optx_fwd 01-01 18:49 "
            "(latency 2 live_nn, 0 event log). Arms on W0 / W01: any-overlap 3 / 4, union 3 / 4, KP42 -> 107 added 3 / 4, standby spans only 11 / 12 "
            "(12-07 and the 12-18 / 12-19 restarts are not standby). Exploration after these outputs, not registered: Kernel-General 1 clock jumps "
            "> 5 min mark both hibernations (12-08 153 min; 12-31 07:40 -> 01-01 17:19, 2,019 min); with them the new gap is 94 % asleep; counts 3 / 4. "
            "Descriptive; looph code and FROZEN unchanged (in-memory swap).")
    return m, note


def main() -> dict:
    reg = C.origin_registry()
    d = C.load("d_looph_wake.json")
    try:
        k = C.load("d_looph_wake_kg1.json")
    except OSError:
        k = None
    m, note = wake_metrics(d, k)
    return C.record("D-LOOPH-WAKE", m, note=note, data=f"data/research/loopw/d_looph_wake.json; {C.REPORT}", registry=reg)


if __name__ == "__main__":
    r = main()
    print(r["id"], r["verdict"], len(r["note"]))
