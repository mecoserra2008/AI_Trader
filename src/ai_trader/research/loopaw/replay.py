"""D-LOOPH-AWAKE (LOOPAW exact check, descriptive; registered b296e0d before this was computed).

D-LOOPH-REPLAY re-run with no wake exemptions and artefact ages on the checker's awake clock (loopaw.awake). looph.replay.main
and looph.detector (7b3a4ec, FROZEN) are called unchanged except for in-memory swaps for the duration of each call
(loopaw.awake.swapped). RB-1 also runs loopw's event-log source (rule 'main') through the same swap mechanism.

    $G .venv/Scripts/python.exe -m ai_trader.research.loopaw.replay

Read only: research/desk, logs/ (via looph.replay), the System event log (via loopw.wake.events, RB-1 only; no snapshot is
written). Outputs: data/research/loopaw/.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR
from ai_trader.research.loopw import replay as LWR
from ai_trader.research.loopw import wake as W

from . import awake as A
from . import common as C

UTC = timezone.utc
W0, W1, W01 = LWR.W0, LWR.W1, LWR.W01
ALL = (datetime(2020, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC))
RB1_LN = LWR.RB1                                    # 848 slots, 7 false, latencies xs v3 -1 / forward_tests 0
RB1_EV = [("loop:altwk_fwd", "2026-12-31/0211"), ("snap:geometry", "2026-12-06/1939"), ("snap:xs_v3", "2026-12-06/1939")]


def check_times(end: datetime | None = None) -> tuple[list[datetime], list[str]]:
    """as_of and label of every desk slot (with as_of < end when given)."""
    sl = LWR.slot_list((ALL[0], end or ALL[1]))
    return [t for t, _ in sl], [s for _, s in sl]


def run(window, mode: str, name: str, clk: A.Clock | None = None, ev: list[dict] | None = None, cfgs=None) -> dict:
    """looph.replay.main on the window with cfgs [FROZEN]: mode 'ln' (unchanged), 'ev' (loopw.wake rule main), 'awake' (clk)."""
    if mode == "ln":
        cm = A.swapped(C.save)
    elif mode == "ev":
        cm = A.swapped(C.save, exempt_fn=W.make_exempt(ev, "main"))
    else:
        cm = A.swapped(C.save, clk=clk)
    with cm:
        out = LR.main(start=window[0], end=window[1], cfgs=cfgs or [LD.FROZEN], out_name=f"runs/{name}.json")
    C.log(name, "slots", out["slots"], "false", out["grid"][0]["false"])
    return out


def summary(out: dict) -> dict:
    return LWR.summary(out)


def _key(e):
    return (e["producer"], e["first"])


def main() -> dict:
    ev = W.events(live=True, snapshots=True)
    times, labels = check_times()
    clocks = {r: A.Clock(A.asleep_intervals(times, r)) for r in A.RULES}
    clocks["wall"] = A.Clock([])
    res: dict = {"events": W.coverage(ev), "windows": {"W0": W0, "W1": W1, "W01": W01}, "check_times": len(times),
                 "first_check": labels[0], "last_check": labels[-1],
                 "asleep_intervals_main": [{"a": a, "b": b, "min": round((b - a).total_seconds() / 60, 1)} for a, b in clocks["main"].ivs]}

    # (1) RB-1
    ln0, ev0 = summary(run(W0, "ln", "w0_ln")), summary(run(W0, "ev", "w0_ev", ev=ev))
    res["w0_ln"], res["w0_ev"] = ln0, ev0
    res["rb1"] = {"ln_reproduces": ln0["slots"] == RB1_LN["slots"] and ln0["false"] == RB1_LN["false"]
                  and {t["producer"]: t["latency"] for t in ln0["truth_runs"]} == RB1_LN["latency"],
                  "ev_reproduces": sorted(_key(e) for e in ev0["false_episodes"]) == sorted(RB1_EV)}
    # (2) awake on W0, W01, W1 and (4) arms
    for wn, w in (("w0", W0), ("w01", W01), ("w1", W1)):
        res[f"{wn}_awake"] = summary(run(w, "awake", f"{wn}_awake", clk=clocks["main"]))
    for wn, w in (("w01", W01), ("w1", W1)):
        res[f"{wn}_ln"] = summary(run(w, "ln", f"{wn}_ln"))
        res[f"{wn}_ev"] = summary(run(w, "ev", f"{wn}_ev", ev=ev))
    res["arms"] = {arm: {wn: summary(run(w, "awake", f"{wn}_{arm}", clk=clocks[arm])) for wn, w in (("w0", W0), ("w01", W01))}
                   for arm in ("wall", "excess", "thr3")}
    # gone / new vs live_nn and event log
    for wn in ("w0", "w01"):
        aw_k = {_key(e) for e in res[f"{wn}_awake"]["false_episodes"]}
        for src in ("ln", "ev"):
            s_k = {_key(e) for e in res[f"{wn}_{src}"]["false_episodes"]}
            res[f"{wn}_gone_vs_{src}"] = [e for e in res[f"{wn}_{src}"]["false_episodes"] if _key(e) not in aw_k]
            res[f"{wn}_new_vs_{src}"] = [e for e in res[f"{wn}_awake"]["false_episodes"] if _key(e) not in s_k]
    # (3) gap table over W01
    sl = LWR.slot_list(W01)
    wt, wl = [t for t, _ in sl], [s for _, s in sl]
    live_nn = sorted(r["start"] for r in LR.read_runs(LR.log_files("logs/live_nn_*"), "live_nn", W01[1]))
    gaps = LWR.gap_table(wt, wl, live_nn, ev)
    for g in gaps:
        a, b = wt[wl.index(g["after"])], wt[wl.index(g["next"])]
        g["awake_asleep"] = (b - a).total_seconds() > A.GAP_FACTOR * A.CHECK_CADENCE_S
        g["awake_asleep_min"] = round(clocks["main"].asleep_s(a, b) / 60, 1)
    res["gaps"] = gaps
    res["gaps_agreement_awake_vs_ev"] = {f"awake_{'asleep' if x else 'awake'}/event_{'asleep' if y else 'awake'}":
                                         sum(1 for g in gaps if g["awake_asleep"] == x and g["ev_asleep"] == y) for x in (True, False) for y in (True, False)}
    res["gaps_agreement_awake_vs_ln"] = {f"awake_{'asleep' if x else 'awake'}/live_nn_{'asleep' if y else 'awake'}":
                                         sum(1 for g in gaps if g["awake_asleep"] == x and g["live_nn_asleep"] == y) for x in (True, False) for y in (True, False)}
    res["gaps_60_75_read_asleep"] = [g for g in gaps if 60 < g["min"] <= 75]
    # every check gap > 60 min over all slots: minutes distribution near the threshold
    allg = [(b - a).total_seconds() / 60 for a, b in zip(times, times[1:])]
    res["all_check_gaps"] = {"n": len(allg), "gt45": sum(g > 45 for g in allg), "gt60": sum(g > 60 for g in allg),
                             "in_55_65": sum(55 <= g <= 65 for g in allg), "in_60_65": sum(60 < g <= 65 for g in allg),
                             "gt90": sum(g > 90 for g in allg)}
    C.save("d_looph_awake.json", res)
    C.log("done rb1", res["rb1"], "w0 awake false", res["w0_awake"]["false"], "w01", res["w01_awake"]["false"])
    return res




if __name__ == "__main__":
    main()
