"""D-LOOPH-HYB (LOOPHYB exact check, descriptive; registered 1412c34 before this was computed).

D-LOOPH-REPLAY re-run with the hybrid clock (loophyb.hybrid). looph.replay.main and looph.detector (7b3a4ec, FROZEN) are called
unchanged except for in-memory swaps for the duration of each call. RB-1 re-runs the three registered clocks (live_nn
unchanged, loopw's event-log rule main, loopaw's awake clock) and loopw's kg1 arm through the same mechanism and compares them
with D-LOOPH-REPLAY / D-LOOPH-WAKE / D-LOOPH-AWAKE and the kg1 exploration.

    $G .venv/Scripts/python.exe -m ai_trader.research.loophyb.replay

Read only: research/desk, logs/ (via looph.replay), the System event log (via loopw.wake; one live query, a copy saved to
data/research/loophyb/evlog), data/research/loopw/evlog and the parents' stored outputs (RB-1 only). Outputs:
data/research/loophyb/.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR
from ai_trader.research.loopaw import awake as A
from ai_trader.research.loopw import replay as LWR
from ai_trader.research.loopw import wake as W

from . import common as C
from . import hybrid as H

UTC = timezone.utc
W0, W1, W01 = LWR.W0, LWR.W1, LWR.W01
W012 = (W0[0], datetime(2027, 1, 2, 1, 0, tzinfo=UTC))
ARMS = {"evmain": {"rule": "main"}, "noxinf": {"xinf": False}, "loopcad": {"classify": "loopcad"}}
RB1_LN = LWR.RB1
RB1_EV = [("loop:altwk_fwd", "2026-12-31/0211"), ("snap:geometry", "2026-12-06/1939"), ("snap:xs_v3", "2026-12-06/1939")]


def check_times(end: datetime) -> list[datetime]:
    """as_of of every desk slot with as_of < end (loopaw's check times)."""
    return [t for t, _ in LWR.slot_list((datetime(2020, 1, 1, tzinfo=UTC), end))]


def run(window, mode: str, name: str, clk: A.Clock | None = None, ev: list[dict] | None = None, rule: str = H.SLOW_RULE,
        classify: str = "output", xinf: bool = True) -> dict:
    """looph.replay.main on the window with cfgs [FROZEN]. mode: 'ln' (unchanged), 'ev' (loopw.wake rule main), 'kg1' (loopw
    rule kg1 for every producer), 'awake' (loopaw's clock), 'hyb' (the hybrid; rule / classify / xinf for the arms)."""
    hyb = None
    if mode == "ln":
        cm = A.swapped(C.save)
    elif mode in ("ev", "kg1"):
        cm = A.swapped(C.save, exempt_fn=W.make_exempt(ev, "main" if mode == "ev" else "kg1"))
    elif mode == "awake":
        cm = A.swapped(C.save, clk=clk)
    elif mode == "hyb":
        hyb = H.Hybrid(clk, classify=classify, xinf=xinf)
        cm = H.swapped(C.save, hyb, W.make_exempt(ev, rule))
    else:
        raise ValueError(mode)
    with cm:
        out = LR.main(start=window[0], end=window[1], cfgs=[LD.FROZEN], out_name=f"runs/{name}.json")
    if hyb is not None:
        out["hyb_classes"] = hyb.classes()
        out["hyb_mixed"] = dict(hyb.mixed)
        out["hyb_untagged"] = hyb.untagged
    C.log(name, "slots", out["slots"], "false", out["grid"][0]["false"])
    return out


def summary(out: dict) -> dict:
    s = LWR.summary(out)
    if "hyb_classes" in out:
        cl = out["hyb_classes"]
        s["classes"] = cl
        s["mixed_loops"] = out["hyb_mixed"]
        s["untagged"] = out["hyb_untagged"]
        s["fast_slots"] = sum(v.get("fast", 0) for v in cl.values())
        s["slow_slots"] = sum(v.get("slow", 0) for v in cl.values())
        s["xinf_slots"] = sum(v.get("xinf", 0) for v in cl.values())
        for e in s["false_episodes"]:
            c = cl.get(e["producer"], {})
            e["class"] = "fast" if c.get("fast", 0) >= c.get("slow", 0) else "slow"
            e["class_slots"] = c
    return s


def _key(e):
    return (e["producer"], e["first"])


def _lat(s: dict) -> dict:
    return {t["producer"]: t["latency"] for t in s["truth_runs"]}


def main() -> dict:
    ev = H.events(live=True, save_snapshot=True)
    times = check_times(W012[1])
    clk = A.Clock(A.asleep_intervals(times, "main"))
    res: dict = {"events": W.coverage(ev), "windows": {"W0": W0, "W1": W1, "W01": W01, "W012": W012}, "check_times": len(times),
                 "asleep_intervals_main": len(clk.ivs), "fast_max_s": H.FAST_MAX_S, "slow_rule": H.SLOW_RULE}

    # (1) RB-1
    rb: dict = {}
    for wn, w in (("w0", W0), ("w01", W01)):
        for mode in ("ln", "ev", "awake", "kg1"):
            rb[f"{wn}_{mode}"] = summary(run(w, mode, f"{wn}_{mode}", clk=clk, ev=ev))
    aw_ref = C.ROOT / "data" / "research" / "loopaw" / "d_looph_awake.json"
    kg_ref = C.ROOT / "data" / "research" / "loopw" / "d_looph_wake_kg1.json"
    import json

    awd = json.loads(aw_ref.read_text(encoding="utf-8")) if aw_ref.is_file() else {}
    kgd = json.loads(kg_ref.read_text(encoding="utf-8")) if kg_ref.is_file() else {}

    def same(s, ref):
        return bool(ref) and s["slots"] == ref["slots"] and s["false"] == ref["false"] and \
            sorted(_key(e) for e in s["false_episodes"]) == sorted(_key(e) for e in ref["false_episodes"]) and _lat(s) == _lat(ref)

    res["rb1"] = {
        "replay": rb["w0_ln"]["slots"] == RB1_LN["slots"] and rb["w0_ln"]["false"] == RB1_LN["false"] and _lat(rb["w0_ln"]) == RB1_LN["latency"],
        "wake": sorted(_key(e) for e in rb["w0_ev"]["false_episodes"]) == sorted(RB1_EV),
        "awake_w0": same(rb["w0_awake"], awd.get("w0_awake")),
        "awake_w01": same(rb["w01_awake"], awd.get("w01_awake")),
        "awake_optx_missed": _lat(rb["w01_awake"]).get("loop:optx_fwd", "absent") is None,
        "ln_w01": same(rb["w01_ln"], awd.get("w01_ln")), "ev_w01": same(rb["w01_ev"], awd.get("w01_ev")),
        "kg1_w0": same(rb["w0_kg1"], kgd.get("w0")), "kg1_w01": same(rb["w01_kg1"], kgd.get("w01")),
    }
    res["rb1_runs"] = rb
    C.log("rb1", res["rb1"])

    # (2) the hybrid, (3) the registered clocks on W012
    for wn, w in (("w0", W0), ("w01", W01), ("w1", W1), ("w012", W012)):
        res[f"{wn}_hyb"] = summary(run(w, "hyb", f"{wn}_hyb", clk=clk, ev=ev))
    for mode in ("ln", "ev", "awake", "kg1"):
        res[f"w012_{mode}"] = summary(run(W012, mode, f"w012_{mode}", clk=clk, ev=ev))
    for wn in ("w0", "w01", "w012"):
        hk = {_key(e) for e in res[f"{wn}_hyb"]["false_episodes"]}
        for src in ("ln", "ev", "awake", "kg1"):
            s = res[f"{wn}_{src}"] if wn == "w012" else rb[f"{wn}_{src}"]
            sk = {_key(e) for e in s["false_episodes"]}
            res[f"{wn}_gone_vs_{src}"] = [e for e in s["false_episodes"] if _key(e) not in hk]
            res[f"{wn}_new_vs_{src}"] = [e for e in res[f"{wn}_hyb"]["false_episodes"] if _key(e) not in sk]
    # (4) arms
    res["arms"] = {a: {wn: summary(run(w, "hyb", f"{wn}_{a}", clk=clk, ev=ev, **kw)) for wn, w in (("w0", W0), ("w012", W012))}
                   for a, kw in ARMS.items()}
    # optx_fwd slots on W012 under every clock
    res["optx_fwd"] = {src: [t for t in (res[f"w012_{src}"]["truth_runs"]) if t["producer"] == "loop:optx_fwd"]
                       for src in ("hyb", "ln", "ev", "awake", "kg1")}
    C.save("d_looph_hyb.json", res)
    C.log("done rb1", res["rb1"], "w0 hyb false", res["w0_hyb"]["false"], "w01", res["w01_hyb"]["false"], "w012", res["w012_hyb"]["false"])
    return res


if __name__ == "__main__":
    main()
