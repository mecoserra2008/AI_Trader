"""D-LOOPH-WAKE (LOOPW exact check, descriptive; registered 2475e96 before this was computed).

D-LOOPH-REPLAY re-run with the wake / boot exemptions taken from the System event log (loopw.wake) instead of live_nn run
markers. looph.replay.main and looph.detector (7b3a4ec) are called unchanged except for two in-memory swaps for the duration
of each call: detector.exempt_indices (the wake source) and looph.common.save (outputs redirected to data/research/loopw/).

    $G .venv/Scripts/python.exe -m ai_trader.research.loopw.replay

Read only: research/desk, logs/ (via looph.replay), the System event log (via loopw.wake). Outputs: data/research/loopw/.
"""

from __future__ import annotations

import bisect
import contextlib
from datetime import datetime, timezone

from ai_trader.research.looph import common as LC
from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR

from . import common as C
from . import wake as W

UTC = timezone.utc
W0 = (datetime(2026, 11, 15, tzinfo=UTC), datetime(2026, 12, 31, 4, 0, tzinfo=UTC))
W1 = (datetime(2026, 12, 31, 4, 0, tzinfo=UTC), datetime(2027, 1, 1, 21, 0, tzinfo=UTC))
W01 = (W0[0], W1[1])
RB1 = {"slots": 848, "false": 7, "latency": {"snap:xs_v3": -1, "loop:forward_tests": 0}}


@contextlib.contextmanager
def swapped(exempt_fn=None):
    """Swap looph.detector.exempt_indices (when given) and redirect looph.common.save to loopw's guarded save."""
    old_ex, old_save = LD.exempt_indices, LC.save
    if exempt_fn is not None:
        LD.exempt_indices = exempt_fn
    LC.save = C.save
    try:
        yield
    finally:
        LD.exempt_indices, LC.save = old_ex, old_save


def run(window, source: str, ev: list[dict], cfgs, name: str) -> dict:
    """looph.replay.main on the window; source 'live_nn' (looph's registered proxy, no swap) or a loopw.wake rule."""
    fn = None if source == "live_nn" else W.make_exempt(ev, source)
    with swapped(fn):
        out = LR.main(start=window[0], end=window[1], cfgs=cfgs, out_name=f"runs/{name}.json")
    sel = out["selected"]
    C.log(name, "slots", out["slots"], "selected", sel and sel["cfg"], "false", sel and sel["false"])
    return out


def frozen_row(out: dict) -> dict:
    return next(r for r in out["grid"] if r["cfg"] == LD.FROZEN)


def false_eps(out: dict) -> list[dict]:
    """False episodes of the selected configuration (FROZEN when cfgs=[FROZEN] or when the grid selects it)."""
    det = out.get("selected_detail") or {}
    return [{"producer": p, "first": a, "last": b} for p, v in sorted(det.items()) for a, b in v["false_episodes"]]


def summary(out: dict) -> dict:
    r = frozen_row(out)
    ex = out["exempt_slots"]
    return {"slots": out["slots"], "first": out["first"], "last": out["last"], "producer_weeks": round(out["producer_weeks"], 3),
            "false": r["false"], "rate": r["false_rate"], "lo90": r["false_rate_lo90"], "hi90": r["false_rate_hi90"],
            "truth_runs": r["truth_runs"], "all_detected": r["history_all_detected"],
            "selected_is_frozen": out["selected"] is not None and out["selected"]["cfg"] == LD.FROZEN,
            "false_episodes": false_eps(out), "exempt_E2": ex.get(2) or ex.get("2") or []}


def slot_list(window) -> list[tuple[datetime, str]]:
    """(as_of, slot label) of every desk slot in the window, ordered by as_of (as looph.replay reads them)."""
    out = []
    for s in LR.slot_dirs():
        st = LR.G.slot_status(s)
        t = C.utc(st["as_of"])
        if window[0] <= t < window[1]:
            out.append((t, st["slot"]))
    return sorted(out)


def gap_table(times: list[datetime], labels: list[str], live_nn: list[datetime], ev: list[dict]) -> list[dict]:
    ivs = W.intervals(ev, times, "main")
    un = W.union(ivs)
    bts = W.boots(ev)
    un_sb = W.union(W.intervals(ev, times, "standby"))
    un_42 = W.union(W.intervals(ev, times, "kp42"))
    rows = []
    for i in range(1, len(times)):
        a, b = times[i - 1], times[i]
        g = (b - a).total_seconds() / 60
        if g <= LD.SLOT_GAP_MIN:
            continue
        n = bisect.bisect_left(live_nn, b) - bisect.bisect_right(live_nn, a)
        rows.append({"after": labels[i - 1], "next": labels[i], "min": round(g, 1), "live_nn_inside": n, "live_nn_asleep": not LD.awake(g, n),
                     "ev_share": round(W.share(a, b, un), 3), "standby_share": round(W.share(a, b, un_sb), 3),
                     "kp42_share": round(W.share(a, b, un_42), 3), "boot_inside": any(a < t < b for t in bts), "kinds": W.kinds_in(a, b, ivs),
                     "ev_asleep": W.gap_asleep(a, b, un, bts, "main"), "ev_any": W.gap_asleep(a, b, un, bts, "any")})
    return rows


def classify(eps: list[dict], gaps: list[dict], labels: list[str]) -> list[dict]:
    """Each false episode with the slot gap > 45 min ending at its first slot, or at the slot before it (the E = 2 reach)."""
    by_next = {g["next"]: g for g in gaps}
    out = []
    for e in eps:
        i = labels.index(e["first"])
        near = [by_next[labels[j]] for j in (i, i - 1) if j >= 1 and labels[j] in by_next]
        g = near[0] if near else None
        out.append({**e, "gap": g, "standby_ge_50": bool(g and g["standby_share"] >= W.SHARE), "ev_asleep": bool(g and g["ev_asleep"])})
    return out


def main() -> dict:
    ev = W.events(live=True, snapshots=True)
    snap = W.snapshot()
    cov = W.coverage(ev)
    C.log("events", cov)
    fz = [LD.FROZEN]
    res: dict = {"events": cov, "snapshot": snap, "windows": {"W0": W0, "W1": W1, "W01": W01}}

    # (1) RB-1 and the (6) grid arm on W0
    rb = run(W0, "live_nn", ev, None, "w0_live_nn_grid")
    evg = run(W0, "main", ev, None, "w0_event_grid")
    rbs = summary(rb)
    res["rb1"] = {**rbs, "selected": rb["selected"]["cfg"],
                  "reproduces": rbs["slots"] == RB1["slots"] and rbs["false"] == RB1["false"] and rbs["selected_is_frozen"]
                  and {t["producer"]: t["latency"] for t in rbs["truth_runs"]} == RB1["latency"]}
    # (2) FROZEN with the event-log source on W0 (from the same grid run; false episodes listed for FROZEN via a frozen-only run)
    e0 = run(W0, "main", ev, fz, "w0_event")
    res["w0_event"] = summary(e0)
    res["w0_event_grid_selected"] = evg["selected"] and {"cfg": evg["selected"]["cfg"], "false": evg["selected"]["false"],
                                                         "rate": evg["selected"]["false_rate"]}
    res["w0_event_grid"] = [{"cfg": r["cfg"], "admissible": r["admissible"], "false": r["false"], "latency": [x["latency"] for x in r["truth_runs"]]}
                            for r in evg["grid"]]

    # (3) / (4) gap readings over W01 and the 7 classified
    sl = slot_list(W01)
    times, labels = [t for t, _ in sl], [s for _, s in sl]
    live_nn = sorted(r["start"] for r in LR.read_runs(LR.log_files("logs/live_nn_*"), "live_nn", W01[1]))
    gaps = gap_table(times, labels, live_nn, ev)
    res["gaps"] = gaps
    res["gaps_agreement"] = {f"live_nn_{'asleep' if x else 'awake'}/event_{'asleep' if y else 'awake'}":
                             sum(1 for g in gaps if g["live_nn_asleep"] == x and g["ev_asleep"] == y) for x in (True, False) for y in (True, False)}
    res["classified_7"] = classify(rbs["false_episodes"], gaps, labels)
    keep = {(e["producer"], e["first"]) for e in res["w0_event"]["false_episodes"]}
    old = {(e["producer"], e["first"]) for e in rbs["false_episodes"]}
    res["gone"] = [e for e in rbs["false_episodes"] if (e["producer"], e["first"]) not in keep]
    res["new"] = [e for e in res["w0_event"]["false_episodes"] if (e["producer"], e["first"]) not in old]

    # (5) the 12-31 .. 01-01 sleep as data
    res["w01_live_nn"] = summary(run(W01, "live_nn", ev, fz, "w01_live_nn"))
    res["w01_event"] = summary(run(W01, "main", ev, fz, "w01_event"))
    res["w1_live_nn"] = summary(run(W1, "live_nn", ev, fz, "w1_live_nn"))
    res["w1_event"] = summary(run(W1, "main", ev, fz, "w1_event"))
    res["new_sleep_gap"] = [g for g in gaps if g["after"].startswith("2026-12-31") and g["next"].startswith("2027-01-01")]
    res["new_sleep_intervals"] = [{"kind": iv["kind"], "a": iv["a"], "b": iv["b"], "src": iv["src"]} for iv in W.intervals(ev, times, "kp42")
                                  if iv["b"] > datetime(2026, 12, 31, 3, 0, tzinfo=UTC) and iv["a"] < W1[1]]
    res["new_sleep_live_nn_runs"] = [t for t in live_nn if datetime(2026, 12, 31, 3, 40, tzinfo=UTC) < t < datetime(2027, 1, 1, 18, 49, tzinfo=UTC)]

    # (6) arms on W0 and W01 (FROZEN)
    res["arms"] = {}
    for rule in ("any", "union", "kp42", "standby"):
        res["arms"][rule] = {"w0": summary(run(W0, rule, ev, fz, f"w0_{rule}")), "w01": summary(run(W01, rule, ev, fz, f"w01_{rule}"))}
    C.save("d_looph_wake.json", res)
    C.log("done", "rb1", res["rb1"]["reproduces"], "w0 event false", res["w0_event"]["false"], "gone", len(res["gone"]), "new", len(res["new"]))
    return res


def explore_kg1() -> dict:
    """Exploration after the registered outputs (not registered in D-LOOPH-WAKE): the 'kg1' arm (Kernel-General 1 clock jumps
    > 5 min added) on W0 and W01 with FROZEN, and each slot gap's share under it. Output d_looph_wake_kg1.json."""
    ev = W.events(live=True, snapshots=True)
    snap = W.snapshot()
    fz = [LD.FROZEN]
    sl = slot_list(W01)
    times, labels = [t for t, _ in sl], [s for _, s in sl]
    un = W.union(W.intervals(ev, times, "kg1"))
    bts = W.boots(ev)
    jumps = [{"a": iv["a"], "b": iv["b"], "min": round((iv["b"] - iv["a"]).total_seconds() / 60, 1)} for iv in W.intervals(ev, times, "kg1")
             if iv["kind"] == "clock_jump"]
    gaps = []
    for i in range(1, len(times)):
        a, b = times[i - 1], times[i]
        if (b - a).total_seconds() / 60 > LD.SLOT_GAP_MIN:
            gaps.append({"after": labels[i - 1], "next": labels[i], "kg1_share": round(W.share(a, b, un), 3), "kg1_asleep": W.gap_asleep(a, b, un, bts, "kg1")})
    res = {"events": W.coverage(ev), "snapshot": snap, "clock_jumps": jumps, "gaps": gaps,
           "w0": summary(run(W0, "kg1", ev, fz, "w0_kg1")), "w01": summary(run(W01, "kg1", ev, fz, "w01_kg1"))}
    C.save("d_looph_wake_kg1.json", res)
    C.log("kg1", "w0 false", res["w0"]["false"], "w01 false", res["w01"]["false"])
    return res


if __name__ == "__main__":
    import sys

    explore_kg1() if "--kg1" in sys.argv else main()
