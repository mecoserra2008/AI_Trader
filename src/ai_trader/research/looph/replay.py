"""D-LOOPH-REPLAY (LOOPH exact check, descriptive; registered 6b0c8d2 before this was computed).

Replays the loop-health detector (looph.detector) over the desk snapshots and the loop logs, 2026-11-15 .. 2026-12-31 04:00
UTC, for the registered 81-configuration grid, and applies the registered selection rule.

    $G .venv/Scripts/python.exe -m ai_trader.research.looph.replay

Read only: research/desk/<date>/<hhmm>/ (index, xs, tape, geometry, feeds; account.json never opened) via
dchk19.gap.slot_status (imported, not edited) and feeds.json; logs/<prefix>_*.log streamed one file at a time.
Outputs: data/research/looph/ (guarded).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_trader.research.dchk19 import gap as G

from . import common as C
from . import detector as D

UTC = timezone.utc
START = datetime(2026, 11, 15, tzinfo=UTC)
END = datetime(2026, 12, 31, 4, 0, tzinfo=UTC)
DESK = C.ROOT / "research" / "desk"
LOGS = C.ROOT / "logs"
SNAP_PRODUCERS = {"xs_v3": 3600, "geometry": 3600, "tape": None, "funding": None, "feeds": 1800}


def _j(p: Path):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def slot_dirs() -> list[Path]:
    out = []
    for d in sorted(DESK.iterdir()):
        if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name):
            for s in sorted(d.iterdir()):
                if s.is_dir() and re.fullmatch(r"\d{4}", s.name) and (s / "index.json").is_file():
                    out.append(s)
    return out


def snap_ratio(st: dict, name: str) -> float | None:
    """Artefact ratio from dchk19.gap.slot_status's per-producer entry (age_min vs the producer's cadence)."""
    e = st[name]
    if e["state"] == "unobserved":
        return None
    a = e.get("age_min")
    if name == "xs_v3" or name == "geometry":
        return float("inf") if a is None else max(a, 0.0) / 60.0
    if name == "feeds":
        return None if a is None else abs(a) / 30.0
    if name == "tape":
        cad = (st["tape_loop"].get("cadence_s") or 600) if st["tape_loop"]["state"] != "unobserved" else 600
        if e["state"] == "stale" and (a is None or a * 60 <= 2 * cad):
            return float("inf")           # status != ok
        return None if a is None else max(a, 0.0) * 60 / cad
    return None


def funding_ratio(xs: dict | None, as_of: datetime) -> float | None:
    toks = (xs or {}).get("tokens") or []
    b = next((t for t in toks if t.get("symbol") == "BTCUSDT"), None)
    if xs is None or b is None or not isinstance(b.get("funding"), dict):
        return None
    t = C.utc(b["funding"].get("last_ts"))
    if t is None:
        return float("inf")
    return max((as_of - t).total_seconds(), 0.0) / ((b["funding"].get("interval_h") or 8.0) * 3600)


def loop_ratio(lp: dict) -> float | None:
    if lp.get("state") == "ENDED":
        return None
    rs = []
    for o in lp.get("outputs") or []:
        a, cad = o.get("age_s"), o.get("cadence_s")
        if isinstance(a, (int, float)) and a >= 0 and cad:
            rs.append(a / cad)
    return max(rs) if rs else None


def log_prefix(path: str | None) -> str | None:
    if not path:
        return None
    p = path.replace("\\", "/")
    m = re.match(r"^logs/(.+?)_(\d{6}|\d{8})\.log$", p)
    if m:
        return f"logs/{m.group(1)}_*"
    return p


def log_files(prefix: str) -> list[Path]:
    if prefix.endswith("_*"):
        stem = prefix[len("logs/"):-2]
        return sorted(p for p in LOGS.glob(f"{stem}_*.log") if re.fullmatch(re.escape(stem) + r"_(\d{6}|\d{8})\.log", p.name))
    p = C.ROOT / prefix
    return [p] if p.is_file() else []


def read_runs(files: list[Path], loop: str, end: datetime = END) -> list[dict]:
    """Runs from each file, streamed line by line (only marker / candidate lines are parsed)."""
    runs: list[dict] = []
    for f in files:
        def gen(f=f):
            with open(f, "rb") as h:
                for b in h:
                    lo = b[:64].lower() if b[:3] == b"###" else b.lower()
                    if b[:1] == b"#" or b"not run" in lo or b"not starting" in lo or b"skip" in lo:
                        yield b.decode("utf-8", "replace")
        runs.extend(D.parse_runs(gen(), loop))
    runs = [r for r in runs if r["start"] < end]
    runs.sort(key=lambda r: r["start"])
    return runs


def main(start: datetime = START, end: datetime = END, cfgs: list[dict] | None = None, out_name: str = "d_looph_replay.json") -> dict:
    """The registered replay; AUD-LOOPH-F's read calls it with its own window and cfgs=[detector.FROZEN]."""
    dirs = slot_dirs()
    rows, feeds_by_slot = [], []
    catalog: dict = {}          # loop -> {log prefix, cadence}
    for s in dirs:
        st = G.slot_status(s)
        as_of = C.utc(st["as_of"])
        if not (start <= as_of < end):
            continue
        xs = _j(s / "xs.json") if (s / "xs.json").is_file() else None
        fd = _j(s / "feeds.json") if (s / "feeds.json").is_file() else None
        rr = {f"snap:{n}": snap_ratio(st, n) for n in SNAP_PRODUCERS if n != "funding"}
        rr["snap:funding"] = funding_ratio(xs, as_of)
        states = {}
        for lp in (fd or {}).get("loops") or []:
            nm = lp.get("name")
            if not nm:
                continue
            rr[f"loop:{nm}"] = loop_ratio(lp)
            states[nm] = lp.get("state")
            pre = log_prefix(lp.get("log"))
            c = catalog.setdefault(nm, {"log": pre, "cadence_s": lp.get("cadence_s"), "kind": lp.get("kind")})
            if pre and not c["log"]:
                c["log"] = pre
        rows.append({"slot": st["slot"], "as_of": as_of, "r": rr})
        feeds_by_slot.append(states)
    rows_order = sorted(range(len(rows)), key=lambda i: rows[i]["as_of"])
    rows = [rows[i] for i in rows_order]
    feeds_by_slot = [feeds_by_slot[i] for i in rows_order]
    times = [r["as_of"] for r in rows]
    C.log("slots", len(rows), rows[0]["slot"], rows[-1]["slot"], "loops", len(catalog))

    # logs
    catalog.setdefault("live_nn", {"log": "logs/live_nn_*", "cadence_s": 3600, "kind": "scheduled"})
    if not catalog["live_nn"]["log"]:
        catalog["live_nn"]["log"] = "logs/live_nn_*"
    runs_by_loop, notrun_lines = {}, {}
    for nm, c in sorted(catalog.items()):
        files = log_files(c["log"]) if c["log"] else []
        runs = read_runs(files, nm, end) if files else []
        runs_by_loop[nm] = runs
        per = defaultdict(lambda: {"P1": 0, "P2": 0, "P3": 0, "exits": defaultdict(int), "example": None})
        for r in runs:
            for key, lv in r["hits"].items():
                for P in (1, 2, 3):
                    if lv <= P:
                        per[key][f"P{P}"] += 1
                per[key]["exits"][str(r["exit"])] += 1
                per[key]["example"] = per[key]["example"] or r["text"][key]
        notrun_lines[nm] = {"files": len(files), "runs": len(runs), "exits": dict(sorted(((str(e), sum(1 for r in runs if r["exit"] == e))
                            for e in {r["exit"] for r in runs}), key=lambda x: x[0])), "hit_runs": {k: dict(v) for k, v in per.items()}}
    live_nn_starts = [r["start"] for r in runs_by_loop["live_nn"]]
    C.log("logs read", {k: v["runs"] for k, v in notrun_lines.items() if v["runs"]})

    # producers: judged (artefact) and their log key / loop
    prods = sorted({k for r in rows for k in r["r"]})
    plan = {}
    for p in prods:
        if p == "snap:xs_v3":
            plan[p] = ("live_nn", "xs_v3", 3600)
        elif p.startswith("loop:"):
            nm = p[5:]
            plan[p] = (nm, nm, catalog.get(nm, {}).get("cadence_s"))
        else:
            plan[p] = (None, None, None)
    # unjudged sub-producers (log keys that are not a judged producer's key)
    judged_keys = {(v[0], v[1]) for v in plan.values() if v[0]}
    sub = sorted({(nm, key) for nm, runs in runs_by_loop.items() for r in runs for key in r["hits"] if (nm, key) not in judged_keys})

    def cseries(nm, key, cad, P):
        runs = runs_by_loop.get(nm) or []
        if not runs:
            return [0] * len(times)
        starts = [r["start"] for r in runs]
        w = D.window_s(cad)
        return [D.consecutive(runs, starts, t, key, P, w) for t in times]

    cache = {}
    for p, (nm, key, cad) in plan.items():
        for P in (1, 2, 3):
            cache[(p, P)] = cseries(nm, key, cad, P) if nm else [0] * len(times)
    ex = {E: D.exempt_indices(times, live_nn_starts, E) for E in D.GRID_E}
    sub_c = {(nm, key, P): cseries(nm, key, catalog.get(nm, {}).get("cadence_s"), P) for nm, key in sub for P in (1, 2, 3)}

    # planted structural check per judged cadence
    cads = {}
    for p in prods:
        if p.startswith("snap:"):
            cads[p] = SNAP_PRODUCERS[p[5:]] or (600 if p == "snap:tape" else 8 * 3600)
        else:
            vals = [lp_cad for lp_cad in (catalog.get(p[5:], {}).get("cadence_s"),) if lp_cad]
            cads[p] = vals[0] if vals else None
    # loops with outputs but no loop cadence: use the outputs' cadences seen in feeds (max)
    out_cads = defaultdict(set)
    for s in dirs[-400:]:
        fd = _j(s / "feeds.json") if (s / "feeds.json").is_file() else None
        for lp in (fd or {}).get("loops") or []:
            for o in lp.get("outputs") or []:
                if o.get("cadence_s"):
                    out_cads[f"loop:{lp.get('name')}"].add(o["cadence_s"])
    for p in prods:
        if p.startswith("loop:"):
            cads[p] = max(out_cads.get(p) or {cads[p] or 3600})
    distinct = sorted({c for c in cads.values() if c})
    planted = {k: {str(c): D.planted_latency(c, k) for c in distinct} for k in D.GRID_K}

    # grid
    res, per_cfg_detail = [], {}
    obs_slots = {p: sum(1 for r in rows if r["r"].get(p) is not None) for p in prods}
    pw = sum(obs_slots.values()) / D.SLOTS_PER_WEEK
    for cfg in (cfgs or D.configs()):
        k, m, P, E = cfg["k"], cfg["m"], cfg["P"], cfg["E"]
        tot_false, lat_all, det_all, per_p = 0, [], True, {}
        fresh = 0
        for p in prods:
            rser = [r["r"].get(p) for r in rows]
            ev = D.evaluate(rser, cache[(p, P)], ex[E], k, m)
            tot_false += len(ev["false"])
            fresh += ev["fresh_flag_slots"]
            for (a, b), la in zip(ev["truth"], ev["latency"], strict=True):
                lat_all.append({"producer": p, "first": rows[a]["slot"], "last": rows[b]["slot"], "slots": b - a + 1, "latency": la})
                det_all &= la is not None and la <= D.DETECT_WITHIN
            per_p[p] = {"observed": ev["observed"], "false": len(ev["false"]), "flag_slots": ev["flag_slots"], "art_flag_slots": ev["art_flag_slots"],
                        "log_flag_slots": ev["log_flag_slots"], "fresh_flag_slots": ev["fresh_flag_slots"], "unjudged_log_flag_slots": ev["unjudged_log_flag_slots"],
                        "false_episodes": [[rows[a]["slot"], rows[b]["slot"]] for a, b in ev["false"]]}
        planted_ok = all(v <= D.DETECT_WITHIN for v in planted[k].values())
        lo, hi = D.poisson_bounds(tot_false, pw)
        # unjudged sub-producer flags (log rule only), per week of slots
        uj = sum(len(D.episodes([x >= m for x in sub_c[(nm, key, P)]])) for nm, key in sub)
        row = {"cfg": cfg, "admissible": bool(det_all and planted_ok and lat_all), "history_all_detected": det_all, "planted_ok": planted_ok,
               "false": tot_false, "producer_weeks": round(pw, 2), "false_rate": tot_false / pw, "false_rate_lo90": lo, "false_rate_hi90": hi,
               "fresh_flag_slots_per_pw": fresh / pw, "sum_latency": sum(x["latency"] for x in lat_all if x["latency"] is not None),
               "truth_runs": lat_all, "unjudged_episodes": uj}
        res.append(row)
        per_cfg_detail[json.dumps(cfg, sort_keys=True)] = per_p
    sel = D.select(res)
    C.log("selected", sel["cfg"] if sel else None, "false", sel and sel["false"], "rate", sel and round(sel["false_rate"], 3))

    # the desk monitor beside it, at the truth runs and the selected config's false episodes
    def desk_states(p, a_slot, b_slot):
        if not p.startswith("loop:"):
            return None
        nm = p[5:]
        idx = [i for i, r in enumerate(rows) if a_slot <= r["slot"] <= b_slot]
        return dict(Counter(str(feeds_by_slot[i].get(nm)) for i in idx))

    sel_key = json.dumps(sel["cfg"], sort_keys=True) if sel else None
    sel_detail = per_cfg_detail.get(sel_key) if sel_key else None
    if sel_detail:
        for p, d in sel_detail.items():
            d["desk_states_on_false"] = [desk_states(p, a, b) for a, b in d["false_episodes"]]

    # the xs v3 hole and tonight's events under every configuration
    v3 = {json.dumps(r["cfg"], sort_keys=True): [x for x in r["truth_runs"] if x["producer"] == "snap:xs_v3"] for r in res}
    tonight_slots = [i for i, t in enumerate(times) if t >= datetime(2026, 12, 30, 23, 0, tzinfo=UTC)]
    tonight = {}
    for p in ("loop:altwk_fwd", "loop:gx_rec", "loop:carryx_fwd"):
        if p not in plan:
            continue
        nm = plan[p][0]
        tonight[p] = {"slots": [{"slot": rows[i]["slot"], "r": rows[i]["r"].get(p), "desk_state": feeds_by_slot[i].get(nm),
                                 "c": {f"P{P}": cache[(p, P)][i] for P in (1, 2, 3)}, "exempt_E1": i in ex[1], "exempt_E2": i in ex[2]} for i in tonight_slots],
                      "runs": [{"start": r["start"], "exit": r["exit"], "hits": r["hits"]} for r in runs_by_loop.get(nm, []) if r["start"] >= datetime(2026, 12, 30, 23, 0, tzinfo=UTC)]}
    # PIT sensitivity: runs counted only if started >= 10 min before as_of (selected config)
    pit = None
    if sel:
        P, m = sel["cfg"]["P"], sel["cfg"]["m"]
        diff = 0
        for p, (nm, key, cad) in plan.items():
            if not nm:
                continue
            runs = runs_by_loop.get(nm) or []
            starts = [r["start"] for r in runs]
            w = D.window_s(cad)
            for i, t in enumerate(times):
                a = cache[(p, P)][i] >= m
                b = D.consecutive(runs, starts, t - timedelta(minutes=10), key, P, w) >= m if runs else False
                diff += a != b
        pit = {"slots_where_log_flag_differs": diff}
    # DCHK19 AMBER 1 / RED 3 on xs_v3 (P1)
    c1 = cache[("snap:xs_v3", 1)]
    first = lambda th: next((rows[i]["slot"] for i, x in enumerate(c1) if x >= th and times[i] >= datetime(2026, 12, 20, tzinfo=UTC)), None)
    amber_red = {"amber_first_from_12_20": first(1), "red_first_from_12_20": first(3), "amber_slots": sum(x >= 1 for x in c1), "red_slots": sum(x >= 3 for x in c1)}
    gaps = []
    for i in range(1, len(times)):
        g = (times[i] - times[i - 1]).total_seconds() / 60
        if g > D.SLOT_GAP_MIN:
            lo_ = sum(1 for t in live_nn_starts if times[i - 1] < t < times[i])
            gaps.append({"after": rows[i - 1]["slot"], "next": rows[i]["slot"], "min": round(g, 1), "live_nn_inside": lo_, "asleep": not D.awake(g, lo_)})

    out = {"window": [start, end], "slots": len(rows), "first": rows[0]["slot"], "last": rows[-1]["slot"], "producers": prods, "observed_slots": obs_slots,
           "producer_weeks": pw, "catalog": catalog, "cadences": cads, "planted": planted, "grid": res, "selected": sel,
           "selected_detail": sel_detail, "v3_by_cfg": v3, "tonight": tonight, "pit_sensitivity": pit, "dchk19_amber_red_xs_v3": amber_red,
           "slot_gaps": gaps, "exempt_slots": {E: sorted(rows[i]["slot"] for i in v) for E, v in ex.items()}, "notrun_lines": notrun_lines,
           "unjudged_subproducers": [f"{a}:{b}" for a, b in sub]}
    C.save(out_name, out)
    C.log("done")
    return out


if __name__ == "__main__":
    main()
