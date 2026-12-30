"""D-XSV3-GAP (DCHK19 exact check, descriptive): how often desk producers were stale, and when.

Per slot research/desk/<date>/<hhmm>/ (read one slot at a time, read only), the line age at the slot's as_of for six
producers, with the registered rules (a line older than 2x its cadence is stale; a producer absent from the slot's files is
unobserved):
  xs_v3     xs.json v3.line_as_of; cadence 60 min; stale if > 120 min or the v3 block is null (no line in the reader's window);
            a slot whose xs.json has no 'v3' key (schema before v3) is unobserved
  xs_v4     feeds.json loop 'xs_v4' output age_s vs its cadence_s
  tape      tape.json BTCUSDT flow.last_candle vs as_of; cadence = feeds loop 'tape' output cadence_s (600 s default)
  feeds     feeds.json present and as_of within 60 min of the slot
  funding   xs.json BTCUSDT funding.last_ts older than 2 x interval_h
  geometry  geometry.json btc_field.line_as_of; cadence 60 min
Runs of consecutive stale slots; overlap with sleeps / outages (Windows System log, one read-only Get-WinEvent query) and slot
gaps > 45 min; the xs v3 producer's own journal (data/journal/live_xs_v3) and live_nn logs, stat and text only.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk19.gap
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from . import common as C

DESK = C.ROOT / "research" / "desk"
PRODUCERS = ("xs_v3", "xs_v4", "tape", "feeds", "funding", "geometry")
SLOT_GAP_MIN = 45
UTC = timezone.utc


def _j(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def slot_dirs() -> list:
    out = []
    for d in sorted(DESK.iterdir()):
        if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name):
            for s in sorted(d.iterdir()):
                if s.is_dir() and re.fullmatch(r"\d{4}", s.name) and (s / "index.json").is_file():
                    out.append(s)
    return out


def _age_min(as_of: datetime, ts) -> float | None:
    t = C.utc(ts)
    return None if t is None else (as_of - t).total_seconds() / 60


def _loop(feeds: dict | None, name: str) -> dict | None:
    if not feeds:
        return None
    for lp in feeds.get("loops") or []:
        if lp.get("name") == name:
            return lp
    return None


def slot_status(s) -> dict:
    """Per-producer (state, age_min) for one slot; state in {fresh, stale, unobserved}."""
    idx = _j(s / "index.json") or {}
    as_of = C.utc(idx.get("as_of")) or datetime.strptime(f"{s.parent.name} {s.name}", "%Y-%m-%d %H%M").replace(tzinfo=UTC)
    xs, feeds, tape, geo = (_j(s / f"{n}.json") if (s / f"{n}.json").is_file() else None for n in ("xs", "feeds", "tape", "geometry"))
    r: dict = {"slot": f"{s.parent.name}/{s.name}", "as_of": as_of.isoformat(), "errors": len(idx.get("errors") or [])}

    def put(k, state, age=None, **extra):
        r[k] = {"state": state, "age_min": None if age is None else round(age, 1), **extra}

    # xs v3
    if xs is None or "v3" not in xs:
        put("xs_v3", "unobserved")
    elif not xs.get("v3"):
        put("xs_v3", "stale", None, why="no line in the reader's window")
    else:
        a = _age_min(as_of, xs["v3"].get("line_as_of"))
        put("xs_v3", "stale" if a is None or a > 120 else "fresh", a)
    # xs v4 and tape loop outputs (feeds)
    for k, name, dflt in (("xs_v4", "xs_v4", 3600), ("tape_loop", "tape", 600)):
        lp = _loop(feeds, name)
        outs = (lp or {}).get("outputs") or []
        if not outs:
            put(k, "unobserved")
            continue
        o = outs[0]
        cad = o.get("cadence_s") or lp.get("cadence_s") or dflt
        a = o.get("age_s")
        put(k, "unobserved" if a is None else ("stale" if a > 2 * cad else "fresh"), None if a is None else a / 60, cadence_s=cad,
            loop_state=lp.get("state"))
    # tape (lake flow tape in the snapshot)
    tcad = (r["tape_loop"].get("cadence_s") or 600) if r["tape_loop"]["state"] != "unobserved" else 600
    toks = (tape or {}).get("tokens") or []
    btc = next((t for t in toks if t.get("symbol") == "BTCUSDT"), None)
    if tape is None or btc is None:
        put("tape", "unobserved")
    else:
        fl = btc.get("flow") or {}
        a = _age_min(as_of, fl.get("last_candle"))
        ok = fl.get("status") == "ok" and a is not None and a * 60 <= 2 * tcad
        n_st = 0
        for t in toks:
            f2 = t.get("flow") or {}
            a2 = _age_min(as_of, f2.get("last_candle"))
            n_st += not (f2.get("status") == "ok" and a2 is not None and a2 * 60 <= 2 * tcad)
        put("tape", "fresh" if ok else "stale", a, tokens=len(toks), tokens_stale=n_st)
    # feeds
    if feeds is None:
        put("feeds", "unobserved")
    else:
        a = _age_min(as_of, feeds.get("as_of"))
        lps = feeds.get("loops") or []
        put("feeds", "fresh" if a is not None and abs(a) <= 60 else "stale", a, loops=len(lps),
            red=sorted(lp.get("name") for lp in lps if lp.get("state") == "RED"),
            amber=sorted(lp.get("name") for lp in lps if lp.get("state") == "AMBER"))
    # funding
    xt = (xs or {}).get("tokens") or []
    b = next((t for t in xt if t.get("symbol") == "BTCUSDT"), None)
    if xs is None or b is None or not isinstance(b.get("funding"), dict):
        put("funding", "unobserved")
    else:
        def fstale(fd):
            a_ = _age_min(as_of, fd.get("last_ts"))
            ih = fd.get("interval_h") or 8.0
            return a_, (a_ is None or a_ > 2 * ih * 60)
        a, st = fstale(b["funding"])
        n_st = sum(fstale(t["funding"])[1] for t in xt if isinstance(t.get("funding"), dict))
        put("funding", "stale" if st else "fresh", a, tokens=len(xt), tokens_stale=n_st)
    # geometry
    bf = (geo or {}).get("btc_field") if geo is not None else None
    if geo is None or "btc_field" not in geo:
        put("geometry", "unobserved")
    elif not bf or not bf.get("line_as_of"):
        put("geometry", "stale", None, why="no line")
    else:
        a = _age_min(as_of, bf.get("line_as_of"))
        put("geometry", "stale" if a is None or a > 120 else "fresh", a)
    return r


# ------------------------------------------------------------------------------------------ sleeps and outages
PS = r"""
$s=(Get-Date '2026-11-01');
$o=@();
try { Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Power-Troubleshooter'; Id=1; StartTime=$s} -ErrorAction Stop |
  % { $o += [pscustomobject]@{k='pt1'; t=$_.TimeCreated.ToUniversalTime().ToString('o'); a=$_.Properties[0].Value.ToUniversalTime().ToString('o'); b=$_.Properties[1].Value.ToUniversalTime().ToString('o')} } } catch {}
try { Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Kernel-Power'; Id=41,42,107,506,507; StartTime=$s} -ErrorAction Stop |
  % { $o += [pscustomobject]@{k=('kp'+$_.Id); t=$_.TimeCreated.ToUniversalTime().ToString('o'); a=''; b=''} } } catch {}
try { Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='EventLog'; Id=6005,6006,6008; StartTime=$s} -ErrorAction Stop |
  % { $o += [pscustomobject]@{k=('el'+$_.Id); t=$_.TimeCreated.ToUniversalTime().ToString('o'); a=''; b=''} } } catch {}
$o | ConvertTo-Json -Compress
"""


def win_events() -> list[dict]:
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", PS], capture_output=True, timeout=180)
    txt = r.stdout.decode("utf-8", "replace").strip()
    if not txt:
        return []
    ev = json.loads(txt)
    return ev if isinstance(ev, list) else [ev]


def intervals(ev: list[dict], slots: list[datetime]) -> list[dict]:
    """Sleep / outage intervals [a, b] (UTC): Power-Troubleshooter 1 (sleep -> wake), Kernel-Power 506 -> next 507 (modern
    standby), EventLog 6006 -> next 6005 (clean shutdown -> boot), 6008 / Kernel-Power 41 -> boot (start = the last desk slot
    before the boot: an approximation)."""
    out = []
    ts = lambda s: C.utc(s)
    ev = sorted(ev, key=lambda e: e["t"])
    for e in ev:
        if e["k"] == "pt1" and e.get("a") and e.get("b"):
            out.append({"kind": "sleep", "a": ts(e["a"]), "b": ts(e["b"]), "src": "Power-Troubleshooter 1"})
    for i, e in enumerate(ev):
        if e["k"] == "kp506":
            nx = next((x for x in ev[i + 1:] if x["k"] == "kp507"), None)
            if nx:
                out.append({"kind": "standby", "a": ts(e["t"]), "b": ts(nx["t"]), "src": "Kernel-Power 506/507"})
        if e["k"] == "el6006":
            nx = next((x for x in ev[i + 1:] if x["k"] == "el6005"), None)
            if nx:
                out.append({"kind": "shutdown", "a": ts(e["t"]), "b": ts(nx["t"]), "src": "EventLog 6006/6005"})
        if e["k"] in ("el6008", "kp41"):
            boot = ts(e["t"])
            prev = [s for s in slots if s < boot]
            if prev:
                out.append({"kind": "unexpected_shutdown", "a": max(prev), "b": boot, "src": f"{e['k']} (start = last slot before boot)"})
    # de-duplicate nested intervals
    out.sort(key=lambda x: (x["a"], x["b"]))
    return out


def _overlap(a, b, ivs) -> float:
    tot = 0.0
    for iv in _union(ivs):
        lo, hi = max(a, iv[0]), min(b, iv[1])
        if hi > lo:
            tot += (hi - lo).total_seconds()
    return tot


def _union(ivs):
    xs = sorted((iv["a"], iv["b"]) for iv in ivs if iv["b"] > iv["a"])
    out = []
    for a, b in xs:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def runs(rows: list[dict], prod: str) -> list[dict]:
    """Consecutive stale slots (over present slots, ordered by time; unobserved slots end a run)."""
    out, cur = [], None
    for r in rows:
        st = r[prod]["state"]
        if st == "stale":
            if cur is None:
                cur = {"first": r["as_of"], "last": r["as_of"], "slots": 0}
            cur["last"], cur["slots"] = r["as_of"], cur["slots"] + 1
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    for c in out:
        c["hours"] = round((C.utc(c["last"]) - C.utc(c["first"])).total_seconds() / 3600 + 0.5, 2)
    return out


def v3_producer_evidence(days=("2026-12-19", "2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26")) -> dict:
    """data/journal/live_xs_v3/<day>.jsonl: exists, mtime, number of xs3 ids, first / last id; logs/live_nn_<day>.log: size,
    mtime, run markers, exit codes and v3 mentions (text only, read only)."""
    jd = C.ROOT / "data" / "journal" / "live_xs_v3"
    ld = C.ROOT / "logs"
    out = {}
    for d in days:
        e: dict = {}
        p = jd / f"{d}.jsonl"
        if p.is_file():
            ids = []
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    m = re.match(r'\{"id": "(xs3-[0-9T]+)"', ln)
                    if m:
                        ids.append(m.group(1))
            e["journal"] = {"exists": True, "mtime": datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(), "xs3_ids": len(set(ids)),
                            "first": min(ids) if ids else None, "last": max(ids) if ids else None}
        else:
            e["journal"] = {"exists": False}
        lg = ld / f"live_nn_{d.replace('-', '')}.log"
        if lg.is_file():
            txt = lg.read_text(encoding="utf-8", errors="replace")
            exits = re.findall(r"### exit (\d+)", txt)
            v3l = [ln.strip()[:160] for ln in txt.splitlines() if ln.startswith("## Cross-section v3")]   # no paths kept
            e["live_nn_log"] = {"exists": True, "mtime": datetime.fromtimestamp(lg.stat().st_mtime, UTC).isoformat(), "bytes": lg.stat().st_size,
                                "runs": txt.count("### 20"), "exits": dict(sorted({x: exits.count(x) for x in set(exits)}.items())),
                                "v3_lines": len(v3l), "v3_not_run": sum("not run" in x for x in v3l), "v3_first": v3l[:2], "v3_last": v3l[-2:],
                                "v3_not_run_reasons": sorted({x.split("not run", 1)[1].strip(" ()")[:120] for x in v3l if "not run" in x})}
        else:
            e["live_nn_log"] = {"exists": False}
        out[d] = e
    return out


def live_nn_markers() -> list[datetime]:
    """Run-start markers '### <ISO>' of every logs/live_nn_<date>.log (the hourly nn / v3 producer): evidence that the machine
    was awake (text only, read only)."""
    out = []
    for lg in sorted((C.ROOT / "logs").glob("live_nn_2026*.log")):
        with open(lg, encoding="utf-8", errors="replace") as f:
            for ln in f:
                m = re.match(r"### (20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ)", ln)
                if m:
                    out.append(C.utc(m.group(1)))
    return sorted(out)


def main() -> dict:
    dirs = slot_dirs()
    rows = []
    for s in dirs:                      # one slot at a time
        rows.append(slot_status(s))
    rows.sort(key=lambda r: r["as_of"])
    times = [C.utc(r["as_of"]) for r in rows]
    C.log("slots", len(rows), rows[0]["slot"], rows[-1]["slot"])

    # per producer and day
    per_day: dict = defaultdict(lambda: {"slots": 0})
    for r in rows:
        d = r["as_of"][:10]
        pd = per_day[d]
        pd["slots"] += 1
        for k in (*PRODUCERS, "tape_loop"):
            pd.setdefault(k, {"fresh": 0, "stale": 0, "unobserved": 0})[r[k]["state"]] += 1
        pd["loops_red_slots"] = pd.get("loops_red_slots", 0) + bool(r["feeds"].get("red"))
        pd["loops_amber_slots"] = pd.get("loops_amber_slots", 0) + bool(r["feeds"].get("amber"))
    totals = {k: {"fresh": sum(v[k]["fresh"] for v in per_day.values()), "stale": sum(v[k]["stale"] for v in per_day.values()),
                  "unobserved": sum(v[k]["unobserved"] for v in per_day.values())} for k in (*PRODUCERS, "tape_loop")}

    # slot gaps
    gaps = []
    for a, b in zip(times, times[1:], strict=False):
        if (b - a).total_seconds() / 60 > SLOT_GAP_MIN:
            gaps.append({"a": a, "b": b, "min": round((b - a).total_seconds() / 60, 1)})
    try:
        ev = win_events()
        ev_err = None
    except Exception as e:  # noqa: BLE001
        ev, ev_err = [], f"{type(e).__name__}: {e}"
    ivs = intervals(ev, times)
    ev_first = min((e["t"] for e in ev), default=None)
    sleep_union = _union(ivs)

    # gaps explained by sleeps / outages
    mk = live_nn_markers()
    for g in gaps:
        g["asleep_share"] = round(_overlap(g["a"], g["b"], ivs) / max(1.0, (g["b"] - g["a"]).total_seconds()), 3)
        g["live_nn_runs_inside"] = sum(1 for t in mk if g["a"] < t < g["b"])
        g["boots_inside"] = sum(1 for e in ev if e["k"] == "el6005" and g["a"] < C.utc(e["t"]) < g["b"])
        g["reading"] = ("asleep / off (event log)" if g["asleep_share"] >= 0.5 else
                        "Windows restart inside (EventLog 6006 / 6005); loops down until restarted" if g["boots_inside"] else
                        "awake, desk loop not run (hourly producer ran)" if g["live_nn_runs_inside"] >= max(1, int(g["min"] / 60) - 2) else "unexplained")

    # runs and their overlap
    R = {}
    for k in (*PRODUCERS, "tape_loop"):
        rr = runs(rows, k)
        for c in rr:
            a, b = C.utc(c["first"]), C.utc(c["last"]) + timedelta(minutes=30)
            c["asleep_share"] = round(_overlap(a, b, ivs) / max(1.0, (b - a).total_seconds()), 3)
            c["sleeps_inside"] = sum(1 for x in sleep_union if x[0] >= a and x[1] <= b)
            c["after_wake_60m"] = any(a - timedelta(minutes=60) <= x[1] <= a + timedelta(minutes=30) for x in sleep_union)
            c["slot_gaps_inside"] = sum(1 for g in gaps if g["a"] >= a - timedelta(minutes=31) and g["b"] <= b + timedelta(minutes=31))
        R[k] = rr

    # days: hours asleep (event log), expected 48 slots
    days = sorted(per_day)
    for d in days:
        a = datetime.fromisoformat(d).replace(tzinfo=UTC)
        per_day[d]["asleep_h"] = round(_overlap(a, a + timedelta(days=1), ivs) / 3600, 2) if ev else None
        per_day[d]["missing_slots"] = 48 - per_day[d]["slots"]

    out = {"slots": len(rows), "first": rows[0]["slot"], "last": rows[-1]["slot"], "days": len(days), "per_day": dict(per_day),
           "totals": totals, "runs": R, "slot_gaps": gaps, "sleep_intervals": ivs, "events": {"n": len(ev), "first": ev_first, "error": ev_err,
           "kinds": {k: sum(1 for e in ev if e["k"] == k) for k in sorted({e["k"] for e in ev})}},
           "v3_producer": v3_producer_evidence(),
           "rules": {"xs_v3": "v3.line_as_of > 120 min or v3 null", "xs_v4": "feeds loop xs_v4 output age_s > 2 x cadence_s",
                     "tape": "BTCUSDT flow.last_candle lag > 2 x tape loop cadence_s (600 s) or status != ok",
                     "feeds": "feeds.json as_of more than 60 min from the slot", "funding": "BTCUSDT funding.last_ts older than 2 x interval_h",
                     "geometry": "btc_field.line_as_of > 120 min or missing", "tape_loop": "feeds loop tape output age_s > 2 x cadence_s (supplement)"}}
    C.save("d_xsv3_gap.json", out)
    C.save("d_xsv3_gap_slots.json", rows)
    C.log("done", {k: v["stale"] for k, v in totals.items()})
    return out


if __name__ == "__main__":
    main()
