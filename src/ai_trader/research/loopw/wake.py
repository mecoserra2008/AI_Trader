"""LOOPW event-log wake source (D-LOOPH-WAKE, registered 2475e96; frozen for AUD-LOOPH-EV-F).

Asleep / off intervals come from the Windows System event log, read only (dchk19.gap.win_events: one Get-WinEvent query
per provider for Power-Troubleshooter 1, Kernel-Power 41 / 42 / 107 / 506 / 507 and EventLog 6005 / 6006 / 6008), turned
into intervals by dchk19.gap.intervals (imported, not edited):
  Power-Troubleshooter 1        [sleep time, wake time] (event properties 0 and 1)
  Kernel-Power 506 -> next 507  modern standby
  EventLog 6006 -> next 6005    clean shutdown -> boot
  EventLog 6008 / Kernel-Power 41 -> boot, starting at the last desk slot before it
RULE (main): a slot gap > 45 min is asleep iff the union of those intervals covers >= 50 % of the gap or an EventLog 6005
(boot) falls strictly inside it. The detector exempts the first E slots after each asleep gap (looph.detector, unchanged).

Arms (no weight): 'any' (any overlap), 'union' (this rule or looph's live_nn rule), 'kp42' (Kernel-Power 42 -> next 107
pairs added), 'standby' (506 -> 507 spans only, no boot clause), 'kg1' (added after D-LOOPH-WAKE's registered outputs were
computed, as exploration: Kernel-General 1 clock jumps [old time, new time] longer than 5 min added; a resume from
hibernation logs one, and the 2026-12-31 .. 2027-01-01 hibernation left no other marker).

Snapshots: snapshot() saves the queried events to data/research/loopw/evlog/events_<UTC date>.json so that a later read can
use events the circular 20 MB System log has since dropped; events() merges the live query with every snapshot.
"""

from __future__ import annotations

import bisect
import json
from datetime import datetime, timezone

from ai_trader.research.dchk19 import gap as G
from ai_trader.research.looph import detector as LD

from . import common as C

UTC = timezone.utc
SHARE = 0.5
RULES = ("main", "any", "union", "kp42", "standby", "kg1")
KG1_MIN = 5.0
PS_KG1 = r"""
$s=(Get-Date '2026-11-01');
$o=@();
try { Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Kernel-General'; Id=1; StartTime=$s} -ErrorAction Stop |
  % { $o += [pscustomobject]@{k='kg1'; t=$_.TimeCreated.ToUniversalTime().ToString('o'); a=$_.Properties[1].Value.ToUniversalTime().ToString('o'); b=$_.Properties[0].Value.ToUniversalTime().ToString('o')} } } catch {}
$o | ConvertTo-Json -Compress
"""


def kg1_events() -> list[dict]:
    """Kernel-General 1 (system time changed) events, read only: a = old time, b = new time (UTC)."""
    import subprocess

    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_KG1], capture_output=True, timeout=180)
    txt = r.stdout.decode("utf-8", "replace").strip()
    if not txt:
        return []
    ev = json.loads(txt)
    return ev if isinstance(ev, list) else [ev]


def snapshot_files():
    d = C.OUT / "evlog"
    return sorted(d.glob("events_*.json")) if d.is_dir() else []


def events(live: bool = True, snapshots: bool = True) -> list[dict]:
    """Live System-log query (read only) merged with saved snapshots; de-duplicated on (kind, time)."""
    ev = (G.win_events() + kg1_events()) if live else []
    if snapshots:
        for f in snapshot_files():
            try:
                ev.extend(json.loads(f.read_text(encoding="utf-8")).get("events") or [])
            except (OSError, json.JSONDecodeError):
                continue
    seen, out = set(), []
    for e in ev:
        key = (e.get("k"), e.get("t"))
        if key in seen:
            continue
        seen.add(key)
        out.append({"k": e.get("k"), "t": e.get("t"), "a": e.get("a") or "", "b": e.get("b") or ""})
    out.sort(key=lambda e: e["t"] or "")
    return out


def snapshot(now: datetime | None = None) -> dict:
    """Save the live query's events (read only) to data/research/loopw/evlog/events_<UTC date>.json."""
    now = now or datetime.now(UTC)
    ev = events(live=True, snapshots=False)
    C.save(f"evlog/events_{now:%Y%m%d}.json", {"saved_at": now, "n": len(ev), "events": ev})
    return {"n": len(ev), "first": ev[0]["t"] if ev else None, "last": ev[-1]["t"] if ev else None}


def coverage(ev: list[dict]) -> dict:
    kinds: dict = {}
    for e in ev:
        kinds[e["k"]] = kinds.get(e["k"], 0) + 1
    return {"n": len(ev), "first": ev[0]["t"] if ev else None, "last": ev[-1]["t"] if ev else None, "by_kind": dict(sorted(kinds.items()))}


def intervals(ev: list[dict], slots: list[datetime], rule: str = "main") -> list[dict]:
    ivs = G.intervals(ev, slots)
    if rule == "standby":
        return [iv for iv in ivs if iv["kind"] == "standby"]
    if rule == "kg1":
        for e in ev:
            if e["k"] == "kg1" and e.get("a") and e.get("b"):
                a, b = C.utc(e["a"]), C.utc(e["b"])
                if a and b and (b - a).total_seconds() > KG1_MIN * 60:
                    ivs.append({"kind": "clock_jump", "a": a, "b": b, "src": "Kernel-General 1"})
        ivs.sort(key=lambda x: (x["a"], x["b"]))
    if rule == "kp42":
        evs = sorted(ev, key=lambda e: e["t"])
        for i, e in enumerate(evs):
            if e["k"] == "kp42":
                nx = next((x for x in evs[i + 1:] if x["k"] == "kp107"), None)
                if nx:
                    ivs.append({"kind": "sleep42", "a": C.utc(e["t"]), "b": C.utc(nx["t"]), "src": "Kernel-Power 42/107"})
        ivs.sort(key=lambda x: (x["a"], x["b"]))
    return ivs


def boots(ev: list[dict]) -> list[datetime]:
    return sorted(C.utc(e["t"]) for e in ev if e["k"] == "el6005")


def union(ivs: list[dict]) -> list[tuple[datetime, datetime]]:
    return G._union(ivs)


def share(a: datetime, b: datetime, un: list[tuple[datetime, datetime]]) -> float:
    tot = 0.0
    for lo, hi in un:
        x, y = max(a, lo), min(b, hi)
        if y > x:
            tot += (y - x).total_seconds()
    return tot / max(1.0, (b - a).total_seconds())


def kinds_in(a: datetime, b: datetime, ivs: list[dict]) -> list[str]:
    return sorted({iv["kind"] for iv in ivs if iv["b"] > a and iv["a"] < b})


def gap_asleep(a: datetime, b: datetime, un, bts: list[datetime], rule: str = "main", live_nn_inside: int | None = None) -> bool:
    """The registered reading of one slot gap [a, b] (gap > 45 min is checked by the caller)."""
    sh = share(a, b, un)
    boot = any(a < t < b for t in bts)
    if rule == "any":
        return sh > 0 or boot
    if rule == "standby":
        return sh >= SHARE
    ev_rule = sh >= SHARE or boot
    if rule == "union":
        gm = (b - a).total_seconds() / 60
        return ev_rule or (live_nn_inside is not None and not LD.awake(gm, live_nn_inside))
    return ev_rule


def make_exempt(ev: list[dict], rule: str = "main"):
    """A drop-in for looph.detector.exempt_indices(times, live_nn_starts, E) that reads the event log instead."""
    bts = [] if rule == "standby" else boots(ev)

    def exempt_indices(times: list[datetime], live_nn_starts: list[datetime], E: int) -> set[int]:
        out: set[int] = set()
        if E <= 0:
            return out
        ivs = intervals(ev, times, rule)
        un = union(ivs)
        for i in range(1, len(times)):
            g = (times[i] - times[i - 1]).total_seconds() / 60
            if g <= LD.SLOT_GAP_MIN:
                continue
            lo = bisect.bisect_right(live_nn_starts, times[i - 1])
            hi = bisect.bisect_left(live_nn_starts, times[i])
            if gap_asleep(times[i - 1], times[i], un, bts, rule, hi - lo):
                out.update(range(i, min(len(times), i + E)))
        return out

    return exempt_indices
