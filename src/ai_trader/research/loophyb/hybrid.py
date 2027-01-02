"""LOOPHYB hybrid loop-health clock (D-LOOPH-HYB, registered 1412c34; frozen for AUD-LOOPH-HYB-F).

LOOPAW's bearing 2, with the fast / slow cut fixed at registration (IDEATION-23 TW-1: the awake / wall split at 1 h):

  class     a producer is FAST at a slot iff its cadence there is <= FAST_MAX_S (3,600 s). The cadence is the divisor of
            looph's artefact ratio: xs v3 and geometry 3,600 s; feeds 1,800 s; tape the tape loop's cadence (600 s when
            unobserved); funding BTCUSDT's interval (8 h when missing); a loop the LARGEST cadence_s among the outputs whose
            age enters its ratio (age numeric >= 0, cadence set). The loop's own cadence_s field is not used (arm 'loopcad').
  FAST      artefact flag iff the awake ratio (loopaw.awake, rule main) > k, except at the first slot after an awake-clock
            asleep interval (check gap > 3,600 s) when the wall ratio is infinite (xinf); no other exemption.
  SLOW      artefact flag iff the wall ratio > k and the slot is not in the event-log exempt set (loopw.wake.make_exempt,
            rule 'kg1' = rule main plus Kernel-General 1 clock jumps > 5 min; E = 2 from FROZEN).
  log rule  unchanged (c >= m); truth runs, episodes, latency, false episodes on the WALL ratio exactly as looph.

Each observed ratio is an HR: the wall ratio as the float value, with .aw (awake ratio; = wall for slow producers), .fast,
.xinf and .cad. swapped() installs the hybrid in memory for one looph.replay.main call and restores everything after; looph's,
loopw's and loopaw's files are not edited.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections import Counter
from datetime import datetime, timezone

from ai_trader.research.looph import common as LC
from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR
from ai_trader.research.loopaw import awake as A

from . import common as C

UTC = timezone.utc
FAST_MAX_S = 3600.0
SNAP_CAD = {"xs_v3": 3600.0, "geometry": 3600.0, "feeds": 1800.0}
SLOW_RULE = "kg1"
CLASSIFY = ("output", "loopcad")


class HR(float):
    """A wall-clock ratio (the float value) carrying the hybrid's tags."""

    def __new__(cls, wall: float, aw: float, fast: bool, xinf: bool, cad):
        o = float.__new__(cls, wall)
        o.aw, o.fast, o.xinf, o.cad = aw, fast, xinf, cad
        return o


def tape_cadence(st: dict) -> float:
    return float((st["tape_loop"].get("cadence_s") or 600) if st["tape_loop"]["state"] != "unobserved" else 600)


def loop_output_cadences(lp: dict) -> list[float]:
    """Cadences of the outputs whose age enters looph's loop ratio (replay.loop_ratio's own filter)."""
    out = []
    for o in lp.get("outputs") or []:
        a, cad = o.get("age_s"), o.get("cadence_s")
        if isinstance(a, (int, float)) and a >= 0 and cad:
            out.append(float(cad))
    return out


class Hybrid:
    """The hybrid clock for one run: the awake clock (asleep intervals from desk check times), the classification rule and
    the first-slot exemption switch. stats counts producer-slots by (producer, class)."""

    def __init__(self, clk: A.Clock, classify: str = "output", xinf: bool = True):
        if classify not in CLASSIFY:
            raise ValueError(classify)
        self.clk, self.classify, self.use_xinf = clk, classify, xinf
        self.wakes = {b for _, b in clk.ivs}
        self.stats: Counter = Counter()
        self.mixed: Counter = Counter()
        self.untagged = 0

    def _tag(self, key: str, r, aw, cad, as_of) -> HR:
        fast = cad is not None and cad <= FAST_MAX_S
        aw = aw if fast else r
        xinf = bool(fast and self.use_xinf and math.isinf(r) and as_of in self.wakes)
        self.stats[(key, "fast" if fast else "slow")] += 1
        if xinf:
            self.stats[(key, "xinf")] += 1
        return HR(r, A.aw(aw), fast, xinf, cad)

    def snap_ratio(self, st: dict, name: str):
        r = A._ORIG_SNAP(st, name)
        if r is None:
            return None
        as_of = LC.utc(st["as_of"])
        cad = tape_cadence(st) if name == "tape" else SNAP_CAD.get(name)
        aw = A.snap_ratio(st, name, self.clk) if cad is not None and cad <= FAST_MAX_S else r
        return self._tag(f"snap:{name}", r, aw, cad, as_of)

    def funding_ratio(self, xs, as_of: datetime):
        r = A._ORIG_FUND(xs, as_of)
        if r is None:
            return None
        b = next((t for t in (xs or {}).get("tokens") or [] if t.get("symbol") == "BTCUSDT"), None)
        cad = float((b["funding"].get("interval_h") or 8.0) * 3600)
        aw = A.funding_ratio(xs, as_of, self.clk) if cad <= FAST_MAX_S else r
        return self._tag("snap:funding", r, aw, cad, as_of)

    def loop_ratio(self, lp: dict, as_of: datetime | None):
        r = A._ORIG_LOOP(lp)
        if r is None:
            return None
        cads = loop_output_cadences(lp)
        cad = max(cads) if cads else None
        key = f"loop:{lp.get('name')}"
        if cads and min(cads) <= FAST_MAX_S < max(cads):
            self.mixed[key] += 1
        if self.classify == "loopcad" and lp.get("cadence_s"):
            cad = float(lp["cadence_s"])
        if as_of is None:                   # no slot time (never in a replay): no awake age, read as slow
            cad = None
        fast = cad is not None and cad <= FAST_MAX_S
        aw = A.loop_ratio(lp, as_of, self.clk) if fast else r
        return self._tag(key, r, aw, cad, as_of)

    def flags(self, r: list, c: list[int], exempt: set[int], k: float, m: int) -> list[tuple[bool, bool]]:
        """looph.detector.flags with the hybrid artefact rule (see the module docstring)."""
        out = []
        for i, (ri, ci) in enumerate(zip(r, c, strict=True)):
            if ri is None:
                fa = False
            elif isinstance(ri, HR) and ri.fast:
                fa = ri.aw > k and not ri.xinf
            else:
                if not isinstance(ri, HR):
                    self.untagged += 1
                fa = ri > k and i not in exempt
            out.append((fa, ci >= m))
        return out

    def classes(self) -> dict:
        out: dict = {}
        for (p, cl), n in sorted(self.stats.items()):
            out.setdefault(p, {})[cl] = n
        return out


@contextlib.contextmanager
def swapped(save, hyb: Hybrid, exempt_fn):
    """In-memory swaps for one looph.replay.main call with cfgs [FROZEN]: the hybrid ratios and flags, the event-log exempt
    function for slow producers, save redirected, detector.select -> loopaw's select_first (reporting only)."""
    old = (LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select)
    cur: dict = {}
    LR.G = A._GProxy(old[0], cur)
    LR.snap_ratio = hyb.snap_ratio
    LR.funding_ratio = hyb.funding_ratio
    LR.loop_ratio = lambda lp: hyb.loop_ratio(lp, cur.get("as_of"))
    LD.exempt_indices = exempt_fn
    LD.flags = hyb.flags
    LC.save = save
    LD.select = A.select_first
    try:
        yield
    finally:
        LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select = old


# ---- events: loopw's live query and snapshots (read only) plus this programme's own snapshots ----

def _dedup(ev: list[dict]) -> list[dict]:
    seen, out = set(), []
    for e in ev:
        key = (e.get("k"), e.get("t"))
        if key in seen:
            continue
        seen.add(key)
        out.append({"k": e.get("k"), "t": e.get("t"), "a": e.get("a") or "", "b": e.get("b") or ""})
    out.sort(key=lambda e: e["t"] or "")
    return out


def own_snapshots() -> list[dict]:
    d = C.OUT / "evlog"
    ev: list[dict] = []
    for f in sorted(d.glob("events_*.json")) if d.is_dir() else []:
        try:
            ev.extend(json.loads(f.read_text(encoding="utf-8")).get("events") or [])
        except (OSError, json.JSONDecodeError):
            continue
    return ev


def events(live: bool = True, save_snapshot: bool = True, now: datetime | None = None) -> list[dict]:
    """One live System-log query (read only, through loopw.wake), saved to data/research/loophyb/evlog/events_<UTC date>.json
    when asked, merged with loopw's snapshots (read only) and this programme's snapshots; de-duplicated on (kind, time)."""
    from ai_trader.research.loopw import wake as W

    lv = W.events(live=True, snapshots=False) if live else []
    if live and save_snapshot:
        now = now or datetime.now(UTC)
        C.save(f"evlog/events_{now:%Y%m%d}.json", {"saved_at": now, "n": len(lv), "events": lv})
    return _dedup(lv + W.events(live=False, snapshots=True) + own_snapshots())


def coverage_ok(ev: list[dict], start: datetime) -> bool:
    """AUD-LOOPH-EV-F's clause: the merged events reach back to the window start and include Kernel-Power / Power-Troubleshooter events."""
    if not ev:
        return False
    first = C.utc(ev[0]["t"])
    return first is not None and first <= start and any(e["k"] in ("kp506", "kp507", "pt1") for e in ev)
