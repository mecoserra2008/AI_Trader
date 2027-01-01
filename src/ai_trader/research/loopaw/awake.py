"""LOOPAW awake clock (D-LOOPH-AWAKE, registered b296e0d; frozen for AUD-LOOPH-AWAKE-F).

The checker's own clock: check times are the as_of of every desk slot (research/desk/<date>/<hhmm>/index.json, read through
dchk19.gap.slot_status). Each interval (t_i-1, t_i] between consecutive check times longer than GAP_FACTOR x CHECK_CADENCE_S
(2 x 1,800 s) is ASLEEP in full (rule 'main'); no event log, no live_nn marker, no sleep kind.

An artefact with wall-clock age A at check time T has awake age A - S, S = asleep seconds inside [T - A, T]. looph's ratios
r = A / cadence become r_aw = max(0, r - S / cadence) (xs v3 and geometry 3,600 s; feeds 1,800 s when its age is >= 0;
tape the tape loop's cadence; funding its interval; each loop output its own cadence, the loop's ratio the max over
outputs). Infinite and unobserved ratios are unchanged. The wall ratio is kept as the float value (truth runs, fresh-slot
counts and observation use it exactly as looph); the awake ratio rides along as `.aw` and only detector.flags reads it.

swapped() installs, in memory and only for the duration of a looph.replay.main call: no wake exemptions
(detector.exempt_indices -> empty), the awake ratios (replay.snap_ratio / funding_ratio / loop_ratio wrapped; replay.G
proxied so that loop ratios know the slot's as_of) and detector.flags reading `.aw`. looph's files are not edited.

Arms (no weight): 'excess' (only the part of an asleep gap beyond one cadence is asleep), 'thr3' (gaps > 3 x cadence);
'wall' = Clock([]) (no exemptions, wall ages).
"""

from __future__ import annotations

import bisect
import contextlib
import math
from datetime import datetime, timedelta

from ai_trader.research.looph import common as LC
from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR

CHECK_CADENCE_S = 1800.0
GAP_FACTOR = 2.0
RULES = ("main", "excess", "thr3")

_ORIG_SNAP = LR.snap_ratio
_ORIG_FUND = LR.funding_ratio
_ORIG_LOOP = LR.loop_ratio


def asleep_intervals(times: list[datetime], rule: str = "main") -> list[tuple[datetime, datetime]]:
    """Asleep intervals from consecutive check times (sorted, de-duplicated)."""
    ts = sorted(set(times))
    fac = 3.0 if rule == "thr3" else GAP_FACTOR
    out = []
    for a, b in zip(ts, ts[1:]):
        if (b - a).total_seconds() > fac * CHECK_CADENCE_S:
            out.append((a + timedelta(seconds=CHECK_CADENCE_S) if rule == "excess" else a, b))
    return out


class Clock:
    """Asleep intervals (disjoint, sorted) and the asleep time inside any [a, b]."""

    def __init__(self, ivs: list[tuple[datetime, datetime]]):
        self.ivs = sorted(ivs)
        self.ends = [b for _, b in self.ivs]

    def asleep_s(self, a: datetime, b: datetime) -> float:
        if b <= a or not self.ivs:
            return 0.0
        tot = 0.0
        j = bisect.bisect_right(self.ends, a)
        while j < len(self.ivs) and self.ivs[j][0] < b:
            lo, hi = self.ivs[j]
            x, y = max(a, lo), min(b, hi)
            if y > x:
                tot += (y - x).total_seconds()
            j += 1
        return tot

    def ratio(self, r, cad_s: float, as_of: datetime):
        """Wall ratio r (age / cad_s at as_of) -> AR(r, awake ratio), or r itself when nothing is asleep / r is None or inf."""
        if r is None or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0 or not cad_s:
            return r
        s = self.asleep_s(as_of - timedelta(seconds=r * cad_s), as_of)
        return r if s <= 0 else AR(r, max(0.0, r - s / cad_s))


class AR(float):
    """A wall-clock ratio (the float value) carrying the awake ratio as .aw."""

    def __new__(cls, wall: float, aw: float):
        o = float.__new__(cls, wall)
        o.aw = aw
        return o


def aw(r):
    return getattr(r, "aw", r)


def snap_ratio(st: dict, name: str, clk: Clock):
    r = _ORIG_SNAP(st, name)
    if r is None:
        return r
    as_of = LC.utc(st["as_of"])
    if name in ("xs_v3", "geometry"):
        return clk.ratio(r, 3600.0, as_of)
    if name == "feeds":
        a = st[name].get("age_min")
        return r if a is None or a < 0 else clk.ratio(r, 1800.0, as_of)
    if name == "tape":
        cad = (st["tape_loop"].get("cadence_s") or 600) if st["tape_loop"]["state"] != "unobserved" else 600
        return clk.ratio(r, float(cad), as_of)
    return r


def funding_ratio(xs, as_of: datetime, clk: Clock):
    r = _ORIG_FUND(xs, as_of)
    if r is None:
        return r
    b = next((t for t in (xs or {}).get("tokens") or [] if t.get("symbol") == "BTCUSDT"), None)
    return clk.ratio(r, (b["funding"].get("interval_h") or 8.0) * 3600, as_of)


def loop_ratio(lp: dict, as_of: datetime | None, clk: Clock):
    r = _ORIG_LOOP(lp)
    if r is None or as_of is None:
        return r
    rs = []
    for o in lp.get("outputs") or []:
        a, cad = o.get("age_s"), o.get("cadence_s")
        if isinstance(a, (int, float)) and a >= 0 and cad:
            rs.append(aw(clk.ratio(a / cad, float(cad), as_of)))
    a_max = max(rs) if rs else r
    return r if a_max == r else AR(r, a_max)


def no_exempt(times, live_nn_starts, E) -> set[int]:
    """No wake exemptions."""
    return set()


def flags_awake(r: list, c: list[int], exempt: set[int], k: float, m: int) -> list[tuple[bool, bool]]:
    """looph.detector.flags with the artefact rule on the awake ratio (.aw when present)."""
    out = []
    for i, (ri, ci) in enumerate(zip(r, c, strict=True)):
        a = aw(ri)
        fa = a is not None and a > k and i not in exempt
        out.append((fa, ci >= m))
    return out


class _GProxy:
    """looph.replay.G (dchk19.gap) with slot_status noting the current slot's as_of for the loop ratios."""

    def __init__(self, g, cur: dict):
        self._g, self._cur = g, cur

    def __getattr__(self, n):
        return getattr(self._g, n)

    def slot_status(self, s):
        st = self._g.slot_status(s)
        self._cur["as_of"] = LC.utc(st["as_of"])
        return st


def select_first(rows: list[dict]) -> dict | None:
    """For single-configuration runs: the row itself, admissible or not (so that its false episodes are always listed)."""
    return rows[0] if rows else None


@contextlib.contextmanager
def swapped(save, clk: Clock | None = None, exempt_fn=None):
    """In-memory swaps for one looph.replay.main call with cfgs [FROZEN]: save and detector.select (select_first) always,
    exempt_fn when given and, with a clock, the awake ratios, detector.flags on .aw and no exemptions (unless exempt_fn)."""
    old = (LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select)
    LC.save = save
    LD.select = select_first
    if exempt_fn is not None:
        LD.exempt_indices = exempt_fn
    if clk is not None:
        cur: dict = {}
        LR.G = _GProxy(old[0], cur)
        LR.snap_ratio = lambda st, name: snap_ratio(st, name, clk)
        LR.funding_ratio = lambda xs, as_of: funding_ratio(xs, as_of, clk)
        LR.loop_ratio = lambda lp: loop_ratio(lp, cur.get("as_of"), clk)
        LD.flags = flags_awake
        if exempt_fn is None:
            LD.exempt_indices = no_exempt
    try:
        yield
    finally:
        LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select = old
