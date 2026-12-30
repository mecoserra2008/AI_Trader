"""RELFUT designs (frozen at the premise commit): (event, instrument) pairs.

A pair = (event, instrument): S = the event-day value (None when with_event is False: the premise never reads an event-day value),
b = the baseline-day values (nearest first), base = their dates. Event = an ET calendar date of a PIT release of the id's kinds
(CPI / NFP: both 08:30 ET; FOMC: the scheduled 14:00 ET statement). Baseline = the 8 previous same-weekday days within 16 weeks
that hold no calendar row of any kind (FOMCX's every_et) and are usable for the instrument (a valid day with a sigma, not an NYSE
early close); a pair needs >= 4. Pairs are grouped by event (one cluster per date across instruments) and by calendar month for
the month-block bootstrap.
"""

from __future__ import annotations

from . import common as C
from . import data as DA


def pairs(insts, kinds, eras: dict, value: str = "z2", with_event: bool = True, tables: dict | None = None,
          drop: dict[str, set] | None = None, events: list[str] | None = None, cal=None, extra_era: dict | None = None) -> dict:
    """Pairs of the instruments on the events of the kinds; seg = common.era_of(event, eras) (or extra_era bounds, e.g. the
    later read). drop[inst] = dates removed as event and baseline days (roll arm). events overrides the event list (arms)."""
    by_kind, every = cal if cal is not None else C.calendar()
    evs = events if events is not None else C.events_of(kinds, by_kind)
    early = DA._early()
    out, missing = [], []
    for inst in insts:
        tab = tables[inst] if tables and inst in tables else DA.table(inst)
        vals = DA.values(tab, value)
        if drop and inst in drop:
            vals = {k: v for k, v in vals.items() if k not in drop[inst]}

        def usable(x: str, vv=vals) -> bool:
            return x in vv and x not in early

        for D in evs:
            if extra_era is not None:
                seg = next((s for s, (a, b) in extra_era.items() if a <= D < b), None)
            else:
                seg = C.era_of(D, eras)
            if seg is None:
                continue
            if D not in vals:
                missing.append({"event": D, "inst": inst, "seg": seg, "why": "event day not valid"})
                continue
            base = C.prev_same_weekday(D, usable, every, C.N_BASE, C.MAX_BACK_WEEKS)
            if len(base) < C.MIN_BASE:
                missing.append({"event": D, "inst": inst, "seg": seg, "why": f"{len(base)} baseline days"})
                continue
            out.append({"event": D, "seg": seg, "inst": inst, "S": vals[D] if with_event else None,
                        "b": [vals[x] for x in base], "base": base})
    return {"pairs": out, "missing": missing}


def by_seg(pp: list[dict], seg: str) -> list[dict]:
    return [p for p in pp if p["seg"] == seg]


def counts(pp: list[dict]) -> dict:
    out: dict = {}
    for p in pp:
        o = out.setdefault(p["seg"], {"events": set(), "pairs": 0, "n_base": [], "months": set()})
        o["events"].add(p["event"])
        o["months"].add(C.month_of(p["event"]))
        o["pairs"] += 1
        o["n_base"].append(len(p["b"]))
    return {k: {"events": len(v["events"]), "months": len(v["months"]), "pairs": v["pairs"],
                "n_base_mean": sum(v["n_base"]) / len(v["n_base"]), "n_base_min": min(v["n_base"])} for k, v in sorted(out.items())}
