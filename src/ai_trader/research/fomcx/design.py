"""FOMCX designs (frozen at the premise commit): event / baseline pairs for the three measured ids.

A pair = (event, instrument): S = the event-day value (None when with_event is False: the premise never reads an event-day value),
b = the baseline-day values (nearest first), base = their dates. Pairs are grouped by event for the release-cluster bootstrap.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C
from . import data as DA


def _fut_value(x: tuple[float, ...], value: str) -> float | None:
    """Day value from (r14, r15, scale): 'both' (registered) = (r14^2 + r15^2) / scale^2; 'h15' / 'h14' one bar / scale^2;
    'raw' = r14^2 + r15^2 (the ideation's literal, an arm). None when the scale is missing."""
    if value == "raw":
        return x[0] ** 2 + x[1] ** 2
    sc = x[2] if len(x) > 2 else float("nan")
    if not (np.isfinite(sc) and sc > 0):
        return None
    if value == "both":
        return (x[0] ** 2 + x[1] ** 2) / sc ** 2
    if value == "h15":
        return x[1] ** 2 / sc ** 2
    if value == "h14":
        return x[0] ** 2 / sc ** 2
    raise ValueError(value)


def es_pairs(variant: str = "primary", names=C.FUT, value: str = "both", with_event: bool = True, days_cache: dict | None = None,
             seg_bounds: dict | None = None) -> dict:
    """REP-D2FOMC-ES pairs: per scheduled FOMC ET date in a segment, per instrument with a usable event day and >= MIN_BASE of the
    8 previous same-weekday usable days holding no calendar event (any kind). The ETF 1h arm (names IVV / QQQ) uses raw values."""
    fomc, every_et, _, _ = C.calendar()
    segs = seg_bounds or C.ES_SEG
    pairs, missing = [], []
    for name in names:
        days = days_cache[(name, variant)] if days_cache and (name, variant) in days_cache else (
            DA.fut_days(name, variant) if name in C.FUT else DA.etf1h_days(name))
        if name in C.FUT:
            def f(x, v=value):
                return _fut_value(x, v)
        else:
            def f(x):
                return float(np.sum(np.square(x)))
        vals = {k: f(x) for k, x in days.items()}
        ok = {k for k, v in vals.items() if v is not None}
        for D, _ms in fomc:
            seg = next((s for s, (a, b) in segs.items() if a <= D < b), None)
            if seg is None:
                continue
            if D not in ok:
                missing.append({"event": D, "inst": name, "why": "event day not usable" if D not in days else "no trailing scale"})
                continue
            base = C.prev_same_weekday(D, lambda x, oo=ok: x in oo, every_et, C.N_BASE, C.MAX_BACK_WEEKS)
            if len(base) < C.MIN_BASE:
                missing.append({"event": D, "inst": name, "why": f"{len(base)} baseline days"})
                continue
            pairs.append({"event": D, "seg": seg, "inst": name, "S": vals[D] if with_event else None,
                          "b": [vals[x] for x in base], "base": base})
    return {"pairs": pairs, "missing": missing}


def etf_pairs(syms=C.ETFS, value: str = "oc", with_event: bool = True, rows_cache: dict | None = None) -> dict:
    """MEC-FOMCDAY-ETF pairs: per scheduled FOMC ET date (2017-02 ..), per ETF with a used row on the event day and >= 2 of the
    same weekday's previous 4 event-free, non-early NYSE days within 10 weeks. value: oc (registered), c2c, next (the day after:
    oc of the next used row, which must be the next NYSE day)."""
    from ai_trader.research.tflong import common as LC

    fomc, every_et, _, _ = C.calendar()
    fomc_dates = {d for d, _ in fomc}
    pairs, missing = [], []
    for s in syms:
        u = rows_cache[s] if rows_cache and s in rows_cache else DA.etf_rows(s)
        rec = {r["ds"]: r for r in u.iter_rows(named=True)}

        def val(r: dict) -> float | None:
            def z2(v, sc):
                if v is None or sc is None or not np.isfinite(v) or not np.isfinite(sc) or sc <= 0:
                    return None
                return (v / sc) ** 2
            if value == "oc":
                return z2(r["oc"], r["sc_oc"])
            if value == "oc_raw":
                return r["oc"] ** 2
            if value == "c2c":
                return z2(r["c2c"], r["sc_c2c"])
            if value == "next":
                nx = r["ds_next"]
                if nx is None or LC.nyse_days(r["ds"], nx) != [r["ds"]]:     # the next used row must be the next NYSE day
                    return None
                return z2(r["oc_next"], r["sc_next"])
            raise ValueError(value)

        def usable(x: str, rec=rec) -> bool:
            r = rec.get(x)
            return r is not None and not r["early"] and val(r) is not None

        for D, _ms in fomc:
            era = C.era_etf(D)
            if era is None:
                continue
            if D not in rec or val(rec[D]) is None:
                missing.append({"event": D, "inst": s, "why": "no used row"})
                continue
            base = C.prev_same_weekday(D, usable, every_et | fomc_dates, C.ETF_NBASE, C.ETF_MAX_BACK)
            if len(base) < C.ETF_MIN_BASE:
                missing.append({"event": D, "inst": s, "why": f"{len(base)} baseline days"})
                continue
            pairs.append({"event": D, "seg": era, "inst": s, "S": val(rec[D]) if with_event else None,
                          "b": [val(rec[x]) for x in base], "base": base})
    return {"pairs": pairs, "missing": missing}


def iev_events(coin: str, with_event: bool = True, rows: dict | None = None) -> dict:
    """REP-IEV-CPI events on one coin: CPI release dates (UTC) holding an O6F ok row, with >= 2 O6F-matched days (same weekday at
    weeks -4..-1, +1..+4, no FOMC statement within 3 days, no calendar event of any kind on the day, an ok row with finite rv1).
    lev = ln w1(D) - mean ln w1(matched) (registered, PS-1(d) amendment: zero-mean when the event day is exchangeable with its
    matched days); iev = w1(D) / mean w1(matched) - 1 (O6F's IEV / w_bar; an arm: biased upward under that null, Jensen)."""
    _, _, every_fomc, cpi = C.calendar()
    ev = pl.read_parquet(C.EVENTS)
    every_utc = {t.date() for t in ev["scheduled_ts"].dt.convert_time_zone("UTC").to_list()}
    rec = rows if rows is not None else DA.o6f_days(coin)
    out, missing = [], []
    for D in cpi:
        if D not in rec:
            continue
        era = C.era_iev(D)
        m = [x for x in C.o6f_matched(D, every_fomc, every_utc - {D}) if x in rec and np.isfinite(rec[x]["rv1"] if rec[x]["rv1"] is not None else np.nan)]
        if len(m) < C.IEV_MIN_MATCHED:
            missing.append({"event": str(D), "coin": coin, "why": f"{len(m)} matched days"})
            continue
        wm = [float(rec[x]["w1"]) for x in m]
        e = {"event": D, "seg": era, "coin": coin, "wm": wm, "matched": m}
        if with_event:
            e["w_e"] = float(rec[D]["w1"])
            e["iev"] = e["w_e"] / float(np.mean(wm)) - 1.0                          # O6F's IEV / w_bar (arm)
            e["lev"] = float(np.log(e["w_e"]) - np.mean(np.log(wm)))                 # registered: exchangeable-null unbiased
        out.append(e)
    return {"events": out, "missing": missing}


def by_seg(pairs: list[dict], seg: str) -> list[dict]:
    return [p for p in pairs if p["seg"] == seg]


def event_table(pairs: list[dict]) -> pl.DataFrame:
    """Per pair: event, seg, inst, S, bbar, n_base (event values must be present)."""
    return pl.DataFrame({"event": [p["event"] for p in pairs], "seg": [p["seg"] for p in pairs], "inst": [p["inst"] for p in pairs],
                         "S": [float(p["S"]) for p in pairs], "bbar": [float(np.mean(p["b"])) for p in pairs],
                         "n_base": [len(p["b"]) for p in pairs]})
