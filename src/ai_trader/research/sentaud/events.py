"""SENTAUD units: the replayed label grid and AUD-SENT-CLOCK events, and AUD-TONE-LLM matched headlines.

AUD-SENT-CLOCK units (premise D-SENTAUD-P re-specifies the ideation's archive-only sample, which does not exist for
11-16 .. 12-05):
- grid times t at the desk's cadence (hh:09 and hh:39 UTC) from 2026-11-15 17:09 while E = floor_hour(t) <= CLOCK_END and
  the hour of t has collector evidence (data.evidence_hours); tickers = the union of tickers on the archived cards;
- the label at t = the live trend replayed (data.replay_labels), which equals the printed label on every archived card;
- events: 'rising' rows, one per ticker per 6 h (the first; data.dchecks.dedup_events); controls: 'flat' rows with a
  z_mentions (a non-constant baseline), one per ticker per 6 h; 'falling' rows likewise (descriptive);
- outcome window [E, E + 6 h) and baseline windows [E - d x 24 h, E - d x 24 h + 6 h), d = 1..7: counts of items naming
  the ticker by creation hour with seen_ts <= window end + 1 h (data.Store.count); a window is usable iff all its 6 hours
  have collector evidence; the event is known iff the outcome window is usable and >= 3 baseline windows are;
- hit iff outcome count > the mean of the usable baseline counts. Part A: E < 2026-12-17; Part B: E >= 2026-12-17 (the
  premise's median known-rising-event day; the ideation's 12-07 split left 17 known events in Part A).

AUD-TONE-LLM units: RSS items (first of each normalised title, seen_ts < AS_OF) with at least one SENT LLM tuple whose
doc_id is desk:<feed>:<h> or whose normalised title equals the item's; LLM polarity = sum(w x polarity) / sum(w) with
w = magnitude x certainty x novelty (nulls 0.5 / 0.5 / 1.0, as challenge.news_features); classes with a +-0.05 band.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from . import common as C
from . import data as D
from .dchecks import dedup_events

GRID_START = datetime(2026, 11, 15, 17, 9, tzinfo=UTC)


def grid_times(ev_hours: set[datetime], start: datetime = GRID_START, end: datetime = C.CLOCK_END) -> list[datetime]:
    out, t = [], start
    while C.floor_hour(t) <= end:
        if C.floor_hour(t) in ev_hours:
            out.append(t)
        t += timedelta(minutes=30)
    return out


def archive_tickers(snaps) -> list[str]:
    s = set()
    for x in snaps:
        s |= {r["ticker"] for r in x["sent"].get("tickers", [])}
    return sorted(s)


def grid_labels(store: D.Store, times, tickers, since) -> list[tuple]:
    """(ticker, t, label, z_mentions, n6) for every grid time and ticker (insufficient rows dropped)."""
    rows = []
    for t in times:
        lab = D.replay_labels(store, t, tickers, since)
        for tk, r in lab.items():
            if r["trend"] == "insufficient":
                continue
            m = r.get("mentions_recent_per_h")
            rows.append((tk, t, r["trend"], r["z_mentions"], int(round(6 * m)) if m is not None else None))
    return rows


def window_ok(ev_hours: set[datetime], lo: datetime, n: int = C.FWD_H) -> bool:
    return all(lo + timedelta(hours=k) in ev_hours for k in range(n))


def clock_units(store: D.Store, label_rows, ev_hours: set[datetime], split: datetime = C.CLOCK_SPLIT) -> list[dict]:
    """Deduplicated events per group with coverage flags (no outcome is computed here)."""
    groups = {"rising": [], "flat": [], "falling": []}
    for r in label_rows:
        tk, t, lab, z, n6 = r
        if lab == "flat" and z is None:
            continue
        if lab in groups:
            groups[lab].append(r)
    out = []
    for g, rows in groups.items():
        for tk, t, _lab, z, n6 in dedup_events(rows):
            E = C.floor_hour(t)
            fwd_ok = window_ok(ev_hours, E)
            base_ok = [d for d in range(1, C.BASE_DAYS + 1) if window_ok(ev_hours, E - timedelta(days=d))]
            out.append({"group": g, "ticker": tk, "t": t, "E": E, "hour": E.hour, "day": E.date().isoformat(),
                        "part": "A" if E < split else "B", "z": z, "n6": n6, "fwd_ok": fwd_ok, "base_days": base_ok,
                        "known": bool(fwd_ok and len(base_ok) >= C.MIN_BASE_DAYS)})
    return out


def hit_of(store: D.Store, u: dict, cut: datetime = C.AS_OF) -> tuple[int, float, bool]:
    """(outcome count, baseline mean, hit) for a known unit."""
    E, tk = u["E"], u["ticker"]
    f = store.count(tk, E, E + timedelta(hours=C.FWD_H), cut=cut)
    b = [store.count(tk, E - timedelta(days=d), E - timedelta(days=d) + timedelta(hours=C.FWD_H), cut=cut) for d in u["base_days"]]
    mb = float(np.mean(b))
    return f, mb, bool(f > mb)


# ============================================================================ AUD-TONE-LLM
def tone_units(store: D.Store, t_all) -> list[dict]:
    import polars as pl

    t = t_all.unique(["doc_id", "k"], keep="first", maintain_order=True).with_columns(
        (pl.col("magnitude").fill_null(0.5) * pl.col("certainty").fill_null(0.5) * pl.col("novelty").fill_null(1.0)).alias("w"),
        pl.col("title").map_elements(D.norm_title, return_dtype=pl.String).alias("nt"))
    by_doc: dict[str, list[tuple[float, float, str]]] = {}
    by_title: dict[str, list[tuple[str, int, float, float]]] = {}
    for r in t.select("doc_id", "k", "w", "polarity", "nt").iter_rows():
        doc, k, w, p, nt = r
        if p is None:
            continue
        by_doc.setdefault(doc, []).append((k, float(w), float(p)))
        if nt:
            by_title.setdefault(nt, []).append((doc, k, float(w), float(p)))
    seen_titles: set[str] = set()
    out = []
    for r in sorted(store.raw, key=lambda r: r["seen_ts"]):
        st = C.ts(r["seen_ts"])
        if st >= C.AS_OF:
            continue
        nt = D.norm_title(r.get("title"))
        if not nt or nt in seen_titles:
            continue
        seen_titles.add(nt)
        tup: dict[tuple[str, int], tuple[float, float]] = {}
        via = set()
        doc = f"desk:{r['feed']}:{r['h']}"
        for k, w, p in by_doc.get(doc, []):
            tup[(doc, k)] = (w, p)
            via.add("doc")
        for d2, k, w, p in by_title.get(nt, []):
            if (d2, k) not in tup:
                tup[(d2, k)] = (w, p)
                via.add("title")
        if not tup:
            continue
        ws = np.array([v[0] for v in tup.values()])
        ps = np.array([v[1] for v in tup.values()])
        pol = float((ws * ps).sum() / ws.sum()) if ws.sum() > 0 else float(ps.mean())
        out.append({"h": r["h"], "seen": st, "day": st.date().isoformat(), "tone": float(r.get("tone") or 0.0), "pol": pol,
                    "n_tuples": len(tup), "via": "+".join(sorted(via)), "title": r.get("title")})
    return out


def cls3(x, band: float) -> np.ndarray:
    x = np.asarray(x, float)
    return np.where(x >= band, 1, np.where(x <= -band, -1, 0))
