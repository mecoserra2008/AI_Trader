"""D-FOMCWIN-COST (exact check, descriptive): which entries would a FOMC-only 90-min D2 post window have blocked?

The live D2 rule (src/ai_trader/live/gates.py, read only): no NEW entry whose stop is closer than 2 sigma from 5 min before to
30 min after a scheduled CPI / NFP / FOMC release. The pending proposal extends the post window to 90 min for FOMC only. For
every scheduled FOMC release t (events.parquet, schedule known before t) each entry is classed by its time x:
  d2      t - 5 min <= x <= t + 30 min     (already inside D2)
  add90   t + 30 min < x <= t + 90 min     (newly inside a 90-min window)
  add120  t + 90 min < x <= t + 120 min    (newly inside a 120-min window only)
and, where the record carries it, whether its stop is closer than 2 sigma (the entries the rule would block or force to a
>= 2 sigma stop). Sources (read only):
  desk   data/sessions/S*/session.json (as_of) + candidates.json (stop_sigma, blocked) + intents.jsonl (gate.stop_sigma),
         sessions with as_of >= 2026-11-07
  live   data/live/done/*.json (entry = first fill, else entry_done_ms, else created_ms; decision.stop_sigma; filled qty)
  paper  data/exec/paper_book/paper/ai/fills.jsonl (kind entry)
  ws16   data/research/ws16/trades/*.parquet, spec A (variant 'zoo_ew') entries 2021-01-01 .. 2026-12-28, and every base variant
         (no '|' in the name) as a sensitivity; stop distance |entry - stop| / entry
No decision is scored (principle 1): entries are counted by clock only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

SESS = C.ROOT / "data" / "sessions"
LIVE = C.ROOT / "data" / "live" / "done"
PAPER = C.ROOT / "data" / "exec" / "paper_book" / "paper" / "ai" / "fills.jsonl"
WS16 = C.ROOT / "data" / "research" / "ws16" / "trades"
CLASSES = ("d2", "add90", "add120")


def fomc_ms() -> np.ndarray:
    return np.array(sorted(C.releases(("fomc",))["release_ms"].to_list()), np.int64)


def classify(x_ms: int, fomc: np.ndarray) -> tuple[str | None, int | None, float | None]:
    """(class, release ms, minutes after the release) of the FOMC release nearest before x + 5 min."""
    i = np.searchsorted(fomc, x_ms + C.WIN_PRE * C.MIN, side="right") - 1
    if i < 0:
        return None, None, None
    t = int(fomc[i])
    m = (x_ms - t) / C.MIN
    if -C.WIN_PRE <= m <= C.WIN_D2:
        return "d2", t, m
    if C.WIN_D2 < m <= C.WIN_90:
        return "add90", t, m
    if C.WIN_90 < m <= C.WIN_120:
        return "add120", t, m
    return None, t, m


def _ms(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def desk(fomc: np.ndarray) -> dict:
    rows, n_sess, n_cand = [], 0, 0
    for d in sorted(SESS.glob("S*")):
        f = d / "session.json"
        if not f.is_file():
            continue
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
            x = _ms(s["as_of"])
        except Exception:  # noqa: BLE001  (a malformed session file is counted, not fatal)
            continue
        if x < C.DESK_FROM:
            continue
        n_sess += 1
        cands = []
        cf = d / "candidates.json"
        if cf.is_file():
            try:
                cands = json.loads(cf.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cands = []
        if isinstance(cands, dict):
            cands = cands.get("candidates", [])
        n_cand += len(cands)
        intents = []
        itf = d / "intents.jsonl"
        if itf.is_file():
            for ln in itf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        intents.append(json.loads(ln))
                    except Exception:  # noqa: BLE001
                        pass
        k, t, m = classify(x, fomc)
        if k is None:
            continue
        rows.append({"session": d.name, "as_of": s["as_of"], "class": k, "fomc": C.iso(t), "min_after": m, "candidates": len(cands),
                     "candidates_stop_lt_2s": sum(1 for c in cands if (c.get("stop_sigma") is not None and c["stop_sigma"] < 2.0)),
                     "candidates_unblocked": sum(1 for c in cands if not c.get("blocked")),
                     "candidate_sleeves": sorted({str(c.get("sleeve")) for c in cands}),
                     "candidate_stop_sigma_min": min((c["stop_sigma"] for c in cands if c.get("stop_sigma") is not None), default=None),
                     "intents": len(intents), "intent_modes": sorted({str(i.get("mode")) for i in intents}),
                     "intents_stop_lt_2s": sum(1 for i in intents if ((i.get("gate") or {}).get("stop_sigma") is not None and i["gate"]["stop_sigma"] < 2.0))})
    return {"sessions_since_2026_11_07": n_sess, "candidates_since": n_cand, "in_windows": rows,
            "fomc_since": [C.iso(int(t)) for t in fomc if C.DESK_FROM <= t <= C.ms(2026, 12, 31)]}


def live(fomc: np.ndarray) -> dict:
    rows, n = [], 0
    for f in sorted(LIVE.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        tr = (d.get("final") or {}).get("trade") or {}
        x = tr.get("first_fill_ms") or tr.get("entry_done_ms") or d.get("created_ms")
        if x is None:
            continue
        n += 1
        k, t, m = classify(int(x), fomc)
        if k is None:
            continue
        dec = d.get("decision") or {}
        rows.append({"id": f.stem, "symbol": dec.get("symbol"), "class": k, "fomc": C.iso(t), "min_after": m, "stop_sigma": dec.get("stop_sigma"),
                     "filled_qty": tr.get("filled_qty")})
    return {"records": n, "in_windows": rows}


def paper(fomc: np.ndarray) -> dict:
    rows, n = [], 0
    if PAPER.is_file():
        for ln in PAPER.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("kind") != "entry":
                continue
            n += 1
            k, t, m = classify(int(r["ts"]), fomc)
            if k is not None:
                rows.append({"symbol": r.get("symbol"), "strategy": r.get("strategy"), "class": k, "fomc": C.iso(t), "min_after": m})
    return {"entries": n, "in_windows": rows}


def ws16(fomc: np.ndarray) -> dict:
    lo, hi = C.ms(2021, 1, 1), C.ms(2026, 12, 28)
    parts = []
    for f in sorted(WS16.glob("*.parquet")):
        d = pl.read_parquet(f, columns=["variant", "symbol", "entry_ts", "entry", "stop"])
        parts.append(d.filter(~pl.col("variant").str.contains("|", literal=True)))
    d = pl.concat(parts).with_columns(pl.col("entry_ts").dt.epoch("ms").alias("x"))
    d = d.filter((pl.col("x") >= lo) & (pl.col("x") < hi))
    x = d["x"].to_numpy().astype(np.int64)
    cls = [classify(int(v), fomc) for v in x]
    d = d.with_columns(pl.Series("cls", [c[0] for c in cls]), pl.Series("min_after", [c[2] for c in cls]),
                       pl.Series("fomc", [C.iso(c[1]) if c[1] is not None else None for c in cls]),
                       (abs(pl.col("entry") - pl.col("stop")) / pl.col("entry")).alias("stop_frac"))
    out: dict = {}
    for name, q in (("spec_a_zoo_ew", d.filter(pl.col("variant") == "zoo_ew")), ("all_base_variants", d)):
        tot = q.height
        by = {k: q.filter(pl.col("cls") == k) for k in CLASSES}
        out[name] = {"entries": tot, "variants": q["variant"].n_unique(), "symbols": q["symbol"].n_unique(),
                     **{f"n_{k}": v.height for k, v in by.items()},
                     **{f"share_{k}": (v.height / tot if tot else None) for k, v in by.items()},
                     "add90_min_after": sorted({round(float(m), 1) for m in by["add90"]["min_after"].to_list()}),
                     "add120_min_after": sorted({round(float(m), 1) for m in by["add120"]["min_after"].to_list()}),
                     "add90_meetings": sorted(set(by["add90"]["fomc"].to_list())),
                     "add90_median_stop_pct": float(by["add90"]["stop_frac"].median() * 100) if by["add90"].height else None,
                     "all_median_stop_pct": float(q["stop_frac"].median() * 100) if tot else None,
                     "entries_per_year": tot / 6.0}
    return out


def clock(fomc: np.ndarray) -> dict:
    """Where the desk's 4h session slots (hh:08 after 00 / 04 / ... / 20 UTC) and the 4h bar opens fall relative to FOMC."""
    rows = {}
    for t in fomc:
        if not (C.ms(2021, 1, 1) <= t < C.ms(2028, 1, 1)):
            continue
        day = int(t) // C.DAY * C.DAY
        hits = []
        for h in range(0, 24, 4):
            for lag in (0, 8):
                x = day + h * C.H1 + lag * C.MIN
                k, _, m = classify(x, np.array([t]))
                if k is not None:
                    hits.append({"utc": f"{h:02d}:{lag:02d}", "class": k, "min_after": m})
        rows[C.iso(int(t))] = hits
    est = [k for k, v in rows.items() if any(h["class"] == "add90" for h in v)]
    return {"by_meeting": rows, "meetings_with_a_4h_slot_in_add90": est, "n": len(est), "n_meetings": len(rows)}


def run() -> dict:
    fomc = fomc_ms()
    out = {"windows_min": {"d2": [-C.WIN_PRE, C.WIN_D2], "add90": [C.WIN_D2, C.WIN_90], "add120": [C.WIN_90, C.WIN_120]},
           "desk": desk(fomc), "live": live(fomc), "paper": paper(fomc), "ws16": ws16(fomc), "clock": clock(fomc),
           "ts": datetime.now(UTC).isoformat()}
    C.save("cost.json", out)
    C.log("cost", {k: (v if k != "clock" else v["n"]) for k, v in out.items() if k in ("clock",)},
          {"desk_rows": len(out["desk"]["in_windows"]), "live_rows": len(out["live"]["in_windows"]), "paper_rows": len(out["paper"]["in_windows"])},
          {k: {kk: out["ws16"][k][kk] for kk in ("entries", "n_d2", "n_add90", "n_add120")} for k in out["ws16"]})
    return out


if __name__ == "__main__":
    run()
