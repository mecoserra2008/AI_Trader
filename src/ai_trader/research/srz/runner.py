"""SRZ forward stream (BIAS stage 2, 2026-12-07): store srz.forward rows every hour, resolve them as their windows close,
and keep a ledger-format status (point in time) for research.biases.

    uv run python -m ai_trader.research.srz.runner [--as-of ISO] [--symbols ...]    # one pass (the hourly bias loop runs it)

Each pass, at as_of:
  1. emit   one row set per symbol for the origin = the last closed 1h bar (zone_card, frozen srz-card-v1 model, lake 1h bars
            known at as_of); an origin already stored is not emitted again; origins before FORWARD_FROM (2026-12-07) never.
  2. resolve every stored row that is not final: touch 4h / 24h from lake 1h bars, hold / break from the lake's flow_1m rollups
            (Bybit linear, our own collector, compacted by daily ops) read as of as_of, from FORWARD_FROM on only (clean_holdout
            period: forward use only). A row is final once its touch is known and, if touched, its hold / break is decided;
            rows older than GIVE_UP_DAYS stop being retried (their 1m window never got covered).
  3. status srz.forward.summarize over all stored scores -> status.json and one line in status_history.jsonl; the ledger reads
            the newest line with as_of <= its own as_of.
Files under data/research/srz/forward/: rows/<origin date>.jsonl, scores/<origin date>.json (compact scores for the status),
status.json, status_history.jsonl. Read-only on the lake; never SPYUSDT.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ai_trader.research.srz import forward as F

GIVE_UP_DAYS = 5
EXCLUDE = frozenset({"SPYUSDT"})


def out_dir() -> Path:
    from ai_trader.core.config import find_root

    return find_root() / "data" / "research" / "srz" / "forward"


def universe() -> list[str]:
    from ai_trader.research.trend_zoo_study import UNIVERSE

    return [s for s in UNIVERSE if s not in EXCLUDE]


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _atomic(p: Path, text: str) -> None:
    from ai_trader.core.atomic import atomic_write_text  # unique temp name per writer (FEEDFIX: a shared ".tmp" can tear)

    atomic_write_text(p, text)


def is_final(row: dict[str, Any], as_of: datetime) -> bool:
    o = row.get("outcome") or {}
    if datetime.fromisoformat(row["origin_ts"]) < as_of - timedelta(days=GIVE_UP_DAYS):
        return True
    if o.get("touch_24h") is None or "dll_24h" not in (o.get("scores") or {}):
        return False
    return not o.get("touch_hour") or o.get("hold_break") is not None


def compact(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What summarize() needs, per resolved row."""
    return [{"origin_ts": r["origin_ts"], "biases": r["biases"], "zone": {"confluence": r["zone"]["confluence"]},
             "outcome": {"scores": (r.get("outcome") or {}).get("scores") or {}}} for r in rows if r.get("outcome")]


def status_at(path: Path, as_of: datetime) -> dict[str, Any] | None:
    """The newest status line with as_of <= as_of from a status_history.jsonl (point in time for the ledger)."""
    best = None
    for r in _read_jsonl(path):
        t = datetime.fromisoformat(r["as_of"])
        if t <= as_of and (best is None or t > datetime.fromisoformat(best["as_of"])):
            best = r
    return best


def _due(row: dict[str, Any], as_of: datetime) -> bool:
    return not (is_final(row, as_of) or datetime.fromisoformat(row["origin_ts"]) + timedelta(hours=4) > as_of)


def run(as_of: datetime | None = None, *, symbols: list[str] | None = None, out: Path | None = None, lake=None, emit_fn=None, resolve_fn=None,
        log=print, cache: bool = True) -> dict[str, Any]:
    """One pass (see the module docstring). cache=True (SRZ-PERF, 2026-12-27) serves the default resolver's lake reads from one
    wide read per table for the whole pass (research.srz.lakecache: same rows, same order); cache=False is the per-row reader."""
    from ai_trader.core.time import now

    as_of = (as_of or now()).astimezone(UTC).replace(microsecond=0)
    d = out or out_dir()
    fwd0 = datetime.fromisoformat(F.FORWARD_FROM)
    if as_of < fwd0:
        return {"as_of": as_of.isoformat(), "skipped": "before FORWARD_FROM"}
    if lake is None and (emit_fn is None or resolve_fn is None):
        lake = F._lake()
    emit_fn = emit_fn or (lambda s, t: F.emit(s, t, lake=lake))
    default_resolve = resolve_fn is None
    syms = [s for s in (symbols or universe()) if s not in EXCLUDE]

    # 1) emit for the current origin (the open of the forming hour = the close of the last closed bar)
    origin = as_of.replace(minute=0, second=0)
    day = origin.date().isoformat()
    rows_p = d / "rows" / f"{day}.jsonl"
    rows_today = _read_jsonl(rows_p)
    have = {(r["symbol"], r["origin_ts"]) for r in rows_today}
    n_emit, errs = 0, []
    for s in syms:
        if (s, origin.isoformat()) in have:
            continue
        try:
            new = [r for r in emit_fn(s, as_of) if r["origin_ts"] >= F.FORWARD_FROM]
        except Exception as e:  # noqa: BLE001 - one symbol must not stop the stream
            errs.append(f"{s}: {type(e).__name__}: {e}")
            continue
        rows_today += new
        n_emit += len(new)
    if n_emit:
        _atomic(rows_p, "".join(json.dumps(r) + "\n" for r in rows_today))

    # 2) resolve the rows that are not final (day files from GIVE_UP_DAYS + 1 days back)
    days = []
    for k in range(GIVE_UP_DAYS + 2):
        dd = (origin - timedelta(days=k)).date()
        p = d / "rows" / f"{dd.isoformat()}.jsonl"
        if p.exists():
            days.append((dd, p, _read_jsonl(p)))
    rlake = None
    if default_resolve:
        rlake = lake
        due = [r for _, _, rows in days for r in rows if _due(r, as_of)]
        if cache and due:
            from ai_trader.research.srz.lakecache import WindowCache

            rlake = WindowCache(lake, as_of, min(datetime.fromisoformat(r["origin_ts"]) for r in due), as_of, {r["symbol"] for r in due})
        resolve_fn = lambda r, t: F.resolve(r, t, lake=rlake)
    n_res = n_final_new = 0
    for dd, p, rows in days:
        changed = False
        for i, r in enumerate(rows):
            if not _due(r, as_of):
                continue
            try:
                nr = resolve_fn(r, as_of)
            except Exception as e:  # noqa: BLE001
                errs.append(f"resolve {r['row_id']}: {type(e).__name__}: {e}")
                continue
            if nr.get("outcome") != r.get("outcome"):
                rows[i] = nr
                changed = True
                n_res += 1
                n_final_new += is_final(nr, as_of)
        if changed:
            _atomic(p, "".join(json.dumps(r) + "\n" for r in rows))
        if changed or not (d / "scores" / f"{dd.isoformat()}.json").exists():
            _atomic(d / "scores" / f"{dd.isoformat()}.json", json.dumps(compact(rows)))

    # 3) status from every stored day (compact scores), point in time by construction (all rows were resolved <= as_of)
    allc: list[dict[str, Any]] = []
    for p in sorted((d / "scores").glob("*.json")) if (d / "scores").exists() else []:
        allc += json.loads(p.read_text(encoding="utf-8"))
    tests = F.summarize(allc, as_of)
    n_rows = len(rows_today)
    st = {"as_of": as_of.isoformat(), "source": "srz.runner", "schema": F.SCHEMA, "n_scored_rows": len(allc), "tests": tests}
    _atomic(d / "status.json", json.dumps(st, indent=1, default=str))
    hist = [r for r in _read_jsonl(d / "status_history.jsonl") if r["as_of"] != st["as_of"]] + [st]
    hist.sort(key=lambda r: r["as_of"])
    _atomic(d / "status_history.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in hist))
    res = {"as_of": as_of.isoformat(), "origin": origin.isoformat(), "emitted": n_emit, "resolved": n_res, "newly_final": n_final_new,
           "rows_today": n_rows, "scored_rows": len(allc), "errors": errs[:10], "n_errors": len(errs),
           "tests": {t["hypothesis"]: {"n_days": t["n"], "n_obs": t["n_obs"], "est": t["est"], "t": t["t"]} for t in tests}}
    log(json.dumps(res, default=str))
    if rlake is not None and hasattr(rlake, "stats"):
        log(f"[srz] lake cache: {json.dumps(rlake.stats)}")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="srz.runner")
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--symbols", nargs="*", default=None)
    a = ap.parse_args(argv)
    run(datetime.fromisoformat(a.as_of) if a.as_of else None, symbols=a.symbols)


if __name__ == "__main__":
    main()


__all__ = ["compact", "is_final", "run", "status_at", "universe"]
