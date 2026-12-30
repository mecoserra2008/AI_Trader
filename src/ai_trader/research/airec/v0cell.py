"""D-DESK-V0CELL (AIREC exact check, descriptive): does every v0 cell printed in the desk snapshots equal a recompute?

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name airec \
        -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.airec.v0cell [--limit N]

For every snapshot research/desk/<date>/<slot>/ with an xs.json, the printed cells (xs.json tokens[].regime with status ok)
are recomputed with the deterministic tool the snapshot used: desk.snapshot.lake_bars_1h(lake, symbols, t_lake) and
desk.xs.regime_cells(bars, t_lake), at t_lake = index.json 'started' + timings_s['universe'] (the moment snapshot.run took
its lake cut; xs.json as_of when the timings are missing). Compared: the cell and the bar_close. Arms: tape.json players.cell
against the xs.json cell of the same symbol and snapshot (internal consistency); mismatches re-run at xs.json as_of. A
deterministic tool on stored inputs, so history is fine (no LLM text is read). Outputs data/research/airec/v0cell.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

from . import common as C


def snapshots() -> list:
    return sorted(p.parent for p in C.DESK.glob("2026-*/*/xs.json"))


def t_lake(snap) -> tuple[datetime, str]:
    idx = C.read_json(snap / "index.json") or {}
    x = C.read_json(snap / "xs.json") or {}
    try:
        return C.utc(idx["started"]) + timedelta(seconds=float(idx["timings_s"]["universe"])), "started+universe"
    except Exception:  # noqa: BLE001
        return C.utc(x["as_of"]), "xs.as_of"


def run(limit: int | None = None) -> dict:
    from ai_trader.desk import snapshot as SN
    from ai_trader.desk import xs as X

    lake = SN._lake()
    snaps = snapshots()[:limit] if limit else snapshots()
    tot = Counter()
    by_day: dict[str, Counter] = defaultdict(Counter)
    mism, tape_mism = [], []
    basis = Counter()
    t0 = datetime.now(UTC)
    for i, snap in enumerate(snaps):
        x = C.read_json(snap / "xs.json") or {}
        toks = [t for t in x.get("tokens", []) if (t.get("regime") or {}).get("status") == "ok"]
        day = snap.parent.name
        if not toks:
            tot["snapshots_without_cells"] += 1
            continue
        tl, how = t_lake(snap)
        basis[how] += 1
        syms = [t["symbol"] for t in toks]
        rc = X.regime_cells(SN.lake_bars_1h(lake, syms, tl), tl)
        for t in toks:
            p = t["regime"]
            r = rc.get(t["symbol"], {})
            tot["printed"] += 1
            by_day[day]["printed"] += 1
            if r.get("status") != "ok":
                tot["recompute_no_cell"] += 1
                by_day[day]["recompute_no_cell"] += 1
                mism.append({"snap": f"{day}/{snap.name}", "symbol": t["symbol"], "printed": p.get("cell"), "recomputed": None,
                             "status": r.get("status"), "bar_close_printed": p.get("bar_close")})
                continue
            same_cell = r["cell"] == p.get("cell")
            same_bar = r["bar_close"] == p.get("bar_close")
            tot["equal_cell"] += int(same_cell)
            tot["equal_bar_close"] += int(same_bar)
            tot["equal_both"] += int(same_cell and same_bar)
            by_day[day]["equal_cell"] += int(same_cell)
            if not same_cell:
                mism.append({"snap": f"{day}/{snap.name}", "symbol": t["symbol"], "printed": p.get("cell"), "recomputed": r["cell"],
                             "bar_close_printed": p.get("bar_close"), "bar_close_recomputed": r["bar_close"], "same_bar": same_bar})
        tape = C.read_json(snap / "tape.json") or {}
        xs_cell = {t["symbol"]: t["regime"].get("cell") for t in toks}
        for tt in tape.get("tokens", []) if isinstance(tape.get("tokens"), list) else []:
            s = tt.get("symbol")
            c = ((tt.get("players") or {}).get("cell"))
            if s in xs_cell and c is not None:
                tot["tape_pairs"] += 1
                if c != xs_cell[s]:
                    tot["tape_differs"] += 1
                    tape_mism.append({"snap": f"{day}/{snap.name}", "symbol": s, "tape": c, "xs": xs_cell[s]})
        if (i + 1) % 50 == 0:
            C.log(f"v0cell {i + 1}/{len(snaps)} printed {tot['printed']} equal {tot['equal_cell']} ({(datetime.now(UTC) - t0).total_seconds():.0f} s)")
    # sensitivity: mismatches re-run at xs.json as_of
    resolved = 0
    for m in mism[:300]:
        if m.get("recomputed") is None and m.get("status") is None:
            continue
        snap = C.DESK / m["snap"]
        x = C.read_json(snap / "xs.json") or {}
        a = C.utc(x["as_of"])
        r = X.regime_cells(SN.lake_bars_1h(lake, [m["symbol"]], a), a).get(m["symbol"], {})
        m["at_xs_as_of"] = r.get("cell")
        resolved += int(r.get("cell") == m["printed"])
    out = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "snapshots": len(snaps), "t_lake_basis": dict(basis), "totals": dict(tot),
           "share_equal_cell": tot["equal_cell"] / tot["printed"] if tot["printed"] else None,
           "share_equal_both": tot["equal_both"] / tot["printed"] if tot["printed"] else None,
           "mismatches": len(mism), "mismatches_resolved_at_xs_as_of": resolved, "mismatch_rows": mism[:500],
           "tape_mismatch_rows": tape_mism[:200], "by_day": {k: dict(v) for k, v in sorted(by_day.items())}, "llm_text_read": 0}
    C.save("v0cell.json" if not limit else f"v0cell_limit{limit}.json", out)
    C.log("v0cell done", out["totals"], out["share_equal_cell"])
    return out


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    run(lim)
