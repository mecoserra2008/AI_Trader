"""OPTREC exact check D-OPT-2 (block OPTREC-D, registered a5ea326; descriptive, no prior).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrec.dchecks     -> data/research/optrec/D-OPT-2.json

H-GEOM-7's logger (geom/maxpain_log.py) measures each Deribit expiry E from the last archived desk snapshot with as_of in
[E - 25 h, E - 23 h]; a missed window is lost. This counts covered and valid expiries, tells archive gaps from expiries
missing from the options block, and projects valid BTC expiries by the read date. Read-only; the logger is not run.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import polars as pl

from ai_trader.research.geom import maxpain_log as MP

from . import common as C

CUT = datetime(2026, 12, 29, 18, tzinfo=UTC)          # snapshots with as_of < CUT
E_LAST = date(2026, 12, 29)                           # expiries E <= 2026-12-29 08:00
FWD_FIRST = MP.FORWARD_FROM.date()                    # 2026-12-25
COMP_FIRST = date(2026, 12, 7)                        # companion window (the archive restarts 12-06)
PROJ_FIRST, PROJ_LAST = date(2026, 12, 30), date(2027, 6, 23)   # daily expiries still to come before READ_AT
CURS = ("BTC", "ETH")


def archive_index(cut: datetime = CUT) -> list[dict]:
    """Every archived news.json: as_of, per currency whether the options block is ok and which expiries it lists."""
    out = []
    for f in sorted(C.DESK.glob("20??-??-??/[0-9][0-9][0-9][0-9]/news.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            a = datetime.fromisoformat(d["as_of"])
        except Exception:  # noqa: BLE001
            continue
        if a.tzinfo is None:
            a = a.replace(tzinfo=UTC)
        if a >= cut:
            continue
        cur = {}
        for c, blk in (d.get("options") or {}).items():
            ok = isinstance(blk, dict) and blk.get("status") == "ok"
            ex = {}
            if ok:
                for e in blk.get("expiries", []):
                    try:
                        ex[datetime.fromisoformat(e["expiry"]).astimezone(UTC).isoformat()] = e.get("max_pain") is not None
                    except Exception:  # noqa: BLE001
                        continue
            cur[c] = {"ok": ok, "expiries": ex}
        out.append({"as_of": a, "path": str(f.relative_to(C.ROOT)).replace("\\", "/"), "cur": cur})
    return out


def coverage(snaps: list[dict], cur: str, E: datetime) -> dict:
    lo, hi = E - timedelta(hours=25), E - timedelta(hours=23)
    win = [s for s in snaps if lo <= s["as_of"] <= hi]
    ok = [s for s in win if s["cur"].get(cur, {}).get("ok")]
    listed = [s for s in ok if s["cur"][cur]["expiries"].get(E.isoformat())]
    before = [s["as_of"] for s in snaps if s["as_of"] < lo]
    after = [s["as_of"] for s in snaps if s["as_of"] > hi]
    return {"window_snaps": len(win), "window_ok": len(ok), "window_listed": len(listed), "covered": bool(listed),
            "prev_snap": max(before).isoformat() if before else None, "next_snap": min(after).isoformat() if after else None}


def projection(valid_so_far: int, rate: float | None) -> float | None:
    if rate is None:
        return None
    return valid_so_far + ((PROJ_LAST - PROJ_FIRST).days + 1) * rate


def d_opt_2() -> dict:
    snaps = archive_index()
    rows = pl.read_parquet(C.MAXPAIN / "rows.parquet") if (C.MAXPAIN / "rows.parquet").exists() else pl.DataFrame()
    logged = {}
    for r in rows.iter_rows(named=True):
        e = r["expiry"]
        e = e if e.tzinfo else e.replace(tzinfo=UTC)
        logged[(r["currency"], e.astimezone(UTC).isoformat())] = bool(r["resolved"])
    res: dict = {"cut": CUT, "snapshots": len(snaps), "first_snapshot": snaps[0]["as_of"] if snaps else None,
                 "logger_rows": rows.height, "logger_status": json.loads((C.MAXPAIN / "status.json").read_text(encoding="utf-8"))
                 if (C.MAXPAIN / "status.json").exists() else None, "windows": {}}
    days_with_snaps = sorted({s["as_of"].date().isoformat() for s in snaps})
    res["archive_days"] = len(days_with_snaps)
    mismatch = []
    for wname, first in (("forward", FWD_FIRST), ("companion", COMP_FIRST)):
        w = {}
        for cur in CURS:
            items, d = [], first
            while d <= E_LAST:
                E = C.utc(d, 8)
                cv = coverage(snaps, cur, E)
                key = (cur, E.isoformat())
                cv.update({"expiry": E.isoformat(), "logged": key in logged, "valid": bool(logged.get(key, False))})
                if cv["covered"] and not cv["logged"]:
                    mismatch.append(key)
                items.append(cv)
                d += timedelta(days=1)
            n = len(items)
            cov = sum(i["covered"] for i in items)
            val = sum(i["valid"] for i in items)
            w[cur] = {"expiries": n, "covered": cov, "valid": val, "covered_rate": cov / n if n else None, "valid_rate": val / n if n else None,
                      "uncovered": [{k: i[k] for k in ("expiry", "window_snaps", "window_ok", "window_listed", "prev_snap", "next_snap")}
                                    for i in items if not i["covered"]],
                      "covered_not_valid": [i["expiry"] for i in items if i["covered"] and not i["valid"]],
                      "uncovered_archive_gap": sum(1 for i in items if not i["covered"] and i["window_snaps"] == 0),
                      "uncovered_block": sum(1 for i in items if not i["covered"] and i["window_snaps"] > 0)}
        res["windows"][wname] = w
    fw, cp = res["windows"]["forward"]["BTC"], res["windows"]["companion"]["BTC"]
    res["projection_btc_valid_by_read"] = {"forward_rate": projection(fw["valid"], fw["valid_rate"]),
                                           "companion_rate": projection(fw["valid"], cp["valid_rate"]),
                                           "remaining_expiries": (PROJ_LAST - PROJ_FIRST).days + 1, "need": MP.NEED,
                                           "read_at": MP.READ_AT}
    res["covered_without_logger_row"] = [list(k) for k in mismatch]
    pc = res["projection_btc_valid_by_read"]["companion_rate"]
    res["result"] = "mismatch" if mismatch else ("gap" if pc is not None and pc < MP.NEED else "match")
    res["bug"] = bool(mismatch)
    res["rate"] = fw["valid_rate"]
    return res


def main() -> None:
    r = d_opt_2()
    C.save("D-OPT-2.json", r)
    C.log(json.dumps(C.jsonable({k: r[k] for k in ("result", "rate", "projection_btc_valid_by_read", "snapshots", "archive_days")}), indent=1, default=str))


if __name__ == "__main__":
    main()
