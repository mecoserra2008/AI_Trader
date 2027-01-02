"""D-ETHOPT-MONTHS: ETH option months on disk (names, manifest, parquet footers: read only), the retention boundary, the month
that drops off Deribit next, and the months each ETH option read needs.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk22.ethopt
"""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta

import yaml

from . import common as C

ETH = C.ROOT / "data" / "research" / "options_eth"     # IRREPLACEABLE: read only
ETH_RX = re.compile(r"options_eth|ethopt|ETH option|ETH-option|ETH smile|ETH w1", re.I)
DATE_RX = re.compile(r"\b(20\d\d)-(\d\d)(?:-(\d\d))?\b")


def month_add(m: str, k: int) -> str:
    y, mo = int(m[:4]), int(m[5:7]) + k
    while mo > 12:
        y, mo = y + 1, mo - 12
    while mo < 1:
        y, mo = y - 1, mo + 12
    return f"{y:04d}-{mo:02d}"


def month_start(m: str) -> date:
    return date(int(m[:4]), int(m[5:7]), 1)


def month_end(m: str) -> date:
    return month_start(month_add(m, 1)) - timedelta(days=1)


def footer_hours(p) -> dict:
    import pyarrow.parquet as pq

    md = pq.ParquetFile(p).metadata           # footer only
    names = [md.schema.column(i).name for i in range(md.num_columns)]
    j = names.index("hour")
    lo = hi = None
    for g in range(md.num_row_groups):
        st = md.row_group(g).column(j).statistics
        if st is None or not st.has_min_max:
            return {"rows": md.num_rows, "stats": False}
        a, b = st.min, st.max
        a = a if isinstance(a, datetime) else datetime.fromtimestamp(int(a) / 1000, UTC)
        b = b if isinstance(b, datetime) else datetime.fromtimestamp(int(b) / 1000, UTC)
        lo = a if lo is None or a < lo else lo
        hi = b if hi is None or b > hi else hi
    return {"rows": md.num_rows, "stats": True, "min_hour": lo, "max_hour": hi}


def on_disk() -> dict:
    files = sorted(p.name for p in ETH.glob("eth_*.parquet"))
    man = json.loads((ETH / "manifest.json").read_text(encoding="utf-8"))["months"]
    months = {}
    for f in files:
        m = f[4:11]
        months[m] = {"file": f, "manifest": man.get(m), "footer": footer_hours(ETH / f)}
    for m in man:
        months.setdefault(m, {"file": None, "manifest": man[m], "footer": None})
    return {"files": files, "months": dict(sorted(months.items()))}


def retention(d: dict) -> dict:
    ms = d["months"]
    first = next(iter(ms))
    boundary = ms[first]["footer"]["min_hour"]
    fetched = datetime.fromisoformat(ms[first]["manifest"]["fetched_at"])
    w = fetched - boundary
    return {"oldest_month": first, "boundary_at_fetch": boundary, "fetched_at": fetched, "window_days": w.total_seconds() / 86400, "window": w}


def schedule(d: dict, r: dict, today: date, last: str = "2027-12") -> list[dict]:
    w = r["window"]
    out = []
    m = "2024-10"
    while m <= last:
        x = d["months"].get(m)
        man = (x or {}).get("manifest") or {}
        foot = (x or {}).get("footer") or {}
        if x and x.get("file"):
            end_cov = foot.get("max_hour")
            full_end = datetime.combine(month_end(m), datetime.max.time(), UTC) - timedelta(hours=1)
            status = "complete" if man.get("complete") and (end_cov is None or end_cov >= full_end - timedelta(hours=1)) else "partial"
        else:
            status = "absent"
        starts_drop = datetime.combine(month_start(m), datetime.min.time(), UTC) + w
        ends_drop = datetime.combine(month_end(m) + timedelta(days=1), datetime.min.time(), UTC) + w
        lost_now = starts_drop.date() <= today
        row = {"month": m, "status": status, "drop_starts": starts_drop.date(), "drop_complete": ends_drop.date(),
               "part_unrecoverable_now": lost_now and status != "complete",
               "min_hour": foot.get("min_hour"), "max_hour": foot.get("max_hour"), "rows": foot.get("rows"),
               "complete_flag": man.get("complete"), "last_day": man.get("last_day")}
        if status != "complete" and month_start(m) <= today:
            row["pull_by"] = (ends_drop - timedelta(days=1)).date()   # last day the whole month is still served
        out.append(row)
        m = month_add(m, 1)
    return out


def eth_reads(today: date) -> list[dict]:
    fr = yaml.safe_load(C.origin_text("research/ledger/forward_reads.yaml"))
    reg = C.origin_registry()
    rows = []
    seen = set()
    for x in fr["reads"]:
        h = reg.get(x["id"], {}) or {}
        txt = " ".join(str(x.get(k) or "") for k in ("read_rule", "note", "program", "p_source")) + " " + " ".join(
            str(h.get(k) or "") for k in ("title", "statement", "test", "success", "segments", "decision", "data"))
        if not ETH_RX.search(txt):
            continue
        seen.add(x["id"])
        rows.append({"id": x["id"], "program": x["program"], "status": x["status"], "start": x.get("start"), "read_date": x.get("read_date"),
                     "read_basis": x.get("read_basis"), "feed": x.get("feed"), "match": sorted({m.group(0) for m in ETH_RX.finditer(txt)}),
                     "segments": h.get("segments"), "note": x.get("note")})
    for hid, h in reg.items():
        if hid in seen or not isinstance(h, dict):
            continue
        txt = " ".join(str(h.get(k) or "") for k in ("title", "statement", "test", "segments"))
        if ETH_RX.search(txt) and re.search(r"-L$|later read|forward|2027|2028", hid + " " + str(h.get("segments") or "")):
            rows.append({"id": hid, "program": None, "status": "registry only (not a ledger read)", "start": None, "read_date": None,
                         "read_basis": None, "feed": None, "match": sorted({m.group(0) for m in ETH_RX.finditer(txt)}),
                         "segments": h.get("segments"), "note": str(h.get("title"))[:200]})
    return rows


def needed_months(row: dict, have: set[str], today: date) -> dict:
    """Months named by the read's window: start .. read date when both exist, else the dates in its segments text."""
    dates = []
    for k in ("start", "read_date"):
        v = row.get(k)
        if v:
            dates.append(str(v)[:10])
    if len(dates) < 2:
        for m in DATE_RX.finditer(str(row.get("segments") or "")):
            dates.append(f"{m.group(1)}-{m.group(2)}-{m.group(3) or '01'}")
    if not dates:
        return {"window": None}
    lo, hi = min(dates)[:7], max(dates)[:7]
    months, m = [], lo
    while m <= hi and len(months) < 60:
        months.append(m)
        m = month_add(m, 1)
    past = [m for m in months if month_start(m) <= today]
    return {"window": [lo, hi], "months": len(months), "on_disk": [m for m in months if m in have],
            "past_not_on_disk": [m for m in past if m not in have], "future": [m for m in months if month_start(m) > today]}


def main() -> dict:
    today = datetime.now(UTC).date()
    d = on_disk()
    r = retention(d)
    sch = schedule(d, r, today)
    have = {m for m, x in d["months"].items() if x.get("file")}
    complete = {x["month"] for x in sch if x["status"] == "complete"}
    reads = eth_reads(today)
    for x in reads:
        x["need"] = needed_months(x, complete, today)
    nxt = next((x for x in sch if x["drop_starts"] > today), None)
    not_complete_past = [x for x in sch if x["status"] != "complete" and month_start(x["month"]) <= today]
    out = {"today": today, "files": d["files"], "n_files": len(d["files"]), "manifest_months": [m for m, x in d["months"].items() if x.get("manifest")],
           "months": d["months"], "retention": {k: v for k, v in r.items() if k != "window"}, "schedule": sch,
           "next_drop_month": nxt, "past_months_not_complete": not_complete_past, "eth_reads": reads,
           "on_disk_months": sorted(have), "complete_months": sorted(complete)}
    C.save("d_ethopt_months.json", out)
    C.log("files", len(d["files"]), "boundary", r["boundary_at_fetch"], "window_d", round(r["window_days"], 2), "next drop", nxt and nxt["month"], nxt and nxt["drop_starts"])
    C.log("not complete past months", [(x["month"], x["status"], x.get("pull_by")) for x in not_complete_past])
    C.log("eth reads", len(reads), [(x["id"], x["status"], x["need"].get("window")) for x in reads])
    return out


if __name__ == "__main__":
    main()
