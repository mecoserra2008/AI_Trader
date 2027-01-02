"""D-LATER22-CENSUS: running / running_passive / blocked ledger reads by read date and by the refresh / user decision each
needs (keyword classes, fixed at registration a5e4f67). Origin's ledger and registry; ledger imported read only.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk22.later
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date

import yaml

from . import common as C

STATUSES = ("running", "running_passive", "blocked")
CLASSES = [  # (class, regex, user decision?)
    ("by1h / by4h refresh", r"casclong/by[14]h|\bby[14]h\b|bybit[- ]only|by stream|bystream", True),
    ("bn1h refresh", r"casclong/bn1h|bn1h_refresh|\bbn1h\b|\bbn4h\b|binance universe-l|universe-l", True),
    ("NQ / ES 1h", r"\bext\b.{0,20}1h|\b(nq|es)[ _/]?(f)?\b.{0,30}(1h|hour)|(1h|hour).{0,30}\b(nq|es)_?f?\b|nq / es 1h|nq 1h|es 1h", True),
    ("cotx daily", r"\bcotx\b", True),
    ("CFTC COT / TFF", r"\bcftc\b|\btff\b|\bcot report|commitments of traders|gpe5-46if", True),
    ("FRED / ALFRED", r"\bfred\b|\balfred\b|vintage", True),
    ("BTC option fits / recorder", r"\bopx\b|deribit_rec|deribit recorder|deribit_ticks|\boptw2\b|\bsvix\b|\boptrel\b|btc option|option fit|option history|day file", True),
    ("ETH options", r"options_eth|\bethopt\b|eth option", True),
    ("flow_3s keep / archive", r"flow_3s|\bc3\b|3 s arm|3s arm", True),
    ("L2 / book recorder", r"\bob200\b|\bl2\b|book recorder|gx_rec|gx recorder|l2 recorder", True),
    ("lake (ingestion accrues)", r"\blake\b|data/lake|bybit .{0,20}(1h|bars|funding|oi)\b", False),
    ("desk loop process", None, False),
    ("desk sessions", None, False),
    ("weekend MM runner", None, False),
]
RX = {c: re.compile(r, re.I) for c, r, _ in CLASSES if r}
USER = {c for c, _, u in CLASSES if u}


def quarter(d) -> str:
    if d is None:
        return "undated"
    d = d if isinstance(d, date) else date.fromisoformat(str(d)[:10])
    if d.year > 2028:
        return "later"
    if d.year < 2027:
        return "2026"
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def classify(x: dict, h: dict, block: str) -> list[str]:
    txt = " ".join(str(x.get(k) or "") for k in ("read_rule", "note", "program", "p_source")) + " " + " ".join(
        str(h.get(k) or "") for k in ("title", "statement", "test", "success", "segments", "decision", "data")) + " " + block
    out = [c for c, r in RX.items() if r.search(txt)]
    feed = x.get("feed")
    if feed == "loop":
        out.append("desk loop process")
    elif feed == "desk_sessions":
        out.append("desk sessions")
    elif feed == "weekend_mm_runner":
        out.append("weekend MM runner")
    return out or ["none found"]


def block_text(hid: str, lines: list[str]) -> str:
    """The '# Block' comment that heads hid's block in origin's registry (the nearest one above the id's key line)."""
    key = f"  {hid}:"
    for i, ln in enumerate(lines):
        if ln.rstrip() == key or ln.startswith(key + " "):
            j = i - 1
            while j >= 0 and i - j < 5000 and not lines[j].startswith("  # Block"):
                j -= 1
            if j < 0 or not lines[j].startswith("  # Block"):
                return ""
            out = []
            while j < i and lines[j].startswith("  #"):
                out.append(lines[j][3:])
                j += 1
            return " ".join(out)
    return ""


def main() -> dict:
    fr = yaml.safe_load(C.origin_text("research/ledger/forward_reads.yaml"))
    reg_text = C.origin_text("research/hypotheses.yaml")
    reg = yaml.safe_load(reg_text).get("hypotheses", {})
    lines = reg_text.splitlines()
    reads = [x for x in fr["reads"] if x.get("status") in STATUSES]
    rows = []
    for x in reads:
        h = reg.get(x["id"], {}) or {}
        cls = classify(x, h, block_text(x["id"], lines))
        narrow = classify(x, h, "")          # disclosed arm: without the block comment (its 'nothing touched' boilerplate names lake / flow_3s / bn1h)
        rows.append({"id": x["id"], "program": x["program"], "status": x["status"], "feed": x.get("feed"), "loop": x.get("loop"),
                     "read_date": x.get("read_date"), "read_basis": x.get("read_basis"), "quarter": quarter(x.get("read_date")),
                     "p_success_null": x.get("p_success_null"), "classes": cls, "user_decision": sorted(set(cls) & USER),
                     "classes_narrow": narrow, "user_decision_narrow": sorted(set(narrow) & USER),
                     "is_L": x["id"].endswith("-L"), "note": (x.get("note") or "")[:400] if x["status"] == "blocked" else None})
    qs = ["2026", "2027Q1", "2027Q2", "2027Q3", "2027Q4", "2028Q1", "2028Q2", "2028Q3", "2028Q4", "later", "undated"]
    by_class_q: dict = defaultdict(Counter)
    ids_by_class: dict = defaultdict(list)
    for r in rows:
        for c in r["classes"]:
            by_class_q[c][r["quarter"]] += 1
            ids_by_class[c].append((r["id"], str(r["read_date"]) if r["read_date"] else r["read_basis"], r["status"]))
    decisions = []
    for c, _, u in CLASSES:
        if not u or c not in ids_by_class:
            continue
        rs = [r for r in rows if c in r["classes"]]
        dated = sorted(str(r["read_date"]) for r in rs if r["read_date"])
        decisions.append({"class": c, "reads": len(rs), "blocked": sum(r["status"] == "blocked" for r in rs), "earliest_read": dated[0] if dated else None,
                          "latest_read": dated[-1] if dated else None, "programs": sorted({r["program"] for r in rs})[:40]})
    narrow_counts: Counter = Counter()
    narrow_q: dict = defaultdict(Counter)
    narrow_dec = []
    for r in rows:
        for c in r["classes_narrow"]:
            narrow_counts[c] += 1
            narrow_q[c][r["quarter"]] += 1
    for c, _, u in CLASSES:
        rs = [r for r in rows if c in r["classes_narrow"]]
        if u and rs:
            dated = sorted(str(r["read_date"]) for r in rs if r["read_date"])
            narrow_dec.append({"class": c, "reads": len(rs), "blocked": sum(r["status"] == "blocked" for r in rs), "earliest_read": dated[0] if dated else None,
                               "latest_read": dated[-1] if dated else None, "ids": [(r["id"], str(r["read_date"]) if r["read_date"] else r["read_basis"], r["status"]) for r in rs]})
    out = {"narrow_arm": {"class_counts": dict(narrow_counts), "by_class_quarter": {c: dict(v) for c, v in narrow_q.items()},
                          "needs_any_user_decision": sum(bool(r["user_decision_narrow"]) for r in rows), "data_decisions": narrow_dec},
           "ledger_as_of": fr.get("as_of"), "n_reads_total": len(fr["reads"]), "n_in_scope": len(rows), "status_counts": Counter(r["status"] for r in rows),
           "feed_counts": Counter(r["feed"] for r in rows), "quarter_counts": Counter(r["quarter"] for r in rows), "quarters": qs,
           "by_class_quarter": {c: dict(v) for c, v in by_class_q.items()}, "class_counts": {c: sum(v.values()) for c, v in by_class_q.items()},
           "needs_any_user_decision": sum(bool(r["user_decision"]) for r in rows), "data_decisions": decisions,
           "blocked": [r for r in rows if r["status"] == "blocked"], "rows": rows, "ids_by_class": dict(ids_by_class)}
    C.save("d_later22_census.json", out)
    C.log("in scope", len(rows), dict(out["status_counts"]), "needs user decision", out["needs_any_user_decision"])
    for d in decisions:
        C.log(d["class"], d["reads"], "blocked", d["blocked"], d["earliest_read"], d["latest_read"])
    C.log("classes", out["class_counts"])
    C.log("narrow arm", out["narrow_arm"]["class_counts"], "needs user decision", out["narrow_arm"]["needs_any_user_decision"])
    for d in narrow_dec:
        C.log(" narrow", d["class"], d["reads"], "blocked", d["blocked"], d["earliest_read"], d["latest_read"])
    return out


if __name__ == "__main__":
    main()
