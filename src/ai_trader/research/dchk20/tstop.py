"""D-TSTOP-CENSUS (DCHK20 exact check, descriptive): which plan time stops (intent context.time_stop_h) the desk writes, on
which trades / sleeves and venues, and how those trades end.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk20.tstop
      -> data/research/dchk20/d_tstop_census.json

Read only: data/journal/live*/<day>/{risk_decision,order,position_update}.jsonl (risk decisions carry the full intent; the
watchdog journals a time stop as a position_update with kind 'time_stop'; closes as action 'closed' with exit_kind, repeated
by the reconciler, de-duplicated by trade id), data/sessions (text scan for time_stop_h) and data/exec (text scan). No P&L,
balance, equity, notional, wallet or margin figure is copied out; R (r_net) is kept per closed trade only.
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter

from . import common as C

J = C.ROOT / "data" / "journal"


def _lines(pattern: str):
    for f in sorted(glob.glob(str(J / pattern), recursive=True)):
        parts = f.replace(os.sep, "/").split("/")
        with open(f, encoding="utf-8") as h:          # read only
            for ln in h:
                try:
                    yield parts[-3], parts[-2], json.loads(ln)
                except json.JSONDecodeError:
                    continue


def _kind(intent: dict, iid: str) -> str:
    ctx = intent.get("context") or {}
    s = " ".join(str(x) for x in (intent.get("strategy"), ctx.get("strategy"), ctx.get("sleeve"), iid, (ctx.get("reason") or "")[:200]) if x).lower()
    if any(k in s for k in ("tsm", "trend", "tsmom", "donch", "breakout", "voltf")):
        return "trend"
    if any(k in s for k in ("mm", "market mak", "fade", "revert", "mean-rev")):
        return "mean-reversion / mm"
    return "other"


def run() -> dict:
    intents: dict = {}
    for src, day, j in _lines("live*/*/risk_decision.jsonl"):
        it = j.get("intent") or {}
        d = j.get("decision") or {}
        iid = d.get("intent_id") or it.get("id") or it.get("intent_id")
        if not iid:
            continue
        ctx = it.get("context") or {}
        rec = intents.setdefault(iid, {"intent_id": iid, "journal": src, "day": day, "symbol": d.get("symbol") or it.get("symbol"),
                                       "side": d.get("side") or it.get("side"), "environment": j.get("environment"),
                                       "time_stop_h": ctx.get("time_stop_h"), "kind": _kind(it, iid), "decisions": [],
                                       "packet_version": ctx.get("packet_version"), "prompt_version": ctx.get("prompt_version")})
        rec["decisions"].append(d.get("decision"))
        if ctx.get("time_stop_h") is not None:
            rec["time_stop_h"] = ctx.get("time_stop_h")
    entries: dict = {}
    for src, day, j in _lines("live*/*/order.jsonl"):
        if j.get("action") == "entry_done" and j.get("intent_id"):
            entries[j["intent_id"]] = {"trade_id": j.get("trade_id"), "first_fill_ms": j.get("first_fill_ms"), "journal": src}
    closed: dict = {}
    tstops: dict = {}
    for src, day, j in _lines("live*/*/position_update.jsonl"):
        a = j.get("action") or j.get("kind")
        if a == "closed" and j.get("trade_id"):
            closed.setdefault(j["trade_id"], {"intent_id": j.get("intent_id"), "exit_kind": j.get("exit_kind"), "opened_ms": j.get("opened_ms"),
                                              "closed_ms": j.get("closed_ms"), "r_net": j.get("r_net"), "journal": src})
        if (j.get("kind") == "time_stop" or a == "time_stop") and j.get("trade_id"):
            tstops[j["trade_id"]] = {"ok": j.get("ok"), "now_ms": j.get("now_ms"), "day": day}
    by_intent_closed = {v["intent_id"]: (k, v) for k, v in closed.items() if v.get("intent_id")}
    rows = []
    for iid, r in intents.items():
        acc = "accept" in r["decisions"]
        e = entries.get(iid)
        tid = e["trade_id"] if e else None
        cl = closed.get(tid) if tid else None
        if cl is None and iid in by_intent_closed:
            tid, cl = by_intent_closed[iid]
        hold = (cl["closed_ms"] - cl["opened_ms"]) / 3.6e6 if cl and cl.get("closed_ms") and cl.get("opened_ms") else None
        ts = tstops.get(tid) if tid else None
        if cl is None:
            end = "not filled / rejected" if not (acc and e) else "open or unknown"
        elif ts and ts.get("ok"):
            end = "time stop"
        else:
            end = str(cl.get("exit_kind") or "unknown")
        rows.append({**{k: r[k] for k in ("intent_id", "journal", "day", "symbol", "side", "environment", "time_stop_h", "kind", "packet_version")},
                     "accepted": acc, "filled": bool(e), "trade_id": tid, "end": end, "hold_h": hold,
                     "hold_over_tstop": (hold / r["time_stop_h"]) if hold is not None and r["time_stop_h"] else None,
                     "r_net": cl.get("r_net") if cl else None, "time_stop_event": ts})
    rows.sort(key=lambda x: (x["day"], x["intent_id"]))
    ts_rows = [x for x in rows if x["time_stop_h"] is not None]
    tab = Counter((x["time_stop_h"], x["kind"], x["environment"]) for x in ts_rows)
    ends = Counter((x["time_stop_h"], x["end"]) for x in rows if x["filled"])
    sess_hits = [p for p in glob.glob(str(C.ROOT / "data" / "sessions" / "**" / "*.json*"), recursive=True)
                 if "time_stop_h" in open(p, encoding="utf-8", errors="replace").read()]
    exec_hits = [p for p in glob.glob(str(C.ROOT / "data" / "exec" / "**" / "*.json*"), recursive=True)
                 if os.path.getsize(p) < 50_000_000 and "time_stop_h" in open(p, encoding="utf-8", errors="replace").read()]
    res = {"intents": len(rows), "with_time_stop": len(ts_rows), "without_time_stop": len(rows) - len(ts_rows),
           "by_value_kind_env": [{"time_stop_h": k[0], "kind": k[1], "environment": k[2], "n": n} for k, n in sorted(tab.items(), key=lambda z: str(z))],
           "value_counts": {str(k): n for k, n in Counter(x["time_stop_h"] for x in ts_rows).items()},
           "filled_ends": [{"time_stop_h": k[0], "end": k[1], "n": n} for k, n in sorted(ends.items(), key=lambda z: str(z))],
           "filled": sum(x["filled"] for x in rows), "filled_with_tstop": sum(x["filled"] for x in ts_rows),
           "time_stop_events": tstops, "binding_time_stops": sum(1 for x in rows if x["end"] == "time stop"),
           "sessions_files_with_time_stop_h": len(sess_hits), "exec_files_with_time_stop_h": len(exec_hits),
           "closed_trades_distinct": len(closed), "rows": rows}
    C.save("d_tstop_census.json", res)
    C.log("intents", len(rows), "with tstop", len(ts_rows), res["value_counts"], "binding", res["binding_time_stops"])
    return res


if __name__ == "__main__":
    run()
