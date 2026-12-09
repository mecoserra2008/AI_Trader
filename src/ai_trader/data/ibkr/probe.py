"""Permission probe: which whatToShow x bar size works for which instrument without market-data subscriptions.

Per instrument: qualify, then per whatToShow a short daily request; if that is not refused, a short 5-min request
and the head timestamp (earliest available data). The other bar sizes (1 hour, 1 min) are tested on the first
instrument of each secType only, because IBKR permissions are per exchange/product, not per bar size.
Results -> data/ibkr/permissions.json (resumable: finished instruments are skipped unless --force).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from .cache import Cache
from .client import ADAPTER_VERSION, ReadOnlyIB, redact
from .contracts import UNIVERSE
from .history import STOP_STATUSES, Fetcher

PROBE_DUR = {"1 day": "1 M", "1 hour": "1 W", "5 mins": "2 D", "1 min": "1 D"}

# spread legs first, so the useful answers arrive before any interruption
ORDER = ["GLD", "IAU", "SGOL", "GLDM", "IBIT", "FBTC", "BITB", "ARKB", "XAUUSD", "EURUSD", "USDJPY", "USDTWD",
         "GOOGL", "GOOG", "TSM", "2330_TWSE", "QQQ", "QQQM", "TLT", "VGLT", "IVV", "VOO", "CL_CONT", "BZ_CONT",
         "RB_CONT", "HO_CONT", "GC_CONT", "ES_CONT", "SLV", "IEF", "SOXX", "SOXL", "BRK_B", "BABA", "NVDA", "COIN",
         "9988_SEHK", "ASML_AEB", "NDX", "VIX", "XAUUSD_CFD", "IBIT_CFD", "GOOGL_CFD", "IBUST100", "BTC_PAXOS",
         "ETH_PAXOS"]
assert set(ORDER) == set(UNIVERSE), set(UNIVERSE) ^ set(ORDER)


def _save(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(redact(json.dumps(doc, indent=1, default=str)), encoding="utf-8")
    tmp.replace(path)


def run(conn: ReadOnlyIB, keys: list[str] | None = None, force: bool = False, cache: Cache | None = None,
        log=print) -> dict:
    cache = cache or Cache()
    path = cache.root / "permissions.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    doc.update({"adapter": ADAPTER_VERSION, "port": conn.port, "server_version": conn.server_version,
                "probe_durations": PROBE_DUR})
    res = doc.setdefault("results", {})
    full_done = set(doc.setdefault("full_bar_classes", []))
    f = Fetcher(conn, cache)
    for key in keys or ORDER:
        if key in res and not force and res[key].get("done"):
            continue
        spec = UNIVERSE[key]
        c, q = f.qualify(key, spec)
        entry = {"spec": spec.as_dict(), "qualify": q.as_dict(), "tests": {}, "head": {}}
        if c is not None:
            sid = q.extra["sid"]
            for what in spec.whats:
                t = entry["tests"].setdefault(what, {})
                _, r = f.request(c, sid, what, "1 day", None, PROBE_DUR["1 day"], spec.use_rth, retries=1)
                t["1 day"] = r.as_dict()
                if r.status == "DISCONNECTED":
                    log(f"{key}: disconnected; stopping (resume later)")
                    _save(path, doc)
                    return doc
                if r.status in STOP_STATUSES:
                    continue
                bars = ["5 mins"]
                if spec.sec_type not in full_done:
                    bars += ["1 hour", "1 min"]
                if what == "ADJUSTED_LAST" and spec.sec_type in full_done:
                    bars = []
                for bar in bars:
                    _, rb = f.request(c, sid, what, bar, None, PROBE_DUR[bar], spec.use_rth, retries=1)
                    t[bar] = rb.as_dict()
                if what in (spec.primary_what, "BID_ASK", "MIDPOINT") and what != "ADJUSTED_LAST":
                    entry["head"][what] = f.head(c, sid, what, spec.use_rth).as_dict()
            if any(v.get("1 day", {}).get("status", "").startswith("OK") for v in entry["tests"].values()):
                full_done.add(spec.sec_type)
                doc["full_bar_classes"] = sorted(full_done)
        entry["done"] = True
        entry["ts"] = datetime.now(UTC).isoformat(timespec="seconds")
        res[key] = entry
        doc["generated_at"] = entry["ts"]
        _save(path, doc)
        ok = {w: {b: v["status"] for b, v in t.items()} for w, t in entry["tests"].items()}
        log(f"{key:11s} {q.status:11s} {json.dumps(ok)}  head={ {w: h.get('first', h['status']) for w, h in entry['head'].items()} }")
    doc["requests_sent"] = f.requests
    _save(path, doc)
    return doc


def summary_md(doc: dict) -> str:
    """Markdown matrix: instrument x whatToShow -> daily / 5-min status and earliest head timestamp."""
    short = {"OK": "ok", "OK_DELAYED": "ok(d)", "NO_PERMISSION": "perm", "NOT_SUBSCRIBED": "unsub",
             "NO_DATA": "nodata", "INVALID": "inv", "NO_CONTRACT": "nocontract", "TIMEOUT": "t/o",
             "ERROR": "err", "PACING": "pacing", "SESSION_CONFLICT": "session"}
    lines = ["| key | secType | whatToShow: 1d / 5m / 1h / 1m (earliest) |", "|---|---|---|"]
    for key, e in doc.get("results", {}).items():
        if e["qualify"]["status"] != "OK":
            lines.append(f"| {key} | {e['spec']['sec_type']} | contract: {short.get(e['qualify']['status'], '?')} "
                         f"({e['qualify'].get('code', '')}) |")
            continue
        cells = []
        for what, t in e["tests"].items():
            sts = "/".join(short.get(t[b]["status"], t[b]["status"]) if b in t else "-"
                           for b in ("1 day", "5 mins", "1 hour", "1 min"))
            h = e["head"].get(what, {}).get("first")
            cells.append(f"{what} {sts}" + (f" ({h[:10]})" if h else ""))
        lines.append(f"| {key} | {e['spec']['sec_type']} | {'; '.join(cells)} |")
    return "\n".join(lines)
