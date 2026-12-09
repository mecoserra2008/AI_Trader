"""CLI for the read-only IBKR historical-data adapter.

    uv run python -m ai_trader.data.ibkr ports                     # which localhost API ports are open
    uv run python -m ai_trader.data.ibkr probe [--keys GLD IBIT] [--force]
    uv run python -m ai_trader.data.ibkr pull [--months 6]        # SPREADS3 plan (probe first)
    uv run python -m ai_trader.data.ibkr fetch IBIT BID_ASK "5 mins" --start 2026-11-01
    uv run python -m ai_trader.data.ibkr summary                   # permissions matrix as Markdown
    uv run python -m ai_trader.data.ibkr wait --hours 3 [--then probe,pull]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime

from . import probe as probe_mod
from . import pull as pull_mod
from .cache import Cache
from .client import PORTS, connect, find_port, log_run, port_open
from .contracts import get
from .history import Fetcher


def _log(msg: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S}Z {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai_trader.data.ibkr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ports")
    p = sub.add_parser("probe")
    p.add_argument("--keys", nargs="*")
    p.add_argument("--force", action="store_true")
    p.add_argument("--port", type=int)
    p = sub.add_parser("pull")
    p.add_argument("--keys", nargs="*")
    p.add_argument("--months", type=int, default=6)
    p.add_argument("--budget-gb", type=float, default=3.0)
    p.add_argument("--port", type=int)
    p = sub.add_parser("fetch")
    p.add_argument("key")
    p.add_argument("what")
    p.add_argument("bar")
    p.add_argument("--start", required=True)
    p.add_argument("--port", type=int)
    sub.add_parser("summary")
    p = sub.add_parser("wait")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--every", type=float, default=60.0)
    p.add_argument("--then", default="")
    a = ap.parse_args(argv)

    if a.cmd == "ports":
        for port in PORTS:
            print(port, "open" if port_open(port) else "closed")
        return 0
    if a.cmd == "summary":
        pp = Cache().root / "permissions.json"
        print(probe_mod.summary_md(json.loads(pp.read_text(encoding="utf-8"))) if pp.is_file() else "no probe yet")
        return 0
    if a.cmd == "wait":
        end = time.monotonic() + a.hours * 3600
        while (port := find_port()) is None:
            if time.monotonic() > end:
                _log("no API port opened")
                return 2
            time.sleep(a.every)
        _log(f"API port {port} open")
        steps = [s for s in a.then.split(",") if s]
        for s in steps:
            main([s, "--port", str(port)])
        return 0

    for k in ([a.key] if a.cmd == "fetch" else (a.keys or [])):
        get(k)   # refuse unknown keys and the SPY family before touching the API
    conn = connect(getattr(a, "port", None))
    _log(f"connected read-only on port {conn.port} (server {conn.server_version}); blocked {len(conn.blocked)} methods")
    try:
        if a.cmd == "probe":
            log_run(Cache().root, conn, "probe")
            probe_mod.run(conn, a.keys, a.force, log=_log)
        elif a.cmd == "pull":
            pull_mod.run(conn, a.keys, months=a.months, budget_gb=a.budget_gb, log=_log)
        elif a.cmd == "fetch":
            spec = get(a.key)
            f = Fetcher(conn)
            c, q = f.qualify(a.key, spec)
            if c is None:
                _log(f"{a.key}: {q.as_dict()}")
                return 1
            start = datetime.fromisoformat(a.start)
            start = start.replace(tzinfo=UTC) if start.tzinfo is None else start
            st = f.fetch_range(c, q.extra["sid"], a.what, a.bar, start, use_rth=spec.use_rth,
                               end_must_be_now=spec.end_must_be_now or a.bar == "1 day")
            log_run(Cache().root, conn, "fetch", key=a.key, what=a.what, bar=a.bar)
            _log(json.dumps(st, default=str))
    finally:
        conn.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
