"""TSX collector: idempotently extend the SPCX / TSLA research history (Bybit public perps + yfinance cash bars).

    uv run python scripts/ops/tsx_collect.py [--no-yahoo] [--no-bybit]

Every file under data/research/tsx/raw/ is extended from its last stored bar; re-running is harmless (overlapping bars are
replaced by their latest closed version). Yahoo keeps only ~60 days of 5m and ~30 days of 1m bars, so running this at least
once a week (daily is the plan) lets the intraday cash history accumulate forward. A lock file prevents two overlapping runs.
Public market data only: no keys, no orders. Never SPY / SPYUSDT.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ai_trader.research.tsx import data as D  # noqa: E402

LOCK = D.BASE / "collect.lock"


def main(argv: list[str]) -> int:
    D.BASE.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 3600:
        print(f"another tsx_collect run holds {LOCK} (age < 1 h); skipping")
        return 0
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    try:
        log = D.fetch(bybit="--no-bybit" not in argv, yahoo="--no-yahoo" not in argv)
    finally:
        LOCK.unlink(missing_ok=True)
    print(json.dumps({"run_ts": log["run_ts"], "yahoo_errors": log.get("yahoo_errors", []), "yahoo_empty_chunks": log.get("yahoo_empty_chunks", [])}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
