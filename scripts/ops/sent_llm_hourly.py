"""SENT-LLM API pass (DISABLED by default: user decision 2026-12-08, no API). The live extractor is the in-session coordinator:
`python -m ai_trader.research.sent.llm_run queue` / `ingest <file>` (sent.session). This script now only runs the stub
(--dry-run) or, on an explicit --api opt-in, the old Haiku path below.

    python scripts/ops/sent_llm_hourly.py --api           # Haiku API path, explicit opt-in only (needs ANTHROPIC_API_KEY)
    python scripts/ops/sent_llm_hourly.py                 # refuses (exit 2) and points to the in-session queue / ingest
    python scripts/ops/sent_llm_hourly.py --dry-run       # deterministic stub, writes data/research/sent_llm_dryrun/ only
    python scripts/ops/sent_llm_hourly.py --check-key     # prints {"anthropic_api_key_present": true|false}, nothing else

Model claude-haiku-4-5-20251001, prompt sent-llm-v1 (src/ai_trader/research/sent/llm.py). Hard daily budget (default 3M input
tokens incl. cache reads, 1M output tokens per UTC day); a refused call stops the pass and the rest waits for the next day.
The key is read at runtime through ai_trader.core.config (.env); it is never printed or logged. Research only: no orders,
no live code, no desk contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ai_trader.research.sent import llm as L  # noqa: E402
from ai_trader.research.sent import llm_run as R  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sent_llm_hourly")
    ap.add_argument("--dry-run", action="store_true", help="deterministic stub, separate store, no network")
    ap.add_argument("--api", action="store_true", help="explicit opt-in to the Anthropic API path (disabled by user decision 2026-12-08)")
    ap.add_argument("--check-key", action="store_true")
    ap.add_argument("--max-headlines", type=int, default=None)
    ap.add_argument("--lookback-h", type=int, default=48)
    ap.add_argument("--budget-input", type=int, default=L.DEFAULT_DAILY_INPUT)
    ap.add_argument("--budget-output", type=int, default=L.DEFAULT_DAILY_OUTPUT)
    ap.add_argument("--sources", nargs="+", default=["desk", "live_news", "news_stories"])
    ap.add_argument("--as-of", default=None, help="ISO time (tests / replays of the dry run only)")
    ap.add_argument("--no-score", action="store_true", help="skip the forward status refresh")
    a = ap.parse_args(argv)

    if a.check_key:
        from ai_trader.core.config import load, secret

        load()
        print(json.dumps({"anthropic_api_key_present": secret("ANTHROPIC_API_KEY") is not None}))
        return 0
    as_of = datetime.fromisoformat(a.as_of).astimezone(UTC) if a.as_of else None
    if as_of is not None and not a.dry_run:
        print("--as-of is only allowed with --dry-run (the live store is forward-only)", file=sys.stderr)
        return 2
    if a.dry_run:
        transport = L.StubTransport()
    elif not a.api:
        print(L.API_DISABLED_MSG, file=sys.stderr)
        return 2
    else:
        transport = L.HTTPTransport.from_env(allow_api=True)
        if transport is None:
            print("set ANTHROPIC_API_KEY in .env (SENT-LLM idle; --dry-run runs the deterministic stub)")
            if not a.no_score:
                from ai_trader.research.sent import llm_forward as F

                F.write_status(datetime.now(UTC), note="waiting for ANTHROPIC_API_KEY")
            return 0
    s = R.run_once(as_of, transport=transport, dry_run=a.dry_run, max_headlines=a.max_headlines, lookback_h=a.lookback_h,
                   sources=a.sources, budget_input=a.budget_input, budget_output=a.budget_output)
    print(json.dumps(s, indent=1, default=str))
    if not a.dry_run and not a.no_score:
        from ai_trader.research.sent import llm_forward as F

        st = F.run()
        print(json.dumps({"forward": [{k: t.get(k) for k in ("hypothesis", "status", "n", "need", "t")} for t in st["tests"]]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
