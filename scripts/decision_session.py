"""Phase-4 decision session CLI (paper only): prepare a packet, record Claude's decisions, report the scorecard.

    PYTHONIOENCODING=utf-8 uv run python scripts/decision_session.py prepare [--as-of ISO] [--symbols ...] [--pipeline-test]
    PYTHONIOENCODING=utf-8 uv run python scripts/decision_session.py prepare --dry-run --out SCRATCH_DIR
    PYTHONIOENCODING=utf-8 uv run python scripts/decision_session.py decide --session S20261114-1200 --file decisions.json
    PYTHONIOENCODING=utf-8 uv run python scripts/decision_session.py decide --session S... --take shk-SOLU="reason" --skip trd-BTCU="reason" [--close ID="reason"]
    PYTHONIOENCODING=utf-8 uv run python scripts/decision_session.py status [--record] [--no-dedup]

Sessions run at 00/04/08/12/16/20 UTC (the main session schedules them; nothing here loops). Decisions are refused after
as_of + 30 min. `--pipeline-test` (prepare) marks a replay session that uses the separate `pipeline_test` paper book and is
excluded from the scorecard; only such sessions may be decided with `--simulate-at`. `--dry-run --out DIR` (prepare)
builds the packet a real session would get now without touching data/: sessions and journal under DIR, the paper book
advanced on a copy in DIR/paper_book, no stop-cap / edge / monitor writes, rule exits listed but not sent, no bias
shadow. See src/ai_trader/agent/decision.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_trader.agent.decision import Paths, RefusedError, decide, load_decisions, prepare, status
from ai_trader.core.time import utc


def _pairs(xs: list[str] | None, flag: str) -> list[tuple[str, str]]:
    out = []
    for x in xs or []:
        if "=" not in x:
            raise SystemExit(f"{flag} expects ID=\"reason\", got {x!r}")
        k, v = x.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def _bias_shadow(session_dir: Path) -> None:
    """BIAS stage 2: the shadow graded bias gate (research.bias_shadow) reads the finished session and writes only under
    data/research/biases/shadow/. Read-only for the session; a failure is reported on stderr and never breaks it."""
    try:
        from ai_trader.research.bias_shadow import hook

        hook(session_dir)
    except Exception as e:  # noqa: BLE001
        print(f"bias shadow skipped: {type(e).__name__}: {e}", file=sys.stderr)


def dry_paths(out: Path) -> Paths:
    """Scratch paths for a dry run: sessions / journal under `out`, a copy of the real paper book, every other input
    (kill switch, live-network lines, stop cap, edge posterior, trend monitor latch) read from the real locations."""
    import shutil

    real = Paths.default()
    out = out.resolve()
    book = out / "paper_book"
    if book.exists():
        shutil.rmtree(book)
    if real.book.is_dir():
        shutil.copytree(real.book, book)
    else:
        book.mkdir(parents=True)
    return Paths(out / "sessions", book, real.kill, real.live_nn, real.stop_cap, journal=out / "journal", edge=real.edge, trend=real.trend)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="build data/sessions/<id>/PACKET.md as of now (or --as-of)")
    p.add_argument("--as-of", default=None, help="ISO time (default now); a real session must be decidable within 30 min")
    p.add_argument("--symbols", nargs="*", default=None)
    p.add_argument("--pipeline-test", action="store_true", help="replay / test session: separate book, excluded from the scorecard")
    p.add_argument("--dry-run", action="store_true", help="build the packet without touching data/ (needs --out)")
    p.add_argument("--out", type=Path, default=None, help="--dry-run: scratch folder for the session, journal and the book copy")
    d = sub.add_parser("decide", help="validate and execute Claude's decisions for one session")
    d.add_argument("--session", required=True)
    d.add_argument("--file", type=Path, default=None, help="decisions.json")
    d.add_argument("--take", nargs="*", default=None, metavar='ID="reason"')
    d.add_argument("--skip", nargs="*", default=None, metavar='ID="reason"')
    d.add_argument("--close", nargs="*", default=None, metavar='POSITION="reason"')
    d.add_argument("--simulate-at", default=None, help="pipeline_test sessions only: the simulated decision time")
    s = sub.add_parser("status", help="book, scorecard, H-AI1/H-AI2 running stats, stop posterior")
    s.add_argument("--record", action="store_true", help="record verdicts once the registered minimum samples are reached")
    s.add_argument("--no-dedup", action="store_true", help="scorecard ALL / RULE per candidate (the pre-2026-12-26 numbers)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "prepare":
            if a.out is not None and not a.dry_run:
                raise SystemExit("--out is only for --dry-run")
            if a.dry_run and a.out is None:
                raise SystemExit("--dry-run needs --out SCRATCH_DIR")
            out = prepare(utc(a.as_of) if a.as_of else None, symbols=a.symbols, pipeline_test=a.pipeline_test,
                          paths=dry_paths(a.out) if a.dry_run else None, dry_run=a.dry_run)
            print((out / "PACKET.md").read_text(encoding="utf-8"))
            print(f"-> {out}")
            if not a.dry_run:
                _bias_shadow(out)
        elif a.cmd == "decide":
            if a.file:
                doc, raw = load_decisions(a.file)
            else:
                doc = {"decisions": [{"candidate_id": k, "action": "take", "reason": v} for k, v in _pairs(a.take, "--take")]
                       + [{"candidate_id": k, "action": "skip", "reason": v} for k, v in _pairs(a.skip, "--skip")],
                       "close": [{"position_id": k, "reason": v} for k, v in _pairs(a.close, "--close")]}
                raw = json.dumps(doc)
            r = decide(a.session, doc, simulate_at=utc(a.simulate_at) if a.simulate_at else None, raw=raw)
            print(json.dumps(r, indent=1))
        else:
            print(status(record=a.record, dedup=not a.no_dedup))
    except RefusedError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
