"""SENT-LLM runner: one idempotent pass = observe new headlines -> extract the pending ones newest first -> store tuples.

    python -m ai_trader.research.sent.llm_run queue | ingest <file> | status   # LIVE path since 2026-12-08: in-session
                                                                              # extraction by the coordinator (sent.session)
    summary = run_once(transport=HTTPTransport.from_env(allow_api=True))   # API path, disabled unless explicitly opted in
    summary = run_once(transport=StubTransport(), dry_run=True)       # deterministic stub (data/research/sent_llm_dryrun/)

Idempotent: a headline key is extracted once (<store>/done/<date>.jsonl); a rerun only picks up keys not yet done. Partial
progress is written after every chunk, so a budget stop, an API failure or a killed process loses at most one chunk.
Pending headlines older than the lookback (48 h) expire unprocessed (counted). A lock file prevents concurrent runs.

Store layout (git-ignored):
  raw/<date>.jsonl        every API call (request hash, model, prompt version + sha256, usage, latency, user message, raw JSON)
  seen/<date>.jsonl       first observation per headline key (point in time)
  done/<date>.jsonl       key -> extracted_ts, n_tuples, extractor
  tuples/<date>/part-*.parquet   one row per tuple (plus the headline metadata), date = extraction date
  budget/<date>.json      token / cost ledger per UTC day
  runs.jsonl              one summary per run
  forward_from.json       written once, at the first successful non-dry-run extraction (starts the forward record)
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_trader.research.sent import llm as L
from ai_trader.research.sent.headlines import ROOT, SeenLedger, candidates

CHUNK = 200  # headlines per persisted chunk (5 calls at BATCH = 40)
TUPLE_COLS = ["key", "doc_id", "source_kind", "title", "lang", "url", "source_ts", "observed_ts", "knowledge_ts", "extracted_ts",
              "extractor", "model", "prompt_version", "prompt_sha256", "k", "actor", "actor_type", "action", "cameo_root",
              "event_class", "target", "target_type", "polarity", "magnitude", "novelty", "certainty", "assets", "scope",
              "evidence", "evidence_ok", "fixes"]


def store_dir(dry_run: bool = False) -> Path:
    return ROOT / "data" / "research" / ("sent_llm_dryrun" if dry_run else "sent_llm")


class Lock:
    def __init__(self, path: Path, stale_s: float = 7200):
        self.path, self.stale_s, self.fd = path, stale_s, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and time.time() - self.path.stat().st_mtime > self.stale_s:
            self.path.unlink(missing_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f"another SENT-LLM run holds {self.path}") from None
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
        self.path.unlink(missing_ok=True)


def done_keys(store: Path, as_of: datetime, days: int = 4) -> set[str]:
    out: set[str] = set()
    for k in range(days, -1, -1):
        p = store / "done" / f"{(as_of - timedelta(days=k)).date().isoformat()}.jsonl"
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    out.add(json.loads(ln)["key"])
    return out


def _iso(d: datetime | None) -> str | None:
    return d.astimezone(UTC).isoformat() if d else None


def write_chunk(store: Path, heads: list[L.Headline], res: dict[str, list[L.ExtractedTuple]], extractor: str, now: datetime,
                run_id: str, n: int, *, model: str = L.MODEL, prompt_version: str = L.PROMPT_VERSION,
                prompt_sha256: str = L.PROMPT_SHA256) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    done = []
    for h in heads:
        if h.key not in res:
            continue
        if h.knowledge_ts > now:
            raise ValueError(f"headline {h.key} known at {h.knowledge_ts} after extraction time {now}")
        tl = res[h.key]
        done.append({"key": h.key, "extracted_ts": now.isoformat(), "knowledge_ts": h.knowledge_ts.isoformat(), "n_tuples": len(tl),
                     "extractor": extractor, "doc_id": h.doc_id})
        for k, t in enumerate(tl):
            rows.append({"key": h.key, "doc_id": h.doc_id, "source_kind": h.source_kind, "title": h.title, "lang": h.lang, "url": h.url,
                         "source_ts": h.source_ts, "observed_ts": h.observed_ts, "knowledge_ts": h.knowledge_ts, "extracted_ts": now,
                         "extractor": extractor, "model": model, "prompt_version": prompt_version, "prompt_sha256": prompt_sha256,
                         "k": k, "actor": t.actor, "actor_type": t.actor_type, "action": t.action, "cameo_root": t.cameo_root,
                         "event_class": t.event_class, "target": t.target, "target_type": t.target_type, "polarity": t.polarity,
                         "magnitude": t.magnitude, "novelty": t.novelty, "certainty": t.certainty, "assets": list(t.assets),
                         "scope": t.scope, "evidence": t.evidence, "evidence_ok": t.evidence_ok, "fixes": list(t.fixes)})
    if rows:
        ts = pa.timestamp("us", tz="UTC")
        schema = pa.schema([("key", pa.string()), ("doc_id", pa.string()), ("source_kind", pa.string()), ("title", pa.string()),
                            ("lang", pa.string()), ("url", pa.string()), ("source_ts", ts), ("observed_ts", ts), ("knowledge_ts", ts),
                            ("extracted_ts", ts), ("extractor", pa.string()), ("model", pa.string()), ("prompt_version", pa.string()),
                            ("prompt_sha256", pa.string()), ("k", pa.int16()), ("actor", pa.string()), ("actor_type", pa.string()),
                            ("action", pa.string()), ("cameo_root", pa.string()), ("event_class", pa.string()), ("target", pa.string()),
                            ("target_type", pa.string()), ("polarity", pa.float64()), ("magnitude", pa.float64()),
                            ("novelty", pa.float64()), ("certainty", pa.float64()), ("assets", pa.list_(pa.string())),
                            ("scope", pa.string()), ("evidence", pa.string()), ("evidence_ok", pa.bool_()), ("fixes", pa.list_(pa.string()))])
        d = store / "tuples" / now.date().isoformat()
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), d / f"part-{run_id}-{n:03d}.parquet")
    if done:
        (store / "done").mkdir(parents=True, exist_ok=True)
        with (store / "done" / f"{now.date().isoformat()}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            for r in done:
                f.write(json.dumps(r) + "\n")
    return len(rows)


def load_tuples(store: Path, start: datetime, end: datetime, extractor: str | None = None, prompt_sha256: str | None = None):
    """Tuples with start <= knowledge_ts < end (pandas). Extraction dates scanned from start - 4 days on (extraction >= knowledge)."""
    import pandas as pd

    parts = []
    base = store / "tuples"
    if base.is_dir():
        lo = (start - timedelta(days=4)).date().isoformat()
        for d in sorted(base.iterdir()):
            if d.is_dir() and d.name >= lo:
                parts += sorted(d.glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=TUPLE_COLS)
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df[(df["knowledge_ts"] >= pd.Timestamp(start)) & (df["knowledge_ts"] < pd.Timestamp(end))]
    if extractor:
        df = df[df["extractor"] == extractor]
    if prompt_sha256:
        df = df[df["prompt_sha256"] == prompt_sha256]
    return df.reset_index(drop=True)


def run_once(as_of: datetime | None = None, *, transport: L.Transport, dry_run: bool = False, store: Path | None = None,
             max_headlines: int | None = None, lookback_h: int = 48, sources: Iterable[str] = ("desk", "live_news", "news_stories"),
             budget_input: int = L.DEFAULT_DAILY_INPUT, budget_output: int = L.DEFAULT_DAILY_OUTPUT, items: list[dict] | None = None,
             clock: Callable[[], datetime] | None = None, log=print) -> dict:
    clock = clock or (lambda: datetime.now(UTC))
    now = (as_of or clock()).astimezone(UTC)
    store = store or store_dir(dry_run)
    if not dry_run and isinstance(transport, L.StubTransport):
        raise ValueError("the stub never writes into the live store: use dry_run=True")
    run_id = now.strftime("%Y%m%dT%H%M%S")
    with Lock(store / "run.lock"):
        cand = candidates(now, lookback_h, sources) if items is None else items
        heads = SeenLedger(store).observe(cand, now)
        done = done_keys(store, now)
        pending = [h for h in heads if h.key not in done]
        expired = [h for h in pending if h.knowledge_ts < now - timedelta(hours=lookback_h)]
        gone = {h.key for h in expired}
        pending = [h for h in pending if h.key not in gone]
        pending.sort(key=lambda h: (h.knowledge_ts, h.source_ts or h.knowledge_ts), reverse=True)  # newest first
        if max_headlines is not None:
            pending = pending[:max_headlines]
        ex = L.LLMTupleExtractor(transport, store, L.DailyBudget(store, budget_input, budget_output, clock=lambda: now),
                                 clock=lambda: now)
        n_done = n_tup = 0
        stop = None
        for c, k in enumerate(range(0, len(pending), CHUNK)):
            chunk = pending[k: k + CHUNK]
            try:
                res = ex.extract_batch(chunk)
            except L.BudgetExhausted as e:
                res = getattr(e, "partial", {})
                stop = str(e)
            n_tup += write_chunk(store, chunk, res, ex.version, now, run_id, c)
            n_done += len(res)
            if stop:
                break
        u = ex.budget.used()
        summary = {"run_id": run_id, "as_of": now.isoformat(), "dry_run": dry_run, "extractor": ex.version, "prompt_sha256": L.PROMPT_SHA256,
                   "candidates": len(cand), "unique": len(heads), "pending": len(pending), "expired": len(expired), "extracted": n_done,
                   "tuples": n_tup, "stop": stop, "stats": ex.stats, "budget_today": u,
                   "by_source": {s: sum(1 for h in pending if h.source_kind == s) for s in ("desk", "live_news", "news_stories")}}
        with (store / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(summary, default=str) + "\n")
        ff = store / "forward_from.json"
        if not dry_run and n_done > 0 and ex.stats["calls"] > 0 and not ff.exists():
            start = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            ff.write_text(json.dumps({"first_live_extraction": now.isoformat(), "forward_from": start.isoformat(), "model": L.MODEL,
                                      "prompt_version": L.PROMPT_VERSION, "prompt_sha256": L.PROMPT_SHA256,
                                      "extractor": ex.version}, indent=1), encoding="utf-8")
            log(f"SENT-LLM forward record starts {start.isoformat()} ({ex.version})")
        return summary


def main(argv: list[str] | None = None) -> int:
    """In-session extraction (user decision 2026-12-08: no API). `queue` lists salient pending headlines for the coordinator,
    `ingest` stores the tuples it wrote (sent.session)."""
    import argparse

    from ai_trader.research.sent import session as SS

    ap = argparse.ArgumentParser(prog="sent.llm_run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue", help="write data/research/sent_llm/queue/<ts>.json and print the batch")
    q.add_argument("--max", type=int, default=SS.MAX_BATCH)
    q.add_argument("--max-age-h", type=float, default=SS.MAX_AGE_H)
    i = sub.add_parser("ingest", help="validate and store the tuples JSON written for a queue batch")
    i.add_argument("file")
    sub.add_parser("status", help="pending / done counts and the forward record start")
    a = ap.parse_args(argv)
    if a.cmd == "queue":
        out = SS.queue(max_items=a.max, max_age_h=a.max_age_h)
        print(out["text"])
    elif a.cmd == "ingest":
        r = SS.ingest(Path(a.file))
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1, default=str))
        return 0 if not r.get("error") else 1
    else:
        print(json.dumps(SS.status(), indent=1, default=str))
    return 0


__all__ = ["CHUNK", "TUPLE_COLS", "done_keys", "load_tuples", "main", "run_once", "store_dir", "write_chunk"]


if __name__ == "__main__":
    raise SystemExit(main())
