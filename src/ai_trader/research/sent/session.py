"""SENT session extractor: the coordinator model codes the headlines in-session, with no API (user decision 2026-12-08).

    uv run python -m ai_trader.research.sent.llm_run queue [--max 25]      # salient pending headlines -> queue/<ts>.json + text
    uv run python -m ai_trader.research.sent.llm_run ingest <tuples.json>   # validate + store the coordinator's tuples
    uv run python -m ai_trader.research.sent.llm_run status

The extractor is the in-session coordinator model (MODEL below), and every batch follows the pinned instruction file
session_prompt_v1.md. The prompt pin (PROMPT_SHA256) is the sha256 of that file with LF line endings. Any edit makes a new
prompt version and starts a new track record.

queue. The run reads the candidates (sent.headlines: desk RSS plus STOCK SCANNER live_news / news_stories, read-only) and
records first observations in the seen ledger. It then keeps the pending, not-yet-extracted headlines that are first seen
within the last 24 h and are SALIENT, meaning at least one of:
  - perp_issuer   maps to one of our Bybit stock perps (title alias, source ticker or STOCK SCANNER issuer link);
  - bybit_symbol  maps to another Bybit symbol we record or trade;
  - crypto_wide   crypto-market wording;
  - reg_hack      regulation, enforcement, lawsuit, sanction or hack wording;
  - multi_source  carried by >= 3 sources.
Items are ranked by salience score minus age in hours / 6, so after a sleep gap the newest salient items come first. At most
25 go into one batch. Pending items older than 24 h are dropped; salient drops (dropped_old) and all drops are counted
(queue file + queue_log.jsonl).

ingest. Input is a JSON list [{"id": <queue id>, "events": [<event>, ...]}] in the sent.llm schema (or {"items": [...]}).
  - Unknown, duplicate or already-done ids are rejected.
  - An event missing a required field, or whose evidence is not a verbatim substring of the headline, is rejected.
  - The other events are clamped and normalised by sent.llm.validate_tuple, and the fixes are recorded.
  - Stored rows carry model "claude-opus-5-5 (in-session)", prompt_version "sent-session-v1", the prompt sha256,
    extracted_ts = ingest time and knowledge_ts = the headline's first-seen time (sent.headlines). The submitted JSON is
    logged verbatim to raw/<date>.jsonl, the ids are marked done, and so are the queue items.
  - forward_from.json is written once, at the first accepted batch: 00:00 UTC the next day.
Forward scoring treats a tuple as available only from its extracted_ts (amendment A1 to block SENTLLM).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from ai_trader.research.sent import llm as L
from ai_trader.research.sent.headlines import SeenLedger, candidates, title_key
from ai_trader.research.sent.llm_run import Lock, done_keys, store_dir, write_chunk

PROMPT_PATH = Path(__file__).with_name("session_prompt_v1.md")
MODEL = "claude-opus-5-5 (in-session)"
PROMPT_VERSION = "sent-session-v1"
EXTRACTOR = "session:claude-opus-5-5@sent-session-v1"
MAX_BATCH = 25
MAX_AGE_H = 24.0
AGE_PER_POINT_H = 6.0
REQUIRED = ("actor", "actor_type", "action", "event_class", "target", "target_type", "polarity", "magnitude", "novelty", "certainty",
            "assets", "scope", "evidence")
CRYPTO_RX = re.compile(r"\b(crypto\w*|bitcoin|ethereum|ether|stablecoins?|blockchain|defi|tokeni[sz]\w*|web3|altcoins?|memecoins?|"
                       r"spot (bitcoin|ether|crypto) etfs?|crypto etfs?|on-?chain|kryptow\w*|cripto\w*)\b", re.I)
REG_HACK_RX = re.compile(r"\b(sec|cftc|doj|fca|mica|regulat\w*|enforcement|lawsuits?|sues?|sued|charged?|indict\w*|fined?|fines|"
                         r"penalt\w*|ban(s|ned)?|sanctions?|probes?|investigat\w*|subpoena\w*|hack(s|ed|ers?)?|exploit(s|ed)?|"
                         r"drain(ed|s)?|stolen|heist|breach)\b", re.I)


def prompt_text() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")


def prompt_sha256() -> str:
    return hashlib.sha256(prompt_text().encode("utf-8")).hexdigest()


PROMPT_SHA256 = prompt_sha256()
_TICKER_TO_PERP = {tk: sym for sym, tk in L.STOCK_PERPS.items()}


@lru_cache(maxsize=1)
def _issuer_tickers() -> dict[int, str]:
    """STOCK SCANNER issuer id -> ticker for the SENT universe (read-only dictionary); {} when unreadable."""
    try:
        from ai_trader.research.sent.gdelt import issuer_map

        m = issuer_map()
        return {int(i): t for i, t in zip(m["issuer_id"], m["ticker"], strict=True)}
    except Exception:  # noqa: BLE001
        return {}


def asset_hints(title: str, tickers: Iterable[str] = (), issuer_ids: Iterable[int] = ()) -> list[str]:
    out: set[str] = set()
    taken: list[tuple[int, int]] = []
    for rx, _eid, _typ, sym in L._STUB_ENTITIES:  # frozen alias table of the Bybit symbols
        for m in re.finditer(rx, title or ""):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            out.add(sym)
    for t in tickers or ():
        t = str(t).upper().lstrip("$")
        for s in (_TICKER_TO_PERP.get(t), f"{t}USDT", f"1000{t}USDT", f"{t}1000USDT"):
            if s and s in L.ASSET_SET:
                out.add(s)
                break
    it = _issuer_tickers() if issuer_ids else {}
    for i in issuer_ids or ():
        tk = it.get(int(i))
        if tk and tk in _TICKER_TO_PERP:
            out.add(_TICKER_TO_PERP[tk])
    return sorted(out)


def salience(title: str, hints: list[str], n_sources: int) -> tuple[float, list[str]]:
    reasons = []
    perp = any(h in L.STOCK_PERPS for h in hints)
    other = any(h not in L.STOCK_PERPS for h in hints)
    cw = bool(CRYPTO_RX.search(title or ""))
    rh = bool(REG_HACK_RX.search(title or ""))
    if perp:
        reasons.append("perp_issuer")
    if other:
        reasons.append("bybit_symbol")
    if cw:
        reasons.append("crypto_wide")
    if rh:
        reasons.append("reg_hack")
    if n_sources >= 3:
        reasons.append("multi_source")
    score = 3 * perp + 2 * other + 2 * cw + 2 * rh + 1 * (n_sources >= 3) + 1 * (rh and (cw or bool(hints)))
    return float(score), reasons


def _merge_hints(items: list[dict]) -> dict[str, dict]:
    by: dict[str, dict] = {}
    for r in items:
        k = title_key(r["title"])
        m = by.setdefault(k, {"tickers": set(), "issuer_ids": set(), "n_sources": 0, "sources": set()})
        m["tickers"].update(r.get("tickers") or [])
        m["issuer_ids"].update(r.get("issuer_ids") or [])
        m["n_sources"] = max(m["n_sources"], int(r.get("n_sources") or 1))
        m["sources"].add(r["source_kind"])
    for m in by.values():
        m["n_sources"] = max(m["n_sources"], len(m["sources"]))
    return by


def queue(now: datetime | None = None, *, store: Path | None = None, max_items: int = MAX_BATCH, max_age_h: float = MAX_AGE_H,
          items: list[dict] | None = None, lookback_h: int = 48) -> dict[str, Any]:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    store = store or store_dir(False)
    with Lock(store / "run.lock"):
        cand = candidates(now, lookback_h) if items is None else items
        heads = SeenLedger(store).observe(cand, now)
        hints = _merge_hints(cand)
        done = done_keys(store, now)
        pending = [h for h in heads if h.key not in done]
        old = [h for h in pending if h.knowledge_ts < now - timedelta(hours=max_age_h)]
        fresh = [h for h in pending if h.knowledge_ts >= now - timedelta(hours=max_age_h)]
        def _sal(h):
            m = hints.get(h.key, {})
            ah = asset_hints(h.title, m.get("tickers", ()), m.get("issuer_ids", ()))
            return ah, *salience(h.title, ah, int(m.get("n_sources", 1)))

        old_sal = [h for h in old if _sal(h)[2]]  # salient items that aged out unextracted (sleep gaps / capacity)
        rows = []
        for h in fresh:
            m = hints.get(h.key, {})
            ah = asset_hints(h.title, m.get("tickers", ()), m.get("issuer_ids", ()))
            sc, why = salience(h.title, ah, int(m.get("n_sources", 1)))
            if not why:
                continue
            age = (now - h.knowledge_ts).total_seconds() / 3600
            rows.append((sc - age / AGE_PER_POINT_H, sc, age, h, ah, why))
        rows.sort(key=lambda r: (-r[0], -r[3].knowledge_ts.timestamp(), r[3].key))
        batch = rows[:max_items]
        qid = now.strftime("%Y%m%dT%H%M%SZ")
        q = {"queue_id": qid, "as_of": now.isoformat(), "model": MODEL, "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256,
             "instructions": "src/ai_trader/research/sent/session_prompt_v1.md", "write_to": f"data/research/sent_llm/inbox/{qid}.json",
             "n_candidates": len(cand), "n_pending_fresh": len(fresh), "n_salient": len(rows), "dropped_old": len(old_sal),
             "dropped_old_all": len(old),
             "dropped_old_by_source": {s: sum(1 for h in old_sal if h.source_kind == s) for s in ("desk", "live_news", "news_stories")},
             "items": [{"id": h.key, "headline": h.title, "source": h.source_kind, "doc_id": h.doc_id, "lang": h.lang,
                        "first_seen": h.knowledge_ts.isoformat(), "source_ts": h.source_ts.isoformat() if h.source_ts else None,
                        "asset_hints": ah, "reasons": why, "score": sc, "age_h": round(age, 2)} for _r, sc, age, h, ah, why in batch]}
        d = store / "queue"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{qid}.json"
        p.write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
        with (store / "queue_log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({k: v for k, v in q.items() if k != "items"} | {"n_items": len(batch)}) + "\n")
        q["path"] = str(p)
        q["text"] = render(q)
        return q


def render(q: dict[str, Any]) -> str:
    head = (f"SENT queue {q['queue_id']}: {len(q['items'])} of {q['n_salient']} salient pending (fresh {q['n_pending_fresh']}, "
            f"dropped > 24 h: {q['dropped_old']}). Follow {q['instructions']} (sha {q['prompt_sha256'][:12]}); write "
            f"[{{id, events}}] to {q['write_to']} then: uv run python -m ai_trader.research.sent.llm_run ingest {q['write_to']}")
    lines = [head]
    for it in q["items"]:
        t = it["first_seen"][11:16]
        hint = ",".join(h.removesuffix("USDT") for h in it["asset_hints"]) or "-"
        lines.append(f"{it['id']} | {it['source'][:5]} | {t} | {hint} | {it['headline']}")
    return "\n".join(lines)


def queue_items(store: Path, now: datetime, days: int = 3) -> dict[str, dict]:
    out: dict[str, dict] = {}
    d = store / "queue"
    if not d.is_dir():
        return out
    lo = (now - timedelta(days=days)).strftime("%Y%m%dT")
    for p in sorted(d.glob("*.json")):
        if p.stem < lo:
            continue
        q = json.loads(p.read_text(encoding="utf-8"))
        for it in q.get("items", []):
            out[it["id"]] = {**it, "_queue": p.name}
    return out


def _mark_queue_done(store: Path, ids: dict[str, str], now: datetime) -> None:
    by_file: dict[str, list[str]] = {}
    qi = queue_items(store, now)
    for k in ids:
        if k in qi:
            by_file.setdefault(qi[k]["_queue"], []).append(k)
    for name, ks in by_file.items():
        p = store / "queue" / name
        q = json.loads(p.read_text(encoding="utf-8"))
        for it in q["items"]:
            if it["id"] in ks:
                it["done_ts"] = now.isoformat()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


def ingest(path: Path, now: datetime | None = None, *, store: Path | None = None) -> dict[str, Any]:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    store = store or store_dir(False)
    raw_bytes = Path(path).read_bytes()
    try:
        sub = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return {"error": f"not valid JSON: {e}"}
    if isinstance(sub, dict):
        sub = sub.get("items")
    if not isinstance(sub, list):
        return {"error": "expected a JSON list of {id, events}"}
    with Lock(store / "run.lock"):
        qi = queue_items(store, now)
        done = done_keys(store, now)
        accepted: dict[str, list[L.ExtractedTuple]] = {}
        rejected: list[dict] = []
        fixes: list[dict] = []
        seen: set[str] = set()
        for e in sub:
            if not isinstance(e, dict) or "id" not in e:
                rejected.append({"id": None, "reason": "entry without id"})
                continue
            k = str(e["id"])
            if k not in qi:
                rejected.append({"id": k, "reason": "unknown id (not in a queue file of the last 3 days)"})
                continue
            if k in done or k in seen:
                rejected.append({"id": k, "reason": "already ingested" if k in done else "duplicate id in file"})
                continue
            evs = e.get("events")
            if not isinstance(evs, list):
                rejected.append({"id": k, "reason": "events is not a list"})
                continue
            seen.add(k)
            title = qi[k]["headline"]
            tl = []
            if len(evs) > 3:
                fixes.append({"id": k, "fix": f"truncated {len(evs)} events to 3"})
            for j, ev in enumerate(evs[:3]):
                if not isinstance(ev, dict):
                    rejected.append({"id": k, "event": j, "reason": "event is not an object"})
                    continue
                miss = [f for f in REQUIRED if f not in ev]
                if miss:
                    rejected.append({"id": k, "event": j, "reason": f"missing fields {miss}"})
                    continue
                t = L.validate_tuple(ev, title)
                if not t.evidence_ok:
                    rejected.append({"id": k, "event": j, "reason": "evidence is not a verbatim substring of the headline"})
                    continue
                if t.fixes:
                    fixes.append({"id": k, "event": j, "fixed": list(t.fixes)})
                tl.append(t)
            accepted[k] = tl
        heads = [L.Headline(key=k, title=qi[k]["headline"], knowledge_ts=datetime.fromisoformat(qi[k]["first_seen"]),
                            source_kind=qi[k]["source"], doc_id=qi[k]["doc_id"], lang=qi[k].get("lang") or "",
                            source_ts=datetime.fromisoformat(qi[k]["source_ts"]) if qi[k].get("source_ts") else None) for k in accepted]
        run_id = "ingest-" + now.strftime("%Y%m%dT%H%M%S")
        n_tup = write_chunk(store, heads, accepted, EXTRACTOR, now, run_id, 0, model=MODEL, prompt_version=PROMPT_VERSION,
                            prompt_sha256=PROMPT_SHA256) if accepted else 0
        _mark_queue_done(store, {k: "" for k in accepted}, now)
        row = {"ts": now.isoformat(), "kind": "session_ingest", "file": str(path), "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
               "model": MODEL, "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "extractor": EXTRACTOR,
               "n_entries": len(sub), "accepted": sorted(accepted), "n_tuples": n_tup, "rejected": rejected, "fixes": fixes,
               "submitted": sub}
        L.log_call(store, row, now)
        ff = store / "forward_from.json"
        started = None
        if accepted and not ff.exists():
            start = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            ff.write_text(json.dumps({"first_live_extraction": now.isoformat(), "forward_from": start.isoformat(), "model": MODEL,
                                      "prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "extractor": EXTRACTOR,
                                      "availability": "extracted_ts (amendment A1)"}, indent=1), encoding="utf-8")
            started = start.isoformat()
        return {"accepted": len(accepted), "relevant": sum(1 for v in accepted.values() if v), "tuples": n_tup,
                "rejected": rejected, "n_fixes": len(fixes), "fixes": fixes[:20], "forward_record_started": started,
                "extracted_ts": now.isoformat()}


def status(now: datetime | None = None, store: Path | None = None) -> dict[str, Any]:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    store = store or store_dir(False)
    ff = store / "forward_from.json"
    per_day: dict[str, int] = {}
    for p in sorted((store / "done").glob("*.jsonl")) if (store / "done").is_dir() else []:
        n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln).get("extractor") == EXTRACTOR)
        if n:
            per_day[p.stem] = n
    last_q = None
    if (store / "queue_log.jsonl").is_file():
        lines = (store / "queue_log.jsonl").read_text(encoding="utf-8").splitlines()
        last_q = json.loads(lines[-1]) if lines else None
    return {"as_of": now.isoformat(), "extractor": EXTRACTOR, "prompt_sha256": PROMPT_SHA256,
            "forward_from": json.loads(ff.read_text(encoding="utf-8")) if ff.is_file() else None, "ingested_per_day": per_day,
            "last_queue": last_q}


__all__ = ["EXTRACTOR", "MAX_BATCH", "MODEL", "PROMPT_SHA256", "PROMPT_VERSION", "asset_hints", "ingest", "prompt_sha256", "queue",
           "queue_items", "render", "salience", "status"]
