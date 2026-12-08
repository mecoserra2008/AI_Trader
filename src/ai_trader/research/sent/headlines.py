"""SENT-LLM headline sources (point in time, read-only) and the first-seen ledger.

Sources (no X / Twitter / Facebook / FinancialJuice):
  desk          our own RSS collector (ai_trader.desk.news): data/research/sentiment/news/<seen date>.jsonl; first seen = seen_ts.
  live_news     STOCK SCANNER normalized/live_news/date=*/part-*.parquet (publisher RSS / Polygon; all languages).
  news_stories  STOCK SCANNER normalized/news_stories/year_month=*/{d,p}-<yyyymmdd>.parquet (GDELT-clustered stories), English
                only and only if issuer-linked, tagged crypto (theme 37) or regulation (theme 14), or carried by >= 3 sources.
The STOCK SCANNER folder is the user's separate project: these readers open its parquet files with pyarrow (column
projection) and never import its code, run its processes, read its config or write anything there.

Point in time. knowledge_ts of a headline = max(the source's own first-seen stamp, the time THIS system first observed it)
(desk: seen_ts; live_news: its knowledge_ts column; news_stories: first_ts), so a headline is never dated before we could
have read it. The first observation is recorded once per dedup key in <store>/seen/<UTC date>.jsonl and never rewritten.
The extraction time (recorded with each tuple) is always >= knowledge_ts; knowledge_ts is never replaced by it.

Dedup key = sha1 of the normalised title (case-folded, punctuation and whitespace collapsed)[:16]: the same headline from
several sources is extracted once; its knowledge_ts is the earliest observation.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ai_trader.research.sent.gdelt import SCANNER, _assert_read_only
from ai_trader.research.sent.llm import Headline

ROOT = Path(__file__).resolve().parents[4]
DESK_NEWS = ROOT / "data" / "research" / "sentiment" / "news"
NORM = SCANNER / "normalized"
LANG_EN = 10
THEME_CRYPTO, THEME_REG = 37, 14
MIN_TITLE = 12
PRIORITY = {"desk": 0, "live_news": 1, "news_stories": 2}


def norm_title(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "").casefold()
    t = re.sub(r"[^\w$%]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def title_key(t: str) -> str:
    return hashlib.sha1(norm_title(t).encode("utf-8")).hexdigest()[:16]


def _ts(v) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.astimezone(UTC) if v.tzinfo else v.replace(tzinfo=UTC)
    try:
        import pandas as pd

        if isinstance(v, pd.Timestamp):
            if pd.isna(v):
                return None
            return v.to_pydatetime().astimezone(UTC)
    except ImportError:
        pass
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return d.astimezone(UTC) if d.tzinfo else d.replace(tzinfo=UTC)
    except ValueError:
        return None


def _days(as_of: datetime, lookback_h: int) -> list[str]:
    n = lookback_h // 24 + 1
    return [(as_of - timedelta(days=k)).date().isoformat() for k in range(n, -1, -1)]


# ====================================================================== raw candidate readers (dicts)

def desk_items(as_of: datetime, lookback_h: int = 48, base: Path = DESK_NEWS) -> list[dict]:
    out = []
    for d in _days(as_of, lookback_h):
        p = base / f"{d}.jsonl"
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            seen = _ts(r.get("seen_ts"))
            if not r.get("title") or seen is None or seen > as_of or seen < as_of - timedelta(hours=lookback_h):
                continue
            out.append({"source_kind": "desk", "doc_id": f"desk:{r.get('feed')}:{r.get('h')}", "title": r["title"], "lang": "en",
                        "source_seen": seen, "source_ts": _ts(r.get("pub_ts")), "url": r.get("link") or "",
                        "tickers": list(r.get("tickers") or []), "n_sources": 1})
    return out


def live_news_items(as_of: datetime, lookback_h: int = 48, base: Path = NORM / "live_news") -> list[dict]:
    import pyarrow.parquet as pq

    out = []
    cols = ["item_id", "source_id", "title", "url", "language", "source_ts", "knowledge_ts", "tickers"]
    for d in _days(as_of, lookback_h):
        for f in sorted(glob.glob(os.path.join(base, f"date={d}", "*.parquet"))):
            try:
                t = pq.read_table(f, columns=cols).to_pylist()
            except Exception:  # noqa: BLE001
                continue
            for r in t:
                k = _ts(r.get("knowledge_ts"))
                if not r.get("title") or k is None or k > as_of or k < as_of - timedelta(hours=lookback_h):
                    continue
                out.append({"source_kind": "live_news", "doc_id": f"live_news:{r.get('source_id')}:{r.get('item_id')}", "title": r["title"],
                            "lang": r.get("language") or "", "source_seen": k, "source_ts": _ts(r.get("source_ts")), "url": r.get("url") or "",
                            "tickers": list(r.get("tickers") or []), "n_sources": 1})
    return out


def news_story_items(as_of: datetime, lookback_h: int = 48, base: Path = NORM / "news_stories", min_sources: int = 3) -> list[dict]:
    import numpy as np
    import pyarrow.parquet as pq

    out = []
    seen_ids: set[int] = set()
    bits = (np.int64(1) << THEME_CRYPTO) | (np.int64(1) << THEME_REG)
    cols = ["story_id", "title", "lang_id", "first_ts", "n_sources", "issuer_ids", "theme_mask", "urls"]
    for d in _days(as_of, lookback_h):
        ym, ymd = d[:7], d.replace("-", "")
        for kind in ("d", "p"):
            f = base / f"year_month={ym}" / f"{kind}-{ymd}.parquet"
            if not f.is_file():
                continue
            try:
                t = pq.read_table(f, columns=cols, filters=[("lang_id", "=", LANG_EN)]).to_pandas()
            except Exception:  # noqa: BLE001
                continue
            if t.empty:
                continue
            tm = t["theme_mask"].fillna(0).astype("int64").to_numpy()
            keep = (t["issuer_ids"].map(lambda v: v is not None and len(v) > 0).to_numpy() | ((tm & bits) != 0)
                    | (t["n_sources"].fillna(0).to_numpy() >= min_sources))
            for r in t[keep].itertuples(index=False):
                sid = int(r.story_id)
                if sid in seen_ids:
                    continue
                ft = _ts(r.first_ts)
                if not r.title or ft is None or ft > as_of or ft < as_of - timedelta(hours=lookback_h):
                    continue
                seen_ids.add(sid)
                urls = list(r.urls) if r.urls is not None else []
                out.append({"source_kind": "news_stories", "doc_id": f"news_stories:{sid}", "title": r.title, "lang": "en",
                            "source_seen": ft, "source_ts": ft, "url": urls[0] if urls else "", "n_sources": int(r.n_sources or 1),
                            "issuer_ids": [int(x) for x in (r.issuer_ids if r.issuer_ids is not None else [])], "tickers": []})
    return out


def candidates(as_of: datetime, lookback_h: int = 48, sources: Iterable[str] = ("desk", "live_news", "news_stories")) -> list[dict]:
    fn = {"desk": desk_items, "live_news": live_news_items, "news_stories": news_story_items}
    out: list[dict] = []
    for s in sources:
        out += fn[s](as_of, lookback_h)
    return [r for r in out if len((r.get("title") or "").strip()) >= MIN_TITLE]


# ====================================================================== first-seen ledger

class SeenLedger:
    """key -> first observation (append-only jsonl per UTC day). Never rewritten."""

    def __init__(self, store: Path, horizon_days: int = 4):
        self.dir = store / "seen"
        _assert_read_only(self.dir)
        self.horizon_days = horizon_days

    def load(self, as_of: datetime) -> dict[str, dict]:
        rows: dict[str, dict] = {}
        for k in range(self.horizon_days, -1, -1):
            p = self.dir / f"{(as_of - timedelta(days=k)).date().isoformat()}.jsonl"
            if not p.is_file():
                continue
            for ln in p.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                rows.setdefault(r["key"], r)
        return rows

    def observe(self, items: list[dict], now: datetime) -> list[Headline]:
        """Record unseen keys at `now`; return every candidate's Headline (knowledge_ts = max(source first-seen, our first
        observation)), one per key (the earliest source)."""
        known = self.load(now)
        new_rows = []
        by_key: dict[str, dict] = {}
        for r in sorted(items, key=lambda r: (r["source_seen"], PRIORITY.get(r["source_kind"], 9))):
            k = title_key(r["title"])
            if k in by_key:
                continue
            by_key[k] = r
            if k not in known:
                row = {"key": k, "observed_ts": now.isoformat(), "source_seen": r["source_seen"].isoformat(),
                       "source_kind": r["source_kind"], "doc_id": r["doc_id"]}
                known[k] = row
                new_rows.append(row)
        if new_rows:
            self.dir.mkdir(parents=True, exist_ok=True)
            with (self.dir / f"{now.date().isoformat()}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                for row in new_rows:
                    f.write(json.dumps(row) + "\n")
        out = []
        for k, r in by_key.items():
            obs = _ts(known[k]["observed_ts"])
            src = _ts(known[k]["source_seen"]) or r["source_seen"]
            kts = max(src, obs) if obs else src
            out.append(Headline(key=k, title=r["title"].strip(), knowledge_ts=kts, source_kind=r["source_kind"], doc_id=r["doc_id"],
                                lang=r.get("lang") or "", source_ts=r.get("source_ts"), observed_ts=obs, url=r.get("url") or ""))
        return out


__all__ = ["SeenLedger", "candidates", "desk_items", "live_news_items", "news_story_items", "norm_title", "title_key"]
