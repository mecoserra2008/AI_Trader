"""SENTAUD loaders and the deterministic replay of the sentiment card's label (read-only).

Replay: the card is ai_trader.desk.sentiment.build_sentiment, whose label is trend(hourly_panel(all_items(store, as_of)))
per ticker. Here the RSS store is read once; for a time t the rows of the day files t - 8 .. t days are converted exactly
as all_items converts them and passed to the live hourly_panel / trend (imported, not copied). The premise checks the
replay against every archived card.
"""

from __future__ import annotations

import glob
import json
import math
import re
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.desk import sentiment as S

from . import common as C


# ============================================================================ desk archive
def snapshot_dirs(until: datetime = C.AS_OF) -> list[Path]:
    out = []
    for d in sorted(C.DESK.glob("2026-*/*")):
        if d.is_dir() and re.fullmatch(r"\d{4}", d.name) and (d / "sentiment.json").is_file():
            out.append(d)
    res = []
    for d in out:
        a = snap_as_of(d)
        if a is not None and a < until:
            res.append(d)
    return res


def snap_as_of(d: Path) -> datetime | None:
    try:
        return C.ts(json.loads((d / "sentiment.json").read_text(encoding="utf-8"))["as_of"])
    except Exception:  # noqa: BLE001
        return None


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def snapshots(until: datetime = C.AS_OF) -> list[dict]:
    """[{dir, as_of, sent}] in as_of order (sentiment.json loaded; news.json read on demand)."""
    rows = []
    for d in snapshot_dirs(until):
        s = read_json(d / "sentiment.json")
        if s is None:
            continue
        rows.append({"dir": d, "as_of": C.ts(s["as_of"]), "sent": s})
    rows.sort(key=lambda r: r["as_of"])
    return rows


# ============================================================================ RSS store
class Store:
    """The RSS headline store, read once. rows_by_file[date] = all_items-style dicts of that day file."""

    def __init__(self, root: Path = C.NEWS):
        self.raw: list[dict] = []
        self.rows_by_file: dict[date, list[dict]] = {}
        for p in sorted(root.glob("*.jsonl")):
            try:
                fd = date.fromisoformat(p.stem)
            except ValueError:
                continue
            rows = []
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                r["_file"] = fd
                self.raw.append(r)
                rows.append({"id": "news:" + r["h"], "kind": "news", "source": f"rss:{r['feed']}", "sub": None,
                             "created_ts": r.get("pub_ts") or r["seen_ts"], "seen_ts": r["seen_ts"], "tickers": r.get("tickers", []),
                             "tone": r.get("tone", 0.0)})
            self.rows_by_file[fd] = rows
        # vectorised view for window counts: per ticker, sorted creation hours and seen times (ms)
        self.by_ticker: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        acc: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for r in self.raw:
            st = C.ts(r["seen_ts"])
            ct = min(C.ts(r.get("pub_ts") or r["seen_ts"]), st)
            for tk in r.get("tickers", []):
                acc[tk].append((int(ct.timestamp() * 1000), int(st.timestamp() * 1000)))
        for tk, v in acc.items():
            a = np.array(sorted(v), np.int64)
            self.by_ticker[tk] = (a[:, 0], a[:, 1])

    def items_for(self, t: datetime, days: int = 8) -> list[dict]:
        """all_items(store, t, days) without the reddit part (no reddit file exists): the day files t - days .. t."""
        out: list[dict] = []
        for k in range(days, -1, -1):
            out += self.rows_by_file.get((t - timedelta(days=k)).date(), [])
        return out

    def count(self, tk: str, lo: datetime, hi: datetime, grace: timedelta = C.GRACE, cut: datetime = C.AS_OF) -> int:
        """Items naming tk with creation time (min(pub, seen)) in [lo, hi) and seen_ts <= min(hi + grace, cut)."""
        v = self.by_ticker.get(tk)
        if v is None:
            return 0
        ct, st = v
        a, b = int(lo.timestamp() * 1000), int(hi.timestamp() * 1000)
        lim = int(min(hi + grace, cut).timestamp() * 1000)
        i0, i1 = np.searchsorted(ct, a, "left"), np.searchsorted(ct, b, "left")
        return int(np.sum(st[i0:i1] <= lim))


def collected_since() -> datetime | None:
    s = read_json(C.STORE / "status.json") or {}
    return C.ts(s.get("collected_since"))


def replay_labels(store: Store, t: datetime, tickers, since: datetime | None) -> dict[str, dict]:
    """The live card's per-ticker trend at t (sentiment.build_sentiment's rows without the key / status fields)."""
    items = store.items_for(t)
    seen = [C.ts(r["seen_ts"]) for r in items if C.ts(r["seen_ts"]) <= t]
    sn = min(since, t) if since is not None else (min(seen) if seen else None)
    panel = S.hourly_panel(items, t)
    return {tk: S.trend(panel.get(tk, {}), t, sn) for tk in tickers}


def alt_trend(cells: dict, as_of: datetime, since: datetime | None, step_h: int, k_max: int, min_base: int) -> dict:
    """D-SENT-1 alternative baselines on the live panel: recent = the card's 6 complete hours; baseline = the same hours
    shifted back k x step_h hours (k = 1..k_max), hours at or after the first full collection hour."""
    end = C.floor_hour(as_of)
    rec = [end - timedelta(hours=k) for k in range(C.RECENT_H, 0, -1)]
    first_full = C.floor_hour(since) + C.H if since is not None else None
    base = [h - timedelta(hours=k * step_h) for k in range(1, k_max + 1) for h in rec]
    if first_full is not None:
        rec_ok = all(h >= first_full for h in rec)
        base = [h for h in base if h >= first_full]
    else:
        rec_ok = True
    if not rec_ok or len(base) < min_base:
        return {"z": None, "trend": "insufficient", "n_base": len(base)}
    x = lambda h: math.log1p(cells.get(h, {}).get("mentions", 0))  # noqa: E731
    xb = np.array([x(h) for h in base])
    sd = float(np.std(xb, ddof=1)) if len(xb) > 1 else 0.0
    if not sd > 0:
        return {"z": None, "trend": "flat", "n_base": len(base)}
    z = (float(np.mean([x(h) for h in rec])) - float(np.mean(xb))) / sd
    return {"z": z, "trend": "rising" if z >= 1 else ("falling" if z <= -1 else "flat"), "n_base": len(base)}


# ============================================================================ collector evidence
def parse_collect_log(path: Path = C.COLLECT_LOG) -> list[dict]:
    """desk_collect.log passes: [{ts, new, feed_errors}] (error lines '  news <feed>: ...' belong to the next pass line)."""
    out, errs = [], 0
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(\S+\+00:00) news \+(\d+)", ln)
        if m:
            out.append({"ts": C.ts(m.group(1)), "new": int(m.group(2)), "feed_errors": errs})
            errs = 0
        elif re.match(r"^\s+news \S+: ", ln):
            errs += 1
    return out


def evidence_hours(store: Store, snaps: list[dict], polls: list[dict], cut: datetime = C.AS_OF) -> set[datetime]:
    """Hours with evidence that the RSS collector polled: a desk_collect.log pass, an item seen, or an archived card's
    last_collect (the log is block-buffered and lossy, so none of the three alone is complete)."""
    hs = {C.floor_hour(p["ts"]) for p in polls}
    hs |= {C.floor_hour(C.ts(r["seen_ts"])) for r in store.raw}
    for s in snaps:
        lc = C.ts(s["sent"].get("last_collect"))
        if lc is not None:
            hs.add(C.floor_hour(lc))
    return {h for h in hs if h < cut}


# ============================================================================ SENT LLM tuples and challenge cards
def tuples():
    import polars as pl

    fs = sorted(glob.glob(str(C.TUPLES / "*" / "*.parquet")))
    if not fs:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed")


def tuples_as_card(t_all, as_of: datetime, hours: int = 72):
    """challenge.Data.tuples(as_of): day directories as_of - 0 .. hours // 24 + 1 days; knowledge_ts in (as_of - hours,
    as_of]; unique (doc_id, k), first kept. t_all must carry a `_dir` column (the partition date)."""
    import polars as pl

    dirs = [(as_of - timedelta(days=k)).date().isoformat() for k in range(hours // 24 + 2)]
    t = t_all.filter(pl.col("_dir").is_in(dirs))
    if t.height == 0:
        return None
    return (t.filter((pl.col("knowledge_ts") <= as_of) & (pl.col("knowledge_ts") > as_of - timedelta(hours=hours)))
            .unique(["doc_id", "k"], keep="first", maintain_order=True))


def tuples_with_dir():
    import polars as pl

    fr = []
    for d in sorted(C.TUPLES.glob("*")):
        for f in sorted(d.glob("*.parquet")):
            fr.append(pl.read_parquet(f).with_columns(pl.lit(d.name).alias("_dir"), pl.lit(f.name).alias("_file")))
    return pl.concat(fr, how="diagonal_relaxed") if fr else pl.DataFrame()


def cards(until: datetime = C.AS_OF) -> list[dict]:
    out = []
    for p in sorted(C.CARDS.glob("2026*.json")):
        d = read_json(p)
        if not d or "cards" not in d:
            continue
        a = C.ts(d.get("as_of"))
        if a is None or a >= until:
            continue
        out.append({"file": p.name, "as_of": a, "cards": d["cards"]})
    return out


def norm_title(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def utc_day(t: datetime) -> str:
    return t.astimezone(UTC).date().isoformat()
