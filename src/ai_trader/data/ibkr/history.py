"""Historical-data requests: error classification, paced single requests, and a cache-aware range chunker.

Chunking: intraday/daily ranges are split on a fixed UTC grid (`CHUNKS[bar] = (step, durationStr)`), with the
requested duration a little longer than the step so the chunks overlap (dedup happens in the reader). Fixed grid
ends make older chunks stable file names, so re-runs only re-request the newest (still-open) window.
ADJUSTED_LAST and continuous futures cannot take an explicit end: they are a single end-at-now request.
All times are UTC; requests use formatDate=2 and the "yyyymmdd-hh:mm:ss" (UTC) end format.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from .cache import BAR_SECONDS, Cache, bars_to_frame, floor_end, utc_now
from .client import ReadOnlyIB, redact
from .contracts import Spec
from .pacer import Pacer, weight

# step between chunk ends, durationStr requested per chunk (slightly longer than the step -> overlap, no gaps)
CHUNKS: dict[str, tuple[timedelta, str]] = {
    "1 min": (timedelta(days=1), "2 D"),
    "5 mins": (timedelta(days=7), "8 D"),
    "1 hour": (timedelta(days=28), "1 M"),
    "1 day": (timedelta(days=360), "1 Y"),
}
GRID_EPOCH = datetime(1970, 1, 5, tzinfo=UTC)   # a Monday

INFO_CODES = frozenset({2103, 2104, 2105, 2106, 2107, 2108, 2119, 2157, 2158, 2150, 2100})
DELAYED_CODES = frozenset({10089, 10090, 10167, 10168})
STOP_STATUSES = frozenset({"NO_PERMISSION", "NOT_SUBSCRIBED", "INVALID", "NO_CONTRACT", "SESSION_CONFLICT"})


def classify(errors: list[tuple[int, str]], nbars: int) -> tuple[str, int | None, str]:
    """Map (code, message) errors + bar count to a status: OK, OK_DELAYED, NO_DATA, NO_PERMISSION, NOT_SUBSCRIBED,
    PACING, INVALID, NO_CONTRACT, SESSION_CONFLICT, DISCONNECTED, TIMEOUT, ERROR."""
    errs = [(c, m) for c, m in errors if c not in INFO_CODES]
    if nbars > 0:
        d = next(((c, m) for c, m in errs if c in DELAYED_CODES), None)
        return ("OK_DELAYED", d[0], d[1]) if d else ("OK", None, "")
    for c, m in errs:
        low = m.lower()
        if "pacing violation" in low:
            return "PACING", c, m
        if c == 162 and ("no market data permissions" in low or "permission" in low):
            return "NO_PERMISSION", c, m
        if c == 162 and ("different ip" in low or "trading tws session" in low):
            return "SESSION_CONFLICT", c, m
        if c == 162 and ("returned no data" in low or "no head time stamp" in low or "no data" in low):
            return "NO_DATA", c, m
        if c in (354, 10186, 10197) or "not subscribed" in low:
            return ("SESSION_CONFLICT", c, m) if c == 10197 else ("NOT_SUBSCRIBED", c, m)
        if c in (420, 10091) or "permission" in low:
            return "NO_PERMISSION", c, m
        if c == 200:
            return "NO_CONTRACT", c, m
        if c in (321, 10314, 10285, 10299, 10187) or "invalid" in low or "not supported" in low \
                or "validating" in low or "end date" in low:
            return "INVALID", c, m
        if c in (1100, 1102, 504, 502):
            return "DISCONNECTED", c, m
        if c == 162 and "cancelled" in low:
            return "TIMEOUT", c, m
        if c in DELAYED_CODES:
            continue
        return "ERROR", c, m
    return ("TIMEOUT", None, "no bars and no error (likely request timeout)") if not errs else ("NO_DATA", *errs[0])


def ib_end(t: datetime | None) -> str:
    return "" if t is None else t.astimezone(UTC).strftime("%Y%m%d-%H:%M:%S")


def covering_duration(start: datetime, bar: str, now: datetime | None = None, max_days: int | None = None) -> str:
    """A single durationStr covering [start, now] (used when the end must be 'now')."""
    days = max(1, (((now or utc_now()) - start).days + 2))
    if max_days:
        days = min(days, max_days)
    if bar == "1 day" and days > 365:
        return f"{math.ceil(days / 365)} Y"
    return f"{days} D"


def grid_ends(start: datetime, end: datetime, bar: str) -> list[datetime]:
    """[floor(end) (open chunk), last grid point < end, ... ] down to the first chunk that reaches `start`."""
    step, _ = CHUNKS[bar]
    head = floor_end(end, bar)
    g = GRID_EPOCH + ((head - GRID_EPOCH) // step) * step
    if g >= head:
        g -= step
    out = [head]
    while g > start:
        out.append(g)
        g -= step
    return out


@dataclass
class Result:
    status: str
    code: int | None = None
    msg: str = ""
    n: int = 0
    first: str | None = None
    last: str | None = None
    cached: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {"status": self.status, "n": self.n}
        if self.code is not None:
            d["code"] = self.code
        if self.msg:
            d["msg"] = redact(self.msg)[:240]
        if self.first:
            d["first"], d["last"] = self.first, self.last
        if self.cached:
            d["cached"] = True
        d.update(self.extra)
        return d


class Fetcher:
    def __init__(self, conn: ReadOnlyIB, cache: Cache | None = None, pacer: Pacer | None = None,
                 timeout: float = 120.0) -> None:
        self.conn, self.cache, self.pacer, self.timeout = conn, cache or Cache(), pacer or Pacer(), timeout
        self._errs: list[tuple[int, int, str]] = []
        self.requests = 0
        conn.on_error(self._on_error)

    def _on_error(self, req_id: int, code: int, msg: str, *_: Any) -> None:
        if code not in INFO_CODES:
            self._errs.append((req_id, code, redact(msg)))

    def _take_errors(self) -> list[tuple[int, str]]:
        e, self._errs = [(c, m) for _, c, m in self._errs], []
        return e

    # ---- contracts
    def qualify(self, key: str, spec: Spec):
        """Qualify `spec`; register key -> conid (and the series id) in the cache. Returns (contract | None, Result)."""
        self._take_errors()
        try:
            got = self.conn.qualifyContracts(spec.to_ib())
        except Exception as e:  # noqa: BLE001
            return None, Result("NO_CONTRACT", None, redact(repr(e)))
        c = got[0] if got else None
        errs = self._take_errors()
        if c is None or not getattr(c, "conId", 0):
            st = classify(errs, 0)
            return None, Result("NO_CONTRACT" if st[0] in ("TIMEOUT", "ERROR", "NO_DATA") else st[0], st[1], st[2])
        sid = f"CONTFUT_{spec.symbol}_{spec.exchange}" if spec.sec_type == "CONTFUT" else c.conId
        fields = {k: getattr(c, k) for k in ("secType", "symbol", "exchange", "primaryExchange", "currency",
                                              "localSymbol", "tradingClass", "lastTradeDateOrContractMonth")
                  if getattr(c, k, "")}
        self.cache.register(key, c.conId, fields, sid=sid)
        return c, Result("OK", extra={"conid": c.conId, "sid": str(sid)})

    # ---- single requests
    def head(self, contract, sid: str, what: str, use_rth: bool) -> Result:
        self.pacer.acquire(("head", sid, what, use_rth), sid, 1)
        self._take_errors()
        self.requests += 1
        try:
            ts = self.conn.reqHeadTimeStamp(contract, whatToShow=what, useRTH=use_rth, formatDate=2)
        except Exception as e:  # noqa: BLE001
            return Result("ERROR", None, redact(repr(e)))
        errs = self._take_errors()
        if ts:
            t = pd.Timestamp(ts)
            t = t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)
            return Result("OK", n=1, first=t.isoformat())
        st = classify(errs, 0)
        return Result(*st)

    def request(self, contract, sid: str, what: str, bar: str, end: datetime | None, duration: str,
                use_rth: bool, retries: int = 1) -> tuple[pd.DataFrame | None, Result]:
        key = (sid, what, bar, ib_end(end), duration, use_rth)
        for attempt in range(retries + 1):
            self.pacer.acquire(key, (sid, what), weight(what))
            self._take_errors()
            self.requests += 1
            fetched = utc_now()
            try:
                bars = self.conn.reqHistoricalData(contract, endDateTime=ib_end(end), durationStr=duration,
                                                   barSizeSetting=bar, whatToShow=what, useRTH=use_rth,
                                                   formatDate=2, timeout=self.timeout)
            except Exception as e:  # noqa: BLE001
                bars, self._errs = [], self._errs + [(-1, -1, redact(repr(e)))]
            errs = self._take_errors()
            status, code, msg = classify(errs, len(bars or []))
            if status == "PACING" and attempt < retries:
                self.pacer.penalize(600)
                continue
            if status == "DISCONNECTED" or not self.conn.isConnected():
                return None, Result("DISCONNECTED", code, msg)
            df = bars_to_frame(bars or [], bar, fetched)
            r = Result(status, code, msg, n=len(df))
            if len(df):
                r.first, r.last = df["ts"].min().isoformat(), df["ts"].max().isoformat()
            return df, r
        return None, Result("PACING")

    # ---- ranges (cached)
    def fetch_range(self, contract, sid: str, what: str, bar: str, start: datetime, end: datetime | None = None,
                    use_rth: bool = False, end_must_be_now: bool = False, max_days_now: int | None = None,
                    refresh_hours: float = 12.0) -> dict:
        """Fill the cache for [start, end] and return a summary. Stops at a permission/invalid error."""
        what = what.upper()
        start = start.astimezone(UTC)
        now = utc_now()
        stats = {"sid": sid, "what": what, "bar": bar, "requests": 0, "cached": 0, "bars": 0, "status": "OK"}
        if what == "ADJUSTED_LAST" or end_must_be_now:
            d = self.cache.series_dir(sid, what, bar)
            recent = [p for p in d.glob("now_*.parquet")] if d.is_dir() else []
            for p in recent:
                m = Cache.meta(p)
                if m.get("start", "9") <= start.isoformat() and \
                        (now - datetime.fromisoformat(m["fetched_at"])).total_seconds() < refresh_hours * 3600:
                    stats["cached"] += 1
                    return stats
            dur = covering_duration(start, bar, now, max_days_now)
            df, r = self.request(contract, sid, what, bar, None, dur, use_rth)
            stats["requests"] += 1
            if df is not None and r.status in ("OK", "OK_DELAYED"):
                self.cache.put(self.cache.chunk_path(sid, what, bar, None, dur, now), df,
                               {"status": r.status, "duration": dur, "start": start.isoformat(),
                                "fetched_at": now.isoformat(), "use_rth": use_rth})
                stats["bars"] += len(df)
            stats["status"] = r.status
            stats["first"] = r.first
            return stats
        _, dur = CHUNKS[bar]
        empties = 0
        for i, e in enumerate(grid_ends(start, end or now, bar)):
            path = self.cache.chunk_path(sid, what, bar, e, dur)
            if i > 0 and self.cache.has(path):
                stats["cached"] += 1
                empties = 0 if Cache.meta(path).get("n", 1) else empties + 1
            else:
                df, r = self.request(contract, sid, what, bar, e, dur, use_rth)
                stats["requests"] += 1
                if df is None or r.status in STOP_STATUSES or r.status == "PACING":
                    stats["status"] = r.status
                    stats["msg"] = r.msg
                    break
                complete = e <= now - timedelta(seconds=BAR_SECONDS[bar])
                if r.status in ("OK", "OK_DELAYED", "NO_DATA") and (len(df) or i > 0):
                    self.cache.put(path, df, {"status": r.status, "n": len(df), "end": e.isoformat(),
                                              "duration": dur, "fetched_at": now.isoformat(),
                                              "complete": complete, "use_rth": use_rth})
                stats["bars"] += len(df)
                empties = 0 if len(df) else empties + 1
            if empties >= 4:   # past the head of the data
                stats["status"] = "EXHAUSTED"
                break
        return stats
