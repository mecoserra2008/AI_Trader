"""Pull plans: what SPREADS3 (spread program, phase A) needs most from IBKR.

  1. daily, max history: TRADES + ADJUSTED_LAST for stocks/ETFs, MIDPOINT for FX/metals, TRADES for continuous
     futures (one end-at-now request each);
  2. 5-min MIDPOINT + BID_ASK for the last month on every leg;
  3. the same extended to `months` (default 6) on the thin legs whose spread edge is priced off stale last prices.
Only (instrument, whatToShow) pairs the probe marked OK are requested. Stops if data/ibkr exceeds `budget_gb`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .cache import Cache
from .client import ReadOnlyIB, log_run
from .contracts import UNIVERSE
from .history import Fetcher

SPREADS3 = ["GLD", "IAU", "SGOL", "GLDM", "IBIT", "FBTC", "BITB", "ARKB", "GOOGL", "GOOG", "TSM", "2330_TWSE",
            "USDTWD", "QQQ", "QQQM", "TLT", "VGLT", "IVV", "VOO", "CL_CONT", "BZ_CONT", "RB_CONT", "HO_CONT",
            "XAUUSD"]
THIN_LEGS = ["IBIT", "FBTC", "BITB", "ARKB", "GLD", "IAU", "SGOL", "GLDM", "XAUUSD"]
DAILY_WHATS = {"STK": ("TRADES", "ADJUSTED_LAST"), "CASH": ("MIDPOINT",), "CMDTY": ("MIDPOINT",),
               "CONTFUT": ("TRADES",), "CFD": ("MIDPOINT",), "IND": ("TRADES",), "CRYPTO": ("AGGTRADES",)}
INTRADAY_WHATS = ("MIDPOINT", "BID_ASK")


def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.is_dir() else 0.0


def _ok(perm: dict, key: str, what: str, bar: str = "1 day") -> bool:
    if not perm:
        return True   # no probe yet: try, the fetcher stops at the first refusal
    t = perm.get("results", {}).get(key, {}).get("tests", {}).get(what, {})
    return t.get(bar, t.get("1 day", {})).get("status", "").startswith("OK")


def _earliest(perm: dict, key: str, what: str) -> datetime:
    e = perm.get("results", {}).get(key, {}).get("head", {})
    h = (e.get(what) or e.get("TRADES") or e.get("MIDPOINT") or {}).get("first")
    return datetime.fromisoformat(h) if h else datetime(1990, 1, 1, tzinfo=UTC)


def jobs(perm: dict, keys: list[str], thin: list[str], months: int, now: datetime | None = None) -> list[dict]:
    now = now or datetime.now(UTC)
    out = []
    for k in keys:
        s = UNIVERSE[k]
        for w in DAILY_WHATS.get(s.sec_type, ()):
            if _ok(perm, k, w):
                out.append({"key": k, "what": w, "bar": "1 day", "start": _earliest(perm, k, w), "now": True})
    for horizon, ks in ((30, keys), (int(months * 30.5), thin)):
        for k in ks:
            s = UNIVERSE[k]
            for w in INTRADAY_WHATS:
                if w in s.whats and _ok(perm, k, w, "5 mins"):
                    out.append({"key": k, "what": w, "bar": "5 mins",
                                "start": max(now - timedelta(days=horizon), _earliest(perm, k, w)),
                                "now": s.end_must_be_now})
    return out


def run(conn: ReadOnlyIB, keys: list[str] | None = None, thin: list[str] | None = None, months: int = 6,
        budget_gb: float = 3.0, cache: Cache | None = None, log=print) -> list[dict]:
    cache = cache or Cache()
    pp = cache.root / "permissions.json"
    perm = json.loads(pp.read_text(encoding="utf-8")) if pp.is_file() else {}
    f = Fetcher(conn, cache)
    done: list[dict] = []
    qualified: dict[str, tuple] = {}
    for j in jobs(perm, keys or SPREADS3, thin if thin is not None else THIN_LEGS, months):
        if dir_size_gb(cache.root) > budget_gb:
            log(f"budget {budget_gb} GB reached; stopping")
            break
        k = j["key"]
        if k not in qualified:
            c, q = f.qualify(k, UNIVERSE[k])
            qualified[k] = (c, q.extra.get("sid"))
        c, sid = qualified[k]
        if c is None:
            continue
        spec = UNIVERSE[k]
        st = f.fetch_range(c, sid, j["what"], j["bar"], j["start"], use_rth=spec.use_rth, end_must_be_now=j["now"],
                           max_days_now=None if j["bar"] == "1 day" else int(months * 30.5))
        st["key"] = k
        done.append(st)
        log(f"{k:10s} {j['what']:13s} {j['bar']:7s} {st['status']:10s} req={st['requests']} cached={st['cached']} "
            f"bars={st['bars']}")
        if st["status"] == "DISCONNECTED":
            break
    log_run(cache.root, conn, "pull", jobs=len(done), requests=f.requests, size_gb=round(dir_size_gb(cache.root), 4))
    return done
