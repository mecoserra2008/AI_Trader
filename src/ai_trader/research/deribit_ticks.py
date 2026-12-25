"""Deribit BTC/ETH option trades, tick level with aggressor side -> one zstd parquet per UTC day (research only, public API).

Why: history.deribit.com serves option trades for a rolling ~25-month window only (nothing before ~2024-11-21 when this was
written, 2026-12-25), and our stored history (data/research/options*) is hourly aggregates without the aggressor side.
Tick prints with direction are what a markout / passive-execution study needs (OPTW2 item 10). Approved by the user
2026-12-25 ("Sim"), spec as in the OPTW2 dry run: ~15 M trades, ~300 MB.

Source: history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time (kind option, count 1000, sorting asc), paged
by time inside each UTC day, deduplicated by trade_id. Raw JSON is never written; a day is held in memory, written once,
atomically (temp + rename), and recorded in that currency's manifest.json. An empty day is never marked done.

Layout: data/research/deribit_ticks/{btc,eth}/YYYY-MM-DD.parquet + {btc,eth}/manifest.json (git-ignored; never the lake;
data/research/options* is never touched).
Columns (same as data/research/opx/raw/opt plus trade_id and tick_direction):
  ts (ms), trade_id, instrument, exp_ms (08:00 UTC settlement), K, cp (+1 call / -1 put), price (coin per option),
  mark (coin), iv (%), index (USD), side (+1 aggressor buy / -1 aggressor sell), amount (contracts), block, combo, liq,
  tick_direction.

Guards (checked before every day): dataset <= 1.0 GB, free disk >= 20 GB, data/lake <= storage.budget_gb. Pacing >= 0.25 s.
HTTP 429: at most two short retries when Retry-After <= 10 s, otherwise stop (a quota reply is never waited out).
Order: oldest days first (the window front drops about a day a day); only completed UTC days (< today).

    python -m ai_trader.research.deribit_ticks run [--start 2024-11-21] [--end YYYY-MM-DD] [--currencies BTC,ETH]
    python -m ai_trader.research.deribit_ticks status
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "deribit_ticks"
URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
MIN_INTERVAL = 0.25
DATASET_GB = 1.0
FREE_GB = 20.0
DEFAULT_START = "2024-11-21"
CURRENCIES = ("BTC", "ETH")
MONTHS = {m: i + 1 for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"))}

_last_req = [0.0]
N_REQ = [0]


class Stop(RuntimeError):
    """Quota / rate-limit reply or a budget breach: stop the run, resume later by day."""


def _get(params: dict, tries: int = 6) -> dict:
    q = URL + "?" + urllib.parse.urlencode(params)
    wait, n429 = 1.0, 0
    for i in range(tries):
        dt = time.time() - _last_req[0]
        if dt < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - dt)
        _last_req[0] = time.time()
        N_REQ[0] += 1
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers={"User-Agent": "ai-trader-research"}), timeout=40) as r:
                return json.loads(r.read())["result"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                n429 += 1
                ra = e.headers.get("Retry-After")
                try:
                    ra_s = float(ra) if ra is not None else 5.0
                except ValueError:
                    ra_s = 1e9
                if n429 > 2 or ra_s > 10:
                    raise Stop(f"HTTP 429 (Retry-After {ra}); stopping instead of waiting it out") from e
                time.sleep(ra_s)
                continue
            if e.code not in (500, 502, 503, 504) or i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if i == tries - 1:
                raise
        time.sleep(wait)
        wait = min(wait * 2, 30)
    raise RuntimeError("unreachable")


def parse_instrument(name: str, currency: str) -> tuple[int, float, int] | None:
    """'BTC-29MAR24-15000-P' -> (expiry ms at 08:00 UTC, 15000.0, -1); None for other prefixes / non-standard names."""
    p = name.split("-")
    if len(p) != 4 or p[0] != currency or p[3] not in ("C", "P"):
        return None
    e = p[1]
    try:
        d = datetime(2000 + int(e[-2:]), MONTHS[e[-5:-2]], int(e[:-5]), 8, tzinfo=UTC)
        k = float(p[2].replace("d", "."))
    except (KeyError, ValueError):
        return None
    return int(d.timestamp() * 1000), k, 1 if p[3] == "C" else -1


def fetch_day(d: date, currency: str) -> list[dict]:
    """All option trades of `currency` with timestamp in [d 00:00, d+1 00:00) UTC, deduplicated by trade_id."""
    s = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
    e = s + 86_400_000 - 1
    seen, out, cur = set(), [], s
    while cur <= e:
        r = _get({"currency": currency, "kind": "option", "start_timestamp": cur, "end_timestamp": e,
                  "count": 1000, "sorting": "asc"})
        tr = r.get("trades", [])
        new = [t for t in tr if t["trade_id"] not in seen]
        for t in new:
            seen.add(t["trade_id"])
        out.extend(new)
        if not r.get("has_more") or not tr:
            break
        last = tr[-1]["timestamp"]
        cur = last if new else last + 1  # a full page inside one millisecond would loop forever: step past it
    return out


def to_frame(trades: list[dict], currency: str) -> pl.DataFrame:
    rows = []
    for t in trades:
        pi = parse_instrument(t["instrument_name"], currency)
        if pi is None:
            continue
        rows.append({
            "ts": int(t["timestamp"]), "trade_id": str(t["trade_id"]), "instrument": t["instrument_name"],
            "exp_ms": pi[0], "K": pi[1], "cp": pi[2], "price": float(t["price"]),
            "mark": float(t.get("mark_price") or float("nan")), "iv": float(t.get("iv") or float("nan")),
            "index": float(t.get("index_price") or float("nan")),
            "side": 1 if t.get("direction") == "buy" else -1, "amount": float(t.get("amount") or 0.0),
            "block": bool(t.get("block_trade_id")), "combo": bool(t.get("combo_id") or t.get("combo_trade_id")),
            "liq": bool(t.get("liquidation")), "tick_direction": int(t.get("tick_direction", -1)),
        })
    schema = {"ts": pl.Int64, "trade_id": pl.Utf8, "instrument": pl.Utf8, "exp_ms": pl.Int64, "K": pl.Float64,
              "cp": pl.Int8, "price": pl.Float64, "mark": pl.Float64, "iv": pl.Float64, "index": pl.Float64,
              "side": pl.Int8, "amount": pl.Float64, "block": pl.Boolean, "combo": pl.Boolean, "liq": pl.Boolean,
              "tick_direction": pl.Int8}
    return pl.DataFrame(rows, schema=schema).sort("ts")


def cur_dir(currency: str) -> Path:
    if currency not in CURRENCIES:
        raise ValueError(currency)
    return OUT / currency.lower()


def manifest(currency: str) -> dict:
    f = cur_dir(currency) / "manifest.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _dir_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0


def _lake_budget_gb() -> float:
    try:
        import yaml

        return float(yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))["storage"]["budget_gb"])
    except Exception:  # noqa: BLE001
        return 50.0


def check_budget(lake_budget: float) -> None:
    ds = _dir_gb(OUT)
    free = shutil.disk_usage(ROOT).free / 1e9
    lake = _dir_gb(ROOT / "data" / "lake")
    if ds > DATASET_GB:
        raise Stop(f"dataset {ds:.2f} GB > {DATASET_GB} GB")
    if free < FREE_GB:
        raise Stop(f"free disk {free:.1f} GB < {FREE_GB} GB")
    if lake > lake_budget:
        raise Stop(f"lake {lake:.1f} GB > budget {lake_budget} GB")


def download_day(d: date, currency: str, log=print) -> dict | None:
    out = cur_dir(currency)
    out.mkdir(parents=True, exist_ok=True)
    key = d.isoformat()
    if key in manifest(currency):
        return None
    t0, r0 = time.time(), N_REQ[0]
    df = to_frame(fetch_day(d, currency), currency)
    if df.height == 0:
        log(f"{currency} {key}: 0 trades (not marked done)")
        return None
    f = out / f"{key}.parquet"
    tmp = out / f".{key}.parquet.tmp"
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, f)
    rec = {"n": df.height, "bytes": f.stat().st_size, "req": N_REQ[0] - r0, "first_ts": int(df["ts"][0]),
           "last_ts": int(df["ts"][-1]), "written": datetime.now(UTC).isoformat(timespec="seconds")}
    man = manifest(currency)
    man[key] = rec
    mtmp = out / ".manifest.json.tmp"
    mtmp.write_text(json.dumps(man, indent=1))
    os.replace(mtmp, out / "manifest.json")
    log(f"{currency} {key}: {df.height} trades, {rec['bytes'] / 1e6:.2f} MB, {rec['req']} req, {time.time() - t0:.0f}s")
    return rec


def run(start: str = DEFAULT_START, end: str | None = None, currencies: tuple[str, ...] = CURRENCIES, log=print) -> int:
    """Oldest day first; for each day every currency. Only completed UTC days. Returns days written."""
    lake_budget = _lake_budget_gb()
    d = date.fromisoformat(start)
    last = date.fromisoformat(end) if end else datetime.now(UTC).date() - timedelta(days=1)
    n = 0
    try:
        while d <= last:
            for c in currencies:
                if d.isoformat() in manifest(c):
                    continue
                check_budget(lake_budget)
                if download_day(d, c, log):
                    n += 1
            d += timedelta(days=1)
    except Stop as e:
        log(f"STOP: {e}")
    log(f"done: {n} day files written, {N_REQ[0]} requests, dataset {_dir_gb(OUT) * 1e3:.0f} MB")
    return n


def status() -> dict:
    out = {}
    for c in CURRENCIES:
        m = manifest(c)
        out[c] = {"days": len(m), "trades": sum(v["n"] for v in m.values()),
                  "mb": round(sum(v["bytes"] for v in m.values()) / 1e6, 1),
                  "first": min(m) if m else None, "last": max(m) if m else None}
    return out


def load(currency: str, start: date, end: date, as_of: datetime) -> pl.DataFrame:
    """Trades with start <= day <= end and ts <= as_of (point in time)."""
    fs = [cur_dir(currency) / f"{(start + timedelta(days=i)).isoformat()}.parquet" for i in range((end - start).days + 1)]
    fs = [f for f in fs if f.exists()]
    if not fs:
        return to_frame([], currency)
    cut = int(as_of.timestamp() * 1000)
    return pl.concat([pl.read_parquet(f) for f in fs]).filter(pl.col("ts") <= cut)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end")
    ap.add_argument("--currencies", default="BTC,ETH")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(), indent=1))
        return
    run(a.start, a.end, tuple(c.strip().upper() for c in a.currencies.split(",")),
        log=lambda s: print(f"{datetime.now(UTC):%H:%M:%S} {s}", flush=True))


if __name__ == "__main__":
    sys.exit(main())
