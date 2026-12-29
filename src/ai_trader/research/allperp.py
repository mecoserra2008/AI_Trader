"""All-perp Bybit collector (META3 data-gap item 1; DATAOPS 2026-12-29): daily klines, funding and 4h open interest for
every Bybit USDT linear perpetual whose life overlaps [2024-12-01, now), Trading AND Closed (no survivorship), crypto and
TradFi alike (symbol_type kept, so filters are applied downstream). SPYUSDT is refused, as in altwk_data.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.allperp update [--threads 4]

  -> data/research/allperp/universe.json                      symbols, status, type, launch / end, funding interval
     data/research/allperp/instruments/<YYYYMMDD>.json.gz      raw instruments-info (Trading + Closed + PreLaunch) of the day
     data/research/allperp/kline_1d/<SYM>.parquet             ts (open ms), open, high, low, close, volume, turnover
     data/research/allperp/funding/<SYM>.parquet              ts (settlement ms), rate               (= altwk raw/funding)
     data/research/allperp/oi_4h/<SYM>.parquet                ts (bucket start ms), oi              (= altwk raw/oi)
     data/research/allperp/log.jsonl                           one line per run

Incremental and idempotent: each file is extended from its last row (the last row is re-fetched and replaced), so a daily
run costs a few requests per symbol. A closed perp is fetched once to its end and then skipped. Writes go through
<file>.tmp + rename. Rate: one global token bucket (altwk_data.Rate) at 8 requests / s, well under Bybit's public IP limit
(600 / 5 s) shared with the desk. Public endpoints, no keys. Nothing here writes data/lake or altwk/raw.

Point in time: a daily bar is final at open + 24 h (only closed bars are kept); funding is known at its settlement time;
a 4h OI row (timestamp = bucket start) is used only after ts + 4 h, as altwk_data documents.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import polars as pl

from ai_trader.research import altwk_data as aw

OUT = aw.ROOT / "data" / "research" / "allperp"
START_MS = aw.START_MS                  # 2024-12-01 00:00 UTC
DAY = 86_400_000
H4 = 14_400_000
RATE = aw.Rate(8.0)
REFUSED = {"SPYUSDT"}
KLINE_SCHEMA = {"ts": pl.Int64, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
                "volume": pl.Float64, "turnover": pl.Float64}


def get(path: str, params: dict) -> dict:
    return aw.get(path, params, rate=RATE)


def instruments_raw() -> list[dict]:
    out = []
    for st in ("Trading", "Closed", "PreLaunch"):
        cur = ""
        while True:
            p = {"category": "linear", "limit": 1000, "status": st}
            if cur:
                p["cursor"] = cur
            r = get("/v5/market/instruments-info", p)
            out += r["list"]
            cur = r.get("nextPageCursor", "")
            if not cur:
                break
    return out


def build_universe(now_ms: int) -> dict:
    raw = instruments_raw()
    day = datetime.fromtimestamp(now_ms / 1000, UTC).strftime("%Y%m%d")
    (OUT / "instruments").mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "instruments" / f"{day}.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"fetched_ms": now_ms, "list": raw}, f)
    prev = json.loads((OUT / "universe.json").read_text(encoding="utf-8"))["symbols"] if (OUT / "universe.json").exists() else {}
    rows = dict(prev)                     # a symbol never leaves the universe once seen (delisted perps stay)
    for i in raw:
        s = i["symbol"]
        if (i.get("contractType") != "LinearPerpetual" or i.get("quoteCoin") != "USDT" or s in REFUSED
                or i.get("status") == "PreLaunch" or i.get("isPreListing")):
            continue
        launch = int(i.get("launchTime") or 0)
        dl = int(i.get("deliveryTime") or 0)
        end = dl if (i["status"] != "Trading" and dl > 0) else None
        if (end is not None and end <= START_MS) or launch >= now_ms:
            continue
        rows[s] = {"symbol": s, "base": i.get("baseCoin", ""), "status": i["status"], "type": i.get("symbolType") or "",
                   "launch_ms": launch, "end_ms": end, "funding_interval_min": int(i.get("fundingInterval") or 480),
                   "first_seen_ms": prev.get(s, {}).get("first_seen_ms", now_ms)}
    u = {"as_of": datetime.fromtimestamp(now_ms / 1000, UTC).isoformat(), "start_ms": START_MS, "n": len(rows),
         "n_trading": sum(r["status"] == "Trading" for r in rows.values()),
         "n_closed": sum(r["status"] != "Trading" for r in rows.values()), "symbols": rows}
    (OUT / "universe.json").write_text(json.dumps(u, indent=1), encoding="utf-8")
    return u


def kline_1d(sym: str, lo: int, hi: int) -> pl.DataFrame:
    rows, s = [], (lo // DAY) * DAY
    while s < hi:
        e = min(s + 1000 * DAY, hi) - 1
        rows += get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": "D", "start": s, "end": e, "limit": 1000})["list"]
        s = e + 1
    d = pl.DataFrame({k: [float(x[j]) if j else int(x[0]) for x in rows] for j, k in enumerate(KLINE_SCHEMA)}, schema=KLINE_SCHEMA)
    return d.filter((pl.col("ts") >= lo) & (pl.col("ts") + DAY <= hi)).unique("ts").sort("ts")


def funding(sym: str, lo: int, hi: int) -> pl.DataFrame:
    rows, end = [], hi
    while end > lo:
        r = get("/v5/market/funding/history", {"category": "linear", "symbol": sym, "startTime": lo, "endTime": end, "limit": 200})["list"]
        if not r:
            break
        rows += r
        oldest = min(int(x["fundingRateTimestamp"]) for x in r)
        if len(r) < 200 or oldest <= lo:
            break
        end = oldest - 1
    return pl.DataFrame({"ts": [int(x["fundingRateTimestamp"]) for x in rows], "rate": [float(x["fundingRate"]) for x in rows]},
                        schema={"ts": pl.Int64, "rate": pl.Float64}).filter(pl.col("ts") < hi).unique("ts").sort("ts")


def oi_4h(sym: str, lo: int, hi: int) -> pl.DataFrame:
    rows, end = [], hi
    while end > lo:
        r = get("/v5/market/open-interest", {"category": "linear", "symbol": sym, "intervalTime": "4h", "startTime": lo,
                                             "endTime": end, "limit": 200})["list"]
        if not r:
            break
        rows += r
        oldest = min(int(x["timestamp"]) for x in r)
        if len(r) < 200 or oldest <= lo:
            break
        end = oldest - 1
    return pl.DataFrame({"ts": [int(x["timestamp"]) for x in rows], "oi": [float(x["openInterest"]) for x in rows]},
                        schema={"ts": pl.Int64, "oi": pl.Float64}).filter(pl.col("ts") < hi).unique("ts").sort("ts")


KINDS = {"kline_1d": kline_1d, "funding": funding, "oi_4h": oi_4h}


def _one(kind: str, r: dict, now_ms: int) -> tuple[str, int]:
    sym = r["symbol"]
    p = OUT / kind / f"{sym}.parquet"
    lo0 = max(START_MS, (r["launch_ms"] // DAY) * DAY)
    hi = min(r["end_ms"] + DAY, now_ms) if r["end_ms"] else now_ms
    old = pl.read_parquet(p) if p.exists() else None
    if old is not None and old.height:
        last = int(old["ts"].max())
        if r["end_ms"] and r.get("_done", {}).get(kind):
            return sym, 0
        lo = last                          # re-fetch the last row (replaced by the fresh copy)
    else:
        lo = lo0
    if lo >= hi:
        return sym, 0
    d = KINDS[kind](sym, lo, hi)
    if old is not None and old.height:
        d = pl.concat([old.filter(pl.col("ts") < lo), d], how="vertical").unique("ts", keep="last").sort("ts")
    if old is not None and d.height == old.height and d.equals(old):
        return sym, 0
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".parquet.tmp")
    d.write_parquet(tmp, compression="zstd")
    tmp.replace(p)
    return sym, d.height - (old.height if old is not None else 0)


def update(threads: int = 4, log=print) -> dict:
    now_ms = int(time.time() * 1000)
    t0 = time.time()
    u = build_universe(now_ms)
    done_p = OUT / "closed_done.json"
    done = json.loads(done_p.read_text(encoding="utf-8")) if done_p.exists() else {}
    res = {"as_of": u["as_of"], "n": u["n"], "n_trading": u["n_trading"], "n_closed": u["n_closed"], "kinds": {}}
    for kind in KINDS:
        added, errs = 0, []
        with ThreadPoolExecutor(threads) as ex:
            futs = {ex.submit(_one, kind, {**r, "_done": done.get(s, {})}, now_ms): s for s, r in u["symbols"].items()}
            for fu in as_completed(futs):
                s = futs[fu]
                try:
                    _, n = fu.result()
                    added += max(n, 0)
                    r = u["symbols"][s]
                    if r["end_ms"] and r["end_ms"] + DAY < now_ms:
                        done.setdefault(s, {})[kind] = True
                except Exception as e:  # noqa: BLE001 - logged; the next run retries
                    errs.append(f"{s}: {e!r}"[:200])
        sz = sum(f.stat().st_size for f in (OUT / kind).glob("*.parquet"))
        res["kinds"][kind] = {"rows_added": added, "errors": len(errs), "error_sample": errs[:5], "mb": round(sz / 1e6, 2)}
        log(f"{kind}: +{added} rows, {len(errs)} errors, {sz / 1e6:.1f} MB ({time.time() - t0:.0f} s)")
    done_p.write_text(json.dumps(done), encoding="utf-8")
    res["secs"] = round(time.time() - t0, 1)
    with (OUT / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="allperp")
    ap.add_argument("cmd", choices=["update"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    print(json.dumps(update(a.threads), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
