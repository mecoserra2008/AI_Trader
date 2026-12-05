"""OPX data: public (no-key) downloads for the C2h real-print retest (H-OPXR-1..6).

    python -m ai_trader.research.opx_data all          # resumable; writes data/research/opx/raw/

- Deribit BTC option prints (history.deribit.com public/get_last_trades_by_currency_and_time, kind=option), one zstd parquet
  per UTC day: ts, instrument, exp_ms, K, cp, price (BTC), mark (BTC), iv (%), index, side (+1 taker buy / -1 taker sell),
  amount, block, combo, liq.
- Deribit DVOL BTC hourly (public/get_volatility_index_data), Deribit delivery prices (public/get_delivery_prices btc_usd).
- Bybit BTCUSDT linear perp 1m klines and funding history (public v5).

Point in time: every row carries its exchange timestamp; the study only reads rows with ts < decision time.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "opx" / "raw"
START = dt.datetime(2026, 9, 25, tzinfo=dt.UTC)
DAY_MS = 86_400_000
UA = {"User-Agent": "ai-trader-research/opx (public data)"}
_MON = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
_RX = re.compile(r"^BTC-(\d{1,2})([A-Z]{3})(\d{2})-(\d+)-([CP])$")


def _get(url: str, params: dict, tries: int = 6) -> dict:
    q = url + "?" + urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=40) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - network retry
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))
            print(f"retry {k + 1}: {e}", flush=True)
    raise RuntimeError("unreachable")


def ms(d: dt.datetime) -> int:
    return int(d.timestamp() * 1000)


def parse_instrument(name: str) -> tuple[int, float, int] | None:
    m = _RX.match(name)
    if not m:
        return None
    dd, mon, yy, k, cp = m.groups()
    exp = dt.datetime(2000 + int(yy), _MON[mon], int(dd), 8, tzinfo=dt.UTC)
    return ms(exp), float(k), 1 if cp == "C" else -1


def fetch_option_day(day: dt.datetime) -> pl.DataFrame:
    s, e = ms(day), ms(day) + DAY_MS
    rows, seen, cur = [], set(), s
    while True:
        r = _get("https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time",
                 {"currency": "BTC", "kind": "option", "start_timestamp": cur, "end_timestamp": e - 1,
                  "count": 1000, "sorting": "asc", "include_old": "true"})["result"]
        tr = r["trades"]
        new = [t for t in tr if t["trade_id"] not in seen]
        for t in new:
            seen.add(t["trade_id"])
            p = parse_instrument(t["instrument_name"])
            if p is None:
                continue
            rows.append((t["timestamp"], t["instrument_name"], p[0], p[1], p[2], float(t["price"]),
                         float(t.get("mark_price") or float("nan")), float(t.get("iv") or float("nan")),
                         float(t["index_price"]), 1 if t["direction"] == "buy" else -1, float(t["amount"]),
                         bool(t.get("block_trade_id")), bool(t.get("combo_id")), bool(t.get("liquidation"))))
        if not r.get("has_more") or not tr:
            break
        last = tr[-1]["timestamp"]
        cur = last if new else last + 1
        time.sleep(0.12)
    cols = ["ts", "instrument", "exp_ms", "K", "cp", "price", "mark", "iv", "index", "side", "amount", "block", "combo", "liq"]
    return pl.DataFrame(rows, schema=cols, orient="row").sort("ts")


def options(end: dt.datetime | None = None) -> None:
    d = OUT / "opt"
    d.mkdir(parents=True, exist_ok=True)
    end = end or dt.datetime.now(dt.UTC)
    day = START
    while day < end:
        f = d / f"{day:%Y-%m-%d}.parquet"
        complete = day + dt.timedelta(days=1) <= end
        if not (f.exists() and complete and (d / f"{day:%Y-%m-%d}.done").exists()):
            t0 = time.time()
            df = fetch_option_day(day)
            df.write_parquet(f, compression="zstd")
            if complete:
                (d / f"{day:%Y-%m-%d}.done").write_text(str(df.height))
            print(f"{day:%Y-%m-%d} {df.height} prints {time.time() - t0:.0f}s", flush=True)
        day += dt.timedelta(days=1)


def dvol() -> None:
    rows, end = [], ms(dt.datetime.now(dt.UTC))
    cur = ms(START - dt.timedelta(days=5))
    while cur < end:
        r = _get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                 {"currency": "BTC", "start_timestamp": cur, "end_timestamp": min(cur + 40 * DAY_MS, end), "resolution": 3600})
        rows += r["result"]["data"]
        cur += 40 * DAY_MS
    df = pl.DataFrame(rows, schema=["ts", "open", "high", "low", "close"], orient="row").unique("ts").sort("ts")
    df.write_parquet(OUT / "dvol_1h.parquet", compression="zstd")
    print("dvol", df.height)


def delivery() -> None:
    r = _get("https://www.deribit.com/api/v2/public/get_delivery_prices", {"index_name": "btc_usd", "count": 200})
    df = pl.DataFrame(r["result"]["data"]).select(pl.col("date"), pl.col("delivery_price").cast(pl.Float64))
    df.write_parquet(OUT / "delivery.parquet", compression="zstd")
    print("delivery", df.height)


def bybit() -> None:
    end = ms(dt.datetime.now(dt.UTC))
    rows, cur = [], ms(START)
    while cur < end:
        r = _get("https://api.bybit.com/v5/market/kline",
                 {"category": "linear", "symbol": "BTCUSDT", "interval": "1", "start": cur, "end": min(cur + 1000 * 60_000 - 1, end), "limit": 1000})
        lst = r["result"]["list"]
        rows += [(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])) for x in lst]
        cur += 1000 * 60_000
        time.sleep(0.1)
    k = pl.DataFrame(rows, schema=["ts", "open", "high", "low", "close"], orient="row").unique("ts").sort("ts")
    k.write_parquet(OUT / "perp_1m.parquet", compression="zstd")
    fr, cur_end = [], end
    while True:
        r = _get("https://api.bybit.com/v5/market/funding/history",
                 {"category": "linear", "symbol": "BTCUSDT", "startTime": ms(START), "endTime": cur_end, "limit": 200})
        lst = r["result"]["list"]
        if not lst:
            break
        fr += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in lst]
        if len(lst) < 200:
            break
        cur_end = min(int(x["fundingRateTimestamp"]) for x in lst) - 1
    f = pl.DataFrame(fr, schema=["ts", "rate"], orient="row").unique("ts").sort("ts")
    f.write_parquet(OUT / "funding.parquet", compression="zstd")
    print("perp 1m", k.height, "funding", f.height)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "small"):
        dvol(); delivery(); bybit()
    if what in ("all", "opt"):
        options()
