"""EQ: Bybit stock / ETF perps, public REST snapshots of ticker + order book (data only, no keys, no orders).

    .venv/Scripts/python.exe scripts/eq_bybit_sampler.py [--every-min 10] [--until 2026-12-01T13:00:00Z] [--once]

Universe: symbolType stock / ETF rows of data/research/bybit_universe/instruments_20261129.csv. SPYUSDT is never requested
(dropped before any call). Per-symbol calls only (no bulk endpoints), about 8 requests / s.

At start: /v5/market/instruments-info per symbol -> data/research/eq/instruments_info.csv (tick, lot, min notional,
max leverage, funding interval, launch time, status).
Every --every-min minutes: /v5/market/tickers + /v5/market/orderbook (limit 200) per symbol ->
data/research/eq/book_samples/YYYYMMDD_HHMM.parquet, one row per symbol:
    ts (UTC ms, local clock at the book reply), symbol, last, mark, index, bid, ask, bid_sz, ask_sz, mid, spread_bp,
    turnover24h, volume24h, oi_value, funding_rate, next_funding, n_bid, n_ask,
    slip_buy_{1k,5k,20k}_bp / slip_sell_{...}_bp: VWAP of a market order of that USD notional walked through the book, vs mid,
        in bp of ln(vwap / mid) (NaN when the 200 levels do not hold it),
    depth_{bid,ask}_{10,25,50}bp_usd: USD resting within that distance of the mid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "eq"
UNIV = ROOT / "data" / "research" / "bybit_universe" / "instruments_20261129.csv"
BASE = "https://api.bybit.com"
EXCLUDED = {"SPYUSDT"}
GAP_S = 0.05  # per-call latency ~0.35 s dominates: ~2.5 req/s


def get(path: str, **params) -> dict:
    q = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{BASE}{path}?{q}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eq-research"}), timeout=15) as r:
                d = json.loads(r.read().decode())
            if d.get("retCode") == 0:
                return d["result"]
            if d.get("retCode") in (10006, 10018):  # rate limit
                time.sleep(2 + 2 * attempt)
                continue
            return {"_err": d.get("retMsg")}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(1 + attempt)
    return {"_err": err}


def symbols() -> list[dict]:
    rows = list(csv.DictReader(UNIV.open(encoding="utf-8")))
    return [r for r in rows if r["type"] in ("stock", "ETF") and r["symbol"] not in EXCLUDED]


def walk(levels: list[list[str]], usd: float, mid: float) -> float:
    """ln(vwap / mid) in bp for a market order of `usd` notional through `levels` ([price, size] best first)."""
    left, cost, qty = usd, 0.0, 0.0
    for p, s in levels:
        p, s = float(p), float(s)
        take = min(left, p * s)
        cost += take
        qty += take / p
        left -= take
        if left <= 1e-9:
            break
    if left > 1e-9 or qty <= 0:
        return math.nan
    return 1e4 * math.log((cost / qty) / mid)


def depth(levels: list[list[str]], mid: float, bp: float, side: str) -> float:
    tot = 0.0
    for p, s in levels:
        p = float(p)
        d = 1e4 * abs(math.log(p / mid))
        if d > bp:
            break
        tot += p * float(s)
    return tot


def instruments(syms: list[dict]) -> None:
    rows = []
    for r in syms:
        res = get("/v5/market/instruments-info", category="linear", symbol=r["symbol"])
        time.sleep(GAP_S)
        lst = res.get("list") or []
        if not lst:
            rows.append({"symbol": r["symbol"], "err": res.get("_err", "empty")})
            continue
        i = lst[0]
        lf, pf = i.get("lotSizeFilter", {}), i.get("priceFilter", {})
        rows.append({
            "symbol": i["symbol"], "status": i.get("status"), "symbolType": i.get("symbolType"),
            "underlying": r["underlying"], "region": r["region"], "launch_ms": int(i.get("launchTime") or 0),
            "tick": float(pf.get("tickSize") or "nan"), "qty_step": float(lf.get("qtyStep") or "nan"),
            "min_qty": float(lf.get("minOrderQty") or "nan"), "min_notional": float(lf.get("minNotionalValue") or "nan"),
            "max_mkt_qty": float(lf.get("maxMktOrderQty") or "nan"),
            "max_lev": float(i.get("leverageFilter", {}).get("maxLeverage") or "nan"),
            "funding_min": int(i.get("fundingInterval") or 0),
            "upper_funding": i.get("upperFundingRate"), "lower_funding": i.get("lowerFundingRate"),
            "price_limit_ratio_x": (i.get("riskParameters") or {}).get("priceLimitRatioX"),
            "price_limit_ratio_y": (i.get("riskParameters") or {}).get("priceLimitRatioY"),
            "err": "",
        })
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "instruments_info.csv", index=False, lineterminator="\n")
    print(f"instruments_info: {len(rows)} rows", flush=True)


def snapshot(syms: list[dict]) -> pd.DataFrame:
    out = []
    for r in syms:
        s = r["symbol"]
        t = get("/v5/market/tickers", category="linear", symbol=s)
        time.sleep(GAP_S)
        b = get("/v5/market/orderbook", category="linear", symbol=s, limit=200)
        ts = int(time.time() * 1000)
        time.sleep(GAP_S)
        tk = (t.get("list") or [{}])[0]
        bids, asks = b.get("b") or [], b.get("a") or []
        row = {"ts": ts, "symbol": s, "book_ts": int(b.get("ts") or 0)}
        for k, src in (("last", "lastPrice"), ("mark", "markPrice"), ("index", "indexPrice"), ("turnover24h", "turnover24h"),
                       ("volume24h", "volume24h"), ("oi_value", "openInterestValue"), ("funding_rate", "fundingRate"),
                       ("next_funding", "nextFundingTime"), ("prev_close24h", "prevPrice24h")):
            try:
                row[k] = float(tk.get(src))
            except (TypeError, ValueError):
                row[k] = math.nan
        row["n_bid"], row["n_ask"] = len(bids), len(asks)
        if bids and asks:
            bid, ask = float(bids[0][0]), float(asks[0][0])
            mid = 0.5 * (bid + ask)
            row.update(bid=bid, ask=ask, bid_sz=float(bids[0][1]), ask_sz=float(asks[0][1]), mid=mid,
                       spread_bp=1e4 * math.log(ask / bid))
            for usd, tag in ((1e3, "1k"), (5e3, "5k"), (2e4, "20k")):
                row[f"slip_buy_{tag}_bp"] = walk(asks, usd, mid)
                row[f"slip_sell_{tag}_bp"] = -walk(bids, usd, mid)
            for bp in (10, 25, 50):
                row[f"depth_bid_{bp}bp_usd"] = depth(bids, mid, bp, "b")
                row[f"depth_ask_{bp}bp_usd"] = depth(asks, mid, bp, "a")
        out.append(row)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every-min", type=float, default=10.0)
    ap.add_argument("--until", default="2026-12-01T13:00:00Z")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--skip-instruments", action="store_true")
    a = ap.parse_args()
    until = datetime.fromisoformat(a.until.replace("Z", "+00:00"))
    syms = symbols()
    assert not any(r["symbol"] in EXCLUDED for r in syms)
    print(f"{len(syms)} symbols", flush=True)
    if not a.skip_instruments:
        instruments(syms)
    (OUT / "book_samples").mkdir(parents=True, exist_ok=True)
    while True:
        t0 = time.time()
        now = datetime.now(timezone.utc)
        if now >= until:
            break
        df = snapshot(syms)
        name = now.strftime("%Y%m%d_%H%M")
        tmp = OUT / "book_samples" / f"{name}.parquet.part"
        df.to_parquet(tmp, index=False)
        tmp.replace(OUT / "book_samples" / f"{name}.parquet")  # atomic
        print(f"{name}: {len(df)} rows, {df['spread_bp'].notna().sum()} books, {time.time() - t0:.0f}s", flush=True)
        if a.once:
            break
        time.sleep(max(5.0, a.every_min * 60 - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
