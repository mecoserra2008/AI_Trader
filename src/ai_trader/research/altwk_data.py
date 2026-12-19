"""ALTWK data: survivorship-free Bybit USDT crypto perps (15m klines, 4h OI, funding) + CoinGecko supply (block ALTWK).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.altwk_data universe   -> data/research/altwk/universe.json
    ... klines | oi | funding | tickers | cg_markets | cg_history                       (resumable; public endpoints, no keys)

Universe: every Bybit USDT LinearPerpetual whose life overlaps [START, now), Trading AND Closed (delisted perps included, so
no survivorship on the Bybit side), crypto only: symbolType '' or 'innovation'; stock / ETF / commodity / forex perps, gold
tokens, stablecoin perps and SPYUSDT are excluded. Token age = days since the perp's launchTime (Bybit listing, not the
token's genesis: an old token newly listed on Bybit counts as new; stated in the report).

Point in time: a 15m kline is final at its close (open + 15 min); 4h OI (timestamp = bucket start) is used only after
ts + 4 h; funding after its settlement time. CoinGecko market_chart (public API: last 365 days only) gives daily market
caps; a daily value is used from the NEXT UTC day. Supply (circulating / total / max) is a snapshot taken on the study date:
FDV overhang is a static characteristic (look-ahead on unlock schedules), see the report.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "altwk"
RAW = OUT / "raw"
CG = OUT / "cg"
API = "https://api.bybit.com"
CGAPI = "https://api.coingecko.com/api/v3"
START = datetime(2024, 12, 1, tzinfo=UTC)           # 4+ weeks of warm-up before the first studied weekend (2025-01-03)
START_MS = int(START.timestamp() * 1000)
M15 = 900_000
H4 = 14_400_000
EXCL_TYPES = {"stock", "etf", "commodity", "forex"}
EXCL_SYMS = {"SPYUSDT", "XAUTUSDT", "PAXGUSDT", "USDCUSDT", "USDEUSDT", "USD1USDT", "FDUSDUSDT", "DAIUSDT", "TUSDUSDT",
             "USTCUSDT", "BUSDUSDT", "RLUSDUSDT", "USDTBUSDT"}


class Rate:
    """Global token bucket (requests per second) shared by the download threads."""

    def __init__(self, per_s: float) -> None:
        self.dt, self.next, self.lock = 1.0 / per_s, time.monotonic(), threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.dt
        if t > now:
            time.sleep(t - now)


BYBIT_RATE = Rate(12.0)


def get(path: str, params: dict, rate: Rate = BYBIT_RATE) -> dict:
    q = API + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(8):
        rate.wait()
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "ai-trader-research/0.1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                js = json.loads(r.read().decode())
            if js.get("retCode") == 0:
                return js["result"]
            if js.get("retCode") in (10006, 10016, 10018, 10002):
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"bybit {path} {params}: {js.get('retCode')} {js.get('retMsg')}")
        except (OSError, TimeoutError, json.JSONDecodeError):
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed after retries: {q}")


def refuse_spy(symbols: list[str]) -> list[str]:
    if "SPYUSDT" in symbols:
        raise ValueError("SPYUSDT is never used")
    return symbols


def is_crypto(inst: dict) -> bool:
    s = inst["symbol"]
    return (inst.get("contractType") == "LinearPerpetual" and inst.get("quoteCoin") == "USDT" and s.endswith("USDT")
            and (inst.get("symbolType") or "").lower() not in EXCL_TYPES and s not in EXCL_SYMS and not inst.get("isPreListing"))


# ------------------------------------------------------------------ universe


def instruments(status: str | None = None) -> list[dict]:
    out, cur = [], ""
    while True:
        p = {"category": "linear", "limit": 1000}
        if status:
            p["status"] = status
        if cur:
            p["cursor"] = cur
        r = get("/v5/market/instruments-info", p)
        out += r["list"]
        cur = r.get("nextPageCursor", "")
        if not cur:
            return out


def build_universe() -> dict:
    now = int(time.time() * 1000)
    rows = {}
    for st in ("Trading", "Closed"):
        for i in instruments(st if st == "Closed" else None):
            if not is_crypto(i):
                continue
            launch = int(i.get("launchTime") or 0)
            dl = int(i.get("deliveryTime") or 0)
            end = dl if (i["status"] != "Trading" and dl > 0) else now
            if end <= START_MS or launch >= now - 3 * 86_400_000 or i["symbol"] in rows:
                continue
            rows[i["symbol"]] = {"symbol": i["symbol"], "base": i.get("baseCoin", ""), "status": i["status"],
                                 "type": i.get("symbolType") or "", "launch_ms": launch, "end_ms": end,
                                 "funding_interval_min": int(i.get("fundingInterval") or 480), "tick": i["priceFilter"]["tickSize"]}
    refuse_spy(list(rows))
    u = {"as_of": datetime.now(UTC).isoformat(), "start": START.isoformat(), "n": len(rows),
         "n_trading": sum(r["status"] == "Trading" for r in rows.values()),
         "n_closed": sum(r["status"] != "Trading" for r in rows.values()), "symbols": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "universe.json").write_text(json.dumps(u, indent=1), encoding="utf-8")
    return u


def universe() -> dict:
    return json.loads((OUT / "universe.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ per-symbol downloads


def _done(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def kline15(sym: str, lo: int, hi: int) -> pl.DataFrame:
    """All closed 15m bars with open in [lo, hi). Forward pagination, 1000 bars per call."""
    rows, s = [], (lo // M15) * M15
    while s < hi:
        e = min(s + 1000 * M15, hi) - 1
        r = get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": "15", "start": s, "end": e, "limit": 1000})["list"]
        rows += r
        s = e + 1
    d = pl.DataFrame({"ts": [int(x[0]) for x in rows], "open": [float(x[1]) for x in rows], "high": [float(x[2]) for x in rows],
                      "low": [float(x[3]) for x in rows], "close": [float(x[4]) for x in rows], "volume": [float(x[5]) for x in rows],
                      "turnover": [float(x[6]) for x in rows]},
                     schema={"ts": pl.Int64, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
                             "volume": pl.Float64, "turnover": pl.Float64})
    return d.filter((pl.col("ts") >= lo) & (pl.col("ts") + M15 <= hi)).unique("ts").sort("ts")


def oi4h(sym: str, lo: int, hi: int) -> pl.DataFrame:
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
                        schema={"ts": pl.Int64, "oi": pl.Float64}).unique("ts").sort("ts")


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
                        schema={"ts": pl.Int64, "rate": pl.Float64}).unique("ts").sort("ts")


def _one(kind: str, r: dict, hi_now: int) -> tuple[str, int]:
    sym = r["symbol"]
    p = RAW / kind / f"{sym}.parquet"
    if _done(p):
        return sym, -1
    lo = max(START_MS, r["launch_ms"])
    hi = min(r["end_ms"], hi_now)
    f = {"k15": kline15, "oi": oi4h, "funding": funding}[kind]
    d = f(sym, lo, hi)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    d.write_parquet(tmp)
    tmp.replace(p)
    return sym, d.height


def download(kind: str, threads: int = 6, hi_ms: int | None = None) -> None:
    u = universe()["symbols"]
    hi = hi_ms or (int(time.time() * 1000) // M15) * M15
    log = OUT / f"download_{kind}.log"
    t0, n = time.time(), 0
    with ThreadPoolExecutor(threads) as ex, log.open("a", encoding="utf-8") as lg:
        futs = {ex.submit(_one, kind, r, hi): s for s, r in u.items()}
        for fu in as_completed(futs):
            n += 1
            try:
                s, h = fu.result()
                lg.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(u)} {s} {h}\n")
            except Exception as e:  # noqa: BLE001 - logged, retried on the next run
                lg.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(u)} {futs[fu]} ERROR {e!r}\n")
            lg.flush()
    print(f"{kind}: {n} symbols in {time.time() - t0:.0f}s")


def tickers() -> Path:
    """Current top-of-book snapshot (bid1/ask1, turnover24h, OI, funding) for the spread-vs-turnover cost calibration."""
    t = get("/v5/market/tickers", {"category": "linear"})["list"]
    p = OUT / f"tickers_{datetime.now(UTC):%Y%m%dT%H%M}.json"
    p.write_text(json.dumps({"as_of": datetime.now(UTC).isoformat(), "list": t}), encoding="utf-8")
    return p


# ------------------------------------------------------------------ CoinGecko (public API, ~10 calls/min)

CG_RATE = Rate(1 / 13.0)


def cg_get(path: str, params: dict, tries: int = 8) -> object:
    q = CGAPI + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        CG_RATE.wait()
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "ai-trader-research/0.1", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 503, 502):
                time.sleep(30 * (attempt + 1) if tries > 2 else 5)
                continue
            if e.code in (404, 401):
                return None
            raise
        except (OSError, TimeoutError, json.JSONDecodeError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"coingecko failed: {q}")


def cg_markets(pages: int = 12) -> Path:
    """Snapshot of the top 250 x pages coins: market_cap, FDV, circulating / total / max supply (taken on the study date)."""
    CG.mkdir(parents=True, exist_ok=True)
    rows = []
    for pg in range(1, pages + 1):
        r = cg_get("/coins/markets", {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250, "page": pg})
        if not r:
            break
        rows += r
    p = CG / "markets.json"
    p.write_text(json.dumps({"as_of": datetime.now(UTC).isoformat(), "list": rows}), encoding="utf-8")
    return p


MULT = ("1000000000", "100000000", "10000000", "1000000", "100000", "10000", "1000", "100", "10")


def base_and_mult(base: str) -> tuple[str, float]:
    """Bybit baseCoin -> (token symbol, contract multiplier): 1000PEPE -> (PEPE, 1000). 1INCH stays 1INCH."""
    for m in MULT:
        if base.startswith(m) and len(base) > len(m) and not base[len(m):].isdigit():
            return base[len(m):], float(m)
    return base, 1.0


def cg_map() -> dict[str, dict]:
    """Bybit symbol -> CoinGecko coin (largest market cap among coins with that ticker; ambiguity stated in the report)."""
    m = json.loads((CG / "markets.json").read_text(encoding="utf-8"))["list"]
    by: dict[str, dict] = {}
    for c in m:
        k = (c.get("symbol") or "").upper()
        if k and (k not in by or (c.get("market_cap") or 0) > (by[k].get("market_cap") or 0)):
            by[k] = c
    out = {}
    for s, r in universe()["symbols"].items():
        tok, mult = base_and_mult(r["base"] or s[:-4])
        c = by.get(tok)
        if c is None and tok.endswith("PERP"):
            c = by.get(tok[:-4])
        if c is not None:
            out[s] = {"cg_id": c["id"], "token": tok, "mult": mult, "market_cap": c.get("market_cap"),
                      "fdv": c.get("fully_diluted_valuation"), "circ": c.get("circulating_supply"),
                      "total": c.get("total_supply"), "max": c.get("max_supply"), "price": c.get("current_price")}
    (CG / "map.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def cg_history() -> None:
    """Daily market caps for the last 365 days (public API limit) per mapped coin -> cg/hist/<cg_id>.parquet."""
    mp = cg_map()
    ids = sorted({v["cg_id"] for v in mp.values()})
    pri = CG / "priority.json"
    if pri.exists():        # relevance order (token-weekends inside CoinGecko's 365-day window first)
        first = [i for i in json.loads(pri.read_text(encoding="utf-8")) if i in ids]
        ids = first + [i for i in ids if i not in set(first)]
    d = CG / "hist"
    d.mkdir(parents=True, exist_ok=True)
    log = (OUT / "download_cg.log").open("a", encoding="utf-8")
    for n, cid in enumerate(ids):
        p = d / f"{cid}.parquet"
        if _done(p):
            continue
        r = cg_get(f"/coins/{cid}/market_chart", {"vs_currency": "usd", "days": 365, "interval": "daily"})
        if not r or "market_caps" not in r:
            log.write(f"{n}/{len(ids)} {cid} none\n")
            log.flush()
            continue
        mc = r["market_caps"]
        pr = {int(a): b for a, b in r.get("prices", [])}
        pl.DataFrame({"ts": [int(a) for a, _ in mc], "mcap": [float(b or 0) for _, b in mc],
                      "price": [float(pr.get(int(a)) or 0) for a, _ in mc]},
                     schema={"ts": pl.Int64, "mcap": pl.Float64, "price": pl.Float64}).write_parquet(p)
        log.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(ids)} {cid} {len(mc)}\n")
        log.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["universe", "klines", "oi", "funding", "tickers", "cg_markets", "cg_history", "all_bybit"])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "universe":
        u = build_universe()
        print(u["n"], u["n_trading"], u["n_closed"])
    elif a.cmd == "klines":
        download("k15", a.threads)
    elif a.cmd == "oi":
        download("oi", a.threads)
    elif a.cmd == "funding":
        download("funding", a.threads)
    elif a.cmd == "tickers":
        print(tickers())
    elif a.cmd == "cg_markets":
        print(cg_markets())
    elif a.cmd == "cg_history":
        cg_history()
    elif a.cmd == "all_bybit":
        tickers()
        for k in ("k15", "funding", "oi"):
            download(k, a.threads)


if __name__ == "__main__":
    main()
