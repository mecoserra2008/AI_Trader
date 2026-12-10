"""OILMM forward tick recorder (public data only: no keys, no orders, no cTrader session).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.oilmm.recorder --until 2026-12-11T13:00:00Z

Why this source: the cTrader FIX QUOTE client (scripts/xt_ctrader_fix.py) needs CTRADER_FIX_* env vars that are not set,
and the cTrader app's MCP is down, so the CFD itself cannot be recorded. The CFD is priced off NYMEX WTI; Bybit's CLUSDT
index publishes its constituents (Pyth CME-derived WTI futures CLLF7 / CLLG7, Hyperliquid oracle, Binance) on a public
endpoint that updates about every 0.45 s. Polling it gives a CME-derived reference stamped by Bybit's clock.

Streams (one local clock, recv_ms = this PC's time.time() in ms):
  book_<SYM>.csv    orderbook.1 top of book: recv_ms, ts, cts, bid, bid_sz, ask, ask_sz
  trades_<SYM>.csv  publicTrade: recv_ms, T, side, px, sz
  ticker_<SYM>.csv  tickers (state after each delta): recv_ms, ts, last, index, mark, funding
  index_<SYM>.csv   /v5/market/index-price-components: send_ms, recv_ms, update_ms, server_ms, index, then one column per
                    component (pyth_f, pyth_g = front / next Pyth futures, hl, bn_idx, bn_fut, by_fut)
Files: data/research/oilmm/ticks/date=YYYY-MM-DD/<stream>_HH.csv (plain CSV, appended every 10 s). Log: logs/oilmm_recorder.log.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "oilmm" / "ticks"
LOG = ROOT / "logs" / "oilmm_recorder.log"
WS = "wss://stream.bybit.com/v5/public/linear"
REST = "https://api.bybit.com/v5/market/index-price-components"
SYMS = ("CLUSDT", "BZUSDT")
INDEX_POLL = {"CLUSDT": 0.5, "BZUSDT": 2.0}
COLS = {
    "book": "recv_ms,ts,cts,bid,bid_sz,ask,ask_sz",
    "trades": "recv_ms,T,side,px,sz",
    "ticker": "recv_ms,ts,last,index,mark,funding",
    "index": "send_ms,recv_ms,update_ms,server_ms,index,pyth_f,pyth_g,hl,bn_idx,bn_fut,by_fut",
}
STOP = {"flag": False}


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {msg}\n")


def now_ms() -> int:
    return int(time.time() * 1000)


def component_row(js: dict) -> dict:
    """Flatten one index-price-components response. Pyth futures are ordered by contract month (front first)."""
    res = js.get("result") or {}
    comps = res.get("components") or []
    pyth = sorted((c for c in comps if c.get("exchange") == "Pyth"), key=lambda c: _month_key(c.get("spotPair", "")))
    pick = {"hl": "Hyperliquid_Oracle", "bn_idx": "Binance_Index", "bn_fut": "Binance_Futures", "by_fut": "Bybit_Futures"}
    row = {"update_ms": int(res.get("updateTime") or 0), "server_ms": int(js.get("time") or 0), "index": _f(res.get("lastPrice"))}
    row["pyth_f"] = _f(pyth[0]["price"]) if len(pyth) > 0 else None
    row["pyth_g"] = _f(pyth[1]["price"]) if len(pyth) > 1 else None
    for k, ex in pick.items():
        row[k] = next((_f(c.get("price")) for c in comps if c.get("exchange") == ex), None)
    return row


_MONTHS = "FGHJKMNQUVXZ"


def _month_key(pair: str) -> tuple[int, int]:
    """'Commodities.CLLF7/USD' -> (7, 0) (year digit, month index); unknown -> large."""
    base = pair.split(".")[-1].split("/")[0]
    if len(base) >= 2 and base[-1].isdigit() and base[-2] in _MONTHS:
        return (int(base[-1]), _MONTHS.index(base[-2]))
    return (99, 99)


def _f(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Sink:
    """Buffered CSV appender, one file per stream per UTC hour."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.buf: dict[str, list[str]] = {}
        self.n: dict[str, int] = {}

    def add(self, stream: str, values: list) -> None:
        self.buf.setdefault(stream, []).append(",".join("" if v is None else str(v) for v in values))
        self.n[stream] = self.n.get(stream, 0) + 1

    def flush(self) -> None:
        t = datetime.now(UTC)
        d = self.out / f"date={t:%Y-%m-%d}"
        d.mkdir(parents=True, exist_ok=True)
        for stream, rows in self.buf.items():
            if not rows:
                continue
            kind = stream.split("_")[0]
            p = d / f"{stream}_{t:%H}.csv"
            new = not p.exists()
            with p.open("a", encoding="utf-8") as f:
                if new:
                    f.write(COLS[kind] + "\n")
                f.write("\n".join(rows) + "\n")
            rows.clear()


async def ws_loop(sink: Sink, until: float) -> None:
    import websockets

    tick_state: dict[str, dict] = {s: {} for s in SYMS}
    args = [f"orderbook.1.{s}" for s in SYMS] + [f"publicTrade.{s}" for s in SYMS] + [f"tickers.{s}" for s in SYMS]
    backoff = 2.0
    while not STOP["flag"] and time.time() < until:
        try:
            async with websockets.connect(WS, ping_interval=None, open_timeout=20, close_timeout=5, max_size=2**22) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": args}))
                log("ws connected")
                backoff = 2.0
                last_ping = time.time()
                book: dict[str, dict] = {s: {} for s in SYMS}
                while not STOP["flag"] and time.time() < until:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=5)
                    except TimeoutError:
                        msg = None
                    if time.time() - last_ping > 20:
                        await ws.send(json.dumps({"op": "ping"}))
                        last_ping = time.time()
                    if msg is None:
                        continue
                    r = now_ms()
                    m = json.loads(msg)
                    topic = m.get("topic", "")
                    if topic.startswith("orderbook.1."):
                        s = topic.split(".")[-1]
                        dta = m.get("data") or {}
                        b = book[s]
                        if m.get("type") == "snapshot":
                            b.clear()
                        for side in ("b", "a"):
                            for px, sz in dta.get(side) or []:
                                if float(sz) == 0.0:
                                    b.pop(side, None)
                                else:
                                    b[side] = (px, sz)
                        if "b" in b and "a" in b:
                            sink.add(f"book_{s}", [r, m.get("ts"), m.get("cts"), b["b"][0], b["b"][1], b["a"][0], b["a"][1]])
                    elif topic.startswith("publicTrade."):
                        s = topic.split(".")[-1]
                        for x in m.get("data") or []:
                            sink.add(f"trades_{s}", [r, x.get("T"), x.get("S"), x.get("p"), x.get("v")])
                    elif topic.startswith("tickers."):
                        s = topic.split(".")[-1]
                        st = tick_state[s]
                        for k_src, k in (("lastPrice", "last"), ("indexPrice", "index"), ("markPrice", "mark"), ("fundingRate", "funding")):
                            if k_src in (m.get("data") or {}):
                                st[k] = m["data"][k_src]
                        sink.add(f"ticker_{s}", [r, m.get("ts"), st.get("last"), st.get("index"), st.get("mark"), st.get("funding")])
        except Exception as e:  # noqa: BLE001 - reconnect on anything
            log(f"ws error {type(e).__name__}: {e}; retry in {backoff:.0f} s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 120.0)


def _poll_once(session, sym: str) -> tuple[int, int, dict | None]:
    t0 = now_ms()
    try:
        js = session.get(REST, params={"indexName": sym}, timeout=5).json()
        return t0, now_ms(), js if js.get("retCode") == 0 else None
    except Exception:  # noqa: BLE001
        return t0, now_ms(), None


async def index_loop(sink: Sink, until: float) -> None:
    import requests

    session = requests.Session()
    loop = asyncio.get_running_loop()
    nxt = {s: 0.0 for s in SYMS}
    errors = 0
    while not STOP["flag"] and time.time() < until:
        due = [s for s in SYMS if time.time() >= nxt[s]]
        for s in due:
            nxt[s] = time.time() + INDEX_POLL[s]
            t0, t1, js = await loop.run_in_executor(None, _poll_once, session, s)
            if js is None:
                errors += 1
                if errors % 50 == 1:
                    log(f"index poll {s} failed ({errors} total)")
                continue
            row = component_row(js)
            sink.add(f"index_{s}", [t0, t1, row["update_ms"], row["server_ms"], row["index"], row["pyth_f"], row["pyth_g"], row["hl"], row["bn_idx"], row["bn_fut"], row["by_fut"]])
        await asyncio.sleep(0.05)


async def flusher(sink: Sink, until: float) -> None:
    last_hb = 0.0
    while not STOP["flag"] and time.time() < until:
        await asyncio.sleep(10)
        sink.flush()
        if time.time() - last_hb > 600:
            log("heartbeat rows " + json.dumps(sink.n))
            last_hb = time.time()
    sink.flush()


async def main_async(until: float) -> None:
    sink = Sink(OUT)
    await asyncio.gather(ws_loop(sink, until), index_loop(sink, until), flusher(sink, until))
    sink.flush()


def _stop(*_: object) -> None:
    STOP["flag"] = True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OILMM public tick recorder (no keys, no orders)")
    ap.add_argument("--until", required=True, help="UTC end, e.g. 2026-12-11T13:00:00Z (max 48 h ahead)")
    a = ap.parse_args(argv)
    until = datetime.fromisoformat(a.until.replace("Z", "+00:00")).timestamp()
    if until - time.time() > 48 * 3600:
        print("refused: --until more than 48 h ahead")
        return 2
    for sig in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _stop)
    log(f"start pid {os.getpid()} until {a.until}")
    asyncio.run(main_async(until))
    log(f"stopped rows {json.dumps({})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
