"""WKMMQ forward recorder: Bybit public linear websocket, orderbook.50 + publicTrade for the WKMMQ TradFi subset.

Public data only: no keys, no orders, no account calls. One process, one websocket, asyncio (`websockets`).

    .venv/Scripts/python.exe -m ai_trader.research.wkmmq_rec [--until 2026-12-13T22:30:00Z] [--symbols ...]

Output (raw exchange messages, one JSON object per line, with the local receive time appended as "_recv" in ms):
    data/research/wkmmq/rec/<YYYY-MM-DD>/<SYMBOL>.book.<HH>.jsonl.gz     orderbook.50 snapshot / delta messages
    data/research/wkmmq/rec/<YYYY-MM-DD>/<SYMBOL>.trade.<HH>.jsonl.gz    publicTrade messages
One gzip file per symbol, kind and UTC hour (closed when the hour rolls, so a crash loses at most the open hour's tail).
The book lines have the quote-saver ob200 shape (type, ts, cts, data.b / data.a), so `atx wkmmq-replay` reads them as
they are (depth 50 instead of 200). After a reconnect Bybit re-sends a snapshot, which the replay treats as a reset.

Stops by itself at --until (default: the coming Sunday 22:30 UTC), on Ctrl-C / SIGTERM, or when the file
data/research/wkmmq/rec/STOP exists (checked every heartbeat). Log: logs/wkmmq_rec.log (heartbeat every 60 s: messages,
bytes, reconnects, median receive lag vs the matching-engine time). PID: logs/run/wkmmq_rec.pid (removed on exit).
SPY symbols are refused.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import signal
import statistics
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmq" / "rec"
LOG = ROOT / "logs" / "wkmmq_rec.log"
PID = ROOT / "logs" / "run" / "wkmmq_rec.pid"
URL = "wss://stream.bybit.com/v5/public/linear"

# The WKMMQ subset (fixed 2026-12-12 18:50 UTC, before any queue-model number): the four gold/silver books, both oils,
# three ETFs and seven US stocks, all in the WKMM MM universe and in the WKMMF tick set.
SUBSET = (
    "XAUUSDT", "XAGUSDT", "XAUTUSDT", "PAXGUSDT", "CLUSDT", "BZUSDT",
    "QQQUSDT", "SOXLUSDT", "EWYUSDT",
    "NVDAUSDT", "TSLAUSDT", "MSTRUSDT", "COINUSDT", "HOODUSDT", "AAPLUSDT", "METAUSDT",
)


def refuse_spy(symbols) -> list[str]:
    return [s for s in symbols if "SPY" not in s.upper()]


def next_sunday_2230(now: datetime | None = None) -> datetime:
    now = now or datetime.now(UTC)
    d = now.date() + timedelta(days=(6 - now.weekday()) % 7)
    t = datetime(d.year, d.month, d.day, 22, 30, tzinfo=UTC)
    return t if t > now else t + timedelta(days=7)


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} {msg}\n")


class Writers:
    """One gzip stream per (symbol, kind, UTC hour)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.open: dict[tuple[str, str], tuple[str, gzip.GzipFile]] = {}
        self.bytes = 0
        self.lines = 0

    def write(self, sym: str, kind: str, line: bytes, now_ms: int) -> None:
        dt = datetime.fromtimestamp(now_ms / 1000, UTC)
        hour = dt.strftime("%Y-%m-%d/%H")
        key = (sym, kind)
        cur = self.open.get(key)
        if cur is None or cur[0] != hour:
            if cur is not None:
                cur[1].close()
            d = self.root / dt.strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            f = gzip.open(d / f"{sym}.{kind}.{dt.strftime('%H')}.jsonl.gz", "ab", compresslevel=6)
            self.open[key] = (hour, f)
            cur = self.open[key]
        cur[1].write(line)
        self.bytes += len(line)
        self.lines += 1

    def flush(self) -> None:
        for _, f in self.open.values():
            try:
                f.flush()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        for _, f in self.open.values():
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        self.open.clear()


async def run(symbols: list[str], until: datetime) -> None:
    import websockets

    W = Writers(OUT)
    stats = {"book": 0, "trade": 0, "snap": 0, "reconnects": 0, "lag": []}
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_: stop.set())
    args = [f"orderbook.50.{s}" for s in symbols] + [f"publicTrade.{s}" for s in symbols]
    backoff = 1.0
    last_hb = time.time()

    def heartbeat(force: bool = False) -> None:
        nonlocal last_hb
        if datetime.now(UTC) >= until and not stop.is_set():
            log(f"until {until.isoformat()} reached; exiting")
            stop.set()
        if not force and time.time() - last_hb < 60:
            return
        W.flush()
        lag = statistics.median(stats["lag"]) if stats["lag"] else float("nan")
        log(f"hb book={stats['book']} trade={stats['trade']} snapshots={stats['snap']} reconnects={stats['reconnects']} "
            f"lines={W.lines} raw_mb={W.bytes / 1e6:.1f} lag_ms_med={lag:.0f}")
        stats["lag"] = []
        last_hb = time.time()
        if (OUT / "STOP").exists():
            log("STOP file found; exiting")
            stop.set()

    while not stop.is_set():
        try:
            async with websockets.connect(URL, ping_interval=None, max_size=2**24, open_timeout=20) as ws:
                for i in range(0, len(args), 10):
                    await ws.send(json.dumps({"op": "subscribe", "args": args[i:i + 10]}))
                log(f"connected; subscribed {len(args)} topics")
                backoff = 1.0
                last_ping = time.time()
                while not stop.is_set():
                    if time.time() - last_ping > 20:
                        await ws.send('{"op":"ping"}')
                        last_ping = time.time()
                    heartbeat()
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    except TimeoutError:
                        continue
                    now_ms = int(time.time() * 1000)
                    if isinstance(raw, bytes):
                        raw = raw.decode()
                    s = raw.strip()
                    if not s.startswith('{"topic"') and '"topic"' not in s[:40]:
                        continue                      # op replies (subscribe / pong)
                    i0 = s.find('"topic":"') + 9
                    topic = s[i0:s.find('"', i0)]
                    parts = topic.split(".")
                    if parts[0] == "orderbook":
                        sym, kind = parts[-1], "book"
                        stats["book"] += 1
                        if '"type":"snapshot"' in s[:80]:
                            stats["snap"] += 1
                        j = s.find('"cts":')
                        if j > 0:
                            try:
                                cts = int(s[j + 6:j + 6 + 13])
                                if stats["book"] % 50 == 0:
                                    stats["lag"].append(now_ms - cts)
                            except ValueError:
                                pass
                    elif parts[0] == "publicTrade":
                        sym, kind = parts[-1], "trade"
                        stats["trade"] += 1
                    else:
                        continue
                    if "SPY" in sym.upper() or not s.endswith("}"):
                        continue
                    W.write(sym, kind, (s[:-1] + f',"_recv":{now_ms}}}\n').encode(), now_ms)
        except Exception as e:  # noqa: BLE001
            if stop.is_set():
                break
            stats["reconnects"] += 1
            log(f"disconnected: {e!r}; reconnect in {backoff:.0f} s")
            W.close()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)
            heartbeat()
    heartbeat(force=True)
    W.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WKMMQ public orderbook.50 + trade recorder (no keys)")
    ap.add_argument("--until", default=None, help="UTC ISO time to stop (default: the coming Sunday 22:30 UTC)")
    ap.add_argument("--symbols", nargs="*", default=list(SUBSET))
    a = ap.parse_args(argv)
    until = datetime.fromisoformat(a.until.replace("Z", "+00:00")) if a.until else next_sunday_2230()
    syms = refuse_spy(a.symbols)
    PID.parent.mkdir(parents=True, exist_ok=True)
    PID.write_text(str(os.getpid()), encoding="utf-8")
    log(f"start pid={os.getpid()} until={until.isoformat()} symbols={','.join(syms)}")
    try:
        asyncio.run(run(syms, until))
    finally:
        log("exit")
        try:
            if PID.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
