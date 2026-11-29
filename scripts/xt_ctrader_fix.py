"""XT recorder C: cTrader FIX 4.4 PRICE (QUOTE) session, read only. TRUE TICKS (and depth where the broker serves it).

    .venv/Scripts/python.exe scripts/xt_ctrader_fix.py --check [--check-symbol BTCUSD]
    .venv/Scripts/python.exe scripts/xt_ctrader_fix.py [--symbols XAUUSD BRENT ...] [--depth 0|1] [--until 2026-12-14T01:00:00Z]

Connection values are read at runtime from the environment (loaded from .env by ai_trader.core.config.load(), like every
other loader in the project); this file never opens .env and never prints a value:
    CTRADER_FIX_HOST, CTRADER_FIX_QUOTE_PORT, CTRADER_FIX_SENDER_COMP_ID, CTRADER_FIX_USERNAME, CTRADER_FIX_PASSWORD
If any is missing the script prints only the missing NAMES and exits.

Safety, enforced in code (tests/test_xt_fix.py):
  1. Only the QUOTE session: SenderSubID and TargetSubID must be QUOTE; the port must equal CTRADER_FIX_QUOTE_PORT and be a
     known SSL quote port (5211). There is no code path for any other session.
  2. Outbound MsgType allowlist: A logon, 0 heartbeat, 1 test request, 2 resend request, 4 sequence reset, 5 logout,
     V market data request, x security list request. Anything else (orders D / F / G, H, AF, position or account requests)
     raises before a byte is sent.
  3. Nothing secret is logged: the logon message is never logged; tags 553 / 554 (username / password) and the comp ids
     (49 / 56) are redacted in every logged message, and the secret values themselves are scrubbed from any log text.
  4. No account, balance, order or position request exists in this client.

Flow: logon (ResetSeqNumFlag) -> SecurityListRequest (x) maps symbol names to cTrader symbol ids (fallback: --ids NAME=ID or
data/research/xt/ctrader_fix_ids.json) -> MarketDataRequest (V), SubscriptionRequestType 1, bid + offer, MarketDepth 0
(full book) or 1 (top) -> W / X messages recorded with local recv_ms and the server SendingTime (52). Heartbeats, test
requests, resend requests (answered with a gap-fill SequenceReset: this client never resends application messages),
sequence resets, logout and reconnect with backoff (5 s .. 5 min) are handled.

Outputs (hourly parquet, same crash-safe chunking as the other XT recorders), data/research/xt/live/ctrader_fix/:
    ticks/date=D/HH.parquet  one row per change of the CFD top of book: recv_ts, sending_ts, symbol, bid, bid_sz, ask,
                             ask_sz, n_bid, n_ask (levels held), msg (W / X)
    depth/date=D/HH.parquet  top 10 levels per side whenever they changed (same wide layout as bybit_depth): recv_ts,
                             sending_ts, symbol, bp1..bp10, bs1..bs10, ap1..ap10, as1..as10
README.txt: TRUE TICKS. Log: logs/xt_ctrader_fix.log (heartbeat every 60 s, redacted).
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import ssl  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_trader.research import xt as X  # noqa: E402

LOG = ROOT / "logs" / "xt_ctrader_fix.log"
OUT = X.XT_DIR / "live" / "ctrader_fix"
IDS_PATH = X.XT_DIR / "ctrader_fix_ids.json"
STOP = {"flag": False}
SOH = "\x01"
ENV_NAMES = ("CTRADER_FIX_HOST", "CTRADER_FIX_QUOTE_PORT", "CTRADER_FIX_SENDER_COMP_ID", "CTRADER_FIX_USERNAME", "CTRADER_FIX_PASSWORD")
SESSION_SUB_ID = "QUOTE"
TARGET_COMP_ID = "cServer"
SSL_QUOTE_PORTS = frozenset({5211})
OUTBOUND_ALLOWED = frozenset({"A", "0", "1", "2", "4", "5", "V", "x"})
REDACT_TAGS = frozenset({"49", "56", "553", "554"})
HEARTBEAT_S = 30
DEPTH_N = 10
README = ("TRUE TICKS. cTrader FIX 4.4 price session (read only): every W / X market-data message of the subscribed symbols. "
          "ticks/ = one row per change of the top of book; depth/ = top 10 levels per side when they changed (only if the "
          "broker serves depth, MarketDepth 0). recv_ts = this PC's clock (same clock as the Bybit recorder), sending_ts = the "
          "server SendingTime (52) in ms UTC.\n")
TICK_SCHEMA = {"recv_ts": "Int64", "sending_ts": "Int64", "symbol": "String", "bid": "Float64", "bid_sz": "Float64",
               "ask": "Float64", "ask_sz": "Float64", "n_bid": "Int32", "n_ask": "Int32", "msg": "String"}


class FixSafetyError(PermissionError):
    pass


# ------------------------------------------------------------------------------------------------ encoding / parsing


def checksum(data: bytes) -> str:
    return f"{sum(data) % 256:03d}"


def encode(fields: list[tuple[str, str]]) -> bytes:
    """fields = header (from 35) + body in order, without 8 / 9 / 10. Returns the full message with BodyLength and CheckSum."""
    body = "".join(f"{t}={v}{SOH}" for t, v in fields).encode("ascii")
    head = f"8=FIX.4.4{SOH}9={len(body)}{SOH}".encode("ascii")
    msg = head + body
    return msg + f"10={checksum(msg)}{SOH}".encode("ascii")


def split_fields(msg: bytes) -> list[tuple[str, str]]:
    out = []
    for part in msg.decode("ascii", "replace").split(SOH):
        if part:
            t, _, v = part.partition("=")
            out.append((t, v))
    return out


class FixParser:
    """Stream framer: feed bytes, get complete messages (BodyLength-framed, CheckSum-verified)."""

    def __init__(self) -> None:
        self.buf = b""
        self.bad = 0

    def feed(self, data: bytes) -> list[list[tuple[str, str]]]:
        self.buf += data
        out = []
        while True:
            i = self.buf.find(b"8=FIX")
            if i < 0:
                self.buf = self.buf[-8:]
                return out
            if i > 0:
                self.buf = self.buf[i:]
            j = self.buf.find(b"\x019=")
            if j < 0:
                return out
            k = self.buf.find(b"\x01", j + 1)
            if k < 0:
                return out
            try:
                n = int(self.buf[j + 3:k])
            except ValueError:
                self.buf, self.bad = self.buf[k:], self.bad + 1
                continue
            end = k + 1 + n
            if len(self.buf) < end + 7:
                return out
            trailer = self.buf[end:end + 7]
            msg = self.buf[:end]
            if not trailer.startswith(b"10=") or trailer[6:7] != b"\x01" or trailer[3:6].decode("ascii", "replace") != checksum(msg):
                self.bad += 1
                self.buf = self.buf[1:]
                continue
            self.buf = self.buf[end + 7:]
            out.append(split_fields(msg))


def redact(fields: list[tuple[str, str]], secrets: tuple[str, ...] = ()) -> str:
    s = "|".join(f"{t}={'***' if t in REDACT_TAGS else v}" for t, v in fields)
    for sec in secrets:
        if sec:
            s = s.replace(sec, "***")
    return s


def fix_time(ts: float | None = None) -> str:
    d = datetime.fromtimestamp(ts if ts is not None else time.time(), UTC)
    return d.strftime("%Y%m%d-%H:%M:%S.") + f"{d.microsecond // 1000:03d}"


def parse_fix_time(s: str) -> int | None:
    for fmt in ("%Y%m%d-%H:%M:%S.%f", "%Y%m%d-%H:%M:%S"):
        try:
            return int(datetime.strptime(s, fmt).replace(tzinfo=UTC).timestamp() * 1000)
        except ValueError:
            continue
    return None


# ------------------------------------------------------------------------------------------------ config


def load_env() -> tuple[dict[str, str], list[str]]:
    """The values from the environment after the project's loader read .env. Returns (values, missing names)."""
    try:
        from ai_trader.core.config import load

        load()
    except Exception:  # noqa: BLE001 - a config problem must not leak anything; the env may still be set
        pass
    vals = {k: os.environ.get(k, "").strip() for k in ENV_NAMES}
    return vals, [k for k, v in vals.items() if not v]


# ------------------------------------------------------------------------------------------------ session


class FixQuoteSession:
    """One QUOTE session. `sock_factory(host, port)` returns a connected socket (tests use a plain local socket)."""

    def __init__(self, host: str, port: int, sender_comp_id: str, username: str, password: str, quote_port: int,
                 sender_sub_id: str = SESSION_SUB_ID, target_sub_id: str = SESSION_SUB_ID, sock_factory=None,
                 log=print) -> None:
        if sender_sub_id != SESSION_SUB_ID or target_sub_id != SESSION_SUB_ID:
            raise FixSafetyError("only the QUOTE session is allowed (SenderSubID / TargetSubID must be QUOTE)")
        if int(port) != int(quote_port):
            raise FixSafetyError("port is not the configured quote port")
        if sock_factory is None and int(port) not in SSL_QUOTE_PORTS:
            raise FixSafetyError("port is not a known SSL quote port")
        self.host, self.port = host, int(port)
        self.sender, self.user, self.pwd = sender_comp_id, username, password
        self.sock_factory = sock_factory or _ssl_socket
        self.log = log
        self.sock: socket.socket | None = None
        self.parser = FixParser()
        self.out_seq = 1
        self.in_seq = 1
        self.last_sent = 0.0
        self.last_recv = 0.0
        self.test_req_sent = 0.0
        self.logged_on = False

    @property
    def secrets(self) -> tuple[str, ...]:
        return (self.pwd, self.user, self.sender)

    def _log(self, msg: str) -> None:
        for sec in self.secrets:
            if sec:
                msg = msg.replace(sec, "***")
        self.log(msg)

    def send(self, msg_type: str, body: list[tuple[str, str]], seq: int | None = None) -> None:
        """Send one message; `seq` overrides MsgSeqNum (gap fill only) without advancing the outbound counter."""
        if msg_type not in OUTBOUND_ALLOWED:
            raise FixSafetyError(f"outbound MsgType {msg_type!r} is not allowed on this read-only client")
        if self.sock is None:
            raise ConnectionError("not connected")
        hdr = [("35", msg_type), ("49", self.sender), ("56", TARGET_COMP_ID), ("57", SESSION_SUB_ID), ("50", SESSION_SUB_ID),
               ("34", str(self.out_seq if seq is None else seq)), ("52", fix_time())]
        self.sock.sendall(encode(hdr + body))
        if seq is None:
            self.out_seq += 1
        self.last_sent = time.time()
        if msg_type != "A":                        # the logon is never logged, not even redacted
            self._log(f"> {redact(hdr + body, self.secrets)}")

    def connect(self) -> None:
        self.sock = self.sock_factory(self.host, self.port)
        self.sock.settimeout(1.0)
        self.parser = FixParser()
        self.out_seq, self.in_seq = 1, 1
        self.send("A", [("98", "0"), ("108", str(HEARTBEAT_S)), ("141", "Y"), ("553", self.user), ("554", self.pwd)])
        self.last_recv = time.time()

    def recv(self) -> list[list[tuple[str, str]]]:
        try:
            data = self.sock.recv(1 << 16)
        except (TimeoutError, socket.timeout, ssl.SSLWantReadError):
            return []
        if not data:
            raise ConnectionError("eof")
        msgs = self.parser.feed(data)
        if msgs:
            self.last_recv = time.time()
            self.test_req_sent = 0.0
        return msgs

    def admin(self, m: list[tuple[str, str]]) -> str:
        """Handle session-level messages; returns the MsgType."""
        d = dict(m)
        t = d.get("35", "")
        seq = int(d.get("34", "0") or 0)
        if t == "4":                                   # SequenceReset (gap fill or reset)
            self.in_seq = int(d.get("36", seq + 1))
            return t
        if seq:
            self.in_seq = seq + 1
        if t == "A":
            self.logged_on = True
            self._log("logon accepted")
        elif t == "1":
            self.send("0", [("112", d.get("112", ""))])
        elif t == "2":                                 # we never resend application messages: gap-fill to our next seq
            begin = int(d.get("7", self.out_seq) or self.out_seq)
            self.send("4", [("43", "Y"), ("122", fix_time()), ("123", "Y"), ("36", str(self.out_seq))], seq=begin)
        elif t == "5":
            self._log(f"< logout {redact(m, self.secrets)}")
            raise ConnectionError("logout from server")
        elif t in ("3", "j", "Y"):
            self._log(f"< reject {redact(m, self.secrets)}")
        return t

    def keepalive(self) -> None:
        now = time.time()
        if now - self.last_sent >= HEARTBEAT_S:
            self.send("0", [])
        if now - self.last_recv > 2 * HEARTBEAT_S + 5:
            if not self.test_req_sent:
                self.send("1", [("112", f"xt{int(now)}")])
                self.test_req_sent = now
            elif now - self.test_req_sent > 10:
                raise ConnectionError("no answer to the test request")

    def logout(self) -> None:
        try:
            if self.sock is not None:
                self.send("5", [])
        except OSError:
            pass
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
        self.sock = None
        self.logged_on = False


def _ssl_socket(host: str, port: int) -> socket.socket:
    raw = socket.create_connection((host, port), timeout=10)
    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return ssl.create_default_context().wrap_socket(raw, server_hostname=host)


def security_list_request(s: FixQuoteSession) -> None:
    s.send("x", [("320", f"xtsl{int(time.time())}"), ("559", "0")])


def market_data_request(s: FixQuoteSession, symbol_id: str, depth: int, req_id: str) -> None:
    s.send("V", [("262", req_id), ("263", "1"), ("264", str(depth)), ("265", "1"), ("267", "2"), ("269", "0"), ("269", "1"),
                 ("146", "1"), ("55", str(symbol_id))])


def parse_security_list(m: list[tuple[str, str]]) -> dict[str, str]:
    """35=y -> {symbol name: symbol id} from the repeating group (55 id, 1007 name)."""
    out, cur = {}, None
    for t, v in m:
        if t == "55":
            cur = v
        elif t == "1007" and cur is not None:
            out[v] = cur
            cur = None
    return out


class FixBook:
    """Per-symbol CFD book from W (full refresh) and X (incremental: 279 0 new / 1 change / 2 delete, 278 entry id)."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, tuple[str, float, float]]] = defaultdict(dict)   # sym -> id -> (side, px, sz)

    @staticmethod
    def _groups(m: list[tuple[str, str]], start_tags: tuple[str, ...]) -> list[dict[str, str]]:
        groups, cur = [], None
        for t, v in m:
            if t in start_tags:
                if cur is not None:
                    groups.append(cur)
                cur = {t: v}
            elif cur is not None:
                cur[t] = v
        if cur is not None:
            groups.append(cur)
        return groups

    def apply(self, m: list[tuple[str, str]], id_to_name: dict[str, str]) -> list[str]:
        """Apply one W or X message; returns the symbols whose book changed."""
        d = dict(m)
        t = d.get("35")
        changed = set()
        if t == "W":
            sym = id_to_name.get(d.get("55", ""), d.get("55", ""))
            book = {}
            for i, g in enumerate(self._groups(m, ("269",))):
                if "270" in g:
                    book[g.get("278", f"top{g['269']}_{i}")] = (g["269"], float(g["270"]), float(g.get("271", "nan")))
            self.entries[sym] = book
            changed.add(sym)
        elif t == "X":
            for g in self._groups(m, ("279",)):
                sym = id_to_name.get(g.get("55", d.get("55", "")), g.get("55", d.get("55", "")))
                eid = g.get("278", "")
                if g.get("279") == "2":
                    self.entries[sym].pop(eid, None)
                elif "270" in g:
                    self.entries[sym][eid] = (g.get("269", "0"), float(g["270"]), float(g.get("271", "nan")))
                changed.add(sym)
        return sorted(changed)

    def levels(self, sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        bids, asks = defaultdict(float), defaultdict(float)
        for side, px, sz in self.entries.get(sym, {}).values():
            (bids if side == "0" else asks)[px] += 0.0 if sz != sz else sz
        return sorted(bids.items(), reverse=True), sorted(asks.items())


# ------------------------------------------------------------------------------------------------ recorder


def log(msg: str) -> None:
    line = f"{datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def _stop(*_: object) -> None:
    STOP["flag"] = True


class FixRecorder:
    def __init__(self, session: FixQuoteSession, symbols: list[str], depth: int, out: Path, until: float | None,
                 fallback_ids: dict[str, str]) -> None:
        self.s, self.symbols, self.depth, self.until = session, symbols, depth, until
        self.fallback_ids = fallback_ids
        out.mkdir(parents=True, exist_ok=True)
        (out / "README.txt").write_text(README, encoding="utf-8")
        self.ticks = X.ChunkSink(out, "ticks", X.pl_schema(TICK_SCHEMA))
        dsch = {"recv_ts": "Int64", "sending_ts": "Int64", "symbol": "String"}
        dsch |= {k: v for k, v in X.depth_schema(DEPTH_N).items() if k[:2] in ("bp", "bs", "ap", "as") and k[2:].isdigit()}
        self.depth_sink = X.ChunkSink(out, "depth", X.pl_schema(dsch))
        self.book = FixBook()
        self.name_to_id: dict[str, str] = {}
        self.id_to_name: dict[str, str] = {}
        self.last_top: dict[str, tuple] = {}
        self.last_depth: dict[str, tuple] = {}
        self.n_msgs: dict[str, int] = defaultdict(int)
        self.max_levels: dict[str, int] = defaultdict(int)
        self.last_hb = time.time()

    def on_market_data(self, m: list[tuple[str, str]], recv: int) -> None:
        d = dict(m)
        st = parse_fix_time(d.get("52", "")) or 0
        for sym in self.book.apply(m, self.id_to_name):
            bids, asks = self.book.levels(sym)
            self.n_msgs[sym] += 1
            self.max_levels[sym] = max(self.max_levels[sym], len(bids), len(asks))
            b, a = (bids[0] if bids else (float("nan"), float("nan"))), (asks[0] if asks else (float("nan"), float("nan")))
            top = (b, a)
            if top != self.last_top.get(sym):
                self.ticks.add((recv, st, sym, b[0], b[1], a[0], a[1], len(bids), len(asks), d.get("35", "")))
                self.last_top[sym] = top
            if len(bids) > 1 or len(asks) > 1:
                tb, ta = bids[:DEPTH_N], asks[:DEPTH_N]
                key = (tuple(tb), tuple(ta))
                if key != self.last_depth.get(sym):
                    pad = [None] * DEPTH_N
                    cols = lambda lv: ([x for x, _ in lv] + pad)[:DEPTH_N] + ([y for _, y in lv] + pad)[:DEPTH_N]  # noqa: E731
                    self.depth_sink.add((recv, st, sym, *cols(tb), *cols(ta)))
                    self.last_depth[sym] = key

    def resolve_ids(self, wait_s: float = 10.0) -> None:
        security_list_request(self.s)
        t_end = time.time() + wait_s
        got: dict[str, str] = {}
        while time.time() < t_end and not got:
            for m in self.s.recv():
                t = self.s.admin(m)
                if t == "y":
                    got |= parse_security_list(m)
        if got:
            X.write_json(IDS_PATH, {"created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "ids": got})
        ids = got or self.fallback_ids
        self.name_to_id = {s: ids[s] for s in self.symbols if s in ids}
        self.id_to_name = {v: k for k, v in self.name_to_id.items()}
        missing = [s for s in self.symbols if s not in self.name_to_id]
        log(f"symbol ids: {len(self.name_to_id)} resolved ({'security list' if got else 'fallback file / --ids'}); missing {missing}")

    def subscribe(self) -> None:
        for i, (sym, sid) in enumerate(self.name_to_id.items()):
            market_data_request(self.s, sid, self.depth, f"xt{i}_{sym}")

    def heartbeat(self, force: bool = False) -> None:
        if not force and time.time() - self.last_hb < 60:
            return
        dt = time.time() - self.last_hb
        rates = " ".join(f"{s}:{self.n_msgs[s] / dt:.1f}" for s in self.symbols if self.n_msgs[s])
        log(f"hb md msgs per s {rates or 'none'} | max levels {dict(self.max_levels)} | rows ticks {self.ticks.written} depth {self.depth_sink.written}")
        self.n_msgs.clear()
        self.last_hb = time.time()
        self.ticks.tick()
        self.depth_sink.tick()

    def run(self, check_s: float | None = None) -> dict:
        backoff = 5.0
        t_check_end = time.time() + check_s if check_s else None
        while not STOP["flag"] and (self.until is None or time.time() < self.until):
            try:
                self.s.connect()
                t_end = time.time() + 15
                while not self.s.logged_on and time.time() < t_end:
                    for m in self.s.recv():
                        self.s.admin(m)
                if not self.s.logged_on:
                    raise ConnectionError("logon not accepted within 15 s")
                self.resolve_ids()
                self.subscribe()
                backoff = 5.0
                while not STOP["flag"] and (self.until is None or time.time() < self.until):
                    for m in self.s.recv():
                        recv = int(time.time() * 1000)
                        t = self.s.admin(m)
                        if t in ("W", "X"):
                            self.on_market_data(m, recv)
                    self.s.keepalive()
                    self.heartbeat()
                    if t_check_end and time.time() >= t_check_end:
                        STOP["flag"] = True
            except (OSError, ConnectionError, ValueError) as e:
                log(f"session down ({type(e).__name__}: {str(e)[:120]}); reconnect in {backoff:.0f} s")
                self.s.logout()
                if check_s:
                    break
                t_end = time.time() + backoff
                while time.time() < t_end and not STOP["flag"]:
                    time.sleep(0.5)
                backoff = min(300.0, backoff * 2)
        self.s.logout()
        self.heartbeat(force=True)
        self.ticks.close()
        self.depth_sink.close()
        return {"ticks": self.ticks.written, "depth_rows": self.depth_sink.written, "max_levels": dict(self.max_levels),
                "symbols_resolved": len(self.name_to_id)}


def main(argv: list[str] | None = None) -> int:
    global LOG
    ap = argparse.ArgumentParser(description="XT cTrader FIX QUOTE recorder (read only; TRUE TICKS)")
    ap.add_argument("--symbols", nargs="+", default=X.ctrader_symbols())
    ap.add_argument("--depth", type=int, choices=(0, 1), default=0, help="MarketDepth: 0 = full book (if served), 1 = top")
    ap.add_argument("--until", default=None, help="UTC end time, e.g. 2026-12-14T01:00:00Z")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--ids", nargs="*", default=[], help="fallback symbol ids NAME=ID if the security list is unsupported")
    ap.add_argument("--check", action="store_true", help="log on, security list, one symbol for 30 s, print counts, log out")
    ap.add_argument("--check-symbol", default="BTCUSD")
    a = ap.parse_args(argv)
    LOG = Path(a.log)
    vals, missing = load_env()
    if missing:
        print("missing environment variables: " + ", ".join(missing))
        return 2
    syms = X.refuse_spy([a.check_symbol] if a.check else a.symbols)
    fallback = {}
    if IDS_PATH.exists():
        fallback = json.loads(IDS_PATH.read_text(encoding="utf-8")).get("ids", {})
    fallback |= dict(x.split("=", 1) for x in a.ids)
    for sig in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _stop)
    try:
        sess = FixQuoteSession(vals["CTRADER_FIX_HOST"], int(vals["CTRADER_FIX_QUOTE_PORT"]), vals["CTRADER_FIX_SENDER_COMP_ID"],
                               vals["CTRADER_FIX_USERNAME"], vals["CTRADER_FIX_PASSWORD"], int(vals["CTRADER_FIX_QUOTE_PORT"]), log=log)
    except (FixSafetyError, ValueError) as e:
        print(f"refused: {e}")
        return 3
    until = datetime.fromisoformat(a.until.replace("Z", "+00:00")).timestamp() if a.until else None
    out = Path(a.out) if not a.check else X.XT_DIR / "live" / "ctrader_fix_check"
    log(f"start pid {os.getpid()} {'CHECK ' + a.check_symbol if a.check else 'symbols ' + ' '.join(syms)} depth {a.depth} (TRUE TICKS)")
    res = FixRecorder(sess, syms, a.depth, out, until, fallback).run(check_s=30 if a.check else None)
    log(f"stopped: {json.dumps(res)}")
    if a.check:
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
