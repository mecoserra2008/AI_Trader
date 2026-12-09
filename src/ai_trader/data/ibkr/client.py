"""Read-only connection to TWS / IB Gateway for historical data.

Guarantees (tested in tests/test_ibkr_adapter.py):
  * localhost only (127.0.0.1), dedicated clientId (77), `readonly=True`, and no startup fetch of positions, orders,
    executions or account updates (`fetchFields=StartupFetchNONE`);
  * `ReadOnlyIB` exposes an allowlist of market-data calls; any other attribute raises `ReadOnlyViolation`;
  * after connecting, every order / account / position / PnL / execution / FA method on the underlying IB object and
    its low-level Client is replaced by a stub that raises, so not even library-internal code can send one;
  * ib_async logs are kept at WARNING and pass through a filter that redacts account-like ids and non-loopback IPs.
TWS-side "Read-Only API" should be ON as a second, independent lock.
"""

from __future__ import annotations

import json
import logging
import re
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ADAPTER_VERSION = "ibkr-ro-1"
HOST = "127.0.0.1"
CLIENT_ID = 77
PORTS = (7497, 7496, 4002, 4001)   # TWS paper, TWS live, Gateway paper, Gateway live

FORBIDDEN_RE = re.compile(
    r"order|account|position|pnl|execution|exercise|portfolio|fill|trade|cancelorder|globalcancel|fa$|familycode|"
    r"userinfo|bracket|onecancelsall", re.IGNORECASE)
ALLOWED = frozenset({
    "qualifyContracts", "reqContractDetails", "reqMatchingSymbols", "reqHeadTimeStamp", "reqHistoricalData",
    "reqHistoricalSchedule", "reqCurrentTime", "isConnected", "disconnect", "sleep",
})


class ReadOnlyViolation(RuntimeError):
    pass


# ---- redaction -----------------------------------------------------------------------------------------------------

_ACCT_RE = re.compile(r"\b(?:DU|DF|U|F|I)\d{5,9}\b")
_IP_RE = re.compile(r"\b(?!127\.0\.0\.1\b)\d{1,3}(?:\.\d{1,3}){3}\b")


def redact(text: str) -> str:
    return _IP_RE.sub("[ip]", _ACCT_RE.sub("[acct]", str(text)))


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def _quiet_ib_logs() -> None:
    for name in ("ib_async", "ib_async.client", "ib_async.wrapper", "ib_async.ib"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if not any(isinstance(f, RedactFilter) for f in lg.filters):
            lg.addFilter(RedactFilter())


# ---- guard ---------------------------------------------------------------------------------------------------------

def _raiser(name: str):
    def _blocked(*_a: Any, **_k: Any):
        raise ReadOnlyViolation(f"{name} is blocked: the IBKR adapter is read-only (historical data only)")
    _blocked.__name__ = f"blocked_{name}"
    return _blocked


def forbidden_names(obj: Any) -> list[str]:
    return [n for n in dir(obj) if not n.startswith("_") and n != "MaxSyncedSubAccounts" and FORBIDDEN_RE.search(n)
            and callable(getattr(type(obj), n, None) or getattr(obj, n, None))]


def install_guard(ib: Any) -> list[str]:
    """Shadow every order/account-type method on `ib` and `ib.client` with a raising stub. Returns what was blocked."""
    blocked = []
    for target in (ib, getattr(ib, "client", None)):
        if target is None:
            continue
        for n in forbidden_names(target):
            setattr(target, n, _raiser(n))
            blocked.append(f"{type(target).__name__}.{n}")
    return blocked


class ReadOnlyIB:
    """Allowlist facade over ib_async.IB. Only historical/contract calls pass; everything else raises."""

    def __init__(self, ib: Any, port: int | None = None) -> None:
        object.__setattr__(self, "_ib", ib)
        object.__setattr__(self, "port", port)
        object.__setattr__(self, "blocked", install_guard(ib))

    def __getattr__(self, name: str) -> Any:
        if name in ALLOWED:
            return getattr(object.__getattribute__(self, "_ib"), name)
        raise ReadOnlyViolation(f"{name} is not on the read-only allowlist")

    def __setattr__(self, name: str, value: Any) -> None:
        raise ReadOnlyViolation("ReadOnlyIB is immutable")

    def on_error(self, handler) -> None:
        """Subscribe to API error/warning messages: handler(reqId, code, msg, contract)."""
        object.__getattribute__(self, "_ib").errorEvent += handler

    @property
    def server_version(self) -> int:
        return object.__getattribute__(self, "_ib").client.serverVersion()


# ---- connection ----------------------------------------------------------------------------------------------------

def port_open(port: int, host: str = HOST, timeout: float = 0.5) -> bool:
    if host != HOST:
        raise ValueError("localhost only")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def find_port(ports: tuple[int, ...] = PORTS) -> int | None:
    return next((p for p in ports if port_open(p)), None)


def connect(port: int | None = None, client_id: int = CLIENT_ID, timeout: float = 20.0, retries: int = 2) -> ReadOnlyIB:
    """Connect read-only to the first open API port on localhost (or `port`)."""
    from ib_async import IB
    from ib_async.ib import StartupFetchNONE

    _quiet_ib_logs()
    port = port or find_port()
    if port is None:
        raise ConnectionError(f"no IBKR API port open on {HOST} (tried {PORTS}); enable the API in TWS")
    err: Exception | None = None
    for _ in range(retries + 1):
        ib = IB()
        try:
            ib.connect(HOST, port, clientId=client_id, timeout=timeout, readonly=True, fetchFields=StartupFetchNONE)
            return ReadOnlyIB(ib, port)
        except Exception as e:  # noqa: BLE001 - surface the last one
            err = e
            try:
                ib.disconnect()
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                pass
            ib.sleep(2)
    raise ConnectionError(f"could not connect to {HOST}:{port} as clientId {client_id}: {redact(repr(err))}")


def log_run(root: Path, conn: ReadOnlyIB | None, command: str, **extra: Any) -> None:
    """Pin-and-log: adapter + library + server versions per session. Never anything account-related."""
    import ib_async

    row = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "command": command, "adapter": ADAPTER_VERSION,
           "ib_async": ib_async.__version__, "host": HOST, "client_id": CLIENT_ID,
           "port": conn.port if conn else None, "server_version": conn.server_version if conn else None, **extra}
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(redact(json.dumps(row)) + "\n")
