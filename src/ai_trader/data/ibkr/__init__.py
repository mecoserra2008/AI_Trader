"""Read-only IBKR (TWS / IB Gateway) historical-data adapter.

    from ai_trader.data.ibkr import read
    q = read("IBIT", "BID_ASK", "5 mins", as_of="2026-12-09T21:00:00Z")   # bid_avg, ask_avg, mid_avg, spread_avg
    d = read("GLD", "TRADES", "1 day", as_of="2026-12-09")

CLI: `uv run python -m ai_trader.data.ibkr {ports,probe,pull,fetch,summary,wait}`. See docs/DATA_SOURCES.md (IBKR).
No orders, no account data: see client.py for the guarantees.
"""

from .cache import Cache, read
from .client import ADAPTER_VERSION, ReadOnlyIB, ReadOnlyViolation, connect
from .contracts import UNIVERSE, Spec

__all__ = ["ADAPTER_VERSION", "UNIVERSE", "Cache", "ReadOnlyIB", "ReadOnlyViolation", "Spec", "connect", "read"]
