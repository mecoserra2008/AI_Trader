"""Contract specs for the IBKR historical-data adapter.

Specs are plain frozen dataclasses so they can be built and tested without ib_async; `to_ib()` turns one into an
ib_async Contract at request time. SPY / SPYUSDT are refused everywhere (the user's own position).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

REFUSED_SYMBOLS = frozenset({"SPY", "SPYUSDT"})

# whatToShow values that make sense per secType (IBKR rejects the others outright).
WHATS: dict[str, tuple[str, ...]] = {
    "STK": ("TRADES", "MIDPOINT", "BID_ASK", "ADJUSTED_LAST"),
    "CASH": ("MIDPOINT", "BID_ASK"),
    "CMDTY": ("MIDPOINT", "BID_ASK"),
    "CFD": ("MIDPOINT", "BID_ASK"),
    "IND": ("TRADES",),
    "CONTFUT": ("TRADES", "MIDPOINT", "BID_ASK"),
    "FUT": ("TRADES", "MIDPOINT", "BID_ASK"),
    "CRYPTO": ("AGGTRADES", "MIDPOINT", "BID_ASK"),
}
PRIMARY_WHAT = {"STK": "TRADES", "CASH": "MIDPOINT", "CMDTY": "MIDPOINT", "CFD": "MIDPOINT", "IND": "TRADES",
                "CONTFUT": "TRADES", "FUT": "TRADES", "CRYPTO": "AGGTRADES"}
BAR_SIZES = ("1 day", "1 hour", "5 mins", "1 min")


class RefusedSymbol(ValueError):
    pass


@dataclass(frozen=True)
class Spec:
    sec_type: str
    symbol: str
    exchange: str = "SMART"
    currency: str = "USD"
    primary_exchange: str = ""
    local_symbol: str = ""
    expiry: str = ""          # lastTradeDateOrContractMonth, FUT only
    trading_class: str = ""

    def __post_init__(self) -> None:
        if self.symbol.upper().replace(" ", "") in REFUSED_SYMBOLS or self.local_symbol.upper() in REFUSED_SYMBOLS:
            raise RefusedSymbol(f"{self.symbol}: refused (SPY family is off-limits)")
        if self.sec_type not in WHATS:
            raise ValueError(f"unsupported secType {self.sec_type}")

    @property
    def whats(self) -> tuple[str, ...]:
        return WHATS[self.sec_type]

    @property
    def primary_what(self) -> str:
        return PRIMARY_WHAT[self.sec_type]

    @property
    def use_rth(self) -> bool:
        """Regular trading hours only for exchange-listed equities; 24h products keep the full session."""
        return self.sec_type == "STK"

    @property
    def end_must_be_now(self) -> bool:
        """IBKR refuses an explicit endDateTime for continuous futures."""
        return self.sec_type == "CONTFUT"

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v}

    def to_ib(self):
        from ib_async import Contract  # lazy: specs are usable without ib_async

        c = Contract(secType=self.sec_type, symbol=self.symbol, exchange=self.exchange, currency=self.currency)
        if self.primary_exchange:
            c.primaryExchange = self.primary_exchange
        if self.local_symbol:
            c.localSymbol = self.local_symbol
        if self.expiry:
            c.lastTradeDateOrContractMonth = self.expiry
        if self.trading_class:
            c.tradingClass = self.trading_class
        return c


# ---- builders ------------------------------------------------------------------------------------------------------

def stk(symbol: str, primary: str, currency: str = "USD", exchange: str = "SMART") -> Spec:
    """Stock / ETF. `primary` disambiguates SMART routing (ARCA, NASDAQ, NYSE, BATS, TWSE, SEHK, AEB...)."""
    return Spec("STK", symbol, exchange, currency, primary_exchange=primary)


def fx(pair: str, exchange: str = "IDEALPRO") -> Spec:
    """Spot FX, e.g. fx('EURUSD') -> CASH EUR.USD on IDEALPRO."""
    pair = pair.replace(".", "").replace("/", "").upper()
    if len(pair) != 6:
        raise ValueError(f"FX pair must be 6 letters: {pair}")
    return Spec("CASH", pair[:3], exchange, pair[3:])


def cmdty(symbol: str, currency: str = "USD", exchange: str = "SMART") -> Spec:
    """Spot metals, e.g. XAUUSD (London gold) — IBKR secType CMDTY."""
    return Spec("CMDTY", symbol, exchange, currency)


def cfd(symbol: str, currency: str = "USD", exchange: str = "SMART") -> Spec:
    return Spec("CFD", symbol, exchange, currency)


def ind(symbol: str, exchange: str, currency: str = "USD") -> Spec:
    return Spec("IND", symbol, exchange, currency)


def contfut(symbol: str, exchange: str, currency: str = "USD") -> Spec:
    """Continuous future (IBKR-rolled, unadjusted). Only end-at-now requests are allowed."""
    return Spec("CONTFUT", symbol, exchange, currency)


def fut(symbol: str, exchange: str, expiry: str, currency: str = "USD") -> Spec:
    return Spec("FUT", symbol, exchange, currency, expiry=expiry)


def crypto(symbol: str, exchange: str = "PAXOS", currency: str = "USD") -> Spec:
    return Spec("CRYPTO", symbol, exchange, currency)


# ---- named universe (probe + SPREADS3 pulls) ----------------------------------------------------------------------

UNIVERSE: dict[str, Spec] = {
    # FX / metals
    "EURUSD": fx("EURUSD"), "USDJPY": fx("USDJPY"), "USDTWD": fx("USDTWD"),
    "XAUUSD": cmdty("XAUUSD"), "XAUUSD_CFD": cfd("XAUUSD"),
    # US ETFs
    "IVV": stk("IVV", "ARCA"), "VOO": stk("VOO", "ARCA"), "QQQ": stk("QQQ", "NASDAQ"), "QQQM": stk("QQQM", "NASDAQ"),
    "GLD": stk("GLD", "ARCA"), "IAU": stk("IAU", "ARCA"), "SGOL": stk("SGOL", "ARCA"), "GLDM": stk("GLDM", "ARCA"),
    "SLV": stk("SLV", "ARCA"), "TLT": stk("TLT", "NASDAQ"), "IEF": stk("IEF", "NASDAQ"), "VGLT": stk("VGLT", "NASDAQ"),
    "IBIT": stk("IBIT", "NASDAQ"), "FBTC": stk("FBTC", "BATS"), "BITB": stk("BITB", "ARCA"), "ARKB": stk("ARKB", "BATS"),
    "SOXX": stk("SOXX", "NASDAQ"), "SOXL": stk("SOXL", "ARCA"),
    # US stocks
    "GOOGL": stk("GOOGL", "NASDAQ"), "GOOG": stk("GOOG", "NASDAQ"), "BRK_B": stk("BRK B", "NYSE"),
    "TSM": stk("TSM", "NYSE"), "BABA": stk("BABA", "NYSE"), "NVDA": stk("NVDA", "NASDAQ"), "COIN": stk("COIN", "NASDAQ"),
    # foreign listings
    "2330_TWSE": stk("2330", "TWSE", "TWD", exchange="TWSE"), "9988_SEHK": stk("9988", "SEHK", "HKD", exchange="SEHK"),
    "ASML_AEB": stk("ASML", "AEB", "EUR"),
    # continuous futures
    "CL_CONT": contfut("CL", "NYMEX"), "BZ_CONT": contfut("BZ", "NYMEX"), "RB_CONT": contfut("RB", "NYMEX"),
    "HO_CONT": contfut("HO", "NYMEX"), "GC_CONT": contfut("GC", "COMEX"), "ES_CONT": contfut("ES", "CME"),
    # indices (the S&P ETF ticker family is avoided; SPX not probed)
    "NDX": ind("NDX", "NASDAQ"), "VIX": ind("VIX", "CBOE"),
    # CFDs on thin spread legs (derived from the underlying's quotes)
    "IBIT_CFD": cfd("IBIT"), "GOOGL_CFD": cfd("GOOGL"), "IBUST100": cfd("IBUST100"),
    # crypto
    "BTC_PAXOS": crypto("BTC"), "ETH_PAXOS": crypto("ETH"),
}


def get(key: str) -> Spec:
    if key.upper() in REFUSED_SYMBOLS:
        raise RefusedSymbol(f"{key}: refused (SPY family is off-limits)")
    try:
        return UNIVERSE[key]
    except KeyError:
        raise KeyError(f"unknown instrument key {key!r}; known: {', '.join(UNIVERSE)}") from None
