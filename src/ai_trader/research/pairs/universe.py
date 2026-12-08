"""PAIRS universe: candidate pairs, mechanism grades, data plan and contract specs.

Mechanism grades (graded before any statistics, from the instruments' verified underlyings):
  A  same underlying or deterministic arithmetic that an arbitrageur can enforce (token redemption, ETF NAV, daily-reset
     leverage, one coin in two quote currencies, dated future vs perp converging at delivery);
  B  physical / economic arbitrage with real costs and capacity limits (WTI vs Brent: export arb, storage, freight);
  C  partial or one-sided link (ADR with capped conversion, treasury-company NAV premium, same-sector, gold vs silver);
  D  story only (supply chain, common owner, sector theme).
Only A / B pairs get the full battery; C / D get a stationarity check.

Underlyings were verified on 2026-12-08 from Bybit's public index-price components (/v5/market/index-price-components,
saved to data/research/pairs/raw/index_components_20261208.json), Bybit contract pages and issuer descriptions (report
sources). Never SPY / SPYUSDT.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from ai_trader.core.config import load

ROOT = load().root
BASE = ROOT / "data" / "research" / "pairs"

TAKER_BP = 5.5   # Bybit non-VIP linear taker fee (bp); TradFi perps use the same schedule (promotions ignored)
MAKER_BP = 2.0   # non-VIP maker fee (bp)


@dataclass(frozen=True)
class Pair:
    pid: str
    a: str                 # leg A symbol (the spread is log A - log B, or the LETF implied-index version)
    b: str
    grade: str             # A / B / C / D
    kind: str = "log"      # "log" (beta-1 log ratio, optional constant multiplier mult_a) or "letf" (implied index)
    k_a: float = 1.0       # daily leverage of leg A vs the common underlying (letf only)
    k_b: float = 1.0
    mult_a: float = 1.0    # constant multiplier on P_A (e.g. 10 ADRs per ordinary share); a level shift of the log spread
    tf: str = "5m"         # base frequency for the battery
    history: str = "short"  # "long" (llm_in_sample + clean_holdout) or "short" (exploratory + forward)
    full: bool = True      # full battery (A / B) or a short stationarity check (C / D)
    hyp: str = ""          # registered hypothesis id, if any
    mechanism: str = ""
    notes: str = ""

    @property
    def hedge(self) -> float:
        """Dollar notional of leg B per $1 of leg A for a long-spread position (negative = short B)."""
        return -self.k_a / self.k_b if self.kind == "letf" else -1.0


def _p(pid, a, b, grade, **kw) -> Pair:
    return Pair(pid, a, b, grade, **kw)


M_TOKEN = ("Both legs are 1 troy oz gold claims (Tether Gold / Paxos Gold) or spot gold; issuers mint / redeem and spot "
           "arbitrage across exchanges keeps token premiums small.")
M_QUOTE = "One coin quoted in USDT and USDC: s = log(USDC/USDT) + premium difference; cross-margin arbitrage."
M_LETF = ("Daily-reset leveraged ETF arithmetic: in the US session the funds move exactly k x the common index from the last "
          "close (AP arbitrage of NAV); both perps are indexed to the cash ETFs, so off-hours deviations close at the open.")
M_NAV = "ETF NAV: IBIT holds spot BTC; APs create / redeem at NAV in the session; the perp is indexed to IBIT's cash price."

PAIRS: list[Pair] = [
    # ---- A: same underlying, long history
    _p("XAUT_PAXG", "XAUTUSDT", "PAXGUSDT", "A", history="long", hyp="H-PAIRS-1", mechanism=M_TOKEN),
    _p("XAUT_XAU", "XAUTUSDT", "XAUUSDT", "A", history="long", hyp="H-PAIRS-2",
       mechanism=M_TOKEN + " XAU's index is a spot-gold composite that goes stale at weekends."),
    _p("PAXG_XAU", "PAXGUSDT", "XAUUSDT", "A", history="long", mechanism=M_TOKEN, notes="secondary of H-PAIRS-2"),
    _p("BTC_USDC", "BTCUSDT", "BTCPERP", "A", history="long", hyp="H-PAIRS-3", mechanism=M_QUOTE),
    _p("ETH_USDC", "ETHUSDT", "ETHPERP", "A", history="long", mechanism=M_QUOTE, notes="secondary of H-PAIRS-3"),
    # ---- A: same underlying, short history / thin
    _p("XAUT_USDC", "XAUTUSDT", "XAUTPERP", "A", mechanism=M_QUOTE, notes="USDC leg ~$40 k a day"),
    _p("PAXG_USDC", "PAXGUSDT", "PAXGPERP", "A", mechanism=M_QUOTE, notes="USDC leg ~$50 k a day"),
    _p("BTC_CAL", "BTCUSDT-26MAR27", "BTCUSDT", "A", mechanism="Dated future vs perp: converges at delivery (2027-03-26); "
       "the basis is carry (funding-implied) plus noise.", notes="future ~$0.4 M a day, 40-80 bp quoted spread"),
    _p("XAUT_CAL", "XAUTUSDT-25DEC26", "XAUTUSDT", "A", mechanism="Dated XAUT future vs perp: converges at delivery 2026-12-25.",
       notes="future ~$30 k a day"),
    # ---- A: leveraged-ETF arithmetic (k = daily leverage vs the common index)
    _p("SOXL_SOXS", "SOXLUSDT", "SOXSUSDT", "A", kind="letf", k_a=3, k_b=-3, hyp="H-PAIRS-6", mechanism=M_LETF,
       notes="ICE Semiconductor Index, Direxion 3x bull / 3x bear"),
    _p("SOXL_SOXX", "SOXLUSDT", "SOXXUSDT", "A", kind="letf", k_a=3, k_b=1, mechanism=M_LETF, notes="SOXX tracks the same index 1x"),
    _p("SOXS_SOXX", "SOXSUSDT", "SOXXUSDT", "A", kind="letf", k_a=-3, k_b=1, mechanism=M_LETF),
    _p("TQQQ_SQQQ", "TQQQUSDT", "SQQQUSDT", "A", kind="letf", k_a=3, k_b=-3, mechanism=M_LETF, notes="Nasdaq-100, ProShares"),
    _p("TQQQ_QQQ", "TQQQUSDT", "QQQUSDT", "A", kind="letf", k_a=3, k_b=1, mechanism=M_LETF),
    _p("SQQQ_QQQ", "SQQQUSDT", "QQQUSDT", "A", kind="letf", k_a=-3, k_b=1, mechanism=M_LETF),
    _p("KORU_EWY", "KORUUSDT", "EWYUSDT", "A", kind="letf", k_a=3, k_b=1, mechanism=M_LETF, notes="MSCI Korea 25/50, Direxion 3x"),
    _p("NVDL_NVDA", "NVDLUSDT", "NVDAUSDT", "A", kind="letf", k_a=2, k_b=1, mechanism=M_LETF, notes="GraniteShares 2x NVDA"),
    _p("MUU_MU", "MUUUSDT", "MUUSDT", "A", kind="letf", k_a=2, k_b=1, mechanism=M_LETF, notes="Direxion 2x MU"),
    _p("SNXX_SNDK", "SNXXUSDT", "SNDKUSDT", "A", kind="letf", k_a=2, k_b=1, mechanism=M_LETF, notes="Tradr 2x SNDK"),
    _p("TSLL_TSLA", "TSLLUSDT", "TSLAUSDT", "A", kind="letf", k_a=2, k_b=1, mechanism=M_LETF, notes="Direxion 2x TSLA"),
    _p("MSTU_MSTR", "MSTUUSDT", "MSTRUSDT", "A", kind="letf", k_a=2, k_b=1, mechanism=M_LETF, notes="T-Rex 2x MSTR"),
    _p("CONL_COIN", "CONLUSDT", "COINUSDT", "A", kind="letf", k_a=2, k_b=1, mechanism=M_LETF, notes="GraniteShares 2x COIN"),
    # ---- A: NAV
    _p("IBIT_BTC", "IBITUSDT", "BTCUSDT", "A", hyp="H-PAIRS-7", mechanism=M_NAV),
    # ---- B: physical link
    _p("BZ_CL", "BZUSDT", "CLUSDT", "B", tf="1h", history="long", hyp="H-PAIRS-4",
       mechanism="Brent vs WTI: US export arbitrage (pipeline + freight + quality), Cushing storage. Both perps are indexed to "
                 "dated futures (Pyth front / next with a 5-day roll); Brent's front is one month ahead of WTI's."),
    _p("BITO_BTC", "BITOUSDT", "BTCUSDT", "B", tf="1h", full=False, mechanism="Futures-based BTC ETF: NAV follows CME futures "
       "(roll yield), so log(BITO/BTC) drifts with the CME basis.", notes="BITO perp ~$70 k a day"),
    # ---- C / D: short stationarity check only
    _p("SKHY_SKHYNIX", "SKHYUSDT", "SKHYNIXUSDT", "C", tf="1h", full=False, mult_a=10.0,
       mechanism="SK hynix ADR (10 ADRs = 1 share) vs the Seoul share in USD: ADR -> share conversion is free (floor at ~0 "
                 "premium) but share -> ADR is capped at 2.5 % of shares, so the premium (16-51 %) has no upper anchor."),
    _p("SPX_USDC", "SPXUSDT", "SPXPERP", "A", tf="1h", full=False, mechanism=M_QUOTE + " (SPX6900 memecoin, not the S&P 500)",
       notes="USDC leg has ~zero turnover"),
    _p("XAU_XAG", "XAUUSDT", "XAGUSDT", "C", tf="1h", full=False, mechanism="Gold / silver ratio: macro + industrial demand; no arbitrage."),
    _p("MSTR_BTC", "MSTRUSDT", "BTCUSDT", "C", tf="1h", full=False, mechanism="Treasury company: NAV premium (mNAV) moves with sentiment and issuance."),
    _p("BMNR_ETH", "BMNRUSDT", "ETHUSDT", "C", tf="1h", full=False, mechanism="ETH treasury company: mNAV premium, issuance."),
    _p("SKHYNIX_SAMSUNG", "SKHYNIXUSDT", "SAMSUNGUSDT", "C", tf="1h", full=False, mechanism="Korean memory duopoly: common DRAM cycle."),
    _p("MU_SKHYNIX", "MUUSDT", "SKHYNIXUSDT", "C", tf="1h", full=False, mechanism="Memory peers: common DRAM / HBM cycle."),
    _p("EURUSD_GBPUSD", "EURUSDUSDT", "GBPUSDUSDT", "C", tf="1h", full=False, mechanism="European FX vs USD: common dollar factor."),
    _p("GDX_XAU", "GDXUSDT", "XAUUSDT", "C", tf="1h", full=False, mechanism="Gold miners vs gold: operating leverage, equity beta."),
    _p("COIN_BTC", "COINUSDT", "BTCUSDT", "D", tf="1h", full=False, mechanism="Exchange revenue follows crypto volumes (story)."),
    _p("HOOD_BTC", "HOODUSDT", "BTCUSDT", "D", tf="1h", full=False, mechanism="Retail broker, part crypto revenue (story)."),
    _p("TSM_NVDA", "TSMUSDT", "NVDAUSDT", "D", tf="1h", full=False, mechanism="Foundry and customer (supply chain story)."),
    _p("SAMSUNG_SAMSUNGEM", "SAMSUNGUSDT", "SAMSUNGEMUSDT", "D", tf="1h", full=False,
       mechanism="Samsung Electronics vs Samsung Electro-Mechanics: group affiliates, different businesses."),
    _p("DRAM_MU", "DRAMUSDT", "MUUSDT", "C", tf="1h", full=False, mechanism="Memory ETF vs its largest US holding (NAV of a basket; holdings unknown here)."),
]

BY_ID = {p.pid: p for p in PAIRS}

# fetch plan: 5m legs of full-battery pairs (start = their own history start), 1h legs of short checks
START_5M = {
    "XAUTUSDT": "2025-04-03", "PAXGUSDT": "2025-04-03", "XAUUSDT": "2026-03-09", "BTCUSDT": "2025-01-01", "BTCPERP": "2025-01-01",
    "ETHUSDT": "2025-01-01", "ETHPERP": "2025-01-01", "XAUTPERP": "2026-01-20", "PAXGPERP": "2026-01-21",
    "BTCUSDT-26MAR27": "2026-04-03", "XAUTUSDT-25DEC26": "2026-11-06", "CLUSDT": "2026-03-24", "BZUSDT": "2026-05-13",
    "SOXLUSDT": "2026-05-19", "SOXSUSDT": "2026-07-16", "SOXXUSDT": "2026-07-21", "QQQUSDT": "2026-06-20", "TQQQUSDT": "2026-06-24",
    "SQQQUSDT": "2026-06-30", "KORUUSDT": "2026-07-15", "EWYUSDT": "2026-07-10", "NVDLUSDT": "2026-07-21", "NVDAUSDT": "2026-07-15",
    "MUUUSDT": "2026-07-16", "MUUSDT": "2026-07-10", "SNXXUSDT": "2026-07-14", "SNDKUSDT": "2026-07-10", "TSLLUSDT": "2026-07-20",
    "TSLAUSDT": "2026-07-15", "MSTUUSDT": "2026-08-26", "MSTRUSDT": "2026-08-20", "CONLUSDT": "2026-09-16", "COINUSDT": "2026-09-10",
    "IBITUSDT": "2026-09-16",
}
START_1H = {
    "SKHYUSDT": "2026-07-11", "SKHYNIXUSDT": "2026-06-04", "SAMSUNGUSDT": "2026-06-04", "SAMSUNGEMUSDT": "2026-08-14",
    "BMNRUSDT": "2026-05-14", "COINUSDT": "2026-04-29", "HOODUSDT": "2026-04-22", "TSMUSDT": "2026-04-22", "NVDAUSDT": "2026-05-06",
    "MSTRUSDT": "2026-04-29", "MUUSDT": "2026-05-07", "XAGUSDT": "2026-03-09", "XAUUSDT": "2026-03-09", "EURUSDUSDT": "2026-09-08",
    "GBPUSDUSDT": "2026-09-08", "GDXUSDT": "2026-07-27", "DRAMUSDT": "2026-05-19", "SPXUSDT": "2025-07-31", "SPXPERP": "2025-07-31",
    "BITOUSDT": "2026-07-27", "BTCUSDT": "2025-01-01", "ETHUSDT": "2025-01-01",
}
INDEX_5M = ("SOXLUSDT", "SOXSUSDT", "IBITUSDT", "XAUUSDT", "CLUSDT", "BZUSDT")
SYMBOLS = frozenset(START_5M) | frozenset(START_1H)


def instruments() -> dict[str, dict]:
    p = BASE / "raw" / "instruments_linear_20261208.json"
    return {i["symbol"]: i for i in json.loads(p.read_text(encoding="utf-8"))}


def tickers() -> dict[str, dict]:
    p = BASE / "raw" / "tickers_linear_20261208.json"
    return {t["symbol"]: t for t in json.loads(p.read_text(encoding="utf-8"))}


def spec(sym: str) -> dict:
    """Contract spec of one symbol from the 2026-12-08 instrument list and ticker (fees are the non-VIP schedule)."""
    i = instruments().get(sym, {})
    t = tickers().get(sym, {})
    if not i:
        return {"symbol": sym}
    return {"symbol": sym, "type": i.get("symbolType") or "crypto", "contract": i.get("contractType"),
            "settle": i.get("settleCoin"), "tick": float(i["priceFilter"]["tickSize"]),
            "min_qty": float(i["lotSizeFilter"]["minOrderQty"]), "qty_step": float(i["lotSizeFilter"]["qtyStep"]),
            "min_notional": float(i["lotSizeFilter"].get("minNotionalValue") or 0),
            "funding_interval_min": int(i.get("fundingInterval") or 0), "funding_cap": float(i.get("upperFundingRate") or 0),
            "taker_bp": TAKER_BP, "maker_bp": MAKER_BP, "last": float(t.get("lastPrice") or np.nan),
            "turnover24h_usd": float(t.get("turnover24h") or 0), "oi_value_usd": float(t.get("openInterestValue") or 0),
            "funding_rate_now": float(t["fundingRate"]) if t.get("fundingRate") not in (None, "") else None}


def as_dict(p: Pair) -> dict:
    d = asdict(p)
    d["hedge"] = p.hedge
    return d


__all__ = ["PAIRS", "BY_ID", "Pair", "spec", "as_dict"]
