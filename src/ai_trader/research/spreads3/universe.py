"""SPREADS3 candidate universe: 40 NEW relations (not in PAIRS / SPREADS2 / ECMDTW / TSX), each with a written mechanism,
the friction that keeps the arbitrage from being free, and the venue we could actually trade.

Declared 2026-12-09 BEFORE any SPREADS3 number was computed (diary "SPREADS3 universe"). The ranking score is
mechanism (M) x tradability (T), fixed here and never revised after results:

  M 3  conversion / creation-redemption / identity on one venue: a dealer can turn one leg into the other
  M 2  economic equivalence without conversion (share classes, dual-listed companies, near-identical indices)
  M 1  physical / economic link (refining or crushing margin): bounded over months, not arbitraged intraday
  M 0  control (no mechanism)
  T 3  both legs Bybit perps;  T 2  one leg a Bybit perp, the other liquid on IBKR (or Bybit spot);
  T 1  both legs liquid on IBKR;  T 0.5  thin / costly (stamp duty, hard to borrow, lot size) or DEX-only

Every spread is s = log P_A - beta log P_B (+ deterministic terms), with P in USD (FX-converted, ADR ratio applied).
"""
from __future__ import annotations

from dataclasses import dataclass, field

FORBIDDEN = frozenset({"SPY", "SPYUSDT"})


@dataclass(frozen=True)
class Cand:
    pid: str
    family: str  # ETFW NAV LETF SC DLC ADR IDX CRYPTO5 CRYPTOD FUT CTRL
    a: str  # data ticker of leg A (yfinance ticker, or Bybit symbol for src bybit5)
    b: str
    src: str  # yfd (yfinance daily) | h1 (hourly: yfinance 1h cash leg vs Bybit/yfinance 1h) | bybit5 (Bybit 5m)
    M: float
    T: float
    mechanism: str
    friction: str
    venue: str
    kind: str = "log"  # log | letf | tri | basis | crack | crush
    beta: str = "theory"  # theory (beta 1, or k-geared) | johansen (training window)
    ratio_a: float = 1.0  # ADR: underlying shares per ADR -> P_A / ratio_a compared with P_B per share
    fx_b: str = ""  # yfinance FX ticker converting leg B to USD
    fx_mode: str = ""  # "div": USD = P / FX (FX quoted local per USD); "mul": USD = P x FX (USD per local)
    scale_b: float = 1.0  # e.g. 0.01 for pence
    er_a: float = 0.0  # annual expense ratio (fraction), NAV drift known ex ante
    er_b: float = 0.0
    k_a: float = 1.0
    k_b: float = 1.0
    carry_a: float = 0.0  # annual yield to a long holder not in the price series (stETH staking)
    carry_b: float = 0.0
    borrow_a: float = 0.005  # annual short-borrow cost
    borrow_b: float = 0.005
    fee_a: float = 1.0  # all-in exchange / commission / tax bp per fill (average of buy and sell), taker
    fee_b: float = 1.0
    maker_a: float = 0.0
    maker_b: float = 0.0
    extra: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def score(self) -> float:
        return self.M * self.T

    @property
    def control(self) -> bool:
        return self.family == "CTRL"


_ETF = ("Same physical / index holdings; authorised participants create and redeem at NAV every session, so both prices "
        "are pinned to NAVs that differ only by the expense-ratio drift (removed ex ante).")
_ETF_F = "AP creation / redemption fees and minimum baskets, the bid-ask of both funds, short borrow on the rich one."
_ADR = ("Depositary receipts are convertible into home shares (and back, at the depositary's fee); FX-adjusted prices "
        "of one claim on one company, so the premium is bounded by conversion cost and time.")
_SC = ("Two share classes of one company with identical cash-flow rights (vote differs). No conversion: only the company's "
       "buyback choice and index-weight flows tie them, so the spread is bounded softly, not by arbitrage.")
_LETF = ("Daily-reset leveraged ETF arithmetic: x = 1 + (P / P_close - 1) / k implies the same index for both funds in the "
         "session; both perps are indexed to the cash funds, so off-hours deviations close at the open (SPREADS2 'letf').")

C: list[Cand] = [
    # ---------------------------------------------------------------- ETFW: same asset, different wrapper (IBKR cash)
    Cand("GLDM_GLD", "ETFW", "GLDM", "GLD", "yfd", 3, 1, _ETF + " Both hold London Good Delivery gold.", _ETF_F,
         "IBKR (Arca)", er_a=0.0010, er_b=0.0040),
    Cand("SIVR_SLV", "ETFW", "SIVR", "SLV", "yfd", 3, 1, _ETF + " Both hold LBMA silver.", _ETF_F + " SIVR is thin.",
         "IBKR (Arca)", er_a=0.0030, er_b=0.0050),
    Cand("FBTC_IBIT", "ETFW", "FBTC", "IBIT", "yfd", 3, 1, _ETF + " Both hold spot BTC (cash / in-kind creation).", _ETF_F,
         "IBKR (Cboe / Nasdaq)", er_a=0.0025, er_b=0.0025),
    Cand("BITB_IBIT", "ETFW", "BITB", "IBIT", "yfd", 3, 1, _ETF + " Both hold spot BTC.", _ETF_F, "IBKR",
         er_a=0.0020, er_b=0.0025),
    Cand("ARKB_IBIT", "ETFW", "ARKB", "IBIT", "yfd", 3, 1, _ETF + " Both hold spot BTC.", _ETF_F, "IBKR",
         er_a=0.0021, er_b=0.0025),
    Cand("FETH_ETHA", "ETFW", "FETH", "ETHA", "yfd", 3, 1, _ETF + " Both hold spot ETH.", _ETF_F, "IBKR",
         er_a=0.0025, er_b=0.0025),
    Cand("IVV_VOO", "ETFW", "IVV", "VOO", "yfd", 3, 1, _ETF + " Both fully replicate the S&P 500.", _ETF_F + " Dividend "
         "timing differs (total-return prices used).", "IBKR (Arca)", er_a=0.0003, er_b=0.0003),
    Cand("QQQM_QQQ", "ETFW", "QQQM", "QQQ", "yfd", 3, 2, _ETF + " Both replicate the Nasdaq-100.", _ETF_F,
         "QQQ: Bybit QQQUSDT perp; QQQM: IBKR", er_a=0.0015, er_b=0.0020),
    Cand("IEFA_EFA", "ETFW", "IEFA", "EFA", "yfd", 2, 1, "MSCI EAFE IMI vs MSCI EAFE: the large / mid caps are ~85-90 % of "
         "the IMI, so NAVs co-move with a small-cap tracking difference (near replication, beta from Johansen).",
         _ETF_F + " Small-cap tilt is a factor exposure, not arbitrage.", "IBKR", beta="johansen",
         er_a=0.0007, er_b=0.0035),
    Cand("SPTL_TLT", "ETFW", "SPTL", "TLT", "yfd", 2, 2, "Long Treasuries (Bloomberg Long 10+ y vs ICE 20+ y): both are "
         "baskets of the same bonds with different maturity cuts; durations ~15 vs ~16.5 (beta from Johansen).",
         _ETF_F + " Curve twists between 10-20 y and 20-30 y move the spread.", "TLT: Bybit TLTUSDT perp; SPTL: IBKR",
         beta="johansen", er_a=0.0003, er_b=0.0015),
    # ---------------------------------------------------------------- NAV vs the underlying (hourly, US session)
    Cand("ETHA_ETH", "NAV", "ETHA", "ETHUSDT", "h1", 3, 2, "ETHA NAV = ETH per share x ETH; APs create / redeem in the "
         "session (IBIT_BTC's mechanism, for ETH).", "Creation fees, session-only arbitrage (ETF closed nights / weekends), "
         "the NAV's 16:00 ET fixing vs continuous ETH.", "ETHA: IBKR; ETH: Bybit ETHUSDT perp", er_a=0.0025),
    Cand("GLD_XAU", "NAV", "GLD", "XAUUSDT", "h1", 3, 2, "GLD NAV = gold oz per share x LBMA gold; APs create / redeem in "
         "allocated bars.", "Creation fees, LBMA vs spot composite timing, the perp's funding.",
         "GLD: IBKR; XAU: Bybit XAUUSDT perp", er_a=0.0040),
    # ---------------------------------------------------------------- LETF on Bybit (5m, SPREADS2 machinery), new pairs
    Cand("TMF_TLT", "LETF", "TMFUSDT", "TLTUSDT", "bybit5", 3, 3, _LETF + " TMF 3x and TLT 1x on the ICE US Treasury "
         "20+ Year Index.", "Thin perps, funding, fund swap costs.", "Bybit TMFUSDT / TLTUSDT", kind="letf", k_a=3, k_b=1),
    Cand("TBT_TLT", "LETF", "TBTUSDT", "TLTUSDT", "bybit5", 3, 3, _LETF + " TBT -2x on the same 20+ y index.",
         "Thin perps, funding.", "Bybit TBTUSDT / TLTUSDT", kind="letf", k_a=-2, k_b=1),
    Cand("TZA_IWM", "LETF", "TZAUSDT", "IWMUSDT", "bybit5", 3, 3, _LETF + " TZA -3x on the Russell 2000 (IWM 1x).",
         "Thin perps, funding.", "Bybit TZAUSDT / IWMUSDT", kind="letf", k_a=-3, k_b=1),
    Cand("AMDL_AMD", "LETF", "AMDLUSDT", "AMDSTOCKUSDT", "bybit5", 3, 3, _LETF + " AMDL 2x on AMD.",
         "Thin perps, funding.", "Bybit AMDLUSDT / AMDSTOCKUSDT", kind="letf", k_a=2, k_b=1),
    # ---------------------------------------------------------------- SC: share classes (IBKR)
    Cand("GOOGL_GOOG", "SC", "GOOGL", "GOOG", "yfd", 2, 2, _SC + " Alphabet buys back the cheaper class.",
         "No conversion; vote premium; index weights.", "GOOGL: Bybit GOOGLUSDT perp; GOOG: IBKR"),
    Cand("BRKA_BRKB", "SC", "BRK-A", "BRK-B", "yfd", 3, 0.5, "1 Berkshire A converts into 1,500 B at any time (B does not "
         "convert back): B cannot trade much above A/1500, a one-sided arbitrage bound.", "Conversion only one way; A's lot "
         "size (~$700 k a share) makes the A leg untradeable at our size.", "IBKR (BRKB also Bybit BRKBUSDT)",
         ratio_a=1500.0),
    Cand("FOXA_FOX", "SC", "FOXA", "FOX", "yfd", 2, 1, _SC + " FOXA non-voting, FOX voting.", "No conversion; vote premium "
         "moves with control events.", "IBKR"),
    Cand("NWSA_NWS", "SC", "NWSA", "NWS", "yfd", 2, 1, _SC + " NWSA non-voting, NWS voting.", "No conversion; NWS thinner.",
         "IBKR"),
    Cand("LEN_LENB", "SC", "LEN", "LEN-B", "yfd", 2, 0.5, _SC + " LEN-B carries 10 votes.", "No conversion; LEN-B is thin "
         "and hard to borrow.", "IBKR", fee_b=3.0, borrow_b=0.02),
    # ---------------------------------------------------------------- DLC: dual-listed companies
    Cand("CUK_CCL", "DLC", "CUK", "CCL", "yfd", 2, 1, "Carnival plc (CUK ADS) and Carnival Corp (CCL) are one economic "
         "enterprise under an equalisation agreement (equal dividends, liquidation rights); no conversion.",
         "No fungibility (Rosenthal-Young DLC mispricings persist for years); UK tax / index membership.", "IBKR"),
    Cand("RIO_RIOAX", "DLC", "RIO", "RIO.AX", "yfd", 2, 1, "Rio Tinto plc (RIO ADR, 1:1) and Rio Tinto Ltd (ASX) are one "
         "DLC with equalised dividends.", "No conversion; Australian franking credits make Ltd structurally dearer; "
         "asynchronous closes.", "IBKR (NYSE + ASX)", fx_b="AUDUSD=X", fx_mode="mul", fee_b=3.0, borrow_b=0.01),
    # ---------------------------------------------------------------- ADR vs home, FX adjusted
    Cand("TSM_2330", "ADR", "TSM", "2330.TW", "yfd", 2, 2, "1 TSM ADR = 5 TSMC shares. ADR -> shares conversion is free "
         "but shares -> ADR is capped by Taiwan's foreign-ownership quota, so the premium has a floor, not a ceiling.",
         "One-way conversion, quota, 0.3 % Taiwan sell tax, TWD capital controls.", "TSM: Bybit TSMUSDT perp; 2330: IBKR "
         "(TWSE)", ratio_a=5.0, fx_b="TWD=X", fx_mode="div", fee_b=16.0, borrow_b=0.03),
    Cand("BABA_9988", "ADR", "BABA", "9988.HK", "yfd", 3, 2, "1 BABA ADS = 8 HK shares, fully fungible both ways since "
         "the 2019 HK listing (conversion takes days).", "Conversion fee / time, HK stamp duty 0.1 %, HKD peg (tiny FX risk).",
         "BABA: Bybit BABAUSDT perp; 9988: IBKR (HKEX)", ratio_a=8.0, fx_b="HKD=X", fx_mode="div", fee_b=11.0,
         borrow_b=0.01),
    Cand("JD_9618", "ADR", "JD", "9618.HK", "yfd", 3, 2, "1 JD ADS = 2 HK Class A shares, fungible since the 2020 HK listing.",
         "As BABA_9988.", "JD: Bybit JDUSDT perp; 9618: IBKR (HKEX)", ratio_a=2.0, fx_b="HKD=X", fx_mode="div",
         fee_b=11.0, borrow_b=0.01),
    Cand("ASML_ASMLAS", "ADR", "ASML", "ASML.AS", "yfd", 3, 2, "ASML New York registry shares are the same ordinary shares "
         "(1:1) as Amsterdam's; transfer between registers.", "Register transfer time / fee, EUR/USD.",
         "ASML: Bybit ASMLUSDT perp; ASML.AS: IBKR (Euronext)", fx_b="EURUSD=X", fx_mode="mul", fee_b=3.0),
    Cand("NVO_NOVOB", "ADR", "NVO", "NOVO-B.CO", "yfd", 3, 2, "1 NVO ADR = 1 Novo Nordisk B share (depositary conversion).",
         "ADR fee, DKK/USD (DKK pegged to EUR).", "NVO: Bybit NVOUSDT perp; NOVO-B: IBKR (Copenhagen)", fx_b="DKK=X",
         fx_mode="div", fee_b=3.0),
    Cand("SHEL_SHELL", "ADR", "SHEL", "SHEL.L", "yfd", 3, 1, "1 SHEL ADS = 2 Shell plc shares (depositary conversion).",
         "UK stamp duty 0.5 % on share purchases (1.5 % SDRT risk on deposits), GBP/USD, pence quote.", "IBKR (NYSE + LSE)",
         ratio_a=2.0, fx_b="GBPUSD=X", fx_mode="mul", scale_b=0.01, fee_b=26.0,
         extra={"start": "2022-02-01"}),  # one Shell line and 1 ADS = 2 shares only since the 2022-01-31 unification
    # ---------------------------------------------------------------- IDX: near-identical indices, both legs Bybit
    Cand("SMH_SOXX", "IDX", "SMHUSDT", "SOXXUSDT", "bybit5", 2, 3, "Two US semiconductor ETFs (MVIS US Listed Semis 25 vs "
         "ICE Semiconductor): heavy overlap in the top holdings (near replication, beta from Johansen).",
         "Different weights / caps: an index-composition factor, not arbitrage; thin perps.", "Bybit SMHUSDT / SOXXUSDT",
         beta="johansen"),
    Cand("EWY_KODEX200", "IDX", "EWYUSDT", "KODEX200USDT", "bybit5", 2, 3, "EWY (MSCI Korea 25/50, USD) vs KODEX 200 "
         "(KOSPI 200, Seoul): the same Korean large caps; both perps quote USD (beta from Johansen).",
         "Index caps (Samsung 25 %), asynchronous sessions, KRW.", "Bybit EWYUSDT / KODEX200USDT", beta="johansen"),
    # ---------------------------------------------------------------- CRYPTO on Bybit (5m)
    Cand("ETHBTC_TRI", "CRYPTO5", "ETHBTCUSDT", "ETHUSDT/BTCUSDT", "bybit5", 3, 3, "Triangular identity on one venue: the "
         "ETHBTC perp must equal ETHUSDT / BTCUSDT up to the perps' funding premia.", "Three-leg costs; the ETHBTC perp is "
         "thin; funding differences.", "Bybit ETHBTCUSDT + ETHUSDT + BTCUSDT", kind="tri"),
    Cand("USDC_TRI", "CRYPTO5", "BTCUSDT", "BTCPERP*USDCUSDT", "bybit5", 3, 3, "Triangle: BTC/USDT = BTC/USDC x USDC/USDT; "
         "BTCUSDT vs the USDC perp hedged with the USDC/USDT perp (PAIRS' BTC_USDC left the USDC leg unhedged).",
         "Three legs, thin USDC legs.", "Bybit BTCUSDT + BTCPERP + USDCUSDT", kind="tri"),
    Cand("BASIS_BTC", "CRYPTO5", "BTCUSDT", "SPOT:BTCUSDT", "bybit5", 3, 2, "Perp vs spot: funding pulls the perp to the "
         "index (spot composite) every 8 h; cash-and-carry.", "Spot fees 10 bp a side (VIP0), margin borrow to short spot, "
         "funding.", "Bybit linear BTCUSDT + spot BTCUSDT", kind="basis", fee_b=10.0, maker_b=10.0),
    # ---------------------------------------------------------------- CRYPTO daily (yfinance, synchronous 00:00 UTC)
    Cand("STETH_ETH", "CRYPTOD", "STETH-USD", "ETH-USD", "yfd", 3, 0.5, "stETH redeems 1:1 for ETH through Lido's "
         "withdrawal queue since Shapella (2023-04); before that only the Curve pool tied it (soft).", "Withdrawal queue "
         "days-weeks, Lido slashing / smart-contract risk, DEX fees + gas; the staking yield (~3 %/yr) accrues to the "
         "stETH holder outside the price.", "Curve / DEX; Bybit spot if listed (research reference)", carry_a=0.03,
         fee_a=10.0, fee_b=10.0, borrow_a=0.04, borrow_b=0.03),
    Cand("WBTC_BTC", "CRYPTOD", "WBTC-USD", "BTC-USD", "yfd", 3, 0.5, "WBTC is minted / burned 1:1 against BTC by merchants "
         "(BitGo custody).", "Merchant KYC, mint / burn days, custodian risk (BiT Global 2024), DEX fees.",
         "DEX (research reference)", fee_a=10.0, fee_b=10.0, borrow_a=0.04, borrow_b=0.03),
    Cand("USDC_USDT", "CRYPTOD", "USDC-USD", "USDT-USD", "yfd", 3, 2, "Both stablecoins mint / redeem 1:1 in USD with the "
         "issuer (institutions, T+0-1).", "Issuer credit risk (USDC SVB 2023, USDT reserves), redemption minimums; "
         "tradeable via the Bybit USDCUSDT perp.", "Bybit USDCUSDT perp (data: yfinance spot)", fee_a=5.5, fee_b=5.5,
         borrow_a=0.0, borrow_b=0.0),
    # ---------------------------------------------------------------- FUT: physical margins (yfinance continuous fronts)
    Cand("CRACK321", "FUT", "RB=F+HO=F", "CL=F", "yfd", 1, 1, "3-2-1 crack: refiners buy 3 bbl crude and sell 2 bbl gasoline "
         "+ 1 bbl heating oil; refining capacity and run cuts bound the margin over months.", "Capacity takes years; "
         "seasonality; continuous-front roll dates differ between RB/HO and CL (data limitation).",
         "IBKR (NYMEX CL / RB / HO)", kind="crack", fee_a=1.0, fee_b=1.0, borrow_a=0.0, borrow_b=0.0),
    Cand("CRUSH", "FUT", "ZM=F+ZL=F", "ZS=F", "yfd", 1, 1, "Board crush: 1 bu soybeans -> 44 lb meal + 11 lb oil; "
         "crushers buy beans and sell products, so the gross processing margin mean-reverts over months.",
         "Plant capacity, seasonality, roll mismatches in continuous fronts.", "IBKR (CBOT ZS / ZM / ZL)", kind="crush",
         fee_a=1.0, fee_b=1.0, borrow_a=0.0, borrow_b=0.0),
    Cand("GC_SI", "CTRL", "GC=F", "SI=F", "yfd", 0, 1, "Control: gold / silver ratio; macro + industrial demand, no "
         "arbitrage (beta from Johansen).", "None: not an arbitrage.", "IBKR (COMEX)", beta="johansen", fee_a=1.0,
         fee_b=1.0, borrow_a=0.0, borrow_b=0.0),
]
BY_ID = {c.pid: c for c in C}
assert len(BY_ID) == len(C) == 40
assert not any(t in FORBIDDEN for c in C for t in (c.a, c.b))


def ranked() -> list[Cand]:
    """Pre-registered order: score desc, then mechanism desc, then pid."""
    return sorted(C, key=lambda c: (-c.score, -c.M, c.pid))


def families() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in C:
        out.setdefault(c.family, []).append(c.pid)
    return out
