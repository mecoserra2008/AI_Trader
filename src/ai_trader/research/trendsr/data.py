"""TRENDSR data: yfinance continuous futures (+ cash-index proxies), roll-gap handling, the 40-ETF XTA set and the
universe-L crypto perps (TRX C bars, Bybit lake 1d / 4h).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendsr.data fetch     # new yfinance tickers
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendsr.data coverage  # rows / dates only

Registered: research/hypotheses_pending/TRENDSR.yaml. Outputs under data/research/trendsr (git-ignored). Never SPY / SPYUSDT.

Roll handling (registered): yfinance '=F' series are the front contract spliced without adjustment. A roll shows up in the
overnight gap of the first session on the new contract (open and close of that bar are both on the new contract). Roll days
are detected per instrument from the expected roll calendar (contract cycle: a window of business days around each
listed-month expiry) as the day in the window with the largest |overnight log gap| relative to the ex-ante gap sigma,
accepted when that ratio exceeds 2 OR the volume ratio V_t / V_{t-1} > 2.5 (Yahoo switches contracts when the new one
becomes front, so volume jumps). On an accepted roll day the overnight gap is removed from returns and from the Panama
(additive back-adjusted) price, i.e. the close-to-close change is replaced by the open-to-close change of the new contract.
The removed gap is also the roll-gap-implied carry estimate (F1 -> F2 spread at the roll), held until the next roll.
Variants: RAW (no adjustment), COTX (4-sigma proxy-confirmed zeroing, as cotx_data.clean_returns).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "trendsr"
RAW = OUT / "raw"
COTX_RAW = ROOT / "data" / "research" / "cotx" / "raw"
XTA_RAW = ROOT / "data" / "research" / "xta" / "raw"
TRX_BARS = ROOT / "data" / "research" / "trx" / "bars"
CUTOFF = pd.Timestamp("2026-07-01")
LIVE_START = pd.Timestamp("2026-01-02")

# their code (Live/instrument_mapping.csv) -> (yfinance ticker, class, tier, currency, multiplier in Yahoo quote units,
#   tick in Yahoo units, roll months (contract cycle, F..Z letters; '' = no roll), expiry day-of-month anchor)
# tier: F = the same future on yfinance; S = spot / cash index proxy (no roll, price return); '-' = not sourceable (gap).
M_ALL = "FGHJKMNQUVXZ"
UNIVERSE: dict[str, tuple] = {
    # FX (CME quarterly, expiry 3rd Wednesday of H M U Z; Yahoo rolls around expiry)
    "6A": ("6A=F", "FX", "F", "USD", 100_000, 0.00005, "HMUZ", 15),
    "6B": ("6B=F", "FX", "F", "USD", 62_500, 0.0001, "HMUZ", 15),
    "6C": ("6C=F", "FX", "F", "USD", 100_000, 0.00005, "HMUZ", 15),
    "6E": ("6E=F", "FX", "F", "USD", 125_000, 0.00005, "HMUZ", 15),
    "6J": ("6J=F", "FX", "F", "USD", 12_500_000, 0.0000005, "HMUZ", 15),
    "6M": ("6M=F", "FX", "F", "USD", 500_000, 0.00001, "HMUZ", 15),
    "6N": ("6N=F", "FX", "F", "USD", 100_000, 0.00005, "HMUZ", 15),
    "6S": ("6S=F", "FX", "F", "USD", 125_000, 0.00005, "HMUZ", 15),
    "DX": ("DX-Y.NYB", "FX", "S", "USD", 1_000, 0.005, "", 0),
    # STIR
    "SR3": ("SR3=F", "STIR", "F", "USD", 2_500, 0.0025, "HMUZ", 15),
    "LEU9": (None, "STIR", "-", "EUR", 2_500, 0.005, "", 0),
    "SO3": (None, "STIR", "-", "GBP", 2_500, 0.0025, "", 0),
    # Vol
    "VX": ("VX=F", "Vol", "F", "USD", 1_000, 0.05, M_ALL, 18),
    # Bonds (US quarterly, first-notice end of month before delivery: Yahoo rolls late in the prior month)
    "ZT": ("ZT=F", "Bond", "F", "USD", 2_000, 1 / 256, "HMUZ", 18),
    "ZF": ("ZF=F", "Bond", "F", "USD", 1_000, 1 / 128, "HMUZ", 18),
    "ZN": ("ZN=F", "Bond", "F", "USD", 1_000, 1 / 64, "HMUZ", 18),
    "ZB": ("ZB=F", "Bond", "F", "USD", 1_000, 1 / 32, "HMUZ", 18),
    "UB": ("UB=F", "Bond", "F", "USD", 1_000, 1 / 32, "HMUZ", 18),
    "FGBS9": (None, "Bond", "-", "EUR", 1_000, 0.005, "", 0),
    "FGBM9": (None, "Bond", "-", "EUR", 1_000, 0.01, "", 0),
    "FGBL9": (None, "Bond", "-", "EUR", 1_000, 0.01, "", 0),
    "LLG": (None, "Bond", "-", "GBP", 1_000, 0.01, "", 0),
    "CGB": (None, "Bond", "-", "CAD", 1_000, 0.01, "", 0),
    "YXT4": (None, "Bond", "-", "AUD", 1_000, 0.0025, "", 0),
    "SJB": (None, "Bond", "-", "JPY", 100_000, 0.01, "", 0),
    # Equity indices
    "ES": ("ES=F", "Equity", "F", "USD", 50, 0.25, "HMUZ", 15),
    "NQ": ("NQ=F", "Equity", "F", "USD", 20, 0.25, "HMUZ", 15),
    "EMD": ("EMD=F", "Equity", "F", "USD", 100, 0.1, "HMUZ", 15),
    "RTY": ("RTY=F", "Equity", "F", "USD", 50, 0.1, "HMUZ", 15),
    "NIY": ("NIY=F", "Equity", "F", "JPY", 500, 5.0, "HMUZ", 10),
    "FESX9": ("^STOXX50E", "Equity", "S", "EUR", 10, 1.0, "", 0),
    "FDAX9": ("^GDAXI", "Equity", "S", "EUR", 25, 1.0, "", 0),
    "LFT9": ("^FTSE", "Equity", "S", "GBP", 10, 0.5, "", 0),
    "HSI": ("^HSI", "Equity", "S", "HKD", 50, 1.0, "", 0),
    "YAP4": ("^AXJO", "Equity", "S", "AUD", 25, 1.0, "", 0),
    "SXF": ("^GSPTSE", "Equity", "S", "CAD", 200, 0.1, "", 0),
    # Energy / carbon
    "CL": ("CL=F", "OilGas", "F", "USD", 1_000, 0.01, M_ALL, 20),
    "BRN": ("BZ=F", "OilGas", "F", "USD", 1_000, 0.01, M_ALL, -1),
    "RB": ("RB=F", "OilGas", "F", "USD", 42_000, 0.0001, M_ALL, -1),
    "HO": ("HO=F", "OilGas", "F", "USD", 42_000, 0.0001, M_ALL, -1),
    "NG": ("NG=F", "OilGas", "F", "USD", 10_000, 0.001, M_ALL, -3),
    "GAS": (None, "OilGas", "-", "USD", 100, 0.25, "", 0),
    "EUA": (None, "Carbon", "-", "EUR", 1_000, 0.01, "", 0),
    # Metals
    "GC": ("GC=F", "Metals", "F", "USD", 100, 0.1, "GJMQVZ", -1),
    "SI": ("SI=F", "Metals", "F", "USD", 5_000, 0.005, "HKNUZ", -1),
    "HG": ("HG=F", "Metals", "F", "USD", 25_000, 0.0005, "HKNUZ", -1),
    "PL": ("PL=F", "Metals", "F", "USD", 50, 0.1, "FJNV", -1),
    "PA": ("PA=F", "Metals", "F", "USD", 100, 0.5, "HMUZ", -1),
    # Ags / softs / livestock
    "ZC": ("ZC=F", "Ags", "F", "USD", 50, 0.25, "HKNUZ", 13),
    "ZS": ("ZS=F", "Ags", "F", "USD", 50, 0.25, "FHKNQUX", 13),
    "ZL": ("ZL=F", "Ags", "F", "USD", 600, 0.01, "FHKNQUVZ", 13),
    "ZM": ("ZM=F", "Ags", "F", "USD", 100, 0.1, "FHKNQUVZ", 13),
    "ZW": ("ZW=F", "Ags", "F", "USD", 50, 0.25, "HKNUZ", 13),
    "CC": ("CC=F", "Ags", "F", "USD", 10, 1.0, "HKNUZ", -3),
    "KC": ("KC=F", "Ags", "F", "USD", 375, 0.05, "HKNUZ", -3),
    "SB": ("SB=F", "Ags", "F", "USD", 1_120, 0.01, "HKNV", -1),
    "CT": ("CT=F", "Ags", "F", "USD", 500, 0.01, "HKNVZ", -3),
    "RS": (None, "Ags", "-", "CAD", 20, 0.1, "", 0),
    "LE": ("LE=F", "Ags", "F", "USD", 400, 0.025, "HKNUXF", -1),
    "HE": ("HE=F", "Ags", "F", "USD", 400, 0.025, "GJKMNQVZ", 14),
    "GF": ("GF=F", "Ags", "F", "USD", 500, 0.025, "GJKMUVXZ", -1),
    # Crypto (CME)
    "BTC": ("BTC=F", "Crypto", "F", "USD", 5, 5.0, M_ALL, -1),
    "ETH": ("ETH=F", "Crypto", "F", "USD", 50, 0.5, M_ALL, -1),
}
FX_TICKERS = {"EUR": "EURUSD=X", "GBP": "GBPUSD=X", "JPY": "JPYUSD=X", "HKD": "HKDUSD=X", "AUD": "AUDUSD=X", "CAD": "CADUSD=X"}
EXTRA = ["IVV", "IEF", "^IRX"]          # 60/40 proxy (IVV = S&P proxy, never SPY) and T-bill
FORBIDDEN = {"SPY", "SPYUSDT"}
COMMISSION_SIDE = 2.50                   # USD per contract per side (all-in: broker + exchange + clearing)

# XTA 40-ETF set (research/hypotheses.yaml H-XTA-1), cost tiers per side in bp (doubled before 2010)
ETF_TIERS = {
    2: "QQQ IWM DIA EFA EEM EWJ XLK XLF XLE XLV XLI XLY XLP XLU XLB VNQ SHY IEF TLT TIP LQD HYG GLD".split(),
    5: "MDY EWG EWZ SLV USO UUP FXE DBC".split(),
    10: "FXY FXB FXA FXC FXF CPER BNO UNG DBA".split(),
}
ETF_CLASS = {**{t: "eq_index" for t in "QQQ IWM DIA MDY EFA EEM EWJ EWG EWZ".split()},
             **{t: "eq_sector" for t in "XLK XLF XLE XLV XLI XLY XLP XLU XLB VNQ".split()},
             **{t: "rates" for t in "SHY IEF TLT TIP LQD HYG".split()},
             **{t: "metals" for t in "GLD SLV CPER".split()}, **{t: "energy" for t in "USO BNO UNG".split()},
             **{t: "fx" for t in "UUP FXE FXY FXB FXA FXC FXF".split()}, **{t: "commod" for t in "DBA DBC".split()}}

MAJORS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT",
          "DOTUSDT", "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT",
          "SUIUSDT", "ENAUSDT", "HYPEUSDT"]


def _fname(tk: str) -> str:
    return tk.replace("=", "_").replace("^", "IX_") + ".parquet"


def raw_path(tk: str) -> Path | None:
    for d, name in ((RAW, _fname(tk)), (COTX_RAW, tk.replace("=", "_").replace("^", "") + ".parquet"), (XTA_RAW, _fname(tk))):
        p = d / name
        if p.exists():
            return p
    return None


def fetch(force: bool = False) -> dict:
    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    want = [v[0] for v in UNIVERSE.values() if v[0]] + list(FX_TICKERS.values()) + EXTRA
    log = {}
    for tk in want:
        assert tk.upper() not in FORBIDDEN
        if not force and raw_path(tk) is not None:
            log[tk] = "cached"
            continue
        futures = tk.endswith("=F")
        d = pd.DataFrame()
        for k in range(3):
            try:
                d = yf.Ticker(tk).history(period="max", auto_adjust=not futures, actions=False)
                break
            except Exception as e:  # noqa: BLE001
                log[tk] = f"error {str(e)[:60]}"
                time.sleep(2 + k)
        if d is None or d.empty:
            log[tk] = "empty"
            continue
        d = d.reset_index()
        d["date"] = pd.to_datetime(d["Date"]).dt.tz_localize(None).dt.normalize()
        d = d[["date", "Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
        d.to_parquet(RAW / _fname(tk))
        log[tk] = {"rows": len(d), "start": str(d.date.min().date()), "end": str(d.date.max().date())}
        print(tk, log[tk], flush=True)
        time.sleep(0.4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fetch_log.json").write_text(json.dumps(log, indent=1, default=str))
    return log


def load_px(tk: str) -> pd.DataFrame | None:
    p = raw_path(tk)
    if p is None:
        return None
    d = pd.read_parquet(p).dropna(subset=["close"])
    d = d.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    d = d[d.index.day_of_week < 5]
    d = d[d.close > 0]
    if len(d) < 30:
        return None
    return d


def coverage() -> dict:
    cov = {}
    for code, (tk, cls, tier, *_r) in UNIVERSE.items():
        if tk is None:
            cov[code] = {"tier": "-", "ticker": None, "note": "not on yfinance"}
            continue
        d = load_px(tk)
        if d is None:
            cov[code] = {"tier": "-", "ticker": tk, "note": "no usable history"}
            continue
        cov[code] = {"tier": tier, "ticker": tk, "class": cls, "start": str(d.index.min().date()),
                     "end": str(d.index.max().date()), "rows": int(len(d)),
                     "open_missing_or_eq_close": float(((d.open <= 0) | d.open.isna() | (d.open == d.close)).mean())}
    (OUT / "coverage.json").write_text(json.dumps(cov, indent=1))
    return cov


# ------------------------------------------------------------------------------------------------ roll calendar / gaps
def _expiry_windows(index: pd.DatetimeIndex, months: str, anchor: int, half: int = 6) -> np.ndarray:
    """Boolean mask of sessions inside +-`half` business days of each expected roll anchor.

    anchor > 0: day of month in the contract month (e.g. 15 ~ 3rd-week expiries); anchor <= 0: business days before the
    end of the month PRECEDING the contract month (first-notice style rolls, -1 = last business day)."""
    if not months:
        return np.zeros(len(index), bool)
    mm = [M_ALL.index(c) + 1 for c in months]
    years = range(index.min().year - 1, index.max().year + 2)
    anchors = []
    for y in years:
        for m in mm:
            if anchor > 0:
                anchors.append(pd.Timestamp(y, m, min(anchor, 28)))
            else:
                prev = pd.Timestamp(y, m, 1) - pd.offsets.BDay(1)
                anchors.append(prev - pd.offsets.BDay(-anchor - 1) if anchor < -1 else prev)
    anchors = pd.DatetimeIndex(sorted(anchors))
    pos = np.searchsorted(index.values, anchors.values)
    mask = np.zeros(len(index), bool)
    for p in pos:
        lo, hi = max(0, p - half), min(len(index), p + half + 1)
        mask[lo:hi] = True
    return mask


def roll_frame(code: str, mode: str = "cal") -> pd.DataFrame | None:
    """Daily frame for one futures/proxy code: close, open, raw close, adjusted close (Panama, additive), simple returns
    r_cc (close-close, roll-cleaned), r_gap (prev close -> open, roll gap removed), r_day (open -> close), roll flag,
    carry estimate (annualised log F1/F2 from the last detected roll gap; NaN before the first roll).

    mode: 'cal' (registered primary: calendar window + gap/volume test), 'raw' (no adjustment), 'cotx' (4-sigma rule)."""
    tk, cls, tier, ccy, mult, tick, months, anchor = UNIVERSE[code]
    if tk is None:
        return None
    d = load_px(tk)
    if d is None:
        return None
    c = d.close.astype(float).copy()
    o = d.open.astype(float).copy()
    # bad open (missing, <= 0, equal to the close, or outside [low, high]): the bar's fill is its CLOSE (conservative,
    # a full-session lag), so r_gap = the whole close-to-close move and r_day = 0 on that bar
    hi, lo = d.high.astype(float), d.low.astype(float)
    bad_o = ~np.isfinite(o) | (o <= 0) | (o == c) | (o > hi * 1.0001) | (o < lo * 0.9999)
    o = o.where(~bad_o, c)
    v = d.volume.astype(float).fillna(0.0) if "volume" in d else pd.Series(0.0, index=d.index)
    lg = np.log(o / c.shift(1))               # overnight gap (log); on bad-open bars this is the whole session move
    lg[bad_o] = np.nan if tier == "F" else lg[bad_o]
    roll = np.zeros(len(c), bool)
    if tier == "F" and mode != "raw":
        x = lg.to_numpy()
        # ex-ante gap sigma: EWMA of squared gaps OUTSIDE roll windows (lambda 0.97), known at t-1
        win = _expiry_windows(d.index, months, anchor)
        s2 = np.full(len(x), np.nan)
        var = np.nan
        for i in range(len(x)):
            s2[i] = var
            xi = x[i]
            if np.isfinite(xi) and not win[i]:
                var = xi * xi if not np.isfinite(var) else 0.97 * var + 0.03 * xi * xi
        sg = np.sqrt(s2)
        if mode == "cal":
            vr = (v / v.shift(1).replace(0, np.nan)).to_numpy()
            # group consecutive window sessions, pick the strongest candidate per window
            idx = np.flatnonzero(win)
            if len(idx):
                groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
                for g in groups:
                    z = np.abs(x[g]) / sg[g]
                    z = np.where(np.isfinite(z), z, 0.0)
                    vg = np.where(np.isfinite(vr[g]), vr[g], 0.0)
                    score = z + (vg > 2.5) * 10.0       # a volume switch dominates
                    j = int(np.argmax(score))
                    if z[j] > 2.0 or vg[j] > 2.5:
                        roll[g[j]] = True
        elif mode == "cotx":
            r_cc = np.log(c / c.shift(1)).to_numpy()
            roll = np.isfinite(r_cc) & np.isfinite(sg) & (np.abs(r_cc) > 4 * np.maximum(sg, 1e-9) * 1.5)
    # roll-cost days (both legs charged): the detected roll in each calendar window, else the window's middle session
    rollcost = roll.copy()
    if tier == "F":
        win2 = _expiry_windows(d.index, months, anchor)
        idx2 = np.flatnonzero(win2)
        if len(idx2):
            for g in np.split(idx2, np.flatnonzero(np.diff(idx2) > 1) + 1):
                if not roll[g].any():
                    rollcost[g[len(g) // 2]] = True
    gap_cash = (o - c.shift(1)).fillna(0.0)
    day_cash = (c - o)
    dP = gap_cash.where(~roll, 0.0) + day_cash           # adjusted price change
    dP.iloc[0] = 0.0
    adj = c.iloc[-1] - dP[::-1].cumsum()[::-1].shift(-1, fill_value=0.0)   # Panama: adj_T = raw_T, adj_{t} = adj_{t+1} - dP_{t+1}
    prev = c.shift(1)
    out = pd.DataFrame({"close": c, "open": o, "adj": adj, "volume": v}, index=d.index)
    out["r_gap"] = (gap_cash.where(~roll, 0.0) / prev).fillna(0.0)
    out["r_day"] = (day_cash / o).fillna(0.0)
    out["r_cc"] = (dP / prev).fillna(0.0)
    out["roll"] = roll
    out["rollcost"] = rollcost
    # roll-gap-implied carry: log(F1_old_close / F2_new_open) annualised by the expected spacing of listed months
    per_year = max(len(months), 1)
    rg = np.where(roll, -lg.to_numpy(), np.nan)
    out["carry"] = pd.Series(rg * per_year, index=d.index).ffill()
    out["tier"] = tier
    return out


def fx_series(ccy: str) -> pd.Series | None:
    if ccy == "USD":
        return None
    d = load_px(FX_TICKERS[ccy])
    return None if d is None else d.close


def etf_frame(tk: str) -> pd.DataFrame | None:
    d = load_px(tk)
    if d is None:
        return None
    c, o = d.close.astype(float), d.open.astype(float)
    o = o.where(np.isfinite(o) & (o > 0), c.shift(1)).fillna(c)
    prev = c.shift(1)
    out = pd.DataFrame({"close": c, "open": o, "adj": c, "volume": d.volume.astype(float)}, index=d.index)
    out["r_gap"] = (o / prev - 1).fillna(0.0)
    out["r_day"] = (c / o - 1).fillna(0.0)
    out["r_cc"] = (c / prev - 1).fillna(0.0)
    out["roll"] = False
    out["carry"] = np.nan
    out["tier"] = "E"
    return out


def irx() -> pd.Series:
    d = load_px("^IRX")
    return d.close / 100.0


def crypto_frames(tf: str = "1d") -> dict[str, pd.DataFrame]:
    """Universe L from the TRX C bars (Bybit lake last bars, cost = taker 5.5 bp + ALTWK half spread, funding per bar)."""
    cache = OUT / f"crypto_L_{tf}.parquet"
    if not cache.exists():
        import polars as pl

        (pl.scan_parquet(TRX_BARS / f"C_{tf}.parquet").filter(pl.col("sym").is_in(MAJORS))
         .select("sym", "ts", "open", "close", "turnover", "cost", "fund").sink_parquet(cache))
        return {}
    b = pd.read_parquet(cache)
    out = {}
    for s in MAJORS:
        x = b[b.sym == s].sort_values("ts").reset_index(drop=True)
        if len(x) < 50:
            continue
        x.index = pd.to_datetime(x.ts, unit="ms")
        c, o = x.close.astype(float), x.open.astype(float)
        prev = c.shift(1)
        f = pd.DataFrame({"close": c, "open": o, "adj": c, "volume": x.turnover.astype(float)}, index=x.index)
        f["r_gap"] = (o / prev - 1).fillna(0.0)
        f["r_day"] = (c / o - 1).fillna(0.0)
        f["r_cc"] = (c / prev - 1).fillna(0.0)
        f["roll"] = False
        f["carry"] = np.nan
        f["cost"] = x.cost.astype(float).values          # one-way fraction of notional (taker + half spread)
        f["fund"] = x.fund.astype(float).values          # funding rate sum settled within the bar (long pays if > 0)
        f["tier"] = "C"
        out[s] = f
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "coverage"
    if cmd == "fetch":
        print(json.dumps(fetch(force="--force" in sys.argv), indent=1, default=str))
    print(json.dumps(coverage(), indent=1))
