"""Pair data for SPREADMM: lake flow_3s (point in time), instrument specs, fees, funding and the L1 queue calibration.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.data l1cal [--day 2026-11-13]

Every read goes through Lake.read_asof (known_ts <= as_of). The 3 s candle grid of the two legs is inner-joined: a
candle exists only when the collector saw both legs, and a jump of more than GAP_S seconds is a gap (the engine cancels
every resting order across it and marks the position through it).
"""

from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "spreadmm"
RAW = ROOT / "data" / "raw" / "spreadmm"
PART_BOOK = ROOT / "target" / "agent_part" / "bin" / "part-book.exe"
UA = {"User-Agent": "Mozilla/5.0 (AI_Trader research; public archives)"}
OB_URL = "https://quote-saver.bycsi.com/orderbook/linear/{s}/{d}_{s}_ob200.data.zip"
TR_URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"

GAP_S = 9  # more than two missing 3 s candles = a gap
CANDLE_S = 3

# pair -> (leg A, leg B). The spread is s = log(A) - beta * log(B). Roles are fixed here, before any P&L:
# "maker" = the less liquid leg by calibration turnover (11-07..11-30 flow_3s), "liquid" = the other one.
PAIRS: dict[str, dict] = {
    "XAU_XAUT": {"A": "XAUUSDT", "B": "XAUTUSDT", "mechanism": "same underlying (gold): XAUT is a token redeemable in "
                 "London gold bars, XAU a perp on spot gold; arbitrageurs who hold or redeem XAUT bound the basis"},
    "CL_BZ": {"A": "CLUSDT", "B": "BZUSDT", "mechanism": "WTI vs Brent: substitutable crudes linked by seaborne "
              "arbitrage (freight, quality); the Brent-WTI spread moves slowly relative to intraday noise"},
    "SPCX_TSLA": {"A": "SPCXUSDT", "B": "TSLAUSDT", "mechanism": "none (control): two Musk equities, no convergence "
                  "mechanism after the 12-07 merger termination (TSX: unit root at every frequency)"},
}


@dataclass
class Spec:
    symbol: str
    tick: float
    qty_step: float
    min_qty: float
    min_notional: float
    maker_bps: float
    taker_bps: float
    funding_interval_min: int
    symbol_type: str


def lake():
    from ai_trader.storage.lake import Lake

    return Lake()


def utc(s: str | datetime | pd.Timestamp) -> datetime:
    t = pd.Timestamp(s)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).to_pydatetime()


def specs(symbols: list[str], as_of: datetime) -> dict[str, Spec]:
    """Instrument rules (lake instruments, latest snapshot <= as_of) and fees (config/fees.yaml class resolution)."""
    fees = yaml.safe_load((ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))
    df = lake().read_asof("instruments", as_of, symbols=symbols).to_pandas()
    out = {}
    for s in symbols:
        r = df[df.symbol == s].sort_values("event_ts").iloc[-1]
        st = r.symbol_type or ""
        ov = (fees.get("symbols") or {}).get(s)
        cls = ov if isinstance(ov, str) else ("tradfi" if st in ("ETF", "stock", "commodity") else "crypto")
        k = ov if isinstance(ov, dict) else fees["classes"][cls]
        out[s] = Spec(s, float(r.tick_size), float(r.qty_step), float(r.min_qty), float(r.min_notional),
                      float(k["maker_bps"]), float(k["taker_bps"]), int(r.funding_interval_min), st)
    return out


def epoch_s(ts: pd.Series) -> np.ndarray:
    """Unix seconds, independent of the datetime resolution (pandas 3 defaults to us)."""
    t = pd.to_datetime(ts, utc=True)
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype(np.int64).to_numpy()


FLOW_COLS = ["event_ts", "symbol", "high", "low", "close", "mid", "spread_bps", "buy_notional", "sell_notional",
             "n_buy", "n_sell", "depth_bid_25", "depth_ask_25", "book_cov"]


def load_leg(sym: str, start: datetime, end: datetime, as_of: datetime) -> pd.DataFrame:
    # category filter is essential: XAUTUSDT also exists as a SPOT book in the lake (about 8 bp away from the perp);
    # mixing the two created a fake 3 s mean reversion (mistake logged 2026-12-08)
    df = lake().read_asof("flow_3s", as_of, symbols=[sym], start=start, end=end, columns=FLOW_COLS,
                          filters={"venue": "bybit", "category": "linear"}).to_pandas()
    df["t"] = epoch_s(df.event_ts)
    return df.drop(columns=["event_ts", "symbol"]).sort_values("t").drop_duplicates("t", keep="last")


def touch(mid: np.ndarray, spread_bps: np.ndarray, tick: float) -> tuple[np.ndarray, np.ndarray]:
    """Best bid / ask at the candle close from the close mid and the time-weighted spread, on the tick grid (an
    approximation: the spread is a candle average). At least one tick wide."""
    sp = np.maximum(np.round(mid * np.nan_to_num(spread_bps, nan=0.0) / 1e4 / tick), 1.0) * tick
    bid = np.floor((mid - sp / 2) / tick + 1e-6) * tick
    return np.round(bid, 8), np.round(bid + sp, 8)


def load_pair(pair: str, start: str, end: str, as_of: str | None = None, l1cal: dict | None = None) -> pd.DataFrame:
    """Joint 3 s grid of the two legs (suffixes _a / _b) with reconstructed touches, L1 queue estimates and gap flags."""
    p = PAIRS[pair]
    a_, b_ = p["A"], p["B"]
    st, en = utc(start), utc(end)
    ao = utc(as_of) if as_of else en
    sp = specs([a_, b_], ao)
    l1cal = l1cal if l1cal is not None else load_l1cal()
    legs = []
    for sym, suf in ((a_, "_a"), (b_, "_b")):
        d = load_leg(sym, st, en, ao)
        d = d[np.isfinite(d.mid) & (d.mid > 0)]
        bid, ask = touch(d.mid.to_numpy(), d.spread_bps.to_numpy(), sp[sym].tick)
        d["bid"], d["ask"] = bid, ask
        r = l1cal.get(sym, {}).get("ratio", 0.05)
        l1m = l1cal.get(sym, {}).get("l1_median_usd", 0.0)  # point in time: forward fill, else the 11-13 calibration
        d["l1_bid"] = (r * d.depth_bid_25.ffill()).fillna(l1m)
        d["l1_ask"] = (r * d.depth_ask_25.ffill()).fillna(l1m)
        legs.append(d.add_suffix(suf).rename(columns={"t" + suf: "t"}))
    df = legs[0].merge(legs[1], on="t", how="inner").sort_values("t").reset_index(drop=True)
    dt = np.diff(df.t.to_numpy(), prepend=df.t.iloc[0] - CANDLE_S)
    df["gap"] = dt > GAP_S
    for suf in ("_a", "_b"):
        df["lmid" + suf] = np.log(df["mid" + suf])
        # sigma_1m (bp) and 1 m turnover for the IX impact law: EWMA over ~1 h of 3 s candles
        r = np.diff(df["lmid" + suf].to_numpy(), prepend=df["lmid" + suf].iloc[0])
        r[df.gap.to_numpy()] = 0.0
        v = pd.Series(r**2).ewm(halflife=600, min_periods=100).mean().to_numpy()
        df["sig1m_bp" + suf] = np.sqrt(v * 20) * 1e4
        df["v1m" + suf] = pd.Series((df["buy_notional" + suf] + df["sell_notional" + suf]).to_numpy()).ewm(halflife=600, min_periods=100).mean().to_numpy() * 20
    df.attrs.update(pair=pair, A=a_, B=b_, specs={k: asdict(v) for k, v in sp.items()})
    return df


def funding(symbols: list[str], start: str, end: str, as_of: str | None = None) -> pd.DataFrame:
    st, en = utc(start), utc(end)
    df = lake().read_asof("funding", utc(as_of) if as_of else en, symbols=symbols, start=st, end=en).to_pandas()
    df["t"] = epoch_s(df.event_ts)
    return df[["symbol", "t", "rate"]].sort_values("t")


# ------------------------------------------------------------------ L1 queue calibration (one public ob200 day)
def _get(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def reduce_ob(zip_path: Path) -> pd.DataFrame:
    """ob200 zip -> 1 s L1 frame (ts ms, bid1, ask1, bid1_size, ask1_size, mid, rel_spread_bp, depth_*) via part-book."""
    from ai_trader.research.participants import BOOK_COLS

    out = zip_path.with_suffix(".f64")
    r = subprocess.run([str(PART_BOOK), str(zip_path), str(out), "--bin-ms", "1000"], capture_output=True, text=True, check=True)
    qa = json.loads(r.stdout.strip().splitlines()[-1])
    a = np.fromfile(out, dtype="<f8").reshape(-1, len(BOOK_COLS))
    out.unlink()
    df = pd.DataFrame(a, columns=BOOK_COLS)
    df.attrs["qa"] = qa
    return df


def l1_calibrate(day: str = "2026-11-13", symbols: list[str] | None = None, keep_zip: bool = False) -> dict:
    """Median L1 notional per side from one ob200 day, and its ratio to the lake's flow_3s depth_25 the same day."""
    symbols = symbols or sorted({p[k] for p in PAIRS.values() for k in ("A", "B")})
    res = load_l1cal()
    d0 = utc(day)
    d1 = d0 + pd.Timedelta("1D")
    for s in symbols:
        z = RAW / day / f"{s}_ob200.zip"
        if not z.exists():
            print(f"{s}: no ob200 zip for {day} yet", flush=True)
            continue
        ob = reduce_ob(z)
        ok = np.isfinite(ob.mid) & (ob.mid > 0)
        ob = ob[ok]
        (OUT / "l1").mkdir(parents=True, exist_ok=True)
        ob[["ts", "bid1", "ask1", "bid1_size", "ask1_size", "mid"]].to_parquet(OUT / "l1" / f"{s}_{day}.parquet")
        l1 = 0.5 * (ob.bid1_size + ob.ask1_size) * ob.mid
        fl = load_leg(s, d0, d1, d1 + pd.Timedelta("2D"))
        dep = 0.5 * (fl.depth_bid_25 + fl.depth_ask_25)
        ratio = float(np.nanmedian(l1) / np.nanmedian(dep)) if np.nanmedian(dep) > 0 else float("nan")
        one_tick = float(np.mean(ob.ask1 - ob.bid1 <= 1.5 * float(np.nanmedian(ob.ask1 - ob.bid1))))
        res[s] = {"day": day, "l1_median_usd": float(np.nanmedian(l1)), "l1_q10_usd": float(np.nanpercentile(l1, 10)),
                  "l1_q90_usd": float(np.nanpercentile(l1, 90)), "flow_depth25_median": float(np.nanmedian(dep)),
                  "ratio": ratio, "spread_bp_median": float(np.nanmedian(ob.rel_spread_bp)), "min_spread_share": one_tick,
                  "ob_rows": int(len(ob)), "qa": ob.attrs.get("qa")}
        print(s, json.dumps(res[s]), flush=True)
        if not keep_zip:
            z.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "l1cal.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def load_l1cal() -> dict:
    f = OUT / "l1cal.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def trades_tape(sym: str, day: str) -> pd.DataFrame:
    """Public trade tape of one day (tick level), used to validate the 3 s fill model (not the main simulation)."""
    f = _get(TR_URL.format(s=sym, d=day), RAW / day / f"{sym}_trades.csv.gz")
    with gzip.open(f, "rt") as fh:
        df = pd.read_csv(fh)
    df["ts_ms"] = (df.timestamp * 1000).round().astype(np.int64)
    return df[["ts_ms", "side", "size", "price"]].sort_values("ts_ms", kind="stable")


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if argv[:1] == ["l1cal"]:
        day = argv[argv.index("--day") + 1] if "--day" in argv else "2026-11-13"
        l1_calibrate(day)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

_ = (math, UTC)  # keep imports used by type checkers quiet
