"""XSEW data: point-in-time 1h panels for the hierarchical-EWMA cross-sectional study (block XSEW, H-XSEW-1..22).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_data build      -> data/research/xsew/panels/*.npz

Panels (registered in research/hypotheses_pending/XSEW.yaml):
  lake   the lake's Bybit linear crypto perps (1h last-price bars, Lake.read_asof with known_ts and close_ts <= AS_OF) and the
         lake funding table. TradFi perps, gold tokens and SPYUSDT are excluded. In practice the 23 trend perps carry the
         history; the other lake crypto perps start 2026-11-05 and never pass the 90-day history floor.
  tradfi the TradFi perps of the T list (descriptive only).
  ix     the IX research cache (data/research/ix/raw/k1d + funding): 198 of today's survivors, DAILY bars only, 2024-01 ..
         2026-12-05 (breadth check H-XSEW-22).
The live_xs_v4 cache (data/research/xs_v4/raw) is never read: the live loop rewrites it hourly.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "xsew"
PANELS = OUT / "panels"
AS_OF = datetime(2026, 12, 14, 0, 0, tzinfo=UTC)
AS_MS = int(AS_OF.timestamp() * 1000)
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
CUT_MS = int(CUTOFF.timestamp() * 1000)
H_MS, DAY_MS = 3_600_000, 86_400_000

UNIVERSE_L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
              "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()
TRADFI_T = ("XAUUSDT XAGUSDT CLUSDT BZUSDT PAXGUSDT XAUTUSDT TSLAUSDT INTCUSDT GOOGLUSDT AAPLUSDT MSTRUSDT NVDAUSDT MUUSDT "
            "QQQUSDT SOXLUSDT SPCXUSDT").split()
# everything that is not a crypto perp (the stock / ETF / FX perps listed 2026-11-05 included); SPYUSDT is never read
NON_CRYPTO = set(TRADFI_T) | {"SPYUSDT", "USD1USDT", "USDJPYUSDT", "EURUSDUSDT", "IWMUSDT", "TLTUSDT", "SMHUSDT", "XLEUSDT",
                              "GDXUSDT", "UVXYUSDT", "IBITUSDT", "CRWVUSDT", "IRENUSDT", "CORZUSDT", "COINUSDT", "HOODUSDT",
                              "MARAUSDT", "CRCLUSDT", "AMDSTOCKUSDT", "AVGOUSDT", "TSMUSDT", "METAUSDT", "MSFTUSDT", "ORCLUSDT"}


def refuse_spy(symbols: list[str]) -> list[str]:
    if "SPYUSDT" in symbols:
        raise ValueError("SPYUSDT is never used")
    return symbols


def segment_of_ms(ms: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(ms) >= CUT_MS, "clean_holdout", "llm_in_sample")


@dataclass
class Panel:
    """A regular 1h (or 1d for `ix`) grid. Row i is the bar [t0 + i step, t0 + (i + 1) step); its close time is t0 + (i + 1) step."""

    name: str
    syms: list[str]
    t0: int                      # ms of row 0's open (a UTC midnight)
    step: int                    # H_MS or DAY_MS
    O: np.ndarray                # (n, K) raw bars (NaN = missing)
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    TO: np.ndarray               # turnover USD
    fund: dict = field(default_factory=dict)   # sym -> (settlement ms, rate)

    @property
    def K(self) -> int:
        return len(self.syms)

    @property
    def n(self) -> int:
        return self.C.shape[0]

    def close_ms(self) -> np.ndarray:
        return self.t0 + (np.arange(self.n, dtype=np.int64) + 1) * self.step


def ffill_life(C: np.ndarray) -> np.ndarray:
    """Forward fill each column inside its life (NaN before the first bar)."""
    Cf = C.copy()
    n = C.shape[0]
    for j in range(C.shape[1]):
        v = Cf[:, j]
        ok = np.isfinite(v)
        if not ok.any():
            continue
        idx = np.where(ok, np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        f = v[idx]
        f[: int(np.argmax(ok))] = np.nan
        Cf[:, j] = f
    return Cf


def assemble(name: str, rows: dict[str, pl.DataFrame], fund: dict, step: int, end_ms: int) -> Panel:
    """rows: sym -> DataFrame(ts [open ms], open, high, low, close, turnover) of CLOSED bars (close <= end_ms)."""
    syms = sorted(rows)
    refuse_spy(syms)
    tmin = min(int(r["ts"].min()) for r in rows.values())
    t0 = (tmin // DAY_MS) * DAY_MS
    n = int((end_ms - t0) // step)
    K = len(syms)
    arr = {k: np.full((n, K), np.nan) for k in ("open", "high", "low", "close", "turnover")}
    for j, s in enumerate(syms):
        r = rows[s]
        ix = ((r["ts"].to_numpy().astype(np.int64) - t0) // step).astype(np.int64)
        ok = (ix >= 0) & (ix < n)
        for k in arr:
            arr[k][ix[ok], j] = r[k].to_numpy().astype(float)[ok]
    bad = ~((arr["low"] > 0) & (arr["high"] >= np.fmax(arr["open"], arr["close"])) & (arr["low"] <= np.fmin(arr["open"], arr["close"])))
    bad &= np.isfinite(arr["close"])
    for k in arr:  # price sanity (data audit 2026-11-07): impossible bars dropped
        arr[k][bad] = np.nan
    return Panel(name, syms, t0, step, arr["open"], arr["high"], arr["low"], arr["close"], arr["turnover"], fund)


def _cap_duckdb() -> None:
    from ai_trader.research import port_study as P

    P._cap_duckdb()


def build_lake(kind: str = "crypto") -> Panel:
    from ai_trader.storage.lake import Lake

    _cap_duckdb()
    lake = Lake()
    import glob

    fs = glob.glob(str(ROOT / "data/lake/bars/venue=bybit/price_type=last/freq=1h/**/*.parquet"), recursive=True)
    allsym = sorted(pl.scan_parquet(fs).select("symbol").unique().collect()["symbol"].to_list())
    if kind == "crypto":
        syms = [s for s in allsym if s.endswith("USDT") and s not in NON_CRYPTO]
    else:
        syms = [s for s in TRADFI_T if s in allsym]
    syms = refuse_spy(syms)
    rows = {}
    for s in syms:
        b = lake.bars(s, "1h", AS_OF).select("event_ts", "close_ts", "open", "high", "low", "close", "turnover").sort("event_ts")
        b = b.filter(pl.col("close_ts") <= AS_OF).unique("event_ts", keep="last").sort("event_ts")
        if b.height < 24 * 30:
            continue
        rows[s] = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "open", "high", "low", "close", "turnover")
    f = lake.read_asof("funding", AS_OF, symbols=list(rows), filters={"venue": "bybit"}).select("symbol", "event_ts", "rate")
    fund = {}
    for s in rows:
        g = f.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
        fund[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].cast(pl.Float64).to_numpy())
    return assemble("lake" if kind == "crypto" else "tradfi", rows, fund, H_MS, AS_MS)


def build_ix() -> Panel:
    raw = ROOT / "data" / "research" / "ix" / "raw"
    rows, fund = {}, {}
    for p in sorted((raw / "k1d").glob("*.parquet")):
        s = p.stem
        if s in NON_CRYPTO or s in {"SPYUSDT"}:
            continue
        k = pl.read_parquet(p).with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts"))
        k = k.filter(pl.col("ts") + DAY_MS <= AS_MS).unique("ts", keep="last").sort("ts")
        if k.height < 120:
            continue
        rows[s] = k.select("ts", "open", "high", "low", "close", "turnover")
        fp = raw / "funding" / f"{s}.parquet"
        if fp.is_file():
            g = pl.read_parquet(fp).with_columns(pl.col("ts").dt.epoch("ms").alias("ms")).filter(pl.col("ms") <= AS_MS)
            g = g.unique("ms", keep="last").sort("ms")
            fund[s] = (g["ms"].to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float))
        else:
            fund[s] = (np.zeros(0, np.int64), np.zeros(0))
    end = max(int(r["ts"].max()) for r in rows.values()) + DAY_MS
    return assemble("ix", rows, fund, DAY_MS, min(end, AS_MS))


def save(p: Panel) -> Path:
    PANELS.mkdir(parents=True, exist_ok=True)
    path = PANELS / f"{p.name}.npz"
    fm = {f"f_ms_{s}": p.fund.get(s, (np.zeros(0, np.int64), np.zeros(0)))[0] for s in p.syms}
    fr = {f"f_rt_{s}": p.fund.get(s, (np.zeros(0, np.int64), np.zeros(0)))[1] for s in p.syms}
    np.savez_compressed(path, syms=np.array(p.syms), t0=p.t0, step=p.step, O=p.O, H=p.H, L=p.L, C=p.C, TO=p.TO, **fm, **fr)
    return path


def load(name: str) -> Panel:
    z = np.load(PANELS / f"{name}.npz", allow_pickle=False)
    syms = [str(s) for s in z["syms"]]
    fund = {s: (z[f"f_ms_{s}"], z[f"f_rt_{s}"]) for s in syms}
    return Panel(name, syms, int(z["t0"]), int(z["step"]), z["O"], z["H"], z["L"], z["C"], z["TO"], fund)


def describe(p: Panel) -> dict:
    cms = p.close_ms()
    out = {"name": p.name, "K": p.K, "rows": p.n, "start": str(datetime.fromtimestamp(p.t0 / 1000, UTC)),
           "end": str(datetime.fromtimestamp(int(cms[-1]) / 1000, UTC)), "symbols": {}}
    for j, s in enumerate(p.syms):
        ok = np.isfinite(p.C[:, j])
        if not ok.any():
            continue
        a, b = int(np.argmax(ok)), int(len(ok) - 1 - np.argmax(ok[::-1]))
        out["symbols"][s] = {"first": str(datetime.fromtimestamp(int(cms[a] - p.step) / 1000, UTC)),
                             "last": str(datetime.fromtimestamp(int(cms[b] - p.step) / 1000, UTC)),
                             "bars": int(ok.sum()), "missing_in_life": int((~ok[a:b + 1]).sum()),
                             "funding_n": int(len(p.fund.get(s, ([], []))[0]))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    todo = a.only.split(",") if a.only else ["lake", "tradfi", "ix"]
    meta = {}
    for name in todo:
        p = build_lake("crypto") if name == "lake" else build_lake("tradfi") if name == "tradfi" else build_ix()
        save(p)
        meta[name] = describe(p)
        print(name, p.K, p.n, meta[name]["start"], meta[name]["end"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / "panels_meta.json"
    old = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    old.update(meta)
    mp.write_text(json.dumps(old, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
