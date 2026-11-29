"""OFX (order flow by trader type), data layer: day plan, trade-archive reduction and print-level features.

Agent OFX, 2026-11-29. Report: research/reports/ofx_2026-11-29.md. Registry: H-OFX-1..n (research/hypotheses_pending/OFX.yaml).

A *print* is the run of fills that share a millisecond and a taker side (approximately one taker order; the PART /
micro_days definition, `micro_days.merge_orders`). Inputs:

* BTC ETH SOL XRP DOGE: PART's reduced per-print streams (data/research/participants/days/<d>/orders/<SYM>.parquet) and
  1 s ob200 book states with near-touch flows (book_1s), reused as they are.
* the other 18 universe-L perps: public.bybit.com/trading daily archives, downloaded to data/raw/OFX/, reduced to the same
  per-print schema under data/research/ofx/orders/<d>/<SYM>.parquet, raw deleted.

Every print feature uses only prints strictly earlier in time (or the print itself): trailing windows, previous gaps.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "ofx"
RAW = ROOT / "data" / "raw" / "OFX"
PART = ROOT / "data" / "research" / "participants" / "days"
TRADES_URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
CUTOFF = "2026-07-01"
DAY_MS = 86_400_000
SEED = 20261129

UNIVERSE_L = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT",
              "DOTUSDT", "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT",
              "SUIUSDT", "ENAUSDT", "HYPEUSDT")
PART5 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT")
# core = PART5 + the 3 non-PART names with the largest trade archives (2026-11-01 + 2025-09-02 bytes, measured 11-29
# before any fit): ENA 40.6 MB, HYPE 35.6 MB, LINK 27.0 MB (next: AVAX 21.5, AAVE 21.4).
CORE = PART5 + ("HYPEUSDT", "ENAUSDT", "LINKUSDT")
REST = tuple(s for s in UNIVERSE_L if s not in CORE)

# FIT (llm_in_sample) = the 12 PART pre-cutoff dates; REST names use 8 of them (drop the second date of each close pair)
FIT_CORE = ("2025-08-31", "2025-09-02", "2025-09-05", "2025-09-10", "2025-11-19", "2025-11-21", "2025-12-18", "2026-01-25",
            "2026-05-11", "2026-05-20", "2026-06-14", "2026-06-21")
FIT_REST = ("2025-08-31", "2025-09-05", "2025-11-19", "2025-12-18", "2026-01-25", "2026-05-11", "2026-05-20", "2026-06-21")
# HOLD (clean_holdout): every 3rd day 2026-10-09 .. 11-23 (16) inside PART coverage; REST names every 6th day (8)
HOLD_CORE = ("2026-10-09", "2026-10-12", "2026-10-15", "2026-10-18", "2026-10-21", "2026-10-24", "2026-10-27", "2026-10-30",
             "2026-11-02", "2026-11-05", "2026-11-08", "2026-11-11", "2026-11-14", "2026-11-17", "2026-11-20", "2026-11-23")
HOLD_REST = HOLD_CORE[::2]


def days_of(sym: str) -> list[str]:
    return list(FIT_CORE + HOLD_CORE) if sym in CORE else list(FIT_REST + HOLD_REST)


def plan() -> list[tuple[str, str]]:
    return [(d, s) for s in UNIVERSE_L for d in days_of(s)]


def segment_of(d: str) -> str:
    return "llm_in_sample" if d < CUTOFF else "clean_holdout"


def split_of(d: str) -> str:
    return "FIT" if d < CUTOFF else "HOLD"


def day0_ms(d: str) -> int:
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)


def orders_path(d: str, sym: str) -> Path:
    return (PART / d / "orders" / f"{sym}.parquet") if sym in PART5 else (OUT / "orders" / d / f"{sym}.parquet")


def book_path(d: str, sym: str) -> Path | None:
    p = PART / d / "book_1s" / f"{sym}.parquet"
    return p if sym in PART5 and p.exists() else None


def _log(msg: str) -> None:
    line = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {msg}"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "reduce_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def reduce_one(d: str, sym: str) -> dict[str, Any]:
    """Download one symbol-day archive, reduce to prints, delete the raw file."""
    from ai_trader.research.micro_days import (
        load_csv_trades,
        merge_orders,
        tick_estimate,
    )
    from ai_trader.research.participants import download

    dest = orders_path(d, sym)
    if dest.exists():
        return {"date": d, "symbol": sym, "status": "done"}
    raw = RAW / d / f"{sym}.csv.gz"
    r = download(TRADES_URL.format(s=sym, d=d), raw)
    if r["status"] != "ok":
        _log(f"{d} {sym} download {r}")
        return {"date": d, "symbol": sym, **r}
    tr = load_csv_trades(raw, day0_ms(d))
    od = merge_orders(tr)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    pl.DataFrame(od).write_parquet(tmp, compression="zstd")
    tmp.replace(dest)
    q = {"date": d, "symbol": sym, "status": "ok", "n_prints_raw": len(tr["ms"]), "n_prints": len(od["ms"]),
         "tick": tick_estimate(tr["price"]), "notional_usd": float(od["notional"].sum()), "raw_bytes": r["bytes"]}
    raw.unlink(missing_ok=True)
    with (OUT / "reduce_qa.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(q) + "\n")
    _log(f"{d} {sym} prints {q['n_prints']:,} ({q['n_prints_raw']:,} fills)")
    return q


def run_reduce(workers: int = 3) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    todo = [(d, s) for d, s in plan() if s not in PART5 and not orders_path(d, s).exists()]
    _log(f"reduce: {len(todo)} symbol-days to download")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda a: reduce_one(*a), todo))
    _log("reduce: done")


# ----------------------------------------------------------------------------------------------------------------------
# print-level features (point in time)
# ----------------------------------------------------------------------------------------------------------------------

GMM_FEATURES = ("rel_not", "ticks", "nfills", "dt_same", "react", "burst", "clip", "dt_clip", "clip_cv", "sigdig")
DEQUANT = ("ticks", "nfills", "burst", "clip", "sigdig")   # integer-valued before log1p: dequantised by U(0, 1) jitter


def tick_of(o: pl.DataFrame) -> float:
    from ai_trader.research.micro_days import tick_estimate

    t = tick_estimate(np.r_[o["first_price"].to_numpy(), o["last_price"].to_numpy()])
    return float(t) if t else float("nan")


def trailing_median_prev(x: np.ndarray, w: int = 2000, min_n: int = 50) -> np.ndarray:
    """Median of the previous w values (strictly before i); expanding before w; first min_n use the first min_n."""
    s = pl.Series(x).shift(1)
    m = s.rolling_median(window_size=w, min_samples=min_n).to_numpy()
    first = np.nanmedian(x[:min_n]) if len(x) else np.nan
    return np.where(np.isfinite(m), m, first)


def gap_prev(ms: np.ndarray, cap_ms: float) -> np.ndarray:
    g = np.full(len(ms), cap_ms, dtype=float)
    if len(ms) > 1:
        g[1:] = np.minimum(np.diff(ms).astype(float), cap_ms)
    return g


def by_side(fn, side: np.ndarray, *arrays: np.ndarray) -> np.ndarray:
    out = np.zeros(len(side), dtype=float)
    for s in (1, -1):
        idx = np.flatnonzero(side == s)
        if len(idx):
            out[idx] = fn(*(a[idx] for a in arrays))
    return out


def trailing_count(ms: np.ndarray, window_ms: int) -> np.ndarray:
    """Events strictly before i (in array order) with time >= ms_i - window (ms sorted)."""
    lo = np.searchsorted(ms, ms - window_ms, side="left")
    return (np.arange(len(ms)) - lo).astype(float)


def clip_count(size: np.ndarray, lags: int = 20) -> np.ndarray:
    n = len(size)
    c = np.zeros(n, dtype=float)
    for j in range(1, min(lags, n - 1) + 1):
        c[j:] += (size[j:] == size[:-j])
    return c


def sig_digits(x: np.ndarray, max_d: int = 6) -> np.ndarray:
    from ai_trader.research.participants import sig_digits as sd

    return sd(x, max_d).astype(float)


def reaction_ms(ms: np.ndarray, fp: np.ndarray, lp: np.ndarray, cap_ms: float = 60_000.0) -> np.ndarray:
    """ms since the last strictly earlier print that changed the last-trade price (its first price differs from the
    previous print's last price, or it swept more than one price)."""
    n = len(ms)
    chg = np.zeros(n, dtype=bool)
    if n > 1:
        chg[1:] = fp[1:] != lp[:-1]
    chg |= fp != lp
    cms = ms[chg]
    k = np.searchsorted(cms, ms, side="left") - 1
    out = np.where(k >= 0, ms - cms[np.clip(k, 0, max(len(cms) - 1, 0))] if len(cms) else cap_ms, cap_ms)
    return np.minimum(out.astype(float), cap_ms)


def clip_gaps(ms: np.ndarray, side: np.ndarray, size: np.ndarray, cap_ms: float = 600_000.0) -> tuple[np.ndarray, np.ndarray]:
    """For each print: ms since the previous same-side print of exactly the same size (cap), and the coefficient of
    variation of the last 3 such gaps (2.0 = no pattern when fewer than 3 previous identical prints within the cap)."""
    df = pl.DataFrame({"i": np.arange(len(ms)), "ms": ms, "side": side, "size": size})
    df = df.with_columns(pl.col("ms").diff().over(["side", "size"]).alias("g"))
    df = df.with_columns(pl.when(pl.col("g").is_null() | (pl.col("g") > cap_ms)).then(None).otherwise(pl.col("g")).alias("g"))
    df = df.with_columns(
        pl.col("g").rolling_mean(3, min_samples=3).over(["side", "size"]).alias("gm"),
        pl.col("g").rolling_std(3, min_samples=3).over(["side", "size"]).alias("gs"),
    ).sort("i")
    g = df["g"].fill_null(cap_ms).to_numpy().astype(float)
    gm, gs = df["gm"].to_numpy(), df["gs"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(np.isfinite(gm) & (gm > 0), gs / gm, 2.0)
    return g, np.clip(np.nan_to_num(cv, nan=2.0), 0, 2.0)


def print_features(o: pl.DataFrame, tick: float, seed: int = SEED) -> pl.DataFrame:
    """Point-in-time trader-type features of every print of one symbol-day (o: PART orders schema, sorted by ms)."""
    o = o.sort("ms", maintain_order=True)
    ms = o["ms"].to_numpy()
    side = o["side"].to_numpy().astype(np.int8)
    size, notional = o["size"].to_numpy(), o["notional"].to_numpy()
    fp, lp, nf = o["first_price"].to_numpy(), o["last_price"].to_numpy(), o["n_prints"].to_numpy()
    rng = np.random.default_rng(seed + int(ms[0] // DAY_MS) if len(ms) else seed)
    lognot = np.log10(np.maximum(notional, 1e-9))
    ticks_int = np.round(np.abs(lp - fp) / tick) if np.isfinite(tick) and tick > 0 else np.zeros(len(ms))
    dt_same = by_side(lambda m: gap_prev(m, 60_000.0), side, ms)
    burst = by_side(lambda m: trailing_count(m, 1000), side, ms)
    clip = by_side(lambda s: clip_count(s), side, size)
    dclip, ccv = clip_gaps(ms, side, size)
    sd = sig_digits(size)
    u = lambda: rng.random(len(ms))
    df = pl.DataFrame({
        "ms": ms, "side": side, "size": size, "notional": notional, "n_fills": nf.astype(np.int32), "first_price": fp, "last_price": lp,
        "ticks_int": ticks_int.astype(np.int32), "impact_bp": (np.abs(lp - fp) / fp * 1e4).astype(np.float32),
        "dt_same_ms": dt_same.astype(np.float32), "react_ms": reaction_ms(ms, fp, lp).astype(np.float32),
        "sigdig_int": sd.astype(np.int8),
        # GMM inputs
        "rel_not": (lognot - trailing_median_prev(lognot)).astype(np.float32),
        "ticks": np.log1p(ticks_int + u()).astype(np.float32),
        "nfills": np.log1p(nf - 1 + u()).astype(np.float32),
        "dt_same": np.log1p(dt_same).astype(np.float32),
        "react": np.log1p(reaction_ms(ms, fp, lp)).astype(np.float32),
        "burst": np.log1p(burst + u()).astype(np.float32),
        "clip": np.log1p(clip + u()).astype(np.float32),
        "dt_clip": np.log1p(dclip).astype(np.float32),
        "clip_cv": ccv.astype(np.float32),
        "sigdig": (sd - 1 + u()).astype(np.float32),
    })
    return df


def load_prints(d: str, sym: str) -> pl.DataFrame:
    o = pl.read_parquet(orders_path(d, sym))
    return print_features(o, tick_of(o))


def book_refill_flag(d: str, sym: str, ms: np.ndarray, side: np.ndarray) -> np.ndarray | None:
    """Descriptive iceberg proxy (PART5 only): the opposite best level was refilled in the print's 1 s book bin
    (part-book `refill_ask` for buys / `refill_bid` for sells: same-price best level replenished after a depletion)."""
    p = book_path(d, sym)
    if p is None:
        return None
    b = pl.read_parquet(p, columns=["ts", "refill_bid", "refill_ask"])
    ts = b["ts"].to_numpy()
    k = np.clip(np.searchsorted(ts, ms, side="right") - 1, 0, len(ts) - 1)
    ra, rb = b["refill_ask"].to_numpy()[k], b["refill_bid"].to_numpy()[k]
    return np.where(side > 0, ra > 0, rb > 0)


def liquidation_flag(sym: str, d: str, ms: np.ndarray, side: np.ndarray, liq: pl.DataFrame, tol_ms: int = 5) -> np.ndarray:
    """1 if a recorded forced liquidation of this symbol (long liquidated -> taker sell) lies within tol_ms of the print
    on the same taker side (lake coverage starts 2026-11-08)."""
    out = np.zeros(len(ms), dtype=bool)
    d0 = day0_ms(d)
    lq = liq.filter((pl.col("symbol") == sym) & (pl.col("ms") >= d0 - 1000) & (pl.col("ms") < d0 + DAY_MS + 1000))
    for lm, ls in zip(lq["ms"].to_numpy(), lq["side"].to_numpy(), strict=True):
        want = -1 if ls == "long" else 1
        lo, hi = np.searchsorted(ms, lm - tol_ms), np.searchsorted(ms, lm + tol_ms, side="right")
        idx = [i for i in range(lo, hi) if side[i] == want]
        if idx:
            out[min(idx, key=lambda i: abs(ms[i] - lm))] = True
    return out


def load_liquidations() -> pl.DataFrame:
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads TO 1")
    glob = (ROOT / "data" / "lake" / "liquidations" / "venue=bybit" / "**" / "*.parquet").as_posix()
    return con.sql(f"SELECT symbol, epoch_ms(event_ts) AS ms, side FROM read_parquet('{glob}', hive_partitioning=true) "
                   f"WHERE symbol IN {tuple(UNIVERSE_L)}").pl().sort("ms")


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "reduce"
    if cmd == "reduce":
        run_reduce(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
