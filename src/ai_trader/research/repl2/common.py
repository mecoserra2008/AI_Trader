"""REPL-2 shared pieces (Binance-kline pass; IDEATION-5 2026-12-29e section 6.1 / 6.4, charter v3).

Ids in this pass: H-REP-D3SE-BN (primary; replication of H-AUD-D3 on Binance 1m klines for the D3 pool's alts),
H-REP-D3SE-BN-CAL (its calibration arm) and H-TRT-JMP2 (RISKTRT's primary: a per-coin 5m jump-rate trait), plus D-REPL2-0
(reproductions and timing checks) and the later reads.

Measurement only. Inputs are read-only: data/research/relx/binance_klines_1m (Binance USDT-M 1m klines, stored as int
ticks), data/live/gates_cache (the live D3 gate's own 1m cache, for the reproductions), lake liquidations (reproduction of
H-AUD-D3 only), data/research/news/events/events.parquet. Outputs go to data/research/repl2/ (refused elsewhere). Nothing is
downloaded, nothing in config/, the lake, a live gate or a desk loop is touched.

Filler-bar rule (fixed in the premise step before any outcome was computed; REPL's lesson from LITUSDT / ICPUSDT):
a 1m row is a FILLER row when
  (a) it lies in a run of at least FILLER_N = 30 consecutive rows (1-minute spacing, no gap) that each have volume == 0,
      n_trades == 0, open == high == low == close, and close equal to the previous row's close; or
  (b) it lies after the file's last row with quote_vol > 0 (relx_data.trim_dead's post-delisting tail).
Filler rows are dropped before anything else, so their minutes count as missing. A minute is VALID when its row survives
and n_trades > 0 (the Binance stand-in for the live gate's n3 >= 17 rule; the premise measures the agreement).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.life.common import holm, jsonable, overall, seg_ho, seg_is, sidak  # noqa: F401  (tested helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "repl2"
BNK = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
GATES_CACHE = ROOT / "data" / "live" / "gates_cache"
DAY = 86_400_000
H1 = 3_600_000
MIN = 60_000
B5 = 300_000
SEED = 20261229
N_BOOT = 2000
VERSION = "repl2.v1"
FILLER_N = 30


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms: int | None) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                   # research.knowledge_cutoff
BN_END = ms(2026, 12, 20)              # Binance 1m klines end 2026-12-19 23:59 UTC (first minute not on disk)
SERIES_START = ms(2021, 1, 1)          # warm-up for the 90-day live window

# ---- H-REP-D3SE-BN / -CAL: 5m bins opening in [lo, hi)
D3_IS = (ms(2022, 1, 1), CUT)
D3_HO = (CUT, BN_END)
D3_L = (BN_END, ms(2027, 6, 30))       # later read window (needs a Binance kline refresh: the user's decision)
D3_PRESTATED = 1.75                    # pre-stated effect, smaller than H-AUD-D3 Part B (2.00)
CAL_PRESTATED = 0.75

# ---- H-TRT-JMP2: (predictor period, target period)
JMP_IS = ((ms(2024, 1, 1), ms(2025, 1, 1)), (ms(2025, 1, 1), CUT))
JMP_HO = ((ms(2025, 7, 1), CUT), (CUT, BN_END))
JMP_L = ((ms(2026, 1, 1), ms(2027, 1, 1)), (ms(2027, 1, 1), ms(2027, 7, 1)))   # later read
JMP_MIN_COVER = 0.5                    # valid 5m bins >= 0.5 x BTC's valid bins in both periods
JMP_RHO = 0.5
JMP_RHO_LO = 0.3
JMP_TOP = 1.5


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"REPL-2 refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)


# ============================================================================ Binance klines and the filler rule


def filler_mask(ts: np.ndarray, o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, vol: np.ndarray, ntr: np.ndarray,
                qv: np.ndarray | None = None, n: int = FILLER_N) -> tuple[np.ndarray, dict]:
    """Rows to drop under the filler rule (see the module docstring). Inputs sorted by ts. Returns (mask, counts)."""
    ts = np.asarray(ts, np.int64)
    m = len(ts)
    if m == 0:
        return np.zeros(0, bool), {"rows": 0, "flat_rows": 0, "run_rows": 0, "runs": 0, "dead_tail_rows": 0, "filler_rows": 0}
    c = np.asarray(c, float)
    prev_c = np.concatenate([[np.nan], c[:-1]])
    flat = (np.asarray(vol, float) == 0) & (np.asarray(ntr) == 0) & (np.asarray(o, float) == np.asarray(h, float)) \
        & (np.asarray(h, float) == np.asarray(lo, float)) & (np.asarray(lo, float) == c) & (c == prev_c)
    step_ok = np.concatenate([[False], np.diff(ts) == MIN])
    # run ids: a new run starts where flat begins or the 1-minute chain breaks
    start = flat & ~(np.concatenate([[False], flat[:-1]]) & step_ok)
    rid = np.cumsum(start)
    rid = np.where(flat, rid, 0)
    run_rows = np.zeros(m, bool)
    runs = 0
    if flat.any():
        cnt = np.bincount(rid)
        long_ids = np.flatnonzero(cnt >= n)
        long_ids = long_ids[long_ids > 0]
        runs = int(len(long_ids))
        run_rows = np.isin(rid, long_ids) & flat
    dead = np.zeros(m, bool)
    if qv is not None:
        act = np.flatnonzero(np.asarray(qv, float) > 0)
        dead = np.ones(m, bool) if len(act) == 0 else (np.arange(m) > act[-1])
    mask = run_rows | dead
    return mask, {"rows": int(m), "flat_rows": int(flat.sum()), "run_rows": int(run_rows.sum()), "runs": runs,
                  "dead_tail_rows": int(dead.sum()), "filler_rows": int(mask.sum())}


def kline_files(sym: str) -> list[Path]:
    return sorted((BNK / sym).glob("*.parquet"))


def read_raw(sym: str) -> pl.DataFrame:
    """All stored years of a symbol: ts, float OHLC, volume, quote_vol, n_trades (sorted, deduplicated on ts)."""
    fs = kline_files(sym)
    if not fs:
        return pl.DataFrame()
    cols = ["ts", "px_exp", "open", "high", "low", "close", "volume", "quote_vol", "n_trades"]
    d = pl.concat([pl.read_parquet(f, columns=cols) for f in fs]).sort("ts").unique("ts", keep="last", maintain_order=True)
    sc = pl.lit(10.0).pow(-pl.col("px_exp").cast(pl.Float64))
    return d.with_columns(*[(pl.col(k).cast(pl.Float64) * sc).alias(k) for k in ("open", "high", "low", "close")]).drop("px_exp")


def read_klines(sym: str, n: int = FILLER_N, lo_ms: int | None = None, hi_ms: int | None = None) -> tuple[pl.DataFrame, dict]:
    """Binance 1m rows after the filler rule: minute (ms // 60000), close, valid (n_trades > 0); plus filler counts."""
    d = read_raw(sym)
    if d.height == 0:
        return pl.DataFrame(schema={"minute": pl.Int64, "close": pl.Float64, "valid": pl.Boolean}), {"rows": 0}
    mask, cnt = filler_mask(d["ts"].to_numpy(), d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                            d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy(), n)
    d = d.filter(~pl.Series(mask))
    cnt["zero_trade_rows_kept"] = int((d["n_trades"] == 0).sum())
    out_ = d.select((pl.col("ts") // MIN).alias("minute"), "close", (pl.col("n_trades") > 0).alias("valid"))
    if lo_ms is not None:
        out_ = out_.filter(pl.col("minute") >= lo_ms // MIN)
    if hi_ms is not None:
        out_ = out_.filter(pl.col("minute") < hi_ms // MIN)
    return out_, cnt


def d3_coins() -> list[str]:
    """The D3 pool's non-BTC coins with Binance klines on disk (TRX, ATOM, ETC have none; BTC is M4b's fit data)."""
    from ai_trader.live import gates as G

    return [s for s in G.POOL if s != G.PROXY and kline_files(s)]


def jmp_universe() -> list[str]:
    """Non-pool, non-TradFi Binance perps with klines on disk (TRT-JMP2's candidates before coverage)."""
    from ai_trader.live import gates as G
    from ai_trader.research.life.data import tradfi_symbols

    tf = tradfi_symbols()
    return sorted(p.name for p in BNK.iterdir() if p.is_dir() and p.name not in G.POOL and p.name not in tf and kline_files(p.name))


# ============================================================================ inference helpers


def cluster_boot_ratio(num: np.ndarray, den: np.ndarray, groups: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap draws of sum(num) / sum(den), resampling whole groups (UTC days) with replacement. Identical to
    gateaud.common.cluster_boot_ratio (re-implemented so day-aggregated inputs give the same draws)."""
    from ai_trader.research.gateaud.common import cluster_boot_ratio as cbr

    return cbr(num, den, groups, n_boot=n_boot, seed=seed)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy import stats

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def diary(kind: str, title: str, body: str, hyps=(), tags=("REPL2",)) -> dict:
    """Diary entry through ai_trader.research.diary; an LF copy of the row goes to data/research/repl2/diary_rows.jsonl."""
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with out("diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row


def diary_md(row: dict) -> str:
    """The exact Markdown block diary.entry writes for `row` (LF line ends), for staging on origin's blob."""
    ts = datetime.fromisoformat(row["ts"])
    meta = " · ".join(x for x in (", ".join(row["tags"]), ", ".join(row["hypotheses"])) if x)
    s = f"## {ts:%H:%M} UTC [{row['kind']}] {row['title']}\n"
    if meta:
        s += f"_{meta}_\n"
    s += f"\n{row['body'].strip()}\n"
    for link in row.get("links", []):
        s += f"\n- {link}"
    return s + "\n\n"
