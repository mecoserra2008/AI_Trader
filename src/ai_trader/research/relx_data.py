"""RELX R1 data: Binance USD-M bulk archives (1m klines with taker-buy flow, 5m metrics, funding) and a Bybit trade sample.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_data universe        -> data/research/relx/universe.json
    ... plan                      (S3 listings per symbol, sizes, ETags)                    -> data/research/relx/plan/<BN>.json
    ... klines   [--workers 4]    -> data/research/relx/binance_klines_1m/<BYBIT_SYM>/<YYYY>.parquet
    ... metrics  [--workers 4]    -> data/research/relx/binance_metrics_5m/<BYBIT_SYM>.parquet
    ... funding  [--workers 4]    -> data/research/relx/binance_funding/<BYBIT_SYM>.parquet
    ... gapfill  [--workers 4]    (whole days missing from the monthly zips, from daily zips; run after klines)
    ... bybit_sample              -> data/research/relx/bybit_flow_sample/<SYM>/<YYYY-MM-DD>.parquet (+ sample.json)
    ... coverage                  -> data/research/relx/coverage_*.parquet and coverage.md
    ... all                       (klines, funding, bybit_sample, metrics, coverage in sequence)

DATA ENGINEERING ONLY (RELX phase R1). Nothing here computes a predictive statistic.

Universe: every Bybit USDT perp that was ever in DCX PIT tiers T1-T3 (data/research/dcx/tiers.npz, codes 1-3) plus the
must-haves BTC / ETH / SOL / XRP / DOGE / BNB, mapped to the Binance USD-M symbol (same ticker, else MANUAL_MAP; names
without a Binance USD-M contract are recorded as unmapped). Files are keyed by the Bybit symbol; the Binance symbol and the
price-ratio check against Bybit live in universe.json and the coverage tables (same ticker != same asset is checked there).

Conventions (see research/reports/relx_r1_data_2026-12-20.md):
* ts = bar OPEN time, int64 ms UTC (Binance open_time; Bybit kline start), so the bar covers [ts, ts + 60 000) and is known at
  ts + 60 000. Same convention as data/research/dcx/raw/k1 and the lake `bars.event_ts`.
* buy_q = Binance taker_buy_quote_volume (USDT notional of taker buys), sell_q = quote_vol - buy_q,
  imb = (buy_q - sell_q) / quote_vol (NaN when quote_vol = 0). sell_q / imb are derived on read (flow_1m) to save space.
* metrics ts = Binance create_time (UTC snapshot time, 5m grid); conservative known_ts = ts + 5 min.
* funding ts = calc_time rounded to the minute (raw calc_time, which carries a few ms of jitter, kept as calc_ts); the rate
  is known at ts.
* Kline prices stored losslessly as int64 ticks of 10^-px_exp (px_exp = decimals of the source file); volumes float32 (max
  relative error 6e-8); metrics float32. Floats BYTE_STREAM_SPLIT, ints delta-encoded, zstd 15. Read with load_klines.

Integrity: klines / funding zips are verified against Binance's .CHECKSUM (sha256); daily metrics zips against the S3
listing ETag (MD5 of the object, single-part uploads only; multipart ETags fall back to the .CHECKSUM file). Raw zips are
never written to disk (bytes in memory, one file per worker). HTTP 403 / 429 / 418 / 5xx -> shared exponential back-off.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "relx"
KL = OUT / "binance_klines_1m"
MET = OUT / "binance_metrics_5m"
FUND = OUT / "binance_funding"
BYS = OUT / "bybit_flow_sample"
PLAN = OUT / "plan"
MAN = OUT / "manifest"
TIERS = ROOT / "data" / "research" / "dcx" / "tiers.npz"
DCX_K1 = ROOT / "data" / "research" / "dcx" / "raw" / "k1"
DCX_K5 = ROOT / "data" / "research" / "dcx" / "raw" / "k5"

BV = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BYBIT_TR = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"

START = date(2021, 1, 1)
MIN_MS = 60_000
M5_MS = 300_000
DAY_MS = 86_400_000
CUTOFF = date(2026, 7, 1)                      # research.knowledge_cutoff: llm_in_sample < CUTOFF <= clean_holdout
MUST = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT")
MANUAL_MAP = {                                 # Bybit -> Binance USD-M where the tickers differ (verified by price ratio)
    "SHIB1000USDT": "1000SHIBUSDT",
    "PUMPFUNUSDT": "PUMPUSDT",
    "TSTBSCUSDT": "TSTUSDT",
    "BROCCOLIUSDT": "BROCCOLI714USDT",
    "SOLAYERUSDT": "LAYERUSDT",
}
SAMPLE_SEED = 20261220
MAX_WORKERS = 4

KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
         "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
MCOLS = ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
         "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
F32 = pl.Float32


# ------------------------------------------------------------------ HTTP with a shared back-off


class Throttle:
    """All workers pause together after a 403 / 429 / 418 / 5xx (CloudFront throttling looks like 403)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.until = 0.0
        self.level = 0
        self.events = 0
        self.bytes = 0
        self.requests = 0

    def wait(self) -> None:
        while True:
            with self.lock:
                dt = self.until - time.time()
            if dt <= 0:
                return
            time.sleep(min(dt, 5.0))

    def hit(self) -> float:
        with self.lock:
            self.level = min(self.level + 1, 8)
            self.events += 1
            pause = min(15.0 * 2 ** (self.level - 1), 900.0)
            self.until = max(self.until, time.time() + pause)
            return pause

    def ok(self, n: int) -> None:
        with self.lock:
            self.requests += 1
            self.bytes += n
            if self.level and time.time() > self.until + 120:
                self.level -= 1


TH = Throttle()
_TLS = threading.local()


def _sess():
    import requests

    if not hasattr(_TLS, "s"):
        _TLS.s = requests.Session()
        _TLS.s.headers["User-Agent"] = "ai-trader-research/relx-r1"
    return _TLS.s


def get(url: str, params: dict | None = None, tries: int = 10, timeout: float = 120) -> bytes | None:
    """GET -> body bytes, None on 404. Raises after `tries` failures."""
    last = None
    for attempt in range(tries):
        TH.wait()
        try:
            r = _sess().get(url, params=params, timeout=(10, timeout))
            if r.status_code == 404:
                TH.ok(0)
                return None
            if r.status_code in (403, 418, 429) or r.status_code >= 500:
                p = TH.hit()
                log("http.log", f"{r.status_code} {url} -> pause {p:.0f}s")
                last = f"HTTP {r.status_code}"
                continue
            r.raise_for_status()
            b = r.content
            TH.ok(len(b))
            return b
        except Exception as e:  # noqa: BLE001 - network hiccup: retried with back-off
            last = repr(e)
            time.sleep(min(2 + 3 * attempt, 60))
    raise RuntimeError(f"GET failed after {tries}: {url} ({last})")


def log(name: str, msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {msg}\n")


def s3_list(prefix: str, marker: str = "", delimiter: str | None = None) -> tuple[list[dict], list[str]]:
    """S3 v1 listing of data.binance.vision -> ([{key, size, etag}], [common prefixes])."""
    keys, pref = [], []
    while True:
        p = {"prefix": prefix, "marker": marker}
        if delimiter:
            p["delimiter"] = delimiter
        x = get(S3, params=p, timeout=60).decode("utf-8")
        for blk in re.findall(r"<Contents>(.*?)</Contents>", x, flags=re.S):
            k = re.search(r"<Key>([^<]+)</Key>", blk).group(1)
            keys.append({"key": k, "size": int(re.search(r"<Size>(\d+)</Size>", blk).group(1)),
                         "etag": re.search(r"<ETag>&quot;([^&]+)&quot;</ETag>", blk).group(1)})
        pref += re.findall(r"<Prefix>([^<]+)</Prefix>", x.split("</Delimiter>")[-1]) if delimiter else []
        if "<IsTruncated>true</IsTruncated>" not in x:
            break
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        marker = nm.group(1) if nm else keys[-1]["key"]
    return keys, pref


def check_zip(b: bytes, key: str, etag: str | None, verify: str) -> str:
    """Verify a zip against the .CHECKSUM (sha256) or the listing ETag (MD5). Returns the sha256 hex."""
    sha = hashlib.sha256(b).hexdigest()
    if verify == "etag" and etag and "-" not in etag:
        if hashlib.md5(b).hexdigest() == etag:  # noqa: S324 - integrity check against S3's MD5 ETag
            return sha
        # Binance re-uploads archive files (seen live: DEXEUSDT metrics 2026-10-01 rewritten 2026-12-21 03:37 UTC, after
        # our listing): an ETag mismatch falls back to the current .CHECKSUM and is logged as a revision.
        log("revisions.log", f"etag mismatch (file revised after listing?) {key}")
    cs = get(f"{BV}/{key}.CHECKSUM")
    if cs is None:
        raise ValueError(f"no CHECKSUM for {key}")
    want = cs.decode().split()[0].strip().lower()
    if want != sha:
        raise ValueError(f"sha256 mismatch {key}")
    return sha


def unzip_csv(b: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        return z.read(names[0])


# ------------------------------------------------------------------ parsers (pure, tested)


def price_exp(cols: list[pl.Series]) -> int:
    """Decimal places needed to hold every price string exactly (trailing zeros ignored)."""
    k = 0
    for c in cols:
        frac = c.str.strip_chars().str.extract(r"\.(\d*?)0*$", 1).str.len_chars().max()
        k = max(k, int(frac or 0))
    return k


def parse_klines(raw: bytes) -> pl.DataFrame:
    """Binance UM 1m kline CSV (with or without header) -> compact frame.

    ts = open time (ms UTC); prices stored losslessly as int64 ticks of 10^-px_exp (px_exp per row, constant per source
    file); volume / quote_vol / buy_q float32; n_trades int32. Use load_klines / prices_f64 to get float prices back.
    """
    has_header = raw[:20].lower().startswith(b"open_time")
    d = pl.read_csv(io.BytesIO(raw), has_header=has_header, new_columns=None if has_header else KCOLS, infer_schema_length=0)
    d = d.rename({c: c.strip() for c in d.columns})
    k = price_exp([d[c] for c in ("open", "high", "low", "close")])
    sc = 10.0 ** k
    return d.select(
        pl.col("open_time").cast(pl.Int64).alias("ts"),
        pl.lit(k, pl.Int8).alias("px_exp"),
        *[(pl.col(c).cast(pl.Float64) * sc).round().cast(pl.Int64).alias(c) for c in ("open", "high", "low", "close")],
        pl.col("volume").cast(pl.Float64).cast(F32).alias("volume"),
        pl.col("quote_volume").cast(pl.Float64).cast(F32).alias("quote_vol"),
        pl.col("taker_buy_quote_volume").cast(pl.Float64).cast(F32).alias("buy_q"),
        pl.col("count").cast(pl.Int32).alias("n_trades"),
    )


def prices_f64(d: pl.DataFrame) -> pl.DataFrame:
    """Convert stored int64 tick prices back to float64 (price = ticks * 10^-px_exp)."""
    if "px_exp" not in d.columns:
        return d
    sc = pl.lit(10.0).pow(-pl.col("px_exp").cast(pl.Float64))
    return d.with_columns(*[(pl.col(c).cast(pl.Float64) * sc).alias(c) for c in ("open", "high", "low", "close") if c in d.columns])


def parse_metrics(raw: bytes) -> pl.DataFrame:
    d = pl.read_csv(io.BytesIO(raw), infer_schema_length=0)
    d = d.rename({c: c.strip() for c in d.columns})
    num = [c for c in MCOLS[2:] if c in d.columns]
    return d.select(
        pl.col("create_time").str.strptime(pl.Datetime("ms"), "%Y-%m-%d %H:%M:%S", strict=False).dt.epoch("ms").alias("ts"),
        *[pl.col(c).cast(pl.Float64, strict=False).cast(F32).alias(c) for c in num],
    ).filter(pl.col("ts").is_not_null())


def parse_funding(raw: bytes) -> pl.DataFrame:
    has_header = not raw[:1].isdigit()
    d = pl.read_csv(io.BytesIO(raw), has_header=has_header, infer_schema_length=0,
                    new_columns=None if has_header else ["calc_time", "funding_interval_hours", "last_funding_rate"])
    d = d.rename({c: c.strip() for c in d.columns})
    ct = pl.col("calc_time").cast(pl.Int64)
    return d.select(
        ((ct + MIN_MS // 2) // MIN_MS * MIN_MS).alias("ts"),      # settlement time on the minute grid
        ct.alias("calc_ts"),                                          # raw calc_time (carries a few ms of jitter)
        pl.col("funding_interval_hours").cast(pl.Int16, strict=False).alias("interval_h") if "funding_interval_hours" in d.columns
        else pl.lit(None, pl.Int16).alias("interval_h"),
        pl.col("last_funding_rate").cast(pl.Float64).alias("rate"),
    )


def write_compact(d: pl.DataFrame, path: Path) -> None:
    """zstd parquet: float32 BYTE_STREAM_SPLIT, ints delta-encoded, no dictionary. Atomic replace."""
    import pyarrow.parquet as pq

    t = d.to_arrow()
    enc = {}
    for f in t.schema:
        s = str(f.type)
        enc[f.name] = "BYTE_STREAM_SPLIT" if s in ("float", "double") else "DELTA_BINARY_PACKED" if s.startswith("int") else None
    enc = {k: v for k, v in enc.items() if v}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd", compression_level=15, use_dictionary=False, column_encoding=enc,
                   row_group_size=1 << 20)
    tmp.replace(path)


def flow_1m(d: pl.DataFrame) -> pl.DataFrame:
    """Add sell_q = quote_vol - buy_q and imb = (buy_q - sell_q) / quote_vol (NaN if no volume) to a klines frame."""
    q = pl.col("quote_vol").cast(pl.Float64)
    b = pl.col("buy_q").cast(pl.Float64)
    return d.with_columns((q - b).alias("sell_q"),
                          pl.when(q > 0).then((2 * b - q) / q).otherwise(float("nan")).alias("imb"))


def trim_dead(d: pl.DataFrame) -> pl.DataFrame:
    """Drop the trailing flat zero-volume bars Binance keeps publishing after a contract is delisted / settled
    (e.g. FTMUSDT after 2025-01-06, BNXUSDT after 2025-03-17): rows after the last bar with quote_vol > 0."""
    act = d.filter(pl.col("quote_vol") > 0)
    return d.head(0) if act.height == 0 else d.filter(pl.col("ts") <= act["ts"].max())


def load_klines(sym: str, years: list[int] | None = None, dead_tail: bool = False) -> pl.DataFrame:
    """Read the stored Binance 1m bars of a Bybit symbol (all years by default) with float prices and sell_q / imb
    derived. The post-delisting flat tail is dropped unless dead_tail=True."""
    fs = sorted((KL / sym).glob("*.parquet"))
    if years:
        fs = [f for f in fs if int(f.stem) in years]
    if not fs:
        return pl.DataFrame()
    d = pl.concat([pl.read_parquet(f) for f in fs]).sort("ts")
    return flow_1m(prices_f64(d if dead_tail else trim_dead(d)))


def clean_metrics(m: pl.DataFrame) -> pl.DataFrame:
    """Archive metrics -> analysis-ready: drop post-delisting rows (sum_open_interest == 0 with null ratios, which Binance
    keeps publishing for months after a delisting), add ts5 = ts floored to the 5m grid (some periods carry a 40-48 s
    create_time offset, e.g. BNXUSDT 2022-06..2023-01) and known_ts = ts + 5 min (conservative; publication latency of the
    archive is unknown and files are revised)."""
    return (m.filter(pl.col("sum_open_interest") > 0)
            .with_columns((pl.col("ts") // M5_MS * M5_MS).alias("ts5"), (pl.col("ts") + M5_MS).alias("known_ts"))
            .unique("ts5", keep="last").sort("ts5"))


def load_metrics(sym: str) -> pl.DataFrame:
    p = MET / f"{sym}.parquet"
    return clean_metrics(pl.read_parquet(p)) if p.exists() else pl.DataFrame()


# ------------------------------------------------------------------ universe


def dcx_ever_t123() -> dict[str, dict]:
    z = np.load(TIERS)
    codes, syms, d0 = z["codes"], z["symbols"], int(z["day0_ms"])
    out = {}
    for i, s in enumerate(syms):
        m = np.isin(codes[i], [1, 2, 3])
        if m.any():
            days = np.flatnonzero(m)
            best = int(codes[i][m].min())
            out[str(s)] = {"best_tier": best, "first_t123": str(datetime.fromtimestamp((d0 + days[0] * DAY_MS) / 1000, UTC).date()),
                           "n_days_t123": int(m.sum()), "n_days_t2": int((codes[i] == 2).sum()), "n_days_t3": int((codes[i] == 3).sum())}
    return out


def universe() -> dict:
    ever = dcx_ever_t123()
    for s in MUST:
        ever.setdefault(s, {"best_tier": 0, "first_t123": None, "n_days_t123": 0, "n_days_t2": 0, "n_days_t3": 0})
        ever[s]["must"] = True
    _, pm = s3_list("data/futures/um/monthly/klines/", delimiter="/")
    _, pd_ = s3_list("data/futures/um/daily/klines/", delimiter="/")
    bn = {p.rstrip("/").split("/")[-1] for p in pm + pd_}
    rows, unm = [], []
    for s in sorted(ever):
        b = MANUAL_MAP.get(s, s)
        if b in bn:
            rows.append({"bybit": s, "binance": b, **ever[s]})
        else:
            unm.append({"bybit": s, **ever[s]})
    u = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "source_tiers": str(TIERS.relative_to(ROOT)),
         "must": list(MUST), "manual_map": MANUAL_MAP, "symbols": rows, "unmapped": unm,
         "n_binance_um_symbols": len(bn)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "universe.json").write_text(json.dumps(u, indent=1), encoding="utf-8")
    print(f"universe: {len(rows)} mapped, {len(unm)} unmapped: {[r['bybit'] for r in unm]}")
    return u


def load_universe() -> list[dict]:
    return json.loads((OUT / "universe.json").read_text(encoding="utf-8"))["symbols"]


# ------------------------------------------------------------------ plan (listings)


def _month_of(key: str) -> str:
    return re.search(r"(\d{4}-\d{2})(?:-\d{2})?\.zip$", key).group(1)


def _day_of(key: str) -> str | None:
    m = re.search(r"(\d{4}-\d{2}-\d{2})\.zip$", key)
    return m.group(1) if m else None


def plan_one(bn: str) -> dict:
    zips = lambda ks: [k for k in ks if k["key"].endswith(".zip")]  # noqa: E731
    p0 = f"data/futures/um/monthly/klines/{bn}/1m/"
    km, _ = s3_list(p0)
    km = [k for k in zips(km) if _month_of(k["key"]) >= f"{START:%Y-%m}"]
    have = {_month_of(k["key"]) for k in km}
    p1 = f"data/futures/um/daily/klines/{bn}/1m/"
    last_m = max(have) if have else f"{START:%Y-%m}"
    kd, _ = s3_list(p1, marker=f"{p1}{bn}-1m-{last_m}-99" if have else f"{p1}{bn}-1m-{START - timedelta(days=1)}")
    kd = [k for k in zips(kd) if _month_of(k["key"]) not in have and _day_of(k["key"]) >= str(START)]
    p2 = f"data/futures/um/daily/metrics/{bn}/"
    md, _ = s3_list(p2, marker=f"{p2}{bn}-metrics-{START - timedelta(days=1)}.zip")
    md = [k for k in zips(md) if _day_of(k["key"]) and _day_of(k["key"]) >= str(START)]
    p3 = f"data/futures/um/monthly/fundingRate/{bn}/"
    fm, _ = s3_list(p3)
    fm = [k for k in zips(fm) if _month_of(k["key"]) >= f"{START:%Y-%m}"]
    pl_ = {"binance": bn, "listed": datetime.now(UTC).isoformat(timespec="seconds"), "klines_monthly": km, "klines_daily": kd,
           "metrics_daily": md, "funding_monthly": fm}
    PLAN.mkdir(parents=True, exist_ok=True)
    (PLAN / f"{bn}.json").write_text(json.dumps(pl_), encoding="utf-8")
    return pl_


def plan(workers: int) -> None:
    u = load_universe()
    tot = {"klines_monthly": [0, 0], "klines_daily": [0, 0], "metrics_daily": [0, 0], "funding_monthly": [0, 0]}
    with ThreadPoolExecutor(min(workers, MAX_WORKERS)) as ex:
        futs = {ex.submit(plan_one, r["binance"]): r for r in u}
        for f in as_completed(futs):
            p = f.result()
            for k in tot:
                tot[k][0] += len(p[k])
                tot[k][1] += sum(x["size"] for x in p[k])
    for k, (n, b) in tot.items():
        print(f"{k:16s} files {n:7d}  {b / 1e9:7.2f} GB")
    log("plan.log", json.dumps(tot))


def load_plan(bn: str) -> dict:
    return json.loads((PLAN / f"{bn}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ manifests


def man_load(kind: str, sym: str) -> dict:
    p = MAN / kind / f"{sym}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def man_save(kind: str, sym: str, m: dict) -> None:
    p = MAN / kind / f"{sym}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(m), encoding="utf-8")
    tmp.replace(p)


# ------------------------------------------------------------------ klines


def klines_one(r: dict) -> dict:
    sym, bn = r["bybit"], r["binance"]
    p = load_plan(bn)
    man = man_load("klines", sym)
    files = p["klines_monthly"] + p["klines_daily"]
    by_year: dict[int, list[dict]] = {}
    for k in files:
        by_year.setdefault(int(_month_of(k["key"])[:4]), []).append(k)
    n_new = 0
    for y, ks in sorted(by_year.items()):
        todo = [k for k in ks if k["key"] not in man]
        if not todo:
            continue
        path = KL / sym / f"{y}.parquet"
        parts = [pl.read_parquet(path)] if path.exists() else []
        for k in sorted(todo, key=lambda x: x["key"]):
            b = get(f"{BV}/{k['key']}")
            if b is None:
                man[k["key"]] = "404"
                continue
            sha = check_zip(b, k["key"], k["etag"], "checksum")
            parts.append(parse_klines(unzip_csv(b)))
            man[k["key"]] = sha
            n_new += 1
            del b
        d = pl.concat(parts).unique("ts", keep="last").sort("ts")
        write_compact(d, path)
        man_save("klines", sym, man)
        del parts, d
    return {"sym": sym, "new_files": n_new}


def metrics_one(r: dict) -> dict:
    sym, bn = r["bybit"], r["binance"]
    p = load_plan(bn)
    man = man_load("metrics", sym)
    todo = [k for k in p["metrics_daily"] if k["key"] not in man]
    if not todo:
        return {"sym": sym, "new_files": 0}
    path = MET / f"{sym}.parquet"
    parts = [pl.read_parquet(path)] if path.exists() else []
    n_new, bad = 0, 0
    for i, k in enumerate(sorted(todo, key=lambda x: x["key"])):
        b = get(f"{BV}/{k['key']}")
        if b is None:
            man[k["key"]] = "404"
            continue
        try:
            sha = check_zip(b, k["key"], k["etag"], "etag")
        except ValueError as e:                   # corrupt or mid-revision: recorded, retried on the next run
            log("metrics.log", f"BADFILE {k['key']} {e}")
            continue
        try:
            parts.append(parse_metrics(unzip_csv(b)))
            man[k["key"]] = sha
        except Exception as e:  # noqa: BLE001 - malformed day file: recorded, not fatal
            man[k["key"]] = f"parse_error:{type(e).__name__}"
            bad += 1
        n_new += 1
        if (i + 1) % 200 == 0:                # checkpoint
            d = pl.concat(parts, how="diagonal_relaxed").unique("ts", keep="last").sort("ts")
            write_compact(d, path)
            man_save("metrics", sym, man)
            parts = [d]
    d = pl.concat(parts, how="diagonal_relaxed").unique("ts", keep="last").sort("ts")
    write_compact(d, path)
    man_save("metrics", sym, man)
    return {"sym": sym, "new_files": n_new, "parse_errors": bad}


def funding_one(r: dict) -> dict:
    sym, bn = r["bybit"], r["binance"]
    p = load_plan(bn)
    man = man_load("funding", sym)
    todo = [k for k in p["funding_monthly"] if k["key"] not in man]
    if not todo:
        return {"sym": sym, "new_files": 0}
    path = FUND / f"{sym}.parquet"
    parts = [pl.read_parquet(path)] if path.exists() else []
    for k in sorted(todo, key=lambda x: x["key"]):
        b = get(f"{BV}/{k['key']}")
        if b is None:
            man[k["key"]] = "404"
            continue
        man[k["key"]] = check_zip(b, k["key"], k["etag"], "checksum")
        parts.append(parse_funding(unzip_csv(b)))
    if parts:
        d = pl.concat(parts, how="diagonal_relaxed").unique("ts", keep="last").sort("ts")
        write_compact(d, path)
    man_save("funding", sym, man)
    return {"sym": sym, "new_files": len(todo)}


def gapfill_one(r: dict) -> dict:
    """Fill whole UTC days missing inside a symbol's stored range from Binance DAILY 1m zips (the monthly archive lacks
    e.g. 2022-02-26..28 and 2022-04-01..02 for most 2021 listings). Days without a daily zip are recorded as 404."""
    sym, bn = r["bybit"], r["binance"]
    fs = sorted((KL / sym).glob("*.parquet"))
    if not fs:
        return {"sym": sym, "missing_days": 0}
    t = pl.concat([pl.read_parquet(f, columns=["ts", "quote_vol"]) for f in fs]).sort("ts")
    t = trim_dead(t)["ts"].to_numpy()
    have = set((t // DAY_MS).tolist())
    miss = [d for d in range(int(t[0] // DAY_MS), int(t[-1] // DAY_MS) + 1) if d not in have]
    man = man_load("gapfill", sym)
    got = 0
    by_year: dict[int, list[pl.DataFrame]] = {}
    for dn in miss:
        day = str(datetime.fromtimestamp(dn * DAY_MS / 1000, UTC).date())
        key = f"data/futures/um/daily/klines/{bn}/1m/{bn}-1m-{day}.zip"
        if key in man:
            continue
        b = get(f"{BV}/{key}")
        if b is None:
            man[key] = "404"
            continue
        man[key] = check_zip(b, key, None, "checksum")
        by_year.setdefault(int(day[:4]), []).append(parse_klines(unzip_csv(b)))
        got += 1
    for y, parts in by_year.items():
        path = KL / sym / f"{y}.parquet"
        d = pl.concat(([pl.read_parquet(path)] if path.exists() else []) + parts).unique("ts", keep="first").sort("ts")
        write_compact(d, path)
    man_save("gapfill", sym, man)
    return {"sym": sym, "missing_days": len(miss), "filled": got}


def run_kind(kind: str, workers: int, only: list[str] | None = None) -> None:
    fn = {"klines": klines_one, "metrics": metrics_one, "funding": funding_one, "gapfill": gapfill_one}[kind]
    u = load_universe()
    if only:
        u = [r for r in u if r["bybit"] in only]
    t0 = time.time()
    done, fails = 0, []
    with ThreadPoolExecutor(min(workers, MAX_WORKERS)) as ex:
        futs = {ex.submit(fn, r): r["bybit"] for r in u}
        for f in as_completed(futs):
            s = futs[f]
            try:
                res = f.result()
                done += 1
                log(f"{kind}.log", f"ok {s} {res} [{done}/{len(u)}] {TH.bytes / 1e9:.2f} GB {TH.requests} req "
                                   f"{time.time() - t0:.0f}s throttles {TH.events}")
            except Exception as e:  # noqa: BLE001 - one symbol failing must not stop the others
                fails.append(s)
                log(f"{kind}.log", f"FAIL {s} {e!r}")
    log(f"{kind}.log", f"done {done}/{len(u)} fails {fails} downloaded {TH.bytes / 1e9:.3f} GB {TH.requests} req "
                       f"throttle events {TH.events}")
    print(f"{kind}: {done}/{len(u)} ok, fails {fails}, {TH.bytes / 1e9:.3f} GB, {TH.requests} req, throttles {TH.events}")


# ------------------------------------------------------------------ Bybit validation sample


def bybit_trades_1m(raw_gz: bytes, chunk: int = 16 << 20) -> pl.DataFrame:
    """Bybit public trade archive (csv.gz bytes) -> 1m signed flow in the Binance kline layout, streamed in chunks.

    side = taker side (Buy = taker buy). buy_q = sum(price * size) over taker buys (USDT), quote_vol over all prints,
    n_trades = number of archive rows (fills), ts = minute OPEN time (floor of the trade time).
    """
    import gzip

    parts = []
    with gzip.GzipFile(fileobj=io.BytesIO(raw_gz)) as f:
        header = f.readline()
        rest = b""
        while True:
            b = f.read(chunk)
            eof = len(b) < chunk
            buf = rest + b
            if eof:
                body, rest = buf, b""
            else:
                cut = buf.rfind(b"\n") + 1
                body, rest = buf[:cut], buf[cut:]
            if body.strip():
                df = pl.read_csv(header + body, columns=["timestamp", "side", "size", "price"],
                                 schema_overrides={"timestamp": pl.Float64, "side": pl.Utf8, "size": pl.Float64, "price": pl.Float64})
                df = df.with_columns((pl.col("timestamp") * 1000).round().cast(pl.Int64).alias("t_ms"))
                df = df.with_columns((pl.col("t_ms") // MIN_MS * MIN_MS).alias("ts"),
                                     (pl.col("size") * pl.col("price")).alias("q"), (pl.col("side") == "Buy").alias("buy"))
                parts.append(df.sort("t_ms").group_by("ts").agg(
                    pl.col("t_ms").first().alias("t_first"), pl.col("price").first().alias("open"),
                    pl.col("t_ms").last().alias("t_last"), pl.col("price").last().alias("close"),
                    pl.col("price").max().alias("high"), pl.col("price").min().alias("low"),
                    pl.col("size").sum().alias("volume"), pl.col("q").sum().alias("quote_vol"),
                    pl.col("q").filter(pl.col("buy")).sum().alias("buy_q"), pl.len().alias("n_trades")))
            if eof:
                break
    if not parts:
        return pl.DataFrame()
    a = pl.concat(parts)
    return (a.sort("t_first").group_by("ts").agg(
        pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
        pl.col("close").sort_by("t_last").last(), pl.col("volume").sum(), pl.col("quote_vol").sum(), pl.col("buy_q").sum(),
        pl.col("n_trades").sum().cast(pl.Int32))
        .sort("ts")
        .with_columns(*[pl.col(c).cast(F32) for c in ("open", "high", "low", "close", "volume", "quote_vol", "buy_q")]))


def sample_design() -> dict:
    """Seeded sample: BTC / ETH / SOL + 3 T2-T3 names; 10 days each (5 llm_in_sample, 5 clean_holdout)."""
    rng = np.random.default_rng(SAMPLE_SEED)
    u = {r["bybit"]: r for r in load_universe()}
    ever = dcx_ever_t123()
    # candidates: alts with >= 300 T2 / T3 days and Binance 1m from 2025-01 (both venues over the whole sampling window)
    cand = sorted(s for s, e in ever.items() if s in u and e["best_tier"] in (2, 3) and e["n_days_t2"] + e["n_days_t3"] >= 300
                  and s not in MUST and (KL / s / "2025.parquet").exists())
    alts = sorted(rng.choice(cand, size=3, replace=False).tolist())
    lo_is, hi_is = date(2025, 1, 1), CUTOFF - timedelta(days=1)
    lo_ho, hi_ho = CUTOFF, date(2026, 12, 18)
    out = {"seed": SAMPLE_SEED, "alt_candidates": cand, "symbols": {}}
    for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT"] + alts:
        days = []
        for lo, hi in ((lo_is, hi_is), (lo_ho, hi_ho)):
            n = (hi - lo).days + 1
            days += [str(lo + timedelta(days=int(i))) for i in sorted(rng.choice(n, size=5, replace=False))]
        out["symbols"][s] = days
    return out


def bybit_sample() -> None:
    sp = BYS / "sample.json"
    if sp.exists():
        des = json.loads(sp.read_text(encoding="utf-8"))
    else:
        des = sample_design()
        BYS.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(des, indent=1), encoding="utf-8")
    raw_bytes = 0
    for s, days in des["symbols"].items():
        for d in days:
            p = BYS / s / f"{d}.parquet"
            if p.exists():
                continue
            b = get(BYBIT_TR.format(s=s, d=d), timeout=300)
            if b is None:
                log("bybit_sample.log", f"404 {s} {d}")
                continue
            raw_bytes += len(b)
            agg = bybit_trades_1m(b)
            del b                                     # raw archive never touches disk
            write_compact(agg, p)
            log("bybit_sample.log", f"ok {s} {d} rows {agg.height}")
    des["raw_bytes_downloaded_this_run"] = raw_bytes
    sp.write_text(json.dumps(des, indent=1), encoding="utf-8")
    print(f"bybit sample done, raw {raw_bytes / 1e9:.3f} GB (streamed, not stored)")


# ------------------------------------------------------------------ coverage and join checks (no predictive statistics)


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def coverage_rows(only: list[str]) -> dict:
    """Coverage rows for a batch of symbols (run in a child process: polars retains memory across symbols)."""
    u = [r for r in load_universe() if r["bybit"] in set(only)]
    krow, mrow, frow, jrow = [], [], [], []
    for r in u:
        s = r["bybit"]
        fs = sorted((KL / s).glob("*.parquet"))
        if fs:
            d0 = pl.concat([pl.read_parquet(f, columns=["ts", "quote_vol", "n_trades", "px_exp"]) for f in fs]).sort("ts")
            d = trim_dead(d0)
            dead = d0.height - d.height
            last_row = int(d0["ts"].max())
            del d0
            t = d["ts"].to_numpy()
            gap = np.diff(t) // MIN_MS
            exp = int((t[-1] - t[0]) // MIN_MS + 1)
            krow.append({"symbol": s, "binance": r["binance"], "first_day": str(datetime.fromtimestamp(t[0] / 1000, UTC).date()),
                         "last_day": str(datetime.fromtimestamp(t[-1] / 1000, UTC).date()),
                         "last_row_day": str(datetime.fromtimestamp(last_row / 1000, UTC).date()), "dead_tail_rows": dead,
                         "rows": d.height, "expected": exp,
                         "missing_share": 1 - d.height / exp, "dup": int(d.height - d["ts"].n_unique()),
                         "off_grid": int((t % MIN_MS != 0).sum()), "zero_vol_share": float((d["quote_vol"] == 0).mean()),
                         "max_gap_min": int(gap.max()) if len(t) > 1 else 0, "n_gaps": int((gap > 1).sum()),
                         "px_exps": ",".join(str(x) for x in sorted(d["px_exp"].unique().to_list())),
                         "bytes": _dir_bytes(KL / s)})
        mp = MET / f"{s}.parquet"
        if mp.exists() and not os.environ.get("RELX_COV_SKIP_METRICS"):    # skip while the metrics phase is writing
            m = pl.read_parquet(mp)
            t = m["ts"].to_numpy()
            exp = int((t[-1] - t[0]) // M5_MS + 1)
            row = {"symbol": s, "first_day": str(datetime.fromtimestamp(t[0] / 1000, UTC).date()),
                   "last_day": str(datetime.fromtimestamp(t[-1] / 1000, UTC).date()), "rows": m.height,
                   "missing_share": 1 - m.height / exp, "off_grid": int((t % M5_MS != 0).sum())}
            for c in MCOLS[2:]:
                if c in m.columns:
                    nn = m.filter(pl.col(c).is_not_null() & pl.col(c).is_not_nan())
                    row[f"{c}_first"] = str(datetime.fromtimestamp(nn["ts"][0] / 1000, UTC).date()) if nn.height else None
                    row[f"{c}_null_share"] = 1 - nn.height / m.height
            mrow.append(row)
        fp = FUND / f"{s}.parquet"
        if fp.exists():
            f_ = pl.read_parquet(fp)
            frow.append({"symbol": s, "first": str(datetime.fromtimestamp(f_["ts"][0] / 1000, UTC)),
                         "last": str(datetime.fromtimestamp(f_["ts"][-1] / 1000, UTC)), "rows": f_.height,
                         "intervals_h": ",".join(str(x) for x in sorted({int(x) for x in f_["interval_h"].drop_nulls().unique()}))})
        if fs:
            jrow.append(join_check(s))
    return {"klines": krow, "metrics": mrow, "funding": frow, "join": jrow}


def coverage(batch: int = 4) -> None:
    import subprocess
    import sys

    syms = [r["bybit"] for r in load_universe()]
    parts = OUT / "cov_parts"
    parts.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, POLARS_MAX_THREADS="2", PYTHONIOENCODING="utf-8")
    acc: dict[str, list] = {"klines": [], "metrics": [], "funding": [], "join": []}
    for i in range(0, len(syms), batch):
        out = parts / f"part_{i:04d}.json"
        subprocess.run([sys.executable, "-m", "ai_trader.research.relx_data", "coverage_part", "--out", str(out),
                        "--only", *syms[i:i + batch]], check=True, env=env, cwd=str(ROOT))
        got = json.loads(out.read_text(encoding="utf-8"))
        for k in acc:
            acc[k] += got[k]
        out.unlink()
    parts.rmdir()
    OUT.mkdir(parents=True, exist_ok=True)
    K, M, F, J = (pl.DataFrame(acc[k], infer_schema_length=None) if acc[k] else pl.DataFrame()
                  for k in ("klines", "metrics", "funding", "join"))
    for name, df in (("klines", K), ("metrics", M), ("funding", F), ("join", J)):
        if df.height:
            df.write_parquet(OUT / f"coverage_{name}.parquet")
    sizes = {k: _dir_bytes(p) for k, p in (("klines", KL), ("metrics", MET), ("funding", FUND), ("bybit_sample", BYS))}
    sizes["total"] = _dir_bytes(OUT)
    sizes["lake_binance_check"] = lake_binance_check() if (KL / "ETHUSDT").exists() else None
    (OUT / "sizes.json").write_text(json.dumps(sizes, indent=1), encoding="utf-8")
    write_coverage_md(K, M, F, J, sizes)
    print(json.dumps(sizes))


def _bybit_ref(s: str) -> tuple[pl.DataFrame | None, int]:
    """Bybit reference bars for the join check: DCX 1m (BTC, ETH) else DCX 5m."""
    p1 = DCX_K1 / f"{s}.parquet"
    if p1.exists():
        return pl.read_parquet(p1, columns=["ts", "close", "turnover"]), MIN_MS
    p5 = DCX_K5 / f"{s}.parquet"
    if p5.exists():
        return pl.read_parquet(p5, columns=["ts", "close", "turnover"]), M5_MS
    return None, 0


def join_check(s: str) -> dict:
    """Timestamp alignment vs Bybit bars: share of matched bar opens, median |log(close_bn / close_by)| (asset identity),
    and which lag k in {-1, 0, +1} bars maximises corr(r_bn[t], r_by[t+k]) (bar-open convention check; expect 0)."""
    ref, step = _bybit_ref(s)
    row = {"symbol": s, "ref": None if ref is None else ("dcx_k1" if step == MIN_MS else "dcx_k5")}
    if ref is None or ref.height == 0:
        return row
    lo = int(ref["ts"].min())
    y0 = datetime.fromtimestamp(lo / 1000, UTC).year
    fs = [f for f in sorted((KL / s).glob("*.parquet")) if int(f.stem) >= y0]
    if not fs:
        return row
    bn = trim_dead(prices_f64(pl.concat([pl.read_parquet(f, columns=["ts", "px_exp", "close", "quote_vol"]) for f in fs])
                              .filter(pl.col("ts") >= lo)).drop("px_exp"))
    if step == M5_MS:                              # aggregate Binance 1m to 5m (open-time grid; last close; all 5 minutes present)
        bn = (bn.with_columns((pl.col("ts") // M5_MS * M5_MS).alias("ts5")).group_by("ts5")
              .agg(pl.col("close").sort_by("ts").last(), pl.col("quote_vol").sum(), pl.len().alias("n"))
              .filter(pl.col("n") == 5).rename({"ts5": "ts"}).drop("n"))
    j = bn.join(ref, on="ts", how="inner", suffix="_by").sort("ts")
    row.update({"bn_bars_in_window": bn.height, "ref_bars": ref.height, "matched": j.height,
                "matched_share_of_ref": j.height / max(ref.height, 1)})
    if j.height < 100:
        return row
    lr = np.log(j["close"].cast(pl.Float64).to_numpy() / j["close_by"].to_numpy())
    row["med_log_px_ratio"] = float(np.nanmedian(lr))          # ~0 same asset and multiplier; ~ln(1000) etc. otherwise
    row["med_abs_log_px_ratio"] = float(np.nanmedian(np.abs(lr)))
    row["p99_abs_log_px_ratio"] = float(np.nanpercentile(np.abs(lr), 99))
    ts = j["ts"].to_numpy()
    contig = np.r_[False, np.diff(ts) == step]
    a = np.diff(np.log(j["close"].cast(pl.Float64).to_numpy()), prepend=np.nan)
    b = np.diff(np.log(j["close_by"].to_numpy()), prepend=np.nan)
    a[~contig] = np.nan
    b[~contig] = np.nan
    row["turnover_ratio_bn_by"] = float(j["quote_vol"].sum() / max(j["turnover"].sum(), 1e-9))
    del j, lr
    cs = {}
    for k in (-1, 0, 1):
        x, y = (a[:-k], b[k:]) if k > 0 else (a[-k:], b[:len(b) + k]) if k < 0 else (a, b)
        ok = np.isfinite(x) & np.isfinite(y)
        cs[k] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 50 else float("nan")
    row.update({"corr_lag_m1": cs[-1], "corr_lag0": cs[0], "corr_lag_p1": cs[1],
                "best_lag": int(max(cs, key=lambda k: -1e9 if np.isnan(cs[k]) else cs[k]))})
    return row


def lake_binance_check(sym: str = "ETHUSDT") -> dict:
    """Lake Binance 1m bars (event_ts = open time) vs the archive perp bars. The lake series turned out to be Binance SPOT
    (volume ~1/7 of the perp, turnover null, closes differ by the basis), so this is an alignment check: the median
    |log(close_perp / close_lake)| should be smallest at shift 0 if both use the bar-open convention."""
    import duckdb

    g = (ROOT / "data" / "lake" / "bars" / "venue=binance" / "price_type=last" / "freq=1m").as_posix() + "/*/*.parquet"
    try:
        lake = pl.from_arrow(duckdb.sql(f"select epoch_ms(event_ts) as ts, close as close_lake, volume as v_lake "
                                        f"from read_parquet('{g}') where symbol = '{sym}'").arrow())
    except Exception as e:  # noqa: BLE001 - lake layout differs: recorded
        return {"symbol": sym, "error": repr(e)}
    bn = prices_f64(pl.concat([pl.read_parquet(f, columns=["ts", "px_exp", "close", "volume"])
                               for f in sorted((KL / sym).glob("*.parquet")) if int(f.stem) >= 2023]))
    out = {"symbol": sym, "lake_rows": lake.height}
    for sh in (-1, 0, 1):
        j = bn.with_columns(pl.col("ts") + sh * MIN_MS).join(lake, on="ts", how="inner")
        if j.height == 0:
            continue
        lr = np.abs(np.log(j["close"].to_numpy() / j["close_lake"].to_numpy()))
        out[f"med_abs_log_diff_shift{sh:+d}"] = float(np.median(lr))
        if sh == 0:
            out["matched"] = j.height
            out["close_equal_share"] = float((lr < 1e-12).mean())
            out["volume_ratio_perp_over_lake_med"] = float((j["volume"].cast(pl.Float64) / j["v_lake"]).median())
    return out


def write_coverage_md(K: pl.DataFrame, M: pl.DataFrame, F: pl.DataFrame, J: pl.DataFrame, sizes: dict) -> None:
    lines = ["# RELX R1 coverage (generated by relx_data coverage)", "", f"built {datetime.now(UTC):%Y-%m-%d %H:%M} UTC", "",
             "sizes (bytes): " + json.dumps(sizes), ""]

    def tbl(df: pl.DataFrame, cols: list[str]) -> list[str]:
        cols = [c for c in cols if c in df.columns]
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df.select(cols).iter_rows():
            out.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
        return out

    if K.height:
        lines += ["## Binance 1m klines", ""] + tbl(K.sort("symbol"), ["symbol", "binance", "first_day", "last_day", "dead_tail_rows", "rows", "n_gaps",
                                                                        "missing_share", "max_gap_min", "zero_vol_share", "dup",
                                                                        "off_grid", "bytes"]) + [""]
    if M.height:
        lines += ["## Binance 5m metrics", ""] + tbl(M.sort("symbol"), ["symbol", "first_day", "last_day", "rows", "missing_share",
                                                                         "sum_open_interest_first",
                                                                         "count_toptrader_long_short_ratio_first",
                                                                         "sum_taker_long_short_vol_ratio_first",
                                                                         "sum_open_interest_null_share"]) + [""]
    if F.height:
        lines += ["## Binance funding", ""] + tbl(F.sort("symbol"), ["symbol", "first", "last", "rows", "intervals_h"]) + [""]
    if J.height:
        lines += ["## Join check vs Bybit (DCX k1 / k5)", ""] + tbl(J.sort("symbol"), [
            "symbol", "ref", "matched", "matched_share_of_ref", "med_log_px_ratio", "med_abs_log_px_ratio", "p99_abs_log_px_ratio", "corr_lag_m1",
            "corr_lag0", "corr_lag_p1", "best_lag", "turnover_ratio_bn_by"]) + [""]
    (OUT / "coverage.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ CLI


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["universe", "plan", "klines", "metrics", "funding", "gapfill", "bybit_sample", "coverage",
                                    "coverage_part",
                                    "all"])
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.cmd == "universe":
        universe()
    elif a.cmd == "plan":
        plan(a.workers)
    elif a.cmd in ("klines", "metrics", "funding", "gapfill"):
        run_kind(a.cmd, a.workers, a.only)
    elif a.cmd == "bybit_sample":
        bybit_sample()
    elif a.cmd == "coverage_part":
        Path(a.out).write_text(json.dumps(coverage_rows(a.only)), encoding="utf-8")
    elif a.cmd == "all":                           # sequential phases: never more than MAX_WORKERS downloads at once
        for k in ("klines", "funding"):
            run_kind(k, a.workers, a.only)
        bybit_sample()
        run_kind("metrics", a.workers, a.only)
        coverage()
    else:
        coverage()


if __name__ == "__main__":
    main()
