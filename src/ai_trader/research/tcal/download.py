"""Tardis.dev FREE first-day-of-month Deribit option datasets -> hourly per-instrument aggregates (block TCAL; research only).

LICENCE (Tardis.dev Terms of Service, docs.tardis.dev/legal/terms-of-service, read by the desk 2026-12-24): the free
first-day-of-month samples may be used for internal research incl. trading analysis (9.1), perpetual licence for sample data
(9.4), NO redistribution of the Data (9.2), derived data may be shared only in research / reports or as aggregates of
>= 10-minute candles (9.3), no foundation-model training (9.5). The repo is PUBLIC: everything written here lives under
data/ (git-ignored); reports carry aggregate statistics only. Never commit these files.

Sources (no API key; one file at a time; backoff on errors):
  quotes        https://datasets.tardis.dev/v1/deribit/quotes/YYYY/MM/01/OPTIONS.csv.gz           every first-of-month
  options_chain https://datasets.tardis.dev/v1/deribit/options_chain/YYYY/MM/01/OPTIONS.csv.gz    a declared subsample
Per day: download to data/raw/tardis_tmp/<kind>_<date>.csv.gz, stream-parse (gzip text chunks of 24 MB parsed by polars; the
file is time-ordered, so rows are buffered one UTC hour at a time and each completed hour is aggregated and dropped), write
data/research/tardis_deribit/<kind>/<YYYY-MM-01>.parquet (zstd) + manifest.json (own manifest), then DELETE the temp file.
Aggregates per (hour, symbol):
  quotes: n updates, the 60 minute-end book snapshots of the hour (forward-filled from the prevailing state) reduced to
          n_two_min (two-sided minutes), spread median / mean (coin units) and relative spread median / mean ((ask - bid) /
          mid), the prevailing book at the hour START and END (bid, ask, sizes), min ask / max bid over all updates.
  options_chain: prevailing bid_iv / ask_iv / mark_iv / mark_price / underlying_price / delta at the hour end, n updates.
Budgets enforced before every day: free disk >= 20 GB after reserving the file size, dataset <= 2 GB, never touches
data/lake or data/research/options*. Resumable by (kind, day).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal.download quotes [2019-04 2026-12]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal.download options_chain 2020-01,2022-01,2024-01
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[4]
TMP = ROOT / "data" / "raw" / "tardis_tmp"
OUT = ROOT / "data" / "research" / "tardis_deribit"
URL = "https://datasets.tardis.dev/v1/deribit/{kind}/{y:04d}/{m:02d}/01/OPTIONS.csv.gz"
MIN_FREE_GB = 20.0
MAX_DATASET_GB = 2.0
FORBIDDEN = (ROOT / "data" / "lake", ROOT / "data" / "research" / "options", ROOT / "data" / "research" / "options_eth")
H_US = 3_600_000_000
CHUNK = 16 << 20
PAUSE_S = 20
STATS = {"bytes_downloaded": 0}


class QuotaExhausted(RuntimeError):
    pass


def _guard(p: Path) -> None:
    rp = p.resolve()
    for f in FORBIDDEN:
        if rp == f.resolve() or f.resolve() in rp.parents:
            raise RuntimeError(f"refusing to write under {f}")


def _dir_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0


def manifest() -> dict:
    f = OUT / "manifest.json"
    return json.loads(f.read_text()) if f.is_file() else {"days": {}}


def save_manifest(m: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, OUT / "manifest.json")


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ai-trader-research"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("x-dataset-size") or r.headers.get("Content-Length") or 0)


def fetch(url: str, dst: Path, tries: int = 8) -> int:
    _guard(dst)
    wait = 5.0
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ai-trader-research"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
                n = 0
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
            STATS["bytes_downloaded"] += n
            return n
        except urllib.error.HTTPError as e:
            if dst.exists():
                dst.unlink()
            if i == tries - 1 or e.code not in (429, 500, 502, 503, 504):
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            ra_s = float(ra) if ra and ra.replace(".", "").isdigit() else None
            if ra_s is not None and ra_s > 3600:
                # 2026-12-24: after ~16.8 GB the free endpoint answers 429 code 277 "This account has reached its data transfer
                # limit" with Retry-After ~30 days; never sleep / retry on that, stop the run (the days stay missing)
                raise QuotaExhausted(f"data transfer limit; Retry-After {ra_s / 86400:.1f} days") from e
            time.sleep(ra_s if ra_s is not None else (300 * (i + 1) if e.code == 429 else wait))
            wait = min(wait * 2, 120)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if dst.exists():
                dst.unlink()
            if i == tries - 1:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 120)
    raise RuntimeError("unreachable")


# ====================================================================== streaming aggregation (minute snapshots)
M_US = 60_000_000


def _read_chunks(path: Path, cols: dict):
    """Yield polars frames of ~CHUNK decompressed bytes (cut at a newline) with the requested columns."""
    import gzip
    import io

    with gzip.open(path, "rb") as fh:
        header = fh.readline()
        names = header.decode().strip().split(",")
        idx = [names.index(c) for c in cols]
        rest = b""
        while True:
            blk = fh.read(CHUNK)
            if not blk:
                break
            buf = rest + blk
            cut = buf.rfind(b"\n")
            if cut < 0:
                rest = buf
                continue
            body, rest = buf[: cut + 1], buf[cut + 1:]
            yield pl.read_csv(io.BytesIO(header + body), columns=idx, schema_overrides=cols, infer_schema=False)
        if rest.strip():
            yield pl.read_csv(io.BytesIO(header + rest), columns=idx, schema_overrides=cols, infer_schema=False)


QCOLS = {"symbol": pl.Utf8, "timestamp": pl.Int64, "ask_amount": pl.Float64, "ask_price": pl.Float64, "bid_price": pl.Float64,
         "bid_amount": pl.Float64}
QREN = {"timestamp": "ts", "ask_price": "ask", "bid_price": "bid", "ask_amount": "ask_amt", "bid_amount": "bid_amt"}
CCOLS = {"symbol": pl.Utf8, "timestamp": pl.Int64, "bid_price": pl.Float64, "bid_iv": pl.Float64, "ask_price": pl.Float64,
         "ask_iv": pl.Float64, "mark_price": pl.Float64, "mark_iv": pl.Float64, "underlying_price": pl.Float64, "delta": pl.Float64}
CREN = {"timestamp": "ts", "ask_price": "ask", "bid_price": "bid"}
CVALS = ("bid_iv", "ask_iv", "mark_iv", "mark_price", "underlying_price", "delta", "bid", "ask")
STATE = ["bid", "ask", "bid_amt", "ask_amt"]


def quote_hour(hr: int, parts: list[pl.DataFrame], carry: pl.DataFrame | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Finalize one UTC hour from per-chunk minute partials: minute-end book snapshots (forward-filled from the prevailing
    state), time-sampled spread statistics over the 60 snapshots, update counts, min ask / max bid, start / end books."""
    m = (pl.concat(parts).group_by("minute", "symbol", maintain_order=True)
         .agg(*[pl.col(c).last() for c in STATE], pl.col("n").sum(), pl.col("ask_min").min(), pl.col("bid_max").max()))
    syms = m.select("symbol").unique()
    if carry is not None and carry.height:
        syms = pl.concat([syms, carry.select("symbol")]).unique()
    m0 = hr * 60
    grid = syms.join(pl.DataFrame({"minute": list(range(m0, m0 + 60))}, schema={"minute": pl.Int64}), how="cross")
    g = grid.join(m.select("minute", "symbol", *STATE), on=["minute", "symbol"], how="left")
    if carry is not None and carry.height:
        g = pl.concat([carry.select("symbol", *STATE).with_columns(pl.lit(m0 - 1, pl.Int64).alias("minute")).select(g.columns), g])
    g = g.sort("symbol", "minute").with_columns([pl.col(c).forward_fill().over("symbol") for c in STATE]).filter(pl.col("minute") >= m0)
    ok = pl.col("bid").is_not_null() & pl.col("ask").is_not_null() & (pl.col("ask") > pl.col("bid")) & (pl.col("bid") > 0)
    g = g.with_columns(pl.when(ok).then(pl.col("ask") - pl.col("bid")).alias("spr"),
                       pl.when(ok).then((pl.col("ask") - pl.col("bid")) / ((pl.col("ask") + pl.col("bid")) / 2)).alias("rel"), ok.alias("ok"))
    stats = g.group_by("symbol").agg(pl.col("ok").sum().alias("n_two_min"), pl.col("spr").median().alias("spr_med"),
                                     pl.col("spr").mean().alias("spr_mean"), pl.col("rel").median().alias("rel_med"),
                                     pl.col("rel").mean().alias("rel_mean"), *[pl.col(c).last().alias(f"{c}_end") for c in STATE])
    cnt = m.group_by("symbol").agg(pl.col("n").sum(), pl.col("ask_min").min(), pl.col("bid_max").max())
    out = stats.join(cnt, on="symbol", how="left").with_columns(pl.col("n").fill_null(0))
    if carry is not None and carry.height:
        out = out.join(carry.select("symbol", *[pl.col(c).alias(f"{c}_start") for c in STATE]), on="symbol", how="left")
    else:
        out = out.with_columns([pl.lit(None, pl.Float64).alias(f"{c}_start") for c in STATE])
    out = out.filter((pl.col("n") > 0) | pl.col("bid_end").is_not_null() | pl.col("ask_end").is_not_null()).with_columns(pl.lit(hr, pl.Int64).alias("hour"))
    new_carry = out.select("symbol", *[pl.col(f"{c}_end").alias(c) for c in STATE])
    return out, new_carry


def stream_day(path: Path, kind: str) -> pl.DataFrame:
    """Chunked streaming: each ~CHUNK piece is reduced to (minute, symbol) partials (quotes) or (hour, symbol) last values
    (options_chain); a quote hour is finalized when a later hour appears. Memory ~ one chunk + one hour of minute partials
    (an event-level per-hour design was measured at 1.2 GB on a 50 MB file; Deribit days reach ~700 M quote updates)."""
    out, carry = [], None
    if kind == "quotes":
        cur, parts = None, []
        for d in _read_chunks(path, QCOLS):
            d = d.rename(QREN).with_columns((pl.col("ts") // M_US).alias("minute"))
            g = (d.group_by("minute", "symbol", maintain_order=True)
                 .agg(*[pl.col(c).last() for c in STATE], pl.len().alias("n"), pl.col("ask").min().alias("ask_min"),
                      pl.col("bid").max().alias("bid_max")))
            g = g.with_columns((pl.col("minute") // 60).alias("hour"))
            del d
            for hr in sorted(g["hour"].unique().to_list()):
                gh = g.filter(pl.col("hour") == hr).drop("hour")
                if cur is None:
                    cur = hr
                if hr < cur:                      # late rows of an already finalized hour: dropped (counted)
                    STATS["late_rows"] = STATS.get("late_rows", 0) + gh.height
                    continue
                if hr > cur:
                    o, carry = quote_hour(cur, parts, carry)
                    out.append(o)
                    parts, cur = [], hr
                parts.append(gh)
        if parts:
            o, carry = quote_hour(cur, parts, carry)
            out.append(o)
        res = pl.concat(out, how="diagonal_relaxed")
    else:
        for d in _read_chunks(path, CCOLS):
            d = d.rename(CREN).with_columns((pl.col("ts") // H_US).alias("hour"))
            out.append(d.group_by("hour", "symbol", maintain_order=True).agg(pl.len().alias("n"), *[pl.col(c).drop_nulls().last().alias(c) for c in CVALS]))
        res = (pl.concat(out).group_by("hour", "symbol", maintain_order=True)
               .agg(pl.col("n").sum(), *[pl.col(c).drop_nulls().last() for c in CVALS]))
    return res.with_columns((pl.col("hour") * 3_600_000).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").alias("hour_ts")).sort("hour", "symbol")


def do_day(kind: str, d: date, log=print) -> dict | None:
    key = f"{kind}/{d.isoformat()}"
    m = manifest()
    if key in m["days"]:
        return None
    url = URL.format(kind=kind, y=d.year, m=d.month)
    size = head_size(url)
    TMP.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(TMP).free / 1e9
    ds = _dir_gb(OUT)
    if free - size / 1e9 < MIN_FREE_GB or ds > MAX_DATASET_GB:
        raise RuntimeError(f"budget: free {free:.1f} GB, file {size / 1e9:.2f} GB, dataset {ds:.2f} GB")
    tmp = TMP / f"{kind}_{d.isoformat()}.csv.gz"
    STATS["late_rows"] = 0
    t0 = time.time()
    try:
        n = fetch(url, tmp)
        t1 = time.time()
        a = stream_day(tmp, kind)
    finally:
        if tmp.exists():
            tmp.unlink()
    dst = OUT / kind / f"{d.isoformat()}.parquet"
    _guard(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    a.write_parquet(dst.with_suffix(".tmp"), compression="zstd")
    os.replace(dst.with_suffix(".tmp"), dst)
    rec = {"bytes_downloaded": n, "rows_out": a.height, "symbols": int(a["symbol"].n_unique()), "parquet_bytes": dst.stat().st_size,
           "dl_s": round(t1 - t0), "parse_s": round(time.time() - t1), "late_minute_rows_dropped": STATS.get("late_rows", 0), "at": datetime.now(UTC).isoformat(timespec="seconds")}
    m = manifest()
    m["days"][key] = rec
    save_manifest(m)
    log(f"{key}: {n / 1e6:.0f} MB downloaded, {a.height} rows, {rec['parquet_bytes'] / 1e6:.1f} MB parquet, dl {rec['dl_s']} s, parse {rec['parse_s']} s, dataset {_dir_gb(OUT):.3f} GB")
    return rec


def months(a: str, b: str) -> list[date]:
    y, m = map(int, a.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= b:
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    kind = argv[0]
    if len(argv) > 1 and "," in argv[1]:
        days = [date(int(x[:4]), int(x[5:7]), 1) for x in argv[1].split(",")]
    else:
        days = months(argv[1] if len(argv) > 1 else "2019-04", argv[2] if len(argv) > 2 else "2026-12")
    for d in days:
        try:
            if do_day(kind, d, log=lambda s: print(s, flush=True)) is not None:
                time.sleep(PAUSE_S)                      # polite pacing between files (HTTP 429 seen after ~15 GB in a burst)
        except QuotaExhausted as e:
            print(f"{kind}/{d}: {e}; stopping (remaining days stay missing)", flush=True)
            break
        except urllib.error.HTTPError as e:
            print(f"{kind}/{d}: HTTP {e.code}, skipped", flush=True)
        except RuntimeError as e:
            if str(e).startswith("budget"):
                print(f"{kind}/{d}: {e}; stopping", flush=True)
                break
            print(f"{kind}/{d}: FAILED {str(e)[:200]}", flush=True)
        except Exception as e:  # noqa: BLE001 - one bad day never stops the run; it stays out of the manifest (retried later)
            print(f"{kind}/{d}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"done: {STATS['bytes_downloaded'] / 1e9:.2f} GB downloaded this run; dataset {_dir_gb(OUT):.3f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
