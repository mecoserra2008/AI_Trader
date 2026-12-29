"""MSTAPE: millisecond-tape aggregates for COSTAUD's stop events, mid and illiquid tiers (DATAOPS 2026-12-29).

DATA PREPARATION ONLY. No hypothesis statistic (no pooling, quantile, test or verdict) is computed here; the output is one
row per stop event with tape facts around its trigger, for a later registered read of the mid-tier stop budget
(research/reports/costaud_2026-12-29.md section 3: the 3 s method fills 3-6 s after the trigger and is an upper bound).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1400 --slots heavy --threads 1 --name mstape --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.mstape plan
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.mstape run [--workers 3] [--only SYM ..]
    ... mstape status

Events (plan): every row of data/research/costaud/meas/full/stop/<SYM>.parquet with a trigger (j >= 0) whose decision i
is in tier 1 (mid) or 2 (illiquid) in meas/full/taker/<SYM>.parquet (crypto only; TradFi carries tier -1). Candle index ->
time: ms = DAY0 + 3 s x index (COSTAUD's full 3 s grid from 2026-11-07); the trigger candle j covers [ms_j, ms_j + 3 s).
Window per event: [ms_j - 6 s, ms_j + 13 s), so a print booked one candle late in the pre-2026-11-27 collector timing
(docs/ORDER_FLOW.md section 2) is still found.

Tape: Bybit public trade dumps https://public.bybit.com/trading/<SYM>/<SYM><YYYY-MM-DD>.csv.gz (every fill, taker side,
0.1 ms timestamps). One day-file at a time per worker is downloaded to data/raw/mstape_tmp/, its size checked against
Content-Length, streamed in 16 MB chunks keeping only prints inside event windows, the day's event rows written to
data/research/mstape/events/<SYM>.parquet (rewritten atomically, read back: row count of that day), and only then
is the raw file deleted.
A download that would leave less than 20 GB free is refused and the run stops. Nothing is written to data/lake.

Per event row (side +1 = long position, sell stop below; -1 = short, buy stop above; "exit side" = taker sells for +1):
  keys        symbol, i, j, side, k, level, tier, q (tier notional, USD), ms_j, day
  found       a print at or through the level exists in the window
  t_trig_us   first such print (us UTC); dt_trig_ms = t_trig - ms_j; trig_px, trig_side (+1 taker buy), trig_rpi
  gap_bp      how far beyond the level that print is (bp, > 0 = worse than the level)
  px_L, side_L, beyond_L_bp   last print at or before t_trig + L ms, L in 0 / 100 / 300 / 1000 / 3000 (raw last price,
                              no tick adjustment; beyond = bp past the level, > 0 = worse)
  vwap_W, notional_W, n_W, worst_W   exit-side prints in [t_trig, t_trig + W ms], W in 1000 / 3000; worst = lowest (long) /
                              highest (short) print price of any side in that span
  px_q, t_q_ms                VWAP of exit-side prints from t_trig until their notional reaches q, and the time it took
                              (NaN / -1 if q is not reached within the window)
  n_win       prints in the whole window
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
MEAS = ROOT / "data" / "research" / "costaud" / "meas" / "full"
OUT = ROOT / "data" / "research" / "mstape"
EV = OUT / "events"
TMP = ROOT / "data" / "raw" / "mstape_tmp"
URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
DAY0_MS = 1794009600000                 # 2026-11-07 00:00 UTC (COSTAUD DAY0)
S3 = 3_000
DAY = 86_400_000
W_LO, W_HI = 6_000, 13_000              # window around ms_j
LATS = (0, 100, 300, 1000, 3000)
WINS = (1000, 3000)
TIER_Q = {1: 100.0, 2: 50.0}           # COSTAUD TIERS caps (mid, illiquid)
MIN_FREE = 20e9
CHUNK = 16 << 20
REFUSED = {"SPYUSDT"}                  # never used (repo rule, as altwk_data.refuse_spy)
UA = "AI_Trader research (non-commercial; MSTAPE data preparation)"
_lock = threading.Lock()


def day_str(day_idx: int) -> str:
    return datetime.fromtimestamp(day_idx * 86400, UTC).strftime("%Y-%m-%d")


# ------------------------------------------------------------------------------------------------------------- plan
def plan() -> dict:
    rows = []
    for f in sorted((MEAS / "stop").glob("*.parquet")):
        s = pl.read_parquet(f, columns=["i", "side", "k", "level", "j"]).filter(pl.col("j") >= 0)
        t = pl.read_parquet(MEAS / "taker" / f.name, columns=["i", "tier"]).unique("i", keep="first")
        x = s.join(t, on="i", how="left").filter(pl.col("tier").is_in([1, 2]))
        if x.height and f.stem not in REFUSED:
            rows.append(x.with_columns(pl.lit(f.stem).alias("symbol")))
    E = pl.concat(rows).with_columns(
        (DAY0_MS + pl.col("j") * S3).alias("ms_j"),
        pl.col("tier").replace_strict(TIER_Q, return_dtype=pl.Float64).alias("q"))
    E = E.with_columns(((pl.col("ms_j") + W_HI - 1) // DAY).alias("day_idx"),        # the day holding the window END
                       ((pl.col("ms_j") - W_LO) // DAY).alias("day_lo"))
    OUT.mkdir(parents=True, exist_ok=True)
    E.write_parquet(OUT / "events_index.parquet", compression="zstd")
    need = pl.concat([E.select("symbol", pl.col("day_idx").alias("d")), E.select("symbol", pl.col("day_lo").alias("d"))]).unique()
    res = {"events": E.height, "by_tier": {str(k): v for k, v in E.group_by("tier").len().iter_rows()},
           "symbols": E["symbol"].n_unique(), "symbol_days": need.height}
    (OUT / "plan.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# --------------------------------------------------------------------------------------------------------- download
def _download(sym: str, day: str) -> Path | None:
    url = URL.format(s=sym, d=day)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for a in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                n = int(r.headers.get("Content-Length") or 0)
                with _lock:
                    if shutil.disk_usage(ROOT).free - n - 0.5e9 < MIN_FREE:
                        raise DiskGuard(f"{sym} {day}: {n / 1e6:.0f} MB would leave < 20 GB free")
                TMP.mkdir(parents=True, exist_ok=True)
                p = TMP / f"{sym}_{day}.csv.gz"
                with open(p, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if n and p.stat().st_size != n:
                p.unlink(missing_ok=True)
                raise OSError(f"size {p.stat().st_size if p.exists() else 0} != {n}")
            return p
        except DiskGuard:
            raise
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 * (a + 1))
        except OSError:
            time.sleep(3 * (a + 1))
    raise RuntimeError(f"download failed: {url}")


class DiskGuard(RuntimeError):
    pass


def _window_prints(p: Path, lo: np.ndarray, hi: np.ndarray) -> pl.DataFrame:
    """Prints of one day-file with t in the union of [lo, hi) (us), streamed in chunks."""
    parts = []
    seq = 0
    with gzip.open(p, "rb") as f:
        header = f.readline()
        cols = header.decode().strip().split(",")
        want = ["timestamp", "side", "size", "price"] + (["RPI"] if "RPI" in cols else [])
        rest = b""
        while True:
            b = f.read(CHUNK)
            eof = len(b) < CHUNK
            buf = rest + b
            if eof:
                body, rest = buf, b""
            else:
                cut = buf.rfind(b"\n") + 1
                body, rest = buf[:cut], buf[cut:]
            if body.strip():
                d = pl.read_csv(header + body, columns=want, schema_overrides={"timestamp": pl.Utf8, "side": pl.Utf8,
                                                                                "size": pl.Float64, "price": pl.Float64})
                ts = d["timestamp"].str.split_exact(".", 1)
                sec = ts.struct.field("field_0").cast(pl.Int64)
                frac = ts.struct.field("field_1").fill_null("0").str.pad_end(6, "0").str.slice(0, 6).cast(pl.Int64)
                t_us = (sec * 1_000_000 + frac).to_numpy()
                k = np.searchsorted(lo, t_us, "right") - 1
                keep = (k >= 0) & (t_us < hi[np.maximum(k, 0)])
                if keep.any():
                    rpi = d["RPI"].cast(pl.Int8, strict=False).fill_null(0) if "RPI" in d.columns else pl.Series([0] * d.height, dtype=pl.Int8)
                    parts.append(pl.DataFrame({"t_us": t_us, "seq": np.arange(seq, seq + d.height, dtype=np.int64),
                                               "px": d["price"], "sz": d["size"],
                                               "sd": np.where(d["side"].to_numpy() == "Buy", 1, -1).astype(np.int8),
                                               "rpi": rpi}).filter(pl.Series(keep)))
                seq += d.height
            if eof:
                break
    if not parts:
        return pl.DataFrame(schema={"t_us": pl.Int64, "seq": pl.Int64, "px": pl.Float64, "sz": pl.Float64, "sd": pl.Int8, "rpi": pl.Int8})
    return pl.concat(parts).sort(["t_us", "seq"])


def _union(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(lo)
    lo, hi = lo[o], hi[o]
    L, H = [lo[0]], [hi[0]]
    for a, b in zip(lo[1:], hi[1:], strict=True):
        if a <= H[-1]:
            H[-1] = max(H[-1], b)
        else:
            L.append(a)
            H.append(b)
    return np.array(L, np.int64), np.array(H, np.int64)


def _event_rows(ev: pl.DataFrame, pr: pl.DataFrame) -> pl.DataFrame:
    t = pr["t_us"].to_numpy()
    px = pr["px"].to_numpy()
    sz = pr["sz"].to_numpy()
    sd = pr["sd"].to_numpy()
    rpi = pr["rpi"].to_numpy()
    out: dict[str, list] = {c: [] for c in ["found", "t_trig_us", "dt_trig_ms", "trig_px", "trig_side", "trig_rpi", "gap_bp", "n_win",
                                            *[f"{x}_{L}" for L in LATS for x in ("px", "side", "beyond")],
                                            *[f"{x}_{W}" for W in WINS for x in ("vwap", "notional", "n", "worst")], "px_q", "t_q_ms"]}
    for side, level, msj, q in ev.select("side", "level", "ms_j", "q").iter_rows():
        a = np.searchsorted(t, (msj - W_LO) * 1000, "left")
        b = np.searchsorted(t, (msj + W_HI) * 1000, "left")
        out["n_win"].append(int(b - a))
        thr = px[a:b] <= level if side > 0 else px[a:b] >= level
        hit = np.flatnonzero(thr)
        if not len(hit):
            for c, v in out.items():
                if c == "n_win":
                    continue
                if c == "found":
                    v.append(False)
                elif c in ("t_trig_us", "dt_trig_ms", "t_q_ms"):
                    v.append(-1)
                elif c in ("trig_side", "trig_rpi") or c.startswith(("side_", "n_")):
                    v.append(0)
                else:
                    v.append(np.nan)
            continue
        n0 = a + hit[0]
        t0 = t[n0]
        out["found"].append(True)
        out["t_trig_us"].append(int(t0))
        out["dt_trig_ms"].append(int(t0 // 1000 - msj))
        out["trig_px"].append(float(px[n0]))
        out["trig_side"].append(int(sd[n0]))
        out["trig_rpi"].append(int(rpi[n0]))
        def bey(p, side=side, level=level):            # bp past the level, > 0 = worse than the level
            return side * (level - p) / level * 1e4
        out["gap_bp"].append(float(bey(px[n0])))
        for L in LATS:
            m = np.searchsorted(t, t0 + L * 1000, "right") - 1
            out[f"px_{L}"].append(float(px[m]))
            out[f"side_{L}"].append(int(sd[m]))
            out[f"beyond_{L}"].append(float(bey(px[m])))
        ex = -side                                     # exit taker side
        for W in WINS:
            e = np.searchsorted(t, t0 + W * 1000, "right")
            sl = slice(n0, e)
            m = sd[sl] == ex
            nt = float((px[sl][m] * sz[sl][m]).sum())
            out[f"notional_{W}"].append(nt)
            out[f"n_{W}"].append(int(m.sum()))
            out[f"vwap_{W}"].append(float((px[sl][m] * sz[sl][m]).sum() / sz[sl][m].sum()) if m.any() else np.nan)
            out[f"worst_{W}"].append(float(px[sl].min() if side > 0 else px[sl].max()))
        m = sd[n0:b] == ex
        cq = np.cumsum((px[n0:b] * sz[n0:b]) * m)
        r = np.searchsorted(cq, q, "left")
        if r < len(cq):
            w = m[: r + 1]
            out["px_q"].append(float((px[n0:n0 + r + 1][w] * sz[n0:n0 + r + 1][w]).sum() / sz[n0:n0 + r + 1][w].sum()))
            out["t_q_ms"].append(int((t[n0 + r] - t0) // 1000))
        else:
            out["px_q"].append(np.nan)
            out["t_q_ms"].append(-1)
    return pl.concat([ev, pl.DataFrame(out, strict=False)], how="horizontal")


def run_symbol(sym: str, E: pl.DataFrame, log) -> dict:
    """One symbol, days in order. Event rows accumulate in events/<SYM>.parquet (rewritten atomically after each day and
    read back), so each raw day-file is deleted right after its rows are on disk. Resumable by (day, row count)."""
    ev = E.filter(pl.col("symbol") == sym).sort("ms_j")
    days = sorted(set(ev["day_idx"].to_list()) | set(ev["day_lo"].to_list()))
    P = EV / f"{sym}.parquet"
    EV.mkdir(parents=True, exist_ok=True)
    acc = pl.read_parquet(P) if P.exists() else None
    legacy = EV / sym                                    # per-day files of the 2026-12-29 GRAMUSDT test run (kept)
    if legacy.is_dir():
        old = [pl.read_parquet(f) for f in sorted(legacy.glob("*.parquet"))]
        old = [o for o in old if acc is None or o["day"][0] not in set(acc["day"].to_list())]
        if old:
            acc = pl.concat(([acc] if acc is not None else []) + old, how="vertical")
    tail = None
    res = {"symbol": sym, "days": 0, "events": 0, "mb_streamed": 0.0, "missing_days": []}
    n_day = dict(ev.group_by("day_idx").len().iter_rows())

    def have(di: int) -> int:
        return 0 if acc is None else acc.filter(pl.col("day") == day_str(di)).height

    def done(di: int) -> bool:
        return n_day.get(di, 0) == 0 or have(di) == n_day[di]

    for di in days:
        day = day_str(di)
        mine = ev.filter(pl.col("day_idx") == di)
        need_self = not done(di)
        need_tail = (not done(di + 1)) and ev.filter((pl.col("day_lo") == di) & (pl.col("day_idx") == di + 1)).height > 0
        if not (need_self or need_tail):
            tail = None
            res["days"] += 1
            continue
        # windows needed from this file: events ending today + events ending tomorrow that start today
        need = ev.filter((pl.col("day_idx") == di) | (pl.col("day_lo") == di))
        lo, hi = _union(((need["ms_j"] - W_LO) * 1000).to_numpy(), ((need["ms_j"] + W_HI) * 1000).to_numpy())
        p = _download(sym, day)
        if p is None:
            res["missing_days"].append(day)
            pr = pl.DataFrame(schema={"t_us": pl.Int64, "seq": pl.Int64, "px": pl.Float64, "sz": pl.Float64, "sd": pl.Int8, "rpi": pl.Int8})
        else:
            res["mb_streamed"] += p.stat().st_size / 1e6
            pr = _window_prints(p, lo, hi)
        allp = pl.concat([tail, pr]) if tail is not None and tail.height else pr
        if need_self and mine.height:
            rows = _event_rows(mine, allp).with_columns(pl.lit(day).alias("day"))
            if acc is not None:
                acc = acc.filter(pl.col("day") != day)
            acc = rows if acc is None else pl.concat([acc, rows.select(acc.columns)], how="vertical")
            tmp = P.with_suffix(".parquet.tmp")
            acc.write_parquet(tmp, compression="zstd", compression_level=9)
            tmp.replace(P)
            if pl.read_parquet(P, columns=["day"]).filter(pl.col("day") == day).height != mine.height:
                raise RuntimeError(f"{sym} {day}: read-back row count mismatch; raw kept at {p}")
            res["events"] += mine.height
        if p is not None:
            p.unlink()                                  # only after the day's rows were written and read back
        tail = pr.filter(pl.col("t_us") >= ((di + 1) * DAY - W_LO - S3) * 1000)
        res["days"] += 1
    if acc is not None and (not P.exists() or pl.read_parquet(P, columns=["i"]).height != acc.height):
        tmp = P.with_suffix(".parquet.tmp")
        acc.write_parquet(tmp, compression="zstd", compression_level=9)
        tmp.replace(P)
    log(json.dumps(res))
    return res


def run(workers: int = 3, only: list[str] | None = None, log=print) -> dict:
    E = pl.read_parquet(OUT / "events_index.parquet")
    syms = E.group_by("symbol").len().sort("len", descending=True)["symbol"].to_list()
    syms = [s for s in syms if s not in REFUSED]
    if only:
        syms = [s for s in syms if s in only]
    t0 = time.time()
    done, errs, mb = 0, [], 0.0
    stop = False
    with ThreadPoolExecutor(workers) as ex, (OUT / "run_log.jsonl").open("a", encoding="utf-8") as lg:
        def lg_write(s: str) -> None:
            with _lock:
                lg.write(s + "\n")
                lg.flush()
        futs = {ex.submit(run_symbol, s, E, lg_write): s for s in syms}
        for f in as_completed(futs):
            s = futs[f]
            try:
                r = f.result()
                done += 1
                mb += r["mb_streamed"]
                log(f"[{done}/{len(syms)}] {s} days {r['days']} events {r['events']} {r['mb_streamed']:.0f} MB "
                    f"(total {mb / 1e3:.2f} GB, {time.time() - t0:.0f} s, free {shutil.disk_usage(ROOT).free / 1e9:.1f} GB)", flush=True)
            except DiskGuard as e:
                errs.append(f"{s}: DISK {e}")
                stop = True
                for g in futs:
                    g.cancel()
            except Exception as e:  # noqa: BLE001 - logged, resumable
                errs.append(f"{s}: {e!r}"[:300])
    res = {"symbols_done": done, "errors": errs, "gb_streamed": round(mb / 1e3, 2), "secs": round(time.time() - t0),
           "stopped_on_disk_guard": stop}
    lg_line = json.dumps({"run_end": datetime.now(UTC).isoformat(timespec="seconds"), **res})
    with (OUT / "run_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(lg_line + "\n")
    return res


def status() -> dict:
    E = pl.read_parquet(OUT / "events_index.parquet", columns=["symbol", "day_idx"])
    files = list(EV.glob("*.parquet"))
    rows = sum(pl.read_parquet(f, columns=["i"]).height for f in files)
    mb = sum(f.stat().st_size for f in files) / 1e6
    return {"events_planned": E.height, "event_rows_written": rows, "files": len(files), "mb": round(mb, 1),
            "tmp_files": len(list(TMP.glob("*.csv.gz"))) if TMP.exists() else 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mstape")
    ap.add_argument("cmd", choices=["plan", "run", "status"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
    elif a.cmd == "run":
        print(json.dumps(run(a.workers, a.only), indent=1))
    else:
        print(json.dumps(status(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
