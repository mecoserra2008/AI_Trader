"""XG stage 2 data: public.bybit.com trades + quote-saver ob200 archives for XAUUSDT and XAUTUSDT, compacted per
symbol-day into data/research/xg/ticks/{tob,grid,trades}/<SYM>/<day>.parquet. Public data only.

    python scripts/xg_ticks.py --days 2026-11-02..2026-11-27 --days 2026-05-04..2026-05-29:weekdays

- tob: one row per change of the top of book (ts = publication ms, cts = matching-engine ms, bid, bid_sz, ask, ask_sz).
- grid: one row per second (state at the end of the second): bid, ask and the VWAP slippage in bp beyond the touch to
  sell (sb*) / buy (sa*) $1k / $5k / $20k through the full 200-level book; NaN if the book is too thin.
- trades: T ms, side (B / S), price, size.
Raw files go to a scratch folder outside data/ (--raw), one symbol-day at a time, and are deleted after compaction.
Memory is kept small (array-backed rows) so the job fits a ~350 MB governor slot.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import time
import zipfile
from array import array
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from xt_study import OB_URL, TRADES_URL, download, trades_compact  # noqa: E402

OUT = ROOT / "data" / "research" / "xg" / "ticks"
XT_TRADES = ROOT / "data" / "research" / "xt" / "bybit_hist" / "trades"
SIZES = (1_000.0, 5_000.0, 20_000.0)
SYMS = ("XAUUSDT", "XAUTUSDT")


def parse_days(specs: list[str]) -> list[str]:
    out = []
    for s in specs:
        rng, _, mode = s.partition(":")
        a, _, b = rng.partition("..")
        d0, d1 = date.fromisoformat(a), date.fromisoformat(b or a)
        for i in range((d1 - d0).days + 1):
            d = d0 + timedelta(days=i)
            if mode == "weekdays" and d.weekday() >= 5:
                continue
            out.append(d.isoformat())
    return sorted(set(out))


def slip(levels: list[tuple[float, float]], usd: float, best: float, sell: bool) -> float:
    """VWAP slippage in bp beyond the best price for a market order of `usd` notional walking `levels` (best first)."""
    left, cost, qty = usd, 0.0, 0.0
    for px, sz in levels:
        v = px * sz
        if v >= left:
            q = left / px
            cost += left
            qty += q
            left = 0.0
            break
        cost += v
        qty += sz
        left -= v
    if left > 0 or qty == 0:
        return math.nan
    vwap = cost / qty
    return 1e4 * (math.log(best / vwap) if sell else math.log(vwap / best))


def ob200(path: Path, day: str):
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    ready = False
    T = {k: array("q") for k in ("ts", "cts")}
    V = {k: array("d") for k in ("bid", "bid_sz", "ask", "ask_sz")}
    G = {k: array("d") for k in ("bid", "ask", "sb1k", "sb5k", "sb20k", "sa1k", "sa5k", "sa20k")}
    gsec = array("q")
    last = None
    qa = {"messages": 0, "snapshots": 0, "u_gaps": 0, "crossed": 0}
    last_u = None
    d0 = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)
    cur_sec = None

    def emit_grid(sec: int):
        if not bids or not asks:
            return
        bb, ba = max(bids), min(asks)
        bl = sorted(bids.items(), reverse=True)
        al = sorted(asks.items())
        gsec.append(sec)
        G["bid"].append(bb)
        G["ask"].append(ba)
        for s, nm in zip(SIZES, ("1k", "5k", "20k"), strict=True):
            G[f"sb{nm}"].append(slip(bl, s, bb, True))
            G[f"sa{nm}"].append(slip(al, s, ba, False))

    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            if not line.strip():
                continue
            msg = json.loads(line)
            qa["messages"] += 1
            ts = int(msg["ts"])
            sec = ts // 1000
            if cur_sec is not None and sec != cur_sec and ready and d0 <= cur_sec * 1000 < d0 + 86_400_000:
                # state at the end of cur_sec; fill skipped seconds with the same state
                for s_ in range(cur_sec, min(sec, cur_sec + 3600)):
                    if d0 <= s_ * 1000 < d0 + 86_400_000:
                        emit_grid(s_)
            cur_sec = sec
            d = msg["data"]
            if msg["type"] == "snapshot":
                bids.clear()
                asks.clear()
                ready = True
                qa["snapshots"] += 1
            elif not ready:
                continue
            u = d.get("u")
            if msg["type"] == "delta" and last_u is not None and u is not None and u != last_u + 1:
                qa["u_gaps"] += 1
            last_u = u
            for p, s in d.get("b", ()):
                px, sz = float(p), float(s)
                if sz == 0.0:
                    bids.pop(px, None)
                else:
                    bids[px] = sz
            for p, s in d.get("a", ()):
                px, sz = float(p), float(s)
                if sz == 0.0:
                    asks.pop(px, None)
                else:
                    asks[px] = sz
            if not bids or not asks:
                continue
            bb, ba = max(bids), min(asks)
            cur = (bb, bids[bb], ba, asks[ba])
            if cur != last:
                if d0 <= ts < d0 + 86_400_000:
                    T["ts"].append(ts)
                    T["cts"].append(int(msg.get("cts", ts)))
                    V["bid"].append(cur[0]); V["bid_sz"].append(cur[1]); V["ask"].append(cur[2]); V["ask_sz"].append(cur[3])  # noqa: E702
                    if cur[2] <= cur[0]:
                        qa["crossed"] += 1
                last = cur
        if cur_sec is not None and ready and d0 <= cur_sec * 1000 < d0 + 86_400_000:
            emit_grid(cur_sec)
    def npa(a_, dt):
        return np.frombuffer(a_, dtype=dt).copy() if len(a_) else np.array([], dtype=dt)

    tob = pl.DataFrame({"ts": npa(T["ts"], np.int64), "cts": npa(T["cts"], np.int64),
                        **{k: npa(v, np.float64) for k, v in V.items()}})
    grid = pl.DataFrame({"sec": npa(gsec, np.int64), **{k: npa(v, np.float64) for k, v in G.items()}})
    grid = grid.with_columns(*[pl.col(k).cast(pl.Float32) for k in ("sb1k", "sb5k", "sb20k", "sa1k", "sa5k", "sa20k")])
    qa["tob_rows"], qa["grid_rows"] = tob.height, grid.height
    return tob, grid, qa


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--symbols", nargs="+", default=list(SYMS))
    ap.add_argument("--raw", required=True, help="scratch folder OUTSIDE data/ for the raw archives")
    ap.add_argument("--max-mb", type=float, default=1000.0, help="stop if data/research/xg would exceed this")
    a = ap.parse_args()
    raw_dir = Path(a.raw)
    raw_dir.mkdir(parents=True, exist_ok=True)
    qa_log = OUT / "_qa.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    for d in parse_days(a.days):
        for s in a.symbols:
            if "SPY" in s.upper():
                raise SystemExit("SPYUSDT is excluded (user rule)")
            xg_mb = sum(p.stat().st_size for p in (ROOT / "data/research/xg").rglob("*") if p.is_file()) / 1e6
            if xg_mb > a.max_mb:
                print(f"stop: data/research/xg is {xg_mb:.0f} MB > {a.max_mb}", flush=True)
                return 2
            rec = {"sym": s, "date": d}
            t0 = time.time()
            dt_ = OUT / "tob" / s / f"{d}.parquet"
            dg = OUT / "grid" / s / f"{d}.parquet"
            xt_tob = ROOT / "data" / "research" / "xt" / "bybit_hist" / "book" / s / f"{d}.parquet"
            if not ((dt_.exists() or xt_tob.exists()) and dg.exists()):
                rawp = raw_dir / f"{d}_{s}_ob200.data.zip"
                n = download(OB_URL.format(s=s, d=d), rawp)
                rec["ob_bytes"] = n
                if n > 0:
                    try:
                        tob, grid, qa = ob200(rawp, d)
                        outs = [(dg, grid)] + ([] if xt_tob.exists() else [(dt_, tob)])  # XT already holds that day's top of book
                        for p_, df in outs:
                            p_.parent.mkdir(parents=True, exist_ok=True)
                            df.write_parquet(p_, compression="zstd", compression_level=9)
                        rec.update(qa, tob_mb=round(dt_.stat().st_size / 1e6, 2) if dt_.exists() else "xt",
                                   grid_mb=round(dg.stat().st_size / 1e6, 2))
                    finally:
                        rawp.unlink(missing_ok=True)
            dtr = OUT / "trades" / s / f"{d}.parquet"
            if not dtr.exists():
                xt = XT_TRADES / s / f"{d}.parquet"
                if xt.exists():
                    rec["trades"] = "reuse data/research/xt/bybit_hist/trades"
                else:
                    rawt = raw_dir / f"{s}{d}.csv.gz"
                    n = download(TRADES_URL.format(s=s, d=d), rawt)
                    rec["trades_bytes"] = n
                    if n > 0:
                        try:
                            df = trades_compact(rawt)
                            dtr.parent.mkdir(parents=True, exist_ok=True)
                            df.write_parquet(dtr, compression="zstd", compression_level=9)
                            rec["trades_rows"] = df.height
                        finally:
                            rawt.unlink(missing_ok=True)
            rec["secs"] = round(time.time() - t0, 1)
            gc.collect()
            with qa_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
