"""EQ: minute grid of the Bybit stock / ETF perp order book from the public quote-saver ob200 archive (no keys).

    .venv/Scripts/python.exe scripts/eq_archive_book.py --days 2026-11-25 2026-11-30 --symbols NVDAUSDT MUUSDT ...
        --raw <scratch folder outside data/>

Per symbol-day: download https://quote-saver.bycsi.com/orderbook/linear/<S>/<D>_<S>_ob200.data.zip to --raw, rebuild the
200-level book from snapshot + deltas, and at the end of every UTC minute record: bid, ask, spread_bp = 1e4 ln(ask / bid),
VWAP slippage of a market order of $1k / $5k / $20k vs the mid (bp of ln(vwap / mid); buy = sa*, sell = sb*, NaN if the
book does not hold it) and the USD resting within 10 / 25 / 50 bp of the mid on each side. The raw zip is deleted after.
Output: data/research/eq/archive_book/<D>/<S>.parquet (1440 rows). SPY symbols are refused.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from xt_study import OB_URL, download  # noqa: E402

OUT = ROOT / "data" / "research" / "eq" / "archive_book"
SIZES = ((1e3, "1k"), (5e3, "5k"), (2e4, "20k"))


def walk(levels, usd: float, mid: float) -> float:
    left, cost, qty = usd, 0.0, 0.0
    for p, s in levels:
        take = min(left, p * s)
        cost += take
        qty += take / p
        left -= take
        if left <= 1e-9:
            break
    if left > 1e-9 or qty <= 0:
        return math.nan
    return 1e4 * math.log((cost / qty) / mid)


def row_of(minute_ms: int, bids: dict, asks: dict) -> dict:
    bl = sorted(bids.items(), reverse=True)
    al = sorted(asks.items())
    bb, ba = bl[0][0], al[0][0]
    mid = 0.5 * (bb + ba)
    r = {"t": minute_ms, "bid": bb, "ask": ba, "spread_bp": 1e4 * math.log(ba / bb), "n_bid": len(bl), "n_ask": len(al)}
    for usd, tag in SIZES:
        r[f"sa{tag}"] = walk(al, usd, mid)
        r[f"sb{tag}"] = -walk(bl, usd, mid)
    for bp in (10, 25, 50):
        lo, hi = mid * math.exp(-bp / 1e4), mid * math.exp(bp / 1e4)
        r[f"db{bp}"] = sum(p * s for p, s in bl if p >= lo)
        r[f"da{bp}"] = sum(p * s for p, s in al if p <= hi)
    return r


def process(path: Path, day: str) -> tuple[pd.DataFrame, dict]:
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    ready = False
    d0 = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)
    rows, qa = [], {"messages": 0, "snapshots": 0, "u_gaps": 0}
    cur_min, last_u = None, None
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            if not line.strip():
                continue
            msg = json.loads(line)
            qa["messages"] += 1
            ts = int(msg["ts"])
            m = ts // 60000
            if cur_min is not None and m != cur_min and ready and bids and asks:
                for mm in range(cur_min, min(m, cur_min + 1440)):  # state at the end of each minute (carry forward)
                    if d0 <= mm * 60000 < d0 + 86_400_000:
                        rows.append(row_of(mm * 60000, bids, asks))
            cur_min = m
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
        if cur_min is not None and ready and bids and asks and d0 <= cur_min * 60000 < d0 + 86_400_000:
            rows.append(row_of(cur_min * 60000, bids, asks))
    df = pd.DataFrame(rows).drop_duplicates("t", keep="last") if rows else pd.DataFrame()
    return df, qa


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--max-mb", type=float, default=120.0, help="stop if data/research/eq would exceed this")
    a = ap.parse_args()
    raw_dir = Path(a.raw)
    raw_dir.mkdir(parents=True, exist_ok=True)
    qa_log = OUT / "_qa.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    for d in a.days:
        for s in a.symbols:
            if "SPY" in s.upper():
                raise SystemExit("SPYUSDT is excluded (user rule)")
            dest = OUT / d / f"{s}.parquet"
            if dest.exists():
                continue
            eq_mb = sum(p.stat().st_size for p in (ROOT / "data/research/eq").rglob("*") if p.is_file()) / 1e6
            if eq_mb > a.max_mb:
                print(f"stop: data/research/eq is {eq_mb:.0f} MB > {a.max_mb}", flush=True)
                return 2
            t0 = time.time()
            rawp = raw_dir / f"{d}_{s}_ob200.data.zip"
            n = download(OB_URL.format(s=s, d=d), rawp)
            rec = {"sym": s, "date": d, "ob_bytes": n}
            if n > 0:
                try:
                    df, qa = process(rawp, d)
                    rec.update(qa)
                    rec["rows"] = len(df)
                    if len(df):
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest.with_suffix(".parquet.part")
                        for c in df.columns:
                            if c not in ("t", "n_bid", "n_ask"):
                                df[c] = df[c].astype("float32")
                        df.to_parquet(tmp, index=False, compression="zstd")
                        tmp.replace(dest)  # atomic
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {e}"
            rawp.unlink(missing_ok=True)
            rec["secs"] = round(time.time() - t0, 1)
            with qa_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
