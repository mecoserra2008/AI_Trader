"""XG study: the Bybit gold complex (research/hypotheses_pending/XG.yaml, H-XG-1..27). Public data only; no orders.

    python scripts/xg_study.py fetch [--only NAME ...]      REST history -> data/research/xg/rest/
    python scripts/xg_study.py stage1                        H-XG-1..11, 17..24 (+25/26 on klines) -> data/research/xg/stage1.json
    python scripts/xg_study.py reopen --start ISO --end ISO  first forward reopen from the live recorder (descriptive)

Run heavy steps through scripts/ops/governor.py. Threads are capped at 2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl  # noqa: E402

from ai_trader.research import xg  # noqa: E402

OUT = ROOT / "data" / "research" / "xg"
REST_DIR = OUT / "rest"


def ms(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


END_MS = ms("2026-11-29T23:59:00Z")
LAUNCH = {"XAUUSDT": ms("2026-03-09T02:14:00Z"), "XAUTUSDT": ms("2025-04-03T11:05:00Z"),
          "PAXGUSDT": ms("2025-04-03T00:00:00Z"), "XAUTPERP": ms("2026-01-20T11:17:00Z"),
          "PAXGPERP": ms("2026-01-21T09:58:00Z")}
JOBS = [
    # (name, symbol, category, kind, start)
    ("XAUUSDT_last", "XAUUSDT", "linear", "last", LAUNCH["XAUUSDT"]),
    ("XAUUSDT_index", "XAUUSDT", "linear", "index", LAUNCH["XAUUSDT"]),
    ("XAUUSDT_mark", "XAUUSDT", "linear", "mark", LAUNCH["XAUUSDT"]),
    ("XAUUSDT_premium", "XAUUSDT", "linear", "premium", LAUNCH["XAUUSDT"]),
    ("XAUTUSDT_last", "XAUTUSDT", "linear", "last", LAUNCH["XAUTUSDT"]),
    ("XAUTUSDT_index", "XAUTUSDT", "linear", "index", LAUNCH["XAUTUSDT"]),
    ("XAUTUSDT_mark", "XAUTUSDT", "linear", "mark", LAUNCH["XAUTUSDT"]),
    ("XAUTUSDT_premium", "XAUTUSDT", "linear", "premium", LAUNCH["XAUTUSDT"]),
    ("PAXGUSDT_last", "PAXGUSDT", "linear", "last", LAUNCH["PAXGUSDT"]),
    ("PAXGUSDT_index", "PAXGUSDT", "linear", "index", LAUNCH["PAXGUSDT"]),
    ("PAXGUSDT_premium", "PAXGUSDT", "linear", "premium", LAUNCH["PAXGUSDT"]),
    ("XAUTPERP_last", "XAUTPERP", "linear", "last", LAUNCH["XAUTPERP"]),
    ("PAXGPERP_last", "PAXGPERP", "linear", "last", LAUNCH["PAXGPERP"]),
    ("SPOT_XAUTUSDT_last", "XAUTUSDT", "spot", "last", ms("2025-04-11T00:00:00Z")),
    ("SPOT_USDCUSDT_last", "USDCUSDT", "spot", "last", LAUNCH["XAUTUSDT"]),
]


def log(msg: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {msg}", flush=True)


def cmd_fetch(a) -> int:
    REST_DIR.mkdir(parents=True, exist_ok=True)
    rest = xg.Rest(min_gap=0.11)
    only = set(a.only or [])
    # 1. klines
    for name, sym, cat, kind, start in JOBS:
        if only and name not in only and "klines" not in only:
            continue
        p = REST_DIR / f"{name}.parquet"
        if p.exists() and not a.force:
            log(f"skip {name} (exists)")
            continue
        t0 = time.time()
        df = xg.klines(rest, sym, kind, start, END_MS, category=cat, workers=2)
        if kind != "last":
            df = df.select("ts", "o", "h", "l", "c")
        df.write_parquet(p, compression="zstd", compression_level=9)
        log(f"{name}: {df.height} rows {df['ts'].min() if df.height else None}..{df['ts'].max() if df.height else None} "
            f"{p.stat().st_size / 1e6:.1f} MB {time.time() - t0:.0f}s calls={rest.calls}")
    # 2. funding + OI
    if not only or "funding" in only:
        for sym, start in LAUNCH.items():
            f = xg.funding(rest, sym, start - 86_400_000, END_MS)
            f.write_parquet(REST_DIR / f"{sym}_funding.parquet")
            oi = xg.open_interest(rest, sym, start, END_MS)
            oi.write_parquet(REST_DIR / f"{sym}_oi.parquet")
            log(f"{sym}: funding {f.height} prints, OI {oi.height} hours")
    # 3. dated futures
    if not only or "dated" in only:
        meta = []
        for st in ("Trading", "Closed"):
            r = rest.get("/v5/market/instruments-info", category="linear", baseCoin="XAUT", status=st, limit=1000)
            for x in r.get("list", []):
                if "-" in x["symbol"]:
                    meta.append({"symbol": x["symbol"], "status": st, "launch": int(x["launchTime"]),
                                 "delivery": int(x["deliveryTime"]), "deliveryFeeRate": x.get("deliveryFeeRate", ""),
                                 "tick": float(x["priceFilter"]["tickSize"])})
        dd = REST_DIR / "dated"
        dd.mkdir(exist_ok=True)
        for m in sorted(meta, key=lambda z: z["delivery"]):
            p = dd / f"{m['symbol']}.parquet"
            if not p.exists() or a.force:
                end = min(m["delivery"], END_MS)
                df = xg.klines(rest, m["symbol"], "last", m["launch"], end, workers=2)
                df.write_parquet(p, compression="zstd", compression_level=9)
            else:
                df = pl.read_parquet(p)
            dp = xg.delivery_price(rest, m["symbol"]) if m["status"] == "Closed" else None
            m["delivery_price"] = dp[1] if dp else None
            m["delivery_price_ts"] = dp[0] if dp else None
            m["kline_rows"] = df.height
            log(f"{m['symbol']}: {df.height} 1m rows, delivery price {m['delivery_price']}")
        (REST_DIR / "dated_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"done, calls={rest.calls}")
    return 0


def cmd_topup(a) -> int:
    """Append minutes after each kline file's last row up to --until (forward observations), and refresh funding."""
    rest = xg.Rest(min_gap=0.11)
    until = ms(a.until) if a.until else int(time.time() * 1000) - 120_000
    for name, sym, cat, kind, _start in JOBS:
        p = REST_DIR / f"{name}.parquet"
        if not p.exists():
            continue
        old = pl.read_parquet(p)
        t0 = int(old["ts"].max()) + 60_000 if old.height else _start
        if t0 > until:
            continue
        new = xg.klines(rest, sym, kind, t0, until, category=cat, workers=2)
        new = new.select(old.columns)
        pl.concat([old, new]).unique("ts").sort("ts").write_parquet(p, compression="zstd", compression_level=9)
        log(f"{name}: +{new.height} rows to {xg.utc(int(new['ts'].max())) if new.height else '-'}")
    for sym, start in LAUNCH.items():
        f = xg.funding(rest, sym, start - 86_400_000, until)
        f.write_parquet(REST_DIR / f"{sym}_funding.parquet")
    log(f"topup done, calls={rest.calls}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tu = sub.add_parser("topup")
    tu.add_argument("--until")
    f = sub.add_parser("fetch")
    f.add_argument("--only", nargs="*")
    f.add_argument("--force", action="store_true")
    sub.add_parser("stage1")
    r = sub.add_parser("reopen")
    r.add_argument("--start")
    r.add_argument("--end")
    a = ap.parse_args()
    if a.cmd == "fetch":
        return cmd_fetch(a)
    if a.cmd == "topup":
        return cmd_topup(a)
    if a.cmd == "stage1":
        sys.path.insert(0, str(ROOT / "scripts"))
        from xg_stage1 import run  # noqa: PLC0415
        return run(OUT)
    if a.cmd == "reopen":
        from xg_stage1 import reopen  # noqa: PLC0415
        return reopen(OUT, a.start, a.end)
    return 1


if __name__ == "__main__":
    sys.exit(main())
