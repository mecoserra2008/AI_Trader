"""Binance USD-M refresh helpers (DATAOPS 2026-12-29) on top of ai_trader.research.relx_data.

relx_data owns the bulk archives (data.binance.vision, checksum-verified): `plan`, `klines`, `metrics`, `funding`. Two gaps
remain, handled here:

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bnrefresh funding [--start 2026-12-01]
        Binance publishes funding only as MONTHLY archives, so the current month is missing until the next month starts.
        This pulls it from the public REST endpoint fapi/v1/fundingRate for the perps of data/research/casclong/bn1h
        -> data/research/relx/binance_funding_rest/<BYBIT_SYM>.parquet, same columns as relx binance_funding
        (ts = settlement time on the minute grid, calc_ts = raw fundingTime, interval_h, rate). Kept apart from the
        archive files on purpose: when the monthly archive lands, `relx_data funding` brings the checksummed copy.
        interval_h is inferred from the gap to the previous settlement (the archive's last row for the first one).
        Rate: 1 request / s (the endpoint shares 500 requests / 5 min per IP).
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bnrefresh bn1h
        Rebuilds data/research/casclong/bn1h/<SYM>.parquet with casclong.data.bn_hourly (1m klines -> 1h, 5m metrics OI)
        after a relx klines / metrics refresh. A file is replaced only if every hour already on disk comes out identical
        (frame equality on the old hours); otherwise the new frame goes to bn1h_refresh/<SYM>.parquet and the old file is
        kept. The 4h panels (bn4h) are study outputs and are not touched.

Public endpoints only, no keys. Nothing here writes data/lake.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
RELX = ROOT / "data" / "research" / "relx"
FUND = RELX / "binance_funding"
FREST = RELX / "binance_funding_rest"
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
BN1H_NEW = ROOT / "data" / "research" / "casclong" / "bn1h_refresh"
API = "https://fapi.binance.com/fapi/v1/fundingRate"
MIN = 60_000
H = 3_600_000
SCHEMA = {"ts": pl.Int64, "calc_ts": pl.Int64, "interval_h": pl.Int16, "rate": pl.Float64}


def bn_map() -> dict[str, str]:
    from ai_trader.research.relx_data import load_universe

    return {r["bybit"]: r["binance"] for r in load_universe() if r.get("binance")}


def _get(params: dict) -> list:
    url = API + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    for a in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ai-trader-research/0.1"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            if "400" in str(e):
                return []
            time.sleep(min(60, 5 * 2 ** a) if ("429" in str(e) or "418" in str(e)) else 2 * (a + 1))
    raise RuntimeError(f"failed: {url}")


def funding(start: str = "2026-12-01", log=print) -> dict:
    lo = int(datetime.fromisoformat(start).replace(tzinfo=UTC).timestamp() * 1000)
    now = int(time.time() * 1000)
    m = bn_map()
    FREST.mkdir(parents=True, exist_ok=True)
    res = {"symbols": 0, "rows": 0, "empty": [], "unmapped": []}
    for f in sorted(BN1H.glob("*.parquet")):
        sym = f.stem
        bn = m.get(sym)
        if not bn:
            res["unmapped"].append(sym)
            continue
        rows, s = [], lo
        while s < now:
            r = _get({"symbol": bn, "startTime": s, "endTime": now, "limit": 1000})
            time.sleep(1.0)
            if not r:
                break
            rows += r
            last = max(int(x["fundingTime"]) for x in r)
            if len(r) < 1000:
                break
            s = last + 1
        if not rows:
            res["empty"].append(sym)
            continue
        d = pl.DataFrame({"calc_ts": [int(x["fundingTime"]) for x in rows], "rate": [float(x["fundingRate"]) for x in rows]})
        d = d.with_columns(((pl.col("calc_ts") + MIN // 2) // MIN * MIN).alias("ts")).unique("ts", keep="last").sort("ts")
        prev = None
        if (FUND / f"{sym}.parquet").exists():
            a = pl.read_parquet(FUND / f"{sym}.parquet", columns=["ts"]).filter(pl.col("ts") < lo)
            prev = int(a["ts"].max()) if a.height else None
        gaps = d["ts"].diff()
        if prev is not None:
            gaps = gaps.fill_null(d["ts"][0] - prev)
        d = d.with_columns((gaps / H).round().cast(pl.Int16).alias("interval_h")).select(list(SCHEMA)).cast(SCHEMA)
        tmp = FREST / f"{sym}.parquet.tmp"
        d.write_parquet(tmp, compression="zstd")
        tmp.replace(FREST / f"{sym}.parquet")
        res["symbols"] += 1
        res["rows"] += d.height
    res["mb"] = round(sum(p.stat().st_size for p in FREST.glob("*.parquet")) / 1e6, 2)
    res["as_of"] = datetime.fromtimestamp(now / 1000, UTC).isoformat(timespec="seconds")
    with (FREST / "log.jsonl").open("a", encoding="utf-8") as g:
        g.write(json.dumps(res) + "\n")
    log(json.dumps({k: v for k, v in res.items() if k != "empty"} | {"n_empty": len(res["empty"])}))
    return res


def bn1h(log=print) -> dict:
    from ai_trader.research.casclong.data import bn_hourly

    res = {"replaced": 0, "unchanged": 0, "mismatch": [], "errors": [], "end": {}}
    for f in sorted(BN1H.glob("*.parquet")):
        sym = f.stem
        try:
            old = pl.read_parquet(f)
            new = bn_hourly(sym)
            if new.height == 0:
                res["errors"].append(f"{sym}: empty rebuild")
                continue
            new = new.select(old.columns)
            same_old = new.filter(pl.col("ts") <= old["ts"].max()).equals(old)
            if not same_old:
                BN1H_NEW.mkdir(parents=True, exist_ok=True)
                new.write_parquet(BN1H_NEW / f"{sym}.parquet")
                res["mismatch"].append(sym)
                continue
            if new.height == old.height:
                res["unchanged"] += 1
                continue
            tmp = f.with_suffix(".parquet.tmp")
            new.write_parquet(tmp)
            tmp.replace(f)
            res["replaced"] += 1
            res["end"][sym] = int(new["ts"].max())
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"{sym}: {e!r}"[:200])
    ends = list(res["end"].values())
    res["max_end"] = datetime.fromtimestamp(max(ends) / 1000, UTC).isoformat() if ends else None
    res["end"] = {"n": len(ends)}
    log(json.dumps(res))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bnrefresh")
    ap.add_argument("cmd", choices=["funding", "bn1h"])
    ap.add_argument("--start", default="2026-12-01")
    a = ap.parse_args(argv)
    if a.cmd == "funding":
        funding(a.start)
    else:
        bn1h()
    return 0


if __name__ == "__main__":
    sys.exit(main())
