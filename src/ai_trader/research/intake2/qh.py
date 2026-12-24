"""INTAKE2 / QH: quarter-hour order-imbalance effect in crypto perps (Kim-Hansen arXiv 2607.09426), on the Bybit flow_3s
lake (2026-11-07 .. 2026-12-23; every day is clean holdout). Rule in research/hypotheses_pending/INTAKE2.yaml.

Mark q = each :00 / :15 / :30 / :45 UTC; placebo = q + 7.5 min. OI_w = (taker buy - sell notional) / (buy + sell) over
[q, q + w). Entry at the close of the last 3 s candle of the window (q + w), forward log return to q + w + h.

    python -m ai_trader.research.intake2.qh build    -> data/research/intake2/qh_grid.npz (3 s grid per symbol)
    python -m ai_trader.research.intake2.qh events   -> data/research/intake2/qh_events.parquet
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
LAKE = ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
OUT = ROOT / "data" / "research" / "intake2"
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
FIRST, LAST = "2026-11-07", "2026-12-23"
WS = (30, 60, 120)                 # seconds
HS = (1, 4, 8, 12)                 # hours
STEP = 3


def dates() -> list[str]:
    return sorted(p.name.split("=")[1] for p in LAKE.glob("date=*") if FIRST <= p.name.split("=")[1] <= LAST)


def build() -> None:
    ds = dates()
    t0 = int(pd.Timestamp(ds[0], tz="UTC").timestamp() * 1000)
    n = len(ds) * 28800
    G = {s: {k: np.full(n, np.nan if k == "close" else 0.0, dtype=np.float64 if k == "close" else np.float32) for k in ("close", "buy", "sell")} for s in SYMS}
    cov = {}
    for d in ds:
        files = sorted(f for f in (LAKE / f"date={d}").glob("*.parquet"))          # *.parquet.tmp are excluded
        got = 0
        for f in files:
            try:
                x = (pl.scan_parquet(f).filter(pl.col("symbol").is_in(SYMS))
                     .select("symbol", "event_ts", "close", "buy_notional", "sell_notional").collect())
            except Exception as e:                                                   # noqa: BLE001 - partial file
                print("skip", f.name, repr(e)[:80], flush=True)
                continue
            x = x.unique(["symbol", "event_ts"], keep="first")
            for s in SYMS:
                y = x.filter(pl.col("symbol") == s)
                if not y.height:
                    continue
                i = ((y["event_ts"].dt.epoch("ms").to_numpy() - t0) // 3000).astype(np.int64)
                ok = (i >= 0) & (i < n)
                G[s]["close"][i[ok]] = y["close"].to_numpy()[ok]
                G[s]["buy"][i[ok]] = y["buy_notional"].to_numpy()[ok]
                G[s]["sell"][i[ok]] = y["sell_notional"].to_numpy()[ok]
                got += int(ok.sum())
            del x
            gc.collect()
        cov[d] = got
        print(d, got, flush=True)
    for s in SYMS:
        c = pd.Series(G[s]["close"]).ffill().to_numpy()
        G[s]["close"] = c
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "qh_grid.npz", t0=t0, n=n, **{f"{s}__{k}": v.astype(np.float32 if k != "close" else np.float64)
                                                           for s in SYMS for k, v in G[s].items()})
    pd.Series(cov).to_frame("rows").to_parquet(OUT / "qh_coverage.parquet")


def events() -> None:
    Z = np.load(OUT / "qh_grid.npz")
    t0, n = int(Z["t0"]), int(Z["n"])
    rows = []
    for s in SYMS:
        c, b, se = Z[f"{s}__close"], Z[f"{s}__buy"].astype(np.float64), Z[f"{s}__sell"].astype(np.float64)
        cb, cs = np.r_[0, np.cumsum(b)], np.r_[0, np.cumsum(se)]
        # daily vol for pooling: sd of 5-min log returns over the previous 24 h (known at the mark)
        lc = np.log(c)
        r5 = np.full(n, np.nan)
        r5[100:] = lc[100:] - lc[:-100]
        for kind, off in (("mark", 0), ("placebo", 150)):
            q = np.arange(off, n, 300)                                       # 300 slots = 15 min
            vol_all = np.array([np.nanstd(r5[max(0, i - 28800):i:100]) if i > 2880 else np.nan for i in q])
            for w in WS:
                ws = w // STEP
                e = q + ws                                                   # entry slot (window end)
                ok0 = e < n
                qq, ee = q[ok0], e[ok0]
                bb = cb[ee] - cb[qq]
                ss = cs[ee] - cs[qq]
                tot = bb + ss
                oi = np.where(tot > 0, (bb - ss) / np.where(tot > 0, tot, 1), np.nan)
                pe = c[ee - 1]
                for h in HS:
                    x = ee - 1 + h * 1200
                    ok = x < n
                    fwd = np.full(len(ee), np.nan)
                    fwd[ok] = lc[x[ok]] - np.log(pe[ok])
                    vcache = vol_all[ok0]                                    # trailing 24 h sd of 5-min returns at the mark
                    rows.append(pd.DataFrame({"sym": s, "kind": kind, "w": w, "h": h, "t_ms": t0 + qq * 3000, "oi": oi, "fwd": fwd,
                                              "vol5": vcache, "tot_notional": tot}))
    df = pd.concat(rows, ignore_index=True)
    df["date"] = pd.to_datetime(df["t_ms"], unit="ms").dt.normalize()
    df.to_parquet(OUT / "qh_events.parquet")
    print("events", len(df), flush=True)


if __name__ == "__main__":
    for g in sys.argv[1:] or ["build", "events"]:
        {"build": build, "events": events}[g]()
