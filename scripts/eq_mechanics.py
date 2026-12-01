"""EQ: descriptive mechanics of the stock / ETF perps (no hypothesis; nothing here is a verdict).

    .venv/Scripts/python.exe scripts/eq_mechanics.py funding     # public funding history (last 200 prints) per tradeable / marginal perp
    .venv/Scripts/python.exe scripts/eq_mechanics.py weekend     # 15 m perp vs index over the 11-28/29 weekend, all tradeable / marginal perps
    .venv/Scripts/python.exe scripts/eq_mechanics.py report      # open-minute jumps, funding carry, weekend index -> data/research/eq/mechanics_*.csv

Open jump: from the 1 m klines (eq_klines.py session), per symbol-day, the perp's last-price return over the US open minute
1e4 ln(c[09:30 ET bar] / c[09:29 ET bar]), the index's over the same minute, and the largest |1 m return| in the first five
minutes vs the median |1 m return| from 10:30 to 15:30 ET. This is what a resting stop can be jumped by at the open.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EQ = ROOT / "data" / "research" / "eq"
NY = ZoneInfo("America/New_York")


def get(path: str, **p) -> list:
    url = "https://api.bybit.com" + path + "?" + "&".join(f"{k}={v}" for k, v in p.items())
    for a in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eq-research"}), timeout=20) as r:
                d = json.loads(r.read().decode())
            if d.get("retCode") == 0:
                return d["result"].get("list") or []
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1 + a)
    return []


def names() -> list[str]:
    liq = pd.read_csv(EQ / "liquidity.csv")
    return liq.loc[liq["bucket"].isin(["tradeable", "marginal"]), "symbol"].tolist()


def funding() -> None:
    rows = []
    for s in names():
        for x in get("/v5/market/funding/history", category="linear", symbol=s, limit=200):
            rows.append({"symbol": s, "t": int(x["fundingRateTimestamp"]), "rate": float(x["fundingRate"])})
        time.sleep(0.1)
    pd.DataFrame(rows).to_csv(EQ / "funding_history.csv", index=False, lineterminator="\n")
    print(f"funding rows {len(rows)}")


def weekend() -> None:
    a = int(datetime(2026, 11, 27, 18, 0, tzinfo=UTC).timestamp() * 1000)
    b = int(datetime(2026, 11, 30, 15, 0, tzinfo=UTC).timestamp() * 1000)
    out = []
    for s in names():
        ix = get("/v5/market/index-price-kline", category="linear", symbol=s, interval=15, start=a, end=b, limit=1000)
        k = get("/v5/market/kline", category="linear", symbol=s, interval=15, start=a, end=b, limit=1000)
        if not ix or not k:
            continue
        ix = pd.DataFrame(ix, columns=["t", "o", "h", "l", "c"]).astype(float)
        k = pd.DataFrame(k, columns=["t", "o", "h", "l", "pc", "v", "to"]).astype(float)
        j = ix[["t", "c"]].merge(k[["t", "pc", "to"]], on="t").sort_values("t")
        j["symbol"] = s
        out.append(j)
        time.sleep(0.1)
    pd.concat(out).to_parquet(EQ / "weekend_1128_15m.parquet", index=False)
    print("weekend done")


def report() -> None:
    # open jumps
    rows = []
    for f in sorted((EQ / "klines" / "1m").glob("*/*.parquet")):
        day = f.parent.name
        k = pd.read_parquet(f)
        if len(k) < 100 or "ic" not in k:
            continue
        k["et"] = pd.to_datetime(k["t"], unit="ms", utc=True).dt.tz_convert(NY)
        k = k.set_index(k["et"].dt.strftime("%H:%M"))
        if "09:29" not in k.index or "09:30" not in k.index:
            continue
        c29, c30 = k.loc["09:29", "c"], k.loc["09:30", "c"]
        i29, i30 = k.loc["09:29", "ic"], k.loc["09:30", "ic"]
        first = k.loc[[x for x in ("09:30", "09:31", "09:32", "09:33", "09:34") if x in k.index]]
        r1 = 1e4 * np.log(k["c"]).diff()
        mid = r1[(k.index >= "10:30") & (k.index < "15:30")].abs().median()
        rows.append({"symbol": f.stem, "day": day, "open_ret_bp": 1e4 * np.log(c30 / c29), "open_idx_ret_bp": 1e4 * np.log(i30 / i29),
                     "prem_0929_bp": 1e4 * np.log(c29 / i29), "prem_0930_bp": 1e4 * np.log(c30 / i30),
                     "max_abs_1m_first5_bp": float(r1.loc[first.index].abs().max()), "median_abs_1m_midday_bp": float(mid)})
    oj = pd.DataFrame(rows)
    oj.to_csv(EQ / "mechanics_open_jumps.csv", index=False, lineterminator="\n")
    g = oj.groupby("symbol").agg(days=("day", "nunique"), open_abs_med=("open_ret_bp", lambda x: x.abs().median()),
                                 open_abs_max=("open_ret_bp", lambda x: x.abs().max()),
                                 first5_max_med=("max_abs_1m_first5_bp", "median"), midday_1m_med=("median_abs_1m_midday_bp", "median"),
                                 prem_0929_med=("prem_0929_bp", "median"), prem_0929_absmax=("prem_0929_bp", lambda x: x.abs().max()))
    g.round(2).to_csv(EQ / "mechanics_open_jumps_by_symbol.csv", lineterminator="\n")
    print(g.round(1).sort_values("days", ascending=False).head(40).to_string())
    print("pooled |open-minute return| p50/p90/p99:", np.nanpercentile(oj["open_ret_bp"].abs(), [50, 90, 99]).round(1),
          "first-5 max p50/p90:", np.nanpercentile(oj["max_abs_1m_first5_bp"], [50, 90]).round(1),
          "|prem at 09:29| p50/p90:", np.nanpercentile(oj["prem_0929_bp"].abs(), [50, 90]).round(1))
    # funding carry
    f = EQ / "funding_history.csv"
    if f.exists():
        fh = pd.read_csv(f)
        fh["ts"] = pd.to_datetime(fh["t"], unit="ms", utc=True)
        fh = fh[fh["ts"] >= "2026-11-01"]
        fg = fh.groupby("symbol")["rate"].agg(n="size", mean_bp=lambda x: 1e4 * x.mean(), sd_bp=lambda x: 1e4 * x.std(),
                                              min_bp=lambda x: 1e4 * x.min(), max_bp=lambda x: 1e4 * x.max(),
                                              share_pos=lambda x: (x > 0).mean())
        fg["ann_pct_long_pays"] = fg["mean_bp"] * 3 * 365 / 100
        fg.round(3).to_csv(EQ / "mechanics_funding.csv", lineterminator="\n")
        print(fg.round(2).sort_values("mean_bp").to_string())
    w = EQ / "weekend_1128_15m.parquet"
    if w.exists():
        j = pd.read_parquet(w)
        j["ts"] = pd.to_datetime(j["t"], unit="ms", utc=True)
        wk = j[(j["ts"] >= "2026-11-28 01:00") & (j["ts"] < "2026-11-30 01:00")]
        out = []
        for s, x in wk.groupby("symbol"):
            x = x.sort_values("t")
            pr = 1e4 * np.log(x["pc"] / x["c"])
            out.append({"symbol": s, "bars": len(x), "idx_bars_changed_share": float((np.log(x["c"]).diff().abs() > 0).mean()),
                        "idx_range_bp": float(1e4 * np.log(x["c"].max() / x["c"].min())),
                        "perp_range_bp": float(1e4 * np.log(x["pc"].max() / x["pc"].min())),
                        "prem_med_bp": float(pr.median()), "prem_absmax_bp": float(pr.abs().max()),
                        "prem_last_bp": float(pr.iloc[-1]), "weekend_turnover_usd": float(x["to"].sum())})
        wdf = pd.DataFrame(out)
        wdf.round(2).to_csv(EQ / "mechanics_weekend_index.csv", index=False, lineterminator="\n")
        print(wdf.round(1).sort_values("weekend_turnover_usd", ascending=False).to_string())


if __name__ == "__main__":
    {"funding": funding, "weekend": weekend, "report": report}[sys.argv[1]]()
