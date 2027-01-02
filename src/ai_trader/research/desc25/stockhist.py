"""D-STOCKHIST (DESC25, registered db640d4): what a 2010-26 daily stock / ETF trend test needs that is not on disk (data gap 2).

Per symbol of data/research/eq/universe.csv (Bybit stock and ETF perps): the Bybit launch; the first bar on disk per source
(klines/1h, klines/1m, yahoo/1d, yahoo/1m, big360/prices/*.json, big360/raw/*__prices.json) and overall; the source's
history start if already recorded on disk (BiG360 first_date / daily_from in a prices.json or instrument.json; else
unknown); the daily rows a 2010-01-01 .. 2026-12-31 test needs before the first bar on disk (weekdays from max(2010-01-01,
source start) to the day before that bar; weekdays approximate every region's sessions, holidays ignored: an overstatement
of about 4 %); the download size at the on-disk bytes per daily row (yahoo/1d parquet and BiG360 JSON). Read only; no
network call.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc25.stockhist
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

EQ = C.ROOT / "data" / "research" / "eq"
D0, D1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2026-12-31")
TS_COLS = ("ts", "t", "time", "open_time", "start", "timestamp", "date", "datetime", "Date", "Datetime", "start_ms", "ts_ms")


def _first_last_parquet(p: Path) -> tuple[pd.Timestamp | None, pd.Timestamp | None, int]:
    df = pd.read_parquet(p)
    n = len(df)
    if n == 0:
        return None, None, 0
    if isinstance(df.index, pd.DatetimeIndex):
        s = pd.Series(df.index)
    else:
        col = next((c for c in TS_COLS if c in df.columns), None)
        if col is None:
            col = next((c for c in df.columns if np.issubdtype(df[c].dtype, np.datetime64)), None)
        if col is None:
            return None, None, n
        s = df[col]
    if np.issubdtype(s.dtype, np.number):
        v = s.astype("float64")
        unit = "ms" if v.max() > 1e11 else "s"
        s = pd.to_datetime(v, unit=unit, utc=True)
    else:
        s = pd.to_datetime(s, utc=True)
    s = s.dt.tz_convert(None)
    return s.min(), s.max(), n


def _json_bars(p: Path) -> tuple[pd.Timestamp | None, int, str | None, int]:
    o = json.loads(p.read_text(encoding="utf-8"))
    bars = o.get("bars") or []
    first = pd.Timestamp(min(b["t"] for b in bars)) if bars else None
    src = o.get("first_date") or o.get("daily_from")
    return first, len(bars), src, p.stat().st_size


def weekdays(a: pd.Timestamp, b: pd.Timestamp) -> int:
    if a is None or b is None or pd.isna(a) or pd.isna(b) or b < a:
        return 0
    return int(np.busday_count(a.date(), (b + pd.Timedelta(days=1)).date()))


def run() -> dict:
    uni = pd.read_csv(EQ / "universe.csv")
    bmap = pd.read_csv(EQ / "big360_map.csv")[["symbol", "big_ticker", "security_id"]]
    uni = uni.merge(bmap, on="symbol", how="left")
    rows = []
    y_bytes = y_rows = j_bytes = j_rows = 0
    inst_first = {}
    for p in (EQ / "big360" / "raw").glob("*__instrument.json"):
        o = json.loads(p.read_text(encoding="utf-8"))
        inst_first[p.name.split("__")[0]] = o.get("first_date") or o.get("daily_from")
    for _, u in uni.iterrows():
        s = u["symbol"]
        r = {"symbol": s, "type": u["symbolType"], "region": u["region"], "underlying": u["underlying"],
             "bybit_launch": pd.to_datetime(u["launch_ms"], unit="ms").strftime("%Y-%m-%d") if pd.notna(u["launch_ms"]) else None}
        firsts = {}
        for lab, p in (("klines_1h", EQ / "klines" / "1h" / f"{s}.parquet"), ("klines_1m", EQ / "klines" / "1m" / f"{s}.parquet"),
                       ("yahoo_1d", EQ / "yahoo" / "1d" / f"{s}.parquet"), ("yahoo_1m", EQ / "yahoo" / "1m" / f"{s}.parquet")):
            if p.is_file():
                f, _l, n = _first_last_parquet(p)
                firsts[lab] = f
                r[f"first_{lab}"] = f.strftime("%Y-%m-%d") if f is not None else None
                if lab == "yahoo_1d":
                    y_bytes += p.stat().st_size
                    y_rows += n
                    r["rows_yahoo_1d"] = n
        src = None
        for lab, p in (("big360_prices", EQ / "big360" / "prices" / f"{s}.json"), ("big360_raw", EQ / "big360" / "raw" / f"{s}__prices.json")):
            if p.is_file():
                f, n, sfirst, nb = _json_bars(p)
                firsts[lab] = f
                r[f"first_{lab}"] = f.strftime("%Y-%m-%d") if f is not None else None
                src = src or sfirst
                if lab == "big360_raw" and n:
                    j_bytes += nb
                    j_rows += n
        src = src or inst_first.get(s)
        r["source_first"] = src
        r["source_first_from"] = ("big360 prices.json" if src and s not in inst_first else "big360 instrument.json" if src else None)
        fs = [f for f in firsts.values() if f is not None]
        first_disk = min(fs) if fs else None
        r["first_on_disk"] = first_disk.strftime("%Y-%m-%d") if first_disk is not None else None
        r["first_on_disk_source"] = min(((f, k) for k, f in firsts.items() if f is not None), default=(None, None))[1]
        start_need = max(D0, pd.Timestamp(src)) if src else D0
        end_gap = (first_disk - pd.Timedelta(days=1)) if first_disk is not None else D1
        r["need_start"] = start_need.strftime("%Y-%m-%d")
        r["rows_needed"] = weekdays(start_need, min(end_gap, D1))
        r["rows_needed_known_start"] = bool(src)
        r["rows_full_2010_26"] = weekdays(start_need, D1)
        r["source_years"] = round((pd.Timestamp("2026-11-27") - pd.Timestamp(src)).days / 365.25, 1) if src else None
        rows.append(r)
    df = pd.DataFrame(rows)
    bpr_y = y_bytes / max(y_rows, 1)
    bpr_j = j_bytes / max(j_rows, 1)
    df["mb_parquet"] = df["rows_needed"] * bpr_y / 1e6
    df["mb_json"] = df["rows_needed"] * bpr_j / 1e6
    tot = {"symbols": int(len(df)), "by_type_region": df.groupby(["type", "region"]).size().to_dict(),
           "rows_needed_total": int(df["rows_needed"].sum()), "rows_full_2010_26_total": int(df["rows_full_2010_26"].sum()),
           "source_first_known": int(df["source_first"].notna().sum()),
           "source_first_before_2010": int((pd.to_datetime(df["source_first"]) < D0).sum()),
           "bytes_per_row_yahoo_1d_parquet": bpr_y, "yahoo_1d_rows_on_disk": y_rows,
           "bytes_per_row_big360_json": bpr_j, "big360_json_rows_on_disk": j_rows,
           "mb_parquet_total": float(df["mb_parquet"].sum()), "mb_json_total": float(df["mb_json"].sum()),
           "first_on_disk_min": df["first_on_disk"].min(), "first_on_disk_median": df["first_on_disk"].dropna().sort_values().iloc[len(df["first_on_disk"].dropna()) // 2],
           "first_on_disk_max": df["first_on_disk"].max(), "no_bar_on_disk": int(df["first_on_disk"].isna().sum()),
           "first_on_disk_before_2026": int((pd.to_datetime(df["first_on_disk"]) < pd.Timestamp("2026-01-01")).sum()),
           "first_source_counts": df["first_on_disk_source"].value_counts().to_dict()}
    grp = df.groupby(["type", "region"]).agg(n=("symbol", "size"), rows_needed=("rows_needed", "sum"),
                                              known_start=("rows_needed_known_start", "sum"), mb_parquet=("mb_parquet", "sum"),
                                              mb_json=("mb_json", "sum")).reset_index()
    tot["by_group"] = grp.to_dict(orient="records")
    known = df[df["rows_needed_known_start"]]
    tot["known_start_rows_needed"] = int(known["rows_needed"].sum())
    tot["known_start_median_source_years"] = float(known["source_years"].median()) if len(known) else None
    tot["known_start_share_before_2010"] = float((pd.to_datetime(known["source_first"]) < D0).mean()) if len(known) else None
    C.save_csv("stockhist.csv", df)
    C.save("stockhist.json", tot)
    C.log("[stockhist]", {k: tot[k] for k in ("symbols", "rows_needed_total", "mb_parquet_total", "mb_json_total", "source_first_known",
                                              "first_on_disk_min", "first_on_disk_max", "no_bar_on_disk")})
    return tot


if __name__ == "__main__":
    run()
