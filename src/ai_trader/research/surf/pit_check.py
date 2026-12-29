"""Step 0 of SURF: is the daily 08:00 UTC deribit_svi summary point in time?

Checks (one process per currency, because the BTF harness reads OPT_CCY at import):
  A. raw-file scan: every BTF raw option-trade sample (data/{ccy}_options/raw_trades/YYYY/YYYY-MM-DD.csv.gz) has
     max(timestamp) < 08:00 UTC of its day and window_start_ms <= min(timestamp);
  B. import fidelity: the lake rows (vintage btf_svi_v2) equal the BTF surface_daily_svi_v2.csv values for every day;
  C. refit reproduction: a stratified random sample of days refitted from the raw files with the harness
     (fit_day(.., 'svi_v2') + summarize) equals the lake;
  D. independent rebuild: on days inside the Deribit tick window (data/research/deribit_ticks, 2024-11-21+), the trade
     sample rebuilt from the tick prints with the fetch rule (newest <= 3000 prints strictly before 08:00, window 4 h,
     widened to 8 h / 16 h while < 300) and refitted equals the lake; and a deliberate leak (a 09:00 fit from prints up to
     09:00) moves the values by much more than the reproduction error, so the check has power.
Everything is read only. Output: one JSON per currency in the given directory.

    OPT_CCY=BTC python -m ai_trader.research.surf.pit_check --out scratchpad/surf/pit
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.storage.deribit_svi import BTF, SERIES, surface_row

H = 3_600_000
ROOT = Path(__file__).resolve().parents[4]
TICKS = ROOT / "data" / "research" / "deribit_ticks"
TOL = 1e-6          # identical to 6 decimals (vol units: 1e-4 vol pt)


def lake_pivot(ccy: str) -> pd.DataFrame:
    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("alt_series", datetime(2026, 12, 29, 12, tzinfo=UTC), filters={"source": "deribit_svi", "entity": ccy})
    df = d.select("series_id", "event_ts", "value", "known_ts").to_pandas()
    df["date"] = df["event_ts"].dt.strftime("%Y-%m-%d")
    lag = (df["known_ts"] - df["event_ts"]).dt.total_seconds()
    piv = df.pivot_table(index="date", columns="series_id", values="value", aggfunc="first")
    piv.attrs["lag_s"] = sorted({float(x) for x in lag.round(3)})
    piv.attrs["hours"] = sorted({int(x) for x in df["event_ts"].dt.hour})
    return piv


def cmp_row(a: dict, lake_row: pd.Series) -> float:
    diffs = [abs(float(a[s]) - float(lake_row[f"iv_{s}"])) for s in SERIES
             if s in a and a[s] is not None and f"iv_{s}" in lake_row and np.isfinite(lake_row[f"iv_{s}"]) and np.isfinite(float(a[s]))]
    return max(diffs) if diffs else float("nan")


def raw_files(ccy: str) -> list[str]:
    return sorted(glob.glob(str(BTF / "data" / f"{ccy.lower()}_options" / "raw_trades" / "*" / "*.csv.gz")))


def day_T(d: str) -> int:
    return int(pd.Timestamp(d, tz="UTC").value // 1_000_000) + 8 * H


def scan_raw(files: list[str]) -> dict:
    n, bad_ts, bad_win, empty, gap = 0, [], [], 0, []
    for f in files:
        d = os.path.basename(f)[:10]
        T = day_T(d)
        tr = pd.read_csv(f, usecols=["timestamp", "window_start_ms"])
        n += 1
        if tr.empty:
            empty += 1
            continue
        mx = int(tr["timestamp"].max())
        gap.append((T - mx) / 1000.0)
        if mx >= T:
            bad_ts.append(d)
        if int(tr["window_start_ms"].iloc[0]) > int(tr["timestamp"].min()):
            bad_win.append(d)
    g = np.array(gap)
    return {"files": n, "empty": empty, "files_with_print_at_or_after_0800": bad_ts,
            "n_window_start_after_first_print": len(bad_win), "window_start_after_first_print_first20": bad_win[:20],
            "seconds_from_last_print_to_0800": {"min": float(g.min()), "median": float(np.median(g)), "p99": float(np.quantile(g, 0.99))}}


def import_fidelity(ccy: str, lake: pd.DataFrame) -> dict:
    sd = pd.read_csv(BTF / "data" / f"{ccy.lower()}_options" / "surface_daily_svi_v2.csv")
    if "has_surface" in sd:
        sd = sd[sd["has_surface"] == 1]
    sd = sd.set_index("date")
    common = sorted(set(sd.index) & set(lake.index))
    worst, nbad = 0.0, 0
    for d in common:
        m = cmp_row(sd.loc[d].to_dict(), lake.loc[d])
        if np.isfinite(m):
            worst = max(worst, m)
            nbad += int(m > TOL)
    return {"btf_days": int(len(sd)), "lake_days": int(len(lake)), "common_days": len(common), "max_abs_diff": worst, "days_over_tol": nbad,
            "btf_last_day": str(sd.index.max()), "lake_days_after_btf": int(sum(1 for d in lake.index if d > sd.index.max())),
            "lake_days_not_in_btf_before_its_end": int(sum(1 for d in lake.index if d <= sd.index.max() and d not in sd.index))}


def refit_sample(ccy: str, files: list[str], lake: pd.DataFrame, per_year: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    by_year: dict[str, list[str]] = {}
    for f in files:
        by_year.setdefault(os.path.basename(f)[:4], []).append(f)
    out = []
    for _, fs in sorted(by_year.items()):
        for f in rng.choice(fs, size=min(per_year, len(fs)), replace=False):
            d = os.path.basename(str(f))[:10]
            if d not in lake.index:
                out.append({"date": d, "status": "not in lake"})
                continue
            tr = pd.read_csv(f)
            s = surface_row(ccy, day_T(d), tr)
            out.append({"date": d, "n_trades": int(len(tr)), "max_abs_diff": None if s is None else cmp_row(s, lake.loc[d])})
    diffs = [r["max_abs_diff"] for r in out if r.get("max_abs_diff") is not None]
    return {"n_days": len(out), "max_abs_diff": float(max(diffs)) if diffs else None, "days_over_tol": int(sum(x > TOL for x in diffs)), "days": out}


def tick_sample(ccy: str, d: date, T: int) -> pd.DataFrame:
    """The fetch_day rule applied to the stored tick prints: newest <= 3000 prints with ts < T in [T-4h, T),
    widened to T-8h / T-16h while fewer than 300."""
    import polars as pl

    fs = [TICKS / ccy.lower() / f"{x.isoformat()}.parquet" for x in (d - timedelta(days=1), d)]
    fs = [f for f in fs if f.exists()]
    if not fs:
        return pd.DataFrame()
    t = pl.concat([pl.read_parquet(f) for f in fs]).filter(pl.col("ts") < T).sort(["ts", "trade_id"], descending=True).to_pandas()
    ts = t["ts"].to_numpy()
    have: dict = {}

    def page_back(start: int, end: int) -> None:
        # deribit_svi._page_back on the stored prints: pages of 1000 newest first in [start, cursor], dedup by trade_id,
        # stop once >= 3000 unique (so up to ~3999), cursor = oldest ts of the page (inclusive) while new rows arrive
        cursor = end
        while len(have) < 3000:
            sel = np.flatnonzero((ts >= start) & (ts <= cursor))[:1000]
            if len(sel) == 0:
                return
            new = 0
            for i in sel:
                k = t["trade_id"].iat[i]
                if k not in have:
                    have[k] = i
                    new += 1
            oldest = int(ts[sel[-1]])
            if len(sel) < 1000:
                return
            cursor = oldest if new > 0 and oldest < cursor else oldest - 1

    w_used = None
    for w0 in (T - 4 * H, T - 8 * H, T - 16 * H):
        end = T - 1 if not have else int(min(ts[i] for i in have.values()))
        page_back(w0, end)
        w_used = w0
        if len(have) >= 300:
            break
    df = t.iloc[sorted(have.values())]
    oldest = int(df["ts"].min()) if len(df) else w_used
    df = pd.DataFrame({"timestamp": df["ts"].astype("int64"), "trade_id": df["trade_id"], "instrument_name": df["instrument"],
                       "price": df["price"], "mark_price": df["mark"], "iv": df["iv"], "index_price": df["index"],
                       "direction": np.where(df["side"] > 0, "buy", "sell"), "amount": df["amount"]})
    df = df.sort_values(["timestamp", "trade_id"]).reset_index(drop=True)
    df["window_start_ms"] = max(w_used, oldest) if len(df) else w_used
    return df


def tick_rebuild(ccy: str, lake: pd.DataFrame, n_days: int, seed: int) -> dict:
    days = sorted(p.stem for p in (TICKS / ccy.lower()).glob("*.parquet"))
    days = [x for x in days[1:] if x in lake.index]          # need d-1 for widened windows
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(days, size=min(n_days, len(days)), replace=False))
    out = []
    for ds in pick:
        d = date.fromisoformat(str(ds))
        T = int(datetime(d.year, d.month, d.day, 8, tzinfo=UTC).timestamp() * 1000)
        tr = tick_sample(ccy, d, T)
        s = surface_row(ccy, T, tr) if len(tr) else None
        rec = {"date": str(ds), "n_trades": int(len(tr)), "max_abs_diff": None if s is None else cmp_row(s, lake.loc[ds])}
        tr9 = tick_sample(ccy, d, T + H)          # deliberate leak: the 09:00 fit
        s9 = surface_row(ccy, T + H, tr9) if len(tr9) else None
        rec["leak_09_max_abs_diff"] = None if s9 is None else cmp_row(s9, lake.loc[ds])
        if s is not None:
            rec["atm_7_rebuilt"], rec["atm_7_lake"] = float(s["atm_7"]), float(lake.loc[ds, "iv_atm_7"])
        out.append(rec)
    dd = [r["max_abs_diff"] for r in out if r["max_abs_diff"] is not None]
    ll = [r["leak_09_max_abs_diff"] for r in out if r["leak_09_max_abs_diff"] is not None]
    return {"n_days": len(out), "median_abs_diff": float(np.median(dd)) if dd else None, "max_abs_diff": float(max(dd)) if dd else None,
            "days_exact": int(sum(x <= TOL for x in dd)), "days_within_0p5_volpt": int(sum(x <= 0.005 for x in dd)),
            "leak_median_abs_diff": float(np.median(ll)) if ll else None, "days": out}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-year", type=int, default=4)
    ap.add_argument("--tick-days", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261229)
    a = ap.parse_args(argv)
    ccy = os.environ.get("OPT_CCY", "BTC").upper()
    lake = lake_pivot(ccy)
    files = raw_files(ccy)
    res = {"ccy": ccy, "lake": {"days": int(len(lake)), "first": str(lake.index.min()), "last": str(lake.index.max()),
                                "known_minus_event_s": lake.attrs["lag_s"], "event_hours_utc": lake.attrs["hours"]}}
    res["A_raw_scan"] = scan_raw(files)
    print("A", json.dumps(res["A_raw_scan"])[:400], flush=True)
    res["B_import"] = import_fidelity(ccy, lake)
    print("B", res["B_import"], flush=True)
    res["C_refit"] = refit_sample(ccy, files, lake, a.per_year, a.seed)
    print("C", {k: v for k, v in res["C_refit"].items() if k != "days"}, flush=True)
    res["D_ticks"] = tick_rebuild(ccy, lake, a.tick_days, a.seed)
    print("D", {k: v for k, v in res["D_ticks"].items() if k != "days"}, flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"pit_{ccy.lower()}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
