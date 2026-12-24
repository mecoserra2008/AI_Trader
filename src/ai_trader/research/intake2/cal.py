"""INTAKE2 / CAL: calendar / clock seasonality family 1 in crypto perps (2026-12-24 plan section 4; P25 / S8 / S25 /
P17 lineage). 42 pre-declared cells on 8 majors (Binance 1m path), Bybit 1h bars as the second venue for hour-aligned
cells. Rule and discovery criteria in research/hypotheses_pending/INTAKE2.yaml.

    python -m ai_trader.research.intake2.cal          -> data/research/intake2/cal_*.parquet
"""

from __future__ import annotations

import gc
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.xvb import data as X

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake2"
SYMS = X.CRYPTO
LAST = pd.Timestamp("2026-12-19")
NY, CH = ZoneInfo("America/New_York"), ZoneInfo("America/Chicago")
DRAWS = 300
SEED = 20261224
DAYMS = 86_400_000


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def cell_windows(days: pd.DatetimeIndex, us_days: set) -> dict[str, list[tuple[pd.Timestamp, int, int]]]:
    """cell -> list of (occurrence date, start ms, end ms) in UTC (end exclusive)."""
    W: dict[str, list] = {}
    for d in days:
        d0 = _ms(datetime(d.year, d.month, d.day, tzinfo=UTC))
        for h in range(24):
            W.setdefault(f"H{h:02d}", []).append((d, d0 + h * 3_600_000, d0 + (h + 1) * 3_600_000))
        W.setdefault(f"D{d.dayofweek}", []).append((d, d0, d0 + DAYMS))
        for lab, a, b in (("FUND_pre5", -5, 0), ("FUND_post5", 0, 5)):
            for sh in (0, 8, 16):
                W.setdefault(f"{lab}_{sh:02d}", []).append((d, d0 + sh * 3_600_000 + a * 60_000, d0 + sh * 3_600_000 + b * 60_000))
        if d.dayofweek == 4:
            W.setdefault("EXP_pre4", []).append((d, d0 + 4 * 3_600_000, d0 + 8 * 3_600_000))
            W.setdefault("EXP_post4", []).append((d, d0 + 8 * 3_600_000, d0 + 12 * 3_600_000))
            fri = datetime(d.year, d.month, d.day, 16, 0, tzinfo=CH)
            sun = datetime(d.year, d.month, d.day, 17, 0, tzinfo=CH) + pd.Timedelta(days=2)
            W.setdefault("CME_weekend", []).append((d, _ms(fri), _ms(sun)))
            W.setdefault("CME_sunopen1h", []).append((d, _ms(sun), _ms(sun) + 3_600_000))
        if (d + pd.Timedelta(days=1)).month != d.month:
            W.setdefault("TOM_last", []).append((d, d0, d0 + DAYMS))
        if d.day == 1:
            W.setdefault("TOM_first", []).append((d, d0, d0 + DAYMS))
        if d.date() in us_days:
            o = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY)
            W.setdefault("US_first1h", []).append((d, _ms(o), _ms(o) + 3_600_000))
            c = datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY)
            W.setdefault("US_last1h", []).append((d, _ms(c) - 3_600_000, _ms(c)))
            nxt = min((x for x in (d + pd.Timedelta(days=k) for k in range(1, 6)) if x.date() in us_days), default=None)
            if nxt is not None:
                o2 = datetime(nxt.year, nxt.month, nxt.day, 9, 30, tzinfo=NY)
                W.setdefault("US_overnight", []).append((d, _ms(c), _ms(o2)))
    # merge the three funding settlements into one cell each (sum per day)
    return W


def cells_list(W) -> list[str]:
    base = [f"H{h:02d}" for h in range(24)] + [f"D{k}" for k in range(7)] + ["FUND_pre5", "FUND_post5", "US_first1h", "US_last1h",
                                                                            "US_overnight", "CME_weekend", "CME_sunopen1h",
                                                                            "EXP_pre4", "EXP_post4", "TOM_last", "TOM_first"]
    return base


def neighbours(cell: str) -> list[tuple[str, int, int]]:
    """Declared neighbour windows (as (base cell, start shift min, length factor x100)) used only for discoveries."""
    if cell.startswith("H"):
        return [("Hm1", -60, 100), ("Hp1", 60, 100), ("H2a", -60, 200), ("H2b", 0, 200)]
    return [("sm30", -30, 100), ("sp30", 30, 100), ("half", 0, 50), ("x1.5", 0, 150)]


def window_returns(ms0: int, O: np.ndarray, C: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    i0 = (starts - ms0) // 60_000
    i1 = (ends - ms0) // 60_000 - 1
    ok = (i0 >= 0) & (i1 < len(C)) & (i1 >= i0)
    r = np.full(len(starts), np.nan)
    r[ok] = np.log(C[i1[ok]] / O[i0[ok]])
    return r


def run() -> None:
    us = X.us_trading_days()
    days = pd.date_range("2021-01-02", LAST, freq="D")
    W = cell_windows(days, us)
    cells = cells_list(W)
    groups = {c: [k for k in W if k == c or k.startswith(c + "_")] for c in cells}
    rng = np.random.default_rng(SEED)
    # placebo starts: one uniform offset (minutes in [0, 1440)) per (draw, occurrence), shared across coins
    plc = {}
    for c in cells:
        occ = sum((W[k] for k in groups[c]), [])
        plc[c] = rng.integers(0, 1440, size=(DRAWS, len(occ))).astype(np.int16)        # minutes; x 60,000 at use
    obs_rows, null_rows, nb_rows = [], [], []
    for sym in SYMS:
        ms, A = X.binance_1m(sym)
        O, C = A["O"].astype(np.float64), A["C"].astype(np.float64)
        del A
        ms0 = int(ms[0])
        for c in cells:
            occ = sum((W[k] for k in groups[c]), [])
            dts = np.array([o[0] for o in occ], dtype="datetime64[ns]")
            st = np.array([o[1] for o in occ], dtype=np.int64)
            en = np.array([o[2] for o in occ], dtype=np.int64)
            r = window_returns(ms0, O, C, st, en)
            obs_rows.append(pd.DataFrame({"sym": sym, "cell": c, "date": dts, "r": r}))
            # placebo: same length, random start within the occurrence's UTC day
            dayst = (st // DAYMS) * DAYMS
            L = en - st
            P = np.empty((DRAWS, len(st)))
            for j in range(DRAWS):
                s2 = dayst + plc[c][j].astype(np.int64) * 60_000
                P[j] = window_returns(ms0, O, C, s2, s2 + L)
            null_rows.append(pd.DataFrame({"sym": sym, "cell": c, "draw": np.repeat(np.arange(DRAWS), 1),
                                           "mean": np.nanmean(P, axis=1)}))
            # neighbours
            for nb, sh, lf in neighbours(c):
                s3 = st + sh * 60_000
                e3 = s3 + (L * lf) // 100
                r3 = window_returns(ms0, O, C, s3, e3)
                nb_rows.append(pl.DataFrame({"sym": [sym] * len(r3), "cell": [c] * len(r3), "nb": [nb] * len(r3),
                                             "date": pd.to_datetime(dts), "r": r3}).with_columns(
                    pl.col("sym").cast(pl.Categorical), pl.col("cell").cast(pl.Categorical), pl.col("nb").cast(pl.Categorical)))
        del ms, O, C
        part = (pl.concat(nb_rows).with_columns(pl.col("r").fill_nan(None))
                .group_by(["sym", "cell", "nb", "date"]).agg(pl.col("r").sum().alias("r"), pl.col("r").count().alias("k"))
                .filter(pl.col("k") > 0).drop("k")
                .with_columns(pl.col("sym").cast(pl.Utf8), pl.col("cell").cast(pl.Utf8), pl.col("nb").cast(pl.Utf8)))
        (OUT / "cal_nb_parts").mkdir(parents=True, exist_ok=True)
        part.write_parquet(OUT / "cal_nb_parts" / f"{sym}.parquet")
        nb_rows = []
        del part
        gc.collect()
        print(sym, "done", flush=True)
    obs = pd.concat(obs_rows, ignore_index=True)
    # funding cells: sum of the three settlements per day
    obs = obs.groupby(["sym", "cell", "date"], as_index=False)["r"].sum(min_count=1)
    obs.to_parquet(OUT / "cal_obs.parquet")
    pd.concat(null_rows, ignore_index=True).to_parquet(OUT / "cal_null.parquet")
    del plc
    gc.collect()
    pl.scan_parquet(str(OUT / "cal_nb_parts" / "*.parquet")).collect().write_parquet(OUT / "cal_nb.parquet")
    gc.collect()
    run_bybit(W, cells, groups)
    print("cal done", flush=True)


def run_bybit(W=None, cells=None, groups=None) -> None:
    if W is None:
        us = X.us_trading_days()
        W = cell_windows(pd.date_range("2021-01-02", LAST, freq="D"), us)
        cells = cells_list(W)
        groups = {c: [k for k in W if k == c or k.startswith(c + "_")] for c in cells}
    # second venue: Bybit 1h last-price bars, hour-aligned cells only
    b = (pl.scan_parquet(str(ROOT / "data" / "lake" / "bars" / "venue=bybit" / "price_type=last" / "freq=1h" / "**" / "*.parquet"),
                         hive_partitioning=True)
         .filter(pl.col("symbol").is_in(SYMS)).select("symbol", "event_ts", "open", "close").collect()
         .unique(["symbol", "event_ts"]).sort(["symbol", "event_ts"]).to_pandas())
    b["event_ts"] = pd.to_datetime(b["event_ts"]).dt.tz_localize(None)
    rows = []
    aligned = [c for c in cells if c.startswith(("H", "D", "EXP", "TOM"))]
    for sym, g in b.groupby("symbol"):
        g = g.set_index("event_ts")
        ms_h = ((g.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).to_numpy().astype(np.int64)
        Oh, Ch = g["open"].to_numpy(float), g["close"].to_numpy(float)
        pos = {int(m): i for i, m in enumerate(ms_h)}
        for c in aligned:
            occ = sum((W[k] for k in groups[c]), [])
            for d, s0, e0 in occ:
                i0, i1 = pos.get(int(s0)), pos.get(int(e0) - 3_600_000)
                if i0 is not None and i1 is not None and i1 >= i0:
                    rows.append((sym, c, d, float(np.log(Ch[i1] / Oh[i0]))))
    pd.DataFrame(rows, columns=["sym", "cell", "date", "r"]).to_parquet(OUT / "cal_bybit.parquet")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["bybit"]:
        run_bybit()
    else:
        run()
