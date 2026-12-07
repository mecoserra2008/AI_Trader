"""SRZ zone rows at every FPT hourly origin (point in time), resumable per symbol.

    python scripts/ops/governor.py run --mb 1500 --slots heavy --threads 2 --name srz -- \
        uv run python -m ai_trader.research.srz.build is [SYM ...]        # llm_in_sample origins (labels_h)
        uv run python -m ai_trader.research.srz.build ho                  # clean_holdout origins (labels_ho; logged access)

For origin t (open of hour t; levels from bars <= t-1; c0 = log C_{t-1}; sig_1 = desk sigma s_t from the FPT labels) and each
side, the two nearest zones with d_near > 0 (zones.cluster), with: d_near / d_far / width (sig_1), near / far log price, member
count, confluence, group / kind bitmasks, age, prior tests, major-round flag, the first-passage hour of the near edge on the
hourly tier (fh: 1..24, 25 = not within 24 h, -1 = unknown) and mv4 = c0 - log C_{t-5} (for the approach speed).
Output data/research/srz/rows_{is,ho}/<SYM>.parquet. The in-sample lake read ends at the cutoff (event_ts < 2026-07-01), the
holdout read at FPT's HO_END.
"""

from __future__ import annotations

import math
import sys
import time
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import targets as TG
from ai_trader.research.srz import zones as Z


def root():
    from ai_trader.core.config import load

    p = load().root / "data" / "research" / "srz"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sub(name: str):
    p = root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def lake_1h(sym: str, end, start=None, lake=None, known_by=None) -> pl.DataFrame:
    """Bybit last 1h bars (OHLCV) with start <= event_ts < end, deduplicated; raises on any bar at/after end. Rows known by
    `known_by` (default end + 10 min; forward streams pass their as_of so nothing known later is read)."""
    from ai_trader.storage.lake import Lake

    if lake is None:
        lake = Lake()
        lake.con.execute("SET memory_limit = '350MB'")
    df = lake.read_asof("bars", known_by or end + timedelta(minutes=10), symbols=[sym], start=start, end=end,
                        filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                        columns=["event_ts", "open", "high", "low", "close", "volume"])
    if not df.height:
        return df
    t = df["event_ts"].dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64)
    df = df.with_columns(t.alias("t")).sort("t").unique("t", keep="last", maintain_order=True)
    if int(df["t"].max()) >= int(end.timestamp() * 1e6):
        raise PermissionError(f"{sym}: bar at/after {end}")
    return df.filter((pl.col("low") > 0) & (pl.col("high") >= pl.col("low")))


def grid(df: pl.DataFrame, t0: int, n: int) -> dict[str, np.ndarray]:
    out = {c: np.full(n, np.nan) for c in ("open", "high", "low", "close", "volume")}
    t = df["t"].to_numpy()
    i = (t - t0) // C.HOUR
    ok = (i >= 0) & (i < n) & ((t - t0) % C.HOUR == 0)
    for c in out:
        out[c][i[ok]] = df[c].cast(pl.Float64).to_numpy()[ok]
    return out


def symbol_rows(sym: str, lab: pl.DataFrame, bars: pl.DataFrame, n_near: int = 2) -> pl.DataFrame:
    ts = lab["ts"].to_numpy()
    t0 = int(bars["t"].min())
    n = int((int(ts.max()) - C.HOUR - t0) // C.HOUR) + 1
    b = grid(bars, t0, n)
    H, L, Cl = b["high"], b["low"], b["close"]
    g_of = (ts - C.HOUR - t0) // C.HOUR
    keep = (g_of >= 0) & (g_of < n)
    s_all = lab["s"].to_numpy().astype(np.float64)
    U, D = TG.paths(lab, dtype=np.float64)
    row_of_g = {int(g): r for r, g in enumerate(g_of) if keep[r]}
    cols: dict[str, list] = {k: [] for k in ("ts", "side", "rank", "d_near", "d_far", "width", "near_log", "far_log", "n_mem", "conf",
                                             "groups", "kinds", "age_h", "ptests", "major", "fh", "c0", "s", "mv4")}
    for g, levels in Z.iterate(t0, b["open"], H, L, Cl, b["volume"], sorted(row_of_g)):
        r = row_of_g[g]
        c0 = math.log(Cl[g]) if math.isfinite(Cl[g]) and Cl[g] > 0 else float("nan")
        s1 = float(s_all[r])
        if not (math.isfinite(c0) and s1 > 0):
            continue
        zs = Z.cluster(levels, c0, s1)
        mv4 = c0 - math.log(Cl[g - 4]) if g >= 4 and math.isfinite(Cl[g - 4]) and Cl[g - 4] > 0 else float("nan")
        for side in (1, -1):
            for rank, z in enumerate(Z.nearest(zs, c0, side, n_near, 0.0, s1)):
                f = Z.zone_features(z, g, c0, s1, H, L)
                dl = side * (z.near - c0)
                P = U[r:r + 1] if side > 0 else D[r:r + 1]
                fh = int(TG.first_hour(P, np.array([dl]), side > 0)[0])
                for k in ("d_near", "d_far", "width", "near_log", "far_log", "n_mem", "conf", "groups", "kinds", "age_h", "ptests", "major"):
                    cols[k].append(f[k])
                cols["ts"].append(int(ts[r]))
                cols["side"].append(side)
                cols["rank"].append(rank)
                cols["fh"].append(fh)
                cols["c0"].append(c0)
                cols["s"].append(s1)
                cols["mv4"].append(mv4)
    df = pl.DataFrame(cols, schema_overrides={"ts": pl.Int64, "side": pl.Int8, "rank": pl.Int8, "n_mem": pl.Int16, "conf": pl.Int8,
                                              "groups": pl.Int16, "kinds": pl.Int64, "ptests": pl.Int16, "fh": pl.Int8})
    f32 = ("d_near", "d_far", "width", "age_h", "s", "mv4")
    return df.with_columns([pl.col(c).cast(pl.Float32) for c in f32]).with_columns(pl.lit(sym).alias("sym"))


def build(seg: str, symbols: list[str] | None = None) -> None:
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET memory_limit = '350MB'")
    folder = "labels_h" if seg == "is" else "labels_ho"
    out = sub(f"rows_{seg}")
    if seg == "ho":
        C.log_holdout_access("SRZ stage B: zone rows at clean_holdout origins (lake 1h bars < HO_END, labels_ho); H-SRZ-1..8")
    end = C.KNOWLEDGE_CUTOFF if seg == "is" else C.HO_END
    start = None if seg == "is" else C.KNOWLEDGE_CUTOFF - timedelta(days=420)
    syms = [str(s) for s in C.load_panel_is(("symbols",))["symbols"]]
    for f in sorted(C.sub(folder).glob("*.parquet")):
        sym = f.stem
        if (symbols and sym not in symbols) or sym in C.EXCLUDED:
            continue
        p = out / f"{sym}.parquet"
        if p.is_file():
            continue
        t1 = time.time()
        lab = pl.read_parquet(f, columns=["ts", "s", *[f"U{i}" for i in range(1, 25)], *[f"D{i}" for i in range(1, 25)]])
        bars = lake_1h(sym, end, start, lake)
        df = symbol_rows(sym, lab, bars).with_columns(pl.lit(syms.index(sym)).cast(pl.Int8).alias("j"))
        df.write_parquet(p, compression="zstd", compression_level=9)
        print(seg, sym, lab.height, df.height, f"{time.time() - t1:.0f}s", flush=True)


def load_rows(seg: str, columns: list[str] | None = None) -> pl.DataFrame:
    fs = sorted(sub(f"rows_{seg}").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=columns) for f in fs], how="vertical")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2:] or None)
