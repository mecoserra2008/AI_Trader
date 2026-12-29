"""TAILX data: house-sigma standardised returns per perp, exceedance flags, and the weekly coin-origin table per panel.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name tailx_data -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tailx.data [P1 P1_4h BY1H TX]

Panels (block TAILX, 246a2f1):
  P1     lake 1h Bybit last bars, the 23 crypto perps (primary; also feeds H-TAILX-3 / -4)
  P1_4h  lake 4h bars, same coins (sensitivity S1, the trend sleeves' stop unit)
  BY1H   data/research/casclong/by1h, 775 perps incl. stopped, TradFi dropped (S2)
  TX     data/research/trendx/daily_panel.parquet, 614 perps incl. delisted, daily bars (S3)

House sigma: research.frame's price-sanity filter and listing burn-in, enrich_bars, add_robust_vol WITHOUT a symbol (robust_bc,
the stop spec in force). sigma_b = sigma_rbc_next of the row before b. Valid bar: finite ret and sigma, sigma > 0, previous row
closes at b's open. Outputs data/research/tailx/{tab_<panel>.parquet, zs_<panel>.npz, z_P1.npz}.
"""

from __future__ import annotations

import gc
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.tailx import common as C

BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
TX = C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet"
PANELS = {
    #        bar ms        own min  tgt min  data end (t + 30 d <=)   z subsample cap per perp
    "P1": (C.H1, 3600, 600, C.LAKE_END, 15_000),
    "P1_4h": (4 * C.H1, 600, 100, C.LAKE_END, 15_000),
    "BY1H": (C.H1, 3600, 600, C.BROAD_END, 500),
    "TX": (C.DAY, 150, 25, C.BROAD_END, 400),
}


def _lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    return lk


def lake_bars(sym: str, freq: str, lake=None, as_of: datetime = C.AS_OF) -> pl.DataFrame:
    lake = lake or _lake()
    return lake.bars(sym, freq, as_of).select("event_ts", "close_ts", "known_ts", "open", "high", "low", "close")


def house_frame(bars: pl.DataFrame) -> pl.DataFrame:
    """The house frame path of research.frame.market_frame (price sanity, burn-in, enrich_bars, add_robust_vol) with the
    stop column forced to robust_bc by passing no symbol. bars: event_ts / close_ts (Datetime UTC), open high low close."""
    from ai_trader.core.config import load
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    bars = bars.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                       & (pl.col("low") <= pl.min_horizontal("open", "close")))
    if bars.height == 0:
        return bars
    rs = load().settings["research"]
    first = bars["event_ts"].min()
    days = rs["burn_in_days_new"] if first.year >= rs["burn_in_new_listing_year"] else rs["burn_in_days"]
    bars = bars.filter(pl.col("event_ts") >= first + timedelta(days=days))
    if bars.height < 40:
        return bars.head(0)
    df = enrich_bars(bars.sort("event_ts"))
    return add_robust_vol(df)


def standardise(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """ev / ct (ms), ret, sig (forecast for the bar), z, valid."""
    if df.height == 0 or "ret" not in df.columns or "sigma_rbc_next" not in df.columns:
        e = np.array([], np.int64)
        return {"ev": e, "ct": e, "ret": np.array([]), "sig": np.array([]), "z": np.array([]), "valid": np.array([], bool)}
    ev = df["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    ct = df["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    ret = df["ret"].to_numpy().astype(float)
    s_next = df["sigma_rbc_next"].to_numpy().astype(float)
    sig = np.r_[np.nan, s_next[:-1]]
    contig = np.r_[False, ct[:-1] == ev[1:]]
    valid = np.isfinite(ret) & np.isfinite(sig) & (sig > 0) & contig
    z = np.where(valid, ret / np.where(valid, sig, 1.0), np.nan)
    return {"ev": ev, "ct": ct, "ret": ret, "sig": sig, "z": z, "valid": valid}


def _cs(x: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(x.astype(np.int64))]


def origin_rows(sym: str, s: dict[str, np.ndarray], panel: str) -> pl.DataFrame:
    """Weekly coin-origin rows: own / target valid-bar counts and exceedance counts (4, 3 and 5 sigma; up / down at 4),
    plus the S4 own window [t - 180 d, t - 30 d). Origins with first bar <= t - 210 d and t + 30 d <= the data end."""
    bar, own_min, tgt_min, end, _ = PANELS[panel]
    ev, z, v = s["ev"], s["z"], s["valid"]
    if len(ev) == 0:
        return pl.DataFrame()
    first = int(ev[0])
    t = C.mondays(first + (C.OWN_D + 30) * C.DAY, end - C.TGT_D * C.DAY)
    if len(t) == 0:
        return pl.DataFrame()
    az = np.abs(np.nan_to_num(z))
    cv = _cs(v)
    cnt = {k: _cs(v & (az > k)) for k in (3.0, 4.0, 5.0)}
    cup = _cs(v & (np.nan_to_num(z) > C.K))
    a = np.searchsorted(ev, t - C.OWN_D * C.DAY, side="left")
    a4 = np.searchsorted(ev, t - 30 * C.DAY, side="left")
    b = np.searchsorted(ev, t, side="left")
    c = np.searchsorted(ev, t + C.TGT_D * C.DAY, side="left")
    # timing assertion (block header item c): own-window bars close at or before t
    lastown = np.where(b > a, s["ct"][np.maximum(b - 1, 0)], 0)
    assert np.all(lastown <= t), f"{sym}: own-window bar closes after the origin"
    row = {"sym": sym, "t": t, "n_own": cv[b] - cv[a], "n_tgt": cv[c] - cv[b], "n_own4": cv[a4] - cv[a],
           "O": cnt[4.0][b] - cnt[4.0][a], "N": cnt[4.0][c] - cnt[4.0][b], "Oup": cup[b] - cup[a], "Nup": cup[c] - cup[b],
           "O4": cnt[4.0][a4] - cnt[4.0][a], "O3": cnt[3.0][b] - cnt[3.0][a], "N3": cnt[3.0][c] - cnt[3.0][b],
           "O5": cnt[5.0][b] - cnt[5.0][a], "N5": cnt[5.0][c] - cnt[5.0][b]}
    df = pl.DataFrame(row)
    return df.filter((pl.col("n_own") >= own_min) & (pl.col("n_tgt") >= tgt_min))


def z_sample(s: dict[str, np.ndarray], cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Systematic subsample of valid z (every k-th valid bar, at most `cap`), with event_ts."""
    idx = np.where(s["valid"])[0]
    if len(idx) == 0:
        return np.array([], np.int64), np.array([])
    k = max(1, int(np.ceil(len(idx) / cap)))
    idx = idx[::k]
    return s["ev"][idx], s["z"][idx]


def tradfi() -> set[str]:
    from ai_trader.research.life.data import tradfi_symbols

    return tradfi_symbols()


def series_iter(panel: str):
    """Yield (sym, standardised series) for a panel, one perp at a time (bounded memory)."""
    if panel in ("P1", "P1_4h"):
        lk = _lake()
        freq = "1h" if panel == "P1" else "4h"
        for sym in C.P1:
            hf = house_frame(lake_bars(sym, freq, lk))
            yield sym, standardise(hf)
            del hf
            gc.collect()
    elif panel == "BY1H":
        tf = tradfi()
        for p in sorted(BY1H.glob("*.parquet")):
            sym = p.stem
            if sym in tf:
                continue
            h = pl.read_parquet(p, columns=["ts", "open", "high", "low", "close"]).sort("ts").unique("ts", keep="last").sort("ts")
            bars = h.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                            pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                            "open", "high", "low", "close")
            yield sym, standardise(house_frame(bars))
    elif panel == "TX":
        tf = tradfi()
        P = pl.read_parquet(TX, columns=["sym", "ts", "cts", "o", "h", "l", "c"])
        for (sym,), g in P.group_by("sym", maintain_order=True):
            if sym in tf:
                continue
            g = g.sort("ts")
            bars = g.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                            pl.from_epoch("cts", time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                            pl.col("o").alias("open"), pl.col("h").alias("high"), pl.col("l").alias("low"), pl.col("c").alias("close"))
            yield sym, standardise(house_frame(bars))
    else:
        raise ValueError(panel)


def build(panel: str) -> dict:
    cap = PANELS[panel][4]
    rows, zev, zz, keep = [], [], [], {}
    n_bars = n_valid = 0
    for sym, s in series_iter(panel):
        n_bars += len(s["ev"])
        n_valid += int(s["valid"].sum())
        r = origin_rows(sym, s, panel)
        if r.height:
            rows.append(r)
        e, z = z_sample(s, cap)
        zev.append(e)
        zz.append(z)
        if panel == "P1":
            keep[sym] = (s["ev"], s["z"])
    tab = pl.concat(rows) if rows else pl.DataFrame()
    tab.write_parquet(C.out(f"tab_{panel}.parquet"))
    np.savez_compressed(C.out(f"zs_{panel}.npz"), ev=np.concatenate(zev), z=np.concatenate(zz))
    if panel == "P1":
        np.savez_compressed(C.out("z_P1.npz"), **{f"{k}_ev": v[0] for k, v in keep.items()}, **{f"{k}_z": v[1] for k, v in keep.items()})
    info = {"panel": panel, "perps": int(tab["sym"].n_unique()) if tab.height else 0, "coin_origins": tab.height, "bars": n_bars,
            "valid_bars": n_valid, "valid_share": n_valid / max(n_bars, 1), "z_sample": int(sum(len(x) for x in zz)),
            "built": datetime.now(UTC).isoformat(timespec="seconds")}
    if tab.height:
        seg = C.segment(tab["t"].to_numpy(), PANELS[panel][3])
        info["coin_origins_IS"] = int((seg == "IS").sum())
        info["coin_origins_HO"] = int((seg == "HO").sum())
        info["perps_HO"] = int(tab.filter(pl.Series(seg == "HO"))["sym"].n_unique())
    C.save(f"build_{panel}.json", info)
    return info


if __name__ == "__main__":
    for pn in (sys.argv[1:] or list(PANELS)):
        print(build(pn), flush=True)
