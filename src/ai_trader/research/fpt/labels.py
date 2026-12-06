"""FPT labels: running-extreme paths (hourly tier) and minute-resolution first-touch times (fine tier).

    PYTHONIOENCODING=utf-8 uv run python scripts/ops/governor.py run --mb 1200 --slots light --threads 2 --name fpt -- \
        uv run python -m ai_trader.research.fpt.labels build        # resumable: finished symbols / sources are skipped

Definitions (research/reports/fpt_stage0_2026-12-06.md, section 1).
  Origin t = open of hour bar t, on NNE's in-sample panel grid (universe L, 23 Bybit perps, rows `present` with a finite
  desk sigma), restricted to t + 24 h <= 2026-07-01 00:00 UTC. Reference price c0 = log C_{t-1}.
  Hourly tier (all 23 symbols, 2021-05-25 .. 2026-06-30, Bybit last 1h bars):
      U_j = max_{i < j} log High_{t+i} - c0,   D_j = min_{i < j} log Low_{t+i} - c0,      j = 1..24 (hours)
    i.e. the running maximum / minimum of the path over (t, t+j h]. Touch of barrier +b within h hours <=> U_h >= b, of -b
    <=> D_h <= -b (exact: a bar's high/low is the extreme of all trades in the bar). The first-passage HOUR of any level
    is the first j with U_j >= b, so first-passage times are known to 1 h; when both sides of a band are first reached in
    the same hour bar the ORDER is unknown on this tier ("ambiguous"). Also stored: r_h = log C_{t+h-1} - c0 (h = 1,4,24),
    and `upbars` = bitmask of bars i (bit i) with Close >= Open, for the OHLC ordering convention.
  Fine tier (first-touch times to the sub-bar): for every (k in K, h in {15m, 1h, 4h, 24h}, side) the first sub-bar end
    (minutes after t) at which the barrier +-k * sig_h is reached, NaN if not within h; `amb_k_h` = both sides first
    reached in the same sub-bar. Sources (in-sample only): lake BTCUSDT 5m (2021-05-25 .. 2026-06-30), lake ETHUSDT 15m
    (2024-01 .. 2026-06-30), IX public 1m klines (data/research/ix/raw/k1m, June 2026 only = its in-sample part) for the
    23 symbols.
No bar with event_ts >= 2026-07-01 00:00 UTC is read (SQL `end` filter for the lake; a lazy filter for the IX files).
"""

from __future__ import annotations

import sys
import time
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.fpt import common as C

AS_OF_READ = C.KNOWLEDGE_CUTOFF + timedelta(minutes=10)  # bars whose close is at the cutoff are knowable by then
NJ = 24


def _us(s: pl.Series) -> np.ndarray:
    return s.dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()


def lake_bars(sym: str, freq: str, lake=None, end=None) -> pl.DataFrame:
    """Bybit last bars of `freq` with event_ts < end (default: the cutoff, so the clean_holdout is never read; the stage-B
    holdout build passes end = HO_END)."""
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    end = end or C.KNOWLEDGE_CUTOFF
    end_us = int(end.timestamp() * 1_000_000)
    df = lake.read_asof("bars", end + timedelta(minutes=10), symbols=[sym], end=end,
                        filters={"venue": "bybit", "price_type": "last", "freq": freq},
                        columns=["event_ts", "open", "high", "low", "close", "known_ts"])
    if not df.height:
        return df
    df = df.with_columns(pl.Series("t", _us(df["event_ts"]))).sort("t").unique("t", keep="last", maintain_order=True)
    if int(df["t"].max()) >= end_us:
        raise PermissionError(f"{sym} {freq}: bar at/after {end} returned")
    return df


def ix_1m(sym: str) -> pl.DataFrame:
    """IX public 1m klines with event_ts < cutoff (lazy filter; the clean_holdout rows are never materialised)."""
    from ai_trader.core.config import load

    p = load().root / "data" / "research" / "ix" / "raw" / "k1m" / f"{sym}.parquet"
    if not p.is_file():
        return pl.DataFrame()
    cut = pl.lit(C.KNOWLEDGE_CUTOFF).cast(pl.Datetime("us", "UTC"))
    df = (pl.scan_parquet(p).filter(pl.col("event_ts") < cut)
          .select("event_ts", "open", "high", "low", "close").collect())
    if not df.height:
        return df
    return df.with_columns(pl.Series("t", _us(df["event_ts"]))).sort("t").unique("t", keep="last", maintain_order=True)


def on_grid(df: pl.DataFrame, t0: int, n: int, step_us: int) -> dict[str, np.ndarray]:
    """O/H/L/C on a regular grid t0 + i * step (NaN where a bar is missing)."""
    out = {c: np.full(n, np.nan) for c in ("open", "high", "low", "close")}
    if not df.height:
        return out
    t = df["t"].to_numpy()
    i = (t - t0) // step_us
    ok = (i >= 0) & (i < n) & ((t - t0) % step_us == 0)
    for c in out:
        out[c][i[ok]] = df[c].cast(pl.Float64).to_numpy()[ok]
    return out


# ------------------------------------------------------------------ hourly tier


def hourly_symbol(sym: str, j: int, P: dict, lake=None, segment: str = "llm_in_sample") -> pl.DataFrame | None:
    ts = P["ts"]
    T = len(ts)
    t0 = int(ts[0]) - C.HOUR  # one extra bar before the first origin (bar t-1)
    n = T + 1 + NJ
    end = C.KNOWLEDGE_CUTOFF if segment == "llm_in_sample" else C.HO_END
    b = on_grid(lake_bars(sym, "1h", lake, end=end), t0, n, C.HOUR)
    with np.errstate(all="ignore"):
        lh, ll, lc, lo = np.log(b["high"]), np.log(b["low"]), np.log(b["close"]), np.log(b["open"])
    # origin t = ts[r] -> grid index r + 1; bar t-1 -> r
    c0 = lc[:T]
    s = P["s"][:, j].astype(np.float64)
    lf = P["lfac"][:, j, :].astype(np.float64)
    seg_ok = C.insample_origin(ts) if segment == "llm_in_sample" else C.holdout_origin(ts)
    keep = P["present"][:, j] & np.isfinite(s) & (s > 0) & np.isfinite(c0) & seg_ok & np.isfinite(lf).all(1)
    rows = np.flatnonzero(keep)
    if not len(rows):
        return None
    U = np.full((len(rows), NJ), np.nan, dtype=np.float64)
    D = np.full((len(rows), NJ), np.nan, dtype=np.float64)
    upbits = np.zeros(len(rows), dtype=np.int64)
    cu = np.full(len(rows), -np.inf)
    cd = np.full(len(rows), np.inf)
    for i in range(NJ):
        g = rows + 1 + i  # bar t+i
        hi, lo_ = lh[g], ll[g]
        cu = np.where(np.isfinite(hi), np.maximum(cu, hi), np.nan)  # a missing bar makes the rest of the path unknown
        cd = np.where(np.isfinite(lo_), np.minimum(cd, lo_), np.nan)
        U[:, i] = cu - c0[rows]
        D[:, i] = cd - c0[rows]
        upbits |= ((lc[g] >= lo[g]) & np.isfinite(lc[g])).astype(np.int64) << i
    r = {h: lc[rows + h] - c0[rows] for h in C.H_HOURS}  # close of bar t+h-1 at grid index rows + 1 + h - 1
    cols = {"ts": ts[rows], "sym": np.full(len(rows), j, dtype=np.int8), "s": s[rows].astype(np.float32),
            "lf1": lf[rows, 0].astype(np.float32), "lf4": lf[rows, 1].astype(np.float32), "lf24": lf[rows, 2].astype(np.float32),
            "cell": P["cell"][rows, j].astype(np.int8), "upbars": upbits.astype(np.int32)}
    for h in C.H_HOURS:
        cols[f"r{h}"] = r[h].astype(np.float32)
    for i in range(NJ):
        cols[f"U{i + 1}"] = U[:, i].astype(np.float32)
    for i in range(NJ):
        cols[f"D{i + 1}"] = D[:, i].astype(np.float32)
    return pl.DataFrame(cols)


def build_hourly(symbols: list[str] | None = None) -> None:
    from ai_trader.storage.lake import Lake

    P = C.load_panel_is()
    syms = [str(x) for x in P["symbols"]]
    lake = Lake()
    out = C.sub("labels_h")
    for j, sym in enumerate(syms):
        if symbols and sym not in symbols or sym in C.EXCLUDED:
            continue
        p = out / f"{sym}.parquet"
        if p.is_file():
            continue
        t1 = time.time()
        df = hourly_symbol(sym, j, P, lake)
        if df is None:
            print(sym, "no rows", flush=True)
            continue
        df.write_parquet(p, compression="zstd", compression_level=9)
        print(sym, df.height, f"{time.time() - t1:.1f}s", flush=True)


def build_holdout(purpose: str) -> None:
    """STAGE B ONLY: hourly-tier labels for clean_holdout origins (t >= cutoff, t + 24 h <= HO_END) into labels_ho/.
    Inputs (desk sigma, lfac, presence) come from NNE's full panel (snapshot 2026-12-04 22:40, last hour 12-04 21:00).
    Every call is logged to data/research/fpt/sealed/holdout_access.jsonl with its purpose."""
    from ai_trader.storage.lake import Lake

    C.log_holdout_access(purpose)
    P = C.load_panel_holdout(("ts", "symbols", "s", "lfac", "present", "cell"))
    syms = [str(x) for x in P["symbols"]]
    lake = Lake()
    out = C.sub("labels_ho")
    for j, sym in enumerate(syms):
        p = out / f"{sym}.parquet"
        if p.is_file() or sym in C.EXCLUDED:
            continue
        df = hourly_symbol(sym, j, P, lake, segment="clean_holdout")
        if df is not None:
            df.write_parquet(p, compression="zstd", compression_level=9)
            print("holdout", sym, df.height, flush=True)


def load_hourly(columns: list[str] | None = None, folder: str = "labels_h") -> pl.DataFrame:
    fs = sorted(C.sub(folder).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=columns) for f in fs], how="vertical")


# ------------------------------------------------------------------ fine tier


def fine_first_touch(t0: int, step_min: int, g: dict, origins_us: np.ndarray, c0: np.ndarray, sig: dict) -> dict:
    """First-touch minute per (k, h, side) and same-sub-bar ambiguity, for origins on a regular sub-bar grid.

    g: O/H/L/C arrays on the grid t0 + i * step; origins at grid points; sig: {h_min: sig array}. Window (t, t+h]."""
    step = step_min * 60 * 1_000_000
    nsub = 1440 // step_min
    with np.errstate(all="ignore"):
        lh, ll = np.log(g["high"]), np.log(g["low"])
    i0 = ((origins_us - t0) // step).astype(np.int64)
    out = {}
    nmax = len(lh)
    for a in range(0, len(i0), 2000):
        ii = i0[a:a + 2000]
        idx = ii[:, None] + np.arange(nsub)[None, :]
        okidx = idx < nmax
        hi = np.where(okidx, lh[np.minimum(idx, nmax - 1)], np.nan)
        lo = np.where(okidx, ll[np.minimum(idx, nmax - 1)], np.nan)
        # running extremes; a missing sub-bar makes the rest unknown
        bad = np.cumsum(~np.isfinite(hi), axis=1) > 0
        U = np.where(bad, np.nan, np.fmax.accumulate(np.where(np.isfinite(hi), hi, -np.inf), axis=1)) - c0[a:a + 2000, None]
        D = np.where(bad, np.nan, np.fmin.accumulate(np.where(np.isfinite(lo), lo, np.inf), axis=1)) - c0[a:a + 2000, None]
        for hm in C.H_FINE_MIN:
            nb = hm // step_min
            if nb < 1:
                continue
            sg = sig[hm][a:a + 2000]
            known = np.isfinite(U[:, nb - 1]) & np.isfinite(sg)
            for k in C.K:
                b = k * sg
                fu = _first(U[:, :nb] >= b[:, None])
                fd = _first(D[:, :nb] <= -b[:, None])
                tu = np.where(fu >= 0, (fu + 1) * step_min, np.nan)
                td = np.where(fd >= 0, (fd + 1) * step_min, np.nan)
                tu[~known] = np.nan
                td[~known] = np.nan
                amb = (fu >= 0) & (fu == fd)
                key = f"{k:g}_{hm}"
                out.setdefault(f"tu_{key}", []).append(tu.astype(np.float32))
                out.setdefault(f"td_{key}", []).append(td.astype(np.float32))
                out.setdefault(f"amb_{key}", []).append(amb)
                out.setdefault(f"known_{key}", []).append(known)
    return {k: np.concatenate(v) for k, v in out.items()}


def _first(m: np.ndarray) -> np.ndarray:
    """Index of the first True per row, -1 if none."""
    f = m.argmax(axis=1)
    return np.where(m.any(axis=1), f, -1)


def build_fine() -> None:
    from ai_trader.storage.lake import Lake

    P = C.load_panel_is()
    syms = [str(x) for x in P["symbols"]]
    lake = Lake()
    out = C.sub("labels_fine")
    jobs = [("BTCUSDT", "lake5m", 5), ("ETHUSDT", "lake15m", 15)] + [(s, "ix1m", 1) for s in syms if s not in C.EXCLUDED]
    for sym, src, step_min in jobs:
        p = out / f"{src}_{sym}.parquet"
        if p.is_file():
            continue
        t1 = time.time()
        df = lake_bars(sym, f"{step_min}m", lake) if src.startswith("lake") else ix_1m(sym)
        if not df.height:
            print(src, sym, "no bars", flush=True)
            continue
        j = syms.index(sym)
        ts = P["ts"]
        lo_t, hi_t = int(df["t"].min()), int(df["t"].max())
        s = P["s"][:, j].astype(np.float64)
        lf = P["lfac"][:, j, :].astype(np.float64)
        keep = (P["present"][:, j] & np.isfinite(s) & (s > 0) & C.insample_origin(ts) & np.isfinite(lf).all(1)
                & (ts - step_min * 60_000_000 >= lo_t) & (ts + 24 * C.HOUR - step_min * 60_000_000 <= hi_t))
        rows = np.flatnonzero(keep)
        if not len(rows):
            print(src, sym, "no origins", flush=True)
            continue
        step = step_min * 60 * 1_000_000
        t0 = int(ts[rows[0]]) - step
        n = int((int(ts[rows[-1]]) + 24 * C.HOUR - t0) // step) + 1
        g = on_grid(df.filter((pl.col("t") >= t0)), t0, n, step)
        i_prev = ((ts[rows] - step - t0) // step).astype(np.int64)
        with np.errstate(all="ignore"):
            c0 = np.log(g["close"][i_prev])
        sig = {15: C.sig_h(s[rows], lf[rows], 0.25), 60: C.sig_h(s[rows], lf[rows], 1),
               240: C.sig_h(s[rows], lf[rows], 4), 1440: C.sig_h(s[rows], lf[rows], 24)}
        ok = np.isfinite(c0)
        rows, c0 = rows[ok], c0[ok]
        sig = {k: v[ok] for k, v in sig.items()}
        res = fine_first_touch(t0, step_min, g, ts[rows], c0, sig)
        cols = {"ts": ts[rows], "sym": np.full(len(rows), j, dtype=np.int8), "step_min": np.full(len(rows), step_min, dtype=np.int16)}
        cols.update(res)
        pl.DataFrame(cols).write_parquet(p, compression="zstd", compression_level=9)
        print(src, sym, len(rows), f"{time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["build"]:
        build_hourly()
        build_fine()
    elif cmd == ["hourly"]:
        build_hourly(sys.argv[2:] or None)
    elif cmd == ["fine"]:
        build_fine()
