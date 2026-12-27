"""CASCADE data: point-in-time cascade / crowding features at every 4h close of the spec A frames (L20), and the recent
recorded-liquidation window.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 450 --slots light --threads 1 --name casc_d -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cascade.data            # -> data/research/cascade/feat/<SYM>.parquet
    ... -m ai_trader.research.cascade.data recent                                          # -> data/research/cascade/recent/<SYM>.parquet

Inputs (read-only): MODX stage-3b frames / 1h paths (the FUNDR / VOLMON grid), lake open_interest 4h (Bybit, read_asof at
AS_OF; every feature at close t uses rows with known_ts <= t); for the recent window lake liquidations and flow_1m.
Nothing is written to the lake.

Features at the 4h close t (bar t = the 4h bar ending at t; path bars with ts in [t - 4h, t)):
  z_bar      = ln(C_t / C_{t-1}) / sigma4_{t-1}                       (the bar's move in the PREVIOUS bar's sigma units)
  doi_bar    = ln OI(latest known at t) - ln OI(latest known at t - 4h)
  pct_doi_90 = trailing 90-day percentile of doi_bar (values before t; ties 1/2; NaN until 45 days)
  cascade bar (q, k): pct_doi_90 <= q and |z_bar| >= k; its direction = sign(z_bar) (down = a long flush, up = a short squeeze)
  dloi72     = ln OI(t) - ln OI(t - 72h);  pct_dloi72_90 its trailing 90-day percentile;  r72 = ln(C_t / C_{t-18})
  liqL_<m> / liqS_<m> = estimated resting LONG liquidations below / SHORT liquidations above price within m x sigma4_t
             (log distance), as a share of OI notional (OI_t x C_t). The desk geometry.liq_map model on 4h OI (1h OI exists
             only from 2026): every 4h OI increase over the last 7 days opens positions at the bar's typical price, 50 / 50
             long / short, at 10x / 25x / 50x (equal weights), mmr 0.5 %; a lot is removed once the 1h path after its bar
             trades through its liquidation price; OI decreases are not attributed (so it overstates, as on the desk).
  pct_liqL_<m> / pct_liqS_<m> = trailing 90-day percentiles.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.core.config import load
from ai_trader.research.fundr.data import AS_OF, COINS6, L20, MODX, latest_known, trailing_pct

ROOT = load().root
OUT = ROOT / "data" / "research" / "cascade"
FEAT = OUT / "feat"
RECENT = OUT / "recent"
H = 3_600_000
DAY = 86_400_000
LEV = (10.0, 25.0, 50.0)
MMR = 0.005
LOT_BARS = 42                     # 7 days of 4h bars
LIQ_M = (2.0, 4.0)
REC_START = datetime(2026, 11, 8, tzinfo=UTC)
__all__ = ["AS_OF", "COINS6", "L20", "MODX", "bar_features", "build", "liq_near"]


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def lake_oi(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '250MB'")
    lk.con.execute("SET threads = 1")
    oi = lk.read_asof("open_interest", AS_OF, symbols=[sym], start=datetime(2019, 1, 1, tzinfo=UTC),
                      filters={"venue": "bybit", "interval": "4h"}).sort("event_ts")
    return _ms(oi["event_ts"]), _ms(oi["known_ts"]), oi["open_interest"].cast(pl.Float64).to_numpy()


def oi_at(kn: np.ndarray, oi: np.ndarray, t: np.ndarray, max_age_h: float = 12.0, ev: np.ndarray | None = None) -> np.ndarray:
    """OI of the latest row known at t (NaN if none, non-positive, or older than max_age_h by event time)."""
    j = latest_known(kn, t)
    out = np.where(j >= 0, oi[np.maximum(j, 0)], np.nan)
    if ev is not None:
        out[(j >= 0) & (t - ev[np.maximum(j, 0)] > max_age_h * H)] = np.nan
    out[~(out > 0)] = np.nan
    return out


def bar_hlc(cms: np.ndarray, path: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per 4h bar: (high, low, close) from the 1h path bars in [t - 4h, t), and a[t] = first path index with ts >= t."""
    ts, h, lo, c = (np.asarray(path[k]) for k in ("ts", "h", "l", "c"))
    a = np.searchsorted(ts, cms, side="left")
    a0 = np.searchsorted(ts, cms - 4 * H, side="left")
    hh, ll, cc = np.full(len(cms), np.nan), np.full(len(cms), np.nan), np.full(len(cms), np.nan)
    for t in range(len(cms)):
        if a[t] > a0[t]:
            hh[t], ll[t], cc[t] = h[a0[t]:a[t]].max(), lo[a0[t]:a[t]].min(), c[a[t] - 1]
    return hh, ll, cc, a


def liq_near(cms: np.ndarray, close: np.ndarray, sigma: np.ndarray, path: dict[str, np.ndarray], oi_base: np.ndarray,
             m_list=LIQ_M, lev=LEV, mmr: float = MMR, lot_bars: int = LOT_BARS) -> dict[str, np.ndarray]:
    """Estimated resting liquidation notional near price as a share of OI notional at every close; see the module doc.
    A lot opened in bar b lives on the path bars from t_b on (the bar itself is not checked, as on the desk)."""
    n = len(cms)
    lo1, hi1 = np.asarray(path["l"], float), np.asarray(path["h"], float)
    hh, ll, cc, a = bar_hlc(cms, path)
    tp = (hh + ll + cc) / 3
    d_oi = np.r_[np.nan, np.diff(oi_base)]
    usd = np.where(np.isfinite(d_oi) & (d_oi > 0) & np.isfinite(tp), d_oi * tp, 0.0)
    L = np.asarray(lev, float)
    pl_ = tp[:, None] * (1 - 1 / L + mmr)[None, :]          # [bar, lev]
    ps_ = tp[:, None] * (1 + 1 / L - mmr)[None, :]
    w = 0.5 / len(L)
    keys = [f"liqL_{m:g}" for m in m_list] + [f"liqS_{m:g}" for m in m_list] + ["liqL_all", "liqS_all"]
    out = {k: np.full(n, np.nan) for k in keys}
    oi_usd = oi_base * close
    for t in range(n):
        if not (np.isfinite(oi_usd[t]) and np.isfinite(sigma[t]) and sigma[t] > 0):
            continue
        b0 = max(0, t - lot_bars + 1)
        bs = np.arange(b0, t + 1)
        bs = bs[usd[bs] > 0]
        if len(bs) == 0:
            for k in keys:
                out[k][t] = 0.0
            continue
        p = close[t]
        A, Z = int(a[b0]), int(a[t])
        st = a[bs] - A
        if Z > A:
            rmin = np.r_[np.minimum.accumulate(lo1[A:Z][::-1])[::-1], np.inf]
            rmax = np.r_[np.maximum.accumulate(hi1[A:Z][::-1])[::-1], -np.inf]
            st = np.minimum(st, Z - A)
            lo_after, hi_after = rmin[st], rmax[st]
        else:
            lo_after, hi_after = np.full(len(bs), np.inf), np.full(len(bs), -np.inf)
        PL, PS, U = pl_[bs], ps_[bs], usd[bs][:, None] * w
        aliveL = (lo_after[:, None] > PL) & (PL < p)
        aliveS = (hi_after[:, None] < PS) & (PS > p)
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.log(p / PL)
            ds = np.log(PS / p)
        out["liqL_all"][t] = float((U * aliveL).sum()) / oi_usd[t]
        out["liqS_all"][t] = float((U * aliveS).sum()) / oi_usd[t]
        for m in m_list:
            dm = m * sigma[t]
            out[f"liqL_{m:g}"][t] = float((U * (aliveL & (dl <= dm))).sum()) / oi_usd[t]
            out[f"liqS_{m:g}"][t] = float((U * (aliveS & (ds <= dm))).sum()) / oi_usd[t]
    return out


def bar_features(cms: np.ndarray, close: np.ndarray, sigma: np.ndarray, oi_t: np.ndarray, oi_4: np.ndarray, oi_72: np.ndarray) -> dict[str, np.ndarray]:
    lr = np.r_[np.nan, np.diff(np.log(close))]
    sp = np.r_[np.nan, sigma[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sp > 0, lr / sp, np.nan)
        doi = np.log(oi_t) - np.log(oi_4)
        d72 = np.log(oi_t) - np.log(oi_72)
    r72 = np.full(len(close), np.nan)
    r72[18:] = np.log(close[18:] / close[:-18])
    return {"z_bar": z, "r_bar": lr, "doi_bar": doi, "dloi72": d72, "r72": r72}


def build(sym: str) -> pl.DataFrame:
    FEAT.mkdir(parents=True, exist_ok=True)
    fr = pl.read_parquet(MODX / f"{sym}_frame.parquet")
    p = pl.read_parquet(MODX / f"{sym}_path.parquet")
    path = {k: p[k].to_numpy() for k in p.columns}
    cms = fr["close_ms"].to_numpy().astype(np.int64)
    cl = fr["close"].to_numpy().astype(float)
    sig = fr["sigma4"].to_numpy().astype(float)
    ev, kn, oi = lake_oi(sym)
    oi_t = oi_at(kn, oi, cms, ev=ev)
    oi_4 = oi_at(kn, oi, cms - 4 * H, ev=ev)
    oi_72 = oi_at(kn, oi, cms - 72 * H, ev=ev)
    cols: dict[str, np.ndarray] = {"close_ms": cms, "oi": oi_t}
    cols |= bar_features(cms, cl, sig, oi_t, oi_4, oi_72)
    cols["pct_doi_90"] = trailing_pct(cms, cols["doi_bar"], 90)
    cols["pct_dloi72_90"] = trailing_pct(cms, cols["dloi72"], 90)
    lq = liq_near(cms, cl, sig, path, oi_t)
    cols |= lq
    for k in [k for k in lq if not k.endswith("_all")]:
        cols[f"pct_{k}"] = trailing_pct(cms, lq[k], 90)
    df = pl.DataFrame(cols)
    df.write_parquet(FEAT / f"{sym}.parquet")
    return df


def recent_liqs(syms: list[str]) -> pl.DataFrame:
    """Hourly recorded liquidation USD by symbol and side (distinct primary keys, known_ts <= AS_OF). Read file by file
    (thousands of small collector parts; one DuckDB scan over all of them exceeds the light-pool memory cap)."""
    root = ROOT / "data" / "lake" / "liquidations" / "venue=bybit"
    cut = int(AS_OF.timestamp() * 1000)
    lo = int(REC_START.timestamp() * 1000)
    parts = []
    for f in sorted(root.glob("year=*/month=*/*.parquet")):
        try:
            x = pl.read_parquet(f, columns=["symbol", "event_ts", "side", "price", "size", "known_ts"])
        except Exception as e:  # noqa: BLE001 - a corrupt collector part is reported and skipped
            print("skip", f.name, type(e).__name__, flush=True)
            continue
        x = x.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ev"), pl.col("known_ts").dt.epoch("ms").alias("kn"))
        x = x.filter(pl.col("symbol").is_in(syms) & (pl.col("kn") <= cut) & (pl.col("ev") >= lo))
        if x.height:
            parts.append(x.select("symbol", "ev", "side", "price", "size"))
    d = pl.concat(parts).unique(subset=["symbol", "ev", "side", "price", "size"])
    d = d.with_columns((pl.col("price") * pl.col("size")).alias("usd"), (pl.col("ev") // H * H).alias("hms"))
    return d.group_by("symbol", "hms").agg(pl.col("usd").filter(pl.col("side") == "long").sum().alias("liq_long_usd"),
                                          pl.col("usd").filter(pl.col("side") == "short").sum().alias("liq_short_usd"),
                                          pl.len().cast(pl.Int64).alias("liq_n"))


def recent(sym: str, lh: pl.DataFrame) -> pl.DataFrame:
    """Hourly flow_1m depth within 100 bp and traded notional joined to the recorded liquidations, from REC_START."""
    from ai_trader.storage.lake import Lake

    RECENT.mkdir(parents=True, exist_ok=True)
    lk = Lake()
    lk.con.execute("SET memory_limit = '300MB'")
    lk.con.execute("SET threads = 1")
    fl = lk.read_asof("flow_1m", AS_OF, symbols=[sym], start=REC_START, filters={"venue": "bybit", "category": "linear"},
                      columns=["event_ts", "buy_notional", "sell_notional", "depth_bid_100", "depth_ask_100", "book_cov", "close"])
    hr = pl.col("event_ts").dt.truncate("1h").alias("hour")
    fh = fl.with_columns(hr).group_by("hour").agg(
        (pl.col("buy_notional").cast(pl.Float64) + pl.col("sell_notional").cast(pl.Float64)).sum().alias("traded_usd"),
        pl.col("depth_bid_100").cast(pl.Float64).mean().alias("depth_bid_100"), pl.col("depth_ask_100").cast(pl.Float64).mean().alias("depth_ask_100"),
        pl.col("book_cov").cast(pl.Float64).mean().alias("book_cov"), pl.len().alias("n_min"), pl.col("close").drop_nulls().last().alias("close_1m"))
    x = lh.filter(pl.col("symbol") == sym).drop("symbol")
    x = x.with_columns(pl.from_epoch(pl.col("hms"), time_unit="ms").dt.replace_time_zone("UTC").cast(fh["hour"].dtype).alias("hour")).drop("hms")
    df = fh.join(x, on="hour", how="full", coalesce=True)
    df = df.sort("hour").with_columns(pl.col("liq_long_usd").fill_null(0.0), pl.col("liq_short_usd").fill_null(0.0), pl.col("liq_n").fill_null(0))
    df.write_parquet(RECENT / f"{sym}.parquet")
    return df


def main(which: str = "feat") -> None:
    lh = recent_liqs(L20) if which == "recent" else None
    for s in L20:
        if which == "recent":
            d = recent(s, lh)
            print(s, d.height, float(d["liq_long_usd"].sum() + d["liq_short_usd"].sum()), flush=True)
        else:
            d = build(s)
            print(s, d.height, int(np.isfinite(d["pct_doi_90"].to_numpy()).sum()), flush=True)


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "feat")
