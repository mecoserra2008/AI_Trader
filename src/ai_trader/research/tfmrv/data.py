"""TFMRV data (frozen at the premise commit).

Universe: SIGHAR's by1h-new coins (data/research/sighar/design.parquet, grp 'new': by1h coins with no bn1h file, pegged and
TradFi excluded; 571 coins with origins). Listing time per coin = ts - age_days (SIGHAR's listing rule: the earlier of the first
by1h bar and Bybit's launch time; constant per coin in the design).

Per coin, one row per UTC day D (day start ms), all from SIGHAR's frozen builders on the same house frame:
  rv        features.realized.daily_measures' rv of day D (sum of squared 1h log returns; complete 24-bar days only)
  lr        ln of the day's log range ln(max high / min low) (complete days only)
  lqv       ln(1 + the day's quote value), by1h qv summed over the filler-filtered bars of day D
  sigma_1h, har_var, rv24   sighar.data.coin_origins at origin t = D 00:00 UTC (keep_outcome): the house 1h sigma, the per-coin
            HAR print (SIGHAR's arm) and the TARGET rv24 = realised variance of the UTC day starting at t (= day D)
  age       (D - listing) in days
A day-D row's features are known at D + 1 day; its rv24 is the outcome of the origin t = D.
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.tfmrv import common as C

DESIGN = C.ROOT / "data" / "research" / "sighar" / "design.parquet"
PANEL = "panel.parquet"


def universe() -> tuple[list[str], dict[str, int]]:
    d = pl.read_parquet(DESIGN).filter(pl.col("grp") == "new")
    x = d.with_columns((pl.col("ts") - (pl.col("age_days") * C.DAY).round(0).cast(pl.Int64)).alias("lst")).group_by("symbol").agg(pl.col("lst").min())
    lst = dict(zip(x["symbol"].to_list(), x["lst"].to_list()))
    return sorted(lst), lst


def coin_days(sym: str, listing_ms: int) -> pl.DataFrame:
    from ai_trader.features.realized import daily_measures
    from ai_trader.research.sighar import data as SD
    from ai_trader.research.stresscorr.data import read_by1h, valid_bars

    f, _ = SD.by_bars_frame(sym)
    if f.height == 0:
        return pl.DataFrame()
    o, _ = SD.coin_origins(sym, keep_outcome=True, frame=f)
    dm = daily_measures(f.select("event_ts", "open", "high", "low", "close"), "1h").select("date", "rv")
    hl = f.group_by(pl.col("event_ts").dt.date().alias("date")).agg((pl.col("high").max().log() - pl.col("low").min().log()).alias("hl"))
    raw = read_by1h(sym)
    raw = raw.filter(pl.Series(valid_bars(raw)))
    qv = raw.group_by(pl.from_epoch("ts", time_unit="ms").dt.date().alias("date")).agg(pl.col("qv").fill_null(0.0).sum().alias("qv"))
    day = (dm.join(hl, on="date", how="left").join(qv, on="date", how="left")
           .with_columns(pl.col("date").cast(pl.Datetime("ms", "UTC")).dt.epoch("ms").alias("day"))
           .select("day", pl.col("rv").cast(pl.Float64),
                   pl.col("hl").clip(lower_bound=1e-6).log().alias("lr"),
                   (pl.col("qv").fill_null(0.0) + 1.0).log().alias("lqv")))
    og = o.select(pl.col("ts").alias("day"), "sigma_1h", "har_var", "rv24")
    j = day.join(og, on="day", how="full", coalesce=True).sort("day")
    return j.with_columns(pl.lit(sym).alias("symbol"), ((pl.col("day") - listing_ms) / C.DAY).alias("age")).select(
        "symbol", "day", "rv", "lr", "lqv", "sigma_1h", "har_var", "rv24", "age")


def build_panel() -> tuple[pl.DataFrame, list[dict]]:
    coins, lst = universe()
    parts, qa = [], []
    for i, s in enumerate(coins):
        d = coin_days(s, lst[s])
        qa.append({"sym": s, "days": d.height, "rv_days": int(d["rv"].is_not_null().sum()) if d.height else 0,
                   "origins": int(d["rv24"].is_not_null().sum()) if d.height else 0})
        if d.height:
            parts.append(d)
        if i % 100 == 0:
            C.log(f"panel {i}/{len(coins)} {s}: {d.height}")
        gc.collect()
    return pl.concat(parts).sort(["symbol", "day"]), qa


def save_panel(df: pl.DataFrame) -> str:
    p = C.guard(C.OUT / PANEL)
    df.write_parquet(p, compression="zstd", compression_level=10)
    return C.sha_file(p)


def load_panel() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / PANEL)


# ============================================================================ dense per-coin arrays
class Dense:
    """The panel on a dense calendar per coin (one row per coin-day from the coin's first day to its last), in one flat array.

    idx(sym, day) -> flat row. Feature channels X (rv -> ln rv, lr, lqv) are NaN on incomplete days. For a flat row e (window
    end = day D), the origin is t = D + 1 day and its target is rv24 on row e + 1 (same coin)."""

    def __init__(self, df: pl.DataFrame):
        syms = df["symbol"].unique(maintain_order=True).to_list()
        rows, coin, start = [], [], {}
        n = 0
        self.seg = {}
        cols = {k: [] for k in ("day", "rv", "lr", "lqv", "sigma_1h", "har_var", "rv24", "age")}
        for ci, (s, g) in enumerate(df.group_by("symbol", maintain_order=True)):
            s = s[0]
            d0, d1 = int(g["day"].min()), int(g["day"].max())
            days = np.arange(d0, d1 + C.DAY, C.DAY, dtype=np.int64)
            pos = ((g["day"].to_numpy() - d0) // C.DAY).astype(np.int64)
            for k in cols:
                if k == "day":
                    cols[k].append(days)
                    continue
                a = np.full(len(days), np.nan)
                a[pos] = g[k].to_numpy().astype(float)
                if k == "age":
                    lst = float(g["day"][0] / C.DAY - g["age"][0])
                    a = days / C.DAY - lst
                cols[k].append(a)
            coin.append(np.full(len(days), ci, dtype=np.int32))
            start[s] = (n, n + len(days))
            n += len(days)
        self.syms = [s for s in start]
        self.start = start
        self.coin = np.concatenate(coin)
        for k, v in cols.items():
            setattr(self, k, np.concatenate(v))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.lrv = np.where(self.rv > 0, np.log(self.rv), np.nan)
        self.X = np.column_stack([self.lrv, self.lr, self.lqv]).astype(np.float32)
        self.n = n
        # complete-window flags: the WIN days ending at row e all have finite ln rv, lr, lqv and belong to one coin
        ok = np.isfinite(self.X).all(axis=1).astype(np.int64)
        cs = np.concatenate([[0], np.cumsum(ok)])
        e = np.arange(n)
        lo = e - (C.WIN - 1)
        same = np.zeros(n, bool)
        same[C.WIN - 1:] = self.coin[C.WIN - 1:] == self.coin[:n - C.WIN + 1]
        full = np.zeros(n, bool)
        full[lo >= 0] = (cs[e[lo >= 0] + 1] - cs[lo[lo >= 0]]) == C.WIN
        self.win_ok = full & same
        # next row (origin t = day + 1) on the same coin
        nxt = np.zeros(n, bool)
        nxt[:-1] = self.coin[:-1] == self.coin[1:]
        self.has_next = nxt
        self.t_origin = self.day + C.DAY                     # origin of the window ending at row e
        # history length (complete rv days up to and including row e) per coin
        hist = np.zeros(n)
        for s, (a, b) in start.items():
            hist[a:b] = np.cumsum(np.isfinite(self.lrv[a:b]))
        self.hist = hist

    def target_rows(self) -> np.ndarray:
        """Window-end rows e with a complete 30-day window and a next-day row on the same coin."""
        return np.flatnonzero(self.win_ok & self.has_next)

    def har_x(self) -> np.ndarray:
        """Per row e: [ln RV_d, ln mean5 RV, ln mean22 RV] (OSA-PANELHAR-L's log-HAR inputs; NaN unless all 22 days complete)."""
        rv = self.rv
        out = np.full((self.n, 3), np.nan)
        ok = np.isfinite(rv) & (rv > 0)
        r0 = np.where(ok, rv, 0.0)
        c = np.concatenate([[0.0], np.cumsum(r0)])
        k = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
        e = np.arange(self.n)
        for j, w in ((1, 5), (2, 22)):
            lo = e - w + 1
            g = lo >= 0
            m = np.full(self.n, np.nan)
            full = np.zeros(self.n, bool)
            full[g] = (k[e[g] + 1] - k[lo[g]]) == w
            samec = np.zeros(self.n, bool)
            samec[g] = self.coin[e[g]] == self.coin[lo[g]]
            gg = g & full & samec
            m[gg] = (c[e[gg] + 1] - c[lo[gg]]) / w
            out[:, j] = np.log(m)
        out[:, 0] = np.where(ok, np.log(np.where(ok, rv, 1.0)), np.nan)
        out[~np.isfinite(out).all(axis=1)] = np.nan
        return out
