"""H-AUD-TIERFLAP: does the live tier rule's single spread reading flip the tier against a trailing 15-minute median?

Comparator: crates/at-risk/src/live.rs:240-241 tier_for (first tier whose rank, turnover AND spread conditions hold),
:877-880 (spread = (ask - bid) / mid x 1e4 from the facts' REST book; no tier = TooIlliquid refusal); crates/atx/src/
live.rs:1039-1044 ranks() (venue 24 h turnover rank among Trading USDT linear perps) and facts() (exec-market order book at
the decision); config/risk.yaml:80-83 (rank <= 10 / 50 / any; turnover >= 100M / 20M / 3M; spread <= 3 / 10 / 30 bp).

Decision rows: every 15-minute grid time t (UTC :00 :15 :30 :45) on 2026-11-07 .. 2026-12-28, collected crypto linear perps
(COSTAUD taker files: cls crypto, symbol_type ''), rank and turnover of the previous UTC day (COSTAUD's proxy
data/research/costaud/turnover.parquet, 97.7 % agreement with the venue rule), and the rank / turnover part admitting mid or
illiquid but not liquid (the 'mid and illiquid candidates').
  (a) spread_now  = flow_1m spread_bps (time-weighted) of the minute opening at t - 1 min (the last complete minute)
  (b) spread_med  = median of flow_1m spread_bps over the minutes opening in [t - 15 min, t), >= 12 of 15 present
  flip            = tier_for(rank, turnover, a) != tier_for(rank, turnover, b), 'no tier' counting as a tier
Arms (recorded, no verdict): flips into or out of 'no tier' (a refusal changes); the 3 s arm (COSTAUD's decision-candle
spread spread_dec, the 3 s time-weighted spread ending at t, in place of (a)); per tier boundary.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

COSTAUD = C.ROOT / "data" / "research" / "costaud"
SPLIT = C.ms(2026, 12, 1)
DAY0 = datetime(2026, 11, 7, tzinfo=C.UTC)
END = datetime(2026, 12, 29, tzinfo=C.UTC)
GRID = 15 * 60_000
MIN_MED = 12
BAR = 0.10
LB_BAR = 0.05


def crypto_symbols() -> list[str]:
    out = []
    for f in sorted((COSTAUD / "meas" / "full" / "taker").glob("*.parquet")):
        d = pl.read_parquet(f, columns=["cls", "stype"]).unique()
        if d.height and set(d["cls"].to_list()) == {"crypto"} and set(d["stype"].fill_null("").to_list()) == {""}:
            out.append(f.stem)
    return out


def prev_day_table() -> dict[tuple[str, int], tuple[float, float]]:
    """(symbol, UTC day number) -> (rank, turnover) of the PREVIOUS day (cov_ok days only)."""
    t = pl.read_parquet(COSTAUD / "turnover.parquet", columns=["symbol", "day", "rank", "turnover_ok"]).drop_nulls()
    out = {}
    for s, d, r, tv in t.iter_rows():
        dn = int(datetime.fromisoformat(d).replace(tzinfo=C.UTC).timestamp() * 1000) // C.DAY
        out[(s, dn + 1)] = (float(r), float(tv))
    return out


def read_day(day: datetime, symbols: list[str]) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("flow_1m", C.AS_OF, symbols=symbols, start=day - timedelta(minutes=20), end=day + timedelta(days=1),
                         filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "event_ts", "spread_bps"])
    return d.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("spread_bps").cast(pl.Float64)).filter(
        pl.col("spread_bps").is_not_null() & pl.col("spread_bps").is_not_nan() & (pl.col("spread_bps") >= 0)).unique(["symbol", "ts"]).sort("symbol", "ts")


def day_rows(day: datetime, symbols: list[str], prev: dict) -> pl.DataFrame:
    """Decision rows of one UTC day with spread_now, spread_med (no tier computed here)."""
    d = read_day(day, symbols)
    d0 = int(day.timestamp() * 1000)
    dn = d0 // C.DAY
    grid = np.arange(d0, d0 + C.DAY, GRID, dtype=np.int64)
    rows = []
    for (s,), g in d.group_by(["symbol"]):
        if (s, dn) not in prev:
            continue
        rk, tv = prev[(s, dn)]
        ts, sp = g["ts"].to_numpy(), g["spread_bps"].to_numpy()
        m = dict(zip(ts.tolist(), sp.tolist(), strict=True))
        for t in grid:
            a = m.get(int(t - 60_000))
            win = [m.get(int(t - k * 60_000)) for k in range(1, 16)]
            win = [x for x in win if x is not None]
            if a is None or len(win) < MIN_MED:
                continue
            rows.append((s, int(t), rk, tv, float(a), float(np.median(win)), len(win)))
    return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "t": pl.Int64, "rank": pl.Float64, "turnover": pl.Float64,
                                      "spread_now": pl.Float64, "spread_med": pl.Float64, "n_med": pl.Int64}, orient="row")


def classify(df: pl.DataFrame, now_col: str = "spread_now") -> pl.DataFrame:
    rt = C.tier_rt(df["rank"].to_numpy(), df["turnover"].to_numpy())
    ta = C.tier_for(df["rank"].to_numpy(), df["turnover"].to_numpy(), df[now_col].to_numpy())
    tb = C.tier_for(df["rank"].to_numpy(), df["turnover"].to_numpy(), df["spread_med"].to_numpy())
    return df.with_columns(pl.Series("tier_rt", rt), pl.Series("tier_now", ta), pl.Series("tier_med", tb),
                           pl.Series("part", np.where(df["t"].to_numpy() < SPLIT, "A", "B")),
                           (pl.col("t") // C.DAY).alias("day"))


def population(df: pl.DataFrame) -> pl.DataFrame:
    """Mid and illiquid candidates: the rank / turnover part admits mid or illiquid (tier_rt 1 or 2), not liquid."""
    return df.filter(pl.col("tier_rt").is_in([1, 2]))


def share_stats(df: pl.DataFrame, flag: str = "flip") -> dict:
    """Share of rows with the flag; two-way (symbol, day) cluster-robust SE; one-sided p of share > 0.05 (t, df =
    min(G) - 1) when share > 0.10, else 1; 95 % one-sided bounds."""
    y = df[flag].cast(pl.Float64).to_numpy()
    st = C.cluster2_mean(y, df["symbol"].to_numpy(), df["day"].to_numpy())
    m, se, dfree = st["mean"], st["se"], st["df"]
    from scipy import stats

    ok = math.isfinite(se) and se >= 0 and dfree > 0          # se == 0 (no flip anywhere): the bounds equal the share
    q = float(stats.t.ppf(0.95, dfree)) if ok else float("nan")
    lb, ub = (m - q * se, m + q * se) if ok else (float("nan"), float("nan"))
    p = C.t_sf((m - LB_BAR) / se, dfree) if (ok and se > 0 and m > BAR) else (0.0 if (ok and m > BAR) else 1.0)
    p_norm = C.norm_sf((m - LB_BAR) / se) if (ok and se > 0 and m > BAR) else (0.0 if (ok and m > BAR) else 1.0)
    v = "supports" if (m > BAR and lb > LB_BAR) else ("contradicts" if (ok and ub < BAR) else "inconclusive")
    n_events = int(np.nansum(y))
    G12 = int(len(set(zip(df["symbol"].to_list(), df["day"].to_list(), strict=True))))
    return {**st, "share": m, "lb95": lb, "ub95": ub, "t_q95": q, "p": float(p), "p_normal": float(p_norm), "verdict": v,
            "events": n_events, "symbol_days": G12, "rule_of_three_ub_symbol_days": (3.0 / G12) if (n_events == 0 and G12) else None}


def part_summary(df: pl.DataFrame) -> dict:
    d = df.with_columns((pl.col("tier_now") != pl.col("tier_med")).alias("flip"),
                        ((pl.col("tier_now") == -1) != (pl.col("tier_med") == -1)).alias("flip_none"))
    out = {"rows": d.height, "symbols": int(d["symbol"].n_unique()), "days": int(d["day"].n_unique()),
           "by_tier_rt": {int(k): int(v) for k, v in d.group_by("tier_rt").len().iter_rows()}}
    out["flip"] = share_stats(d, "flip")
    out["flip_none"] = share_stats(d, "flip_none")
    tr = d.group_by("tier_now", "tier_med").len().sort("tier_now", "tier_med")
    out["transitions"] = [{"now": int(a), "med": int(b), "n": int(n)} for a, b, n in tr.iter_rows()]
    out["by_tier_rt_flip"] = {int(k): float(v) for k, v in d.group_by("tier_rt").agg(pl.col("flip").mean()).iter_rows()}
    return out
