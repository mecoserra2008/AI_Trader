"""SVIX / MKOUT day loop over the tick files (one coin, day by day, two days in memory).

Per day D (window [D 08:00, D+1 08:00)) for the instruments any SVIX variant needs (entries on D, exits of D-1 entries):
  exec:  first print per (instrument, aggressor side) at or after D 08:00:05 and 08:01:00 (offset 5 s / 60 s)
  last:  last print per instrument in the window (penalised model exits)
  deliv: mean index of the coin's prints in [D 07:30, D 08:00) (settlement proxy for the D 08:00 expiries)
MKOUT (block MKOUT DEFINITIONS): every print of day D, horizons 1m / 10m / 1h / 1d against the instrument's first print at or
after t + h within h / 2 + 5 min (D and D+1 files), aggregated by (tenor, |delta|, v0 cell, size-top flag).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.svix.extract BTC|ETH
      -> data/research/svix/{exec,last,deliv,mk,mkpair}_<coin>.parquet
"""

from __future__ import annotations

import sys
import time
from collections import deque
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.svix import signals as SG

H = {"1m": 60_000, "10m": 600_000, "1h": 3_600_000, "1d": 86_400_000}
MK_END = date(2026, 12, 25)
SIZE_DAYS = 30


def v0_cells(coin: str) -> tuple[np.ndarray, np.ndarray]:
    """(4h bar close ms, v0 cell 1..9 or 0) for the coin's USDT perp; point in time (causal labeller)."""
    from ai_trader.research import regimes
    from ai_trader.research.frame import market_frame

    f = market_frame(f"{coin}USDT", "4h", datetime(2026, 12, 27, 12, tzinfo=UTC), funding=False, oi=False,
                     start=datetime(2023, 1, 1, tzinfo=UTC))
    lab = regimes.label(f, bar_hours=4.0)
    cts = lab["close_ts"].cast(pl.Datetime("ms", "UTC")).dt.epoch("ms").to_numpy()
    cell = np.array([int(c[1:]) if c else 0 for c in lab["cell"].to_list()], np.int8)
    return cts, cell


def b76_delta(S: np.ndarray, K: np.ndarray, tau: np.ndarray, iv: np.ndarray, cp: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    with np.errstate(all="ignore"):
        v = iv * np.sqrt(np.maximum(tau, 1e-9))
        d1 = (np.log(S / K) + 0.5 * v * v) / v
        return np.where(cp > 0, ndtr(d1), ndtr(d1) - 1.0)


def markouts(d: date, x: pl.DataFrame, nxt: pl.DataFrame, cts: np.ndarray, cell: np.ndarray, thr: float) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-print markouts of day D aggregated by (tb, db, cell, top); paired (m_1d - m_1m) sums by (tb, db)."""
    if x.height == 0:
        return pl.DataFrame(), pl.DataFrame()
    tau = (x["exp_ms"].to_numpy() - x["ts"].to_numpy()) / (365.0 * SG.DAY_MS)
    delta = b76_delta(x["index"].to_numpy(), x["K"].to_numpy(), tau, x["iv"].to_numpy() / 100.0, x["cp"].to_numpy())
    k = np.searchsorted(cts, x["ts"].to_numpy(), side="right") - 1
    cl = np.where(k >= 0, cell[np.maximum(k, 0)], 0)
    b = x.with_columns(pl.Series("tau_d", tau * 365), pl.Series("delta", delta), pl.Series("cell", cl.astype(np.int8)),
                       (pl.col("mark") * pl.col("index")).alias("V"),
                       (pl.col("side") * (pl.col("price") - pl.col("mark")) * pl.col("index")).alias("es"),
                       pl.min_horizontal(0.0003 * pl.col("index"), 0.125 * pl.col("price") * pl.col("index")).alias("fee"))
    b = b.filter(pl.col("delta").is_finite() & (pl.col("tau_d") > 0))
    b = b.with_columns(
        pl.when(pl.col("tau_d") <= 2).then(pl.lit(0)).when(pl.col("tau_d") <= 10).then(pl.lit(1)).when(pl.col("tau_d") <= 45).then(pl.lit(2))
        .otherwise(pl.lit(3)).cast(pl.Int8).alias("tb"),
        pl.when(pl.col("delta").abs() >= 0.40).then(pl.lit(3)).when(pl.col("delta").abs() >= 0.25).then(pl.lit(2))
        .when(pl.col("delta").abs() >= 0.10).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("db"),
        ((pl.col("amount") >= thr).cast(pl.Int8) if np.isfinite(thr) else pl.lit(-1, dtype=pl.Int8)).alias("top"))
    b = b.sort("ts")
    fut = pl.concat([x.select("instrument", "ts", "mark", "index"), nxt.select("instrument", "ts", "mark", "index")]) if nxt.height else x.select("instrument", "ts", "mark", "index")
    fut = fut.select("instrument", pl.col("ts").alias("ts_f"), (pl.col("mark") * pl.col("index")).alias("V_f"), pl.col("index").alias("idx_f")).sort("ts_f")
    for hk, hms in H.items():
        q = b.select("instrument", (pl.col("ts") + hms).alias("tq"))
        j = q.join_asof(fut, left_on="tq", right_on="ts_f", by="instrument", strategy="forward", tolerance=hms // 2 + 300_000, check_sortedness=False)
        m = b["side"] * ((j["V_f"] - b["V"]) - b["delta"] * (j["idx_f"] - b["index"]))
        b = b.with_columns(pl.Series(f"m_{hk}", m.to_numpy()))
    bp = 1e4 / b["index"]
    b = b.with_columns((pl.col("es") * bp).alias("es_bp"), (pl.col("fee") * bp).alias("fee_bp"),
                       *[(pl.col(f"m_{h}") * bp).alias(f"mb_{h}") for h in H])
    parts = []
    for h in H:
        g = b.filter(pl.col(f"mb_{h}").is_finite()).with_columns((pl.col("es_bp") - pl.col(f"mb_{h}")).alias("mk0"))
        g = g.with_columns((pl.col("mk0") - pl.col("fee_bp")).alias("mk"))
        a = g.group_by("tb", "db", "cell", "top").agg(
            pl.len().alias("n"), pl.col("mk").sum().alias("s_mk"), pl.col("mk0").sum().alias("s_mk0"), pl.col("es_bp").sum().alias("s_es"),
            pl.col(f"mb_{h}").sum().alias("s_m"), pl.col("fee_bp").sum().alias("s_fee"), pl.col("amount").sum().alias("s_a"),
            (pl.col("amount") * pl.col("mk")).sum().alias("s_amk"), (pl.col("amount") * pl.col("mk0")).sum().alias("s_amk0"),
            (pl.col("amount") * pl.col("es_bp")).sum().alias("s_aes"), (pl.col("amount") * pl.col(f"mb_{h}")).sum().alias("s_am"))
        parts.append(a.with_columns(pl.lit(h).alias("h")))
    agg = pl.concat(parts).with_columns(pl.lit(d).alias("day"), pl.lit(b.height).alias("n_day"))
    p = b.filter(pl.col("mb_1m").is_finite() & pl.col("mb_1d").is_finite()).group_by("tb", "db").agg(
        pl.len().alias("n"), (pl.col("mb_1d") - pl.col("mb_1m")).sum().alias("s_d"))
    return agg, p.with_columns(pl.lit(d).alias("day"))


def run(coin: str) -> None:
    t0 = time.time()
    need = SG.needed(coin)
    cts, cell = v0_cells(coin)
    ex_rows, last_rows, dl_rows, mk_rows, mp_rows = [], [], [], [], []
    amt_hist: deque = deque(maxlen=SIZE_DAYS)
    d = SG.T0
    cur = SG.ticks_day(coin, d)
    while d <= MK_END:
        nxt = SG.ticks_day(coin, d + timedelta(days=1)) if d < SG.LAST_TICK else pl.DataFrame()
        a8 = SG.ms(d, 8)
        # deliv proxy
        if cur.height:
            w = cur.filter((pl.col("ts") >= a8 - 1_800_000) & (pl.col("ts") < a8))
            if w.height:
                dl_rows.append({"day": d, "deliv": float(w["index"].mean()), "n": w.height})
        # executions for needed instruments
        U = set(need.get(d, set())) | set(need.get(d - timedelta(days=1), set()))
        if U and cur.height:
            win = cur.filter(pl.col("ts") >= a8)
            if nxt.height:
                win = pl.concat([win, nxt.filter(pl.col("ts") < a8 + SG.DAY_MS)])
            win = win.filter(pl.col("instrument").is_in(list(U)))
            for off in (5_000, 60_000):
                f = win.filter(pl.col("ts") >= a8 + off).group_by("instrument", "side").agg(pl.all().sort_by("ts").first())
                ex_rows.append(f.select("instrument", "side", "ts", "price", "mark", "iv", "index", "amount", "exp_ms", "K", "cp")
                               .with_columns(pl.lit(d).alias("day"), pl.lit(off).alias("off")))
            lf = win.group_by("instrument").agg(pl.all().sort_by("ts").last())
            last_rows.append(lf.select("instrument", "ts", "mark", "index").with_columns(pl.lit(d).alias("day")))
        # markouts
        if cur.height:
            thr = float(np.quantile(np.concatenate(list(amt_hist)), 0.8)) if len(amt_hist) >= 5 else float("nan")
            agg, pr = markouts(d, cur, nxt, cts, cell, thr)
            if agg.height:
                mk_rows.append(agg)
                mp_rows.append(pr)
            amt_hist.append(cur["amount"].to_numpy())
        if d.day == 1:
            print(coin, d, f"{time.time() - t0:.0f}s", flush=True)
        cur = nxt
        d += timedelta(days=1)
    SG.OUT.mkdir(parents=True, exist_ok=True)
    pl.concat(ex_rows, how="vertical_relaxed").write_parquet(SG.OUT / f"exec_{coin}.parquet")
    pl.concat(last_rows, how="vertical_relaxed").write_parquet(SG.OUT / f"last_{coin}.parquet")
    pl.DataFrame(dl_rows).write_parquet(SG.OUT / f"deliv_{coin}.parquet")
    pl.concat(mk_rows, how="vertical_relaxed").write_parquet(SG.OUT / f"mk_{coin}.parquet")
    pl.concat(mp_rows, how="vertical_relaxed").write_parquet(SG.OUT / f"mkpair_{coin}.parquet")
    print("done", coin, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:] or ["BTC", "ETH"]:
        run(c)
