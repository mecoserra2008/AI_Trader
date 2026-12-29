"""H-REP-RV4-XV: H-RV4's spike-reversion rule on a new pair type, the Bybit-Binance perp log-price spread at 5m closes.

Spread b = ln(P_bybit) - ln(P_binance) at each 5m close (the same perp on two venues), with a stale-print guard: the Bybit
5m bar has volume > 0 AND the Binance minute that closes the bar has volume > 0; otherwise b is missing. RV4's rule rescaled
to the 5m clock (untested2.flow3s.rv4: 1 day trailing window, half-window minimum, |z| >= 3, events more than 60 min apart,
the excursion's share closed after 60 min): trailing mean / sd over the previous 288 bars (min 144 valid,
untested2.flow3s.roll_stats); event i if |z_i| >= 3 and sd > 0 and i - last_event > 12 bars (last_event updated at every
accepted flag, as RV4); R = (b_i - b_{i+12}) / (b_i - mu_i), needs b_{i+12} valid. Per pair and segment: median R over the
pair's events (pairs with >= 10 events); test: one-sample t of (median - 0.5) over pairs, one-sided (H1 > 0).

Bybit: data/research/dcx/raw/k5 (Bybit v5 5m klines, 778 USDT perps, 2024-12-01 .. 2026-12-18 20:55). Binance:
data/research/relx/binance_klines_1m (the minute bar opening at close - 1 min). The lake's 5m bars hold BTCUSDT only, so the
ideation's source is replaced (premise). Segments by event time: llm_in_sample < 2026-07-01 <= clean_holdout.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name repl_rv4 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.rv4xv
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.repl import common as C

B5 = 300_000
W, WMIN, SEP, HZ, ZK = 288, 144, 12, 12, 3.0
START, END = C.ms(2024, 12, 1), C.ms(2026, 12, 18, 21)


def universe() -> list[str]:
    from ai_trader.research.life.data import tradfi_symbols

    tf = tradfi_symbols()
    by = {p.stem for p in C.DCX5.glob("*.parquet")}
    return sorted(s for s in by if (C.BNK / s).is_dir() and s not in tf)


def spread(sym: str, guard: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """5m grid (bar open ms) and b on it (NaN where either venue is missing, or stale under the guard)."""
    from ai_trader.research.relx_data import prices_f64

    by = pl.read_parquet(C.DCX5 / f"{sym}.parquet", columns=["ts", "close", "volume"]).sort("ts").unique("ts", keep="last")
    parts = []
    for f in sorted((C.BNK / sym).glob("*.parquet")):
        if int(f.stem) < 2024:
            continue
        k = pl.scan_parquet(f).filter((pl.col("ts") % B5) == (B5 - C.MIN)).select("ts", "px_exp", "close", "volume").collect()
        parts.append(prices_f64(k).select((pl.col("ts") - (B5 - C.MIN)).alias("ts"), pl.col("close").alias("cbn"), pl.col("volume").alias("vbn")))
    if not parts:
        return np.array([], np.int64), np.array([])
    bn = pl.concat(parts).unique("ts", keep="last")
    g = pl.DataFrame({"ts": np.arange(START, END, B5, dtype=np.int64)})
    d = g.join(by, on="ts", how="left").join(bn, on="ts", how="left").sort("ts")
    cb, cn = d["close"].to_numpy().astype(float), d["cbn"].to_numpy().astype(float)
    ok = np.isfinite(cb) & np.isfinite(cn) & (cb > 0) & (cn > 0)
    if guard:
        ok &= (np.nan_to_num(d["volume"].to_numpy().astype(float)) > 0) & (np.nan_to_num(d["vbn"].to_numpy().astype(float)) > 0)
    b = np.full(len(cb), np.nan)
    b[ok] = np.log(cb[ok]) - np.log(cn[ok])
    return d["ts"].to_numpy().astype(np.int64), b


def events_of(ts: np.ndarray, b: np.ndarray) -> list[dict]:
    from ai_trader.research.untested2.flow3s import roll_stats

    mu, sd = roll_stats(b, W, WMIN)
    with np.errstate(all="ignore"):
        z = (b - mu) / sd
    flag = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= ZK) & (sd > 0))
    out, last, n = [], -10**9, len(b)
    for i in flag:
        if i - last <= SEP:
            continue
        last = i
        j = i + HZ
        if j >= n or not np.isfinite(b[j]):
            continue
        exc = b[i] - mu[i]
        path = b[i + 1:j + 1]
        best = np.nanmax((b[i] - path) / exc) if np.isfinite(path).any() else np.nan
        out.append({"ms": int(ts[i]), "z": float(z[i]), "R": float((b[i] - b[j]) / exc), "R_best": float(best), "exc_bp": float(1e4 * exc)})
    return out


def pair_test(E: pl.DataFrame) -> dict:
    g = E.group_by("pair").agg(pl.col("R").median().alias("med"), pl.len().alias("n")).filter(pl.col("n") >= 10).sort("pair")
    meds = g["med"].to_numpy()
    if len(meds) >= 2:
        tt = stats.ttest_1samp(meds - 0.5, 0.0)
        t, df = float(tt.statistic), len(meds) - 1
        p_gt, p_lt = float(stats.t.sf(t, df)), float(stats.t.cdf(t, df))
    else:
        t, p_gt, p_lt = float("nan"), float("nan"), float("nan")
    return {"n_pairs": int(len(meds)), "median_over_pairs": float(np.median(meds)) if len(meds) else float("nan"), "t": t, "p_gt": p_gt,
            "p_lt": p_lt, "n_events": E.height, "pooled_median_R": float(E["R"].median()) if E.height else float("nan"),
            "median_exc_bp": float(E["exc_bp"].abs().median()) if E.height else float("nan"),
            "median_best_R": float(E["R_best"].median()) if E.height else float("nan"),
            "share_pairs_med_gt_half": float(np.mean(meds > 0.5)) if len(meds) else float("nan")}


def segtests(E: pl.DataFrame) -> dict:
    from ai_trader.research.untested1.common import nw_t

    out = {}
    for s, f in (("IS", pl.col("ms") < C.CUT), ("HO", pl.col("ms") >= C.CUT)):
        sub = E.filter(f)
        o = pair_test(sub)
        dd = sub.with_columns((pl.col("ms") // C.DAY).alias("d")).group_by("d").agg(pl.col("R").mean()).sort("d")
        o["day_clustered_mean_R"] = nw_t(dd["R"].to_numpy() - 0.5, 5) if dd.height > 10 else None
        out[s] = o
    return out


def run() -> dict:
    from ai_trader.research.repl.repro import gate

    gate(("rv4", "pit"))
    syms = universe()
    ev, ev_ng, cover = [], [], {}
    for s in syms:
        ts, b = spread(s, True)
        if len(ts) == 0:
            continue
        cover[s] = float(np.isfinite(b).mean())
        ev += [{"pair": s, **e} for e in events_of(ts, b)]
        ts2, b2 = spread(s, False)
        ev_ng += [{"pair": s, **e} for e in events_of(ts2, b2)]
        del ts, b, ts2, b2
        gc.collect()
    E, Eng = pl.DataFrame(ev), pl.DataFrame(ev_ng)
    E.write_parquet(C.out("rv4xv_events.parquet"))
    res = {"pairs_built": len(cover), "median_valid_share": float(np.median(list(cover.values()))), "primary": segtests(E),
           "no_guard": segtests(Eng)}
    # descriptive: spikes larger than 10 bp only (beyond typical cross-venue noise)
    res["exc_ge_10bp"] = segtests(E.filter(pl.col("exc_bp").abs() >= 10))
    C.save("rv4xv.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("pairs_built", "median_valid_share", "primary")}), indent=1, default=str))
