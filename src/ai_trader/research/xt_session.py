"""XT stage 2: one CFD session of the depth- and volume-informed TradFi arbitrage study (H-XT-1, 3, 8..14; FIX re-runs 16, 17).

    from ai_trader.research import xt_session as S
    res = S.run_session(live_dir, start_ms, end_ms, sessions, lots, usdc, funding, cfd_source="mcp")

Per pair-session it computes the registered statistics (research/hypotheses_pending/XT.yaml, XT_b.yaml, XT_c.yaml, XT_d.yaml)
and NO verdict: verdicts come only from `aggregate(..., final=True)` once the registered sample has ended.

Inputs (recorder outputs under data/research/xt/live/): bybit_book (L1), bybit_depth (top 10 + full-book VWAP slippage at
1k / 5k / 20k), bybit_trades, and the CFD leg: ctrader_quotes_SAMPLED (MCP, SAMPLED QUOTES) or ctrader_fix/ticks (FIX, TRUE
TICKS). Everything on the local recv_ts clock; 1 s grid (state at the end of each second, quote age <= 5 s); trailing
windows only (point in time). The sampling caveat is attached to every crossing and lead-lag statistic from MCP quotes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ai_trader.research import xt as X

SEED = 20261129
TAKER_BP = 2.75
CFD_COMM_BP, CFD_COMM_SENS_BP = 0.3, 1.0
CFD_WORSE_BP = 1.0
L_S, L_SENS_S = 1.32, 21.2
AGE_MS = 5000
WIN_S = 3600
HORIZONS = (1, 5, 30)
SAMPLING_CAVEAT = ("SAMPLED QUOTES (MCP, 20 req/s round robin): changes that revert within the per-symbol poll interval are "
                   "missed, CFD times are late by up to one interval, crossings shorter than the interval are understated; "
                   "counts are lower bounds and a 'none seen' is not a contradiction")
# arb legs (H-XT-1, 3, 8, 9, 10, 14) and lead-lag legs (H-XT-11, 12, 13 add the proxies)
ARB = [("XAUUSDT", "XAUUSD"), ("XAUTUSDT", "XAUUSD"), ("XAGUSDT", "XAGUSD"), ("QQQUSDT", "QQQ-24"), ("QQQUSDT", "QQQ"),
       ("BZUSDT", "UKBRENT.F"), ("BZUSDT", "BRENT"), ("CLUSDT", "USOIL.F"), ("CLUSDT", "WTI")]
PROXY = [("QQQUSDT", "NAS100"), ("QQQUSDT", "USTEC.F"), ("SPXLUSDT", "US500"), ("SPXLUSDT", "SPX500"), ("SPXLUSDT", "US500.F")]


@dataclass
class Legs:
    grid: pl.DataFrame          # 1 s grid of both legs (live seconds flagged)
    cfd_rows: pl.DataFrame      # raw CFD quote rows (recv_ts, bid, ask, mid)
    by_rows: pl.DataFrame       # raw Bybit L1 rows (recv_ts, bid, ask, mid)


# ------------------------------------------------------------------------------------------------ loading


def read_stream(d: Path, t0: int, t1: int, symbols: list[str] | None = None) -> pl.DataFrame | None:
    fs = sorted(Path(d).glob("date=*/*.parquet"))
    if not fs:
        return None
    lf = pl.concat([pl.scan_parquet(f) for f in fs], how="diagonal_relaxed")
    lf = lf.filter(pl.col("recv_ts").is_between(t0, t1))
    if symbols is not None:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    df = lf.collect()
    return df if df.height else None


def _asof(grid: pl.DataFrame, rows: pl.DataFrame, cols: list[str], prefix: str, age_ms: int = AGE_MS) -> pl.DataFrame:
    r = rows.select(pl.col("recv_ts").alias("t"), *cols).sort("t")
    r = r.rename({c: f"{prefix}{c}" for c in cols}).with_columns(pl.col("t").alias(f"{prefix}t"))
    j = grid.join_asof(r, on="t", strategy="backward")
    return j.with_columns(((pl.col("t") - pl.col(f"{prefix}t")) <= age_ms).fill_null(False).alias(f"{prefix}ok"))


def build_legs(live: Path, bybit: str, cfd: str, t0: int, t1: int, sessions: dict | None, usdc: pl.DataFrame | None,
               cfd_source: str = "mcp") -> Legs | None:
    """1 s grid t = end of each second in [t0, t1) (+ the 60 min warm-up before t0 for trailing windows)."""
    w0 = t0 - WIN_S * 1000
    book = read_stream(live / "bybit_book", w0 - AGE_MS, t1, [bybit])
    if cfd_source == "fix":
        cq = read_stream(live / "ctrader_fix" / "ticks", w0 - AGE_MS, t1, [cfd])
    else:
        cq = read_stream(live / "ctrader_quotes_SAMPLED", w0 - AGE_MS, t1, [cfd])
    if book is None or cq is None:
        return None
    depth = read_stream(live / "bybit_depth", w0 - AGE_MS, t1, [bybit])
    trades = read_stream(live / "bybit_trades", w0 - 1000, t1, [bybit])
    grid = pl.DataFrame({"t": np.arange((w0 // 1000 + 1) * 1000, t1 + 1, 1000, dtype=np.int64)})
    by_rows = book.select("recv_ts", "bid", "ask", "bid_sz", "ask_sz").sort("recv_ts").with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
    cfd_rows = cq.select("recv_ts", "bid", "ask").sort("recv_ts").with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
    g = _asof(grid, by_rows, ["bid", "ask", "bid_sz", "ask_sz"], "by_")
    g = _asof(g, cfd_rows, ["bid", "ask"], "cf_")
    if depth is not None:
        dc = [f"{s}{t}" for s in ("sb", "sa") for t in X.SIZE_TAGS] + [f"{s}{k}{i}" for s in ("b", "a") for k in ("p", "s") for i in range(1, 11)]
        dc = [c for c in dc if c in depth.columns]
        g = _asof(g, depth, dc, "d_")
    else:
        g = g.with_columns(pl.lit(False).alias("d_ok"))
    # Bybit taker flow per second (t-1 s, t]
    if trades is not None and trades.height:
        tf = trades.with_columns(((pl.col("recv_ts") + 999) // 1000 * 1000).alias("t"), (pl.col("price") * pl.col("size")).alias("n"))
        tf = tf.group_by("t").agg(pl.col("n").sum().alias("tk_n"), pl.when(pl.col("side") == "B").then(pl.col("n")).otherwise(-pl.col("n")).sum().alias("tk_s"),
                                  pl.len().alias("tk_k"))
        g = g.join(tf, on="t", how="left")
    else:
        g = g.with_columns(pl.lit(None, pl.Float64).alias("tk_n"), pl.lit(None, pl.Float64).alias("tk_s"), pl.lit(None, pl.UInt32).alias("tk_k"))
    g = g.with_columns(pl.col("tk_n").fill_null(0.0), pl.col("tk_s").fill_null(0.0), pl.col("tk_k").fill_null(0).cast(pl.Int64))
    # USDT basis for USDT-priced legs
    if bybit in X.USDT_PRICED and usdc is not None and usdc.height:
        u = usdc.select(pl.col("ts").alias("t"), pl.col("usdc")).sort("t")
        g = g.join_asof(u, on="t", strategy="backward", tolerance=180_000)
        g = g.with_columns((1e4 * pl.col("usdc").log()).fill_null(strategy="forward").alias("usdt_bp"))
    else:
        g = g.with_columns(pl.lit(0.0).alias("usdt_bp"))
    sess_ok = np.array([X.session_open(int(t) - 500, sessions) for t in g["t"].to_list()]) if sessions else np.ones(g.height, bool)
    g = g.with_columns(pl.Series("in_sess", sess_ok))
    g = g.with_columns((pl.col("by_ok") & pl.col("cf_ok") & pl.col("in_sess") & (pl.col("by_ask") > pl.col("by_bid"))
                        & (pl.col("cf_ask") >= pl.col("cf_bid"))).alias("live"),
                       (pl.col("t") >= t0).alias("in_window"))
    g = g.with_columns((1e4 * ((pl.col("by_bid") + pl.col("by_ask")) / (pl.col("cf_bid") + pl.col("cf_ask"))).log() - pl.col("usdt_bp")).alias("gap"))
    return Legs(g, cfd_rows, by_rows)


# ------------------------------------------------------------------------------------------------ trailing statistics


def trailing(g: pl.DataFrame, col: str, how: str, q: float | None = None, live_only: bool = True, out: str | None = None) -> pl.DataFrame:
    """Trailing 60 min statistic over (t - 60 min, t - 1 s], on live seconds (live_only) -> column `out`."""
    out = out or f"{col}_{how}"
    src = g.with_columns(pl.from_epoch("t", time_unit="ms").alias("_dt"))
    val = pl.when(pl.col("live")).then(pl.col(col)) if live_only else pl.col(col)
    src = src.with_columns(val.alias("_v"))
    sub = src.filter(pl.col("_v").is_not_null())
    if how == "median":
        e = pl.col("_v").rolling_median_by("_dt", window_size="60m", closed="none")
    elif how == "quantile":
        e = pl.col("_v").rolling_quantile_by("_dt", window_size="60m", quantile=q, closed="left")
    elif how == "mean":
        e = pl.col("_v").rolling_mean_by("_dt", window_size="60m", closed="none")
    else:
        raise ValueError(how)
    sub = sub.with_columns(e.alias(out), pl.col("_v").is_not_null().cast(pl.Int64).rolling_sum_by("_dt", window_size="60m", closed="none")
                           .alias(f"{out}_n"))
    res = src.select("t").join(sub.select("t", out, f"{out}_n"), on="t", how="left")
    res = res.with_columns(pl.col(out).forward_fill(), pl.col(f"{out}_n").forward_fill())
    return g.with_columns(res[out], res[f"{out}_n"])


# ------------------------------------------------------------------------------------------------ crossings


def size_prices(g: pl.DataFrame, tag: str) -> pl.DataFrame:
    """Bybit executable bid / ask at size `tag` from the full-book slippage (NaN = not executable within the 50 levels)."""
    if f"d_sb{tag}" not in g.columns:
        return g.with_columns(pl.lit(None, pl.Float64).alias(f"bb_{tag}"), pl.lit(None, pl.Float64).alias(f"ba_{tag}"))
    ok = pl.col("d_ok")
    return g.with_columns(pl.when(ok).then(pl.col("by_bid") * (-pl.col(f"d_sb{tag}").cast(pl.Float64) / 1e4).exp()).alias(f"bb_{tag}"),
                          pl.when(ok).then(pl.col("by_ask") * (pl.col(f"d_sa{tag}").cast(pl.Float64) / 1e4).exp()).alias(f"ba_{tag}"))


def crossing_cols(g: pl.DataFrame, bid: str, ask: str, tag: str) -> pl.DataFrame:
    """Raw x and basis-adjusted y (gross, bp) for Bybit prices (bid, ask) vs the CFD touch; side +1 = sell Bybit / buy CFD."""
    u = pl.col("usdt_bp")
    up = 1e4 * (pl.col(bid) / pl.col("cf_ask")).log() - u            # sell Bybit, buy CFD
    dn = 1e4 * (pl.col("cf_bid") / pl.col(ask)).log() + u            # buy Bybit, sell CFD
    m = pl.col("m")
    return g.with_columns(pl.max_horizontal(up, dn).alias(f"x_{tag}"), pl.max_horizontal(up - m, dn + m).alias(f"y_{tag}"),
                          pl.when((up - m) >= (dn + m)).then(1).otherwise(-1).alias(f"side_{tag}"),
                          (1e4 * (pl.col(ask) / pl.col(bid)).log() + 1e4 * (pl.col("cf_ask") / pl.col("cf_bid")).log()).alias(f"rt_spread_{tag}"))


def episode_stats(t: np.ndarray, crossed: np.ndarray, net: np.ndarray, live_n: int) -> dict[str, Any]:
    eps = []
    i, n = 0, len(t)
    while i < n:
        if crossed[i]:
            j = i
            while j + 1 < n and crossed[j + 1] and t[j + 1] - t[j] == 1000:
                j += 1
            eps.append((i, j))
            i = j + 1
        else:
            i += 1
    dur = np.array([(t[j] - t[i]) / 1000 + 1 for i, j in eps]) if eps else np.array([])
    out = {"episodes": len(eps), "crossed_s": int(crossed.sum())}
    for name, L in (("L", L_S), ("Lsens", L_SENS_S)):
        keep = dur > L
        out[f"f_{name}"] = float(dur[keep].sum() / live_n) if live_n else None
        out[f"episodes_{name}"] = int(keep.sum())
    nets = [float(np.nanmedian(net[i:j + 1])) for (i, j), d in zip(eps, dur, strict=True) if d > L_S]
    out["median_net_bp"] = float(np.median(nets)) if nets else None
    out["dur_p50_s"] = float(np.median(dur)) if len(dur) else None
    out["dur_max_s"] = float(dur.max()) if len(dur) else None
    out["_eps"] = [(int(t[i]), int(t[j]), float(d)) for (i, j), d in zip(eps, dur, strict=True) if d > L_S]
    return out


def crossings(g: pl.DataFrame, lot_usd: float | None, funding_1h_bp: float) -> dict[str, Any]:
    """H-XT-3 / 8 at L1 and H-XT-9 at 1k / 5k / 20k (+ sensitivities) on the live seconds of the window."""
    w = g.filter(pl.col("in_window") & pl.col("live") & pl.col("m").is_not_null())
    res: dict[str, Any] = {"live_s": w.height}
    if not w.height:
        return res
    w = w.with_columns(pl.col("by_bid").alias("bb_L1"), pl.col("by_ask").alias("ba_L1"))
    for tag in ("L1", *X.SIZE_TAGS):
        if tag != "L1":
            w = size_prices(w, tag)
        w = crossing_cols(w, f"bb_{tag}", f"ba_{tag}", tag)
        w = trailing(w.with_columns(pl.lit(True).alias("live")), f"rt_spread_{tag}", "median", out=f"exit_{tag}")
        cells = {}
        for comm, worse, lab in ((CFD_COMM_BP, 0.0, "base"), (CFD_COMM_SENS_BP, 0.0, "comm1bp"), (CFD_COMM_BP, CFD_WORSE_BP, "cfd_worse1bp")):
            hurdle = 2 * TAKER_BP + 2 * comm + 2 * worse + w[f"exit_{tag}"].fill_null(np.nan).to_numpy() + funding_1h_bp
            for kind in ("y", "x"):
                v = w[f"{kind}_{tag}"].to_numpy()
                net = v - hurdle
                ok = np.isfinite(net)
                st = episode_stats(w["t"].to_numpy(), ok & (net > 0), net, w.height)
                st["not_executable_share"] = float((~np.isfinite(v)).mean())
                cells[f"{kind}_{lab}"] = st
        size = float(tag[:-1]) * 1000 if tag != "L1" else None
        res[tag] = {"cells": cells, "primary": (size is None) or (lot_usd is not None and size <= lot_usd),
                    "gross_y_median": float(np.nanmedian(w[f"y_{tag}"].to_numpy())) if w.height else None}
    res["_frame"] = w
    return res


def convergence(w: pl.DataFrame, eps: list[tuple[int, int, float]], tag: str, funding_rate: float, interval_h: float,
                session_end_ms: int, delay_s: int = 2) -> list[dict[str, Any]]:
    """H-XT-10: enter `delay_s` after detection (1.32 s on the 1 s grid -> 2 s) at size-S Bybit price and the CFD touch, exit at
    half of the detection crossing, 60 min, or 5 min before the session end; one position at a time."""
    t = w["t"].to_numpy()
    idx = {int(x): i for i, x in enumerate(t)}
    bb, ba = w[f"bb_{tag}"].to_numpy(), w[f"ba_{tag}"].to_numpy()
    cb, ca = w["cf_bid"].to_numpy(), w["cf_ask"].to_numpy()
    y, side = w[f"y_{tag}"].to_numpy(), w[f"side_{tag}"].to_numpy()
    u = w["usdt_bp"].to_numpy()
    out, busy_until = [], -1
    for t0, _t1, _d in eps:
        if t0 <= busy_until or t0 not in idx:
            continue
        i0 = idx[t0]
        ie = idx.get(t0 + delay_s * 1000)
        if ie is None or not (np.isfinite(bb[ie]) and np.isfinite(ba[ie])):
            continue
        sd, y0 = side[i0], y[i0]
        stop_t = min(t[ie] + 3_600_000, session_end_ms - 300_000)
        ix = ie + 1
        while ix < len(t) and t[ix] < stop_t and not (np.isfinite(y[ix]) and y[ix] <= y0 / 2 and side[ix] == sd):
            ix += 1
        ix = min(ix, len(t) - 1)
        if not (np.isfinite(bb[ix]) and np.isfinite(ba[ix])):
            continue
        if sd == 1:      # sold Bybit at bb, bought CFD at ca; exit: buy Bybit at ba, sell CFD at cb
            gross = 1e4 * (math.log(bb[ie] / ba[ix]) + math.log(cb[ix] / ca[ie])) - (u[ie] - u[ix])
        else:            # bought Bybit at ba, sold CFD at cb; exit: sell Bybit at bb, buy CFD at ca
            gross = 1e4 * (math.log(bb[ix] / ba[ie]) + math.log(cb[ie] / ca[ix])) + (u[ie] - u[ix])
        hold_h = (t[ix] - t[ie]) / 3.6e6
        fees = 2 * TAKER_BP + 2 * CFD_COMM_BP
        fund = abs(funding_rate) * 1e4 * hold_h / interval_h
        out.append({"t_entry": int(t[ie]), "t_exit": int(t[ix]), "side": int(sd), "hold_s": float(hold_h * 3600), "gross_bp": float(gross),
                    "net_bp": float(gross - fees - fund), "exit": "half" if t[ix] < stop_t and ix < len(t) - 1 else "time"})
        busy_until = int(t[ix])
    return out


# ------------------------------------------------------------------------------------------------ events and lead-lag


def _space(times: np.ndarray, gap_ms: int = 5000) -> np.ndarray:
    keep, last = [], -10**18
    for i, x in enumerate(times):
        if x - last >= gap_ms:
            keep.append(i)
            last = x
    return np.array(keep, dtype=int)


def bybit_events(g: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Taker bursts and top-5 imbalance jumps on the 1 s grid (trailing 60 min thresholds over all seconds)."""
    g = trailing(g, "tk_n", "quantile", q=0.99, live_only=False, out="tk_p99")
    ev = {}
    b = g.filter(pl.col("in_window") & (pl.col("tk_n") > 0) & (pl.col("tk_k") >= 2) & (pl.col("tk_n") >= pl.col("tk_p99"))
                 & pl.col("tk_p99").is_not_null() & (pl.col("tk_s") != 0))
    b = b.with_columns(pl.col("tk_s").sign().alias("dir"))
    ev["burst"] = b[_space(b["t"].to_numpy())] if b.height else b
    if "d_bp5" in g.columns:
        bn = sum(pl.col(f"d_bp{i}").fill_null(0) * pl.col(f"d_bs{i}").cast(pl.Float64).fill_null(0) for i in range(1, 6))
        an = sum(pl.col(f"d_ap{i}").fill_null(0) * pl.col(f"d_as{i}").cast(pl.Float64).fill_null(0) for i in range(1, 6))
        g = g.with_columns(pl.when(pl.col("d_ok")).then((bn - an) / (bn + an)).alias("i5"))
        g = g.with_columns((pl.col("i5") - pl.col("i5").shift(1)).abs().alias("di5_abs"), (pl.col("i5") - pl.col("i5").shift(1)).sign().alias("dir"))
        g = trailing(g, "di5_abs", "quantile", q=0.99, live_only=False, out="di5_p99")
        j = g.filter(pl.col("in_window") & pl.col("di5_abs").is_not_null() & (pl.col("di5_abs") >= pl.max_horizontal(pl.lit(0.2), pl.col("di5_p99"))))
        ev["imbalance"] = j[_space(j["t"].to_numpy())] if j.height else j
    return ev


def thin_flag(g: pl.DataFrame) -> pl.DataFrame:
    """Depth within 10 bp of the mid on both sides (USD, from the stored top 10 levels) below its trailing 60 min p10."""
    if "d_bp1" not in g.columns:
        return g.with_columns(pl.lit(None, pl.Boolean).alias("thin"))
    mid = (pl.col("by_bid") + pl.col("by_ask")) / 2
    dep = sum(pl.when(pl.col(f"d_{s}p{i}").is_not_null() & ((pl.col(f"d_{s}p{i}") / mid - 1).abs() <= 1e-3))
              .then(pl.col(f"d_{s}p{i}") * pl.col(f"d_{s}s{i}").cast(pl.Float64)).otherwise(0.0) for s in ("b", "a") for i in range(1, 11))
    g = g.with_columns(pl.when(pl.col("d_ok")).then(dep).alias("dep10"))
    g = trailing(g, "dep10", "quantile", q=0.10, live_only=False, out="dep10_p10")
    return g.with_columns((pl.col("dep10") < pl.col("dep10_p10")).alias("thin"))


def responses(ev_t: np.ndarray, ev_dir: np.ndarray, rows: pl.DataFrame, horizons=HORIZONS) -> dict[str, np.ndarray]:
    """Signed log-mid response (bp) of a quote stream `rows` (recv_ts, mid) at t + h, and the sign agreement of its first mid
    change within (t, t + 5 s] (NaN when none)."""
    rt, mid = rows["recv_ts"].to_numpy(), rows["mid"].to_numpy()
    out = {}
    i0 = np.searchsorted(rt, ev_t, side="right") - 1
    m0 = np.where(i0 >= 0, mid[np.clip(i0, 0, None)], np.nan)
    for h in horizons:
        ih = np.searchsorted(rt, ev_t + h * 1000, side="right") - 1
        mh = np.where(ih >= 0, mid[np.clip(ih, 0, None)], np.nan)
        out[f"r{h}"] = ev_dir * 1e4 * np.log(mh / m0)
    agree = np.full(len(ev_t), np.nan)
    for k, (t, d) in enumerate(zip(ev_t, ev_dir, strict=True)):
        j = i0[k] + 1
        while j < len(rt) and rt[j] <= t + 5000:
            if mid[j] != m0[k]:
                agree[k] = float(np.sign(mid[j] - m0[k]) == d)
                break
            j += 1
    out["agree"] = agree
    return out


def placebo_times(live_t: np.ndarray, ev_t: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if not len(live_t):
        return live_t
    bad = np.zeros(len(live_t), bool)
    for t in ev_t:
        lo, hi = np.searchsorted(live_t, [t - 10_000, t + 10_000])
        bad[lo:hi] = True
    pool = live_t[~bad]
    if not len(pool):
        return pool
    return np.sort(rng.choice(pool, size=min(len(pool), k), replace=len(pool) < k))


def _summ(d: dict[str, np.ndarray]) -> dict[str, Any]:
    o = {"n": int(len(d["r5"]))}
    for k, v in d.items():
        f = v[np.isfinite(v)]
        o[f"{k}_sum"], o[f"{k}_n"] = float(f.sum()), int(len(f))
        o[f"{k}_mean"] = float(f.mean()) if len(f) else None
    return o


def lead_lag(legs: Legs, seed: int) -> dict[str, Any]:
    g = legs.grid
    live_t = g.filter(pl.col("in_window") & pl.col("live"))["t"].to_numpy()
    res: dict[str, Any] = {}
    evs = bybit_events(g)
    livemask = set(live_t.tolist())
    for name, ev in evs.items():
        e = ev.filter(pl.col("t").is_in(list(livemask))) if ev.height else ev
        et, ed = e["t"].to_numpy(), e["dir"].to_numpy().astype(float) if e.height else np.array([])
        r = responses(et, ed, legs.cfd_rows)
        pt = placebo_times(live_t, et, 5 * len(et), seed)
        rng = np.random.default_rng(seed + 1)
        p = responses(pt, rng.choice([-1.0, 1.0], size=len(pt)), legs.cfd_rows) if len(pt) else {k: np.array([]) for k in r}
        res[f"bybit_{name}_to_cfd"] = {"events": _summ(r), "placebo": _summ(p)}
    # H-XT-13: CFD moves -> Bybit mid and Bybit taker flow
    c = legs.cfd_rows.with_columns((1e4 * (pl.col("mid") / pl.col("mid").shift(1)).log()).alias("dm"),
                                   (1e4 * (pl.col("ask") / pl.col("bid")).log()).alias("spr"))
    sp = float(np.nanmedian(c["spr"].to_numpy())) if c.height else np.nan
    thr = max(0.5, 0.5 * sp) if np.isfinite(sp) else 0.5
    c = c.filter(pl.col("dm").abs() >= thr)
    ct = c["recv_ts"].to_numpy()
    in_live = np.isin((ct + 999) // 1000 * 1000, live_t)
    ct, cd = ct[in_live], np.sign(c["dm"].to_numpy()[in_live])
    keep = _space(ct)
    ct, cd = ct[keep] if len(keep) else ct, cd[keep] if len(keep) else cd
    rb = responses(ct, cd, legs.by_rows)
    tk = g.select("t", "tk_s", "tk_n")
    tks = np.concatenate([[0.0], np.cumsum(tk["tk_s"].to_numpy())])
    tkn = np.concatenate([[0.0], np.cumsum(tk["tk_n"].to_numpy())])
    tt = tk["t"].to_numpy()

    def flow(times: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        a = np.searchsorted(tt, times, side="right")
        b = np.searchsorted(tt, times + 5000, side="right")
        lo = np.searchsorted(tt, times - WIN_S * 1000, side="right")
        mean5 = (tkn[a] - tkn[lo]) / np.maximum(1, (a - lo)) * 5
        return np.where(mean5 > 0, dirs * (tks[b] - tks[a]) / mean5, np.nan)

    rb["flow"] = flow(ct, cd)
    pt = placebo_times(live_t, ct, 5 * len(ct), seed + 2)
    rng = np.random.default_rng(seed + 3)
    pdir = rng.choice([-1.0, 1.0], size=len(pt))
    pb = responses(pt, pdir, legs.by_rows) if len(pt) else {k: np.array([]) for k in rb if k != "flow"}
    pb["flow"] = flow(pt, pdir) if len(pt) else np.array([])
    res["cfd_to_bybit"] = {"threshold_bp": thr, "events": _summ(rb), "placebo": _summ(pb)}
    # Hayashi-Yoshida on the raw quotes inside live seconds (lag > 0: Bybit leads)
    b = legs.by_rows.filter(pl.col("recv_ts").is_between(int(live_t.min()) - 1000, int(live_t.max()))) if len(live_t) else legs.by_rows.head(0)
    cr = legs.cfd_rows.filter(pl.col("recv_ts").is_between(int(live_t.min()) - 1000, int(live_t.max()))) if len(live_t) else legs.cfd_rows.head(0)
    if b.height > 10 and cr.height > 10:
        lags = list(range(-10_000, 10_001, 250))
        rho = X.hy_xcorr(b["recv_ts"].to_numpy(), b["mid"].to_numpy(), cr["recv_ts"].to_numpy(), cr["mid"].to_numpy(), lags)
        k = int(np.nanargmax(np.abs(rho))) if np.isfinite(rho).any() else None
        res["hy"] = {"lags_ms": lags, "rho": [None if not np.isfinite(x) else round(float(x), 4) for x in rho],
                     "peak_lag_ms": lags[k] if k is not None else None, "peak_rho": float(rho[k]) if k is not None else None}
    return res, evs


def clustering(w: pl.DataFrame, evs: dict[str, pl.DataFrame]) -> dict[str, Any]:
    """H-XT-14 on the crossing frame `w` (live window seconds with y_L1 / thin / slippage)."""
    if not w.height:
        return {}
    bt = evs.get("burst")
    burst_t = bt["t"].to_numpy() if bt is not None and bt.height else np.array([], dtype=np.int64)
    t = w["t"].to_numpy()
    near = np.zeros(len(t), bool)
    for x in burst_t:
        lo, hi = np.searchsorted(t, [x - 5000, x + 5001])
        near[lo:hi] = True
    thin = w["thin"].fill_null(False).to_numpy() if "thin" in w.columns else np.zeros(len(t), bool)
    state = near | thin
    cross = np.nan_to_num(w["y_L1"].to_numpy(), nan=-1) > 0
    slip = ((w["d_sb5k"].cast(pl.Float64) + w["d_sa5k"].cast(pl.Float64)) / 2).to_numpy() if "d_sb5k" in w.columns else np.full(len(t), np.nan)
    return {"cross_s": int(cross.sum()), "live_s": int(len(t)), "state_and_cross": int((state & cross).sum()), "state_s": int(state.sum()),
            "episodes_gross_L1": int(((cross[1:] & ~cross[:-1]).sum()) + (1 if len(cross) and cross[0] else 0)),
            "slip5k_median_cross": float(np.nanmedian(slip[cross])) if cross.any() and np.isfinite(slip[cross]).any() else None,
            "slip5k_median_all": float(np.nanmedian(slip)) if np.isfinite(slip).any() else None,
            "R": float(((state & cross).sum() / cross.sum()) / (state.sum() / len(t))) if cross.any() and state.any() else None}


def stationarity(w: pl.DataFrame) -> dict[str, Any]:
    """H-XT-1 per pair-day: ADF (constant, AIC lags <= 30), KPSS (level), AR(1) half-life of the 1 s gap."""
    from statsmodels.tsa.stattools import adfuller, kpss

    x = w["gap"].to_numpy()
    x = x[np.isfinite(x)]
    if len(x) < 600:
        return {"n": int(len(x))}
    xs = x[:: max(1, len(x) // 20000)]          # ADF / KPSS on at most ~20k points (thinned evenly) for speed
    adf_p = float(adfuller(xs, maxlag=30, autolag="AIC", result_object=False)[1])
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_p = float(kpss(xs, regression="c", nlags="auto")[1])
    a, b = x[:-1] - x[:-1].mean(), x[1:] - x[1:].mean()
    phi = float((a * b).sum() / (a * a).sum())
    hl = math.log(0.5) / math.log(phi) if 0 < phi < 1 else None
    return {"n": int(len(x)), "thinned_to": int(len(xs)), "adf_p": adf_p, "kpss_p": kpss_p, "phi": phi, "half_life_s": hl,
            "pass": bool(adf_p < 0.05 and kpss_p >= 0.05 and hl is not None and hl < 300),
            "gap_median": float(np.median(x)), "gap_iqr": [float(np.percentile(x, 25)), float(np.percentile(x, 75))]}


# ------------------------------------------------------------------------------------------------ one session


def run_session(live: Path, t0: int, t1: int, sessions: dict[str, dict], lots_usd: dict[str, float], usdc: pl.DataFrame | None,
                funding: dict[str, tuple[float, float]], cfd_source: str = "mcp", pairs: list[tuple[str, str]] | None = None,
                seed: int = SEED) -> dict[str, Any]:
    """All registered per-pair-session statistics for [t0, t1). funding = {bybit: (last rate, interval h)}; lots_usd = 1 lot
    notional of each CFD (primary-cell rule of H-XT-9). Returns a JSON-able dict; per-event rows under '_events'."""
    out: dict[str, Any] = {"window_ms": [t0, t1], "cfd_source": cfd_source,
                           "caveat": SAMPLING_CAVEAT if cfd_source == "mcp" else "TRUE TICKS (FIX)", "pairs": {}}
    events_rows = []
    trades_rows = []
    for k, (by, ct) in enumerate(pairs or (ARB + PROXY)):
        legs = build_legs(live, by, ct, t0, t1, sessions.get(ct), usdc, cfd_source)
        key = f"{by}/{ct}"
        w = None
        if legs is None:
            out["pairs"][key] = {"status": "no data (one leg missing)"}
            continue
        g = trailing(legs.grid, "gap", "median", out="m")
        g = g.with_columns(pl.when(pl.col("m_n") >= 1800).then(pl.col("m")).alias("m"))      # >= 30 min of live seconds in the window
        g = thin_flag(g)
        legs.grid = g
        live_s = int(g.filter(pl.col("in_window") & pl.col("live")).height)
        rec: dict[str, Any] = {"role": "arb" if (by, ct) in ARB else "proxy", "live_s": live_s, "qualifies": live_s >= 4 * 3600}
        fr, ih = funding.get(by, (0.0, 8.0))
        if (by, ct) in ARB and live_s:
            cr = crossings(g, lots_usd.get(ct), abs(fr) * 1e4 / ih)
            w = cr.pop("_frame", None)
            conv = {}
            for tag in X.SIZE_TAGS + ("L1",):
                if tag in cr:
                    eps = cr[tag]["cells"]["y_base"].get("_eps", [])
                    tr = convergence(w, eps, tag, fr, ih, t1) if w is not None else []
                    conv[tag] = {"n": len(tr), "net_sum": float(sum(x["net_bp"] for x in tr)), "net_mean": float(np.mean([x["net_bp"] for x in tr])) if tr else None}
                    trades_rows += [{"pair": key, "size": tag, **x} for x in tr]
            for tag in cr:
                if isinstance(cr[tag], dict) and "cells" in cr[tag]:
                    for c in cr[tag]["cells"].values():
                        c.pop("_eps", None)
            rec["crossings"] = cr
            rec["convergence"] = conv
            rec["stationarity"] = stationarity(g.filter(pl.col("in_window") & pl.col("live")))
        if live_s:
            ll, evs = lead_lag(legs, seed + k)
            rec["lead_lag"] = ll
            if w is not None:
                rec["clustering"] = clustering(w, evs)
            for name, ev in evs.items():
                for t, d in zip(ev["t"].to_list(), ev["dir"].to_list(), strict=True):
                    events_rows.append({"pair": key, "kind": name, "t": int(t), "dir": float(d)})
        out["pairs"][key] = rec
    out["_events"] = events_rows
    out["_trades"] = trades_rows
    return out


# ------------------------------------------------------------------------------------------------ aggregate (end of sample)


def cluster_boot(num: np.ndarray, den: np.ndarray, B: int = 4000, seed: int = SEED) -> tuple[float, float, float]:
    """Ratio-of-sums mean over clusters and its percentile 95% CI (clusters resampled with replacement)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() <= 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    ds = den[idx].sum(1)
    est = np.where(ds > 0, num[idx].sum(1) / np.where(ds > 0, ds, 1), np.nan)
    return float(num.sum() / den.sum()), float(np.nanpercentile(est, 2.5)), float(np.nanpercentile(est, 97.5))
