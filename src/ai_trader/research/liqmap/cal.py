"""H-AUD-LQMAP-CAL (primary) and H-AUD-LQMAP-NET: the printed geometry liq_map against what is liquidated when price
trades into a printed bin.

EVENT (frozen): a printed top-3 bin (long below / short above) of an archived geometry.json snapshot whose price range the
symbol's flow_1m minute path first enters within 60 min after the snapshot (minutes floor(as_of) + 1 .. + 60; long: minute
low <= centre x exp(step / 2); short: minute high >= centre x exp(-step / 2); step = ln 1.0025). One event per (symbol,
side, absolute bin round(ln centre / step), UTC day of the touch): the earliest touch, est_usd from the latest snapshot
before it that printed the bin. ELIGIBLE iff every minute of [touch, touch + 15) is covered (COVERAGE RULE).
REALISED = same-side deduplicated liquidation USD of the symbol with event_ts in [touch, touch + 15 min).
UNIT: x = ln((1 + realised / 1000) / (1 + est / 1000)).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C
from . import data as D

EVENTS = "cal_events.parquet"


# ============================================================================ events (no outcomes)
def symbol_events(sym: str, mp: pl.DataFrame, fm: pl.DataFrame, cov_min: np.ndarray) -> list[dict]:
    """Candidate touches of one symbol's printed bins, deduplicated per (side, absolute bin, touch day)."""
    if mp.height == 0 or fm.height == 0:
        return []
    m = fm["minute"].to_numpy().astype(np.int64)
    hi = fm["high"].fill_null(np.nan).to_numpy().astype(float)
    lo = fm["low"].fill_null(np.nan).to_numpy().astype(float)
    cov = set(cov_min.tolist())
    cand: dict[tuple, dict] = {}
    for snap, price, side, rank, center, est, dist in zip(mp["snap"].to_list(), mp["price"].to_list(), mp["side"].to_list(),
                                                          mp["rank"].to_list(), mp["center"].to_list(), mp["est"].to_list(),
                                                          mp["dist_pct"].to_list(), strict=True):
        a = snap // C.MIN + 1
        i0, i1 = np.searchsorted(m, a), np.searchsorted(m, a + C.SNAP_HORIZON_MIN)
        if i1 <= i0:
            continue
        if side == "long":
            hit = np.flatnonzero(lo[i0:i1] <= center * math.exp(C.STEP / 2))
        else:
            hit = np.flatnonzero(hi[i0:i1] >= center * math.exp(-C.STEP / 2))
        if len(hit) == 0:
            continue
        t = int(m[i0 + hit[0]])
        kabs = int(round(math.log(center) / C.STEP))
        key = (side, kabs, (t * C.MIN) // C.DAY)
        old = cand.get(key)
        if old is None or t < old["touch"] or (t == old["touch"] and snap > old["snap"]):
            ok = all((t + j) in cov for j in range(C.REAL_WIN_MIN))
            cand[key] = {"symbol": sym, "side": side, "kabs": kabs, "touch": t, "snap": int(snap), "price": float(price), "rank": int(rank),
                         "center": float(center), "est": float(est), "dist_pct": None if dist is None else float(dist),
                         "lag_min": int(t - snap // C.MIN), "covered": bool(ok)}
    return list(cand.values())


def build_events(force: bool = False) -> pl.DataFrame:
    p = C.OUT / EVENTS
    if p.is_file() and not force:
        return pl.read_parquet(p)
    mp_all = D.maps().filter(pl.col("snap") < C.AS_OF - (C.SNAP_HORIZON_MIN + C.REAL_WIN_MIN) * C.MIN)
    hours = D.covered_hours()
    fsyms = set(D.flow_symbols())
    rows, turn = [], {}
    for sym in sorted(set(mp_all["symbol"].unique().to_list()) & fsyms):
        fm = D.flow_minutes(sym)
        cm = D.covered_minutes(fm, hours)
        rows += symbol_events(sym, mp_all.filter(pl.col("symbol") == sym), fm, cm)
        n = fm["notional"].fill_null(0.0).to_numpy()
        turn[sym] = float(n.mean()) if len(n) else 0.0
    ev = pl.DataFrame(rows, infer_schema_length=None)
    if ev.height:
        ev = ev.with_columns((pl.col("touch") * C.MIN // C.DAY).alias("day"),
                             pl.Series("part", C.part_of(ev["touch"].to_numpy() * C.MIN, C.SNAP_PARTS)),
                             pl.col("symbol").replace_strict(turn, default=0.0).alias("turnover"))
    ev.write_parquet(C.out(EVENTS))
    return ev


def attach_realised(ev: pl.DataFrame, liq: pl.DataFrame | None = None) -> pl.DataFrame:
    """REALISED per event: same-side deduplicated print USD in [touch, touch + 15 min)."""
    liq = D.liq_prints() if liq is None else liq
    out = []
    for (sym, side), g in ev.group_by(["symbol", "side"]):
        lq = liq.filter((pl.col("symbol") == sym) & (pl.col("side") == side)).sort("ts")
        ts, cu = lq["ts"].to_numpy().astype(np.int64), np.r_[0.0, np.cumsum(lq["usd"].to_numpy())]
        a = g["touch"].to_numpy().astype(np.int64) * C.MIN
        b = a + C.REAL_WIN_MIN * C.MIN
        r = cu[np.searchsorted(ts, b, "left")] - cu[np.searchsorted(ts, a, "left")]
        out.append(g.with_columns(pl.Series("realised", r)))
    return pl.concat(out).sort("touch", "symbol") if out else ev.with_columns(pl.lit(0.0).alias("realised"))


# ============================================================================ CAL statistic
def cal_stats(x: np.ndarray, day: np.ndarray, real: np.ndarray, est: np.ndarray, thr: float = C.CAL_THR) -> dict:
    """Median of x with the day-bootstrap 5th / 95th percentiles; pass iff ub95 < thr, fail iff lb95 > thr; p = share of
    draws >= thr (floor 1 / 2001); analytic companion = sign test with the day design effect. Descriptive: ratio of sums."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return {"n": n, "median": None, "lb95": None, "ub95": None, "p": 1.0, "pass": False, "fail": False, "analytic": {"p": None},
                "note": "fewer than 10 events"}
    dr = C.boot_median(x, day)
    lb, ub = C.q05_q95(dr)
    rs = C.boot_ratio(real, est, day)
    rlb, rub = C.q05_q95(rs)
    return {"n": n, "days": int(len(np.unique(day))), "median": float(np.median(x)), "median_ratio": float(math.exp(np.median(x))),
            "lb95": lb, "ub95": ub, "p": C.p_ge(dr, thr), "pass": bool(ub is not None and ub < thr), "fail": bool(lb is not None and lb > thr),
            "analytic": C.sign_test_de(x, day, thr), "share_realised_zero": float(np.mean(np.asarray(real) <= 0)),
            "ratio_of_sums": float(np.sum(real) / max(np.sum(est), 1e-9)), "ratio_of_sums_q05_q95": [rlb, rub],
            "q25_q75": [float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75))]}


def dist_bucket(d) -> str:
    d = abs(d) if d is not None else 99.0
    return "<2%" if d < 2 else "2-5%" if d <= 5 else ">5%"


# ============================================================================ NET: the netted replay
def replay(b1h: pl.DataFrame, oi: pl.DataFrame, as_of: datetime, price: float, *, net: bool, days: int = 7,
           leverage=(10.0, 25.0, 50.0), mmr: float = 0.005) -> tuple[dict[int, float], dict[int, float]] | None:
    """geometry.liq_map's bins (relative index k -> USD), copied from geometry.py:195-228; net=True multiplies every
    position opened before an hour with an OI decrease by OI_end / OI_start of that hour (pro rata on the total OI)."""
    from ai_trader.desk.public import closed

    b = closed(b1h, as_of).filter(pl.col("event_ts") >= as_of - timedelta(days=days))
    o = oi.filter((pl.col("event_ts") <= as_of) & (pl.col("known_ts") <= as_of)).sort("event_ts")
    if b.height < 24 or o.height < 24 or not price:
        return None
    om = dict(zip(o["event_ts"].to_list(), o["oi"].to_list(), strict=True))
    ev = b["event_ts"].to_list()
    h, lo, c = b["high"].to_numpy(), b["low"].to_numpy(), b["close"].to_numpy()
    tp = (h + lo + c) / 3
    hi_after = np.r_[np.maximum.accumulate(h[::-1])[::-1][1:], -np.inf]
    lo_after = np.r_[np.minimum.accumulate(lo[::-1])[::-1][1:], np.inf]
    n = len(ev)
    fac = np.ones(n)
    for j, t in enumerate(ev):
        a, z = om.get(t), om.get(t + timedelta(hours=1))
        if a is not None and z is not None and z < a and a > 0:
            fac[j] = z / a
    surv = np.r_[np.cumprod(fac[::-1])[::-1][1:], 1.0] if net else np.ones(n)   # product over later hours j > i
    w = 1.0 / len(leverage)
    longs: dict[int, float] = {}
    shorts: dict[int, float] = {}
    step = math.log1p(0.0025)
    for i, t in enumerate(ev):
        a, z = om.get(t), om.get(t + timedelta(hours=1))
        if a is None or z is None or z <= a:
            continue
        usd = (z - a) * tp[i] * surv[i]
        for L in leverage:
            pl_ = tp[i] * (1 - 1 / L + mmr)
            ps_ = tp[i] * (1 + 1 / L - mmr)
            if lo_after[i] > pl_ and pl_ < price:
                k = math.floor(math.log(pl_ / price) / step)
                longs[k] = longs.get(k, 0.0) + 0.5 * w * usd
            if hi_after[i] < ps_ and ps_ > price:
                k = math.floor(math.log(ps_ / price) / step)
                shorts[k] = shorts.get(k, 0.0) + 0.5 * w * usd
    return longs, shorts


def rel_k(center: float, price: float) -> int:
    """The relative bin index of a printed centre (geometry.py:232: centre = price exp((k + 0.5) step))."""
    return int(round(math.log(center / price) / C.STEP - 0.5))


def frames_from_source(src: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(bars 1h, OI) desk-shaped frames from a source table with ts (ms), open, high, low, close, oi."""
    et = pl.from_epoch(pl.Series(src["ts"].to_numpy().astype(np.int64)), time_unit="ms").dt.replace_time_zone("UTC")
    b = pl.DataFrame({"event_ts": et, "open": src["open"], "high": src["high"], "low": src["low"], "close": src["close"]})
    b = b.drop_nulls(["open", "high", "low", "close"]).with_columns((pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"))
    o = pl.DataFrame({"event_ts": et, "oi": src["oi"]}).with_columns(pl.col("event_ts").alias("known_ts")).drop_nulls()
    return b, o


def btc_source() -> pl.DataFrame:
    """BTCUSDT 1h bars (lake) joined to the lake 1h OI (BTC is the only symbol with 1h OI in the lake)."""
    b = D.bars("1h", ["BTCUSDT"], start_ms=C.ms(2026, 10, 1)).drop("symbol")
    o = D.oi("1h", ["BTCUSDT"], start_ms=C.ms(2026, 10, 1)).select(pl.col("t"), "oi")
    return b.join(o, on="t", how="full", coalesce=True).sort("t").rename({"t": "ts"})


def source_for(sym: str, snap_ms: int, btc: pl.DataFrame | None) -> pl.DataFrame | None:
    """A replay source for (symbol, snapshot): BTC from the lake; other symbols from the LQ2 cache when the snapshot is
    at most 1 h after the cache's last bar (so every closed bar and the OI the snapshot used are in the cache)."""
    if sym == "BTCUSDT":
        return btc
    src = D.lq2_cache(sym)
    if src is None or src.height == 0 or snap_ms > int(src["ts"][-1]) + 2 * C.H1:
        return None
    # The cache stores the REST OI halved and one hour early: cache oi[t] = lake / desk oi[t + 1 h] / 2 (premise, BTC: ratio
    # 0.5000, sd 0.0045, 711 hours); undone here, after which the gross replay equals the printed map.
    o2 = src.select((pl.col("ts") + C.H1).alias("ts"), (pl.col("oi") * 2.0).alias("oi"))
    return src.drop("oi").join(o2, on="ts", how="full", coalesce=True).sort("ts")


def net_estimates(ev: pl.DataFrame) -> pl.DataFrame:
    """For events whose snapshot is replayable: the gross replay at the printed bin (must equal est) and the netted one."""
    btc = btc_source()
    rows = []
    cache: dict[tuple[str, int], tuple] = {}
    for r in ev.iter_rows(named=True):
        src = source_for(r["symbol"], r["snap"], btc)
        if src is None:
            continue
        key = (r["symbol"], r["snap"])
        if key not in cache:
            b, o = frames_from_source(src)
            a = datetime.fromtimestamp(r["snap"] / 1000, UTC)
            g = replay(b, o, a, r["price"], net=False)
            nt = replay(b, o, a, r["price"], net=True)
            cache[key] = (g, nt)
        g, nt = cache[key]
        if g is None:
            continue
        k = rel_k(r["center"], r["price"])
        side = 0 if r["side"] == "long" else 1
        eg, en = g[side].get(k), nt[side].get(k)
        rows.append({**r, "est_gross_replay": eg, "est_net": en,
                     "replay_match": bool(eg is not None and abs(round(eg) - r["est"]) <= max(1.0, 1e-3 * r["est"]))})
    return pl.DataFrame(rows, infer_schema_length=None)


NET_MATERIAL = 0.10   # a netted map must cut the absolute log error by >= 0.10 ln units on average to matter (premise:
                      # the median netted / gross est at the replayable events is 0.97, fixed before any outcome)


def net_stats(eg: np.ndarray, en: np.ndarray, real: np.ndarray, day: np.ndarray, material: float = NET_MATERIAL) -> dict:
    """Paired gain g = |x_gross| - |x_net| (x = log ratio); H1 mean g > 0. Day bootstrap of the mean: pass iff lb95 > 0 AND
    the mean gain >= `material`; fail iff ub95 < `material` (any gain is immaterial); p = share of draws <= 0. Analytic:
    paired mean with the day-cluster SE, p = P(Z > z)."""
    g = np.abs(C.lr(real, eg)) - np.abs(C.lr(real, en))
    n = len(g)
    if n < 10:
        return {"n": n, "mean_gain": None, "pass": False, "fail": False, "p": 1.0, "analytic": {"p": None}, "note": "fewer than 10 events"}
    dr = C.boot_ratio(g, np.ones(n), day)
    lb, ub = C.q05_q95(dr)
    m, se = C.mean_cluster_se(g, day)
    z = m / se if se and np.isfinite(se) and se > 0 else None
    return {"n": n, "days": int(len(np.unique(day))), "mean_gain": float(m), "median_gain": float(np.median(g)), "lb95": lb, "ub95": ub,
            "p": C.p_le(dr, 0.0), "pass": bool(lb is not None and lb > 0 and m >= material), "fail": bool(ub is not None and ub < material),
            "analytic": {"se": se, "z": z, "p": C.norm_sf(z) if z is not None else None},
            "mean_net_over_gross": float(np.mean(np.asarray(en) / np.maximum(np.asarray(eg), 1e-9)))}
