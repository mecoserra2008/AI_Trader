"""XSPIT tests (offline, synthetic): spread estimators, the LIQ rule, the flow_3s point-in-time pick, point-in-time features,
OI snapshot timing, 4h aggregation, inference helpers and the monetisation book arithmetic."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research.xspit import common as C
from ai_trader.research.xspit import liq as L
from ai_trader.research.xspit import panel as P


def _bars_from_bounce(spread: float, vol_per_step: float, n_hours: int, steps: int = 1200, seed: int = 1):
    """Efficient log price random walk; every step a trade at mid +- spread/2 (random side); 1h OHLC of trade prices."""
    rng = np.random.default_rng(seed)
    m = np.cumsum(rng.normal(0, vol_per_step, n_hours * steps))
    side = rng.choice([-1.0, 1.0], n_hours * steps)
    p = np.exp(m + side * spread / 2) * 100
    p = p.reshape(n_hours, steps)
    return p.max(1), p.min(1), p[:, -1]


def test_abdi_ranaldo_recovers_spread_when_bounce_dominates():
    s = 20e-4                                        # 20 bp full spread
    h, lo, c = _bars_from_bounce(s, 2e-5, 3000)
    m = L.ar_moments(h, lo, c, np.ones(len(h), bool), np.arange(len(h)))
    est = math.sqrt(max(m.mean(), 0))
    assert est == pytest.approx(s, rel=0.25)
    cs = L.cs_pairs(h, lo, np.ones(len(h), bool), np.arange(len(h)))
    assert (cs >= 0).all()


def test_ar_pairs_skip_gaps_and_invalid_hours():
    h, lo, c = _bars_from_bounce(10e-4, 1e-5, 10)
    idx = np.array([0, 1, 2, 5, 6, 7, 8, 9, 10, 11])
    val = np.ones(10, bool)
    val[7] = False
    m = L.ar_moments(h, lo, c, val, idx)
    # positions (0,1) (1,2) ok; (2,3) is a gap (hours 2 -> 5); (3,4) (4,5) (5,6) ok; (6,7) (7,8) touch the invalid position 7; (8,9) ok
    assert len(m) == 6


def test_liq_rule():
    rng = np.random.default_rng(0)
    n = 200
    true = np.exp(rng.normal(1, 1, n))
    est_good = true * np.exp(rng.normal(0, 0.15, n)) / 1.7
    mk = lambda est, tgt, nd: pl.DataFrame({"symbol": [f"S{i}" for i in range(n)], "ar": est, "qhs": tgt, "ndays": [nd] * n})  # noqa: E731
    r = L.evaluate(mk(est_good, true, 20), mk(est_good, true, 20), "ar", "qhs")
    assert r["verdict"] == "supports" and r["slope"] == pytest.approx(1.0, abs=0.1) and r["intercept_a"] == pytest.approx(math.log(1.7), abs=0.05)
    r = L.evaluate(mk(est_good, true, 20), mk(rng.permutation(est_good), true, 20), "ar", "qhs")
    assert r["verdict"] == "contradicts"
    flat = true ** 0.3                               # ranks fine, slope ~3.3 -> contradicts via the slope CI
    r = L.evaluate(mk(flat, true, 20), mk(flat, true, 20), "ar", "qhs")
    assert r["spearman"] > 0.99 and r["verdict"] == "contradicts"


def _flow_frame():
    spec_cols = ["symbol", "event_ts", "open", "high", "low", "close", "vwap", "buy_vol", "sell_vol", "buy_notional", "sell_notional",
                 "n_buy", "n_sell", "max_trade", "mid", "spread_bps", "micro_bps", "obi_l1", "obi_5", "obi_10", "obi_25", "obi_50",
                 "obi_100", "depth_bid_25", "depth_ask_25", "depth_bid_100", "depth_ask_100", "ofi", "book_span_bps", "book_cov",
                 "book_updates", "known_ts"]
    t0 = datetime(2026, 12, 10, tzinfo=UTC)
    rows = []
    rng = np.random.default_rng(3)
    for k in range(2400):                            # 2 hours of 3 s candles, one symbol
        ts = t0 + timedelta(seconds=3 * k)
        px = 100 + rng.normal(0, 0.05)
        r = {c: None for c in spec_cols}
        r.update(symbol="AAAUSDT", event_ts=ts, open=px, high=px + 0.02, low=px - 0.02, close=px, vwap=px, buy_vol=1.0, sell_vol=1.0,
                 buy_notional=100.0, sell_notional=100.0, n_buy=1, n_sell=1, max_trade=1.0, mid=px, spread_bps=2.0, book_cov=1.0,
                 book_updates=5, known_ts=ts + timedelta(seconds=3))
        rows.append(r)
    df = pl.DataFrame(rows)
    df = df.with_columns([pl.col(c).cast(pl.Float32) for c in spec_cols if c not in ("symbol", "event_ts", "known_ts", "open", "high", "low",
                                                                                         "close", "vwap", "mid", "n_buy", "n_sell", "book_updates")])
    df = df.with_columns(pl.col("n_buy", "n_sell", "book_updates").cast(pl.Int32))
    # duplicated keys with the same known_ts: the more complete copy (more trades) must win; a later revision beats both
    dup = df.slice(100, 50).with_columns(pl.lit(9).cast(pl.Int32).alias("n_buy"), (pl.col("high") + 1.0).alias("high"), pl.lit(10.0).cast(pl.Float32).alias("spread_bps"))
    late = df.slice(1300, 10).with_columns((pl.col("known_ts") + timedelta(hours=1)).alias("known_ts"), pl.lit(30.0).cast(pl.Float32).alias("spread_bps"))
    future = df.slice(2000, 10).with_columns(pl.lit(datetime(2027, 1, 1, tzinfo=UTC)).alias("known_ts"), pl.lit(99.0).cast(pl.Float32).alias("spread_bps"))
    return df, pl.concat([df, dup, late, future])


def test_flow_pick_matches_pit_reference(tmp_path):
    import duckdb

    from ai_trader.storage import pit_order

    base, full = _flow_frame()
    f1, f2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    full.slice(0, 1500).write_parquet(f1)
    full.slice(1500).write_parquet(f2)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    got = pl.from_arrow(con.execute(L._sql([str(f1), str(f2)], pit_order.order_by("flow_3s")), {"asof": L.AS_OF}).to_arrow_table())
    ref = pit_order.latest(full.with_columns(pl.lit("bybit").alias("venue"), pl.lit("linear").alias("category")), "flow_3s", as_of=L.AS_OF)
    assert ref.height == base.height
    ref = ref.with_columns(pl.col("event_ts").dt.truncate("1h").alias("hour"))
    exp = ref.group_by("hour").agg(pl.col("high").max().alias("h"), ((pl.col("spread_bps") * pl.col("book_cov")).sum() / pl.col("book_cov").sum()).alias("s")).sort("hour")
    assert got.height == 2
    assert np.allclose(got["h"].to_numpy(), exp["h"].to_numpy())
    assert np.allclose((got["sw"] / got["bw"]).to_numpy(), exp["s"].to_numpy())
    assert (got["sw"] / got["bw"]).max() < 99.0           # the row known after as_of is invisible


def test_bar_features_point_in_time():
    rng = np.random.default_rng(5)
    days = np.arange(18000, 18300)
    syms = [f"S{i}" for i in range(30)]
    c = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.03, (len(days), 30)), 0)), index=days, columns=syms)
    h, lo = c * 1.02, c * 0.98
    t = pd.DataFrame(rng.lognormal(16, 1, (len(days), 30)), index=days, columns=syms)
    g1 = P.to_decision(P.bar_features(c, h, lo, t, {}))
    d = 18200
    c2, h2, lo2, t2 = c.copy(), h.copy(), lo.copy(), t.copy()
    for x in (c2, h2, lo2, t2):
        x.loc[d:] *= 3.0                                 # perturb bars from the decision day on
    g2 = P.to_decision(P.bar_features(c2, h2, lo2, t2, {}))
    for k in ("sig", "ILLIQ", "MAX", "MOM7", "dturn", "PERS", "MOM30", "TURN", "ILLIQm", "RV", "VOV", "DD", "AGE", "medT", "nb"):
        a, b = g1[k].loc[d].to_numpy(), g2[k].loc[d].to_numpy()
        assert np.allclose(a, b, equal_nan=True), k
    assert not np.allclose(g1["y7"].loc[d].to_numpy(), g2["y7"].loc[d].to_numpy())      # the target does look ahead


def test_oi_latest_respects_known_time():
    ts = np.array([0, 4, 8, 12], dtype=np.int64) * C.H
    kt = ts + 4 * C.H
    v = np.array([1.0, 2.0, 3.0, 4.0])
    dec = np.array([7, 8, 12, 15, 40], dtype=np.int64) * C.H
    out = P.oi_latest(ts, kt, v, dec, 8 * C.H)
    assert np.allclose(out[:4], [1.0, 2.0, 3.0, 3.0]) and np.isnan(out[4])


def test_hourly_to_4h_complete_bars_only():
    ts = np.arange(0, 12) * C.H
    h = pl.DataFrame({"ts": np.delete(ts, 5), "close": np.delete(np.arange(1.0, 13.0), 5)})
    k, c = P.hourly_to_4h(h)
    assert k.tolist() == [1, 3] and c.tolist() == [4.0, 12.0]


def test_inference_helpers():
    p = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert p["a"] == pytest.approx(0.03) and p["b"] == pytest.approx(0.08) and p["c"] == pytest.approx(0.5)
    x = np.random.default_rng(1).normal(0.1, 1, 4000)
    r = C.nw(x, 5)
    assert r["t"] > 3 and r["p_gt"] < 0.01
    z = C.rank_z(np.array([3.0, 1.0, np.nan, 2.0]))
    assert np.isnan(z[2]) and z[0] > z[3] > z[1] and np.nanstd(z) == pytest.approx(1.0)


def test_book_weights_beta_neutral():
    from ai_trader.research.xspit import money as M

    score = np.arange(20, dtype=float)
    beta = np.where(score >= 10, 1.5, 0.75)
    w = M.weights(score, beta, q=5)
    assert w[w > 0].sum() == pytest.approx(1.0)
    assert (w * beta).sum() == pytest.approx(0.0, abs=1e-12) or abs(w[w < 0].sum()) in (0.5, 2.0)
