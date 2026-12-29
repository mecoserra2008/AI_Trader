"""Offline tests for LIQPIT (block LIQPIT, registered b7f37f4): minute rollup equivalence and band rules, point-in-time
alignment of the hourly HAR rows, funding clock, trailing windows, the block verdict rule and the inference helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.liqpit import build as B
from ai_trader.research.liqpit import common as C
from ai_trader.research.liqpit import liq3, liq5, micro


def _df3(n_min: int = 3, sym: str = "AAAUSDT", seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    n = n_min * 20
    ts = [t0 + timedelta(seconds=3 * i) for i in range(n)]
    mid = 100 + np.cumsum(rng.normal(0, 0.01, n))
    span = np.where(np.arange(n) % 4 == 0, 8.0, 30.0)          # every 4th candle: book shallower than 10 bp
    sp = [float(v) for v in rng.uniform(1, 3, n)]
    sp[5] = None                                               # a candle without a book: null spread
    return pl.DataFrame({
        "symbol": [sym] * n, "event_ts": ts,
        "buy_notional": rng.uniform(0, 10, n).astype(np.float32), "sell_notional": rng.uniform(0, 10, n).astype(np.float32),
        "buy_vol": rng.uniform(0, 1, n).astype(np.float32), "sell_vol": rng.uniform(0, 1, n).astype(np.float32),
        "n_buy": rng.integers(0, 5, n).astype(np.int32), "n_sell": rng.integers(0, 5, n).astype(np.int32),
        "mid": mid, "spread_bps": pl.Series(sp, dtype=pl.Float32), "obi_l1": rng.uniform(-1, 1, n).astype(np.float32),
        "obi_10": rng.uniform(-1, 1, n).astype(np.float32), "obi_25": rng.uniform(-1, 1, n).astype(np.float32),
        "depth_bid_25": rng.uniform(1, 5, n).astype(np.float32), "depth_ask_25": rng.uniform(1, 5, n).astype(np.float32),
        "ofi": rng.normal(0, 1, n).astype(np.float32), "book_span_bps": span.astype(np.float32),
        "book_cov": rng.uniform(0.5, 1, n).astype(np.float32),
        "known_ts": [t + timedelta(seconds=4) for t in ts],
    }).with_columns(pl.col("event_ts").dt.cast_time_unit("ms"), pl.col("known_ts").dt.cast_time_unit("ms"))


def test_rollup_matches_flow_anomaly():
    from ai_trader.features import flow_anomaly as fa

    df3 = pl.concat([_df3(3, "AAAUSDT", 1), _df3(3, "BBBUSDT", 2)])
    ours = B.rollup_minutes(df3).sort("symbol", "ts")
    ref = fa.rollup_1m(df3, fa.MAX_LAG_S, grid=False).sort("symbol", "event_ts")
    assert ours.height == ref.height == 6
    for a, b in (("bn", "buy_notional"), ("sn", "sell_notional"), ("trades", "trades"), ("mid", "mid"), ("spread_bps", "spread_bps")):
        assert np.array_equal(ours[a].to_numpy(), ref[b].to_numpy(), equal_nan=True), a


def test_rollup_band_rules_and_exact_sums():
    df3 = _df3(1)
    m = B.rollup_minutes(df3)
    cov = df3["book_cov"].cast(pl.Float64).to_numpy()
    span = df3["book_span_bps"].to_numpy()
    o10 = df3["obi_10"].cast(pl.Float64).to_numpy()
    ok = span >= 10
    assert m["o10_c"][0] == pytest.approx(cov[ok].sum())
    assert m["o10_w"][0] == pytest.approx((o10[ok] * cov[ok]).sum())
    ok2 = df3["spread_bps"].is_not_null().to_numpy()
    assert m["sp_c"][0] == pytest.approx(cov[ok2].sum())
    assert m["spread_bps"][0] == pytest.approx(m["sp_w"][0] / m["sp_c"][0])


def test_late_candles_dropped():
    df3 = _df3(1).with_columns(pl.when(pl.int_range(pl.len()) == 0).then(pl.col("known_ts") + timedelta(seconds=120))
                               .otherwise(pl.col("known_ts")).alias("known_ts"))
    assert B.rollup_minutes(df3)["n3s"][0] == 19


def test_with_returns_needs_consecutive_minutes():
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    m = pl.DataFrame({"symbol": ["A"] * 3, "ts": [t0, t0 + timedelta(minutes=1), t0 + timedelta(minutes=3)], "mid": [100.0, 101.0, 102.0]})
    r = B.with_returns(m).sort("ts")["r"].to_list()
    assert r[0] is None and r[1] == pytest.approx(np.log(101 / 100)) and r[2] is None


def test_hourly_validity_and_rv_scaling():
    t0 = datetime(2026, 12, 1, 5, tzinfo=UTC)
    n = 60
    m = pl.DataFrame({"symbol": ["A"] * n, "ts": [t0 + timedelta(minutes=i) for i in range(n)],
                      "sp_w": [20.0] * n, "sp_c": [10.0] * n, "cov": [10.0] * n, "mid": [100.0] * n,
                      "bn": [1.0] * n, "sn": [0.0] * n, "n3s": [20] * n,
                      "r": [None] + [0.001] * 40 + [None] * 19})
    h = B.hourly_from_minutes(m)
    assert h["valid_s"][0] and h["y"][0] == pytest.approx(np.log(2.0))
    assert h["valid_rv"][0] and h["RV"][0] == pytest.approx(60 / 40 * 40 * 1e-6)
    assert h["absimb"][0] == pytest.approx(1.0)
    h2 = B.hourly_from_minutes(m.with_columns(pl.lit(9.0).alias("cov")))
    assert not h2["valid_s"][0] and h2["y"][0] is None


def test_har_panel_alignment_point_in_time():
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    n = 200
    hrs = [t0 + timedelta(hours=i) for i in range(n)]
    h = pl.DataFrame({"symbol": ["A"] * n, "hour": hrs, "y": np.arange(n, dtype=float), "lnRV": np.zeros(n), "lnT": np.zeros(n),
                      "absimb": np.zeros(n), "valid_s": [True] * n})
    p = liq3.har_panel(h, None).sort("origin")
    r = p.row(0, named=True)
    assert r["origin"] == r["hour"] + timedelta(hours=1)
    assert r["target"] == r["y"] + 1                      # target is the next hour, never the current one
    i = int(r["y"])
    assert r["ybar24"] == pytest.approx(np.mean(np.arange(i - 23, i + 1)))
    assert r["ybar168"] == pytest.approx(np.mean(np.arange(max(i - 167, 0), i + 1)))
    assert i >= 71                                        # weekly mean needs >= 72 valid hours
    assert p["how"].min() >= 0 and p["how"].max() < 168


def test_funding_clock():
    o = pl.Series([datetime(2026, 12, 1, 8, tzinfo=UTC), datetime(2026, 12, 1, 7, tzinfo=UTC), datetime(2026, 12, 1, 9, tzinfo=UTC),
                   datetime(2026, 12, 1, 3, tzinfo=UTC)])
    f = liq3.funding_features(o, pl.Series([480, 480, 0, 240]))
    assert f["m_fund"].to_list() == [0, 60, 420, 60]
    assert f["f0"].to_list() == [1.0, 0.0, 0.0, 0.0] and f["f60"].to_list() == [0.0, 1.0, 0.0, 1.0]


def test_trailing_excludes_current():
    x = np.arange(100, dtype=float)
    mu, _ = micro.trailing(x, 60, 45)
    assert np.isnan(mu[44]) and mu[45] == pytest.approx(np.mean(x[0:45])) and mu[80] == pytest.approx(np.mean(x[20:80]))
    mu2, _ = micro.trailing(x, 60, 45, include_current=True)
    assert mu2[80] == pytest.approx(np.mean(x[21:81]))


def test_weighted_median_boot():
    rng = np.random.default_rng(0)
    x = rng.normal(2, 1, 2000)
    med, lo, hi = micro.wmedian_boot(x, np.arange(2000) // 10, B_=200)
    assert lo < med < hi and 1.8 < med < 2.2


def test_pca_sign_and_missing():
    rng = np.random.default_rng(3)
    f = rng.normal(size=(400, 1))
    Z = f @ np.ones((1, 66)) + 0.5 * rng.normal(size=(400, 66))
    Z[::7, 3] = np.nan
    mu, sd, w = liq5.pca_fit(Z)
    assert w.sum() > 0 and np.all(w > 0)
    s = liq5.score(Z, mu, sd, w)
    assert np.corrcoef(s[np.isfinite(s)], f[np.isfinite(s), 0])[0, 1] > 0.9


def test_verdict_rule_and_helpers():
    assert C.part_verdict(0.1, 0.01, 0.99) == "supports"
    assert C.part_verdict(0.1, 0.01, 0.99, p_adj=0.2) == "inconclusive"
    assert C.part_verdict(-0.1, 0.99, 0.01) == "contradicts"
    assert C.overall("supports", "supports") == "supports"
    assert C.overall("supports", "contradicts") == "contradicts"
    assert C.overall("inconclusive", "supports") == "inconclusive"
    adj = C.holm({"a": 0.01, "b": 0.04, "c": 0.5, "d": None})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["d"] is None
    d = np.r_[np.ones(50), -np.ones(50)] * 0.1 + 0.05
    r = C.dm(d, 5)
    assert r["mean"] == pytest.approx(0.05) and r["p_one"] < 0.5
    assert C.sidak(0.01, 10) == pytest.approx(1 - 0.99 ** 10)


def test_guard_refuses_lake():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
