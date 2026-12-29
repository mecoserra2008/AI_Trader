"""Block READAUD: read-out builders, statistics and helpers on synthetic data (offline; no lake, no snapshots)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C
from ai_trader.research.readaud import fread as F
from ai_trader.research.readaud import mark as M
from ai_trader.research.readaud import rsf as R
from ai_trader.research.readaud import wknd as W

H = C.H1
D = C.DAY


def _series(days: int, iv_h: int, rate) -> tuple[np.ndarray, np.ndarray]:
    t0 = C.ms(C.utc(2025, 1, 1))
    ts = np.arange(t0, t0 + days * D, iv_h * H, dtype=np.int64)
    r = np.asarray(rate(np.arange(len(ts))), float)
    return ts, r


def test_origins_need_90_days_and_midnight():
    ts, _ = _series(120, 8, lambda i: np.full(len(i), 1e-4))
    o = F.origins(ts)
    assert len(o) and np.all(ts[o] % D == 0) and np.all(ts[o] - ts[0] >= F.WIN90)
    assert (ts[o[0]] - ts[0]) == F.WIN90


def test_origin_features_match_funding_stats():
    from ai_trader.desk.xs import funding_stats

    rng = np.random.default_rng(1)
    ts, r = _series(130, 4, lambda i: rng.normal(1e-4, 3e-4, len(i)))
    o = F.origins(ts)[:5]
    f = F.origin_features(ts, r, o, realised=True)
    hist = pl.DataFrame({"event_ts": pl.Series((ts * 1000).astype("datetime64[us]")).dt.replace_time_zone("UTC"),
                         "known_ts": pl.Series(((ts + 2000) * 1000).astype("datetime64[us]")).dt.replace_time_zone("UTC"), "rate": r})
    for j, i in enumerate(o):
        live = funding_stats(hist, C.datetime.fromtimestamp((ts[i] + 2000) / 1000, C.UTC))
        assert live["n"] == f["n"][j] and live["pct"] == f["pct"][j] and live["interval_h"] == f["interval_h"][j]
        assert abs(live["mean_7d"] - f["mean_7d"][j]) < 1e-15
        assert f["n7_exp"][j] == 42 and f["n7_act"][j] == 42 and f["n24_act"][j] == 6
        assert abs(f["real7"][j] - r[i + 1:i + 43].sum()) < 1e-15 and f["switch"][j] == 0


def test_switch_flag_and_decay():
    ts8, _ = _series(100, 8, lambda i: np.zeros(len(i)))
    ts1 = np.arange(ts8[-1] + H, ts8[-1] + 20 * D, H, dtype=np.int64)
    ts = np.r_[ts8, ts1]
    r = np.full(len(ts), 2e-4)
    o = F.origins(ts)
    f = F.origin_features(ts, r, o, realised=True)
    near = np.abs(ts[o] - ts8[-1]) <= 7 * D
    assert np.all(f["switch"][near] == 1) and np.all(f["switch"][~near & (ts[o] < ts8[-1])] == 0)
    # constant series: decay-adjusted cost equals the run-rate cost
    i = np.where(~near)[0][0]
    assert abs(f["decay7"][i] - 2e-4 * 21) < 1e-12


def test_log_ratio_and_median_test():
    y = F.log_ratio(np.array([1.0, 0.5, -0.1, 0.0]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert y[0] == 0 and abs(y[1] - math.log(0.5)) < 1e-12 and y[2] == -np.inf and y[3] == -np.inf
    rng = np.random.default_rng(2)
    yy = rng.normal(-0.6, 0.3, 600)
    g = np.repeat(np.arange(60), 10)
    t = F.test_median(yy, g, B=300)
    assert t["p_reg"] < 0.01 and t["p_opp"] > 0.99
    t2 = F.test_median(rng.normal(0.0, 0.3, 600), g, B=300)
    assert t2["p_reg"] > 0.5


def test_arm_values_signs():
    df = pl.DataFrame({"t": [C.ms(C.utc(2025, 6, 2))] * 2, "last": [1e-3, -1e-3], "interval_h": [8.0, 8.0], "mean_7d": [5e-4, -5e-4],
                       "real7": [21 * 5e-4, -21 * 5e-4], "real24": [3e-3, -3e-3], "decay7": [1e-2, -1e-2]})
    y, _ = F.arm_values(df, "7D_LAST")
    assert np.allclose(y, math.log(0.5))
    y, _ = F.arm_values(df, "24H_LAST")
    assert np.allclose(y, 0.0)
    y, _ = F.arm_values(df, "7D_MEAN7")
    assert np.allclose(y, 0.0)


def test_rs_sigma_panel_matches_live():
    from ai_trader.desk.xs import relative_strength

    rng = np.random.default_rng(3)
    L = np.cumsum(rng.normal(0, 0.01, (6, 400)), axis=1)
    L[2, 50:60] = np.nan
    pan = R.rs_sigma_panel(L)
    T = 399
    live = relative_strength({f"S{i}": np.exp(L[i, T - 336:T + 1]) for i in range(6)}, {f"S{i}" for i in range(6)})
    for i in range(6):
        for h, k in ((24, "24h"), (4, "4h")):
            a = live["tokens"][f"S{i}"]["rs_sigma"][k]
            assert abs(a - pan[h][i, T]) < 1e-9


def test_rsf_nominal():
    assert abs(R.NOMINAL["24h"] - 0.0455) < 1e-3 and abs(R.NOMINAL["4h"] - 0.0124) < 1e-3


def test_weekly_ratios_and_qlike():
    t0 = C.utc(2025, 1, 6)                      # a Monday
    n = 24 * 7 * 2 + 1
    ev = [t0 + C.timedelta(hours=k) for k in range(n)]
    rng = np.random.default_rng(4)
    sd = np.array([0.02 if e.weekday() >= 5 else 0.01 for e in ev])
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, n) * sd))
    bars = pl.DataFrame({"symbol": ["X"] * n, "event_ts": ev, "close": close}).with_columns(pl.col("event_ts").dt.replace_time_zone("UTC"))
    w = W.weekly_ratios(bars)
    assert w.height >= 1 and float(w["Sat"][0]) > 1.5          # weekend RV about 4x the weekday RV
    assert abs(W.qlike(np.array([1.0]), np.array([1.0]))[0]) < 1e-12 and W.qlike(np.array([2.0]), np.array([1.0]))[0] > 0
    pr = W.pooled_ratio()
    assert abs(pr["Sat"] - 0.6 / 1.0625) < 1e-9 and abs(pr["Sun"] - 0.85 / 1.0625) < 1e-9


def test_first_cross():
    path = np.array([[5, 4, 3, 2], [5, 5, 5, 5]], float)
    assert list(M.first_cross(path, np.array([3.0, 3.0]), True)) == [3, 0]
    assert list(M.first_cross(path, np.array([5.0, 5.0]), False)) == [1, 1]


def test_bootstrap_helpers():
    g = np.repeat(np.arange(50), 4)
    x = np.r_[np.ones(100), np.zeros(100)]
    d = C.boot_ratio_of_sums(x, np.ones(200), g, B=200)
    assert 0.3 < np.mean(d) < 0.7
    assert C.p_ge(np.array([0.5, 0.6, 0.7]), 0.4) == 0.25 and C.p_le(np.array([0.5, 0.6, 0.7]), 0.4) == 1.0
    assert C.iso_week(np.array([C.ms(C.utc(2026, 12, 28)), C.ms(C.utc(2027, 1, 3, 23))]))[0] == C.iso_week(np.array([C.ms(C.utc(2027, 1, 3, 23))]))[0]
