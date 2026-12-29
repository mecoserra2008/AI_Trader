"""LIQGATE (offline): helpers, metric sanity, the later-read guard. No lake or network access."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.live import gates as G
from ai_trader.research.liqgate import common as C
from ai_trader.research.liqgate import data as D
from ai_trader.research.liqgate import decay, lag, later, np_


def test_gate_implied_rr_matches_ws05_table():
    assert abs(C.gate_implied_rr((0, 1)) - G.LIQ_RATIO_LAG1) < 1e-9
    # the mean over (0, 60] lies between the lag-60 and lag-1 values
    r = C.gate_implied_rr((0, 60))
    assert G.THRESHOLD < r < G.LIQ_RATIO_LAG1


def test_episodes_merge_within_gap():
    assert D.episodes(np.array([5, 6, 14, 30, 40, 50, 61])) == [(5, 14), (30, 50), (61, 61)]
    assert D.episodes(np.array([])) == []


def test_part_of_reads_parts_at_call_time():
    t = np.array([C.PART_A[0], C.PART_B[0], C.AS_OF])
    assert list(C.part_of(t)) == ["A", "B", ""]
    assert list(C.part_of(t, {"X": (C.PART_B[0], C.AS_OF + 1)})) == ["", "X", "X"]


def test_rr_stats_empty_and_zero():
    e = pl.DataFrame(schema={"day": pl.Int64, "obs": pl.Float64, "exp": pl.Float64, "symbol": pl.Utf8})
    assert np_.rr_stats(e)["rr"] is None
    z = pl.DataFrame({"day": [1, 2, 3], "obs": [0.0, 0.0, 0.0], "exp": [0.5, 0.3, 0.1], "symbol": ["a", "b", "b"]})
    r = np_.rr_stats(z)
    assert r["rr"] == 0.0 and not r["pass"] and r["analytic"]["p_gt"] is None


def test_rr_stats_detects_excess():
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(40), 5)
    exp = np.full(len(days), 0.2)
    obs = rng.poisson(0.6, len(days)).astype(float)
    r = np_.rr_stats(pl.DataFrame({"day": days, "obs": obs, "exp": exp, "symbol": ["s"] * len(days)}))
    assert r["rr"] > 2 and r["pass"] and r["p"] < 0.01 and r["analytic"]["p_gt"] < 0.01


def test_partial_spearman_signal_noise_small():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    s1 = C.partial_spearman_perm(x, x + 0.2 * rng.normal(size=60), rng.normal(size=60), rng.normal(size=60), n_perm=300)
    s0 = C.partial_spearman_perm(x, rng.normal(size=60), rng.normal(size=60), rng.normal(size=60), n_perm=300)
    assert s1["rho"] > 0.8 and s1["p_perm"] < 0.01 and s1["lb95"] > 0.6
    assert s0["p_perm"] > 0.01
    assert C.partial_spearman_perm(x[:5], x[:5], x[:5], x[:5])["rho"] is None


def test_lag_p90_floor_overflow_and_synthetic():
    assert lag._p90(lag._hist(np.zeros(50))) == lag.STEP_S
    assert lag._p90(lag._hist(np.full(5, 1e6))) == lag.NB * lag.STEP_S
    n = 3000
    t = pl.DataFrame({"ts": np.arange(n, dtype=np.int64) * 600_000 + C.PART_B[0], "lag_s": np.where(np.arange(n) % 10 == 0, 5.0, 0.3),
                      "is_cluster": np.arange(n) % 10 == 0}).with_columns((pl.col("ts") // C.DAY).alias("day"))
    r = lag.lag_stats(t, *C.PART_B, B=100)
    assert abs(r["ratio"] - 5.05 / 0.35) < 1e-9 and r["pass"] and not r["fail"]


def test_decay_c_stats_on_synthetic():
    rng = np.random.default_rng(2)
    n = 4000
    s = pl.DataFrame({"day": np.repeat(np.arange(20), n // 20), "y": rng.poisson(0.02, n).astype(float), "lam": np.full(n, 0.05),
                      "mu": np.full(n, 0.01), "release": np.ones(n), "self_rel": np.zeros(n), "liq": np.full(n, 4.0),
                      "ratio": np.full(n, 5.0), "elevated": np.ones(n, bool)})
    r = decay.c_stats(s)
    assert r["c"] < 0.6 and r["pass"] and not r["fail"]
    assert decay.c_stats(s.head(0))["c"] is None


def test_guard_refuses_outside_out():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.json")


def test_later_reads_refuse_early():
    for hid, r in later.READS.items():
        with pytest.raises(SystemExit):
            later._setup(hid, now_ms=r["read_on"] - 1)
    with pytest.raises(SystemExit):
        later._setup("H-AUD-D3LIQ-DECAY-L", now_ms=later.READS["H-AUD-D3LIQ-DECAY-L"]["read_before"])


def test_power_helper():
    assert C.power_one_sided(math.log(2.0), None) is None
    p = C.power_one_sided(math.log(2.0), 0.2)
    assert 0.9 < p < 1.0
