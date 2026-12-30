"""Offline tests for DESKNUM part 2 (AUD-SRZ-HOLD-BN): registered statistic, rule, sampling, guard, adapter mechanics."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.desknum import srzhold as S


def test_cluster_mean_matches_iid_for_singletons():
    rng = np.random.default_rng(1)
    e = rng.normal(0.01, 0.5, 4000)
    r = S.cluster_mean(e, np.arange(4000))
    assert abs(r["mean"] - e.mean()) < 1e-12
    se_iid = e.std(ddof=1) / math.sqrt(len(e))
    assert abs(r["se"] / se_iid - 1) < 1e-3
    assert abs(r["ub90"] - r["lb90"] - 2 * S.Z90 * r["se"]) < 1e-12


def test_cluster_mean_inflates_with_shared_cluster_shock():
    rng = np.random.default_rng(2)
    cl = np.repeat(np.arange(300), 20)
    e = rng.normal(0, 1, 300)[cl] + rng.normal(0, 0.2, len(cl))
    r = S.cluster_mean(e, cl)
    assert r["deff"] > 5


def test_era_rule_and_verdicts():
    ok = {"mean": 0.0, "lb90": -0.02, "ub90": 0.02, "clusters": 500}
    bad = {"mean": 0.1, "lb90": 0.06, "ub90": 0.14, "clusters": 500}
    mid = {"mean": 0.04, "lb90": 0.02, "ub90": 0.06, "clusters": 500}
    assert S.era_rule(ok, 20) == (True, False)
    assert S.era_rule(bad, 20) == (False, True)
    assert S.era_rule(mid, 20) == (False, False)
    assert S.era_rule(ok, 5) == (False, False)                      # too few coins
    assert S.era_rule(ok | {"clusters": 10}, 20) == (False, False)  # too few clusters
    assert S.two_era_verdict((True, False), (True, False)) == "supports"
    assert S.two_era_verdict((True, False), (False, False)) == "inconclusive"
    assert S.two_era_verdict((True, False), (False, True)) == "contradicts"
    assert S.era_verdict((False, True)) == "contradicts"


def test_day_sampling_deterministic_and_rate():
    a = [S.day_selected("AXSUSDT", d, 3) for d in range(3000)]
    b = [S.day_selected("AXSUSDT", d, 3) for d in range(3000)]
    assert a == b
    assert abs(np.mean(a) - 1 / 3) < 0.04
    assert S.k_of("fit", "E1") == 8 and S.k_of("out", "HO") == 6 and S.k_of("out", "E2") == 3


def test_eras():
    assert S.era_of(S.ms(2021, 6, 1)) == "E1"
    assert S.era_of(S.ms(2023, 6, 1)) == "E2"
    assert S.era_of(S.ms(2025, 1, 1)) is None
    assert S.era_of(S.ms(2026, 8, 1)) == "HO"
    assert S.era_of(S.ms(2026, 12, 18, 1)) is None


def test_guard_refuses_outside(tmp_path):
    with pytest.raises(PermissionError):
        S.guard(tmp_path / "x.json")


def test_printed_hold_matches_card_formula():
    model = {"hold": {"names": ["conf", "first", "vol_low", "vol_high", "speed", "weekend", "up", "log_w", "d", "hb_6", "hb_12", "hb_18"],
                      "coef": {"const": 0.1, "conf": -0.03, "first": -0.06, "vol_low": -0.04, "vol_high": 0.01, "speed": -0.01, "weekend": 0.02,
                               "up": 0.1, "log_w": 0.02, "d": -0.01, "hb_6": 0.01, "hb_12": 0.03, "hb_18": 0.0}}}
    ts = np.array([S.ms(2022, 1, 1, 7) * 1000, S.ms(2022, 1, 2, 19) * 1000], dtype=np.int64)   # Saturday 07h, Sunday 19h
    ev = pl.DataFrame({"ts": ts, "s": [0.01, 0.02], "side": [1, -1], "width": [0.3, 0.0], "mv4": [0.004, float("nan")],
                       "conf": [5, 1], "ptests": [0, 2], "d_near": [0.7, 1.5]})
    p, pn = S.printed_hold(ev, np.array([0.0, 2.0]), model)
    c = model["hold"]["coef"]
    x0 = {"conf": 3, "first": 1, "vol_low": 1, "vol_high": 0, "speed": 0.004 / 0.02, "weekend": 1, "up": 1, "log_w": math.log(0.35), "d": 0.7,
          "hb_6": 1, "hb_12": 0, "hb_18": 0}
    z = c["const"] + sum(c[k] * v for k, v in x0.items()) + math.log(pn[0] / (1 - pn[0]))
    assert abs(p[0] - round(1 / (1 + math.exp(-z)), 3)) < 1e-12
    assert abs(pn[0] - 1.3 / 2.3) < 1e-12 and abs(pn[1] - 0.5) < 1e-12


def test_window_inputs_running_extremes():
    t0 = S.ms(2022, 1, 1)
    n = 24 * 40
    ts = t0 + S.H1 * np.arange(n)
    c = 100 * np.exp(np.cumsum(np.r_[0, np.full(n - 1, 0.001)]))
    bars = pl.DataFrame({"ts": ts, "open": c, "high": c * 1.002, "low": c * 0.998, "close": c})
    hs = pl.DataFrame({"ts": ts, "sig": np.full(n, 0.01), "v0": np.full(n, 1.0)})
    vol = pl.DataFrame({"ts": ts, "volume": np.ones(n)})
    lo = t0 + 35 * S.DAY
    hi = lo + S.DAY
    bb, lab = S.window_inputs(bars, hs, vol, lo, hi)
    assert lab.height == 24
    r = lab.row(0, named=True)
    g = int((r["ts"] // 1000 - t0) // S.H1) - 1          # bar t-1
    c0 = math.log(c[g])
    assert abs(r["U1"] - (math.log(c[g + 1] * 1.002) - c0)) < 1e-6
    assert abs(r["D3"] - (math.log(c[g + 1] * 0.998) - c0)) < 1e-6   # rising path: the running minimum is the first bar's low
    assert int(bb["t"].max()) < hi * 1000


def test_sim_rates_null_behaviour():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.45, 0.6, 20000)
    cl = np.repeat(np.arange(1000), 20)
    r = S.sim_rates(p, cl, (0.0, 0.08), 0.0, 30, 7)
    assert r["+0.000"]["pass"] > 0.9 and r["+0.080"]["pass"] == 0.0 and r["+0.080"]["fail"] > 0.9
