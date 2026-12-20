"""HFFX: estimators, clock parity with the Rust kernel, state machine look-ahead guard, evaluation helpers."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ai_trader.research import hffx_eval as E
from ai_trader.research import hffx_f0 as F0
from ai_trader.research import hffx_f4 as F4
from ai_trader.research import hffx_p1 as P1

BIN = Path(__file__).resolve().parents[1] / "target" / "release" / "atx-hffx.exe"


def ms(y, m, d):
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


def test_dfa_white_vs_antipersistent():
    rng = np.random.default_rng(1)
    hw = np.mean([F0.dfa_h(rng.standard_normal(500)) for _ in range(30)])
    e = rng.standard_normal((30, 501))
    hm = np.mean([F0.dfa_h(x[1:] - 0.8 * x[:-1]) for x in e])
    assert abs(hw - 0.5) < 0.08
    assert hm < hw - 0.1


def test_vr_and_lo_mackinlay():
    rng = np.random.default_rng(2)
    r = rng.standard_normal(20_000)
    assert abs(F0.vr(r, 2) - 1) < 0.05
    wins = [rng.standard_normal(30) for _ in range(3000)]
    lm = P1.lo_mackinlay(wins)
    assert abs(lm["vr"] - 1) < 0.1 and abs(lm["z"]) < 3.5
    e = rng.standard_normal((400, 31))
    mr = [x[1:] - 0.6 * x[:-1] for x in e]                  # MA(1) with a negative coefficient: VR < 1
    lm2 = P1.lo_mackinlay(mr)
    assert lm2["vr"] < 0.8 and lm2["p_lt1"] < 0.01


def test_tsrv_removes_noise():
    rng = np.random.default_rng(3)
    n = 20_000
    x = np.cumsum(rng.standard_normal(n) * 1e-4)
    iv = float(np.sum(np.diff(x) ** 2))
    y = x + rng.standard_normal(n) * 5e-4
    assert np.sum(np.diff(y) ** 2) > 10 * iv
    assert abs(F0.tsrv(y) / iv - 1) < 0.5


@pytest.mark.skipif(not BIN.exists(), reason="atx-hffx release binary not built")
def test_clock_matches_zoneinfo():
    for tz, rtz, minute, wd in (("NY", "America/New_York", 570, 31), ("LON", "Europe/London", 480, 31), ("NY", "America/New_York", 1080, 79),
                                ("UTC", "UTC", 0, 127)):
        t0, t1 = ms(2023, 1, 1), ms(2027, 1, 1)
        out = subprocess.run([str(BIN), "clock", "--tz", tz, "--minute", str(minute), "--wd", str(wd), "--t0", str(t0), "--t1", str(t1)],
                             capture_output=True, text=True, check=True).stdout
        assert json.loads(out) == P1.clock_starts(rtz, minute, wd, t0, t1)


def test_holm_and_cochran():
    p = E.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(p[:3], [0.03, 0.06, 0.06]) and np.isnan(p[3])
    q = E.cochran_q(np.array([0.1, 0.1, 0.1]), np.array([0.05, 0.05, 0.05]))
    assert q["p"] > 0.99 and q["I2"] == 0
    q2 = E.cochran_q(np.array([0.0, 1.0]), np.array([0.1, 0.1]))
    assert q2["p"] < 0.001 and q2["I2"] > 0.9


def test_fit_logit_recovers_slope():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(20_000)
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(0.3 + 1.0 * x)))).astype(float)
    a, b, mu, sd = P1.fit_logit(x, y)
    assert abs(b / sd - 1.0) < 0.1 and abs(a - b * mu / sd - 0.3) < 0.1


def test_trade_mean_clusters_by_day():
    d = pl.DataFrame({"day": [1, 1, 1, 2, 2, 2], "R": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]})
    tm = E.trade_mean(d)
    assert tm["mean"] == 0 and tm["se"] > 0.4          # perfectly clustered: the SE reflects 2 days, not 6 trades


def test_markov_edges_use_training_rows_only():
    rng = np.random.default_rng(5)
    n = 400
    tr = pl.DataFrame({"item": [0] * n, "r": rng.standard_normal(n), "rng": rng.random(n), "r_n": rng.standard_normal(n), "rng_n": rng.random(n)})
    te = pl.DataFrame({"item": [0] * 10, "r": [100.0] * 10, "rng": [100.0] * 10, "r_n": [-100.0] * 10, "rng_n": [0.0] * 10})
    a, b = F4.add_states(tr, te)
    assert set(b["s"].to_list()) == {14} and set(b["s_n"].to_list()) == {0}
    a2, _ = F4.add_states(tr, te.with_columns(pl.col("r") * 1e6))
    assert a["s"].to_list() == a2["s"].to_list()       # test rows never move the training edges
    P = F4.probs(F4.counts(a)[0], np.full(15, 1 / 15), 10)
    assert np.allclose(P.sum(1), 1)


def test_boot_sharpe_diff_detects_better_series():
    rng = np.random.default_rng(6)
    a = rng.standard_normal(1000) * 0.01 + 0.002
    b = rng.standard_normal(1000) * 0.01
    r = E.boot_sharpe_diff(a, b, B=500)
    assert r["diff"] > 0 and r["p"] < 0.05


def test_refuse_spy():
    from ai_trader.research import hffx_data as HD
    with pytest.raises(ValueError):
        HD.refuse_spy(["BTCUSDT", "SPYUSDT"])
