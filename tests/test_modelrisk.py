"""MODELRISK unit tests (offline, synthetic; no lake, no journals)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.modelrisk import common as C
from ai_trader.research.modelrisk import nn as N
from ai_trader.research.modelrisk import reg as R
from ai_trader.research.modelrisk import sig as S


def _frame(n=2000, sigma=0.01, seed=0, start=datetime(2022, 1, 1, tzinfo=UTC)):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, sigma, n)
    ts = [start + timedelta(hours=i + 1) for i in range(n)]
    return pl.DataFrame({"close_ts": ts, "ret": r, "sigma_risk_next": np.full(n, sigma)}), r


def test_origins_rv24_and_sd168():
    f, r = _frame(1400)
    o = S.origins_1h(f, warm=0)
    row = o.filter(pl.col("ts") == int(f["close_ts"][500].timestamp() * 1000)).row(0, named=True)
    assert math.isclose(row["rv24"], float(np.sum(r[501:525] ** 2)), rel_tol=1e-9)
    assert math.isclose(row["sd168"], float(np.std(r[333:501], ddof=1)), rel_tol=1e-6)
    assert math.isclose(row["y_rb"], row["rv24"] / (24 * 0.01 ** 2), rel_tol=1e-9)
    # the last 24 rows have no complete RV24 window
    assert o["ts"].max() <= int(f["close_ts"][1400 - 25].timestamp() * 1000)


def test_origins_gap_drops_window():
    f, _ = _frame(400)
    f = f.filter(pl.arange(0, pl.len()) != 200)   # one missing hour
    o = S.origins_1h(f, warm=0)
    t_gap = f["close_ts"][199]
    bad = o.filter((pl.col("t") >= t_gap - timedelta(hours=23)) & (pl.col("t") < t_gap + timedelta(hours=1)))
    assert bad.height == 0


def _panel(B_true=0.0, days=400, syms=6, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    t0 = datetime(2022, 1, 1, tzinfo=UTC)
    for d in range(days):
        day_shock = rng.normal(0, 0.2)
        for s in range(syms):
            for h in (0, 6, 12, 18):
                y = math.exp(B_true) * rng.chisquare(24) / 24 * math.exp(day_shock - 0.02)
                rows.append({"symbol": f"S{s}", "t": t0 + timedelta(days=d, hours=h), "hour": h, "y_rb": y})
    return pl.DataFrame(rows)


def test_logmean_unbiased_and_biased():
    st0 = S.logmean_stat(_panel(0.0), "y_rb")
    assert abs(st0["B"]) < 0.06
    r0 = S.bias_rule(st0, 1 if st0["B"] >= 0 else -1, "IS")
    assert not r0["pass"]
    st1 = S.logmean_stat(_panel(0.3), "y_rb")
    r1 = S.bias_rule(st1, 1, "IS")
    assert st1["B"] > 0.2 and r1["pass"] and not r1["fail"] and r1["p_analytic"] < 0.05
    assert st1["median_ln"] < st1["B"]          # the median of a ratio of sums of squares sits below the log mean


def test_block_weights_sum():
    rng = np.random.default_rng(0)
    w = C.block_weights(97, 5, rng)
    assert w.sum() == 97 and len(w) == 97


def test_hod_detects_profile():
    p = _panel(0.0, days=300)
    flat = S.hod_stat(p.rename({"y_rb": "y"}).with_columns(pl.col("y").alias("y_rb")), n_boot=200)
    assert not S.hod_rule(flat)["pass"]
    prof = p.with_columns(pl.when(pl.col("hour") == 12).then(pl.col("y_rb") * 1.4).otherwise(pl.col("y_rb")).alias("y_rb"))
    st = S.hod_stat(prof, n_boot=200)
    assert S.hod_rule(st)["pass"] and st["argmax"] == 12


def test_qlike_direction():
    rng = np.random.default_rng(3)
    rows = []
    t0 = datetime(2022, 1, 1, tzinfo=UTC)
    for d in range(300):
        for s in range(5):
            v = 0.0004 * math.exp(rng.normal(0, 0.3))
            rv = v * rng.chisquare(24) / 24
            fa, fb = v * 1.5, v
            qa = rv / fa - math.log(rv / fa) - 1
            qb = rv / fb - math.log(rv / fb) - 1
            rows.append({"symbol": f"S{s}", "t": t0 + timedelta(days=d), "ql_a": qa, "ql_b": qb, "dql": qa - qb})
    st = S.ql_stat(pl.DataFrame(rows), n_boot=200)
    assert S.ql_rule(st)["pass"] and st["mean_dql"] > 0


def _nn_rows(n=400, cov_top=0.6, cov_rest=0.85, seed=5):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 11, 13, tzinfo=UTC)
    s = rng.lognormal(0, 0.4, n)
    q2 = np.quantile(s, 2 / 3)
    out = []
    for i in range(n):
        p = cov_top if s[i] > q2 else cov_rest
        out.append({"id": f"nn-{i}", "t": t0 + timedelta(hours=i), "sigma": float(s[i]), "hit80": bool(rng.random() < p), "weekend": False})
    return out


def test_nn3_pass_and_fail():
    a = N.nn3_part(_nn_rows(600, 0.55), n_boot=300)
    assert a["pass"] and a["c_top"] < 0.75
    b = N.nn3_part(_nn_rows(600, 0.95), n_boot=300)
    assert b["fail"] and not b["pass"]
    assert N.nn3_part(_nn_rows(10))["pass"] is False


def test_christoffersen_clustered_misses():
    m = np.array([0] * 50 + [1] * 10 + [0] * 50 + [1] * 10 + [0] * 50)
    assert N.christoffersen(m)["p"] < 0.01
    rng = np.random.default_rng(0)
    assert N.christoffersen((rng.random(500) < 0.2).astype(int))["p"] > 0.01


def test_nn2_rule():
    rng = np.random.default_rng(9)
    R_ = []
    t0 = datetime(2026, 11, 13, tzinfo=UTC)
    for d in range(60):
        for k in (0, 4, 8, 12, 16, 20):
            p = 0.9 if k == 0 else 0.5
            R_.append({"t": t0 + timedelta(days=d, hours=k), "k": k, "hit80": bool(rng.random() < p), "hit90": True,
                       "pin7": (0.1 if k == 0 else 0.2) + rng.normal(0, 0.01)})
    st = N.nn2_part(R_, n_boot=300)
    assert st["pass"] and st["d_cov80"] < -0.03 and st["d_pin7"] > 0


def test_interval_score_and_nnv2():
    lo, hi, y = np.array([-1.0, -1.0]), np.array([1.0, 1.0]), np.array([0.0, 2.0])
    assert np.allclose(N.interval_score(lo, hi, y), [2.0, 2.0 + 10.0])
    rng = np.random.default_rng(2)
    t0 = datetime(2026, 11, 13, tzinfo=UTC)
    r1, r2 = [], []
    for i in range(300):
        y = rng.normal(0, 0.5)
        k = f"T{i}"
        r1.append({"hour_key": k, "r": y, "lo80": -1.2, "hi80": 1.2, "hit80": abs(y) < 1.2, "t": t0})
        r2.append({"hour_key": k, "r": y, "lo80": -0.64, "hi80": 0.64, "hit80": abs(y) < 0.64, "t": t0})
    st = N.nnv2_part(r1, r2, n_boot=200)
    assert st["mean_d"] < 0 and st["pass"]


def test_reg_share():
    rng = np.random.default_rng(4)
    rows = []
    t0 = datetime(2022, 1, 1, tzinfo=UTC)
    for d in range(300):
        for s in range(5):
            for h in range(0, 24, 4):
                rows.append({"symbol": f"S{s}", "t": t0 + timedelta(days=d, hours=h), "dis_dir": float(rng.random() < 0.3)})
    st = R.share_stat(pl.DataFrame(rows))
    assert st["pass"] and 0.27 < st["share"] < 0.33
    rows2 = [{**x, "dis_dir": float(rng.random() < 0.05)} for x in rows]
    assert R.share_stat(pl.DataFrame(rows2))["fail"]


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.json")
