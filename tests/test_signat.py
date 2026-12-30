"""SIGNAT offline tests (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.signat import common as C
from ai_trader.research.signat import data as D
from ai_trader.research.signat import stats as S


def _frame(n_hours: int, seed: int = 0, start=datetime(2024, 1, 1, tzinfo=UTC)) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(n_hours) * 0.01
    c = 100 * np.exp(np.cumsum(r))
    ev = [start + timedelta(hours=i) for i in range(n_hours)]
    return pl.DataFrame({"event_ts": ev, "close_ts": [e + timedelta(hours=1) for e in ev], "open": np.r_[100.0, c[:-1]], "high": np.maximum(np.r_[100.0, c[:-1]], c) * 1.001,
                         "low": np.minimum(np.r_[100.0, c[:-1]], c) * 0.999, "close": c}).with_columns(
        pl.col("event_ts").dt.cast_time_unit("ms"), pl.col("close_ts").dt.cast_time_unit("ms"))


def test_ql_matches_modelrisk_origins_1d():
    from ai_trader.research.modelrisk import sig as MS

    rng = np.random.default_rng(1)
    ts = np.arange(200) * C.DAY + C.ms(datetime(2024, 1, 1, tzinfo=UTC))
    s1, sd, rv = rng.uniform(0.002, 0.01, 200), rng.uniform(0.01, 0.05, 200), rng.uniform(1e-5, 1e-3, 200)
    fd = pl.DataFrame({"close_ts": pl.from_epoch(pl.Series(ts), time_unit="ms").dt.replace_time_zone("UTC"), "sigma_risk_next": sd})
    o1 = pl.DataFrame({"ts": ts, "t": pl.from_epoch(pl.Series(ts), time_unit="ms"), "rv24": rv, "sigma_1h": s1})
    od = MS.origins_1d(fd, o1, warm=0)
    assert np.allclose(od["ql_a"].to_numpy(), S.ql(rv, 24 * s1**2), rtol=1e-12)
    assert np.allclose(od["ql_b"].to_numpy(), S.ql(rv, sd**2), rtol=1e-12)
    assert S.ql(np.array([2.0]), np.array([2.0]))[0] == 0.0


def test_daily_bars_complete_days_only():
    f = _frame(24 * 3 - 5)
    d = D.daily_bars(f)
    assert d.height == 2
    assert d["close"][0] == f["close"][23]
    assert d["close_ts"][0] == datetime(2024, 1, 2, tzinfo=UTC)
    assert (d["last_close"] == d["close_ts"]).all()


def test_next24_matches_origins_1h():
    from ai_trader.research.modelrisk import sig as MS

    rng = np.random.default_rng(2)
    n = 1200
    ts = np.arange(n) * C.H1
    ret = rng.standard_normal(n) * 0.01
    f = pl.DataFrame({"close_ts": pl.from_epoch(pl.Series(ts), time_unit="ms").dt.replace_time_zone("UTC"), "ret": ret, "sigma_risk_next": np.full(n, 0.01)})
    o = MS.origins_1h(f, warm=0)
    rv, r24 = D.next24(ts, ret)
    m = dict(zip(ts.tolist(), rv.tolist(), strict=True))
    assert np.allclose(o["rv24"].to_numpy(), [m[t] for t in o["ts"].to_list()], rtol=1e-12)
    assert np.isclose(r24[0], ret[1:25].sum())


def test_ni_rule_pass_and_contra():
    rng = np.random.default_rng(3)
    qb = 0.5 + 0.01 * rng.standard_normal(400)
    assert S.ni_rule(qb.copy(), qb)["pass"]
    worse = S.ni_rule(qb * 1.05, qb)
    assert worse["contra"] and not worse["pass"]
    mid = S.ni_rule(qb * 1.01 + 0.2 * rng.standard_normal(400), qb)
    assert not mid["pass"] and not mid["contra"]


def test_day_means_equal_weight():
    t = np.array([0, 0, 0, C.DAY, C.DAY]) + 5
    u, dm, cnt = S.day_means(t, {"x": np.array([1.0, 2.0, 3.0, 10.0, 20.0])})
    assert list(cnt) == [3, 2] and np.allclose(dm["x"], [2.0, 15.0])


def test_era_of_ms_and_verdict():
    e = C.era_of_ms(np.array([C.ms(datetime(2022, 12, 31, 23, tzinfo=UTC)), C.ms(datetime(2023, 1, 1, tzinfo=UTC)), C.ms(datetime(2026, 7, 1, tzinfo=UTC)), C.ms(datetime(2020, 1, 1, tzinfo=UTC))]))
    assert list(e) == ["E1", "E2", "HO", ""]
    cells = {k: {"pass": True, "contra": False, "p_ni": 0.01} for k in C.SEGS}
    assert S.verdict(cells)["llm_in_sample"] == "supports"
    cells["E2"] = {"pass": False, "contra": True, "p_ni": 0.99}
    v = S.verdict(cells)
    assert v["llm_in_sample"] == "contradicts" and v["clean_holdout"] == "supports"


def test_guard_refuses_outside_and_lake():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")


def test_sim_equal_forecasters_rel_near_zero():
    rng = np.random.default_rng(4)
    nd, nc = 200, 20
    di, ci = np.repeat(np.arange(nd), nc), np.tile(np.arange(nc), nd)
    grid = {"di": di, "ci": ci, "lmid": np.log(0.03**2) + 0.1 * rng.standard_normal(nd * nc), "t_ms": di.astype(np.int64) * C.DAY}
    pool = S.rv_noise_pool(50_000, rng)
    prm = {"sg": 0.3, "phig": 0.3, "tau": 0.3, "phi": 0.8, "se": 0.4}
    rels = [S.sim_world(grid, prm, np.random.default_rng(10 + k), pool)["rel"] for k in range(20)]
    assert abs(float(np.mean(rels))) < 0.02
    orc = S.sim_world(grid, prm, np.random.default_rng(99), pool, oracle_a=True)
    assert orc["rel"] < 0
