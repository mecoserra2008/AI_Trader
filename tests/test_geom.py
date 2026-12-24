"""Tests for program GEOM (src/ai_trader/research/geom)."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.geom import common as G
from ai_trader.research.geom import structure as S


def _walk(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.01))


def test_universe_matches_geo_study():
    from ai_trader.research.geo_study import UNIVERSE

    assert list(UNIVERSE) == S.UNIVERSE


def test_sigma_and_pivots_match_dc_engine():
    from ai_trader.features.dc_pivots import dc_engine, indicator_sigma

    c = _walk()
    sig_ref, ready = indicator_sigma(c)
    sig = S.indicator_sigma(c)
    assert np.allclose(np.where(ready, sig_ref, np.nan), sig, equal_nan=True)
    sp = np.r_[np.nan, sig_ref[:-1]]
    sp_mine = np.r_[np.nan, sig[:-1]]
    for k in (1.5, 3.0):
        ev = dc_engine(c, np.where(np.isfinite(sp_mine), sp, np.nan), k).events
        pr, ty, pb, cb = S.pivots(c, sp_mine, k)
        assert len(pr) == ev.height
        assert np.allclose(pr, ev["price"].to_numpy())
        assert (ty == ev["type"].to_numpy()).all()
        assert (cb == ev["confirm_bar"].to_numpy()).all()
        assert (pb == ev["pivot_bar"].to_numpy()).all()
        assert (np.diff(ty) != 0).all()  # alternating


def test_pivots_are_causal():
    c = _walk(3000, 3)
    sp = np.r_[np.nan, S.indicator_sigma(c)[:-1]]
    full = S.pivots(c, sp, 3.0)
    cut = 2000
    part = S.pivots(c[:cut], sp[:cut], 3.0)
    m = full[3] < cut
    assert np.allclose(full[0][m], part[0])
    assert (full[3][m] == part[3]).all()


def test_n0_table_alternating_permutation():
    p0 = S.n0_table(n_legs=400_000)
    # long runs converge to 2 / pi; every exact-run rate is between 0.55 and 0.75
    assert all(0.55 < p0[k] < 0.76 for k in range(1, 7))
    assert abs(p0[1] - 0.75) < 0.01 and abs(p0[2] - 0.6) < 0.01  # exact-run conditioning (preceding break)
    assert abs(p0[6] - 2 / math.pi) < 0.03


def test_run_lengths_structure():
    # up structure: L0 H1 L1 H2 L2 H3 with higher highs and higher lows
    price = np.array([1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 2.5])
    u, r = S.run_lengths(price)
    assert list(u[2:]) == [1, 1, 1, 1, -1]
    assert list(r[2:]) == [1, 2, 3, 4, 1]
    j, rr, y = S.struct_events(price, 2)
    assert list(j) == [3, 4, 5] and list(y) == [1, 1, 0]


def test_contraction_rate_iid():
    rng = np.random.default_rng(5)
    legs = rng.random(200_000) + 0.01
    s = np.where(np.arange(len(legs)) % 2 == 0, 1.0, -1.0)
    price = np.exp(np.cumsum(s * legs * 0.01))
    c = S.contraction(price, 4)
    f = c[c >= 0].mean()
    assert abs(f - 1 / 24) < 0.004


def test_surrogate_keeps_abs_returns():
    c = _walk(500, 9)
    cts = (np.arange(500) * 4 * 3600 * 1_000_000).astype(np.int64)
    for mode in ("N2a", "N2b"):
        s = S.surrogate_close(c, cts, mode, np.random.default_rng(0))
        assert np.allclose(np.abs(np.diff(np.log(s))), np.abs(np.diff(np.log(c))))
    s = S.surrogate_close(c, cts, "N2b", np.random.default_rng(0))
    sign = np.sign(np.diff(np.log(s))) * np.sign(np.diff(np.log(c)))
    day = cts[1:] // G.DAY_US
    for d in np.unique(day):
        assert len(set(sign[day == d])) == 1


def test_clustered_mean_and_logit():
    rng = np.random.default_rng(2)
    x = rng.normal(0.1, 1, 5000)
    cl = np.repeat(np.arange(500), 10)
    r = G.clustered_mean(x, cl)
    assert abs(r["mean"] - x.mean()) < 1e-12 and r["clusters"] == 500
    X = np.c_[np.ones(5000), rng.normal(size=5000)]
    y = (rng.random(5000) < 1 / (1 + np.exp(-(0.2 + 0.8 * X[:, 1])))).astype(float)
    f = G.logit_cluster(X, y, cl)
    assert abs(f["beta"][1] - 0.8) < 0.15
    assert G.emp_p(1.0, np.zeros(99)) == 0.01


def test_maxpain_helpers(tmp_path):
    import json
    from datetime import UTC, datetime

    from ai_trader.research.geom import maxpain_log as M

    assert M.kind_of(datetime(2026, 12, 24, 8, tzinfo=UTC)) == "daily"
    assert M.kind_of(datetime(2026, 12, 18, 8, tzinfo=UTC)) == "weekly"
    assert M.kind_of(datetime(2026, 12, 25, 8, tzinfo=UTC)) == "quarterly"
    assert M.kind_of(datetime(2027, 1, 29, 8, tzinfo=UTC)) == "monthly"
    assert M.infer_increment("BTC", 46000.0, [50000.0, 47500.0, 46000.0, 43000.0, 41000.0, 43500.0]) == 500.0
    assert M.infer_increment("BTC", 46000.0, [46100.0]) is None
    assert M.dist(100.0, 110.0, 100.0, 0.05) < 0  # ended on the level, started 10 % away
    d = tmp_path / "2026-12-23" / "0809"
    d.mkdir(parents=True)
    snap = {"as_of": "2026-12-23T08:09:00+00:00", "options": {"BTC": {"status": "ok", "underlying": 47000.0, "expiries": [
        {"expiry": "2026-12-24T08:00:00+00:00", "max_pain": 46000.0, "oi_coins": 1.0, "put_call_oi": 0.8,
         "top_call_strikes": [{"strike": 47000.0, "oi": 1}], "top_put_strikes": [{"strike": 45000.0, "oi": 1}]},
        {"expiry": "2026-12-25T08:00:00+00:00", "max_pain": 60000.0, "top_call_strikes": [], "top_put_strikes": []}]}}}
    (d / "news.json").write_text(json.dumps(snap), encoding="utf-8")
    got = M.scan_archive(tmp_path)
    assert list(got) == [("BTC", datetime(2026, 12, 24, 8, tzinfo=UTC))]  # 23.85 h before; the 25th is 47.85 h away
