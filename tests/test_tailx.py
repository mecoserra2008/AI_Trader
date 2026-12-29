"""Offline tests for block TAILX (src/ai_trader/research/tailx; registered 246a2f1). No market data needed."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest
from scipy import stats

from ai_trader.research.tailx import common as C
from ai_trader.research.tailx import data as D
from ai_trader.research.tailx import model as M


def test_segments_and_origins():
    m = C.mondays(C.IS0, C.IS1)
    assert len(m) == 231 and m[0] == C.IS0 and m[-1] == C.IS1
    assert C.IS1 + C.TGT_D * C.DAY <= C.CUT
    seg = C.segment(C.mondays(C.IS0, C.LAKE_END))
    assert (seg == "HO").sum() == 21 and (seg == "IS").sum() == 231
    assert all(datetime.fromtimestamp(x / 1000, UTC).weekday() == 0 for x in m)
    seg_b = C.segment(C.mondays(C.HO0, C.LAKE_END), C.BROAD_END)
    assert (seg_b == "HO").sum() == 20


def test_fit_t_recovers_nu_and_scale():
    rng = np.random.default_rng(0)
    z = 0.8 * stats.t.rvs(3.5, size=60_000, random_state=rng)
    nu, s = M.fit_t(z)
    assert abs(nu - 3.5) < 0.3 and abs(s - 0.8) < 0.03
    assert M.p_exceed(4.0, nu, s) == pytest.approx(2 * stats.t.sf(4.0 / s, nu))


def test_nb_fit_recovers_slope_and_beats_base():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(0, 0.5, n)
    off = np.log(rng.uniform(5, 20, n))
    mu = np.exp(off - 0.3 + 0.8 * x)
    alpha = 0.3
    y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu))
    ff = M.fit_nb(y.astype(float), off, x[:, None])
    fb = M.fit_nb(y.astype(float), off, None)
    assert abs(ff["b"][0] - 0.8) < 0.1 and abs(ff["a"] + 0.3) < 0.1 and abs(math.exp(ff["ln_alpha"]) - alpha) < 0.1
    lf, _ = M.nb_score(ff, y.astype(float), off, x[:, None])
    lb, _ = M.nb_score(fb, y.astype(float), off, None)
    assert lf.mean() > lb.mean()
    # pmf sums to ~1
    k = np.arange(0, 400, dtype=float)
    assert np.exp(M.nb_logpmf(k, np.full_like(k, 7.0), 0.5)).sum() == pytest.approx(1.0, abs=1e-6)


def _series(n: int, z: np.ndarray, start: int) -> dict:
    ev = start + np.arange(n, dtype=np.int64) * C.H1
    return {"ev": ev, "ct": ev + C.H1, "ret": z * 0.01, "sig": np.full(n, 0.01), "z": z, "valid": np.isfinite(z)}


def test_origin_rows_counts_and_no_lookahead():
    n = 24 * 400
    z = np.zeros(n)
    start = C.ms(2021, 1, 4)
    z[24 * 300] = 5.5                     # one up exceedance on day 300
    z[24 * 350] = -4.5                    # one down exceedance on day 350
    s = _series(n, z, start)
    r = D.origin_rows("X", s, "P1")
    assert r.height > 0
    t300 = start + 300 * C.DAY
    for row in r.iter_rows(named=True):
        t = row["t"]
        own = (t - 180 * C.DAY <= t300 < t) + (t - 180 * C.DAY <= start + 350 * C.DAY < t)
        tgt = (t <= t300 < t + 30 * C.DAY) + (t <= start + 350 * C.DAY < t + 30 * C.DAY)
        assert row["O"] == own and row["N"] == tgt
        assert row["O5"] == int(t - 180 * C.DAY <= t300 < t)
        assert row["Oup"] == int(t - 180 * C.DAY <= t300 < t)
        assert row["t"] - start >= 210 * C.DAY


def test_standardise_marks_gaps_invalid():
    ev = np.array([0, 1, 2, 4], dtype=np.int64) * C.H1
    df = pl.DataFrame({"event_ts": pl.Series(ev).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                       "close_ts": pl.Series(ev + C.H1).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                       "ret": [np.nan, 0.01, -0.02, 0.03], "sigma_rbc_next": [0.01, 0.01, 0.01, 0.01]})
    s = D.standardise(df)
    assert list(s["valid"]) == [False, True, True, False]       # first: no prior sigma; last: gap before it
    assert s["z"][1] == pytest.approx(1.0) and s["z"][2] == pytest.approx(-2.0)


def test_mvt_p2_independence_limit():
    # R = I, nu large: P(>= 2 of 3 beyond 2 sigma) ~ binomial with p = 2 * norm.sf(2)
    p = 2 * stats.norm.sf(2.0)
    exact = 3 * p * p * (1 - p) + p**3
    got = M.mvt_p2(np.eye(3), 1e6, 1.0, 2.0, 400_000, 3)
    assert got == pytest.approx(exact, rel=0.08)
    # perfect correlation: P(>= 2) = P(one) = 2 * t.sf
    got1 = M.mvt_p2(np.ones((2, 2)), 4.0, 1.0, 2.0, 200_000, 4)
    assert got1 == pytest.approx(2 * stats.t.sf(2.0, 4.0), rel=0.05)


def test_dsr_monotone():
    a = C.dsr(0.3, 200, [0.1, 0.0, -0.1], 1000)
    b = C.dsr(0.05, 200, [0.1, 0.0, -0.1], 1000)
    assert a > b and 0 <= b <= 1


def test_md_chunk_matches_diary_format():
    row = {"ts": "2026-12-29T05:01:02+00:00", "kind": "test", "title": "T", "tags": ["TAILX"], "hypotheses": ["H-TAILX-1"], "links": [], "body": "b\n"}
    assert C.md_chunk(row) == "## 05:01 UTC [test] T\n_TAILX · H-TAILX-1_\n\nb\n\n\n"
