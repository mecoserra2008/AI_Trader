"""Offline tests of D2SCOPE's statistics and clock logic (synthetic data; no lake, no bn1h)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.d2scope import common as C
from ai_trader.research.d2scope import cost as CO
from ai_trader.research.d2scope import data as DA
from ai_trader.research.d2scope import stats as ST


def test_qmle_equals_ratio_of_sums():
    rng = np.random.default_rng(1)
    N, D = rng.chisquare(1, 30) * 2, rng.chisquare(4, 30) / 4
    q = ST.qmle(N, D)
    assert q["rr"] == pytest.approx(N.sum() / D.sum(), rel=1e-12)
    assert q["se_log"] > 0 and 0 <= q["p"] <= 1


def test_era_clause():
    assert ST.era_clause({"E1": 1.1, "E2": 1.3, "E3": 1.01}) == (True, 0)
    assert ST.era_clause({"E1": 0.9, "E2": 0.8, "E3": 2.0}) == (False, 2)
    assert ST.era_clause({"E1": None, "E2": 1.3, "E3": 1.5}) == (False, 0)


def test_decide_primary():
    rng = np.random.default_rng(2)
    ref = rng.normal(1.2, 0.15, 2000)
    era_refs = {e: rng.normal(1.2, 0.3, 2000) for e in C.IS_ERAS}
    assert ST.decide_primary(2.5, {"E1": 1.5, "E2": 3.0, "E3": 2.0}, ref, era_refs)["verdict"] == "supports"
    assert ST.decide_primary(2.5, {"E1": 0.9, "E2": 3.0, "E3": 2.0}, ref, era_refs)["verdict"] == "inconclusive"
    assert ST.decide_primary(0.6, {"E1": 1.1, "E2": 1.05, "E3": 1.02}, ref, era_refs)["verdict"] == "contradicts"
    # two eras far below their boundary reference contradict even with a middling pooled RR
    d = ST.decide_primary(1.3, {"E1": 0.2, "E2": 0.25, "E3": 3.0}, ref, era_refs)
    assert d["eras_sig_low"] == 2 and d["verdict"] == "contradicts"
    # the ideation's raw clause (two eras < 1.0) alone no longer contradicts
    d = ST.decide_primary(1.3, {"E1": 0.95, "E2": 0.97, "E3": 2.0}, ref, era_refs)
    assert d["contradicts_by_ideation_era_clause"] and d["verdict"] != "contradicts"


def test_era_of_and_dst_hours():
    assert C.era_of(C.ms(2022, 12, 14, 19)) == "E1"
    assert C.era_of(C.ms(2024, 7, 31, 18)) == "E3"
    assert C.era_of(C.ms(2026, 12, 9, 19)) == "HO"
    ms = DA.et_hour_ms(["2025-07-30", "2025-01-29"], 15)
    assert [int(x // C.H1 % 24) for x in ms] == [19, 20]


def test_cost_classify():
    t = C.ms(2026, 12, 9, 19)                   # 14:00 ET in EST
    f = np.array([t], np.int64)
    assert CO.classify(t - 5 * C.MIN, f)[0] == "d2"
    assert CO.classify(t + 30 * C.MIN, f)[0] == "d2"
    assert CO.classify(t + 68 * C.MIN, f)[0] == "add90"      # the 20:08 UTC desk session
    assert CO.classify(t + 90 * C.MIN, f)[0] == "add90"
    assert CO.classify(t + 120 * C.MIN, f)[0] == "add120"
    assert CO.classify(t + 121 * C.MIN, f)[0] is None
    assert CO.classify(t - 6 * C.MIN, f)[0] is None


def test_placebo_stats_recovers_injection():
    from ai_trader.research.relgap import placebo as RPL

    rng = np.random.default_rng(3)
    days = DA.day_grid("2023-01-01", "2025-01-01")
    pos = {d: i for i, d in enumerate(days)}
    X = rng.chisquare(1, (len(days), 6))
    med = np.full(X.shape, 1.0)
    evd: set[int] = set()
    an = []
    for d in days:
        if d[8:10] == "15" and d >= "2023-06-01":
            ks = C.baseline_ks(C.et_ms(d, 14), evd)
            an.append((C.et_ms(d, 14), d, [C.add_days(d, -7 * k) for k in ks]))
    pool = RPL.pool(days, {a[1] for a in an}, evd, nyse_only=False)
    sim = ST.placebo_stats(X, pos, an, pool, evd, (1.0, 3.0), 60, 5, None, None, med, eras=None, min_rel=8)
    m1, m3 = np.nanmedian(sim["pooled"][1.0]), np.nanmedian(sim["pooled"][3.0])
    assert 0.7 < m1 < 1.3
    assert 2.3 < m3 / m1 < 3.7
