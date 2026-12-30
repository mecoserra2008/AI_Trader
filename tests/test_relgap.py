"""RELGAP offline tests (synthetic data only; no file under data/ is read)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.relgap import common as C
from ai_trader.research.relgap import data as DA
from ai_trader.research.relgap import stats as ST


def _months(k: int, rel_scale: float, seed: int, n_rel: int = 2, n_ctl: int = 15) -> dict:
    rng = np.random.default_rng(seed)
    return {"months": np.arange(k), "A_rel": np.array([np.sum(rng.standard_normal(n_rel) ** 2) * rel_scale for _ in range(k)]),
            "N_rel": np.full(k, float(n_rel)), "A_ctl": np.array([np.sum(rng.standard_normal(n_ctl) ** 2) for _ in range(k)]),
            "N_ctl": np.full(k, float(n_ctl)), "rel_days": k * n_rel}


def test_q_point_is_ratio_of_means():
    T = {"months": np.arange(2), "A_rel": np.array([2.0, 4.0]), "N_rel": np.array([1.0, 1.0]), "A_ctl": np.array([1.0, 1.0]),
         "N_ctl": np.array([1.0, 1.0]), "rel_days": 2}
    assert ST.q_point(T) == pytest.approx(3.0)


def test_q_test_detects_large_effect_and_not_null():
    assert ST.q_test(_months(36, 4.0, 1))["pass"]
    r = ST.q_test(_months(36, 1.0, 2))
    assert not r["fail"] or r["Q"] < 1
    assert 0.5 < r["Q"] < 2.0


def test_q_test_few_releases_inconclusive():
    T = _months(36, 4.0, 3)
    T["rel_days"] = 5
    assert ST.q_test(T)["verdict"] == "inconclusive"


def test_q_test_contradicts_when_release_smaller():
    assert ST.q_test(_months(60, 0.2, 4))["fail"]


def test_rr_test_rule():
    rng = np.random.default_rng(5)
    D = np.ones(40)
    assert ST.rr_test(rng.chisquare(1, 40) * 4, D, 1.2, 1.5)["pass"]
    assert ST.rr_test(rng.chisquare(1, 40) * 0.3, D, 1.2, 1.5)["fail"]
    assert ST.rr_test(np.ones(3), np.ones(3), 1.2, 1.5)["verdict"] == "inconclusive"


def test_rr_test_drops_releases_without_pairs():
    N = np.array([2.0, 0.0, 2.0] * 5)
    D = np.array([1.0, 0.0, 1.0] * 5)
    r = ST.rr_test(N, D, 1.2, 1.5)
    assert r["releases"] == 10 and r["rr"] == pytest.approx(2.0)


def test_two_part_and_eras():
    assert ST.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    res = {"A": {"pass": True}, "B": {"pass": False, "fail": False}}
    assert ST.eras_verdict(res, ("A", "B")) == "inconclusive"
    res["B"]["fail"] = True
    assert ST.eras_verdict(res, ("A", "B")) == "contradicts"


def test_month_totals_and_mask_sentinel():
    D = {"ds": np.array(["2024-01-02", "2024-01-03", "2024-02-01"]), "month": np.array([202401, 202401, 202402]),
         "rel": np.array([True, False, False]), "ctl": np.array([False, True, True]), "g2": np.array([4.0, 1.0, 2.0])}
    T = DA.month_totals(D)
    assert list(T["A_rel"]) == [4.0, 0.0] and list(T["A_ctl"]) == [1.0, 2.0] and T["rel_days"] == 1


def test_bar_hour_dst():
    assert DA.bar_hour_0830("2025-07-15") == 12
    assert DA.bar_hour_0830("2025-01-15") == 13
    assert DA.bar_hour_0830("2026-03-06") == 13 and DA.bar_hour_0830("2026-03-11") == 12


def test_pairs_matrix_rules():
    days = DA.day_grid("2026-01-01", "2026-04-01")
    pos = {d: i for i, d in enumerate(days)}
    X = np.ones((len(days), 2))
    X[pos["2026-03-10"]] = [4.0, 9.0]
    bds = [C.add_days("2026-03-10", -7 * k) for k in range(1, 9)]
    pm = DA.pairs_matrix(X, pos, [(0, "2026-03-10", bds)])
    assert pm["N"][0] == 13.0 and pm["D"][0] == 2.0 and pm["pairs"][0] == 2
    X[[pos[b] for b in bds[:5]], 1] = np.nan                 # only 3 valid baselines for unit 1 -> dropped
    pm = DA.pairs_matrix(X, pos, [(0, "2026-03-10", bds)])
    assert pm["pairs"][0] == 1 and pm["N"][0] == 4.0
    pm = DA.pairs_matrix(X, pos, [(0, "2026-03-10", bds[:7])])   # fewer than 8 baseline dates -> no pair
    assert pm["pairs"][0] == 0


def test_et_helpers():
    assert C.et_date(C.ms(2026, 1, 1, 3)) == "2025-12-31"
    assert C.et_ms("2026-07-15", 8, 30) == C.ms(2026, 7, 15, 12, 30)
    assert C.month_of("2026-07-15") == 202607


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_calib_rule():
    ref = np.linspace(0.5, 1.5, 999)
    r = ST.calib_rule(2.0, ref, True)
    assert r["pass"] and not r["fail"] and r["p_cal"] == pytest.approx(1 / 1000)
    assert not ST.calib_rule(2.0, ref, False)["pass"]
    assert ST.calib_rule(0.4, ref, False)["fail"]
    assert ST.calib_rule(1.0, ref, True)["verdict"] == "inconclusive"
    assert ST.calib_rule(None, ref, True)["verdict"] == "inconclusive"


def test_trailing_median_is_point_in_time_and_skips_release_rows():
    X = np.arange(100, dtype=float)[:, None]
    excl = np.zeros(100, bool)
    excl[90:100] = True
    M = DA.trailing_median(X, excl, window=10, min_n=5)
    assert np.isnan(M[9, 0]) and M[10, 0] == pytest.approx(4.5)       # days 0..9 only (day 10 excluded)
    assert M[95, 0] == pytest.approx(87.0)                              # rows 85..89 only (90..94 are release rows)


def test_winsorised_pairs():
    days = DA.day_grid("2026-01-01", "2026-04-01")
    pos = {d: i for i, d in enumerate(days)}
    X = np.ones((len(days), 1))
    X[pos["2026-03-10"]] = 1000.0
    med = np.ones_like(X)
    bds = [C.add_days("2026-03-10", -7 * k) for k in range(1, 9)]
    pm = DA.pairs_matrix(X, pos, [(0, "2026-03-10", bds)], med=med, cap_k=50.0)
    assert pm["N"][0] == 50.0 and pm["D"][0] == 1.0
    pm = DA.pairs_matrix(X, pos, [(0, "2026-03-10", bds)], med=med, cap_k=50.0, mult=0.01)
    assert pm["N"][0] == pytest.approx(10.0)
