"""D2GATE offline tests (synthetic data only; no lake, no klines, no network)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.d2gate import common as C
from ai_trader.research.d2gate import data as DA
from ai_trader.research.d2gate import stats as ST


def test_registered_constants():
    assert C.TARGET == (30, 90) and C.D2_WIN == (-5, 30)
    assert C.N_BASE == 8 and C.RR_H0 == 1.2 and C.RR_H1 == 1.5
    assert C.CUT == C.ms(2026, 7, 1) and C.BN_END == C.ms(2026, 12, 20)
    assert C.segment_of(C.ms(2026, 6, 17, 18)) == "IS" and C.segment_of(C.ms(2026, 7, 2, 12, 30)) == "HO"
    assert C.segment_of(C.ms(2026, 12, 21)) is None


def test_baseline_days_skip_event_days():
    t = C.ms(2026, 3, 11, 12, 30)
    evd = {(t - 2 * C.WEEK) // C.DAY * C.DAY, (t - 5 * C.WEEK) // C.DAY * C.DAY}
    ks = C.baseline_days(t, evd)
    assert ks == [1, 3, 4, 6, 7, 8, 9, 10]
    assert len(C.baseline_days(t, {(t - k * C.WEEK) // C.DAY * C.DAY for k in range(1, 12)})) == 5


def test_placebo_time_moves_to_earlier_non_event_day():
    t = C.ms(2026, 3, 11, 12, 30)
    assert C.placebo_time(t, set()) == t - C.DAY
    assert C.placebo_time(t, {(t - C.DAY) // C.DAY * C.DAY}) == t - 2 * C.DAY
    assert C.placebo_time(t, {(t - d * C.DAY) // C.DAY * C.DAY for d in (1, 2, 3)}) is None


def test_cut_offsets_and_alignment():
    t = C.ms(2026, 3, 11, 12, 30)
    bins = np.arange(t - 70 * C.DAY, t + C.DAY, C.B5, dtype=np.int64)
    y = np.zeros(len(bins))
    y[np.searchsorted(bins, t + 30 * C.MIN)] = 1.0             # first target bin on the release day
    y[np.searchsorted(bins, t - C.WEEK + 85 * C.MIN)] = 1.0    # last target bin, one week back
    y[np.searchsorted(bins, t + 90 * C.MIN)] = 1.0             # just outside the target
    js = {"bin_ms": bins, "y": y, "ok": np.ones(len(bins), bool)}
    c = DA.cut(js, t, [1, 2], *C.TARGET)
    assert len(c["k"]) == 3 * 12
    assert sorted(set(c["off_min"].tolist())) == list(range(30, 90, 5))
    assert c["y"][c["k"] == 0].sum() == 1 and c["y"][c["k"] == 1].sum() == 1 and c["y"][c["k"] == 2].sum() == 0


def test_cut_missing_bins_are_not_ok():
    t = C.ms(2026, 3, 11, 12, 30)
    bins = np.arange(t, t + 60 * C.MIN, C.B5, dtype=np.int64)       # no bins for the baseline day, partial release day
    js = {"bin_ms": bins, "y": np.ones(len(bins)), "ok": np.ones(len(bins), bool)}
    c = DA.cut(js, t, [1], *C.TARGET)
    assert c["ok"][c["k"] == 1].sum() == 0
    assert c["ok"][c["k"] == 0].sum() == 6 and c["y"][c["k"] == 0].sum() == 6


def test_eligible_pairs_warmup():
    t = C.ms(2026, 3, 11, 12, 30)
    ks = list(range(1, 9))
    first = (t - 8 * C.WEEK) // C.DAY * C.DAY - 30 * C.DAY
    assert DA.eligible_pairs(first, t, ks)
    assert not DA.eligible_pairs(first + C.DAY, t, ks)
    assert not DA.eligible_pairs(first, t, ks[:7])


def _tab(rr: float, n_rel: int = 60, coins: int = 5, base: float = 0.01, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_rel):
        for c in range(coins):
            for k in range(9):
                for off in range(-30, 180, 5):
                    lam = base * (rr if (k == 0 and 30 <= off < 90) else 1.0)
                    rows.append((f"C{c}", e, "cpi", k, off, True, float(rng.random() < lam)))
    return pl.DataFrame(rows, schema=["symbol", "release_ms", "kind", "k", "off_min", "ok", "y"], orient="row")


def test_pair_sums_counts():
    tab = _tab(1.0, n_rel=3, coins=2)
    ps = ST.pair_sums(tab, *C.TARGET)
    assert ps.height == 6
    assert (ps["N"] == 12).all() and (ps["M"] == 96).all()


def test_rule_high_low_and_empty():
    hi = ST.rule(ST.pair_sums(_tab(4.0, seed=1), *C.TARGET), n_boot=500)
    assert hi["rr"] > 2 and hi["pass"] and not hi["fail"]
    assert hi["glm"]["rr"] == pytest.approx(hi["rr"], rel=1e-6)
    lo = ST.rule(ST.pair_sums(_tab(0.3, n_rel=200, seed=2), *C.TARGET), n_boot=500)
    assert not lo["pass"] and lo["fail"]
    empty = ST.rule(ST.pair_sums(_tab(1.0, n_rel=1).head(0), *C.TARGET), n_boot=10)
    assert empty["rr"] is None and not empty["pass"] and not empty["fail"]


def test_rr_of_zero_baseline():
    assert ST.rr_of([1], [12], [0], [96]) is None
    assert ST.rr_of([2], [12], [4], [96]) == pytest.approx(4.0)


def test_power_and_two_part_and_holm():
    assert ST.power(0.10, 1.5) == pytest.approx(0.5, abs=0.01)
    assert ST.power(0.27, 2.0) < ST.power(0.10, 2.0)
    assert ST.power(None, 2.0) is None
    assert ST.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_part(True, False, False, False) == ("supports", "inconclusive", "inconclusive")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert ST.two_part(False, True, False, False)[2] == "contradicts"
    h = ST.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.08) and h["c"] == pytest.approx(0.5)
    assert ST.sidak(0.01, 1) == pytest.approx(0.01) and math.isclose(ST.sidak(0.0, 100), 0.0)


def test_guard_refuses_outside_out(tmp_path):
    with pytest.raises(SystemExit):
        C.guard(tmp_path / "x.json")
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
