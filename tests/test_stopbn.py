"""STOPBN offline tests: the vectorised cap equals the pinned H-STOP1 arithmetic, the bootstrap and verdict rules, guards."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.stopbn import common as C
from ai_trader.research.stopbn import core as K


def _pinned(mae: np.ndarray, floor: float) -> float:
    from ai_trader.research.killmon.stopcap import cap_from

    return cap_from(list(mae), floor)[0]


def test_cap_fast_equals_pinned():
    rng = np.random.default_rng(1)
    for n in (0, 1, 5, 40, 300):
        mae = np.exp(rng.normal(0.3, 1.0, n))
        mae[: n // 5] = 0.0
        for fl in (0.05, 0.25, 0.5):
            x = np.log(np.maximum(mae, fl)) if n else np.zeros(0)
            assert abs(K.cap_fast(x) - _pinned(mae, fl)) < 1e-12


def test_caps_batch_equals_cap_fast():
    rng = np.random.default_rng(2)
    X = rng.normal(0.5, 0.8, (7, 50))
    b = K.caps_batch(X)
    assert np.allclose(b, [K.cap_fast(r) for r in X], rtol=0, atol=1e-12)


def test_prior_cap_is_four_with_no_winners():
    assert abs(K.cap_fast(np.zeros(0)) - 4.0) < 1e-9


def test_boot_days_point_and_order():
    rng = np.random.default_rng(3)
    mae = np.exp(rng.normal(0.0, 0.7, 200))
    ent = (np.arange(200) // 2) * C.DAY + 5
    b = K.boot_days(mae, ent, 0.05, n_boot=200, seed=4)
    assert abs(b["cap"] - _pinned(mae, 0.05)) < 1e-12
    assert b["q05"] <= b["q50"] <= b["q95"] and b["days"] == 100 and b["n"] == 200
    assert K.boot_days(mae, ent, 0.05, n_boot=200, seed=4) == b                  # seeded


def test_boot_days_clusters_by_day():
    mae = np.r_[np.full(50, 0.5), np.full(50, 6.0)]
    ent = np.r_[np.zeros(50, np.int64), np.full(50, C.DAY)]
    b = K.boot_days(mae, ent, 0.05, n_boot=300, seed=5)
    assert b["days"] == 2 and b["q95"] - b["q05"] > 1.0                         # two clusters -> wide


def test_era_verdict_rule():
    assert K.era_verdict({"q05": 4.01, "q95": 5.0}) == {"pass": True, "contra": False}
    assert K.era_verdict({"q05": 3.0, "q95": 3.99}) == {"pass": False, "contra": True}
    assert K.era_verdict({"q05": 3.9, "q95": 4.4}) == {"pass": False, "contra": False}
    assert K.era_verdict({"q05": None, "q95": None}) == {"pass": False, "contra": False}


def test_segment_verdicts():
    ok, mid, bad = {"q05": 4.2, "q95": 5.0}, {"q05": 3.8, "q95": 4.6}, {"q05": 3.0, "q95": 3.8}
    v = K.segment_verdicts({"E1": ok, "E2": ok, "E3": ok, "HO": ok})
    assert v["llm_in_sample"] == "supports" and v["clean_holdout"] == "supports"
    v = K.segment_verdicts({"E1": ok, "E2": mid, "E3": ok, "HO": ok})
    assert v["llm_in_sample"] == "inconclusive" and v["clean_holdout"] == "inconclusive"
    v = K.segment_verdicts({"E1": ok, "E2": bad, "E3": ok, "HO": bad})
    assert v["llm_in_sample"] == "contradicts" and v["clean_holdout"] == "contradicts"


def test_eras_and_effect():
    assert C.ERAS["E1"][0] == C.ms(2021, 1, 1) and C.ERAS["E3"][1] == C.CUT and C.ERAS["HO"] == (C.CUT, C.BN_END)
    assert abs(C.T_EFFECT - (4.0 + 0.94 * 2 / 3)) < 1e-12


def test_guard_refuses_outside_and_lake():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
