"""CAPTRUE offline tests (no lake, no casclong files)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.captrue import common as C
from ai_trader.research.captrue import core as K


def test_every_module_imports():
    # run.py shipped at the premise commit with a syntax error (never imported there); this import guards against a repeat
    import importlib

    for m in ("common", "data", "core", "premise", "run", "later", "record"):
        importlib.import_module(f"ai_trader.research.captrue.{m}")


def test_guard_refuses_outside_and_lake(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "captrue" / "x.json")


def test_shadow_cap_shrinkage_and_bounds():
    assert K.shadow_cap(np.array([]))[0] == 4.0
    x = np.full(50, 5.0)
    cap, n = K.shadow_cap(x, n0=50)
    assert n == 50 and abs(cap - 4.5) < 1e-12
    assert K.shadow_cap(np.full(1000, 9.0))[0] == C.SH_BOUNDS[1]
    assert K.shadow_cap(np.full(1000, 1.0))[0] == C.SH_BOUNDS[0]


def test_shadow_path_is_causal_and_windowed():
    W = C.WEEK
    ent = [(10 * W, 1.0, 9.0), (70 * W, 1.0, 9.0)]          # resolved at week 10 and week 70
    caps = K.shadow_path_from(ent, [10 * W, 11 * W, 63 * W, 71 * W])
    assert caps[0] == 4.0                                      # exit == Monday is not yet known
    assert caps[1] > 4.0                                       # known after it resolves
    assert caps[2] == 4.0                                      # out of the 52-week window
    assert caps[3] > 4.0
    assert K.shadow_path_from([(5 * W, 0.0, 9.0)], [6 * W]) == [4.0]   # losers never enter


def test_truth_boot_and_verdict():
    rng = np.random.default_rng(0)
    mae = np.exp(rng.normal(np.log(4.3) - 1.2816 * 0.6, 0.6, 3000))
    ent = (np.arange(3000) // 5) * C.DAY
    b = K.truth_boot(mae, ent, n_boot=300)
    assert abs(b["q90"] - 4.3) < 0.2 and b["days"] == 600
    assert K.truth_verdict(b)["pass"]
    assert K.truth_verdict({"q05": 4.9, "q95": 5.5})["contra"]
    assert K.truth_verdict({"q05": 3.0, "q95": 3.7})["contra"]
    v = K.truth_segments({"IS": {"pass": True, "contra": False}, "HO": {"pass": False, "contra": False}})
    assert v == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}


def test_stationary_idx_shape_and_range():
    rng = np.random.default_rng(1)
    i = K.stationary_idx(100, 13, rng)
    assert len(i) == 100 and i.min() >= 0 and i.max() < 100
    runs = np.mean(np.diff(i) == 1)
    assert runs > 0.8                                          # mostly contiguous with mean block 13


def test_contest_prefers_the_tracking_rule():
    rng = np.random.default_rng(2)
    T = 4.4
    t_mae = np.exp(rng.normal(np.log(T) - 1.2816 * 0.5, 0.5, 400))
    t_ent = np.sort(rng.integers(0, 100 * C.WEEK, 400))
    Tst = float(np.quantile(t_mae, 0.9))
    shadow = np.full(100, Tst)
    coded = np.full(100, 5.2)
    r = K.contest(shadow, coded, Tst, t_ent, t_mae, n_boot=300)
    assert r["d1"] < 0 and r["d2"] < 0 and r["err_shadow"] == 0.0
    r2 = K.contest(np.full(100, 5.0), coded, Tst, t_ent, t_mae, n_boot=300)
    assert not r2["pass"]


def test_contest_segments_rule():
    ok = {"pass": True, "contra": False}
    no = {"pass": False, "contra": False}
    bad = {"pass": False, "contra": True}
    cells = {k: no for k in C.SH_IS + C.SH_HO}
    assert K.contest_segments(cells, ok, ok) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert K.contest_segments(cells, no, ok)["llm_in_sample"] == "inconclusive"
    assert K.contest_segments(cells, no, ok)["clean_holdout"] == "inconclusive"
    assert K.contest_segments(cells | {"byL:IS": bad}, ok, ok)["llm_in_sample"] == "contradicts"
    assert K.contest_segments(cells, bad, ok)["llm_in_sample"] == "contradicts"
    assert K.contest_segments(cells, ok, bad)["clean_holdout"] == "contradicts"


def test_pooled_means_draws():
    rng = np.random.default_rng(3)
    cells = {k: {"d1": -0.2, "d2": -0.1, "_d1": rng.normal(-0.2, 0.05, 500), "_d2": rng.normal(-0.1, 0.05, 500)} for k in C.SH_IS}
    po = K.pooled(cells, C.SH_IS)
    assert abs(po["D1"] + 0.2) < 1e-12 and po["pass"] and not po["contra"]
    assert po["D2_q95"] - po["D2_q05"] < 0.1                  # pooling four independent segments halves the spread
