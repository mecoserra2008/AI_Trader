"""DESKXR offline tests (no lake, no bn1h files): statistic pieces, rules, the gap-rule simulation and the write guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_trader.research.deskxr import common as C


def test_gap_slip_sign_and_scale():
    # long stop 100, filled at 99.65 -> 35 bp beyond; short stop 100 filled at 100.6 -> 60 bp; fills at the stop -> 0
    s = C.gap_slip_bp(np.array([1, -1, 1]), np.array([100.0, 100.0, 50.0]), np.array([99.65, 100.6, 50.0]))
    assert s[0] == pytest.approx(35.0)
    assert s[1] == pytest.approx(60.0)
    assert s[2] == 0.0


def test_share_rule_pass_and_fail():
    rng = np.random.default_rng(1)
    n = 400
    wk = np.repeat(np.arange(80), 5)
    hi = (rng.random(n) < 0.08).astype(float)
    r = C.share_rule(hi, wk, seed=3, n_boot=500)
    assert r["pass"] and not r["fail"] and r["p"] < 0.05
    zero = np.zeros(n)
    z = C.share_rule(zero, wk, seed=3, n_boot=500)
    assert z["share"] == 0.0 and z["fail"] and not z["pass"]
    assert z["p"] == 1.0


def test_cluster_boot_weights_whole_clusters():
    e = np.array([1.0, 1.0, 0.0, 0.0])
    cl = np.array([7, 7, 9, 9])
    d = C.cluster_share_boot(e, cl, n_boot=200, seed=5)
    assert set(np.round(d, 6)) <= {0.0, 0.5, 1.0}


def test_cr1_share_matches_hand_value():
    e = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    cl = np.array([1, 1, 2, 2, 3, 3])
    r = C.cr1_share(e, cl, 0.0)
    m = 2 / 6
    s = np.array([1 - 2 * m, 1 - 2 * m, -2 * m])
    v = 3 / 2 * float(s @ s) / 36
    assert r["se"] == pytest.approx(np.sqrt(v))
    assert r["G"] == 3


def test_era_assignment():
    from ai_trader.research.deskxr import data as D

    t = np.array([C.ms(C.ERAS["E2122"][0]), C.ms(C.ERAS["E2324"][0]) - 1, C.ms(C.ERAS["E2526"][0]), C.ms(C.CUT) - 1, C.ms(C.CUT), 0])
    assert list(D.era_of(t)) == ["E2122", "E2122", "E2526", "E2526", "HO", "pre"]


def test_bias_rule_directions():
    from ai_trader.research.deskxr.run import bias_rule, two_seg_verdict

    rng = np.random.default_rng(2)
    up = {"B": 0.25, "boot": 0.25 + 0.02 * rng.standard_normal(2000), "se_analytic": 0.02}
    flat = {"B": 0.0, "boot": 0.02 * rng.standard_normal(2000), "se_analytic": 0.02}
    down = {"B": -0.3, "boot": -0.3 + 0.02 * rng.standard_normal(2000), "se_analytic": 0.02}
    a, b, c = bias_rule(up, "IS"), bias_rule(flat, "HO"), bias_rule(down, "IS")
    assert a["pass"] and not a["fail"]
    assert b["fail"] and b["equivalence"] and not b["pass"]
    assert c["fail"] and c["wrong_sign"]
    assert two_seg_verdict(a, a)["overall"] == "supports"
    assert two_seg_verdict(a, b)["overall"] == "contradicts"


def test_gap_rule_simulation_exact():
    from ai_trader.research.deskxr.premise import null_n3

    r = null_n3()
    assert r["all_ok"], [c for c in r["cases"] if not c["ok"]]


def test_guard_refuses_outside_outputs(tmp_path: Path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
