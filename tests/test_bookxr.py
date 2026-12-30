"""BOOKXR offline tests (no data files): the correlation-equivalence rule, its HAC standard error, the month-block vol ratio, the
verdict rule, the high-low spread estimators on simulated quotes, the drawdown-exceedance shares, the spot proxy's entry state,
the guarded writes and the later read's date guard."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.bookxr import common as C
from ai_trader.research.bookxr import later as L
from ai_trader.research.bookxr import premise as P
from ai_trader.research.bookxr import run as R


def test_corr_equiv_independent_passes_and_correlated_contradicts():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(3000), rng.standard_normal(3000)
    t = C.corr_equiv(a, b, reps=300, seed=2)
    assert abs(t["r"]) < 0.05 and t["pass"] and not t["contra"]
    assert t["ci90_hac"][0] < t["r"] < t["ci90_hac"][1]
    c = 0.6 * a + 0.8 * rng.standard_normal(3000)
    u = C.corr_equiv(a, c, reps=300, seed=3)
    assert u["contra"] and u["side"] == "above" and not u["pass"]
    assert u["decisive_p"] > 0.5


def test_corr_hac_se_matches_iid_rate():
    rng = np.random.default_rng(4)
    se = [C.corr_hac_se(rng.standard_normal(1000), rng.standard_normal(1000)) for _ in range(20)]
    assert np.mean(se) == pytest.approx(1 / math.sqrt(1000), rel=0.15)


def test_corr_equiv_small_sample_is_inconclusive():
    rng = np.random.default_rng(5)
    t = C.corr_equiv(rng.standard_normal(60), rng.standard_normal(60), reps=200, seed=1)
    assert not t["pass"] and not t["contra"]
    assert C.corr_equiv([1.0] * 10, [2.0] * 10)["r"] is None


def test_vol_ratio_test_on_target_and_far_off():
    rng = np.random.default_rng(6)
    idx = pd.date_range("2021-01-01", periods=1095, freq="D")
    x = rng.standard_normal(1095) * C.TGT / C.ANN
    t = C.vol_ratio_test(x, idx, reps=300, seed=1)
    assert t["ratio"] == pytest.approx(1.0, abs=0.06) and t["pass"] and t["months"] == 36
    y = x * 2.0
    u = C.vol_ratio_test(y, idx, reps=300, seed=1)
    assert u["contra"] and u["side"] == "above" and not u["pass"]
    assert C.vol_ratio_test(x[:30], idx[:30])["ratio"] is None


def test_std_verdict():
    assert C.std_verdict(True, False, True, False) == ("supports", "supports", "supports")
    assert C.std_verdict(True, False, False, False) == ("supports", "inconclusive", "inconclusive")
    assert C.std_verdict(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.std_verdict(False, True, False, False)[2] == "contradicts"
    assert C.std_verdict(True, False, False, True) == ("supports", "contradicts", "contradicts")


def test_holm_and_sidak():
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04)
    assert C.sidak(0.01, 1) == pytest.approx(0.01)
    assert C.sidak(None, 5) is None


def _quotes(n, sigma, half, rng, steps=200):
    z = rng.standard_normal((n, steps)) * sigma / math.sqrt(steps)
    lp = np.cumsum(z.ravel()).reshape(n, steps)
    side = rng.choice([-1.0, 1.0], size=(n, steps))
    tp = np.exp(lp + side * half)              # trades at bid / ask around the efficient price
    px = pd.DataFrame({"open": tp[:, 0], "high": tp.max(1), "low": tp.min(1), "close": tp[:, -1]})
    px["roll"], px["degenerate"], px["inconsistent"] = False, False, False
    return px


def test_ar_cs_track_a_known_spread():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2005-01-03", periods=3000)
    q0, q1 = _quotes(3000, 0.01, 0.0, rng), _quotes(3000, 0.01, 0.002, rng)
    q0.index, q1.index = idx, idx
    e0, e1 = R.fc_estimates(R.ar_cs(q0)), R.fc_estimates(R.ar_cs(q1))
    # the pooled AR form is unbiased under a zero spread and recovers a 20 bp half-spread; the clipped form has a vol floor
    assert e0["ar_pooled"] < 5 and e1["ar_pooled"] == pytest.approx(20, abs=6)
    assert e1["cs_month"] > e0["cs_month"] + 5
    assert e0["ar_clip"] > 10


def test_ar_cs_excludes_roll_pairs():
    rng = np.random.default_rng(8)
    px = _quotes(50, 0.01, 0.001, rng)
    px.loc[10, "roll"] = True
    e = R.ar_cs(px)
    assert not e["ok"].iloc[9] and not e["ok"].iloc[10] and e["ok"].iloc[11]


def test_model_cost_bps():
    m = {"tick": 0.25, "mult": 50.0}
    c = R.model_cost_bps(np.array([5000.0]), m)
    assert c[0] == pytest.approx(1e4 * (0.25 * 50 + 2.5) / (5000 * 50))


def test_ddl_shares_stream_weighted():
    o = pd.to_datetime(["2000-01-01", "2000-07-01"] * 2)
    Pp = pd.DataFrame({"origin": o, "sid": ["a", "a", "b", "b"], "x": [True, False, False, False]})
    s = R.ddl_shares(Pp, "x", B=50)
    assert s["pooled"] == pytest.approx(0.25) and s["stream_weighted"] == pytest.approx(0.25)
    assert s["by_stream"]["a"]["share"] == pytest.approx(0.5)


def test_ddl_origins_semiannual():
    o = R.ddl_origins()
    assert o[0] == pd.Timestamp("1935-01-01") and o[-1] == pd.Timestamp("2007-07-01") and len(o) == 146


def test_entry_state_theta():
    s = np.array([-0.5, -0.3, 0.0, 0.31, 0.9])
    assert P.entry_state(s).tolist() == [-1, 0, 0, 1, 1]


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_later_refuses_before_read_date():
    with pytest.raises(SystemExit):
        L._gate(datetime(2027, 6, 30, tzinfo=UTC), allow_changed=False)


def test_later_read_rule():
    rng = np.random.default_rng(9)
    S = {"cC": rng.standard_normal(174), "cF": rng.standard_normal(174)}
    r = L.read(S)
    assert r["verdict"] in ("supports", "inconclusive") and r["test"]["n"] == 174
    S2 = {"cC": S["cC"], "cF": S["cC"] + 0.1 * rng.standard_normal(174)}
    assert L.read(S2)["verdict"] == "contradicts"
