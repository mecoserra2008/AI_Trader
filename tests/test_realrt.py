"""Offline tests for REALRT (synthetic data only)."""

import numpy as np
import pandas as pd

from ai_trader.research.realrt import common as C
from ai_trader.research.realrt import run as R


def _synth(n=600, beta=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    es = rng.normal(size=n)
    t = 0.3 * es + rng.normal(size=n)
    v = beta * x + 0.2 * es + rng.standard_t(6, size=n)
    return v, x, C.controls(n, es, t), rng


def test_slope_equals_full_ols_and_rows():
    v, x, Cm, _ = _synth()
    b = C.slope(v, x, Cm)
    full = C.ols(v, np.column_stack([x, Cm]))
    assert abs(b - full[0]) < 1e-10
    X = np.stack([x, np.roll(x, 5)])
    bs = C.slope(v, X, Cm)
    assert abs(bs[0] - b) < 1e-10 and abs(bs[1] - C.slope(v, np.roll(x, 5), Cm)) < 1e-10


def test_boot_slopes_identity_index():
    v, x, Cm, _ = _synth(n=200)
    idx = np.tile(np.arange(200), (3, 1))
    assert np.allclose(C.boot_slopes(v, x, Cm, idx), C.slope(v, x, Cm))


def test_families_centred_and_lines_widest():
    v, x, Cm, rng = _synth()
    f = C.cell_families(v, x, Cm, rng, B=300, nshift=300)
    assert set(f) == {"shift", "plant", "boot", "blockz"}
    for k in ("shift", "plant", "blockz"):
        assert abs(np.median(f[k])) < 1e-12
    ln = C.lines(f)
    assert ln["lo"] == min(z["lo"] for z in ln["per_family"].values())
    assert ln["hi"] == max(z["hi"] for z in ln["per_family"].values())
    assert ln["lo"] < 0 < ln["hi"]


def test_shift_family_min_shift_and_short_cells():
    assert C.shifts(600)[0] == C.MIN_SHIFT and C.shifts(600)[-1] == 600 - C.MIN_SHIFT
    s = C.shifts(23)
    assert s[0] == 5 and s[-1] == 18


def test_planted_beta_is_detected_and_null_is_not():
    v, x, Cm, rng = _synth(n=1000, beta=0.3, seed=3)
    ln = C.lines(C.cell_families(v, x, Cm, rng, B=400))
    assert C.slope(v, x, Cm) > ln["hi"]
    v0, x0, C0, rng0 = _synth(n=1000, beta=0.0, seed=4)
    ln0 = C.lines(C.cell_families(v0, x0, C0, rng0, B=400))
    assert ln0["lo"] < C.slope(v0, x0, C0) < ln0["hi"]


def test_verdict_rules():
    ln = {"lo": -0.1, "hi": 0.1}
    assert C.verdict_is(0.2, {"P1": 0.1, "P2": 0.05, "P3": -0.1}, ln) == "supports"
    assert C.verdict_is(0.2, {"P1": 0.1, "P2": -0.05, "P3": -0.1}, ln) == "inconclusive"
    assert C.verdict_is(-0.2, {"P1": 0.1, "P2": 0.05, "P3": 0.1}, ln) == "contradicts"
    assert C.verdict_ho("supports", 0.2, ln) == "supports"
    assert C.verdict_ho("inconclusive", 0.2, ln) == "inconclusive"
    assert C.verdict_ho("inconclusive", -0.2, ln) == "contradicts"


def _weeks(n=1150, seed=5):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2005-01-07", periods=n, freq="W-FRI")
    W = pd.DataFrame({"row": np.arange(n), "t": t, "n": 5, "h_prev": 1e-4})
    W["ret"] = rng.normal(0, 0.02, n)
    W["v"] = W["ret"] / np.sqrt(W["h_prev"] * W["n"])
    for c in ("es", "d_DFII10", "d_T10YIE", "d_DGS10", "d_DFII10_fri", "d_T10YIE_fri", "d_DGS10_fri", "d_DGS2"):
        W[c] = rng.normal(0, 0.1, n)
    W["v_Bond"] = rng.normal(size=n)
    W["cell_IS"] = np.asarray(t <= C.IS1)
    for p, (a, b) in C.PERIODS.items():
        W[f"cell_{p}"] = W["cell_IS"] & np.asarray((t >= a) & (t <= b))
    W["cell_HO"] = False
    return W


def test_run_helpers_on_synthetic_weeks():
    W = _weeks()
    sd = C.sds(W)
    rng = np.random.default_rng(0)
    a = R.arm(W, sd, rng, "IS", x="d_DGS10", ctrl=("es",))
    assert a["n"] == int(W["cell_IS"].sum()) and a["lo"] < a["hi"]
    assert R.arm(W, sd, rng, "HO") == {"n": 0}
    fw = R.four_week(W, sd, rng)
    assert fw["n"] == int(W["cell_IS"].sum()) // 4
    v, x, Cm, m = C.design(W, "IS", sd=sd)
    Wi = W[m].reset_index(drop=True)
    lens = [int(Wi[f"cell_{p}"].sum()) for p in C.PERIODS]
    bp = {p: C.slope(v[Wi[f"cell_{p}"].to_numpy()], x[Wi[f"cell_{p}"].to_numpy()], Cm[Wi[f"cell_{p}"].to_numpy()]) for p in C.PERIODS}
    ps = R.placebo_splits(v, x, Cm, lens, bp)
    assert 0.0 <= ps["p_sd_ge_real"] <= 1.0 and ps["n_offsets"] > 100


def test_guard_refuses_lake_and_foreign_dirs():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "vixst" / "x.json")
