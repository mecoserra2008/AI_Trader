"""Offline tests for VIXST (synthetic data only)."""

import numpy as np

from ai_trader.research.vixst import common as C


def test_tercile_labels_trailing_window():
    v = np.arange(1.0, 200.0)                       # rising: each value is the max of its window -> top
    lab = C.tercile_labels(v, win=10)
    assert np.isnan(lab[:9]).all()
    assert (lab[9:] == 1).all()
    lab2 = C.tercile_labels(v[::-1].copy(), win=10)  # falling: each value is the window min -> bottom
    assert (lab2[9:] == -1).all()


def test_delta_and_delta_mat_agree():
    rng = np.random.default_rng(0)
    z = rng.normal(size=300)
    lab = rng.choice([-1.0, 0.0, 1.0], 300)
    d = C.delta(z, lab)
    assert abs(d - (z[lab == 1].mean() - z[lab == -1].mean())) < 1e-12
    assert abs(C.delta_mat(z, lab)[0] - d) < 1e-12
    L = np.stack([lab, np.roll(lab, 7)])
    dm = C.delta_mat(z, L)
    assert abs(dm[1] - C.delta(z, np.roll(lab, 7))) < 1e-12


def test_families_centred_and_lines_widest():
    rng = np.random.default_rng(1)
    n = 400
    z = rng.normal(size=n)
    lab = C.tercile_labels(np.cumsum(rng.normal(size=n + 155)), win=156)[155:]
    nw = np.full(n, 5)
    f = C.cell_families(z, lab, nw, 5.0, rng, B=300, nshift=300)
    assert set(f) == {"shift", "plant", "boot", "blockz"}
    for k in ("shift", "plant", "blockz"):
        assert abs(np.median(f[k])) < 1e-12
    ln = C.lines(f)
    assert ln["lo"] == min(v["lo"] for v in ln["per_family"].values())
    assert ln["hi"] == max(v["hi"] for v in ln["per_family"].values())


def test_verdict_rules():
    ln = {"lo": -0.1, "hi": 0.1}
    assert C.verdict_is(0.2, {"P1": 0.1, "P2": 0.1, "P3": -0.1}, ln) == "supports"
    assert C.verdict_is(0.2, {"P1": 0.1, "P2": -0.1, "P3": -0.1}, ln) == "inconclusive"
    assert C.verdict_is(-0.2, {"P1": 0.1, "P2": 0.1, "P3": 0.1}, ln) == "contradicts"
    assert C.verdict_ho("inconclusive", 0.5, ln) == "inconclusive"
    assert C.verdict_ho("supports", 0.5, ln) == "supports"
    assert C.verdict_ho("supports", -0.5, ln) == "contradicts"


def test_expanding_delta_is_purged():
    n = 200
    z = np.zeros(n)
    lab = np.tile([1.0, -1.0], n // 2)
    z[lab == 1] = 1.0
    valid = np.ones(n, bool)
    d = C.expanding_delta(z, lab, valid, min_each=5)
    # row w uses rows <= w - 2 only: changing z at rows >= w - 1 must not change d[w]
    z2 = z.copy()
    z2[50:] = 99.0
    d2 = C.expanding_delta(z2, lab, valid, min_each=5)
    assert np.allclose(d[:52], d2[:52], equal_nan=True)
    assert not np.allclose(d[53:], d2[53:])


def test_week_and_session_multipliers():
    lab = np.array([1.0, -1.0, 0.0, 1.0])
    dl = np.array([0.2, 0.2, 0.2, np.nan])
    m = C.week_mult(lab, dl, np.ones(4, bool))
    assert np.allclose(m, [np.exp(-0.1), np.exp(0.1), 1.0, 1.0])
    rows = np.array([2, 5, 9])
    s = C.session_mult(12, rows, np.array([0.5, 2.0, 3.0]))
    assert np.allclose(s, [1, 1, 0.5, 0.5, 0.5, 2, 2, 2, 2, 3, 3, 3])
