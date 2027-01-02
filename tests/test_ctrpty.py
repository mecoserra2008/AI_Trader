"""Offline tests for CTRPTY's pure pieces (no lake, no network)."""

import numpy as np

from ai_trader.research.ctrpty import common as C


def test_zrows_matches_direct():
    rng = np.random.default_rng(0)
    ev = np.arange(0, 700 * C.H4, C.H4, dtype=np.int64)
    x = rng.normal(size=700)
    z = C.zrows(ev, x)
    assert np.all(np.isnan(z[: C.Z_MIN - 1]))
    i = 650
    w = x[ev > ev[i] - C.Z_WIN_D * C.DAY][: i + 1 - int(np.searchsorted(ev, ev[i] - C.Z_WIN_D * C.DAY, side="right"))]
    lo = int(np.searchsorted(ev, ev[i] - C.Z_WIN_D * C.DAY, side="right"))
    w = x[lo:i + 1]
    assert np.isclose(z[i], (x[i] - w.mean()) / w.std(ddof=1))


def test_asof_rows_known_and_stale():
    ev = np.array([0, 4, 8, 12], np.int64) * C.H1
    kn = ev + C.H4
    j = C.asof_rows(kn, ev, np.array([3, 8, 12, 40], np.int64) * C.H1)
    assert list(j) == [-1, 1, 2, -1]            # 3 h: nothing known; 8 h: row at 4 h; 12 h: row at 8 h; 40 h: stale (> 12 h)


def test_lsr_group():
    z = np.array([1.2, -1.5, 1.2, -1.5, 0.2, np.nan])
    side = np.array([-1, 1, 1, -1, 1, 1])
    assert list(C.lsr_group(z, side)) == [1, 1, -1, -1, 0, 0]


def test_quadrant_and_alignment():
    q = C.quadrant(np.array([0.1, 0.1, -0.1, -0.1, 0.0, np.nan]), np.array([0.2, -0.2, 0.2, -0.2, 0.1, 0.1]))
    assert list(q) == [C.BL, C.BS_, C.CV, C.LQ, 0, 0]
    side = np.array([1, -1, 1, -1, 1, 1])
    assert list(C.oiq_group(q, side)) == [1, 1, -1, -1, 0, 0]
    assert list(C.oiq_group(np.array([C.BS_, C.LQ, C.BL, C.CV]), np.array([1, 1, -1, -1]))) == [0, 0, 0, 0]


def test_doi_const_removes_price():
    oi0 = np.ones((1, 12))
    oi1 = np.ones((1, 12))
    p0 = np.ones((1, 12))
    d, n = C.doi_const(oi0, oi1, p0)
    assert d[0] == 0.0 and n[0] == 12
    dn = C.doi_notional(oi0, oi1, p0, 2 * p0)       # prices doubled, OI unchanged: notional reads 'OI up'
    assert np.isclose(dn[0], np.log(2))
    d2, _ = C.doi_const(oi0[:, :5], oi1[:, :5], p0[:, :5])
    assert np.isnan(d2[0])                           # fewer than 10 coins


def test_sdiff_matches_manual():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.normal(size=n)
    side = np.where(rng.random(n) < 0.5, 1, -1)
    g = rng.choice([-1, 0, 1], size=n)
    blk = rng.integers(0, 20, size=n)
    B = C.onehot(blk)
    r = C.sdiff(y, g, side, B)
    dl = y[(side == 1) & (g == 1)].mean() - y[(side == 1) & (g == -1)].mean()
    ds = y[(side == -1) & (g == 1)].mean() - y[(side == -1) & (g == -1)].mean()
    assert np.isclose(r["D"][0], 0.5 * (dl + ds))
    assert r["se"][0] > 0 and r["sides"] == 2
    # a planted shift on the against group moves D by exactly that amount
    r2 = C.sdiff(np.where(g == 1, y + 0.3, y), g, side, B)
    assert np.isclose(r2["D"][0] - r["D"][0], 0.3)
    # vectorised over worlds equals the loop
    G = np.vstack([g, rng.permutation(g)])
    rv = C.sdiff(y, G, side, B)
    assert np.isclose(rv["D"][1], C.sdiff(y, G[1], side, B)["D"][0])


def test_sdiff_drops_thin_side():
    y = np.arange(20, dtype=float)
    side = np.array([1] * 12 + [-1] * 8)
    g = np.array([1] * 6 + [-1] * 6 + [1] * 2 + [-1] * 6)
    r = C.sdiff(y, g, side, C.onehot(np.arange(20) % 4))
    assert r["sides"] == 1 and np.isclose(r["D"][0], np.mean(y[:6]) - np.mean(y[6:12]))


def test_centre_and_boot():
    rng = np.random.default_rng(2)
    n = 300
    y = rng.normal(size=n) + 1.0
    side = np.where(rng.random(n) < 0.5, 1, -1)
    g = rng.choice([-1, 1], size=n)
    yc = C.centre_cells(y, g, side)
    for sd in (1, -1):
        for gg in (1, -1):
            assert abs(yc[(side == sd) & (g == gg)].mean()) < 1e-12
    t = np.sort(rng.integers(C.ERAS["E2"][0], C.ERAS["E2"][1], size=n))
    bw = C.boot_worlds(y, g, side, C.block_of(t), rng, 50, delta=0.5)
    assert abs(np.mean(bw["D"]) - 0.5) < 0.15


def test_swap_keeps_counts():
    rng = np.random.default_rng(3)
    g = np.array([1, 1, -1, 0, 1, -1, -1, 0])
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    W = C.swap_labels(g, strata, rng, 5)
    for w in W:
        assert sorted(w[:4]) == sorted(g[:4]) and sorted(w[4:]) == sorted(g[4:])


def test_lines_and_verdicts():
    tn = {"a": np.linspace(-2, 2, 101), "b": np.linspace(-1, 3, 101)}
    L = C.lines(tn)
    assert np.isclose(L["hi"], 2.8) and np.isclose(L["lo"], -1.8)
    cells = {"IS": {"D": 0.2, "t": 3.0, "hi": 2.0, "lo": -2.0}, "HO": {"D": 0.1, "t": 0.5, "hi": 2.5, "lo": -2.5}}
    assert C.lsr_verdicts(cells) == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}
    oc = {"E2": {"D": 0.2, "t": 3.0, "hi": 2.0, "lo": -2.0}, "E3": {"D": 0.1, "t": 1.0, "hi": 2.0, "lo": -2.0},
          "HO": {"D": -0.1, "t": -3.0, "hi": 2.5, "lo": -2.5}}
    assert C.oiq_verdicts(oc) == {"llm_in_sample": "inconclusive", "clean_holdout": "contradicts"}


def test_rw_r72_world_sign_symmetry():
    n = 300
    rng = np.random.default_rng(4)
    rc = rng.normal(0, 0.01, n)
    q = {"m": np.arange(5), "it": np.array([10, 50, 90, 130, 170]), "ro": np.zeros(n), "rh": np.abs(rc) + 0.001, "rl": -np.abs(rc) - 0.001,
         "rc": rc, "day": np.arange(n) // 24, "side": np.ones(5), "dist": np.full(5, 0.05), "den": np.full(5, 0.05)}
    r = C.rw_r72_world({"X": q}, lambda d: np.ones(len(d)))["X"]
    assert np.all(r >= -1.0 - 1e-9) and np.all(np.isfinite(r))


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "sideh" / "x.json")
