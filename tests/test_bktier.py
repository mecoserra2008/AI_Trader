"""Offline tests for BKTIER (synthetic streams only; nothing real is read)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.bktier import common as C
from ai_trader.research.bktier import run as R


def _panel(n: int = 40, seed: int = 1, start: str = "2010-01-01", end: str = "2026-12-22", drift: float = 0.0) -> C.Panel:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="D")
    X = rng.standard_normal((len(idx), n)) * 0.01
    X[:, : n // 4] += drift
    cols = [f"{'AAA' if j % 2 else 'BBB'}|s{j}" for j in range(n)]
    W = pd.DataFrame(X, index=idx, columns=cols)
    W.iloc[:2000, -1] = np.nan                                  # a late starter
    W.iloc[-400:, -2] = np.nan                                  # a dead stream
    return C.Panel(W=W, drop=())


def test_cells_logic():
    df = pd.DataFrame({"is_p": [0.1, 0.1, 0.1, 0.2, 0.1], "is_mean": [1, 1, 1, 1, -1], "ho_nz": [20, 20, 5, 20, 20],
                       "ho_mean": [1, -1, 1, 1, 1]})
    assert list(C.cells(df, 0.15)) == ["candidate", "fails_HO_sign", "candidate_IS_only", "no", "no"]
    assert list(C.cells(df, 0.05)) == ["no"] * 5


def test_point_in_time_selection():
    P = _panel()
    T = pd.Timestamp("2020-07-01")
    o1 = C.Origin(P, T)
    W2 = P.W.copy()
    W2.loc[T:] = 999.0                                           # anything on or after T must not move the selection
    P2 = C.Panel(W=W2, drop=())
    o2 = C.Origin(P2, T)
    assert o1.E == o2.E and list(o1.S) == list(o2.S)
    assert np.allclose(o1.scale, o2.scale)
    assert o1.a == T and o1.b == pd.Timestamp("2021-06-30")


def test_eligibility_rules():
    P = _panel()
    o = C.Origin(P, pd.Timestamp("2016-07-01"))
    assert P.sids[-1] not in o.E                                 # starts 2015-06: < 36 months before T - 6 months
    o2 = C.Origin(P, pd.Timestamp("2026-01-01"))
    assert P.sids[-2] not in o2.E                                # dead (last booking > 31 days before T)
    assert o2.a == C.CUT and o2.b == C.END                       # HO origin's window


def test_window_truncation():
    a, b = C.window(pd.Timestamp("2024-07-01"), 24)
    assert b == pd.Timestamp("2026-06-30")
    a, b = C.window(pd.Timestamp("2025-07-01"), 6)
    assert b == pd.Timestamp("2025-12-31")


def test_pick_mats_sizes_and_families():
    P = _panel(drift=0.002)
    origs = [C.Origin(P, T) for T in C.ORIGINS_IS[:3]]
    rng = np.random.default_rng(0)
    mats = C.pick_mats(origs, 50, rng)
    for o, M in zip(origs, mats):
        if o.k == 0:
            continue
        for f in ("random", "random_persistent", "famperm"):
            assert np.allclose(M[f].sum(0), 1.0)
            assert ((M[f] > 0).sum(0) == o.k).all()
        need = {f: int((o.fam[o.S] == f).sum()) for f in np.unique(o.fam)}
        for r in range(5):
            got = {f: int(((M["famperm"][:, r] > 0) & (o.fam == f)).sum()) for f in need}
            assert got == need


def test_aud_read_and_verdict():
    P = _panel(drift=0.003)
    origs = [C.Origin(P, T) for T in C.ORIGINS_IS[:3]]
    assert all(o.k > 0 for o in origs)
    r = R.aud_read(origs, np.random.default_rng(0), reps=100)
    assert set(r["lines"]["families"]) == {"random", "random_persistent", "famperm", "boot_centred"}
    assert r["verdict"] in ("supports", "contradicts", "inconclusive")
    assert r["lines"]["lo"] <= r["lines"]["hi"]
    L = {"lo": -0.5, "hi": 0.5}
    assert C.verdict(0.6, L, 0.1) == "supports"
    assert C.verdict(0.6, L, -0.1) == "inconclusive"
    assert C.verdict(-0.6, L) == "contradicts"
    assert C.verdict(0.4, L) == "inconclusive"


def test_world_calib_size_zero_world():
    P = _panel(n=60, seed=3)
    origs = [C.Origin(P, T) for T in C.ORIGINS_IS[:4]]
    origs = [o for o in origs if o.k]
    if not origs:
        pytest.skip("no selection in the synthetic draw")
    rng = np.random.default_rng(1)
    mats = C.pick_mats(origs, 60, rng)
    cal = C.world_calib(origs, mats, 0.0, 60, rng, 0.5, -0.5)
    assert 0.0 <= cal["supports_rate"] <= 0.2


def test_robfilt_point_in_time_and_counts():
    P = _panel(n=30, seed=5, drift=0.001)
    m = pd.Timestamp("2018-03-01")
    d1 = C.robfilt_month(P, m)
    W2 = P.W.copy()
    W2.loc[m:] = -5.0
    d2 = C.robfilt_month(C.Panel(W=W2, drop=()), m)
    assert list(d1["flag"]) == list(d2["flag"]) and list(d1["elig"]) == list(d2["elig"])
    RF = C.RobFilt(P, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-06-01"))
    c = RF.counts()
    assert c["n_months"] == 6 and c["selected_mean"] <= c["eligible_mean"]
    Bk = RF.book_matrix(20, np.random.default_rng(0))
    assert Bk.shape[1] == 2 + 3 * 20
    bS, bE = RF.books()
    assert np.allclose(Bk[:, 0], bS) and np.allclose(Bk[:, 1], bE)


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "bookx" / "x.json")


def test_arm_helpers():
    P = _panel(drift=0.003)
    o = C.Origin(P, C.ORIGINS_IS[1])
    assert o.k > 0
    d = R.hrp_D(P, o)
    assert np.isfinite(d)
    q = R.sub_origin(o, o.fam == "AAA")
    assert all(C.prefix(s) == "AAA" for s in q.E)
    assert q.F.shape[1] == len(q.E) and all(q.E[i] in [o.E[j] for j in o.S] for i in q.S)
    rf = R.rf_read(C.RobFilt(P, pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-01")), np.random.default_rng(0), reps=30)
    assert rf["verdict"] in ("supports", "contradicts", "inconclusive") and "boot_centred" in rf["lines"]["families"]
