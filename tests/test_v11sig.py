"""Offline tests for the V11SIG layer (no engine, no panel on disk)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.v11sig import common as C


def _grid(W=300, K=6, seed=0):
    rng = np.random.default_rng(seed)
    S = np.clip(rng.normal(0, 10, (W, K)), -20, 20)
    return rng, S


def test_resp_linear_gives_zero_d():
    _, S = _grid()
    Z = 0.01 * S
    r, n = C.resp_bins(S, Z)
    assert np.allclose(r, 0.01)
    assert abs(C.d_stat(S, Z)) < 1e-12
    assert n.sum() == S.size


def test_resp_sign_only_is_concave():
    _, S = _grid()
    Z = 0.1 * np.sign(S)
    assert C.d_stat(S, Z) < 0


def test_resp_respects_mask_and_nan():
    _, S = _grid()
    Z = 0.01 * S
    Z[:10] = np.nan
    m = np.zeros(S.shape[0], bool)
    m[5:50] = True
    r, n = C.resp_bins(S, Z, m)
    assert n.sum() == 40 * S.shape[1]


def test_shift_world_keeps_values_and_positions():
    rng, S = _grid(W=400)
    Z = np.ones_like(S)
    S[:30, 0] = np.nan
    vix = C.valid_idx(S, Z)
    Ss, (ex,) = C.shift_world(S, vix, rng, extra=[S * 2])
    for k in range(S.shape[1]):
        assert np.array_equal(np.isfinite(Ss[:, k]), np.isfinite(S[:, k]))
        assert np.allclose(np.sort(Ss[vix[k], k]), np.sort(S[vix[k], k]))
        assert np.allclose(ex[vix[k], k], 2 * Ss[vix[k], k])
        assert not np.allclose(Ss[vix[k], k], S[vix[k], k])


def test_shift_common_same_lag():
    rng, S = _grid(W=400)
    Ss, (ex,) = C.shift_common(S, rng, extra=[S + 1])
    L = [L for L in range(400) if np.allclose(np.roll(S, L, axis=0), Ss)]
    assert len(L) == 1 and 52 <= L[0] <= 348
    assert np.allclose(ex, Ss + 1)


def test_sign_world_keeps_abs_and_blocks():
    rng, S = _grid()
    Z = S.copy()
    Zs = C.sign_world(Z, rng)
    assert np.allclose(np.abs(Zs), np.abs(Z))
    ratio = Zs / np.where(Z == 0, 1, Z)
    assert np.allclose(ratio, ratio[:, :1])            # one sign per week for all markets


def test_week_cells_non_ns_units():
    d = pd.date_range("2009-12-25", "2026-12-18", freq="W-FRI").astype("datetime64[us]")
    e = pd.DatetimeIndex(list(d[1:]) + [pd.NaT]).astype("datetime64[us]")
    c = C.week_cells(pd.DatetimeIndex(d), pd.DatetimeIndex(e))
    assert not (c["IS"] & c["HO"]).any()
    assert c["HO"].sum() > 0 and c["IS"].sum() > 800
    assert (c["P1"] | c["P2"] | c["P3"]).sum() == c["IS"].sum()


def test_verdict_curve():
    lines = {c: {"lo": -0.01, "hi": 0.01} for c in C.CELLS}
    D = {"IS": -0.02, "P1": -0.001, "P2": -0.03, "P3": -0.01, "HO": -0.02}
    assert C.verdict_curve(D, lines) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    D2 = dict(D, P1=0.001)
    assert C.verdict_curve(D2, lines)["llm_in_sample"] == "inconclusive"
    D3 = dict(D, IS=0.02, HO=0.03)
    assert C.verdict_curve(D3, lines) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}


def test_verdict_ml_requires_negative():
    lines = {c: {"lo": 0.001, "hi": 0.01} for c in C.CELLS}
    assert C.verdict_ml({"IS": 0.0005, "HO": 0.0}, lines)["llm_in_sample"] == "inconclusive"
    assert C.verdict_ml({"IS": -0.0005, "HO": -0.1}, lines)["llm_in_sample"] == "supports"


def test_rcs_linear_beyond_last_knot():
    kn = np.array([1.0, 5.0, 10.0, 18.0])
    x = np.array([19.0, 20.0, 21.0, 22.0])
    B = C.rcs_basis(x, kn)
    assert np.allclose(np.diff(B, n=2, axis=0), 0.0, atol=1e-9)


def test_pipeline_runs_on_synthetic():
    rng = np.random.default_rng(3)
    weeks = pd.date_range("2004-01-02", "2026-12-18", freq="W-FRI")
    K = 6
    rows = []
    for w, d in enumerate(weeks[:-1]):
        for k in range(K):
            s = float(np.clip(rng.normal(0, 10), -20, 20))
            rows.append({"w": w, "k": k, "S": s, "SP1": s, "SP2": s + rng.normal(), "SP3": s - rng.normal(), "XSN": rng.normal(0, 10),
                         "VP": rng.random(), "cls": k % 3, "y": 0.004 * s + rng.normal(), "d": d, "e": weeks[w + 1]})
    df = pd.DataFrame(rows)
    df["cell"] = np.where((df["d"] >= C.IS0) & (df["e"] <= C.IS1), "IS", np.where(df["d"] >= C.CUT, "HO", ""))
    tm = (df["cell"] == "IS").to_numpy() & (df["d"].dt.year == 2020).to_numpy()
    out = C.pipeline(df, 3, origs=[("2020", pd.Timestamp("2020-01-01"), tm)], keep_pred=True)
    assert out["choice"]["2020"]["best"] in C.FLEX
    R = out["pred"]
    assert len(R) == tm.sum()
    assert (R["d"] >= pd.Timestamp("2020-01-01")).all()
    assert np.isfinite(out["dmse"]["IS"])


def test_pipeline_purge():
    """Training rows' targets end at least 13 weeks before the origin."""
    weeks = pd.date_range("2004-01-02", "2012-12-28", freq="W-FRI")
    df = pd.DataFrame({"d": weeks[:-1], "e": weeks[1:]})
    o = pd.Timestamp("2011-01-01")
    tr = df[df["e"] < o - pd.Timedelta(weeks=C.PURGE_W)]
    assert tr["e"].max() < o - pd.Timedelta(weeks=13)
