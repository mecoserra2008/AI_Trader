"""TSTOPBY offline tests (synthetic streams only; no data file is read)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.edge20 import common as E20
from ai_trader.research.tstopby import common as C
from ai_trader.research.tstopby import run as R


def _synthetic(n: int = 1500, seed: int = 0, link: float = 0.0) -> dict:
    """A synthetic stream in the IS window: closed and open trades, marks at 24 / 72 / 120 / 1,200 h; `link` ties the 72 h sign to
    the outcome (0 = independent)."""
    rng = np.random.default_rng(seed)
    lo, hi = C.SEGS["IS"]
    entry = np.sort(rng.integers(C.ms(2025, 2, 1), hi, n)).astype(np.int64)
    closed = rng.random(n) > 0.05
    win = rng.random(n) < 0.3
    R = np.where(win, rng.exponential(3.0, n), -1.0 - 0.05 * rng.random(n))
    f72 = rng.random(n) < 0.6
    p_under = np.where(win, 0.5 - link / 2, 0.5 + link / 2)
    r72 = np.where(rng.random(n) < p_under, -rng.random(n), rng.random(n))
    f1200 = win & (rng.random(n) < 0.2)
    S = {"entry_ms": entry, "exit_i": np.where(closed, entry + 100 * C.H1, C.INF).astype(np.int64), "R": np.where(closed, R, np.nan),
         "m2m_r": np.where(closed, np.nan, R + 0.1)}
    for H, f, r in ((24, rng.random(n) < 0.8, rng.normal(0, 0.5, n)), (72, f72, r72), (120, f72 & (rng.random(n) < 0.8), rng.normal(0, 1, n)),
                    (1200, f1200, R * 0.5)):
        S[f"ts{H}_fired"] = f
        S[f"ts{H}_r"] = np.where(f, r, np.where(closed, R, np.nan))
    return S


def test_frame_and_overlay_r():
    S = _synthetic()
    F = C.frame(S)
    assert np.isfinite(F["R_sig"]).all()
    assert np.array_equal(F["R_sig"][~F["closed"]], S["m2m_r"][~F["closed"]])
    d = C.deep_r(F) - F["R_sig"]
    cut = F["f72"] & (F["r72"] < C.U_DEEP)
    assert np.all(d[~cut] == 0) and np.allclose(d[cut], F["r72"][cut] - F["R_sig"][cut])
    b = C.backstop_r(F) - F["R_sig"]
    assert np.all(b[~F["f1200"]] == 0)


def test_t_se_matches_edge20():
    rng = np.random.default_rng(1)
    d, n = rng.normal(0, 1, 20), rng.integers(5, 50, 20).astype(float)
    st = C.t_se(d, n)
    D, t = E20.t_stat(d, n)
    assert abs(st["D"] - D[0]) < 1e-12 and abs(st["t"] - t[0]) < 1e-9


def test_ni_cell_rules():
    tn = [np.random.default_rng(2).standard_normal(1000)]
    thr = {"hi": 2.0, "lo": -2.0}
    assert C.ni_cell(0.01, 0.01, thr, tn)["pass"]                # (0.01 + 0.05) / 0.01 = 6 > 2
    assert not C.ni_cell(-0.04, 0.01, thr, tn)["pass"]           # t_NI = 1 < 2
    assert C.ni_cell(-0.10, 0.02, thr, tn)["contra"]             # t0 = -5 < -2
    assert not C.ni_cell(-0.10, 0.02, thr, tn)["pass"]


def test_perm_null_centred_and_mec_planted():
    from ai_trader.research.tstop import core as TK

    S = _synthetic(n=2500, seed=3, link=0.0)
    F = C.frame(S)
    ms_ = C.mec_sample(F, "IS")
    rng = np.random.default_rng(4)
    z = C.perm_null(ms_["win"], lambda g: TK.rank_scores(ms_["r72"], g), ms_["entry"], "IS", 0.5, 300, rng)
    assert abs(np.mean(z)) < 0.01
    thr, zs = C.mec_lines(ms_["win"], ms_["r72"], ms_["entry"], "IS", rng, n_world=200, n_perm=100)
    assert thr["lo"] < 0 < thr["hi"] < 0.15
    r0 = R.mec_seg(F, "IS", thr, zs)
    assert not r0["cell"]["pass"]
    F1 = C.frame(_synthetic(n=2500, seed=3, link=0.6))
    r1 = R.mec_seg(F1, "IS", thr, zs)
    assert r1["cell"]["pass"] and r1["cell"]["lw"] > 0.4


def test_overlay_segments_and_verdicts():
    S = _synthetic(n=2000, seed=5)
    F = C.frame(S)
    rng = np.random.default_rng(6)
    thr, ts = C.ovl_lines(F, "IS", "deep", rng, n_world=200)
    assert thr["lo"] < 0 < thr["hi"]
    dp = R.deep_seg(F, "IS", thr, ts)
    assert dp["cell"]["n"] == int(C.seg_mask(F, "IS").sum())
    thr2, ts2 = C.ovl_lines(F, "IS", "backstop", rng, n_world=200)
    bk = R.backstop_seg(F, "IS", thr2, ts2)
    assert bk["cell"]["fired"] == int((C.seg_mask(F, "IS") & F["f1200"]).sum())
    assert C.seg_verdicts({"IS": {"pass": True}, "HO": {"pass": True}}) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert C.seg_verdicts({"IS": {"pass": False}, "HO": {"pass": True}}) == {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive"}
    assert C.seg_verdicts({"IS": {"contra": True}, "HO": {"contra": True}}) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}


def test_window_bounds_and_guard(tmp_path):
    assert C.bounds("IS") == C.SEGS["IS"] and C.bounds((1, 2)) == (1, 2)
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_later_reads_on_synthetic_window(monkeypatch):
    from ai_trader.research.tstopby import later as L

    F = C.frame(_synthetic(n=2500, seed=7, link=0.5))
    monkeypatch.setattr(L, "WIN", C.SEGS["IS"])
    monkeypatch.setattr(C, "N_WORLD", 200)
    rng = np.random.default_rng(8)
    m = L.read_mec(F, rng)
    assert not m["data_failed"] and m["verdict"] in ("supports", "inconclusive", "contradicts")
    assert L.read_deep(F, rng)["data_failed"] is False
    assert L.read_backstop(F, rng)["data_failed"] is False
    with pytest.raises(SystemExit):
        L.main()                                                 # refuses before 2027-09-14
