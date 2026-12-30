"""Offline tests for TFTRAIT (no lake, no data files)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.tftrait import common as C
from ai_trader.research.tftrait import data as D
from ai_trader.research.tftrait import model as M
from ai_trader.research.tftrait import run as R


def test_filler_and_runs():
    o = np.array([1, 1, 1, 2, 2, 2, 2, 3])
    v = np.array([0, 0, 1, 0, 0, 0, 5, 0])
    fl = C.filler_flags(o, o, o, o, v)
    assert fl.tolist() == [True, True, False, True, True, True, False, True]
    t = np.arange(8, dtype=np.int64) * C.H1
    assert C.run_removal(t, fl).tolist() == [False, False, False, True, True, True, False, False]
    # a gap in time breaks a run
    t2 = t.copy()
    t2[4:] += C.H1
    assert not C.run_removal(t2, fl)[3:6].any()


def test_mondays():
    t = C.mondays(C.ms(2026, 11, 1), C.ms(2026, 11, 30))
    assert [C.iso(x)[:10] for x in t] == ["2026-11-02", "2026-11-09", "2026-11-16", "2026-11-23", "2026-11-30"]


def test_partial_halves_equals_sigaud():
    from ai_trader.research.sigaud import stats as SS

    rng = np.random.default_rng(3)
    n = 60
    X1, X2 = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    z = rng.normal(size=n)
    b1, b2 = z + X1[:, 0] + 0.3 * rng.normal(size=n), z + X2[:, 1] + 0.3 * rng.normal(size=n)
    assert abs(C.partial_halves(b1, X1, b2, X2) - SS.partial_spearman(b1, X1, b2, X2, n_perm=10)["rho"]) < 1e-12


def test_partial_ranks_removes_control():
    rng = np.random.default_rng(5)
    c = rng.normal(size=200)
    a, b = c + 0.1 * rng.normal(size=200), c + 0.1 * rng.normal(size=200)
    assert C.spearman(a, b) > 0.9
    assert abs(C.partial_ranks(a, b, c)) < 0.3


def test_fisher_and_power():
    f = C.fisher(0.5, 100, 2, 0.3)
    assert f["lb95"] < 0.5 < f["ub95"] and 0 < f["p_le_bar"] < 0.05
    assert C.power_trait(0.6, 200, 0.3, 0.1, 1.2816) > C.power_trait(0.6, 30, 0.3, 0.1, 1.2816)


def test_halves_trait_detects_persistence():
    rng = np.random.default_rng(7)
    n = 80
    z = rng.normal(size=n)
    X1, X2 = rng.normal(size=(n, 2)), rng.normal(size=(n, 2))
    t = C.halves_trait(z + 0.4 * rng.normal(size=n), X1, z + 0.4 * rng.normal(size=n), X2, 0.3, 0.1, lb_bar=0.1, reps=200, n_perm=200)
    assert t["rho"] > 0.6 and t["p_perm"] < 0.05 and t["boot"]["p_le_bar"] < 0.1
    g = R._trait_rule_gap(t)
    assert g["verdict"] == "supports"
    t0 = C.halves_trait(rng.normal(size=n), X1, rng.normal(size=n), X2, 0.3, 0.1, reps=200, n_perm=200)
    assert R._trait_rule_vov(t0)["verdict"] in ("inconclusive", "contradicts")


def test_part_test_and_verdict():
    rng = np.random.default_rng(11)
    t = np.repeat(np.arange(8) * C.WEEK, 30)
    sym = np.tile(np.array([f"S{i}" for i in range(30)]), 8)
    d = 0.2 + 0.1 * rng.normal(size=len(t))
    p = M.part_test(t, sym, d, reps=200)
    assert p["pass"] and not p["contra"] and p["decisive_p"] < 0.05
    q = M.part_test(t, sym, -0.2 + 0.1 * rng.normal(size=len(t)), reps=200)
    assert q["contra"] and not q["pass"]
    assert R._verdict_parts({"pooled": p, "parts": {"A": p, "B": q}})["verdict"] == "inconclusive"   # sign fails in B
    assert R._verdict_parts({"pooled": q, "parts": {"A": p, "B": q}})["verdict"] == "contradicts"
    assert R._verdict_parts({"pooled": p, "parts": {"A": p, "B": p}})["verdict"] == "supports"


def test_tailx_rows_counts_and_timing():
    ev = C.ms(2026, 5, 1) + np.arange(24 * 120, dtype=np.int64) * C.H1
    z = np.zeros(len(ev))
    z[100] = 5.0                       # inside the first origin's own window
    z[-20] = -4.5
    s = {"ev": ev, "z": z, "valid": np.ones(len(ev), bool)}
    r = D.tailx_rows("X", s, {"": z}, C.H1, 100, 10, end=int(ev[-1]) + C.H1)
    assert r.height > 0
    first = r.row(0, named=True)
    assert first["t"] - C.OWN_D * C.DAY >= ev[0]
    assert r["O"].max() <= 1 and int(r["N"].sum()) >= 0
    assert (r["n_tgt"] <= 168).all()


def test_agg4h_complete_quartets():
    t = C.ms(2026, 6, 1) + np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64) * C.H1
    d = pl.DataFrame({"t": t, "o": [1.0, 2, 3, 4, 5, 6, 7], "h": [2.0, 3, 4, 5, 6, 7, 8], "l": [0.5, 1, 2, 3, 4, 5, 6], "c": [2.0, 3, 4, 5, 6, 7, 8],
                      "v": [1.0] * 7, "turnover": [1.0] * 7})
    q = D.agg4h(d)
    assert q.height == 1 and q["o"][0] == 1.0 and q["c"][0] == 5.0 and q["h"][0] == 5.0 and q["l"][0] == 0.5


def test_sweep_rule():
    t = {"rho": 0.8, "partial": 0.6, "rho_p_decisive": 0.01, "partial_p_decisive": 0.02, "rho_contra": False, "partial_contra": False,
         "rho_fisher": {"p_le_bar": 0.001}, "partial_fisher": {"p_le_bar": 0.002}}
    assert R.sweep_rule(t)["verdict"] == "supports"
    t2 = dict(t, partial=0.2)
    assert R.sweep_rule(t2)["verdict"] == "inconclusive"
    t3 = dict(t, rho_contra=True, rho=0.1)
    assert R.sweep_rule(t3)["verdict"] == "contradicts"


def test_guard_and_gate(tmp_path, monkeypatch):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    monkeypatch.setattr(C, "OUT", tmp_path / "data" / "research" / "tftrait")
    with pytest.raises(SystemExit):
        C.gate()


def test_excluded_symbols():
    assert "SPYUSDT" in C.EXCLUDED
    with pytest.raises(ValueError):
        D.raw("SPYUSDT")


def test_later_refuses_before_read_date():
    from ai_trader.research.tftrait import later

    with pytest.raises(SystemExit):
        later.run(now_ms=C.ms(2027, 1, 5))
