"""XVTF (IDEATION-9 programme 4): offline tests of the frozen estimators, rules and guards (no lake or xt reads)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from ai_trader.research.xvtf import common as C

M = C.MIN


def _grid(n: int):
    return np.arange(0, n * M, M, dtype=np.int64)


def test_hourly_sigma_uses_only_past_hours():
    t0 = 0
    hrs = np.arange(0, 400 * C.H1, C.H1, dtype=np.int64)
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(hrs))))
    h, sd = C.hourly_sigma(hrs, close, t0, 400 * C.H1)
    assert np.isnan(sd[:C.SIG_MIN + 1]).all()           # fewer than 120 finite returns before
    close2 = close.copy()
    close2[300:] *= 1.5                                  # a jump at hour 300 cannot change sigma up to hour 300
    _, sd2 = C.hourly_sigma(hrs, close2, t0, 400 * C.H1)
    assert np.allclose(sd[:301], sd2[:301], equal_nan=True)
    assert not np.isclose(sd[302], sd2[302])


def _wick_inputs(n=40):
    t = _grid(n)
    cl = np.full(n, 100.0)
    hi, lo = cl.copy(), cl.copy()
    ntr = np.ones(n)
    sig = np.full(n, 0.001)                              # 10 bp
    chi, clo, ccl = np.full(n, 50.0), np.full(n, 50.0), np.full(n, 50.0)
    return t, hi, lo, cl, ntr, sig, chi, clo, ccl, np.ones(n, bool)


def test_wick_event_local_and_not_local():
    t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf = _wick_inputs()
    hi[10] = 100 * np.exp(0.003)                         # +30 bp = 3 sigma, close back at 100 -> reverts fully
    ev = C.wick_events(t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf, 2.0)
    assert len(ev) == 1 and ev[0]["dir"] == 1 and ev[0]["truth"] and ev[0]["local"]
    chi2 = chi.copy()
    chi2[10] = 50 * np.exp(0.002)                        # the CFD moved 20 bp, > 1/3 of 30
    ev2 = C.wick_events(t, hi, lo, cl, ntr, sig, chi2, clo, ccl, cf, 2.0)
    assert ev2[0]["local"] is False
    chi3 = chi.copy()
    chi3[9] = 50 * np.exp(0.002)                         # a CFD move one minute earlier also counts (window i-1 .. i+1)
    assert C.wick_events(t, hi, lo, cl, ntr, sig, chi3, clo, ccl, cf, 2.0)[0]["local"] is False


def test_wick_needs_reversion_threshold_and_dedupe():
    t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf = _wick_inputs()
    hi[10] = 100 * np.exp(0.003)
    cl[10:] = 100 * np.exp(0.0025)                       # stays up: no 50 % give-back
    hi[11:] = lo[11:] = lo[10] = cl[10:][1:].max()
    assert C.wick_events(t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf, 2.0) == []
    t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf = _wick_inputs()
    hi[10] = 100 * np.exp(0.0015)                        # 1.5 sigma < K 2
    assert C.wick_events(t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf, 2.0) == []
    assert len(C.wick_events(t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf, 1.0)) == 1
    t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf = _wick_inputs()
    lo[10] = lo[15] = 100 * np.exp(-0.003)               # second wick within 10 minutes is skipped
    lo[25] = 100 * np.exp(-0.003)
    ev = C.wick_events(t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf, 2.0)
    assert [e["t"] for e in ev] == [10 * M, 25 * M] and all(e["dir"] == -1 for e in ev)


def test_wick_without_fresh_truth_is_counted_not_used():
    t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf = _wick_inputs()
    hi[10] = 100 * np.exp(0.003)
    cf[11] = False
    ev = C.wick_events(t, hi, lo, cl, ntr, sig, chi, clo, ccl, cf, 2.0)
    assert len(ev) == 1 and ev[0]["truth"] is False and ev[0]["local"] is False


def test_trailing_med_mad_excludes_current():
    b = np.r_[np.zeros(60), 100.0]
    med, mad = C.trailing_med_mad(b)
    assert med[60] == 0 and mad[60] == 0
    assert np.isnan(med[:C.RV4_WMIN]).all() and np.isfinite(med[C.RV4_WMIN])


def test_rv4_events_closure_and_separation():
    rng = np.random.default_rng(3)
    n = 300
    b = rng.normal(0, 1.0, n)                            # bp noise, MAD about 0.67
    b[100] = 20.0                                        # spike
    b[160] = 0.0                                         # closed fully at +60
    b[130] = 30.0                                        # inside the 60-min separation: skipped
    ev, dropped = C.rv4_events(_grid(n), b)
    e = [x for x in ev if x["t"] == 100 * M]
    assert len(e) == 1 and e[0]["R"] > 0.9 and e[0]["Rc"] <= 1.0
    assert not any(x["t"] == 130 * M for x in ev)
    b2 = b.copy()
    b2[160] = np.nan
    ev2, d2 = C.rv4_events(_grid(n), b2)
    assert not any(x["t"] == 100 * M for x in ev2) and d2 >= 1


def test_rv4_min_bp_floor():
    b = np.r_[np.zeros(30), np.tile([0.1, -0.1], 30), 4.0, np.zeros(70)]
    ev, _ = C.rv4_events(_grid(len(b)), b)
    assert ev == []                                      # 4 bp is >= 3 MAD but below the 5 bp floor


def test_share_cell_rules():
    g = np.repeat(np.arange(20), 5)
    days = g // 4
    hi = np.r_[np.ones(90), np.zeros(10)]
    r = C.share_cell(hi, g, days, C.SEED)
    assert r["gate_ok"] and r["pass"] and not r["fail"] and r["p"] < 0.05
    lo = np.r_[np.ones(30), np.zeros(70)]
    r2 = C.share_cell(lo, g, days, C.SEED)
    assert r2["fail"] and not r2["pass"]
    small = C.share_cell(np.ones(10), np.arange(10), np.arange(10), C.SEED)
    assert not small["gate_ok"] and not small["pass"] and not small["fail"]
    mid = C.share_cell(np.r_[np.ones(65), np.zeros(35)], g, days, C.SEED)
    assert not mid["pass"]                               # 0.65 < the 0.7 point


def test_cluster_mean_test_deff():
    x = np.r_[np.ones(50), np.zeros(50)]
    iid = C.cluster_mean_test(x, np.arange(100), 0.5)
    assert abs(iid["deff"] - 1.0) < 0.05
    clus = C.cluster_mean_test(x, np.repeat(np.arange(10), 10), 0.5)
    assert clus["deff"] > 5                              # perfectly clustered


def test_two_seg_and_holm():
    assert C.two_seg(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_seg(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_seg(True, False, False, True)[2] == "contradicts"
    assert C.holm({"a": 0.01}) == {"a": 0.01}


def test_guard_and_refusals(tmp_path):
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "schema.yaml")
    from ai_trader.research.xvtf import data as D

    with pytest.raises(SystemExit):
        D.bybit_1m(["SPYUSDT"])
    assert "SPYUSDT" not in C.CANDIDATES


def test_parts_and_constants():
    assert C.part_of([C.ms(2026, 11, 20, 12)])[0] == "A" and C.part_of([C.ms(2026, 11, 24)])[0] == "B"
    assert C.K_GRID[0] == C.K_WICK and list(C.K_GRID) == sorted(C.K_GRID, reverse=True)
    assert C.RV4_DESCRIPTIVE_ONLY == {"CLUSDT"}


def test_k_rule():
    from ai_trader.research.xvtf.premise import k_rule

    ok = {"A": {"n": 40, "days": 4}, "B": {"n": 35, "days": 3}}
    bad = {"A": {"n": 40, "days": 4}, "B": {"n": 10, "days": 3}}
    assert k_rule({"2.0": bad, "1.5": ok, "1.0": ok}) == 1.5
    assert k_rule({"2.0": bad, "1.5": bad}) == C.K_WICK


def test_later_fix_minutes_and_days(tmp_path, monkeypatch):
    from ai_trader.research.xvtf import later as L

    monkeypatch.setattr(L, "FIX", tmp_path)
    d = tmp_path / "date=2027-01-04"
    d.mkdir()
    pl.DataFrame({"recv_ts": [C.ms(2027, 1, 4, 10) + 1000, C.ms(2027, 1, 4, 10) + 30000, C.ms(2027, 1, 4, 10, 1)],
                  "symbol": ["XAUUSD"] * 3, "bid": [10.0, 12.0, 11.0], "ask": [10.2, 12.2, 11.2]}).write_parquet(d / "10.parquet")
    m = L.fix_minutes("2027-01-04", ["XAUUSD"])
    assert m.height == 2 and m["high"][0] == pytest.approx(12.1) and m["low"][0] == pytest.approx(10.1) and m["close"][0] == pytest.approx(12.1)
    assert L.qualifying_days(["XAUUSD", "XAGUSD", "BRENT"], today=date(2027, 1, 10)) == []   # only 1 of 3 truths
    for s in ("XAGUSD", "BRENT"):
        pl.DataFrame({"recv_ts": [C.ms(2027, 1, 4, 11)], "symbol": [s], "bid": [1.0], "ask": [1.1]}).write_parquet(d / f"{s}.parquet")
    assert L.qualifying_days(["XAUUSD", "XAGUSD", "BRENT"], today=date(2027, 1, 10)) == ["2027-01-04"]
    assert L.qualifying_days(["XAUUSD", "XAGUSD", "BRENT"], today=date(2027, 1, 4)) == []    # not ended yet
