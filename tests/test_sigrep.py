"""SIGREP offline tests (synthetic data only; no lake reads)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.sigrep import common as C
from ai_trader.research.sigrep import hod as HD
from ai_trader.research.sigrep import px10 as PX
from ai_trader.research.sigrep import record as RC
from ai_trader.research.sigrep import reg as RG


def _cells(eff: dict[int, float], hours: list[int], nd: int = 300, ns: int = 20, seed: int = 1):
    rng = np.random.default_rng(seed)
    S = np.zeros((nd, ns, len(hours)))
    N = np.ones_like(S)
    day = rng.normal(0, 0.2, size=(nd, 1))
    for j, h in enumerate(hours):
        S[:, :, j] = np.exp(rng.normal(0, 0.5, size=(nd, ns)) + day + eff.get(h, 0.0) - 0.125)
    return S, N


def test_hod_detects_a_large_effect_at_the_named_hour():
    hours = [0, 4, 8, 12, 16, 20]
    S, N = _cells({12: 0.2}, hours)
    st = HD.hod_stat(S, N, hours, n_boot=200, n_perm=50)
    r = HD.rule(st, 0.08, (8, 12))
    assert st["argmax"] == 12 and st["p_wald"] < 1e-6
    assert r["pass"] and not r["fail"] and r["p"] < 0.05


def test_hod_null_fails_and_bias_correction_shrinks_the_spread():
    hours = list(range(24))
    S, N = _cells({}, hours, nd=200, ns=10)
    st = HD.hod_stat(S, N, hours, n_boot=200, n_perm=50)
    assert st["sc"] < st["spread"]
    r = HD.rule(st, 0.10, (10, 11, 12, 13, 14))
    assert not r["pass"] and r["fail"]


def test_hod_drops_an_empty_hour():
    hours = [0, 4, 8, 12, 16, 20]
    S, N = _cells({}, hours)
    S[:, :, 1] = 0
    N[:, :, 1] = 0
    st = HD.hod_stat(S, N, hours, n_boot=20, n_perm=20)
    assert st["hours"] == [0, 8, 12, 16, 20] and st["df"] == 4


def test_empty_rules_are_inconclusive():
    assert HD.rule({}, 0.08, (8, 12)) == {"pass": False, "fail": False, "p": None, "p_analytic": None, "empty": True}
    assert PX.rule({"empty": True})["pass"] is False


def _frame(days: int = 60, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    r = rng.normal(0, 0.01, n)
    c = 100 * np.exp(np.cumsum(r))
    hi = c * np.exp(np.abs(rng.normal(0, 0.003, n)))
    lo = c * np.exp(-np.abs(rng.normal(0, 0.003, n)))
    return pl.DataFrame({"event_ts": [t0 + timedelta(hours=i) for i in range(n)], "close": c, "high": hi, "low": lo, "sigma_next": np.full(n, 0.01)})


def test_pivot_pool_equals_source_without_first_day():
    from ai_trader.research import breakout_cipher_kalman_study as B

    f = _frame()
    assert PX.pivot_events_pool(f, "TESTUSDT") == B.pivot_events(f, "TESTUSDT")
    late = PX.pivot_events_pool(f, "TESTUSDT", first_day=date(2025, 2, 1))
    assert late and all(r["date"] >= date(2025, 2, 1) for r in late if r["kind"] in ("pivot", "placebo"))


def test_px10_non_superiority_on_synthetic_events():
    rng = np.random.default_rng(5)
    n = 4000
    days = [date(2024, 1, 1) + timedelta(days=int(d)) for d in rng.integers(0, 400, 2 * n)]
    ev = pl.DataFrame({"symbol": ["X"] * (2 * n), "kind": ["pivot"] * n + ["placebo"] * n, "date": days,
                       "y4": rng.normal(-0.1, 1, 2 * n), "g4": rng.normal(0, 1, 2 * n), "k": [3.0] * (2 * n), "no_placebo": [False] * (2 * n)})
    st = PX.arm_stat(ev, 4, n_boot=200)
    r = PX.rule(st)
    assert abs(st["diff"]) < 0.08 and r["pass"] and not r["fail"]


def test_share_and_r9_transfer():
    t = [datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=4 * i) for i in range(600)]
    rng = np.random.default_rng(2)
    rows = []
    for s in ("A", "B", "C"):
        d = rng.random(600) < 0.25
        rows.append(pl.DataFrame({"symbol": [s] * 600, "t": t, "dis_dir": d.astype(float),
                                  "r9_4_given_1": np.where(rng.random(600) < 0.1, (rng.random(600) < 0.6).astype(float), np.nan)}))
    df = pl.concat(rows).with_columns(pl.col("r9_4_given_1").fill_nan(None))
    st = RG.share(df)
    assert 0.2 < st["share"] < 0.3 and st["n"] == 1800
    pc = RG.prop_ci(df, "r9_4_given_1")
    assert 0.4 < pc["share"] < 0.8 and pc["ci95"][0] < pc["share"] < pc["ci95"][1]


def test_block_rule_two_segments():
    assert C.two_seg(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_seg(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert C.two_seg(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")


def test_hod4_verdict_needs_both_arms():
    def arm(p, ok):
        return {"rule": {"pass": ok, "fail": False, "p": p, "p_analytic": p}}
    R = {"bybit": {"IS": arm(0.001, True), "HO": arm(0.001, True)}, "binance": {"IS": arm(0.001, True), "HO": arm(0.2, False)}}
    v = RC.v_hod4(R)
    assert v["IS"]["pass"] and not v["HO"]["pass"]


def test_guard_refuses_outside_paths(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        C.guard(tmp_path / "x.json")
