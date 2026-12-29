"""REPL (replications of the 2026-12-29 survivors on new data): offline unit tests on synthetic inputs."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from ai_trader.research.repl import common as C


def test_guard_refuses_outside_out():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    assert C.guard(C.OUT / "premise.json").parent == C.OUT.resolve()


def test_fix5_window_sum_and_back_switch():
    from ai_trader.research.repl import fix5bn as F

    H = C.H1
    ts = np.array([0, 4 * H, 8 * H, 12 * H, 13 * H, 14 * H, 15 * H, 19 * H], np.int64)
    r = np.array([0.02, 0.02, 0.02, 0.02, -0.01, -0.01, -0.005, 0.001])
    s, n = F.window_sum(ts, r, 13 * H, 15 * H)               # (13 h, 15 h]: 14 h and 15 h
    assert n == 2 and s == pytest.approx(-0.015)
    assert F.back_switch(ts, 5, 60) == 19 * H                 # first spacing > 60 min after print 5


def test_fix5_metric_sanity_clip():
    from ai_trader.research.repl import fix5bn as F

    z = F.clip_log(np.array([-1.0, 0.0, 1e-9, 1.0, 1e9]))
    assert z[0] == pytest.approx(np.log(0.01)) and z[1] == pytest.approx(np.log(0.01))
    assert z[3] == 0.0 and z[4] == pytest.approx(np.log(100.0))


def test_fix5_detect_on_binance_like_spacing():
    from ai_trader.research.fix import common as FC

    H = C.H1
    ts = np.array([0, 4, 8, 12, 16, 17, 18, 19], np.int64) * H        # 240-min standing, then 60-min
    ev = FC.detect(ts)
    assert len(ev) == 1 and ev[0]["m_prev"] == 240 and ev[0]["m_new"] == 60 and ev[0]["tau"] == 18 * H


def test_fix5_boot_direction():
    from ai_trader.research.repl import fix5bn as F

    rng = np.random.default_rng(0)
    z = rng.normal(-0.7, 0.8, 120)
    g = np.repeat(np.arange(60), 2)
    b = F.boot(z, g, reps=999)
    assert b["stat"] < 0 and b["p_lt"] < 0.01 and b["p_gt"] > 0.9


def test_rv4_events_rule():
    from ai_trader.research.repl import rv4xv as R

    rng = np.random.default_rng(1)
    n = 2000
    b = rng.normal(0, 1e-4, n)
    b[1000] = 2e-3                                              # one spike, fully gone after 12 bars
    ts = np.arange(n, dtype=np.int64) * R.B5
    ev = R.events_of(ts, b)
    hit = [e for e in ev if e["ms"] == 1000 * R.B5]
    assert len(hit) == 1 and hit[0]["R"] > 0.8
    # nothing within 12 bars after an accepted flag
    ms = sorted(e["ms"] for e in ev)
    assert all((b2 - a) // R.B5 > R.SEP for a, b2 in zip(ms, ms[1:]))


def test_rv4_pair_test():
    from ai_trader.research.repl import rv4xv as R

    rows = [{"pair": f"P{k}", "R": 0.8 + 0.01 * j, "exc_bp": 5.0, "R_best": 1.0} for k in range(6) for j in range(12)]
    out = R.pair_test(pl.DataFrame(rows))
    assert out["n_pairs"] == 6 and out["median_over_pairs"] > 0.5 and out["p_gt"] < 0.01
    few = R.pair_test(pl.DataFrame(rows[:9]))                   # < 10 events per pair: no pair counts
    assert few["n_pairs"] == 0


def test_later_reads_refuse_before_date():
    from ai_trader.research.repl import later as L

    for k in ("fix5", "tailx", "fcap"):
        with pytest.raises(SystemExit):
            L.refuse_before(k, date(2026, 12, 29))
    L.refuse_before("fcap", date(2027, 6, 15))


def test_as1f_refuses_before_and_hash_frozen():
    from ai_trader.research.repl import as1f as A

    with pytest.raises(SystemExit):
        A.read(date(2027, 1, 10))
    A.check_frozen()                                            # untested2.flow3s.as1 unchanged since registration


def test_fcap_windows_ordered():
    from ai_trader.research.repl import fcapbn as F

    assert F.REFITS == sorted(F.REFITS) and F.REFITS[0] == F.IS[0]
    assert F.IS[1] + 72 * C.H1 <= C.CUT and F.HO[0] == C.CUT
    assert F.HO[1] + 72 * C.H1 <= C.ms(2026, 11, 30, 16)


def test_tailx_segments():
    from ai_trader.research.repl import tailxbn as T

    assert T.IS1_BN + 30 * C.DAY <= C.ms(2024, 12, 1)
    assert T.BN_END > C.CUT
