"""RULELIVE offline tests: helpers, packet parsing, the verdict logic and the parse-bug facts (no market data)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.rulelive import common as C
from ai_trader.research.rulelive import frames as F
from ai_trader.research.rulelive import packets as P
from ai_trader.research.rulelive import record as RC


def test_cluster_mean_t_and_boot():
    x = np.r_[np.full(50, -1.0), np.full(50, 0.5)]
    g = np.repeat(np.arange(20), 5)
    r = C.cluster_mean_t(x, g)
    assert r["n"] == 100 and r["clusters"] == 20 and math.isclose(r["mean"], -0.25)
    d = C.cluster_boot_means(x, g, B=200)
    assert d.shape == (200,) and np.all(np.isfinite(d))
    assert C.p_lt0(np.full(2000, -1.0)) == pytest.approx(1 / 2001)
    assert C.p_gt0(np.full(2000, -1.0)) == pytest.approx(1.0)


def test_cluster_boot_quantile_and_prop():
    x = np.arange(100, dtype=float)
    g = np.repeat(np.arange(10), 10)
    q = C.cluster_boot_quantile(x, g, 0.5, B=50)
    assert q.shape == (50,) and 0 <= np.nanmin(q) and np.nanmax(q) <= 99
    pz = C.cluster_prop_z(np.ones(40), np.repeat(np.arange(8), 5))
    assert pz["share"] == pytest.approx(1.0)


def test_guard_refuses_outside_out():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "research" / "rules.yaml")


def test_agg_4h_needs_four_hours():
    ts = np.array([0, 1, 2, 3, 4, 5, 7], dtype=np.int64) * C.H1
    h = pl.DataFrame({"ts": ts, "open": np.arange(7.0) + 1, "high": np.arange(7.0) + 2, "low": np.arange(7.0) + 0.5, "close": np.arange(7.0) + 1.5,
                      "volume": np.ones(7), "quote_vol": np.ones(7), "n_trades": np.ones(7, np.int64), "n_min": np.full(7, 60, np.int16)})
    a = F.agg_4h(h)
    assert a.height == 1 and int(a["ts"][0]) == 0 and a["close"][0] == 4.5 and a["high"][0] == 5.0


def test_packet_line_regexes():
    m = P.RULE_LINE.match("[C] R-BOS-4 (expect): WHEN a swing BoS breakout ...")
    assert m and m.group(1) == "C" and m.group(2) == "R-BOS-4"
    m2 = P.CELL_LINE.match("- ADAUSDT 0.1231 | bar 2026-12-29 07:00 | cell R7 grind down")
    assert m2 and m2.groups() == ("ADAUSDT", "R7")


def test_parse_bug_facts_on_rules_yaml():
    """The documented playbook.py:191 behaviour (not fixed here): R-PX-10's pivot 'R1/S1' parses as cell R1 and R-MAP-1's
    'R1-R9' parses as {R1, R9}."""
    from ai_trader.research.playbook import conditions
    from ai_trader.research.rules import load_rules

    by = {r["id"]: r for r in load_rules()}
    assert conditions(by["R-PX-10"]).get("cell") == {"R1"}
    assert conditions(by["R-MAP-1"]).get("cell") == {"R1", "R9"}


def _fake_R(bn_p=0.001, by_mean=-0.1, rb2_p=0.01, rep_p=0.01, px_p=0.001, px_by=-0.05):
    def m(mean, p):
        return {"mean": mean, "p_lt": p, "p_gt": 1 - p, "an_p_lt": p, "an_p_gt": 1 - p}

    R = {"RB1": {}, "RB2": {"bn": {}, "by": {}}, "REP": {}, "PX2_zoo": {"bn": {}, "by": {}}}
    for v, mean, p in (("bn", -0.2, bn_p), ("by", by_mean, 0.2)):
        R["RB1"][v] = {s: {"mean": m(mean, p), "diff": m(mean, p)} for s in ("IS", "HO")}
    for s in ("IS", "HO"):
        R["RB2"]["bn"][s] = {"p": rb2_p, "an_p": rb2_p, "p_drop_rev": 0.9, "p_time_rev": 0.9}
        R["REP"][s] = {"mean": m(-0.2, rep_p)}
        R["PX2_zoo"]["bn"][s] = {"D": m(-0.1, px_p)}
        R["PX2_zoo"]["by"][s] = {"D": m(px_by, 0.3)}
    return R


def test_decide_logic():
    D = RC.decide(_fake_R())
    assert D["verdicts"]["RL-RB1-1H"] == {"IS": "supports", "HO": "supports", "overall": "supports"}
    assert D["verdicts"]["REP-RB1-BN"]["overall"] == "supports"
    D2 = RC.decide(_fake_R(by_mean=0.1))           # Bybit arm with the wrong sign -> no pass
    assert D2["verdicts"]["RL-RB1-1H"]["IS"] == "inconclusive"
    D3 = RC.decide(_fake_R(rb2_p=0.04, rep_p=0.03, px_p=0.02))   # Holm over three secondaries removes the passes
    assert D3["verdicts"]["RL-RB2-1H"]["IS"] == "inconclusive"
    assert D3["holm"]["RL-PX2-TREND"] == pytest.approx(0.09)   # arm Holm 0.02 -> 0.04, then 3 x 0.03 = 0.09 (step-down max)


def test_median_test_direction():
    rng = np.random.default_rng(1)
    mdd = rng.normal(-0.08, 0.02, 400)
    ttl = rng.integers(30, 100, 400).astype(float)
    w = np.repeat(np.arange(40), 10)
    r = RC.median_test(mdd, ttl, w, 7)
    assert r["p"] < 0.01 and r["median_mdd"] < RC.THR_MDD and r["median_ttl"] >= 24
    r2 = RC.median_test(-mdd * 0.1, ttl, w, 7)
    assert r2["p_drop_rev"] < 0.05


def test_paired_test_shift():
    ev = [{"symbol": "A", "entry_ms": C.ms(2023, 1, 1 + i % 28), "R": -0.5} for i in range(60)]
    ctl = [{"symbol": "A", "entry_ms": C.ms(2023, 1, 1 + i % 28), "R": 0.0} for i in range(120)]
    r = RC.paired_test(ev, ctl, 3)
    assert r["mean"] == pytest.approx(-0.5) and r["p_lt"] < 0.01
