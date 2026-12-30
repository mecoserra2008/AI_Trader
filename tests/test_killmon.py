"""KILLMON / RISKIN offline tests (no lake, no exchange, no live file is read)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research.killmon import common as C
from ai_trader.research.killmon import frozen as F
from ai_trader.research.killmon import later as LR
from ai_trader.research.riskin import liq as LQ

DAY = C.DAY_MS


def _tr(sym, e_day, x_day, r):
    return {"symbol": sym, "entry_ms": int(e_day * DAY), "exit_ms": int(x_day * DAY), "R": float(r)}


def _sleeve(n=120, seed=0, long_win=True):
    """Trades entered one per day; even ones are quick losers (hold 1 day, -1 R), odd ones slow winners (hold 30 days)."""
    rng = np.random.default_rng(seed)
    closed = []
    for i in range(n):
        e = rng.normal(0, 0.2)
        if i % 2 == 0:
            closed.append(_tr(f"S{i}", i, i + 1, -1.0 + e))
        else:
            closed.append(_tr(f"S{i}", i, i + (30 if long_win else 1), (2.0 if long_win else -1.0) + e))
    return closed


def test_cohorts_gap_is_positive_when_winners_are_held_longer():
    closed = _sleeve()
    c = F.cohorts(closed, [])
    assert c["ready"]
    assert c["mean_E"] == pytest.approx(0.5, abs=0.1)    # 50 losers, 50 winners among the first 100 entered
    assert c["mean_X"] < c["mean_E"]                     # exit order front-loads the quick losers
    assert c["gap"] == pytest.approx(c["mean_E"] - c["mean_X"])
    assert c["n_E_minus_X"] == c["n_X_minus_E"]


def test_cohorts_not_ready_while_an_entered_trade_is_open():
    closed = _sleeve(120)
    op = [dict(closed[1], R_mark=0.0)]
    closed2 = [t for t in closed if t is not closed[1]]
    c = F.cohorts(closed2, op)
    assert not c["ready"]
    assert c["E_closed"] == 99


def test_cohorts_same_sets_give_zero_gap():
    closed = [_tr(f"S{i}", i, i + 1, (-1) ** i) for i in range(150)]
    c = F.cohorts(closed, [])
    assert c["ready"] and c["gap"] == pytest.approx(0.0) and c["n_E_minus_X"] == 0


def test_gap_tests_and_verdict():
    a, b = F.cohorts(_sleeve(seed=1), []), F.cohorts(_sleeve(seed=2), [])
    t = F.gap_tests([a, b], b=2000)
    assert t["gap_pooled"] == pytest.approx((a["gap"] + b["gap"]) / 2)
    assert t["perm"]["p_up"] < 0.05
    assert F.verdict(t) == "supports"
    flat = {"gap_pooled": 0.10, "p_up_decisive": 0.001, "p_lo_decisive": 0.9}
    assert F.verdict(flat) == "inconclusive"
    neg = {"gap_pooled": -0.2, "p_up_decisive": 0.99, "p_lo_decisive": 0.01}
    assert F.verdict(neg) == "contradicts"


def test_later_refuses_before_its_date():
    with pytest.raises(SystemExit):
        LR._gate(datetime(2027, 5, 31, tzinfo=UTC), allow_changed=True)


def test_later_pins_match_registration():
    got = F.pins()
    assert set(got) == set(LR.PINS)
    assert all(LR.PINS[k] == got[k] for k in got), sorted(k for k in got if LR.PINS[k] != got[k])


def test_later_not_ready_stops_without_result(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path)
    st = {s: {"closed": _sleeve(50), "open": [], "errors": {}} for s in C.KILLORD_SLEEVES}
    with pytest.raises(SystemExit):
        LR.run(datetime(2027, 7, 1, tzinfo=UTC), allow_changed=True, stream_fn=lambda t: st)
    r = LR.run(datetime(2028, 2, 1, tzinfo=UTC), allow_changed=True, stream_fn=lambda t: st)
    assert r["verdict"] == "inconclusive" and r["run"] is False


def test_later_ready_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path)
    st = {s: {"closed": _sleeve(130), "open": [], "errors": {}} for s in C.KILLORD_SLEEVES}
    r = LR.run(datetime(2027, 7, 1, tzinfo=UTC), allow_changed=True, stream_fn=lambda t: st)
    assert r["run"] and r["verdict"] == "supports"


def test_guard_refuses_outside_out(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


# ---------------------------------------------------------------------------------------------------- RISKIN
def test_liq_prices_bybit_isolated_formula():
    s = LQ.liq_prices("short", 100.0, 10.0, 0.005)
    assert s["liq"] == pytest.approx(109.5) and s["liq_dist_pct"] == pytest.approx(9.5) and s["bankrupt_dist_pct"] == pytest.approx(10.0)
    lo = LQ.liq_prices("long", 100.0, 10.0, 0.005)
    assert lo["liq"] == pytest.approx(90.5)


def test_bucket_edges():
    assert LQ.bucket(0.5) == "<1x stop" and LQ.bucket(1.0) == "1-2x stop" and LQ.bucket(25) == ">=20x stop"


def test_pick_mmr_vintage():
    rows = [(10, 0.01, 50.0, "a"), (20, 0.02, 25.0, "b")]
    assert LQ.pick_mmr(rows, 15)[3] == "a" and LQ.pick_mmr(rows, 25)[3] == "b" and LQ.pick_mmr(rows, 5)[3] == "a"


def test_bind_summarise_sole_reason():
    from ai_trader.research.riskin import bind as B

    rows = [{"source": "s", "mode": "paper", "day": "2026-12-01", "intent_id": "i1", "decision": "reject", "action": "open", "rejections": ["stop_too_far"], "symbol": "X", "clusters": None},
            {"source": "s", "mode": "paper", "day": "2026-12-02", "intent_id": "i2", "decision": "reject", "action": "open", "rejections": ["stop_too_far", "max_open_positions"], "symbol": "X", "clusters": None},
            {"source": "s", "mode": "paper", "day": "2026-12-03", "intent_id": "i3", "decision": "accept", "action": "open", "rejections": [], "symbol": "X", "clusters": None}]
    s = B.summarise(rows)["s"]
    assert s["limits"]["max_stop_distance_pct"]["decisions_with_reason"] == 2
    assert s["limits"]["max_stop_distance_pct"]["sole_binding"] == 1
    assert s["accepted"] == 1 and s["rejected"] == 2


def test_jsonable_handles_numpy():
    assert C.jsonable({"a": np.float64(1.5), "b": np.int64(2), "c": np.array([1.0, np.nan])}) == {"a": 1.5, "b": 2, "c": [1.0, None]}
