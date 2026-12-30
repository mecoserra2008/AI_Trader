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


# ---------------------------------------------------------------------------------------------------- KILLMON D-checks
class _S:
    """A minimal DaySampler stand-in: 3 trades on day 0 and 2 on day 1."""

    def __init__(self):
        self.by_day = np.arange(5)
        self.start = np.array([0, 3])
        self.cnt = np.array([3, 2])
        self.tod = np.array([0, 3_600_000, 7_200_000, 0, 0], np.int64)
        self.hold = np.array([1, 3, 10, 2, 5], np.int64) * DAY
        self.r = np.array([-1.0, -1.0, 4.0, -1.0, 2.0])
        self.mean = float(self.r.mean())


def _marks(S):
    offs, vals = [0], []
    for h in (S.hold // DAY):
        vals += [-0.02] + [0.1 * j for j in range(1, int(h) + 1)]
        offs.append(len(vals))
    return np.array(offs), np.array(vals)


def test_draw_orders_marks_and_shift():
    from ai_trader.research.killmon import cohort as KC

    S = _S()
    offs, vals = _marks(S)
    D = KC.Draw(S, np.array([0, 1]), 0.10, offs, vals)
    assert D.n == 5
    assert np.allclose(D.r, S.r + (0.10 - S.mean))
    assert list(D.entry_order[:3]) == [0, 1, 2]                          # day 0 by time of day
    t = 2 * DAY + 1                                                        # trade 2 (entered day 0) is open
    m = D.marks_at(np.array([2]), t)
    frac = (t - D.ent[2]) / D.hold[2]
    assert m[0] == pytest.approx(vals[offs[2] + 2] + (0.10 - S.mean) * frac)
    assert D.counts_at(t) == (int(np.sum(D.ext <= t)), 5)


def test_seq_path_counts_and_sums():
    from ai_trader.research.killmon import cohort as KC

    S = _S()
    offs, vals = _marks(S)
    D = KC.Draw(S, np.array([0, 1]), None, offs, vals)
    p = KC.seq_path(D, 12)
    # day end 12: every trade closed, N = 5: S = sum R + 0.05 x 5
    assert p[-1] == pytest.approx(S.r.sum() + 0.05 * 5, abs=1e-5)


def test_sprt_and_gs_calibration_hit_alpha():
    from ai_trader.research.killmon import cohort as KC

    rng = np.random.default_rng(1)
    paths = [np.cumsum(rng.normal(0, 1, 200)).astype(np.float32) for _ in range(2000)]
    c = KC.sprt_c(paths, 0.10)
    assert KC.sprt_oc(paths, c)["P_kill"] == pytest.approx(0.10, abs=0.01)
    Z = rng.normal(size=(5000, 4))
    b = KC.gs_b(Z, 0.10)
    w = np.sqrt(4 / np.arange(1, 5))
    assert np.mean(np.any(Z < -b * w, axis=1)) == pytest.approx(0.10, abs=0.01)


def test_rule_table_counts():
    from ai_trader.research.killmon import cohort as KC

    row = {"a_mean_100": True, "a_ub_300": False, "a_ub_1000": False, "t_close": {"100": 5 * DAY, "300": 9 * DAY, "1000": 30 * DAY},
           "t_entry_judge": {"100": 8 * DAY, "300": 12 * DAY, "1000": 40 * DAY}, "b_mean_100": False, "b_ub_300": True, "b_ub_1000": False,
           "c_mean_100": False, "c_ub_300": False, "c_ub_1000": False,
           "cnt_close_100": [100, 150], "cnt_close_300": [300, 380], "cnt_close_1000": [1000, 1100],
           "cnt_entry_100": [120, 160], "cnt_entry_300": [330, 400], "cnt_entry_1000": [1010, 1200]}
    t = KC.rule_table([row])
    assert t["a"]["P_kill_by_300_check"] == 1.0 and t["a"]["median_entered_at_kill"] == 150
    assert t["b"]["P_kill_by_300_check"] == 1.0 and t["b"]["median_closed_at_kill"] == 330
    assert t["c"]["P_kill_by_1000_check"] == 0.0 and t["d"]["P_kill_with_le1000_entered"] == 1.0


def test_stopcap_selectors_and_floor():
    from ai_trader.research.killmon import stopcap as SC

    w = [{"entry_ms": 1 * DAY, "exit_ms": 5 * DAY, "net_r": 1.0, "mae_sigma": 0.01},
         {"entry_ms": 10 * DAY, "exit_ms": 12 * DAY, "net_r": 1.0, "mae_sigma": 2.0},
         {"entry_ms": 3 * DAY, "exit_ms": 4 * DAY, "net_r": -1.0, "mae_sigma": 3.0}]
    assert len(SC.select(w, [], 20 * DAY, "exit")) == 2
    assert len(SC.select(w, [5 * DAY], 20 * DAY, "cohort")) == 1                  # only the winner entered before day 5
    assert len(SC.select(w, [10 * DAY + 1], 20 * DAY, "week")) == 1                # day 10's week is still open
    c05, _ = SC.cap_from([0.01, 2.0, 2.5], 0.05)
    c50, _ = SC.cap_from([0.01, 2.0, 2.5], 0.5)
    assert c50 < c05                                                              # a higher floor narrows the log spread
