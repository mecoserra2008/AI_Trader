"""Bias ledger (research.biases): evidence scoring, orientation, forgetting, point in time, outcome track, views.
Also the pure window / state helpers of research.wkd_study."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from ai_trader.research import biases as B
from ai_trader.research import wkd_study as W

T0 = datetime(2026, 11, 1, tzinfo=UTC)


def _row(hid: str, seg: str, verdict: str, ts: datetime, **m) -> dict:
    return {"id": hid, "segment": seg, "verdict": verdict, "ts": ts.isoformat(), "metrics": m}


def _rule(rid: str, kind: str = "expect", grade: str = "B", ev=("H-X1",), status: str = "active") -> dict:
    return {"id": rid, "kind": kind, "confidence": grade, "status": status, "rule": "WHEN a THEN b", "evidence": list(ev)}


def _targets(*rules: dict) -> dict[str, B.Target]:
    return B.build_targets(list(rules), {}, [])


# ---------------------------------------------------------------------- row_z
def test_row_z_sign_from_verdict_magnitude_from_t():
    assert B.row_z(_row("H-X1", "clean_holdout", "supports", T0, t=-3.0)) == pytest.approx(3.0)
    assert B.row_z(_row("H-X1", "clean_holdout", "contradicts", T0, t=2.0)) == pytest.approx(-2.0)
    assert B.row_z(_row("H-X1", "clean_holdout", "supports", T0, t=40.0)) == B.Z_CAP
    assert B.row_z(_row("H-X1", "clean_holdout", "inconclusive", T0, t=5.0)) == 0.0


def test_row_z_fallbacks_and_unread_holdout():
    assert B.row_z(_row("H-X1", "clean_holdout", "supports", T0, p=0.025)) == pytest.approx(1.96, abs=1e-2)
    z = B.row_z(_row("H-X1", "clean_holdout", "contradicts", T0, D=-0.6, ci=[-1.0, -0.2]))
    assert z == pytest.approx(-0.6 / (0.8 / 3.92))
    assert B.row_z(_row("H-X1", "clean_holdout", "supports", T0)) == pytest.approx(1.96)
    assert B.row_z(_row("H-X1", "clean_holdout", "inconclusive", T0, read=False)) is None
    assert B.row_z(_row("H-X1", "clean_holdout", "contradicts", T0, t=0.1)) == pytest.approx(-0.5)   # floor for a contradiction


def test_criterion_sign():
    assert B.criterion_sign("coefficient > 0 with t > 2") == 1.0
    assert B.criterion_sign("QLIKE(a) - QLIKE(b) < 0 with t < -2") == -1.0
    assert B.criterion_sign("ratio >= 1.5") is None


# ---------------------------------------------------------------------- orientation
def test_orientation_avoid_rule_built_on_failed_hypothesis():
    rows = [_row("H-X1", "llm_in_sample", "contradicts", T0, t=1.2)]
    tg = _targets(_rule("R-PX-90", kind="avoid", ev=("H-X1",)))
    o = B.orientations(tg, rows, T0 + timedelta(days=1))
    assert o[("R-PX-90", "H-X1")] == -1.0
    # the in-sample failure supports the avoid rule; a later holdout 'supports' (the edge appears) counts against it
    rows.append(_row("H-X1", "clean_holdout", "supports", T0 + timedelta(days=2), t=2.5))
    its = B.result_items(rows, tg, {}, T0 + timedelta(days=3))
    zs = sorted(i.z for i in its)
    assert zs == pytest.approx([-2.5, 1.2])


def test_orientation_inconclusive_avoid_and_override():
    rows = [_row("H-X1", "llm_in_sample", "inconclusive", T0, t=0.3)]
    tg = _targets(_rule("R-PX-90", kind="avoid"), _rule("R-VOL-90", kind="expect"))
    o = B.orientations(tg, rows, T0 + timedelta(days=1))
    assert o[("R-PX-90", "H-X1")] == -1.0 and o[("R-VOL-90", "H-X1")] == 1.0
    its = {i.target: i.z for i in B.result_items(rows, tg, {}, T0 + timedelta(days=1))}
    assert its["R-PX-90"] == B.INCONCL_NULL_Z and its["R-VOL-90"] == 0.0
    o2 = B.orientations(tg, rows, T0 + timedelta(days=1), {"R-VOL-90": {"H-X1": -1}})
    assert o2[("R-VOL-90", "H-X1")] == -1.0


def test_links_add_signed_evidence():
    rows = [_row("H-Y1", "clean_holdout", "supports", T0, t=3.0)]
    tg = _targets(_rule("R-PX-90", kind="avoid", ev=("H-X1",)))
    its = B.result_items(rows, tg, {"R-PX-90": [{"h": "H-Y1", "sign": -1}]}, T0 + timedelta(days=1))
    assert len(its) == 1 and its[0].z == pytest.approx(-3.0) and its[0].target == "R-PX-90"


# ---------------------------------------------------------------------- posterior, forgetting, point in time
def test_posterior_is_weighted_stouffer_and_forgets():
    tg = _targets(_rule("R-VOL-90", grade="C"))["R-VOL-90"]
    its = [B.Item("R-VOL-90", T0, 2.0, 1.0, "result"), B.Item("R-VOL-90", T0, 2.0, 1.0, "result")]
    p = B.posterior(tg, its, T0)
    assert p["mu"] == pytest.approx((0.75 + 4.0) / 3.0)
    assert p["sd"] == pytest.approx(1 / math.sqrt(3.0))
    assert p["p_claim"] == pytest.approx(B._phi(p["mu"] / p["sd"]))
    later = B.posterior(tg, its, T0 + timedelta(days=tg.half_life))
    assert later["n_eff"] == pytest.approx(1.0)               # two items at half weight
    far = B.posterior(tg, its, T0 + timedelta(days=20 * tg.half_life))
    assert far["mu"] == pytest.approx(0.75, abs=1e-3)          # back to the grade prior
    assert B.posterior(tg, its, T0 - timedelta(seconds=1))["n_eff"] == 0.0   # nothing after `at` is used


def test_result_items_point_in_time():
    rows = [_row("H-X1", "clean_holdout", "supports", T0, t=2.0), _row("H-X1", "clean_holdout", "contradicts", T0 + timedelta(days=5), t=2.0)]
    tg = _targets(_rule("R-VOL-90"))
    its = B.result_items(rows, tg, {}, T0 + timedelta(days=1))
    assert len(its) == 1 and its[0].z > 0


def test_strength_and_half_lives():
    assert B.strength(0.0, 0.5) == 0.0
    assert B.strength(3.0, 0.999) == pytest.approx(0.998)
    assert B.strength(0.75, 0.99) == pytest.approx(0.98 * 0.5)
    assert B.half_life("R-MS-3")[0] == B.HL_FAST and B.half_life("R-VOL-3")[0] == B.HL_SLOW


def test_evaluate_drift_needs_history_and_flags_flip():
    tg = _targets(_rule("R-VOL-90", grade="C"))
    as_of = T0 + timedelta(days=70)
    early = [B.Item("R-VOL-90", T0, 3.0, 1.0, "result"), B.Item("R-VOL-90", T0, 3.0, 1.0, "result")]
    late = [B.Item("R-VOL-90", as_of - timedelta(days=2), -4.0, 1.0, "result") for _ in range(4)]
    r = B.evaluate(tg, early + late, as_of)["R-VOL-90"]
    assert r["drift"] and r["direction"] == "against" and r["p_claim_30d_ago"] > 0.9
    cold = B.evaluate(tg, late, as_of)["R-VOL-90"]
    assert not cold["drift"]                                     # nothing known 30 days ago: no drift flag
    assert not r["stale"] and B.evaluate(tg, early, as_of)["R-VOL-90"]["stale"]


# ---------------------------------------------------------------------- outcome track (blocked candidates)
def _bars(start: datetime, closes: list[float], lows=None, highs=None):
    ts = np.array([int((start + timedelta(hours=i)).timestamp() * 1000) for i in range(len(closes))], dtype=np.int64)
    c = np.array(closes, dtype=float)
    return ts, np.array(highs if highs else c * 1.001), np.array(lows if lows else c * 0.999), c


def test_score_event_stop_target_and_pit():
    t0 = datetime(2026, 11, 7, 20, tzinfo=UTC)
    ev = {"symbol": "X", "side": "short", "t0": t0, "entry": 100.0, "stop": 110.0}
    bars = _bars(t0, [99.0] * 24)
    r = B.score_event(ev, bars, t0 + timedelta(hours=24))
    assert r == pytest.approx((100 - 99) / 10 - B.VETO_COST_BPS * 1e-4 * 100 / 10)
    assert B.score_event(ev, bars, t0 + timedelta(hours=23)) is None          # window not complete at as_of
    hit = _bars(t0, [99.0] * 24, highs=[100.5] * 5 + [111.0] + [100.5] * 18)
    assert B.score_event(ev, hit, t0 + timedelta(hours=30)) == pytest.approx(-1.0 - B.VETO_COST_BPS * 1e-4 * 100 / 10)


def test_outcome_track_avoid_orientation():
    tg = _targets(_rule("R-PX-90", kind="avoid"))["R-PX-90"]
    t0 = datetime(2026, 11, 7, tzinfo=UTC)
    good_block = [{"symbol": s, "rules": ["R-PX-90"], "t0": t0 + timedelta(days=d), "seen": t0 + timedelta(days=d), "r": -0.8}
                  for d in range(6) for s in ("A", "B")]
    o = B.outcome_track(good_block, tg, t0 + timedelta(days=10))
    assert o["z"] > 0 and o["hit_rate"] > 0.8 and o["mu_r"] < 0
    bad_block = [{**x, "r": 0.9} for x in good_block]
    assert B.outcome_track(bad_block, tg, t0 + timedelta(days=10))["z"] < 0
    assert B.outcome_track(good_block, tg, t0) is None                        # nothing complete yet


def test_veto_events_dedupe_and_pit(tmp_path):
    def sess(name: str, as_of: str, cands: list[dict]):
        d = tmp_path / name
        d.mkdir()
        (d / "session.json").write_text(json.dumps({"as_of": as_of}), encoding="utf-8")
        (d / "candidates.json").write_text(json.dumps(cands), encoding="utf-8")

    c = {"symbol": "BTCUSDT", "side": "short", "sleeve": "trend_zoo_ew", "entry": 100.0, "stop": 110.0, "signal_close": "2026-11-07T20:00:00+00:00",
         "gate": {"blocked_by": ["R-PX-9"]}}
    sess("S20261107-2009", "2026-11-07T20:09:00Z", [c])
    sess("S20261108-0009", "2026-11-08T00:09:00Z", [c, {**c, "symbol": "ETHUSDT", "gate": {"blocked_by": []}}])
    sess("S20261108-0409", "2026-11-08T04:09:00Z", [{**c, "signal_close": "2026-11-08T04:00:00+00:00"}])
    ev = B.veto_events(tmp_path, datetime(2026, 11, 8, 1, tzinfo=UTC))
    assert len(ev) == 1 and ev[0]["rules"] == ["R-PX-9"] and ev[0]["seen"] == datetime(2026, 11, 7, 20, 9, tzinfo=UTC)
    assert len(B.veto_events(tmp_path, datetime(2026, 11, 9, tzinfo=UTC))) == 2


# ---------------------------------------------------------------------- views
def test_for_prompt_and_graded_from_state():
    st = {"as_of": "2026-12-06T22:00:00+00:00", "targets": {
        "R-PX-90": {"kind": "avoid", "grade": "B", "status": "active", "strength": 0.6, "direction": "with", "p_claim": 0.95, "stale": False,
                    "drift": False, "text": "WHEN weekend THEN no direction"},
        "R-SIG-90": {"kind": "prefer", "grade": "C", "status": "provisional", "strength": 0.2, "direction": "against", "p_claim": 0.3,
                     "stale": True, "drift": True, "text": "WHEN x THEN y"},
        "R-OLD-90": {"kind": "avoid", "grade": "C", "status": "retired", "strength": 0.0, "direction": "with", "p_claim": 0.5, "stale": True,
                     "drift": False, "text": "-"},
        "H-X1": {"kind": "hypothesis", "grade": "H", "status": "proposed", "strength": 0.1, "direction": "with", "p_claim": 0.6, "stale": False,
                 "drift": False, "text": "-"}}}
    txt = B.for_prompt(st).splitlines()
    assert txt[1].startswith("[+0.60] R-PX-90") and txt[2].startswith("[-0.20] R-SIG-90") and "stale,drift" in txt[2]
    assert len(txt) == 3                                           # retired rules and hypotheses are not in the prompt
    g = B.graded(st)
    assert set(g) == {"R-PX-90", "R-SIG-90", "R-OLD-90"} and g["R-PX-90"]["strength"] == 0.6


# ---------------------------------------------------------------------- WKD helpers
def test_wkd_window_geometry():
    fri = datetime(2026, 12, 4, 22, tzinfo=UTC)
    ms = np.array([int((fri + timedelta(hours=h)).timestamp() * 1000) for h in (-1, 0, 48, 49)], dtype=np.int64)
    assert W.in_window_ms(ms).tolist() == [False, True, True, False]
    assert str(W.friday_of_ms(ms[1:3])[0]) == "2026-12-04" and str(W.friday_of_ms(ms[1:3])[1]) == "2026-12-04"


def test_wkd_expanding_state_uses_past_only():
    q = np.r_[np.arange(1.0, 31.0), 100.0, 0.0]
    st, lo, hi = W.expanding_state(q, min_past=26)
    assert st[:26].tolist() == [""] * 26
    assert st[30] == "HV" and st[31] == "LV"
    assert hi[30] == pytest.approx(np.quantile(q[:30], 2 / 3))


def test_wkd_variance_ratio():
    assert W.variance_ratio(np.array([1.0, -1.0, 1.0, -1.0])) == 0.0
    assert W.variance_ratio(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    assert W.holm({"a": 0.01, "b": 0.04, "c": 0.5}) == {"a": 0.03, "b": 0.08, "c": 0.5}


# ---------------------------------------------------------------------- BIAS stage 2: forward streams reach linked rules
def test_forward_items_reach_linked_rules_with_the_link_sign():
    tg = B.build_targets([_rule("R-PX-90", kind="avoid", ev=("H-X1",))], {"H-W3": {"prior": 0.5}}, ["H-W3"])
    st = {"as_of": T0.isoformat(), "source": "wkd_forward",
          "tests": [{"hypothesis": "H-W3", "criterion": "D + 0.10 > 0 (x)", "t": 2.0, "n": 13, "need": 13}]}
    links = {"R-PX-90": [{"h": "H-W3", "sign": -1}]}
    its = {i.target: i for i in B.forward_items(st, tg, T0 + timedelta(days=1), links)}
    assert its["H-W3"].z == pytest.approx(2.0) and its["R-PX-90"].z == pytest.approx(-2.0) and its["R-PX-90"].w == pytest.approx(B.FWD_W)
    assert "R-PX-90" not in {i.target for i in B.forward_items(st, tg, T0 + timedelta(days=1))}     # without links: as before
    assert B.forward_items(st, tg, T0 - timedelta(days=1), links) == []                             # status from the future: ignored


def test_stream_status_is_point_in_time(tmp_path):
    p = tmp_path / "data" / "research" / "srz" / "forward" / "status_history.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps({"as_of": (T0 + timedelta(hours=h)).isoformat(), "source": "srz.runner", "tests": [], "h": h}) + "\n"
                         for h in (0, 5, 10)), encoding="utf-8")
    assert B.status_at(p, T0 - timedelta(hours=1)) is None
    assert B.status_at(p, T0 + timedelta(hours=7))["h"] == 5
    assert [s["h"] for s in B.stream_statuses(T0 + timedelta(hours=11), tmp_path)] == [10]
