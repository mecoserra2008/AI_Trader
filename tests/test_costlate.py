"""Offline tests for COSTLATE (no lake, no flow_3s, no parent outputs needed)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import pytest

from ai_trader.research.costlate import common as C
from ai_trader.research.costlate import frozen as F
from ai_trader.research.costlate import later as L
from ai_trader.research.costlate import premise as P

T_OK = {"liquid": {"mean": 1.8, "se": 0.15, "df": 11, "p_gt": 0.004}, "mid": {"mean": 3.4, "se": 0.2, "df": 30, "p_gt": 1e-8},
        "illiquid": {"mean": 4.3, "se": 0.2, "df": 30, "p_gt": 1e-9}}


def test_slipt_rule():
    assert C.slipt_rule(T_OK)["verdict"] == "supports"
    assert C.slipt_rule(T_OK | {"illiquid": {"mean": 5.4, "se": 0.2, "df": 30, "p_gt": 1e-9}})["verdict"] == "inconclusive"
    assert C.slipt_rule(T_OK | {"liquid": {"mean": 1.5, "se": 0.2, "df": 11, "p_gt": 0.17}})["verdict"] == "inconclusive"
    assert C.slipt_rule(T_OK | {"liquid": {"mean": 1.0, "se": 0.1, "df": 11, "p_gt": 0.99}})["verdict"] == "contradicts"
    assert C.slipt_rule({k: v for k, v in T_OK.items() if k != "mid"})["verdict"] == "inconclusive"


def test_mae_rule():
    assert C.mae_rule({"ratio": 0.5, "ratio_p5": 0.4, "ratio_p95": 0.62, "n": 60})["verdict"] == "supports"
    assert C.mae_rule({"ratio": 0.79, "ratio_p5": 0.6, "ratio_p95": 1.02, "n": 60})["verdict"] == "inconclusive"
    assert C.mae_rule({"ratio": 0.95, "ratio_p5": 0.85, "ratio_p95": 1.1, "n": 60})["verdict"] == "contradicts"
    assert C.mae_rule({"ratio": 0.5, "ratio_p5": 0.4, "ratio_p95": 0.6, "n": 9})["verdict"] == "inconclusive"
    assert C.mae_rule({"n": 0, "ratio": None})["verdict"] == "inconclusive"


def test_sweep_rule():
    t = {"n": 60, "partial": 0.6, "partial_unit": {"p10": 0.4}, "partial_day": {"p10": 0.45}, "partial_contra": False}
    assert C.sweep_rule(t)["verdict"] == "supports"
    assert C.sweep_rule(t | {"partial": 0.49})["verdict"] == "inconclusive"
    assert C.sweep_rule(t | {"partial_day": {"p10": 0.3}})["verdict"] == "inconclusive"
    assert C.sweep_rule(t | {"partial": 0.1, "partial_contra": True})["verdict"] == "contradicts"
    assert C.sweep_rule(t | {"n": 9})["verdict"] == "inconclusive"


def test_er_rule():
    ok = {"n": 50, "pass": True, "fail": False}
    assert C.er_rule({"trend": ok, "candidates": {"n": 5, "pass": False, "fail": True}})["verdict"] == "supports"
    assert C.er_rule({"trend": ok, "candidates": ok})["verdict"] == "supports"
    assert C.er_rule({"trend": ok, "candidates": {"n": 30, "pass": False, "fail": False}})["verdict"] == "inconclusive"
    assert C.er_rule({"trend": ok, "candidates": {"n": 30, "pass": False, "fail": True}})["verdict"] == "contradicts"
    assert C.er_rule({"trend": {"n": 10, "pass": True, "fail": False}, "candidates": {"n": 0}})["verdict"] == "inconclusive"


def test_delta_r_and_coverage():
    assert C.delta_r(100.0, 99.0, 3.3, 7.5, 3.3, 7.5) == 0.0
    assert abs(C.delta_r(100.0, 99.0, 3.3, 7.5, 4.3, 7.5) - 0.01 / 1.108) < 1e-12
    assert C.delta_r(100.0, 98.0, 3.3, 7.5, 3.3, 6.5) < 0
    assert C.coverage_rule(28)["ok"] and not C.coverage_rule(27)["ok"]
    assert C.verdict_data_failed("x") == {"verdict": "inconclusive", "run": False, "data_failed": True, "why": "x"}


def test_priors_charter_v4():
    assert [C.prior(h) for h in C.IDS] == [0.3, 0.3, 0.2, 0.2, 0.15]
    for h in C.IDS:
        assert C.prior(h) <= C.CAP_KIND[h][1] and C.prior(h) <= C.ANALYST[h] / 1.5 + 1e-12


def test_guard():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "archive" / "flow_3s" / "x.json")
    assert C.guard(C.OUT / "x.json").name == "x.json"


def test_windows_and_read_date():
    assert C.J_HI > C.J_LO > C.J_WARM and (C.J_HI - C.J_LO).days == C.J_DAYS
    assert C.READ_FROM >= C.J_TAIL and C.AS_OF_READ >= C.J_TAIL and C.READ_BY.date() == date(2027, 2, 10)
    assert C.BASE_HI <= C.J_WARM


def test_read_refuses_before_date():
    with pytest.raises(SystemExit, match="refuses"):
        L.read(now=datetime(2027, 2, 2, 23, 59, tzinfo=UTC))


def test_base_file_pinned():
    assert C.sha_file(C.BASE_FILE) == C.BASE_SHA256
    b = C.base()
    assert set(b) >= {"taker", "peg", "tf", "sweep", "sources", "window"}
    assert all(len(b["sweep"]["S"][s]) == len(b["sweep"]["days"]) for s in b["sweep"]["S"])


def test_pins_match_code():
    assert L.PINS and L.pins() == L.PINS


def test_power_helpers_monotone():
    assert C.power_slipt(2.2, 0.17, 11, 1.75) > C.power_slipt(1.72, 0.17, 11, 1.75) > C.power_slipt(1.45, 0.17, 11, 1.75)
    assert C.power_ratio(0.5, 0.05) > C.power_ratio(0.7, 0.05) > C.power_ratio(0.79, 0.05)
    assert C.power_partial(0.8, 100) > C.power_partial(0.6, 100) > C.power_partial(0.5, 100) - 1e-12
    assert C.power_tost(0.0, 0.01, 60) > C.power_tost(0.01, 0.01, 60) > C.power_tost(0.019, 0.01, 60)


def test_prune_schedule_oldest_first():
    sizes = {"2026-11-07": 1_000, "2026-11-08": 1_000, "2026-12-30": 1_000}
    r = P.prune_schedule(sizes, other_bytes=0, growth=1_000, budget=4_500, min_days=14, start=date(2026, 12, 31), horizon=40)
    assert r["first_prune"] is not None and min(r["pruned"]) == "2026-11-07"
    assert r["pruned"]["2026-11-07"] <= r["pruned"]["2026-11-08"]
    assert all(date.fromisoformat(v) - date.fromisoformat(k) >= __import__("datetime").timedelta(days=14) for k, v in r["pruned"].items())


def test_candidate_units_parsing(tmp_path):
    s = tmp_path / "S20270105-0001"
    s.mkdir()
    (s / "session.json").write_text(json.dumps({"as_of": "2027-01-05T00:01:00+00:00"}), encoding="utf-8")
    rows = [{"symbol": "BTCUSDT", "side": "long", "entry_type": "pegged_limit", "entry": 100.0, "stop": 95.0, "asset_class": "crypto", "gate": {"decision": "pass"}, "sleeve": "x"},
            {"symbol": "ETHUSDT", "side": "short", "entry_type": "pegged_limit", "entry": 10.0, "stop": 11.0, "asset_class": "crypto", "gate": {"decision": "block"}},
            {"symbol": "TSLAUSDT", "side": "long", "entry_type": "market", "entry": 10.0, "stop": 9.0, "asset_class": "tradfi", "gate": {"decision": "pass"}},
            {"symbol": "SOLUSDT", "side": "short", "entry_type": "market", "entry": 10.0, "stop": 11.0, "asset_class": "crypto", "gate": {"decision": "pass"}}]
    (s / "candidates.json").write_text(json.dumps(rows), encoding="utf-8")
    u = F.candidate_units(C.J_LO, C.J_HI, sessions_dir=tmp_path)
    assert [(x["symbol"], x["side"], x["entry_type"]) for x in u] == [("BTCUSDT", 1, "pegged_limit"), ("SOLUSDT", -1, "market")]
    assert F.candidate_units(datetime(2027, 2, 1, tzinfo=UTC), datetime(2027, 3, 1, tzinfo=UTC), sessions_dir=tmp_path) == []
    assert F.engine_legs("pegged_limit") == (3.3, 7.5) and F.engine_legs("market") == (7.5, 7.5)


def test_unit_measure_decision_candle():
    n = 2000
    ms = np.arange(n, dtype=np.int64) * C.S3
    mid = np.full(n, 100.0)
    usable = np.ones(n, bool)
    usable[1000:1006] = False
    a = {"ms": ms, "mid": mid, "low": mid - 0.02, "high": mid + 0.02, "spread_bps": np.full(n, 2.0), "db25": np.full(n, 1e6), "da25": np.full(n, 1e6),
         "span": np.full(n, 30.0), "book_cov": np.ones(n), "present": np.ones(n, bool), "usable": usable}
    tick = np.full(n, 0.01)
    U = F.unit_measure("X", a, tick, "crypto", [{"uid": "a", "t": int(ms[1005] + C.S3), "side": 1}, {"uid": "b", "t": int(ms[100] + C.S3 + 1500), "side": -1},
                                                 {"uid": "c", "t": int(ms[1999] + C.S3), "side": 1}])
    r = {x["uid"]: x for x in U.to_dicts()}
    assert r["a"]["j"] == 999 and np.isfinite(r["a"]["peg"])          # steps back over the unusable candles (within 30 s)
    assert r["b"]["j"] == 100 and np.isfinite(r["b"]["taker"])
    assert r["c"]["j"] == 1999 and np.isnan(r["c"]["peg"]) and r["c"]["why"]   # no 15-minute window left: unmeasured
