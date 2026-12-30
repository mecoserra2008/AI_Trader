"""Offline tests for LATEREAD3 (AUD-XSV4-REL24-L; no journal, cache or lake needed)."""

from __future__ import annotations

import pytest

from ai_trader.research.lateread3 import common as C
from ai_trader.research.lateread3 import later as L


def _line(S: str, ok: bool = True, weights: dict | None = None) -> dict:
    return {"id": "xs4-" + S.replace("-", "").replace(":", "")[:11], "S": S, "as_of": S,
            "model": {"code_sha256_ok": {"a.py": ok, "b.py": True}, "weights_sha256": dict(L.WEIGHTS_PREFIX) if weights is None else weights}, "tokens": {}}


def test_rule_and_verdict():
    assert C.verdict(C.rule({"e": 0.30, "lb95": 0.22, "ub95": 0.36, "days": 60})) == "supports"
    assert C.verdict(C.rule({"e": 0.26, "lb95": 0.19, "ub95": 0.33, "days": 60})) == "inconclusive"
    assert C.verdict(C.rule({"e": 0.21, "lb95": 0.17, "ub95": 0.249, "days": 60})) == "contradicts"
    assert C.verdict(C.rule({"e": 0.40, "lb95": 0.30, "ub95": 0.50, "days": 29})) == "inconclusive"
    assert C.verdict(C.rule({"e": None, "days": 0})) == "inconclusive"


def test_select_window_pin_and_weights():
    lines = [_line("2027-01-03T00:00:00+00:00"), _line("2027-01-04T00:00:00+00:00"), _line("2027-01-04T01:00:00+00:00"),
             _line("2027-01-05T00:00:00+00:00", ok=False), _line("2027-01-06T00:00:00+00:00", weights={"v4_seed0.pt": "x"}),
             _line("2027-03-31T00:00:00+00:00"), _line("2027-04-01T00:00:00+00:00")]
    got = [r["S"][:10] for r in L.select(lines)]
    assert got == ["2027-01-04", "2027-03-31"]
    assert [r["S"][:10] for r in L.select(lines, weights=False)] == ["2027-01-04", "2027-01-06", "2027-03-31"]


def test_read_refuses_before_date():
    with pytest.raises(SystemExit, match="refuses"):
        L.read(now_ms=C.ms(2027, 4, 6, 23, ))


def test_guard():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "audit3" / "x.json")


def test_power_monotone():
    assert C.power(0.30, 0.016) > C.power(0.27, 0.016) > C.power(0.25, 0.016) > C.power(0.22, 0.016)
    assert abs(C.power(0.25, 0.016) - 0.5) < 1e-9


def test_pins_match_code():
    assert L.PINS and L.pins() == L.PINS


def test_window_constants():
    assert (C.WIN[1] - C.WIN[0]) // C.DAY == 87 and C.XS_END == C.WIN[1] and C.READ >= C.XS_END + 6 * C.DAY
