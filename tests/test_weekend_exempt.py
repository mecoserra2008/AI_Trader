from ai_trader.agent.decision import weekend_exempt
from ai_trader.execution.gate import GateResult

WKND = "block R-PX-9: next bar is inside the TradFi weekend window (Fri 17:00 ET - Sun 18:00 ET)"


def g_block(reasons, blocked=("R-PX-9",)):
    return GateResult("block", ["R-PX-6", "R-PX-9"], list(reasons), list(blocked), [])


def test_tsmom30_weekend_only_block_becomes_pass():
    g = weekend_exempt("trend_tsmom30", g_block(["side short from the zoo_ensemble signal (-0.76)", WKND]))
    assert g.decision == "pass" and g.blocked_by == []
    assert any("exempt for trend_tsmom30" in r for r in g.reasons)
    assert not any("next bar is inside" in r for r in g.reasons)


def test_other_sleeves_stay_blocked():
    # user 2027-01-02: trend_zoo_ew and bookv1_specA joined the exemption; the legacy trend_4h sleeve stays blocked
    for sleeve in ("trend_zoo_ew", "bookv1_specA"):
        assert weekend_exempt(sleeve, g_block([WKND])).decision == "pass"
    g = weekend_exempt("trend_4h", g_block([WKND]))
    assert g.decision == "block" and g.blocked_by == ["R-PX-9"]


def test_part_b_and_other_blockers_untouched():
    b = weekend_exempt("trend_tsmom30", g_block(["block R-PX-9: weekend_shock_follow takes its direction from the weekend move"]))
    assert b.decision == "block"
    two = weekend_exempt("trend_tsmom30", g_block([WKND, "block R-PX-2: fade"], blocked=("R-PX-9", "R-PX-2")))
    assert two.decision == "block" and two.blocked_by == ["R-PX-9", "R-PX-2"]


def test_pass_is_unchanged():
    g = GateResult("pass", ["R-PX-9"], ["ok"], [], [])
    assert weekend_exempt("trend_tsmom30", g) is g


def test_session_candidates_exempt_trend_sleeves():
    from ai_trader.agent.session import WEEKEND_ENTRY_OK

    assert WEEKEND_ENTRY_OK == ("trend_tsmom30", "trend_zoo_ew", "bookv1_specA")
