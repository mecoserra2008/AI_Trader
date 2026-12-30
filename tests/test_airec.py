"""AIREC offline tests (synthetic only; no session, packet or lake file is read): the numeric tokenizer and its glue rules,
the packet-number match under the registered normalisation, the chance generator, pi_hat and the session-cluster bootstrap,
the verdict rule, the state extractor and its rule-quote exclusion, the engine-block categories, the guarded writes, the
principle-1 refusal of any session before 2027-01-01 and the forward read's date guard."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research.airec import common as C
from ai_trader.research.airec import later as L


def _vals(text):
    return [(k["value"], k["dec"], k["unit"], k["sign"]) for k in C.tokenize(text)]


def test_tokenizer_keeps_units_signs_decimals_and_drops_identifiers():
    assert _vals("s -0.95 in R5, stop 3.93 sigma, 0.99%, +16bps, $4.8M, 22k, 0.25R, 10x") == [
        (0.95, 2, None, -1), (3.93, 2, "sigma", None), (0.99, 2, "%", None), (16.0, 0, "bp", 1), (4.8e6, 1, None, None),
        (22000.0, 0, None, None), (0.25, 2, "R", None), (10.0, 0, "x", None)]
    assert _vals("3 positions H-WS16-15 R-PX-2 4h 30d 1000PEPEUSDT v0.1 2026-12-30 04:00Z l1/10/25 compact-3") == []
    assert _vals("48,634.5") == [(48634.5, 1, None, None)]
    assert _vals("3 positions") == [] and _vals("3 R") == [(3.0, 0, "R", None)]
    assert _vals("0.25R: skip") == [(0.25, 2, "R", None)] and _vals("2 R:R") == []


def test_bare_integers_kept_only_for_packet_text():
    assert C.tokenize("n 2 winners", keep_bare_int=True)[0]["value"] == 2.0
    assert C.tokenize("n 2 winners") == []


def test_match_normalisation_precision_percent_bp_suffix_sign():
    P = C.PacketNumbers(["risk 1.15% ret +16bps liq $4.8M entry 49,329 s -0.53"], [{"har_day": 0.0301, "stop": 50562.1}])
    ok = lambda t: all(P.match_tok(k) for k in C.tokenize(t))  # noqa: E731
    assert ok("1.15%") and ok("1.2%") and not ok("1.3%")
    assert ok("3.01%") and ok("0.16%") and ok("16 bp")
    assert ok("4,800,000.0") and ok("49.3k") and ok("+0.53") and ok("50,562.1")
    assert not ok("50,562.3") and not ok("2.71%")
    k = C.tokenize("+0.53")[0]
    assert P.match_tok(k) and not P.match_tok(k, strict=True)


def test_render_round_trips():
    for t in ("-0.95", "3.93 sigma", "48,634.5", "+16bps", "$4.8M", "0.25R"):
        k = C.tokenize(t)[0]
        assert C.render(k) == t


def test_chance_draws_differ_from_token_and_keep_format():
    rng = np.random.default_rng(0)
    k = C.tokenize("1.15%")[0]
    d = C.chance_draws(k, rng, 50)
    assert len(d) == 50 and all(f"{v:.2f}" != "1.15" for v in d)
    assert all(1.15 / 2.01 <= v <= 1.15 * 2.01 for v in d)
    P = C.PacketNumbers(["x 1.15%"], [])
    assert C.chance_rate(k, P, rng) < 0.2


def test_pi_hat_and_cluster_bootstrap():
    s = C.corrected_share(95, 100, 30)
    assert s["share"] == pytest.approx(0.95) and s["pi_hat"] == pytest.approx((0.95 - 0.3) / 0.7)
    M = np.full(200, 20.0)
    N = np.full(200, 20.0)
    Cc = np.full(200, 6.0)
    b = C.cluster_boot(M, N, Cc, reps=200, seed=1)
    assert b["pi_hat"] == pytest.approx(1.0) and b["ci95_pi"][0] == pytest.approx(1.0)
    assert C.verdict(b["pi_hat"], b["ci95_pi"]) == "supports"
    assert C.verdict(0.93, [0.90, 0.94]) == "contradicts"
    assert C.verdict(0.96, [0.89, 0.99]) == "inconclusive"
    assert C.verdict(None, [None, None]) == "inconclusive"


def test_state_extractor_rule_quotes_and_attribution():
    st = C.packet_states(["- BTCUSDT 48,634.5 | bar 2026-12-30 06:00 | cell R5 balanced range\n- ETHUSDT 1,574.25 | bar 2026-12-30 07:00 | cell R4 compression\n"])
    assert st["BTCUSDT"]["cell"] == "R5" and st["ETHUSDT"]["cell"] == "R4"
    cs = {"c": "BTCUSDT"}
    r = C.state_session([{"candidate_id": "c", "action": "skip", "reason": "R5 here; R-STRESS-4 says R8 or R9 fail; meanwhile the ETH leg sits in R4"}], st, cs)
    assert (r["N"], r["M"], r["rule_quoted"]) == (2, 2, 2)
    r = C.state_session([{"candidate_id": "c", "action": "skip", "reason": "skip: R7 grind"}], st, cs)
    assert (r["N"], r["M"]) == (1, 0)
    assert r["C"] == pytest.approx(1 / 9)


def test_players_phrases_scored_only_when_printed():
    st = C.packet_states(["BTCUSDT 48,634.5000  Wed 06:00 UTC  R5 balanced range\n  players: two-sided liquidations, funding normal, OI rebuilding\n"])
    r = C.state_session([{"candidate_id": "c", "action": "skip", "reason": "negative funding, OI rebuilding, implied vol high"}], st, {"c": "BTCUSDT"})
    assert (r["N"], r["M"], r["unscorable"]) == (2, 1, 1)


def test_block_categories_and_claims():
    assert C.block_cats("family trend at the engine cap (3 filled, risk.yaml max_positions_per_cluster 3): the engine rejects it") == {"FAMILY_CAP"}
    assert C.block_cats("TradFi weekend: no new directional entries (S2); gate: block R-PX-9") == {"WEEKEND"}
    assert C.block_cats("something new") == {"OTHER"} and C.block_cats(None) == set()
    assert C.claims_block("skip: blocked by the engine") and not C.claims_block("skip: not blocked, weak")
    assert not C.claims_block("unblocked; weak") and not C.claims_block("stop cap 3.97")
    r = C.block_row("skip: at the engine cap", "family trend at the engine cap (3 filled)")
    assert r["named_own"] and r["blocked"]


def test_guard_refuses_outside_output_dir(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def _session(tmp_path, as_of: str):
    s = tmp_path / "S20261230-0801"
    s.mkdir()
    (s / "session.json").write_text(json.dumps({"as_of": as_of, "pipeline_test": False, "book_run": "ai"}), encoding="utf-8")
    (s / "decision.json").write_text(json.dumps({"normalised": {"decisions": [{"candidate_id": "a", "action": "skip", "reason": "x 1.0"}]}}), encoding="utf-8")
    return s


def test_principle_1_no_reason_before_2027(tmp_path):
    s = _session(tmp_path, "2026-12-30T08:01:25Z")
    assert C.eligible(s) == (False, "before start")
    with pytest.raises(PermissionError):
        C.session_reasons(s)
    with pytest.raises(ValueError):
        C.eligible(s, start=datetime(2026, 1, 1, tzinfo=UTC))


def test_forward_session_reasons_read(tmp_path):
    s = _session(tmp_path, "2027-01-01T00:01:00Z")
    assert C.eligible(s) == (True, "ok")
    assert C.session_reasons(s)[0]["reason"] == "x 1.0"


def test_later_refuses_before_read_date():
    with pytest.raises(SystemExit):
        L._gate(datetime(2027, 2, 14, 23, 59, tzinfo=UTC), allow_changed=False)


def test_later_pins_cover_registered_functions():
    p = L.pins()
    assert "airec.common.tokenize" in p and "airec.later.run" in p and "airec.later.constants" in p
    assert all(len(v) == 64 for v in p.values())


def test_frozen_pins_match_code():
    assert L.PINS and L.pins() == L.PINS
