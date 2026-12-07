"""BIAS stage 2: shadow graded bias gate (research.bias_shadow), its decision-session hook, and the read-only proof:
a session prepared and decided with the hook is byte-identical to one without it (candidates, approvals, intents, the
Rust engine's sizing and the paper book)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ai_trader.agent import decision as dm
from ai_trader.agent.session import Candidate, p_first
from ai_trader.research import bias_shadow as BS
from tests.test_decision_session import SIG, SYM, T, fake_analyse, flat_path, needs_atx, no_monitor, no_signals, write_bars

CFG = {**BS.DEFAULTS}
GATE = {"min_net_er": 0.0, "exclusive": True}


def _ledger(**strengths) -> dict:
    """{rule: (strength, direction)} -> a ledger view as ledger_at returns it."""
    return {"as_of": "2026-11-10T07:05:00+00:00",
            "targets": {k.replace("_", "-"): {"mu": 1.0, "p_claim": 0.9 if d == "with" else 0.1, "n_eff": 3.0, "strength": s, "direction": d}
                        for k, (s, d) in strengths.items()}}


def _row(cid="zoo-BTCU", blocked=None, decision="pass", blocked_by=(), warnings=(), reasons=(), net_er=0.10) -> dict:
    return {"id": cid, "symbol": "BTCUSDT", "sleeve": "trend_zoo_ew", "side": "short", "entry": 100.0, "stop": 104.0, "signal_close": "2026-12-05T20:00:00+00:00",
            "net_er": net_er, "blocked": blocked,
            "gate": {"decision": decision, "blocked_by": list(blocked_by), "warnings": list(warnings), "reasons": list(reasons), "rules_applied": []}}


R9 = "block R-PX-9: next bar is inside the TradFi weekend window (Fri 17:00 ET - Sun 18:00 ET)"


def _weekend_row(**kw) -> dict:
    return _row(blocked=f"{BS.S4}; gate: {R9}", decision="block", blocked_by=("R-PX-9",), reasons=("side short ...", R9, "trend-family"), **kw)


# ---------------------------------------------------------------------- pieces
def test_split_blocked_separates_bias_ev_and_hard_pieces():
    sp = BS.split_blocked(_weekend_row())
    assert sp["bias_rules"] == ["R-PX-9"] and sp["s4"] and sp["ev"] == [] and sp["other"] is None
    r = _row(blocked=f"gate: {R9}; net E[R] -0.020 <= 0.0 (paper gate; engine rejects); symbol already in the paper book (one position per symbol); "
                     "its rule exit is sent this pass; KILL switch (data/exec/KILL)", decision="block", blocked_by=("R-PX-9",), reasons=(R9,))
    sp = BS.split_blocked(r)
    assert sp["bias_rules"] == ["R-PX-9"] and len(sp["ev"]) == 1
    assert sp["other"] == "symbol already in the paper book (one position per symbol); its rule exit is sent this pass; KILL switch (data/exec/KILL)"
    sp = BS.split_blocked(_row(blocked="gate: no_data", decision="block", blocked_by=("no_data",), reasons=("no 1h bar known at as_of",)))
    assert sp["bias_rules"] == [] and sp["other"] == "gate: no_data"
    sp = BS.split_blocked(_row(warnings=("R-MAP-9",)))
    assert sp["warn_rules"] == ["R-MAP-9"] and sp["other"] is None


def test_grade_rule_thresholds():
    led = _ledger(R_PX_9=(0.40, "with"), R_PX_2=(0.85, "with"), R_MAP_3=(0.10, "with"), R_MAP_4=(0.60, "against"), R_AVOID_1=(0.05, "with"))
    g = {r: BS.grade_rule(r, led, CFG, "block") for r in ("R-PX-9", "R-PX-2", "R-MAP-3", "R-MAP-4", "R-AVOID-1", "R-NEW-1")}
    assert g["R-PX-9"]["severity"] == "penalty" and g["R-PX-9"]["penalty_r"] == pytest.approx(0.40 * 0.63)
    assert g["R-PX-2"]["severity"] == "block"
    assert g["R-MAP-3"]["severity"] == "info" and g["R-MAP-4"]["severity"] == "info"     # weak, or evidence now against
    assert g["R-AVOID-1"]["severity"] == "block"                                           # hard, whatever its strength
    assert g["R-NEW-1"]["severity"] == "block" and "not in ledger" in g["R-NEW-1"]["note"]  # unknown: the real gate's behaviour
    assert BS.grade_rule("R-NEW-1", led, CFG, "warn")["severity"] == "info"


def test_shadow_candidate_outcomes():
    # R-PX-9 at 0.40: penalty 0.252 R takes +0.10 below the paper gate -> penalised but not eligible (the report's example)
    c = BS.shadow_candidate(_weekend_row(), _ledger(R_PX_9=(0.40, "with")), CFG, GATE)
    assert c["graded"]["outcome"] == "penalise" and c["graded"]["net_er_adj"] == pytest.approx(0.10 - 0.252)
    assert not c["graded"]["eligible"] and not c["real"]["eligible"] and not c["differs"]
    # a weak R-PX-9 is information only: graded lets the weekend candidate through, the veto did not
    c = BS.shadow_candidate(_weekend_row(), _ledger(R_PX_9=(0.10, "with")), CFG, GATE)
    assert c["graded"]["outcome"] == "allow" and c["graded"]["eligible"] and c["differs"]
    # a small penalty that leaves a positive edge passes
    c = BS.shadow_candidate(_weekend_row(net_er=0.30), _ledger(R_PX_9=(0.30, "with")), CFG, GATE)
    assert c["graded"]["outcome"] == "penalise" and c["graded"]["eligible"]
    # strong rule blocks; hard non-bias pieces block in both modes
    assert BS.shadow_candidate(_weekend_row(), _ledger(R_PX_9=(0.9, "with")), CFG, GATE)["graded"]["outcome"] == "block"
    r = _weekend_row()
    r["blocked"] += "; KILL switch (data/exec/KILL)"
    c = BS.shadow_candidate(r, _ledger(R_PX_9=(0.05, "with")), CFG, GATE)
    assert c["graded"]["outcome"] == "allow" and not c["graded"]["eligible"] and "KILL" in c["graded"]["why"]
    # an unblocked candidate stays eligible with no rule fired
    c = BS.shadow_candidate(_row(), _ledger(), CFG, GATE)
    assert c["graded"]["outcome"] == "allow" and c["graded"]["eligible"] and c["real"]["eligible"]


def test_ledger_at_is_point_in_time(tmp_path):
    h = tmp_path / "history.jsonl"
    h.write_text("".join(json.dumps({"as_of": a, "t": {"R-PX-9": [mu, p, 3.0]}}) + "\n" for a, mu, p in
                         (("2026-12-06T21:55:00+00:00", 0.62, 0.985), ("2026-12-07T05:05:00+00:00", 1.5, 0.999))), encoding="utf-8")
    assert BS.ledger_at(datetime(2026, 12, 6, 20, tzinfo=UTC), h) is None
    a = BS.ledger_at(datetime(2026, 12, 7, 4, tzinfo=UTC), h)
    assert a["as_of"].startswith("2026-12-06") and a["targets"]["R-PX-9"]["strength"] == pytest.approx(0.97 * 0.62 / 1.5, abs=1e-3)
    assert BS.ledger_at(datetime(2026, 12, 8, tzinfo=UTC), h)["targets"]["R-PX-9"]["strength"] == pytest.approx(0.998, abs=1e-3)


def _session(d: Path, sid: str, as_of: str, rows: list[dict], test: bool = False) -> Path:
    s = d / sid
    s.mkdir(parents=True)
    (s / "session.json").write_text(json.dumps({"session_id": sid, "as_of": as_of, "prepared_at": as_of, "pipeline_test": test,
                                                "paper_gate": GATE, "tool_versions": {"rules_hash": "x"}}), encoding="utf-8")
    (s / "candidates.json").write_text(json.dumps(rows), encoding="utf-8")
    return s


def _hist(p: Path, strength_mu: float = 0.62, p_claim: float = 0.985, as_of: str = "2026-12-04T00:00:00+00:00") -> Path:
    p.write_text(json.dumps({"as_of": as_of, "t": {"R-PX-9": [strength_mu, p_claim, 3.0]}}) + "\n", encoding="utf-8")
    return p


def test_hook_writes_shadow_and_index_idempotently_and_skips_pipeline_tests(tmp_path):
    h = _hist(tmp_path / "history.jsonl")
    s = _session(tmp_path / "sessions", "S20261205-2009", "2026-12-05T20:09:00Z", [_weekend_row(), _row(cid="zoo-ETHU")])
    before = {f.name: f.read_bytes() for f in s.iterdir()}
    out = tmp_path / "shadow"
    p = BS.hook(s, out=out, hist_path=h)
    BS.hook(s, out=out, hist_path=h)
    assert {f.name: f.read_bytes() for f in s.iterdir()} == before, "the hook never writes into the session"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["weekend"] and doc["ledger_as_of"].startswith("2026-12-04") and doc["summary"]["penalise"] == 1 and doc["summary"]["allow"] == 1
    idx = (out / "index.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(idx) == 1 and json.loads(idx[0])["session_id"] == "S20261205-2009"
    t = _session(tmp_path / "sessions", "S20261205-2010", "2026-12-05T20:10:00Z", [_row()], test=True)
    assert BS.hook(t, out=out, hist_path=h) is None and not (out / "S20261205-2010.json").exists()


def test_score_and_report_compare_veto_with_graded(tmp_path, monkeypatch):
    h = _hist(tmp_path / "history.jsonl", 0.1, 0.6)        # weak R-PX-9: graded allows the weekend candidate
    s = _session(tmp_path / "sessions", "S20261205-2009", "2026-12-05T20:09:00Z", [_weekend_row(), _row(cid="tsm-ETHU") | {"symbol": "ETHUSDT"}])
    out = tmp_path / "shadow"
    BS.hook(s, out=out, hist_path=h)
    t0 = datetime(2026, 12, 5, 20, tzinfo=UTC)
    ts = np.array([int((t0 + timedelta(hours=k)).timestamp() * 1000) for k in range(30)])

    def reader(sym, start, end):
        drop = (np.arange(30) >= 10) * (2.0 if sym == "BTCUSDT" else 0.0)   # BTC falls to 98 from bar 10, ETH stays at 100
        px = 100.0 - drop
        return ts, px + 0.5, px - 0.5, px

    rows = BS.score(t0 + timedelta(hours=30), out=out, reader=reader)
    assert len(rows) == 2
    assert len(BS.score(t0 + timedelta(hours=30), out=out, reader=reader)) == 2     # a re-run skips scored_meta.json (not a session)
    r = {x["symbol"]: x for x in rows}
    assert r["BTCUSDT"]["r"] == pytest.approx(2.0 / 4.0 - 10.8e-4 * 100 / 4)    # short from 100, closes 98 after 24 h
    assert not r["BTCUSDT"]["real_eligible"] and r["BTCUSDT"]["graded_eligible"]
    s2 = BS.summarize(rows)
    assert s2["graded_only"]["n"] == 1 and s2["veto"]["n"] == 1 and s2["graded"]["n"] == 2 and s2["weekends"] == 1
    monkeypatch.setattr(BS, "load_config", lambda path=None: CFG)
    txt = "\n".join(BS.report_lines(out))
    assert "graded only" in txt and "1 / 4" in txt


# ---------------------------------------------------------------------- read-only proof
def _blocking_gate(cands, states, as_of):
    g = {}
    for c in cands:
        blk = c.id.endswith("1")
        g[c.id] = {"decision": "block" if blk else "pass", "rules_applied": ["R-PX-9"], "reasons": [R9] if blk else [], "blocked_by": ["R-PX-9"] if blk else [],
                   "warnings": [], "asset_class": "crypto", "signal": 1.0, "gate_strategy": c.sleeve, "rules_hash": "test"}
    return g, {}


def _digest(root: Path) -> dict[str, str]:
    """sha256 per file under root (journal excluded), with the root path and prepare's own wall-clock `computed_at` stamps
    (stop cap / edge posterior, written before the hook runs) masked."""
    out = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and "journal" not in f.relative_to(root).parts:
            b = f.read_bytes().replace(str(root).encode(), b"<ROOT>").replace(str(root).replace("\\", "\\\\").encode(), b"<ROOT>")
            b = re.sub(rb'"computed_at": "[^"]*"', b'"computed_at": "<T>"', b)
            out[f.relative_to(root).as_posix()] = hashlib.sha256(b).hexdigest()
    return out


def _run(root: Path, with_hook: bool) -> tuple[dict[str, str], dict]:
    p = dm.Paths(root / "sessions", root / "book", root / "KILL", root / "live_nn", root / "stop_cap.json", root / "journal")
    bars = root / "bars"
    write_bars(bars, flat_path(), T.replace(minute=0) - timedelta(hours=48), 120)
    book = dm.Book(p, dm.BOOK_RUN, bars_dir=bars, journal=False)
    out = dm.prepare(T, paths=p, symbols=[SYM], analyse_fn=fake_analyse(2), gate_fn=_blocking_gate, book=book, wall=T + timedelta(minutes=1),
                     monitor_fn=no_monitor, signals_fn=no_signals)
    if with_hook:
        before = _digest(root)
        h = _hist(root.parent / f"hist_{root.name}.jsonl", as_of="2026-11-10T07:05:00+00:00")   # ledger known before the session
        sp = BS.hook(out, out=root.parent / f"shadow_{root.name}", hist_path=h)
        assert sp is not None and sp.exists()
        assert _digest(root) == before, "the hook changed a session or book file"
    doc = {"session_id": out.name, "model_id": "claude-opus-5-5",
           "decisions": [{"candidate_id": "brk-0", "action": "take", "reason": "test take"}, {"candidate_id": "brk-1", "action": "skip", "reason": "blocked"}]}
    sub = dm.decide(out.name, doc, paths=p, wall=T + timedelta(minutes=10), book=book)
    return _digest(root), json.loads(json.dumps(sub, default=str).replace(json.dumps(str(root))[1:-1], "<ROOT>"))


@needs_atx
def test_shadow_hook_is_read_only_byte_identical_sessions_and_book(tmp_path):
    a, sub_a = _run(tmp_path / "a", with_hook=False)
    b, sub_b = _run(tmp_path / "b", with_hook=True)
    assert a == b, {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert sub_a == sub_b and sub_a["accepted"] == ["brk-0"]
    assert any(k.endswith("candidates.json") for k in a) and any("intents" in k for k in a) and any(k.endswith("positions.json") for k in a)
    # the shadow saw the blocked candidate
    sh = json.loads(next((tmp_path / "shadow_b").glob("S*.json")).read_text(encoding="utf-8"))
    assert {c["id"]: c["graded"]["outcome"] for c in sh["candidates"]} == {"brk-0": "allow", "brk-1": "penalise"}


def test_decision_session_script_survives_a_failing_hook(tmp_path, monkeypatch, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("decision_session_script", Path(__file__).resolve().parents[1] / "scripts" / "decision_session.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = tmp_path / "S1"
    s.mkdir()
    (s / "PACKET.md").write_text("packet\n", encoding="utf-8")
    monkeypatch.setattr(mod, "prepare", lambda *a, **k: s)

    def boom(_):
        raise RuntimeError("shadow broke")

    monkeypatch.setattr(BS, "hook", boom)
    assert mod.main(["prepare"]) == 0
    cap = capsys.readouterr()
    assert "packet" in cap.out and "-> " in cap.out and "shadow broke" in cap.err and "shadow" not in cap.out


def test_candidate_helper_matches_the_decision_harness():
    """The S4 string the shadow strips is the one agent.session writes (a rename there must fail here)."""
    import inspect

    from ai_trader.agent import session

    assert BS.S4 in inspect.getsource(session)
    src = inspect.getsource(dm.prepare)
    assert '"gate: " + ("; ".join(r for r in g["reasons"] if r.startswith("block")) or ", ".join(g.get("blocked_by", [])) or "block")' in src
    assert "(paper gate; engine rejects)" in src
    _ = Candidate, p_first, SIG
