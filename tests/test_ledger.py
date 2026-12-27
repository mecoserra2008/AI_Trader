"""LEDGER: the forward-read and trial ledgers validated against the REAL registry, results file and desk_start.sh (so drift
fails here), plus offline unit checks of the helpers on a tiny synthetic repo."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ai_trader.research import ledger as L


# ------------------------------------------------------------------------------------------------- real files (drift)
def test_ledger_validates_against_the_real_repo():
    problems = L.validate()
    assert problems == [], "\n".join(problems)


def test_every_desk_start_loop_named_by_a_read_exists():
    loops = L.desk_loops()
    used = {r["loop"] for r in L.forward_reads() if r.get("loop")}
    assert used <= loops
    assert {"bookv1_fwd", "bookx_fwd", "trendsr_fwd", "svix_fwd", "carryx_fwd"} <= used


def test_desk_start_ranges_expand():
    ids = L.desk_ids()
    for k in ("H-IN1F-01", "H-IN1F-02", "H-IN1F-03", "H-XT-1", "H-XT-8", "H-TSX-7", "H-TSX-8", "H-CARRY-1", "H-CARRY-2",
              "H-BOOKX-F1", "H-BOOKX-F2", "H-XG-17", "H-XG-19", "H-PAIRS-6", "H-PAIRS-9"):
        assert k in ids, k


def test_key_reads_are_in_the_ledger_with_registered_dates():
    reads = {r["id"]: r for r in L.forward_reads()}
    assert reads["H-BOOKV1-Fc"]["read_date"] == "2027-06-26"
    assert reads["H-BOOKV1-FcP"]["start"] == "2026-12-28"
    assert reads["H-BOOKX-F2"]["read_date"] == "2027-06-22"
    assert reads["H-P2RR-1"]["read_date"] == "2027-12-31" and reads["H-P2RR-1"]["post_hoc"] == "yes"
    assert reads["H-BOOKV1-Fc"]["p_success_null"] == pytest.approx(0.12)
    assert reads["H-BOOKV1-Fc"]["post_hoc"] == "yes"


def test_detector_flags_forward_ids_and_ignores_walk_forward():
    reg = L.load_registry()
    hits = L.detect_forward_candidates(reg)
    assert "H-BOOKV1-Fc" in hits and "H-GEOM-7" in hits and "H-SVIX-F1" in hits
    assert "H-W1" not in hits
    fake = {"H-X1": {"title": "walk-forward selection over the grid", "statement": "forward returns", "test": "", "success": "", "prior": 0.1,
                     "family": "x", "status": "proposed"}}
    assert L.detect_forward_candidates(fake) == {}


def test_family_regexes_are_disjoint_and_cover_the_forward_reads():
    fams = L.families()
    for r in L.forward_reads():
        assert r["ledger_family"] in set(fams) | {"OTHER"}
    reg = L.load_registry()
    for lab in {str(v["family"]) for v in reg.values()}:
        assert sum(bool(f.regex.fullmatch(lab)) for f in fams.values()) <= 1, lab


def test_n_trials_options_chain_and_program_sum():
    b = L.n_trials_breakdown("OPTIONS", "2026-12-27")
    comps = dict(b["components"])
    # the options lineage 39 -> 1,203 is reproduced by its components (VOLS is the ledger's addition)
    chain = sum(v for k, v in comps.items() if k != "VOLS (AUDIT2)")
    assert chain == 1203
    p = L.n_trials_breakdown("PROGRAM", "2026-12-27")
    assert p["n"] == sum(p["families"].values()) + p["other_ids"]
    assert L.n_trials("PROGRAM", "2026-12-27") >= L.n_trials("TREND", "2026-12-27") > 876


def test_n_trials_trend_has_no_xta_double_count():
    comps = dict(L.n_trials_breakdown("TREND", "2026-12-22")["components"])
    assert comps["XTA"] == 20 and comps["WS16"] == 111 and comps["TRX"] == 78 and comps["TRENDSR"] == 26
    assert comps["WS16"] + comps["TRX"] + comps["XTA"] == 209  # XTA's cumulative N, counted once


def test_n_trials_is_monotone_in_as_of():
    for f in ("TREND", "OPTIONS", "EXTERNAL", "PROGRAM"):
        assert L.n_trials(f, "2026-11-30") <= L.n_trials(f, "2026-12-20") <= L.n_trials(f, "2026-12-27")


def test_unknown_family_raises():
    with pytest.raises(KeyError):
        L.n_trials("NOPE", "2026-12-27")


def test_read_calendar_2027_sorted_and_in_year():
    cal = L.read_calendar(2027)
    dates = [str(r["read_date"]) for r in cal]
    assert dates == sorted(dates) and all(d.startswith("2027") for d in dates)
    assert {"H-BOOKV1-Fc", "H-BOOKX-F1", "H-TRENDSR-F1", "H-P2RR-1"} <= {r["id"] for r in cal}


# --------------------------------------------------------------------------------------------------- helper unit tests
def test_false_success_budget_closed_form():
    b = L.false_success_budget([{"p_success_null": 0.1}, {"p_success_null": 0.2}, {"p_success_null": None}])
    assert b["n_reads"] == 2
    assert b["expected"] == pytest.approx(0.3)
    assert b["p_any_lower"] == pytest.approx(0.2) and b["p_any_upper"] == pytest.approx(0.3)
    assert b["p_any_independent"] == pytest.approx(1 - 0.9 * 0.8)


def _mini_repo(tmp: Path, ledger_reads: list[dict], not_forward: list[dict] | None = None) -> Path:
    (tmp / "research" / "ledger").mkdir(parents=True)
    (tmp / "scripts" / "ops").mkdir(parents=True)
    (tmp / "research" / "hypotheses.yaml").write_text(
        "hypotheses:\n\n"
        "  # ------------------------------------------------------------------\n"
        "  # Block MINI: read once on or after 2027-01-31.\n"
        "  # ------------------------------------------------------------------\n"
        "  H-A-F1:\n    title: \"Forward read of A\"\n    statement: \"s\"\n    test: \"t\"\n    success: \"p < 0.05\"\n"
        "    prior: 0.1\n    family: A_F\n    status: proposed\n"
        "  H-B-1:\n    title: \"historical B\"\n    statement: \"s\"\n    test: \"t\"\n    success: \"x\"\n    prior: 0.1\n"
        "    family: B\n    status: proposed\n", encoding="utf-8")
    (tmp / "research" / "hypotheses_results.jsonl").write_text(
        json.dumps({"ts": "2026-12-01T00:00:00+00:00", "id": "H-B-1", "segment": "clean_holdout", "verdict": "inconclusive", "metrics": {}}) + "\n",
        encoding="utf-8")
    (tmp / "scripts" / "ops" / "desk_start.sh").write_text("start a_fwd 'loop'  # H-A-F1\n", encoding="utf-8")
    (tmp / "research" / "ledger" / "trials.yaml").write_text(
        "families:\n  AFAM:\n    regex: '(A_F)'\n    components: []\n  BFAM:\n    regex: '(B)'\n"
        "    components:\n      - {program: B grid, k: 10, date: '2026-11-01', covers: 'B'}\n", encoding="utf-8")
    import yaml
    (tmp / "research" / "ledger" / "forward_reads.yaml").write_text(
        yaml.safe_dump({"reads": ledger_reads, "not_forward": not_forward or []}), encoding="utf-8")
    return tmp


def _read(**kw):
    r = {"id": "H-A-F1", "ledger_family": "AFAM", "registry_family": "A_F", "kind": "strategy", "registered": {"commit": "abc1234"},
         "start": "2026-12-01", "read_date": "2027-01-31", "read_basis": "stated", "feed": "loop", "loop": "a_fwd",
         "post_hoc": "no", "status": "running", "p_success_null": 0.05}
    r.update(kw)
    return r


def test_validator_on_a_mini_repo(tmp_path):
    root = _mini_repo(tmp_path, [_read()])
    assert L.validate(root) == []
    assert L.n_trials("BFAM", "2026-12-27", root) == 10          # the grid covers H-B-1
    assert L.n_trials("BFAM", "2026-10-01", root) == 0
    assert L.n_trials("PROGRAM", "2026-12-27", root) == 10


@pytest.mark.parametrize("bad, needle", [
    ({"read_date": "2027-02-28"}, "not found in its registry entry"),
    ({"loop": "missing_loop"}, "is not started by scripts/ops/desk_start.sh"),
    ({"status": "running_fast"}, "bad status"),
    ({"ledger_family": "BFAM"}, "ledger_family"),
    ({"status": "read"}, "no row in the results file"),
])
def test_validator_catches_drift(tmp_path, bad, needle):
    root = _mini_repo(tmp_path, [_read(**bad)])
    assert any(needle in p for p in L.validate(root)), L.validate(root)


def test_validator_catches_a_missing_forward_read(tmp_path):
    root = _mini_repo(tmp_path, [])
    probs = L.validate(root)
    assert any("H-A-F1 looks like a forward read" in p for p in probs)
    assert any("H-A-F1 is named in desk_start.sh" in p for p in probs)
