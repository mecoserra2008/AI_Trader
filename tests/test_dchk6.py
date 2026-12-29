"""DCHK6: the ledger detector's later-read phrases (D-FRH-1 fix), the registration block's detector hygiene, and the
independent robust_bc used by D-MR-8. Offline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from ai_trader.research import ledger as L

ROOT = Path(__file__).resolve().parents[1]


def _h(title: str, **kw) -> dict:
    return {"title": title, "statement": kw.get("statement", "s"), "test": kw.get("test", "t"), "success": "x", "prior": 0.1,
            "family": "x", "status": "proposed"}


def test_detector_flags_later_read_titles_and_read_once_text():
    reg = {"H-Q-L": _h("Later read of H-Q with frozen code on 2027 origins"),
           "H-R-L": _h("Second look at R", test="Frozen rule; read once, on or after 2027-03-08."),
           "H-S-L": _h("later-read check of S")}
    hits = L.detect_forward_candidates(reg)
    assert hits == {"H-Q-L": ["title"], "H-R-L": ["text"], "H-S-L": ["title"]}


def test_detector_ignores_later_dated_and_historical_wording():
    reg = {"H-X1": _h("Every registered IP-1 later-dated read is in the ledger", test="registry ids titled as later-dated reads"),
           "H-X2": _h("walk-forward selection", statement="forward returns", test="read once at the end of the sample")}
    assert L.detect_forward_candidates(reg) == {}


def test_validator_flags_a_missing_later_read(tmp_path):
    (tmp_path / "research" / "ledger").mkdir(parents=True)
    (tmp_path / "scripts" / "ops").mkdir(parents=True)
    (tmp_path / "research" / "hypotheses.yaml").write_text(
        "hypotheses:\n  H-Q-L:\n    title: \"Later read of H-Q on 2027 origins\"\n    statement: \"s\"\n    test: \"t\"\n"
        "    success: \"x\"\n    prior: 0.1\n    family: Q\n    status: proposed\n", encoding="utf-8")
    (tmp_path / "research" / "hypotheses_results.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "scripts" / "ops" / "desk_start.sh").write_text("# nothing\n", encoding="utf-8")
    (tmp_path / "research" / "ledger" / "trials.yaml").write_text("families:\n  QFAM:\n    regex: '(Q)'\n    components: []\n", encoding="utf-8")
    (tmp_path / "research" / "ledger" / "forward_reads.yaml").write_text(yaml.safe_dump({"reads": [], "not_forward": []}), encoding="utf-8")
    probs = L.validate(tmp_path)
    assert any("H-Q-L looks like a forward read (title)" in p for p in probs), probs
    (tmp_path / "research" / "ledger" / "forward_reads.yaml").write_text(
        yaml.safe_dump({"reads": [], "not_forward": [{"id": "H-Q-L", "reason": "test"}]}), encoding="utf-8")
    assert L.validate(tmp_path) == []


def test_dchk6_block_does_not_trip_the_detector():
    text = (ROOT / "research" / "hypotheses_pending" / "DCHK6.yaml").read_text(encoding="utf-8")
    block = yaml.safe_load("hypotheses:\n" + text)["hypotheses"]
    assert len(block) == 46
    assert {k for k in block if k.startswith("D-FRH-")} == {f"D-FRH-{i}" for i in range(1, 12)}
    assert L.detect_forward_candidates(block) == {}
    assert all(v["family"] == "DESKAUD" and v["tier3a_eligible"] is False for v in block.values())


def test_independent_robust_bc_equals_vol_models():
    from ai_trader.features.vol_models import VolModel, run
    from ai_trader.research.dchk6.mr import _rbc_spec

    rng = np.random.default_rng(7)
    r = rng.standard_t(3, 1500) * 0.01
    r[700] = 0.2                                     # one jump: the clip and the slow bias factor both act
    code = np.sqrt(run(r, np.zeros(len(r), bool), VolModel(bias_correct=True, use_weekend=False))["v_next"])
    mine = _rbc_spec(r)
    ok = np.isfinite(code) & np.isfinite(mine)
    assert ok.sum() > 1400
    assert np.max(np.abs(mine[ok] / code[ok] - 1)) < 1e-12
    assert json.dumps(float(mine[-1]))
