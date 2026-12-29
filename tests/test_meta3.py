"""META3 (offline, synthetic): the sample rule stops at the PROC stamp, strict-survival coding, statistics, the
direction rule, the hand-code table's consistency and the commit guard's pure checks."""

from __future__ import annotations

import math

import pytest

from ai_trader.research.meta3 import analysis as A
from ai_trader.research.meta3 import codes as K
from ai_trader.research.meta3 import common as C
from ai_trader.research.meta3 import gitguard as G


def _row(hid, seg, verdict, ts, **metrics):
    return {"ts": ts, "id": hid, "segment": seg, "verdict": verdict, "metrics": metrics}


T0 = "2026-12-29T01:00:00+00:00"
T1 = "2026-12-29T11:59:59+00:00"
TLATE = "2026-12-29T12:00:00+00:00"


def test_sample_stops_at_proc_stamp():
    rows = [
        _row("H-OLD", "llm_in_sample", "supports", "2026-12-27T10:00:00+00:00"),
        _row("H-OLD", "clean_holdout", "supports", T0),  # first row before the day: not in the sample
        _row("H-A", "llm_in_sample", "supports", T0),
        _row("H-A", "clean_holdout", "supports", TLATE),  # a later row of an in-sample id is still read
        _row("H-B", "clean_holdout", "supports", T1),
        _row("H-PROC", "llm_in_sample", "supports", TLATE),  # PROC population: never in META3's sample
    ]
    assert C.sample_ids(rows) == ["H-A", "H-B"]
    assert C.segments(rows, "H-A")["clean_holdout"]["ts"] == TLATE


def test_segments_latest_row_wins():
    rows = [_row("H-A", "clean_holdout", "inconclusive", T0), _row("H-A", "clean_holdout", "supports", T1)]
    assert C.segments(rows, "H-A")["clean_holdout"]["verdict"] == "supports"


def test_wilson_and_poisson_binomial():
    p, lo, hi = C.wilson(0, 55)
    assert p == 0 and lo == 0 and abs(hi - 0.0653) < 1e-3
    assert math.isnan(C.wilson(0, 0)[0])
    pmf = C.poisson_binomial_pmf([0.1, 0.2, 0.3])
    assert abs(pmf.sum() - 1) < 1e-12
    assert abs(pmf[0] - 0.9 * 0.8 * 0.7) < 1e-12
    # equal p reduces to the binomial
    pmf2 = C.poisson_binomial_pmf([0.25] * 4)
    assert abs(pmf2[2] - 6 * 0.25 ** 2 * 0.75 ** 2) < 1e-12
    assert abs(C.p_at_most(0, [0.5, 0.5]) - 0.25) < 1e-12


@pytest.fixture
def synthetic_codes(monkeypatch):
    codes = {
        "H-T2": ("P", "measure", "trait", ""),  # two segments, both support
        "H-OV": ("P", "book", "overlay", ""),  # both segment labels support, overall metric inconclusive
        "H-SP": ("P", "measure", "mechanical", ""),  # clean-only internal split, HO supports
        "H-AU": ("P", "measure", "mechanical", ""),  # survives by rule, removed by audit
        "H-IS": ("P", "measure", "incremental", ""),  # IS-only pass
    }
    monkeypatch.setattr(K, "CODES", codes)
    monkeypatch.setattr(K, "CLEAN_SPLIT", {"H-SP"})
    monkeypatch.setattr(K, "CLEAN_FWD", set())
    monkeypatch.setattr(K, "AUDIT", {"H-AU": "premise flag fired"})
    monkeypatch.setattr(K, "EXCLUDED", {"H-NR": "not run"})
    monkeypatch.setattr(K, "OP_PRIORS", {"H-SP": (0.087, "block comment")})
    rows = [
        _row("H-T2", "llm_in_sample", "supports", T0), _row("H-T2", "clean_holdout", "supports", T0),
        _row("H-OV", "llm_in_sample", "supports", T0, verdict_overall="inconclusive"),
        _row("H-OV", "clean_holdout", "supports", T0, verdict_overall="inconclusive"),
        _row("H-SP", "clean_holdout", "supports", T0),
        _row("H-AU", "llm_in_sample", "supports", T0), _row("H-AU", "clean_holdout", "supports", T0),
        _row("H-IS", "llm_in_sample", "supports", T0), _row("H-IS", "clean_holdout", "inconclusive", T0),
        _row("H-NR", "llm_in_sample", "inconclusive", T0, tier3a=True, gate_closed=True),
        _row("D-X", "pooled", "inconclusive", T0),
    ]
    reg = {h: {"prior": 0.1, "family": "FAM"} for h in ["H-T2", "H-OV", "H-SP", "H-AU", "H-IS", "H-NR"]}
    return rows, reg


def test_classify_strict_rule(synthetic_codes):
    rows, reg = synthetic_codes
    df = A.classify(rows, reg).set_index("id")
    assert "D-X" not in df.index  # descriptive ids are never claims
    assert bool(df.loc["H-T2", "strict"]) and bool(df.loc["H-T2", "strict_audited"])
    assert not df.loc["H-OV", "strict"] and df.loc["H-OV", "segment_label_override"]
    assert df.loc["H-SP", "layout"] == "split" and bool(df.loc["H-SP", "strict"])
    assert df.loc["H-SP", "prior"] == 0.087 and df.loc["H-SP", "prior_src"] == "block comment"
    assert bool(df.loc["H-AU", "strict"]) and not df.loc["H-AU", "strict_audited"]
    assert df.loc["H-IS", "is_only_pass"] and not df.loc["H-IS", "strict"]
    assert df.loc["H-NR", "type"] == "excluded" and df.loc["H-NR", "strict"] is None
    rep = A.replication(df.reset_index())
    assert rep["is_pass"] == 4 and rep["ho_supports_given_is"] == 3 and rep["is_only_pass_ids"] == ["H-IS"]
    tab = {r["group"]: r for r in A.survival_by_type(df.reset_index())}
    allr = tab["all tested"]
    assert allr["n"] == 5 and allr["strict"] == 3 and allr["strict_audited"] == 2
    assert abs(allr["sum_prior"] - (0.1 * 4 + 0.087)) < 1e-12
    assert abs(allr["ratio_audited"] - allr["sum_prior"] / 2) < 1e-12


def test_classify_refuses_uncoded(synthetic_codes, monkeypatch):
    rows, reg = synthetic_codes
    rows = rows + [_row("H-NEW", "llm_in_sample", "supports", T0)]
    with pytest.raises(ValueError):
        A.classify(rows, reg)


def test_direction_rule():
    assert A.direction_rule(55, 0, 9, 0) == "EXHAUSTED"
    assert A.direction_rule(55, 0, 2, 0) == "LOW-YIELD"  # too few clusters for EXHAUSTED
    assert A.direction_rule(86, 6, 12, 0) == "LOW-YIELD"  # upper 14.4 %
    assert A.direction_rule(7, 0, 2, 0) == "OPEN"
    assert A.direction_rule(8, 0, 2, 0) == "LOW-YIELD"


def test_reliability_rate_bins():
    assert A.reliability_rate(0.04) == 0.021 and A.reliability_rate(0.087) == 0.018
    assert A.reliability_rate(0.15) == 0.107 and A.reliability_rate(0.25) == 0.091 and A.reliability_rate(0.5) == 0.111


def test_code_table_consistency():
    assert set(K.AUDIT) <= set(K.CODES)
    assert (K.CLEAN_SPLIT | K.CLEAN_FWD) <= set(K.CODES)
    assert not set(K.EXCLUDED) & set(K.CODES)
    assert not set(K.FORWARD) & set(K.CODES)
    types = {v[1] for v in K.CODES.values()}
    assert types <= {"measure", "monetise", "book"}
    assert all(0 < p <= 0.30 for p, _ in K.OP_PRIORS.values())


def test_registry_keys_regex():
    text = "hypotheses:\n  H-A-1:\n    title: x\n  # H-COMMENT:\n  D-B-0:\n    prior: 0.5\n    H-NESTED:\n"
    assert C.registry_keys(text) == ["H-A-1", "D-B-0"]


def test_gitguard_pure_checks():
    assert G.append_only_ok(b"a\nb\n", b"a\nb\nc\n")
    assert G.append_only_ok(b"a\n", b"a\n")
    assert not G.append_only_ok(b"a\nb\n", b"b\na\nc\n")  # reordered
    assert not G.append_only_ok(b"a\nb\n", b"a\n")  # truncated
    assert not G.append_only_ok(b"a\r\nb\r\n", b"a\nb\nc\n")  # CRLF rewrite of the shared file
    assert G.outside_allowed(["src/m/x.py", "research/PIPELINE.md", "tests/t.py"], ["src/m/", "tests/t.py"]) == \
        ["research/PIPELINE.md"]
