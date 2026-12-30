"""Offline tests for BOOKFWD (no producer files, no lake)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research.bookfwd import common as C
from ai_trader.research.bookfwd import later as L


def test_first_seen_reader_and_window(tmp_path):
    p = tmp_path / "m.jsonl"
    rows = [{"day": "2027-01-03", "v1cp_raw": 1.0}, {"day": "2027-01-04", "v1cp_raw": 2.0}, {"day": "2027-01-04", "v1cp_raw": 3.0}, {"day": "2027-06-27", "v1cp_raw": 4.0}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    r = C.load_rows(p)
    assert [x["day"] for x in r] == ["2027-01-03", "2027-01-04", "2027-06-27"] and r[1]["v1cp_raw"] == 2.0
    assert [x["day"] for x in C.window_rows(r)] == ["2027-01-04"]
    assert C.load_rows(tmp_path / "missing.jsonl") == []


def test_cbb_index_wraps_and_has_length():
    k = C.cbb_index(174, 10, np.random.default_rng(1))
    assert len(k) == 174 and k.min() >= 0 and k.max() < 174


def test_vol_test_rules():
    rng = np.random.default_rng(2)
    on = C.vol_test(rng.normal(0, 0.10 / math.sqrt(365), 500), reps=300)
    assert 0.9 < on["ratio"] < 1.1 and on["verdict"] == "supports"
    low = C.vol_test(rng.normal(0, 0.05 / math.sqrt(365), 174), reps=300)
    assert low["verdict"] == "contradicts"
    assert C.vol_test(np.zeros(5))["verdict"] == "inconclusive"


def test_corr_test_rules():
    rng = np.random.default_rng(3)
    a = rng.normal(size=174)
    assert C.corr_test(a, rng.normal(size=174), reps=300)["verdict"] == "supports"
    assert C.corr_test(a, 0.8 * a + 0.6 * rng.normal(size=174), reps=300)["verdict"] == "contradicts"


def test_series_and_reads_on_synthetic_rows():
    rng = np.random.default_rng(4)
    rows = []
    for i in range(174):
        cc, cf = rng.normal(0, 0.003), rng.normal(0, 0.003)
        rows.append({"day": f"d{i:03d}", "v1cp_raw": cc + cf, "M": 1.0, "contrib": {"CRYPTO": cc, "FUT": cf}, "e": {"CRYPTO": 0.5, "FUT": 0.5}, "flags": [], "missing": []})
    S = L.series(rows)
    assert S["sum_gap"].max() < 1e-15 and np.allclose(S["LcC"], S["cC"] / 0.5)
    v = L.read_vol(S)
    assert "block_5" in v["arms"] and v["test"]["n"] == 174
    c = L.read_corr(S)
    assert c["verdict"] == "supports" and c["arms"]["worst_10pct_days"]["n"] == 17


def test_gate_refuses_before_read_date():
    with pytest.raises(SystemExit):
        L._gate(datetime(2027, 6, 30, 23, 59, tzinfo=UTC), allow_changed=True)


def test_guard(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
