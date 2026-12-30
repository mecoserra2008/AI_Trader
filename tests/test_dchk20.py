"""DCHK20 offline tests (no lake, journal or option file read)."""

from datetime import date

import pytest

from ai_trader.research.dchk20 import common as C
from ai_trader.research.dchk20 import harsplit, optfit, record, tstop


def test_ids_and_guard(tmp_path):
    assert C.IDS == ("D-OPTFIT-SRC", "D-TSTOP-CENSUS", "D-HARSPLIT-CENSUS")
    assert C.FAMILY == "DESKAUD"
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_fit_source_labels():
    assert optfit._src(date(2026, 11, 13)) == "optw2_panel<-options_history"
    assert optfit._src(date(2026, 11, 14)) == "optw2_panel<-opx_raw"
    assert optfit._src(date(2026, 12, 4)) == "optw2_panel<-opx_raw"
    assert optfit._src(date(2026, 12, 5)) == "svix_ext<-deribit_ticks"


def test_harsplit_branches():
    assert harsplit.branch(None) == "no lake 1h bars"
    assert harsplit.branch(400) == "HAR (>=365 d)"
    assert harsplit.branch(365) == "HAR (>=365 d)"
    assert harsplit.branch(364) == "house (180-364 d)"
    assert harsplit.branch(100) == "house (short fit 60-179 d)"
    assert harsplit.branch(10) == "house (<60 d)"


def test_tstop_kind():
    assert tstop._kind({"context": {}}, "desk-xrp-tsm-mirror-20261227T1352") == "trend"
    assert tstop._kind({"context": {"reason": "zoo trend"}}, "desk-avax-zoo-s1") == "trend"
    assert tstop._kind({"context": {}}, "desk-fil-rb2-s1-20261124T2125") == "other"


def test_record_helpers():
    d = {"ho_events": {"X": [{"event": "2026-12-04", "lev": 1.0, "sources": {"2026-12-04": "optw2_panel<-opx_raw", "2026-11-13": "optw2_panel<-options_history"}},
                             {"event": "2026-10-02", "lev": 0.1, "sources": {"2026-10-02": "optw2_panel<-options_history"}}]},
         "raw_h07": {"a": {"opx": {"h07_prints": 5, "h07_prints_e1": 2}, "ticks": {"h07_prints": 5, "h07_prints_e1": 2}},
                     "b": {"opx": None, "ticks": {"h07_prints": 1}}}}
    nh = record.ho_nonhist(d)
    assert len(nh) == 1 and nh[0]["event"] == "2026-12-04" and nh[0]["n_days"] == 2
    assert record.raw_identical(d) == (1, 1)
