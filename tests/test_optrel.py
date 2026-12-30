"""Offline tests for OPTREL (no data files read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research.optrel import common as C
from ai_trader.research.optrel import stats as ST


def _cal(fomc=(), every=(), cpi=(), nfp=()):
    return {"fomc_all": sorted(fomc), "every": set(every) | set(fomc) | set(cpi) | set(nfp), "cpi": sorted(cpi), "nfp": sorted(nfp)}


def test_matched_same_weekday_and_exclusions():
    D = date(2024, 6, 7)                              # a Friday
    fomc = [date(2024, 6, 12)]                        # 2 days before the +1 week Friday
    other_nfp = D + timedelta(days=28)
    cal = _cal(fomc=fomc, nfp=[D, other_nfp])
    m = C.matched(D, cal)
    assert all(x.weekday() == D.weekday() for x in m)
    assert other_nfp not in m                         # a calendar event on the day is never a matched day
    assert D not in m
    assert len(m) == 6                                # +1 week is 2 days after the FOMC; +4 weeks is an NFP
    # a FOMC within 3 days of a candidate excludes it
    cal2 = _cal(fomc=[D + timedelta(days=9)], nfp=[D])
    assert D + timedelta(days=7) not in C.matched(D, cal2)


def test_matched_strict_drops_days_near_any_event():
    D = date(2024, 6, 7)
    cpi = [D + timedelta(days=12)]                    # Wednesday, 2 days before the +14 Friday
    cal = _cal(nfp=[D], cpi=cpi)
    assert D + timedelta(days=14) in C.matched(D, cal)
    assert D + timedelta(days=14) not in C.matched(D, cal, strict=True)


def test_events_lev_math_and_masking():
    D = date(2024, 6, 7)
    cal = _cal(nfp=[D])
    rows = {D: {"w1": 2.0e-3, "rv1": 1e-3}}
    for k in (-2, -1, 1, 2):
        rows[D + timedelta(days=7 * k)] = {"w1": 1.0e-3, "rv1": 1e-3}
    ev = C.events("nfp", rows, cal)["events"]
    assert len(ev) == 1
    assert ev[0]["lev"] == pytest.approx(np.log(2.0))
    assert ev[0]["iev"] == pytest.approx(1.0)
    masked = C.events("nfp", rows, cal, with_event=False)["events"][0]
    assert "w_e" not in masked and "lev" not in masked


def test_events_needs_two_matched():
    D = date(2024, 6, 7)
    cal = _cal(nfp=[D])
    rows = {D: {"w1": 2e-3, "rv1": 1e-3}, D + timedelta(days=7): {"w1": 1e-3, "rv1": 1e-3}}
    r = C.events("nfp", rows, cal)
    assert not r["events"] and r["missing"][0]["why"] == "1 matched days"


def test_seg_of_and_eras():
    assert C.seg_of(date(2020, 5, 1)) == "A2020"
    assert C.seg_of(date(2022, 12, 31)) == "E1"
    assert C.seg_of(date(2024, 6, 30)) == "E2"
    assert C.seg_of(date(2024, 7, 1)) == "E3"
    assert C.seg_of(date(2026, 7, 1)) == "HO"
    assert C.seg_of(date(2027, 1, 8)) is None


def test_guard_refuses_option_history_and_lake(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "options" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def _ev(n, seg, bump, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        wm = list(np.exp(rng.normal(-7, 0.15, 6)))
        we = float(np.exp(rng.normal(-7, 0.15)) * np.exp(bump))
        out.append({"event": date(2023, 1, 1) + timedelta(days=i), "seg": seg, "wm": wm, "w_e": we,
                    "lev": float(np.log(we) - np.mean(np.log(wm)))})
    return out


def test_calibrated_rule_passes_big_bump_and_not_null():
    big = ST.seg_rule(_ev(24, "E1", 0.5, 1), "nfp", "E1", 5, nb=500)
    assert big["pass"] and not big["fail"]
    neg = ST.seg_rule(_ev(24, "E1", -0.5, 2), "nfp", "E1", 5, nb=500)
    assert neg["fail"] and not neg["pass"]
    few = ST.seg_rule(_ev(4, "E1", 0.5, 3), "nfp", "E1", 5, nb=500)
    assert not few["pass"]                            # fewer than 5 events cannot pass


def test_verdict_logic():
    def seg(p, f, n=20, pc=0.01):
        return {"pass": p, "fail": f, "n": n, "p_cal": pc}
    R = {"E1": seg(True, False), "E2": seg(True, False), "E3": seg(True, False), "HO": seg(True, False, 6)}
    assert ST.verdict(R)["llm_in_sample"] == "supports" and ST.verdict(R)["clean_holdout"] == "supports"
    R["E2"] = seg(False, False, pc=0.2)
    v = ST.verdict(R)
    assert v["llm_in_sample"] == "inconclusive" and v["clean_holdout"] == "inconclusive" and v["decisive_p_IS"] == 0.2
    R["E3"] = seg(False, True)
    assert ST.verdict(R)["llm_in_sample"] == "contradicts"
    R["HO"] = seg(False, True, 1)
    assert ST.verdict(R)["clean_holdout"] == "inconclusive"   # fewer than 2 HO events
