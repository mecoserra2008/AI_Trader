"""FOMCX offline tests (synthetic data only; no file under data/ is read)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from ai_trader.research.fomcx import common as C
from ai_trader.research.fomcx import data as DA
from ai_trader.research.fomcx import stats as ST


def test_prev_same_weekday_skips_excluded_and_unusable():
    usable = {"2026-03-11", "2026-03-04", "2026-02-18", "2026-02-11", "2026-02-04"}
    out = C.prev_same_weekday("2026-03-18", lambda x: x in usable, {"2026-03-04"}, 3, 16)
    assert out == ["2026-03-11", "2026-02-18", "2026-02-11"]
    assert C.prev_same_weekday("2026-03-18", lambda x: True, set(), 2, 1) == ["2026-03-11"]


def test_o6f_matched_equals_o6f_rule():
    from ai_trader.research.o6fomc import events as OE

    every = [date(2025, 1, 29), date(2025, 3, 19), date(2025, 5, 7)]
    for D in (date(2025, 3, 19), date(2025, 2, 12), date(2025, 4, 9)):
        assert C.o6f_matched(D, every, set()) == OE.matched_days(D, every)
    D = date(2025, 2, 12)
    m = C.o6f_matched(D, every, {D + timedelta(days=7)})
    assert D + timedelta(days=7) not in m


def test_day_table_scale_uses_previous_days_only():
    days = [f"2026-03-{d:02d}" for d in (2, 3, 4, 5, 6, 9, 10)]
    hr, mi, ds, r = [], [], [], []
    for i, d in enumerate(days):
        for h in range(10, 16):
            hr.append(h)
            mi.append(0)
            ds.append(d)
            r.append(0.001 * (i + 1) if h not in (14, 15) else 0.002 * (i + 1))
    hr, mi, ds, r = np.array(hr), np.array(mi), np.array(ds, dtype=object), np.array(r)
    out = DA.day_table(hr, mi, ds, r, np.ones(len(r), bool), lambda x: True)
    assert np.isnan(out["2026-03-06"][2])                      # only 4 previous days
    sc = out["2026-03-09"][2]                                  # previous 5 days: 03-02 .. 03-06
    xs = [0.001 * (i + 1) if h not in (14, 15) else 0.002 * (i + 1) for i in range(5) for h in range(10, 16)]
    assert sc == pytest.approx(np.sqrt(np.mean(np.square(xs))))
    assert out["2026-03-09"][:2] == (0.012, 0.012)


def test_remove_mask_variants():
    f = {k: np.array(v) for k, v in {"remove": [1, 1, 0, 0], "h17": [0, 0, 0, 0], "offgrid": [0, 0, 0, 0], "defect_date": [1, 0, 0, 0],
                                         "early": [0, 0, 0, 0]}.items()}
    f = {k: v.astype(bool) for k, v in f.items()}
    assert DA.remove_mask(f, "strict").tolist() == [True, True, False, False]
    assert DA.remove_mask(f, "primary").tolist() == [True, False, False, False]


def _pairs(rr: float, n_ev: int, rng, n_base: int = 8) -> list[dict]:
    out = []
    for e in range(n_ev):
        b = list(rng.chisquare(2, n_base))
        out.append({"event": f"e{e:02d}", "seg": "IS", "inst": "X", "S": float(rng.chisquare(2) * rr), "b": b,
                    "base": [f"d{e:02d}_{k}" for k in range(n_base)]})
    return out


def test_ratio_rule_and_pseudo_null():
    rng = np.random.default_rng(1)
    pp = _pairs(4.0, 60, rng)
    r = ST.ratio_rule(pp, 1.2, 1.5, 2000, 7, with_glm=False)
    assert r["events"] == 60 and r["lb95"] < r["rr"] < r["ub95"]
    assert 2.5 < r["rr"] < 6.0
    d1 = ST.pseudo_ratio(pp, 1.0, 4000, 3)
    assert 0.9 < float(np.mean(d1)) < 1.15
    d3 = ST.pseudo_ratio(pp, 3.0, 4000, 3)
    assert np.allclose(d3, 3 * d1)                              # same seed: injection scales the numerator only
    thr = ST.thresholds(ST.pseudo_ratio(pp, 1.2, 4000, 5), ST.pseudo_ratio(pp, 1.5, 4000, 6))
    assert thr["fail_q05"] < 1.5 and thr["pass_q95"] > 1.2
    assert ST.cal_flags(thr["pass_q95"] + 1, thr, 1.5) == (True, False)
    assert ST.cal_flags(thr["fail_q05"] - 0.01, thr, 1.5) == (False, True)
    assert ST.cal_flags(None, thr, 1.5) == (False, False)


def test_mean_rule_and_lev_null_centred():
    rng = np.random.default_rng(2)
    evs = [{"wm": list(np.exp(rng.normal(0, 0.3, 6)))} for _ in range(40)]
    d = ST.pseudo_mean(evs, 0.0, 20000, 4, "lev")
    assert abs(float(np.mean(d))) < 0.01
    d_iev = ST.pseudo_mean(evs, 0.0, 20000, 4, "iev")
    assert float(np.mean(d_iev)) > float(np.mean(d))            # O6F's ratio metric is biased upward under the null
    m = ST.mean_rule([0.2, 0.3, 0.1, 0.25, 0.15, 0.22], 2000, 1)
    assert m["pass"] and not m["fail"] and m["lb95"] > 0


def test_two_part_and_eras():
    assert ST.two_part(True, False, True, False) == ("supports", "supports")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive")
    assert ST.two_part(True, False, False, True) == ("supports", "contradicts")
    assert ST.eras_is({"E1": {"pass": True, "fail": False}, "E2": {"pass": False, "fail": True}}) == (False, True)


def test_guards_refuse_forbidden_paths():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.check_read(C.ROOT / "data" / "research" / "options" / "btc_2024.parquet")
    with pytest.raises(PermissionError):
        C.check_read(C.ROOT / "data" / "research" / "deribit_ticks" / "x.parquet")
    with pytest.raises(PermissionError):
        C.check_read(C.ROOT / "data" / "research" / "cotx" / "raw" / "SPY.parquet")
    assert C.check_read(Path(C.ROOT / "data" / "research" / "o6fomc" / "days_BTC.parquet")).name == "days_BTC.parquet"


def test_later_read_refuses_before_read_date():
    from ai_trader.research.fomcx import later as LA

    with pytest.raises(SystemExit):
        LA.read(as_of="2027-07-05")


def test_eras():
    assert C.era_etf("2017-06-14") == "E1" and C.era_etf("2025-06-18") == "E2" and C.era_etf("2025-07-30") == "GAP"
    assert C.era_etf("2026-07-29") == "HO" and C.era_etf("2016-12-14") is None
    assert C.seg_es("2026-06-17") == "IS" and C.seg_es("2026-12-09") == "HO"
    assert C.era_iev(date(2023, 9, 13)) == "E1" and C.era_iev(date(2021, 3, 10)) == "A2020" and C.era_iev(date(2026, 8, 12)) == "HO"
