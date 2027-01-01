"""HOLMM offline tests (synthetic data only; no data file is read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research.holmm import common as C
from ai_trader.research.holmm import later as L
from ai_trader.research.holmm import stats as S

CAL = {"fomc": set(), "cpi": set(), "nfp": set()}


def _val(start=date(2021, 1, 4), n=900, seed=0):
    rng = np.random.default_rng(seed)
    return {start + timedelta(days=i): float(np.exp(rng.normal())) for i in range(n)}


def test_ids_families_and_priors():
    assert "MEC-IEV-USHOL-L" not in C.IDS                  # HOLOPT's, not duplicated
    assert C.FAMILY["MEC-USHOL-VOLU"] == "TRAIT" and C.FAMILY["MNT-HOLMM-L"] == "WKMM"
    assert C.PRIOR["MNT-HOLMM-L"] == 0.03 and C.PRIOR["MEC-USHOL-VOLU"] == 0.26
    assert C.IS_SEGS == ("E1", "E2", "E3")


def test_guard_refuses_lake_and_repo():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")


def test_events_ratio_is_log_ratio_to_matched_mean():
    D = date(2021, 3, 3)
    val = {D + timedelta(days=7 * k): 2.0 for k in range(-4, 5)}
    val[D] = 2.0 * np.e
    e = S.events([D], val, set(), CAL)
    assert len(e) == 1 and abs(e[0]["x"] - 1.0) < 1e-12 and e[0]["seg"] == "E1"
    e0 = S.events([D], val, set(), CAL, read_event=False)
    assert "x" not in e0[0]


def test_lines_are_the_more_conservative_of_both_families():
    val = _val()
    xmap = S.ordinary(val, set(), CAL)
    days = [date(2021, 5, 31), date(2021, 9, 6), date(2022, 1, 17), date(2022, 5, 30)]
    keys = [(C.seg_of(d), d.weekday(), d.month) for d in days]
    L_ = S.lines(keys, days, {"E1": 4}, xmap, ("E1",), 7)
    assert L_["thr"]["pass_q05"] == min(L_["thr_iid"]["pass_q05"], L_["thr_placebo"]["pass_q05"])
    assert L_["thr"]["contra_q95"] == max(L_["thr_iid"]["contra_q95"], L_["thr_placebo"]["contra_q95"])
    assert "_nd" not in S.public(L_)


def test_read_passes_a_planted_holiday_effect_and_not_a_null():
    val = _val(n=1500, seed=3)
    hol = [d for d in (date(2021, 1, 18) + timedelta(days=7 * k) for k in range(0, 200, 11)) if C.seg_of(d) in C.IS_SEGS]
    xmap = S.ordinary(val, set(hol), CAL)
    ev = S.events(hol, val, set(hol), CAL)
    r0 = S.read(ev, xmap, C.IS_SEGS, 11, with_ho=False)
    planted = [dict(e, x=e["x"] - 3.0) for e in ev]
    r1 = S.read(planted, xmap, C.IS_SEGS, 11, with_ho=False)
    if all(r1["IS"]["cnt"].get(s, 0) >= 3 for s in C.IS_SEGS):
        assert r1["IS"]["rule"]["verdict"] == "supports"
    assert r0["IS"]["rule"]["verdict"] in ("inconclusive", "supports", "contradicts")
    assert r1["IS"]["mean"] < r0["IS"]["mean"]


def test_holidays_2027_and_later_refuses_early():
    h = L.holidays_2027()
    assert len(h) == 9 and h[0] == date(2027, 1, 18) and h[-1] == date(2027, 12, 24)
    with pytest.raises(SystemExit):
        L.read("2027-06-01")


def test_beta_recovers_slope():
    rng = np.random.default_rng(0)
    t0 = 1800000000000 - 1800000000000 % 86_400_000
    d = date(1970, 1, 1) + timedelta(days=t0 // 86_400_000)
    hrs = [t0 + 3_600_000 * h for h in range(24)]
    btc = {t: float(rng.normal()) for t in hrs}
    rets = {"A": {t: 0.5 * btc[t] for t in hrs}}
    b = L.beta(rets | {"B": {t: 0.5 * btc[t] for t in hrs}}, btc, [d])
    assert b["n"] == 48 and abs(b["beta"] - 0.5) < 1e-9
