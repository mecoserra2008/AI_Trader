"""CRYUP + DCHK18 offline tests (no lake, no data files)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ai_trader.research.cryup import common as C
from ai_trader.research.cryup import data as D
from ai_trader.research.cryup import later as LT
from ai_trader.research.cryup import run as RN
from ai_trader.research.cryup import stats as S


def test_with_flags_up_and_down():
    p = pl.DataFrame({"r_b": [0.05, -0.05, 0.01, 0.031], "sd_b": [0.02, 0.02, 0.02, 0.02]})
    f = D.with_flags(p, 1.5)
    assert f["ustress"].to_list() == [True, False, False, True]
    assert f["dstress"].to_list() == [False, True, False, False]


def test_d_up_sign_and_value():
    up = np.array([1, 1, 0, 0, 1], bool)
    dn = np.array([0, 0, 1, 0, 0], bool)
    assert abs(S.d_stat(up, dn) - 0.4) < 1e-12


def test_shift_null_excludes_flagged_days():
    n = 200
    f = np.zeros(n, bool)
    f[::20] = True
    excl = np.zeros(n, bool)
    excl[5::20] = True
    up = np.zeros(n, bool)
    dn = excl.copy()                       # every excluded day is a down day
    nul_x = S.shift_null(f, up, dn, excl)
    nul_p = S.shift_null(f, up, dn, None)
    assert len(nul_x) and np.all(nul_x == 0)            # excluded days never enter the ordinary-day null
    assert nul_p.min() < 0                                # the parent-style null picks them up at offset 5 mod 20
    assert all(not (g & excl).any() and not (g & f).any() for g in S.shift_sets(f, excl))


def test_up_rule():
    assert S.up_rule(0.3, 0.1, 0.5, 0.2) == (True, False)
    assert S.up_rule(0.15, 0.1, 0.5, 0.2) == (False, False)      # below the shift-null threshold
    assert S.up_rule(0.3, -0.01, 0.5, 0.2) == (False, False)     # lb90 not above 0
    assert S.up_rule(-0.3, -0.5, -0.1, 0.2) == (False, True)


def test_up_cell_strong_coupling_passes():
    rng = np.random.default_rng(1)
    n = 700
    days = [f"{2018 + i // 360}-{(i // 30) % 12 + 1:02d}-{i % 28 + 1:02d}" for i in range(n)]
    days = sorted(set(days))
    n = len(days)
    f = np.zeros(n, bool)
    f[rng.choice(n, 45, replace=False)] = True
    excl = np.zeros(n, bool)
    up = rng.random(n) < 0.16
    dn = rng.random(n) < 0.16
    up[f] = rng.random(int(f.sum())) < 0.7
    dn[f] = False
    c = S.up_cell(days, f, excl, up, dn, 7, B=500)
    assert c["pass"] and c["D_up"] > 0.5 and c["lb90"] > 0 and c["n_stress"] == 45


def test_verdicts_of():
    ok = {"pass": True, "contra": False}
    no = {"pass": False, "contra": False}
    bad = {"pass": False, "contra": True}
    assert RN.verdicts_of({"E1": ok, "E2": ok, "E3": ok, "HO": ok}) == ("supports", "supports")
    assert RN.verdicts_of({"E1": ok, "E2": no, "E3": ok, "HO": ok}) == ("inconclusive", "inconclusive")
    assert RN.verdicts_of({"E1": ok, "E2": bad, "E3": ok, "HO": bad}) == ("contradicts", "contradicts")


def test_guard_and_later_read_date():
    with pytest.raises(PermissionError):
        C.guard(Path(C.ROOT) / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(Path(C.ROOT) / "research" / "x.json")
    with pytest.raises(SystemExit):
        LT.read_up_l(now_ms=1_800_000_000_000)          # 2027-01-15, before 2028-01-10


def test_eras_match_parent():
    assert C.era_of("2018-01-02") == "E1" and C.era_of("2025-06-30") == "E3" and C.era_of("2026-07-01") == "HO"
    assert C.IS_ERAS == ("E1", "E2", "E3")


# ---------------------------------------------------------------------------------------------------- DCHK18 helpers
def test_knownts_strip_neg_and_classes():
    from ai_trader.research.cryup import dchk_knownts as K

    t = K.strip_neg("Nothing downloaded; no lake write; no config touched. Reads the lake's Bybit LAST 1h bars.")
    assert "lake write" not in t and "Bybit LAST 1h" in t
    assert K.strip_neg("no lake, config, crate or engine touched").strip() == ""
    assert K.bar_classes("lake 4h bars with mark price") == ["bars:bybit_last_1h", "bars:bybit_last_4h", "bars:bybit_mark_1h"]


def test_kill5_rules_and_marks():
    from ai_trader.research.cryup import dchk_kill5 as K

    cal = {"k": -0.01, "h": 3.0, "c": 2.0, "b": 1.3, "m0": 0.01}
    r = K.rules(np.array([-1.0, -1.0, -1.0, -1.0]), cal)
    assert r["cusum_killed_day"] == 4 and r["sprt_killed_day"] == 3 and r["gs"] == "no look before day 365"
    ok = K.rules(np.array([0.5, 0.5]), cal)
    assert ok["cusum"] == 0.0 and ok["sprt_killed_day"] is None
    day = K.DAY
    trades = [{"entry_ms": 10, "exit_ms": 2 * day + 5, "R": -1.0}, {"entry_ms": day + 10, "exit_ms": None, "R": None}]
    ends, M = K.marked_series(trades, lambda tr, t: 0.5, 0, 3 * day)
    assert list(ends) == [day, 2 * day, 3 * day]
    assert list(M) == [0.5, 1.0, -0.5]                  # open mark, then two marks, then the close plus one mark


def test_sect_corr():
    from ai_trader.research.cryup import dchk_sect as K

    x = np.arange(400, dtype=float)
    assert abs(K._corr(x, 2 * x + 1, 300) - 1.0) < 1e-12
    assert K._corr(x[:100], x[:100], 300) is None
