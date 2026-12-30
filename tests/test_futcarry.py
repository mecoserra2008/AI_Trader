"""Offline tests for FUTCARRY (src/ai_trader/research/futcarry): calendar, carry metric, verdict rule, effective number, roll
offsets and the guarded writes. No data files are read."""

from datetime import date

import numpy as np
import pytest

from ai_trader.research.futcarry import common as C
from ai_trader.research.futcarry import roll as R


def test_cme_ltd_rule():
    assert C.cme_ltd(2026, 12) == date(2026, 12, 24)          # Dec 25 holiday -> Thursday
    assert C.cme_ltd(2026, 11) == date(2026, 11, 27)
    assert C.cme_ltd(2024, 3) == date(2024, 3, 28)             # Good Friday 2024-03-29 -> Thursday
    assert C.front_expiry(date(2026, 11, 27), strict=False) == date(2026, 11, 27)
    assert C.front_expiry(date(2026, 11, 27)) == date(2026, 12, 24)


def test_settle_minute_dst():
    # 15:00 CT is 21:00 UTC in winter and 20:00 UTC in summer
    assert C.settle_ms(date(2026, 1, 5), (15, 0)) % C.DAY == 21 * C.H1
    assert C.settle_ms(date(2026, 7, 6), (15, 0)) % C.DAY == 20 * C.H1


def test_interval_funding_half_open():
    ft = np.array([10, 20, 30], dtype=np.int64)
    fr = np.array([1.0, 2.0, 4.0])
    s, n = C.interval_funding(ft, fr, np.array([10, 0]), np.array([30, 20]))
    assert list(s) == [6.0, 3.0] and list(n) == [2, 2]


def test_exact_convergence_gives_zero_and_wedge_recovered():
    rng = np.random.default_rng(0)
    t = np.arange(0, 40) * C.DAY
    con = np.array([1] * 20 + [2] * 20)
    te = np.where(con == 1, 20 * C.DAY, 40 * C.DAY)
    ft = np.arange(0, 41 * C.DAY, C.DAY // 3, dtype=np.int64)
    fr = rng.normal(1e-4, 5e-5, len(ft))
    valid = np.ones(40, bool)
    fut, _ = C.interval_funding(ft, fr, t, te)
    for delta in (0.0, 0.05):
        x = fut + delta * (te - t) / C.DAY / 365
        iv = C.carry_intervals(t, x, con, valid, ft, fr)
        assert len(iv["c"]) == 38                              # the interval across the contract change is dropped
        assert abs(C.ann_rate(iv["c"], iv["e"]) - delta) < 1e-12


def test_invalid_rows_break_intervals():
    t = np.arange(5) * C.DAY
    v = np.array([True, True, False, True, True])
    iv = C.carry_intervals(t, np.zeros(5), np.ones(5), v, np.zeros(0, np.int64), np.zeros(0))
    assert list(iv["i"]) == [1, 4]


def test_cell_and_verdicts():
    rng = np.random.default_rng(1)
    n = 600
    t1 = np.arange(n) * C.DAY + 1_600_000_000_000
    e = np.ones(n)
    c_hi = 0.10 / 365 + rng.normal(0, 1e-5, n)
    c_lo = -0.10 / 365 + rng.normal(0, 1e-5, n)
    hi = C.cell(c_hi, e, t1, 1, B=500)
    lo = C.cell(c_lo, e, t1, 2, B=500)
    assert hi["pass"] and not hi["contra"] and abs(hi["mean"] - 0.10) < 1e-3
    assert lo["contra"] and not lo["pass"]
    assert C.verdicts({"E1": hi, "E2": hi, "HO": hi}) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert C.verdicts({"E1": hi, "E2": lo, "HO": hi})["llm_in_sample"] == "contradicts"
    assert C.verdicts({"E1": hi, "E2": lo, "HO": hi})["clean_holdout"] == "inconclusive"
    assert C.verdicts({"E1": lo, "E2": lo, "HO": lo})["clean_holdout"] == "contradicts"


def test_cluster_boot_is_ratio_of_sums():
    c = np.array([1.0, 1.0, 3.0])
    e = np.array([1.0, 1.0, 1.0])
    b = C.cluster_boot(c, e, np.array([0, 0, 1]), 200, 3)
    assert np.all((b >= 365 * 2 / 2 - 1e-9) & (b <= 365 * 3 + 1e-9))


def test_eig_neff_identity_and_one_factor():
    assert abs(C.eig_neff(np.eye(10))["participation_ratio"] - 10) < 1e-9
    r = np.full((10, 10), 0.999999)
    np.fill_diagonal(r, 1.0)
    assert C.eig_neff(r)["participation_ratio"] < 1.01


def test_roll_offsets():
    dates = [date(2026, 11, d) for d in (20, 23, 24, 25, 27, 30)] + [date(2026, 12, d) for d in (1, 2)]
    k = R.offsets(dates, [date(2026, 11, 27)])
    assert list(k) == [-4, -3, -2, -1, 0, 1, 2, 3]


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.check_read(C.ROOT / "data" / "research" / "options" / "x.parquet")
