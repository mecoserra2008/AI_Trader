"""FUNDX unit tests: point-in-time helpers, statistics, scenario logic, optimisers and the read-only guard."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ai_trader.research import fundx_data as fd
from ai_trader.research import fundx_macro as fm
from ai_trader.research import fundx_panel as fp
from ai_trader.research import fundx_portfolio as fpo
from ai_trader.research import fundx_signals as fs


def test_never_writes_into_scanner():
    with pytest.raises(PermissionError):
        fd._assert_out(fd.SCANNER / "features" / "x.parquet")
    fd._assert_out(fd.OUT / "raw" / "x.parquet")          # repo data dir is fine


def test_asof_latest_respects_knowledge_lag_and_versions():
    df = pl.DataFrame({
        "issuer_id": ["A", "A", "A", "A"],
        "period_end": [date(2024, 3, 31), date(2024, 3, 31), date(2024, 6, 30), date(2024, 6, 30)],
        "knowledge_date": [date(2024, 5, 1), date(2024, 8, 1), date(2024, 7, 30), date(2024, 9, 30)],
        "x": [1.0, 2.0, 3.0, 4.0],
    })
    # D = 2024-07-31: lag 2 days -> cut 07-29; the Q2 row (known 07-30) is not yet usable
    s = fp.asof_latest(df, date(2024, 7, 31), ["issuer_id"])
    assert s["x"].to_list() == [1.0]
    # D = 2024-08-05: Q2 first version known; Q1 restatement known too but Q2 is the latest period
    s = fp.asof_latest(df, date(2024, 8, 5), ["issuer_id"])
    assert s["x"].to_list() == [3.0]
    v = fp.asof_versions(df, date(2024, 8, 5), ["issuer_id"]).sort("period_end")
    assert v["x"].to_list() == [2.0, 3.0]                   # latest version of each period


def test_ffill_keeps_leading_nan():
    a = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, np.nan]], dtype=np.float32)
    f = fp.ffill(a)
    assert np.isnan(f[0, 0]) and f[1, 0] == 2.0 and f[2, 0] == 2.0 and f[2, 1] == 1.0


def test_month_ends():
    days = np.array(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-29", "2024-03-01"], dtype="datetime64[D]")
    assert fp.month_ends(days) == [1, 3]


def test_sue_events_dates_at_first_filing():
    rows = []
    for k in range(12):
        pe = date(2021 + k // 4, [3, 6, 9, 12][k % 4], [31, 30, 30, 31][k % 4])
        rows.append({"issuer_id": "A", "period_kind": "Q", "period_end": pe, "knowledge_date": date(pe.year + (pe.month == 12), (pe.month % 12) + 1, 15),
                     "eps_diluted": 1.0 + 0.1 * k + (0.05 if k % 2 else 0.0)})
    rows.append(rows[-1] | {"knowledge_date": date(2025, 6, 1), "eps_diluted": 99.0})   # later restatement must be ignored
    s = fp.sue_events(pl.DataFrame(rows))
    assert s.height > 0 and s["sue"].abs().max() <= 10
    assert (s.filter(pl.col("period_end") == rows[-1]["period_end"])["knowledge_date"] < date(2025, 6, 1)).all()


def test_holm_bh_and_nw():
    p = {"a": 0.01, "b": 0.02, "c": 0.5}
    h = fs.holm(p)
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.04) and h["c"] == pytest.approx(0.5)
    b = fs.bh(p)
    assert b["a"] == pytest.approx(0.03) and b["c"] == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000) + 0.1
    m, t, n = fs.nw_t(x, 0)
    assert n == 2000 and t == pytest.approx(m / (x.std() / np.sqrt(n)), rel=1e-6)


def test_rank_gauss_and_pbo_dsr():
    z = fs.rank_gauss(np.array([3.0, np.nan, 1.0, 2.0]))
    assert np.isnan(z[1]) and z[2] < z[3] < z[0] and abs(np.nanmean(z)) < 1e-9
    rng = np.random.default_rng(1)
    mat = rng.standard_normal((6, 64)) * 0.01
    r = fs.pbo_cscv(mat, list("abcdef"), n_blocks=8)
    assert 0.0 <= r["pbo"] <= 1.0
    assert fs.deflated_sharpe(1.5, 120, 10) > fs.deflated_sharpe(1.5, 120, 1000)


def test_cpcv_purges_around_test_groups():
    months = [date(2010 + i // 12, i % 12 + 1, 1) for i in range(80)]
    for _, train, test in fs.cpcv_splits(months, n_groups=8, k=2, purge=3, embargo=1):
        assert not set(train) & set(test)
        for i in test:
            assert all(abs(i - j) > 0 for j in train)
        lo = min(test)
        assert all(not (lo - 3 <= j < lo) for j in train)


def test_transform_neighbour_fallback_for_missing_month():
    mo = np.array(["2025-09", "2025-11", "2026-10"], dtype="datetime64[M]")
    v = np.array([100.0, 102.0, 105.0])
    # Oct-2025 never published -> mean of Sep / Nov = 101
    assert fm.transform(mo, v, "yoy") == pytest.approx(100 * np.log(105 / 101))


def test_roll_z_is_point_in_time():
    s = np.r_[np.random.default_rng(2).standard_normal(150), np.nan]
    z1 = fm.roll_z(s, 120)
    s2 = s.copy()
    s2[140:] += 50                                        # changing the future must not move earlier z-scores
    z2 = fm.roll_z(s2, 120)
    assert np.allclose(z1[:140], z2[:140], equal_nan=True)
    assert np.isnan(z1[30])                               # fewer than MIN_Z observations


def test_quadrant_mapping():
    assert fm.quadrant(0.5, -0.1) == "Goldilocks"
    assert fm.quadrant(0.5, 0.1) == "Overheat"
    assert fm.quadrant(-0.5, 0.1) == "Stagflation"
    assert fm.quadrant(-0.5, -0.1) == "Slowdown"
    assert fm.quadrant(np.nan, 0.1) is None


def test_pit_prefers_real_vintages_and_never_mixes():
    pit = object.__new__(fm.PIT)
    d = np.array([f"2000-{m:02d}-01" for m in range(1, 13)] * 2, dtype="datetime64[D]")
    kd_real = np.array([f"2001-{m:02d}-15" for m in range(1, 13)] * 2, dtype="datetime64[D]")
    real = (d[:12], kd_real[:12], np.full(12, 100.0))
    est = (d[:12], d[:12] + np.timedelta64(20, "D"), np.full(12, 40.0))       # different base
    pit.s, pit.est = {"x": real}, {"x": est}
    # before the real vintages exist: estimated rows; after (>= 24 dates needed, only 12 here): still estimated
    _, v = pit.series_asof("x", date(2000, 12, 31))
    assert set(v) == {40.0}
    real24 = (np.r_[d[:12], d[:12] - np.timedelta64(366, "D")], np.r_[kd_real[:12], kd_real[:12]], np.full(24, 100.0))
    pit.s = {"x": real24}
    _, v = pit.series_asof("x", date(2002, 1, 1))
    assert set(v) == {100.0}


def test_optimisers_respect_constraints():
    rng = np.random.default_rng(3)
    n = 40
    A = rng.standard_normal((n, n)) * 0.01
    S = A @ A.T + np.eye(n) * 1e-3
    mu = rng.standard_normal(n) * 0.01
    w = fpo.long_only(mu, S)
    assert w.min() >= -1e-12 and w.max() <= fpo.CAP_LO + 1e-9 and w.sum() == pytest.approx(1.0)
    w = fpo.long_short(mu, S)
    assert np.abs(w).max() <= fpo.CAP_LS + 1e-9 and np.abs(w).sum() <= fpo.GROSS + 1e-6 and abs(w.sum()) <= fpo.NET + 1e-6
    v = fpo.inv_vol(S)
    assert v.sum() == pytest.approx(1.0) and v.max() <= fpo.CAP_LO + 1e-9


def test_refuse_spy():
    with pytest.raises(ValueError):
        fpo.refuse_spy(["AAPLUSDT", "SPYUSDT"])
    fpo.refuse_spy(["QQQUSDT"])


def test_max_dd():
    assert fpo.max_dd(np.array([0.1, -0.5, 0.2])) == pytest.approx(-np.log(0.5))


def test_scanner_path_is_outside_repo():
    assert not str(fd.OUT.resolve()).lower().startswith(str(fd.SCANNER.parent.resolve()).lower())
    assert Path(fd.ROOT / "src" / "ai_trader").is_dir()


def test_mcap_unit_error_filter_matches_xseq_rule_and_recomputes_ar_sec():
    from ai_trader.research import xseq_data as xd
    d = date(2020, 1, 31)
    p = pl.DataFrame({
        "D": [d] * 4, "security_id": ["a", "b", "c", "d"], "sector_id": ["X"] * 4,
        "mcap": [1e9, 3.6e15, 7e12, 2e9],           # b: unit error (mcap / dv21 = 3.6e8), c: above the 6e12 cap
        "dv21": [1e7, 1e7, 1e10, 1e5 * 1.0001],     # d: mcap / dv21 just under 2e4 -> kept
        "r5": [0.01, 0.5, 0.0, 0.03], "r21": [0.02, 0.9, 0.0, 0.04], "r63": [0.0, 0.0, 0.0, 0.0],
    })
    q = fs.drop_mcap_unit_errors(p)
    assert q["security_id"].to_list() == ["a", "d"]
    assert xd.MAX_MCAP_DV == 2e4 and xd.MAX_MCAP == 6e12
    # AR_sec re-demeaned within the cleaned cross-section
    assert q["ar_r21"].to_list() == pytest.approx([-0.01, 0.01])
    assert q["ar_r5"].sum() == pytest.approx(0.0)
