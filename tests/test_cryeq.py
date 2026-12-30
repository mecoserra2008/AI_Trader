"""CRYEQ offline tests (no lake, no data files)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ai_trader.research.cryeq import cap as CP
from ai_trader.research.cryeq import common as C
from ai_trader.research.cryeq import data as D
from ai_trader.research.cryeq import stats as S


def _ms(y, m, d, h=0):
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def test_window_of_et_clock():
    # 2026-12-04 is a Friday; ET = UTC - 5 in December
    assert C.window_of(_ms(2026, 12, 5, 1)) == "weekend"      # Fri 20:00 ET
    assert C.window_of(_ms(2026, 12, 5, 0)) == "other"        # Fri 19:00 ET
    assert C.window_of(_ms(2026, 12, 6, 22)) == "weekend"     # Sun 17:00 ET
    assert C.window_of(_ms(2026, 12, 6, 23)) == "other"       # Sun 18:00 ET
    assert C.window_of(_ms(2026, 12, 7, 1)) == "off"          # Sun 20:00 ET (the Monday overnight session)
    assert C.window_of(_ms(2026, 12, 8, 8)) == "off"          # Tue 03:00 ET
    assert C.window_of(_ms(2026, 12, 8, 9)) == "other"        # Tue 04:00 ET
    assert C.window_of(_ms(2026, 12, 4, 8)) == "off"          # Fri 03:00 ET (Thursday night)
    # July (EDT, UTC - 4): Fri 2026-07-10 20:00 ET = Sat 00:00 UTC
    assert C.window_of(_ms(2026, 7, 11, 0)) == "weekend"
    assert C.window_of(_ms(2026, 7, 10, 23)) == "other"


def test_week_key_groups_weekend_with_following_nights():
    k = C.week_key(_ms(2026, 12, 5, 1))                       # Fri 20:00 ET
    assert C.week_key(_ms(2026, 12, 6, 12)) == k              # Sunday
    assert C.week_key(_ms(2026, 12, 8, 3)) == k               # Monday night
    assert C.week_key(_ms(2026, 12, 12, 0)) == k              # Fri 19:00 ET next week (before 20:00)
    assert C.week_key(_ms(2026, 12, 12, 1)) != k              # Fri 20:00 ET next week starts a new block


def test_episodes_and_eras():
    ep = C.episodes(["2020-03-09", "2020-03-12", "2020-03-16", "2020-05-01"])
    assert list(ep) == [0, 0, 1, 2]
    assert C.era_of("2018-01-01") == "E1" and C.era_of("2022-12-31") == "E2" and C.era_of("2025-06-30") == "E3"
    assert C.era_of("2025-07-01") == "GAP" and C.era_of("2026-07-01") == "HO" and C.era_of("2017-12-31") is None


def test_crypto_frame_returns_and_stress():
    ds = [f"2020-01-{d:02d}" for d in range(1, 32)] + [f"2020-02-{d:02d}" for d in range(1, 30)] + [f"2020-03-{d:02d}" for d in range(1, 10)]
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, len(ds))
    r[-1] = -0.2
    close = 100 * np.exp(np.cumsum(r))
    f = D.crypto_frame(ds, close, 1.5)
    assert np.isnan(f["r_b"][0])
    assert abs(f["r_b"][5] - r[5]) < 1e-9
    assert bool(f["stress"][-1]) and np.isfinite(f["sd_b"][-1])
    # a missing day breaks the return
    ds2 = ds[:10] + ds[11:]
    f2 = D.crypto_frame(ds2, np.delete(close, 10), 1.5)
    assert np.isnan(f2["r_b"][10])


def test_d_stat_boot_and_rule():
    dn = np.array([1, 1, 1, 0, 0, 0, 1, 0], bool)
    up = np.array([0, 0, 0, 1, 0, 0, 0, 0], bool)
    assert abs(S.d_stat(dn, up) - 3 / 8) < 1e-12
    ep = np.array([0, 0, 1, 2, 3, 3, 4, 5])
    bt = S.boot_d(dn, up, ep, 500, 1)
    assert np.all((bt >= -1) & (bt <= 1)) and abs(np.mean(bt) - 3 / 8) < 0.06
    assert S.stress_rule(0.3, 0.05, 0.5, 0.1) == (True, False)
    assert S.stress_rule(0.3, 0.05, 0.5, 0.35) == (False, False)
    assert S.stress_rule(-0.3, -0.6, -0.05, 0.1) == (False, True)


def test_shift_null_never_uses_stress_days():
    n = 200
    f = np.zeros(n, bool)
    f[[20, 21, 90, 150]] = True
    dn = np.zeros(n, bool)
    up = np.zeros(n, bool)
    dn[f] = True                                              # only stress days are "down": the null must never see them
    nul = S.shift_null(f, dn, up, min_shift=30, min_n=1)
    assert len(nul) > 0 and np.all(nul == 0)


def test_beta_moments_match_ols():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 500)
    y = 0.4 * x + rng.normal(0, 1, 500)
    cl = np.repeat(np.arange(50), 10)
    M = S.cluster_moments(x, y, cl, np.arange(50))
    assert abs(S.beta_from_moments(M.sum(0)) - S.ols_beta(x, y)) < 1e-10


def test_wk_cell_detects_and_rejects():
    rng = np.random.default_rng(3)
    n = 4000
    x = rng.normal(0, 0.005, n)
    win = np.where(np.arange(n) % 2 == 0, "weekend", "off")
    wk = np.repeat(np.arange(40), n // 40)
    y_alt = np.where(win == "weekend", 0.6, 0.1) * x + rng.normal(0, 0.001, n)
    c = S.wk_cell(x, y_alt, win, wk, 1, B=500)
    assert c["pass"] and c["delta"] > 0.4
    y_neg = np.where(win == "weekend", 0.0, 0.5) * x + rng.normal(0, 0.001, n)
    c2 = S.wk_cell(x, y_neg, win, wk, 1, B=500)
    assert c2["contra"] and not c2["pass"]


def test_replay_weights():
    # three crypto btc_beta longs open, a TradFi long in stress: outside at w 0, blocked at w 1.0, blocked at 0.3 only when load is full
    en = np.array([0, 1, 2, 3], np.int64)
    ex = np.array([10, 10, 10, 10], np.int64)
    sd = np.array(["long"] * 4)
    beta = np.array([True, True, True, False])
    tfm = np.array([False, False, False, True])
    st = np.array([False, False, False, True])
    assert CP.replay_w(en, ex, sd, beta, tfm, st, 0.0).tolist() == [True, True, True, True]
    assert CP.replay_w(en, ex, sd, beta, tfm, st, 1.0).tolist() == [True, True, True, False]
    assert CP.replay_w(en, ex, sd, beta, tfm, st, 0.3).tolist() == [True, True, True, False]
    # two crypto + one TradFi at 0.3: a third crypto btc_beta entry in stress fits (2 + 0.3 + 1 > 3 -> blocked) at 0.3, fits at 0
    en2 = np.array([0, 1, 2, 3], np.int64)
    beta2 = np.array([True, True, False, True])
    tfm2 = np.array([False, False, True, False])
    st2 = np.array([False, False, False, True])
    assert CP.replay_w(en2, ex, sd, beta2, tfm2, st2, 0.0).tolist() == [True, True, True, True]
    assert CP.replay_w(en2, ex, sd, beta2, tfm2, st2, 0.3).tolist() == [True, True, True, False]


def test_guard_and_exclusions():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.check_read(C.ROOT / "data" / "research" / "options" / "x.parquet")
    with pytest.raises(ValueError):
        D.etf_daily("SPY")
    assert "SPYUSDT" in C.EXCLUDED and "PAXGUSDT" in C.NOT_STOCK and "XAUTUSDT" in C.NOT_STOCK
