"""Offline tests for block LIFE (src/ai_trader/research/life; registered ee63330). No market data needed."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.life import common as C
from ai_trader.research.life import data as D
from ai_trader.research.life import later as LT


def test_mondays_and_segments():
    m = C.mondays(C.IS0, C.IS1)
    assert len(m) == 175 and m[0] == C.IS0 and m[-1] == C.IS1
    assert all(pd.Timestamp(x, unit="ms").dayofweek == 0 for x in m)
    assert len(C.mondays(C.HO0, C.HO1)) == 13
    assert C.IS1 + C.H56 <= C.CUT and C.HO1 + C.H56 <= C.SCRAPE_END
    assert len(C.mondays(LT.ORIG0, LT.ORIG1)) == 27 and LT.ORIG1 + C.H56 <= LT.NOTICES_TO


def test_dm_sign_and_hln():
    rng = np.random.default_rng(0)
    d = rng.normal(0.5, 1.0, 200)
    r = C.dm(d, 8)
    assert r["mean_d"] > 0 and r["p_gt"] < 0.01 and r["p_lt"] > 0.99
    assert abs(r["t_hln"]) < abs(r["t"])
    assert C.dm(np.ones(3), 2)["p_gt"] is None


def test_holm_and_sidak():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.08) and h["c"] == pytest.approx(0.5)
    assert C.holm({"a": None, "b": 0.01})["a"] == 1.0
    assert C.sidak(0.001, 1000) == pytest.approx(1 - 0.999**1000)


def test_cluster_mean():
    x = np.r_[np.ones(10), -np.ones(10)] + 0.5
    g = np.repeat(np.arange(4), 5)
    r = C.cluster_mean(x, g)
    assert r["mean"] == pytest.approx(0.5) and r["G"] == 4


def test_auc_delong_logloss_reliability():
    rng = np.random.default_rng(1)
    y = rng.random(4000) < 0.05
    p_good = np.clip(0.03 + 0.2 * y + rng.normal(0, 0.05, 4000), 1e-4, 0.99)
    p_bad = np.clip(0.05 + rng.normal(0, 0.05, 4000), 1e-4, 0.99)
    dl = C.delong(y, p_good, p_bad)
    assert dl["auc1"] == pytest.approx(C.auc(y, p_good)) and dl["d"] > 0.3 and dl["p_gt"] < 1e-6
    assert C.logloss(np.array([1, 0]), np.array([1.0, 0.0])).max() < 1e-5
    rel = C.reliability(y, p_good)
    assert rel["events"] == int(y.sum()) and 5 <= len(rel["table"]) <= 10 and rel["slope"] is not None


def test_verdict_rules():
    assert C.seg_is(True, 0.01, 0.99) == "supports"
    assert C.seg_is(True, 0.01, 0.99, thresholds_ok=False) == "inconclusive"
    assert C.seg_is(False, 0.99, 0.01) == "contradicts"
    assert C.seg_ho("inconclusive", True, 0.001, 0.999) == "inconclusive"     # HO cannot support without IS
    assert C.seg_ho("supports", True, 0.01, 0.99) == "supports"
    assert C.overall("supports", "contradicts") == "contradicts"


def test_title_filter_and_migrations():
    keep = ["Delisting of GSTUSDT Perpetual Contract", "Delisting of AI16ZUSDT, AI16ZUSDC Perpetual Contract",
            "Delisting  of RNDRUSDT Perpetual Contract", "Delisting of BUSD on Bybit"]
    drop = ["Updated Delisting Time of FTTUSDT Contract", "Delisting of SWEAT USDC Perpetual Contract",
            "Delisting of ETCUSD, APTUSD & OPUSD Inverse Perpetual Contracts", "Fan Tokens (AFC, CITY, INTER, JUV & PSG) contract migration",
            "Notice of Delisting and Relisting of SPCXUSDT Pre-IPO Perpetual Contract",
            "Termination of all BITUSDT Futures Grid Bots;  Auto-Redemption for BIT Liquidity Pools Complete"]
    assert not any(D.EXCL_TITLE.search(t) for t in keep)
    assert all(D.EXCL_TITLE.search(t) for t in drop)
    assert D.is_migration("RNDRUSDT", 0) and D.is_migration("1000RNDRUSDT", 0)
    assert D.is_migration("BNXUSDT", C.ms(2023, 2, 14)) is False and D.is_migration("BNXUSDT", C.ms(2025, 2, 27)) is True
    assert D.is_migration("GSTUSDT", 0) is False


def test_funding_days_booking():
    ts = np.array([C.ms(2025, 1, 1), C.ms(2025, 1, 1) + 8 * C.H1, C.ms(2025, 1, 2)], dtype=np.int64)
    u, v = D.funding_days(ts, np.array([0.1, 0.2, 0.3]))
    # a settlement exactly at 00:00 belongs to the previous bar day (bar day = (s - 1) // DAY)
    assert list(u) == [C.ms(2024, 12, 31) // C.DAY, C.ms(2025, 1, 1) // C.DAY]
    assert v.tolist() == pytest.approx([0.1, 0.5])


def test_frozen_predict_matches_sklearn():
    from ai_trader.research.life.life1 import Model

    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    df.loc[::7, "b"] = np.nan
    df["y"] = (rng.random(500) < 1 / (1 + np.exp(-(df["a"] - 2)))).astype(int)
    m = Model(["a", "b"], 1.0).fit(df)
    spec = json.loads(json.dumps(C.jsonable(m.frozen())))
    assert np.allclose(LT.frozen_predict(spec, df), m.predict(df), atol=1e-10)


def test_later_refuses_before_date():
    with pytest.raises(SystemExit):
        LT.read(today=date(2027, 8, 1))


def test_registry_and_family():
    from ai_trader.research import hypotheses as Hy
    from ai_trader.research import ledger

    reg = Hy.registry()
    for k in ("D-LIFE-0", "H-LIFE-1", "H-LIFE-1L", "H-LIFE-5", "H-LIFE-2A", "H-LIFE-2B", "H-LIFE-8", "H-LIFE-10", "H-LIFE-9",
              "H-LIFE-6", "H-LIFE-4"):
        assert k in reg
    assert ledger.family_of("LIFE") == "FORECAST"
    assert "2027-08-02" in ledger.registry_block_text("H-LIFE-1L")
