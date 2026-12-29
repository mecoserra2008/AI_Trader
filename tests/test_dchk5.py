"""DCHK5 (descriptive consistency checks): offline unit tests of the re-implemented rules."""

from __future__ import annotations

import math

from ai_trader.research.dchk5 import cal, costs, trend
from ai_trader.research.dchk5 import common as C


def test_live_sector_map_overrides_win():
    doc = {"sectors": {"BTCUSDT": "meme", "DOGEUSDT": "meme", "X": 3}, "overrides": {"BTCUSDT": "btc", "ETHUSDT": "l1"}}
    m = C.live_sector_map(doc)
    assert m == {"BTCUSDT": "btc", "DOGEUSDT": "meme", "ETHUSDT": "l1"}


def test_live_sector_map_real_file_btc_is_btc():
    m = C.live_sector_map(C.sectors_yaml())
    assert m["BTCUSDT"] == "btc"
    assert (C.sectors_yaml().get("sectors") or {}).get("BTCUSDT") == "meme"   # the raw key GATEAUD read


def test_clusters_of_matches_engine_rule():
    assert C.clusters_of("BTCUSDT", "btc", None) == ["sector:btc", "btc_beta"]
    assert C.clusters_of("DOGEUSDT", "meme", 0.5) == ["sector:meme"]
    assert C.clusters_of("NEWUSDT", None, None) == ["btc_beta"]                 # unknown correlation counts as BTC beta
    assert C.clusters_of("X", "other", 0.9, ignore=("other",)) == ["btc_beta"]


def test_fee_classes_paper_vs_live():
    assert costs.paper_class("") == costs.live_class("") == "crypto"
    assert costs.paper_class("stock") == costs.live_class("stock") == "tradfi"
    assert costs.paper_class("innovation") == "tradfi"
    assert costs.live_class("innovation") == "crypto"


def test_p_alert_binomial():
    # n = 20, threshold 0.70: alert iff fills <= 13
    from scipy import stats

    assert math.isclose(trend.p_alert(0.71, 20, 0.70, 20), stats.binom.cdf(13, 20, 0.71))
    assert trend.p_alert(0.99, 19, 0.70, 20) == 0.0
    assert trend.p_alert(1.0, 20, 0.70, 20) == 0.0


def test_cal3_reference_rules():
    bad = cal._ref_violations({"ts": "2026-12-25T18:00:00+00:00", "name": "Baker Hughes rig count"})
    assert bad and bad[0].startswith("R1")
    ok = cal._ref_violations({"ts": "2026-12-23T15:30:00+00:00", "name": "EIA Weekly Petroleum Status Report"})
    assert ok == []
    early = cal._ref_violations({"ts": "2026-12-24T21:00:00+00:00", "name": "NYSE cash close 16:00 ET"})
    assert early and early[0].startswith("R2")


def test_nyse_closures_are_weekdays():
    assert len(cal.NYSE_CLOSED) == 21
    assert all(d.weekday() < 5 for d in cal.NYSE_CLOSED)


def test_jsonable_handles_nan_and_datetimes():
    out = C.jsonable({"a": float("nan"), "b": C.utc(2026, 12, 29), "c": (1, 2)})
    assert out == {"a": None, "b": "2026-12-29T00:00:00+00:00", "c": [1, 2]}
