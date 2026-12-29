"""LEADS1 (block LEADS1, registered 390f270): offline synthetic tests of the definitions, the verdict rules and the
later-read guards. No lake access."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.leads1 import common as L
from ai_trader.research.leads1 import cotr2x, surfpool, taker


def test_positions_hysteresis_and_same_bar_flip():
    s = np.array([np.nan, 0.1, 0.35, 0.2, 0.01, -0.05, -0.4, -0.31, 0.5])
    side, entry = cotr2x.positions(s, 0.30)
    assert side.tolist() == [0, 0, 1, 1, 1, 0, -1, -1, 1]
    assert entry.tolist() == [-1, -1, 2, 2, 2, -1, 6, 6, 8]


def test_stretch_matches_pandas_rolling():
    rng = np.random.default_rng(1)
    c = 100 + np.cumsum(rng.normal(0, 1, 400))
    b = 350
    cc = pd.Series(c)
    want = (cc.iloc[b] - cc.rolling(200).mean().iloc[b]) / cc.diff().rolling(100).std().iloc[b]
    assert cotr2x.stretch_at(c, b) == pytest.approx(want, rel=1e-12)
    assert np.isnan(cotr2x.stretch_at(c, 150))


def test_signed_skew_flips_with_side_and_needs_15():
    rng = np.random.default_rng(2)
    r = rng.lognormal(0, 0.5, 30) - 1.0          # right-skewed simple returns
    c = 100 * np.cumprod(np.r_[1.0, 1 + r * 0.05])
    up, dn = cotr2x.signed_skew(c, 0, 1), cotr2x.signed_skew(c, 0, -1)
    assert up == pytest.approx(-dn)
    c2 = c.copy()
    c2[3:10] = np.nan
    assert np.isnan(cotr2x.signed_skew(c2, 0, 1, h=20, min_n=15))


def test_seg_verdict_and_combine_std_rule():
    assert L.seg_verdict(-0.01, 0.01, 0.99, sign=-1) == "supports"
    assert L.seg_verdict(0.01, 0.99, 0.01, sign=-1) == "contradicts"
    assert L.seg_verdict(-0.01, 0.20, 0.80, sign=-1) == "inconclusive"
    assert L.seg_verdict(0.3, 0.01, 0.99) == "supports"
    assert L.combine("supports", "inconclusive") == "inconclusive"
    assert L.combine("supports", "supports") == "supports"
    assert L.combine("contradicts", "contradicts") == "contradicts"


def test_holm_and_sidak():
    h = L.holm({"a": 0.0165, "b": 0.215})
    assert h["a"] == pytest.approx(0.033)
    assert h["b"] == pytest.approx(0.215)
    assert L.sidak(0.0165, 1185) > 0.99


def test_guard_refuses_lake_and_outside():
    with pytest.raises(PermissionError):
        L.guard(L.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        L.guard(L.ROOT / "research" / "hypotheses.yaml")


@pytest.mark.parametrize("hid", sorted(L.READ_DATES))
def test_later_reads_refuse_before_date(hid):
    d = L.READ_DATES[hid]
    with pytest.raises(SystemExit):
        L.refuse_before(hid, today=date(d.year, d.month, d.day) - pd.Timedelta(days=1).to_pytimedelta())
    L.refuse_before(hid, today=d)


def test_read_dates_match_registry():
    import yaml

    reg = yaml.safe_load((L.ROOT / "research" / "hypotheses_pending" / "LEADS1.yaml").read_text(encoding="utf-8").replace("\n  ", "\n"))
    for hid, d in L.READ_DATES.items():
        assert reg[hid]["read_date"] == d.isoformat()


def test_taker_daily_agg_and_panel_ic_sign():
    # synthetic minutes: 3 symbols x 1 day, check sums and the end-of-day close rule
    t0 = datetime(2027, 1, 1, tzinfo=timezone.utc)
    import polars as pl

    ev = [t0 + pd.Timedelta(minutes=i).to_pytimedelta() for i in range(1440)]
    m = pl.DataFrame({"symbol": ["AUSDT"] * 1440, "event_ts": ev, "close": np.linspace(1, 2, 1440),
                      "buy_notional": np.ones(1440, dtype=np.float32), "sell_notional": np.full(1440, 3.0, dtype=np.float32), "known_ts": ev})
    a = taker.daily_agg(m, date(2027, 1, 1)).to_pandas()
    assert a["minutes"].iloc[0] == 1440 and a["buy"].iloc[0] == 1440 and a["sell"].iloc[0] == 4320
    assert a["close"].iloc[0] == pytest.approx(2.0)
    # panel: continuation built in -> positive IC
    rng = np.random.default_rng(3)
    days = pd.date_range("2027-01-01", periods=80, freq="D").date
    syms = [f"S{i}USDT" for i in range(30)]
    tk = rng.normal(0, 0.05, (80, 30))
    lp = np.zeros((80, 30))
    for i in range(1, 80):
        lp[i] = lp[i - 1] + rng.normal(0, 0.02, 30) + (0.02 * tk[max(i - 7, 0):i].mean(axis=0) if i >= 7 else 0)
    recs = []
    for i, d in enumerate(days):
        for j, s in enumerate(syms):
            recs.append({"symbol": s, "day": d, "minutes": 1440, "buy": 1e7 * (0.5 + tk[i, j]), "sell": 1e7 * (0.5 - tk[i, j]), "close": float(np.exp(lp[i, j]))})
    P = taker.panel(pd.DataFrame(recs), set(syms))
    r = taker.ic_test(P)
    assert r["days"] > 30 and r["mean_ic"] > 0
    assert P["elig"].any()


def test_surf_params_match_and_paired_diff():
    import polars as pl

    fr = {"HAR-t": {"beta": [1.0, 0.5], "s2": 0.2, "c": 1.3, "nu": 3.1}, "RND*": {"kappa": 0.8}}
    assert surfpool.params_match(fr, fr)[0]
    bad = {"HAR-t": {**fr["HAR-t"], "nu": 3.2}, "RND*": fr["RND*"]}
    assert not surfpool.params_match(bad, fr)[0]
    o = np.array([surfpool.O0, surfpool.O0 + 86_400_000, surfpool.O0 - 86_400_000], dtype=np.int64)
    f1 = pl.DataFrame({"o": o, "ok": [True, True, True], "ls_MIX": [1.0, 1.0, 9.0], "ls_HAR-t": [0.0, 0.0, 0.0]})
    f2 = pl.DataFrame({"o": o, "ok": [True, False, True], "ls_MIX": [3.0, 1.0, 9.0], "ls_HAR-t": [0.0, 0.0, 0.0]})
    v = surfpool.paired_diff({"BTC": f1, "ETH": f2})
    assert v.tolist() == [2.0]          # only the in-window date where both coins are valid
