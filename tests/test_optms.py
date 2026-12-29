"""Offline tests for block OPTMS (src/ai_trader/research/optms). Synthetic data only; the tick files are never opened."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from ai_trader.research.optms import common as C
from ai_trader.research.optms import f6, prints, stats

BETA_T = [-1.7071672559137268, 4.283979321535745, -0.5988629011369864, 0.5048140032683853]


def test_q_tcal_matches_tcal_scalar():
    from ai_trader.research.tcal.analyse import cal_half

    rng = np.random.default_rng(1)
    for _ in range(50):
        S = rng.uniform(20_000, 120_000)
        K = S * math.exp(rng.uniform(-0.8, 0.8))
        dte, iv = rng.uniform(0.05, 200), rng.uniform(0.05, 3.5)
        mid = rng.uniform(0.0001, 0.2) * S
        v = float(C.q_tcal(BETA_T, np.array(mid), np.array(S), np.array(K), np.array(dte), np.array(iv)))
        assert v == pytest.approx(cal_half({"beta": BETA_T}, mid, S, K, dte, iv), rel=1e-12)


def test_q_volx_matches_optx_scalar():
    from ai_trader.research.optx_core import half_from_model

    beta = [-2.0, 3.0, -0.5, 0.4]
    rng = np.random.default_rng(2)
    for _ in range(50):
        S = rng.uniform(1_000, 120_000)
        K = S * math.exp(rng.uniform(-0.5, 0.5))
        dte, iv = rng.uniform(0.1, 90), rng.uniform(0.02, 2.0)
        mid = rng.uniform(0.0001, 0.2) * S
        v = float(C.q_volx(beta, np.array(mid), np.array(S), np.array(K), np.array(dte), np.array(iv)))
        assert v == pytest.approx(half_from_model(beta, mid, S, K, dte, iv), rel=1e-12)


def test_nw_lag0_is_iid_t_and_bar():
    x = np.array([0.1, 0.3, -0.2, 0.5, 0.0, 0.2, 0.4, -0.1])
    r = C.nw_test(x, bar=0.0, lag=0)
    se = np.std(x, ddof=0) / math.sqrt(len(x))
    assert r["t"] == pytest.approx(x.mean() / se)
    r2 = C.nw_test(x + 1.0, bar=1.0, lag=0)
    assert r2["t"] == pytest.approx(r["t"])
    assert r["p_lt"] + r["p_gt"] == pytest.approx(1.0)


def test_holm_and_verdicts():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    assert C.seg_verdict(0.5, 0.01, 0.99, True, 0.75) == "supports"
    assert C.seg_verdict(0.9, 0.99, 0.01, True, 0.75) == "contradicts"
    assert C.seg_verdict(0.7, 0.2, 0.8, True, 0.75) == "inconclusive"
    assert C.overall("supports", "supports") == "supports"
    assert C.overall("supports", "inconclusive") == "inconclusive"
    assert C.overall("supports", "contradicts") == "contradicts"


def _frame(rows):
    base = {"instrument": "BTC-10JAN25-100000-C", "exp_ms": 0, "K": 100_000.0, "cp": 1, "price": 0.02, "mark": 0.02, "iv": 50.0,
            "index": 100_000.0, "side": 1, "amount": 1.0, "block": False, "combo": False, "liq": False}
    out = [{**base, **r} for r in rows]
    for r in out:
        r["exp_ms"] = r["ts"] + 7 * 86_400_000
    return pl.DataFrame(out).select(prints.COLS)


def test_enrich_sign_screen_and_jump_guard():
    f = _frame([
        {"ts": 1_000_000, "price": 0.0205, "side": 1},                       # buy above mark: e > 0
        {"ts": 1_100_000, "price": 0.0195, "side": -1},                      # sell below mark: e > 0
        {"ts": 1_200_000, "block": True},                                    # block: not screen
        {"ts": 1_300_000, "amount": 6.0},                                    # 600k notional: not screen
        {"ts": 1_400_000, "index": 100_000.0},
        {"ts": 1_400_500, "index": 100_100.0},                               # 10 bp jump within 1 s -> dropped
        {"ts": 1_500_000, "liq": True},
    ])
    e = prints.enrich(f, {"beta": BETA_T}, [-2.0, 3.0, -0.5, 0.4])
    assert e["e"][0] == pytest.approx(0.0005) and e["e"][1] == pytest.approx(0.0005)
    assert e["screen"].to_list() == [True, True, False, False, True, False, False]
    assert e["jump"].to_list()[5] is True
    assert e["r"][0] == pytest.approx(0.0005 * 100_000 / e["q"][0])


def test_o7_two_sided_mid_cancels_half_spread():
    # OTM put, |delta| ~ 0.1: buy at mark + h, sell at mark - h in the same hour -> gap 0
    rows = []
    for i, (side, px) in enumerate([(1, 0.0012), (-1, 0.0008), (1, 0.0012)]):
        rows.append({"ts": 3_600_000 * 10 + i * 1000, "instrument": "BTC-P", "K": 80_000.0, "cp": -1, "price": px, "mark": 0.001, "iv": 60.0, "side": side})
    rows += [{"ts": 3_600_000 * 11 + i * 1000, "instrument": f"BTC-P{i}", "K": 80_000.0, "cp": -1, "price": 0.0011, "mark": 0.001, "iv": 60.0,
              "side": 1} for i in range(3)]                                  # one-sided hours: excluded
    for r in rows:
        r.setdefault("amount", 1.0)
    f = _frame(rows).with_columns((pl.col("ts") + 20 * 86_400_000).alias("exp_ms"))
    e = prints.enrich(f, {"beta": BETA_T}, [-2.0, 3.0, -0.5, 0.4]).filter(pl.col("screen"))
    out = dict((k, (v, n)) for k, v, n in prints.o7_rows(e))
    assert out["o7|put|all|mean_gap"][1] == 1                               # only the two-sided hour counts (< 3 -> NaN)
    assert math.isnan(out["o7|put|all|mean_gap"][0])


def test_liq_matching_strictly_before_and_reversion():
    rows = [{"ts": 1_000_000 + i * 60_000, "price": 0.0202, "side": -1} for i in range(3)]                     # matches (before)
    rows += [{"ts": 1_500_000, "price": 0.018, "side": -1, "liq": True}]                                       # liq sell, big concession
    rows += [{"ts": 1_600_000, "price": 0.0199, "side": 1, "iv": 50.0}]                                        # after: reversion
    rows += [{"ts": 1_550_000, "price": 0.0150, "side": -1}]                                                   # after the liq: not a match
    f = _frame(rows)
    e = prints.enrich(f, {"beta": BETA_T}, [-2.0, 3.0, -0.5, 0.4])
    out = prints.liq_rows(e, e, "BTC", date(2025, 1, 1))
    assert len(out) == 1
    r = out[0]
    assert r["n_match"] == 3 and r["n_post"] == 2
    assert r["e_match"] < 0                                                  # the three earlier sells at 0.0202 (> mark): e < 0
    assert r["e_liq"] > 0


def test_tbill_flat_extension():
    tb = {"100": 0.01, "200": 0.02}
    assert stats.tbill_at(date(1970, 1, 1), tb) == 0.01
    assert stats.tbill_at(date(1970, 1, 1).fromordinal(date(1970, 1, 1).toordinal() + 150), tb) == 0.01
    assert stats.tbill_at(date(1970, 1, 1).fromordinal(date(1970, 1, 1).toordinal() + 250), tb) == 0.02


def test_f6_read_refuses_before_45_days(tmp_path, monkeypatch):
    cache = tmp_path / "f6_daily.parquet"
    pl.DataFrame({"day": [date(2027, 1, 1)], "value": [0.5], "valid": [True]}).write_parquet(cache)
    monkeypatch.setattr(f6, "CACHE", cache)
    with pytest.raises(RuntimeError):
        f6.read(today=date(2027, 2, 1))
    days = [date(2027, 1, 1).fromordinal(date(2027, 1, 1).toordinal() + i) for i in range(50)]
    pl.DataFrame({"day": days, "value": [0.5 + 0.01 * (i % 3) for i in range(50)], "valid": [True] * 50}).write_parquet(cache)
    r = f6.read(today=date(2027, 3, 1))
    assert r["stats"]["n"] == 45 and r["verdict"] == "supports"


def test_series_pools_coins_by_date():
    D = pl.DataFrame({"coin": ["BTC", "ETH", "BTC"], "day": [date(2025, 1, 1)] * 2 + [date(2025, 1, 2)], "key": ["k"] * 3,
                      "value": [0.2, 0.4, float("nan")], "n": [5, 6, 7]})
    s = stats.series(D, "k")
    assert s.height == 1 and s["v"][0] == pytest.approx(0.3)
