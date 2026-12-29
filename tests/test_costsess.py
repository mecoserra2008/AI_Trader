"""COSTSESS offline tests (no data files): session labels, rank statistics, the pigeonhole bootstrap, the AUD-PEGT pairing and
rule, the COST-SESS rule, guarded writes."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.costsess import common as C
from ai_trader.research.costsess import pegt as PG
from ai_trader.research.costsess import sess as SS


def _ms(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp() * 1000)


def test_crypto_session_bounds():
    t = [_ms("2026-12-08T00:00:00"), _ms("2026-12-08T07:59:57"), _ms("2026-12-08T08:00:00"), _ms("2026-12-08T12:59:57"),
         _ms("2026-12-08T13:00:00"), _ms("2026-12-08T20:59:57"), _ms("2026-12-08T21:00:00")]
    assert list(C.crypto_session(t)) == ["asia", "asia", "other", "other", "us", "us", "other"]


def test_tf_session_and_cash_off():
    t = [_ms("2026-12-08T15:00:00"), _ms("2026-12-07T11:46:00"), _ms("2026-11-26T15:00:00"), _ms("2026-12-05T12:00:00")]
    s = C.tf_session(t)
    assert list(s) == ["us_cash", "extended", "closed_weekday", "weekend"]
    assert list(C.cash_off(s)) == ["cash", "off", "off", "off"]
    assert list(C.cash_off(s, C.TF_CLOSED)) == ["cash", "other", "off", "off"]


def test_rank_rho_and_trait_part():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    r = C.trait_part(x, x + 0.01 * rng.normal(size=80), reps=200)
    assert r["rho"] > 0.99 and r["pass"] and not r["contra"] and r["p_le03"] == pytest.approx(1 / 201)
    r0 = C.trait_part(x, rng.normal(size=80), reps=200)
    assert not r0["pass"]
    assert C.trait_part(x, np.ones(80), reps=50)["rho"] is None
    f = C.fisher_p(0.9, 60, 0.3)
    assert f["p_gt"] < 1e-6 and f["p_lt"] > 0.99 and f["lb90"] < 0.9 < f["ub90"]


def test_pigeonhole_and_mean_vs_bar():
    rng = np.random.default_rng(3)
    n = 3000
    y = rng.normal(1.0, 0.5, n)
    sym = rng.integers(15, size=n)
    day = rng.integers(20, size=n)
    S, N, k1, k2 = C.sum_matrix(y, sym, day)
    assert S.sum() == pytest.approx(y.sum()) and N.sum() == n and len(k1) == 15 and len(k2) == 20
    d = C.pigeonhole_draws(S, N, reps=300, seed=1)
    assert abs(np.mean(d) - y.mean()) < 0.05
    m = C.mean_vs_bar(y, sym, day, 0.5, reps=300)
    assert m["pass"] and not m["contra"] and m["mean"] == pytest.approx(y.mean())
    m2 = C.mean_vs_bar(y, sym, day, 2.0, reps=300)
    assert m2["contra"] and not m2["pass"]


def test_pair_table_and_rule():
    rows = []
    for sym in ("AAAUSDT", "BBBUSDT"):
        for k, close in enumerate([_ms("2026-11-20T04:00:00"), _ms("2026-12-10T08:00:00")]):
            for side in (1, -1):
                rows.append({"symbol": sym, "close_ms": close, "anchor": "close", "side": side, "filled": True, "cost": 1.0, "w": 10})
                rows.append({"symbol": sym, "close_ms": close, "anchor": "post", "side": side, "filled": side == 1, "cost": 3.0, "w": 20})
    rows.append({"symbol": "CCCUSDT", "close_ms": _ms("2026-11-20T04:00:00"), "anchor": "close", "side": 1, "filled": True, "cost": 1.0, "w": 1})
    P = pl.DataFrame(rows)
    J = PG.pair_table(P, "post")
    assert J.height == 4                                     # CCC has no anchor pair and only one side
    assert np.allclose(J["y_fill"].to_numpy(), 0.5) and np.allclose(J["y_cost"].to_numpy(), 2.0)
    assert sorted(set(J["part"].to_list())) == ["A", "B"]
    cmp = {"fill_p_dec": 0.001, "cost_p_dec": 0.6, "fill_p_dec_analytic": 0.001, "cost_p_dec_analytic": 0.6,
           "fill_p_contra": 0.9, "cost_p_contra": 0.9, "fill_p_contra_analytic": 0.9, "cost_p_contra_analytic": 0.9,
           "parts": {p: {"fill": {"pass": True, "contra": False}, "cost": {"pass": False, "contra": False}} for p in ("A", "B")}}
    assert PG.rule(cmp)["verdict"] == "supports"
    cmp2 = dict(cmp, fill_p_dec=0.9, cost_p_dec=0.9, fill_p_contra=0.01, cost_p_contra=0.02)
    cmp2["parts"] = {p: {"fill": {"pass": False, "contra": True}, "cost": {"pass": False, "contra": True}} for p in ("A", "B")}
    assert PG.rule(cmp2)["verdict"] == "contradicts"
    cmp3 = dict(cmp2, cost_p_contra=0.2)
    assert PG.rule(cmp3)["verdict"] == "inconclusive"


def test_dec_index_and_anchors():
    ms0 = _ms("2026-11-07T00:00:00")
    t = np.array([ms0 + 4 * 3_600_000, ms0 + 4 * 3_600_000 + 9 * 60_000 + 1_500])
    i = PG.dec_index(ms0, t)
    assert i[0] == 4 * 1200 - 1                              # the candle closing exactly at the 4h close
    assert (ms0 + (i[1] + 1) * 3000) <= t[1] < (ms0 + (i[1] + 2) * 3000)
    posts = [{"close_ms": _ms("2026-12-01T04:00:00"), "post_ms": _ms("2026-12-01T04:12:30"), "asof_ms": _ms("2026-12-01T04:09:00")}]
    a = PG.anchors(posts)
    assert set(a) == {"close", "post", "asof", "m9", "m39", "m60"}
    assert a["post"][1][0] - a["post"][0][0] == 750_000
    assert (a["m39"][1] - a["m39"][0] == 39 * 60_000).all()


def test_posting_times_selection():
    def dt(s):
        return datetime.fromisoformat(s).replace(tzinfo=UTC)
    raw = [{"id": "a", "has_session": True, "book_run": "ai", "pipeline_test": False, "dry_run": None, "harness": "v2",
            "slot": dt("2026-12-01T04:00:00"), "as_of": dt("2026-12-01T04:09:00"), "decided_at": dt("2026-12-01T04:12:00")},
           {"id": "b", "has_session": True, "book_run": "pipeline_test", "pipeline_test": True, "slot": dt("2026-12-01T08:00:00"),
            "as_of": dt("2026-12-01T08:05:00"), "decided_at": dt("2026-12-01T08:15:00")},
           {"id": "c", "has_session": True, "book_run": "ai", "pipeline_test": False, "slot": dt("2026-12-28T20:00:00"),
            "as_of": dt("2026-12-28T20:09:00"), "decided_at": dt("2026-12-28T23:50:00")},
           {"id": "d", "has_session": False}]
    p = PG.posting_times(raw)
    assert [x["id"] for x in p] == ["a"]


def test_cost_sess_verdicts():
    def arm(rho_ok, p, contra):
        return {"p_dec": p, "p_dec_analytic": p, "rho_ok_both": rho_ok, "contra": contra,
                "parts": {q: {"rule": {"pass": rho_ok and p < 0.1, "contra": contra}} for q in ("A", "B")}}
    assert SS.verdicts({"crypto": arm(True, 0.0005, False), "tradfi": arm(True, 0.0005, False)})["verdict"] == "supports"
    assert SS.verdicts({"crypto": arm(True, 0.0005, False), "tradfi": arm(False, 0.5, False)})["verdict"] == "inconclusive"
    assert SS.verdicts({"crypto": arm(True, 0.0005, False), "tradfi": arm(False, 0.9, True)})["verdict"] == "contradicts"


def test_unit_values_min_n():
    d = pl.DataFrame({"unit": ["x"] * 5 + ["y"] * 2, "part": ["A"] * 7, "sess": ["asia", "asia", "us", "us", "us", "asia", "us"],
                      "slip": [1.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0]})
    v = SS.unit_values(d, "A", "asia", "us", 2)
    assert v["unit"].to_list() == ["x"] and v["x1"][0] == 2.0 and v["x2"][0] == 2.0


def test_guard():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "config" / "x.yaml")
