"""SENTAUD offline tests (synthetic data only; no archive, store or network needed)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_trader.research.sentaud import common as C
from ai_trader.research.sentaud import data as D
from ai_trader.research.sentaud import dchecks as K

T0 = datetime(2026, 12, 10, 12, 9, tzinfo=UTC)


def test_dedup_events_keeps_one_per_ticker_per_6h():
    rows = [("A", T0), ("A", T0 + timedelta(hours=1)), ("A", T0 + timedelta(hours=6)), ("B", T0 + timedelta(hours=1))]
    kept = K.dedup_events(rows)
    assert [(r[0], r[1]) for r in kept] == [("A", T0), ("B", T0 + timedelta(hours=1)), ("A", T0 + timedelta(hours=6))]


def test_alt_trend_hour_of_week_and_insufficient():
    end = T0.replace(minute=0)
    rec = [end - timedelta(hours=k) for k in range(6, 0, -1)]
    cells = {h: {"mentions": 3} for h in rec}
    # baseline: one mention in one of the shifted hours of week 1, zero elsewhere -> sd > 0, z large -> rising
    cells[rec[0] - timedelta(hours=168)] = {"mentions": 1}
    since = end - timedelta(days=30)
    r = D.alt_trend(cells, T0, since, 168, 4, 12)
    assert r["trend"] == "rising" and r["n_base"] == 24
    # all-zero baseline -> sd 0 -> flat (as the live trend's zm None)
    r0 = D.alt_trend({h: {"mentions": 3} for h in rec}, T0, since, 168, 4, 12)
    assert r0["trend"] == "flat" and r0["z"] is None
    # too short a history -> insufficient
    r1 = D.alt_trend(cells, T0, end - timedelta(days=8), 168, 4, 12)
    assert r1["trend"] == "insufficient" and r1["n_base"] == 6


def test_store_count_uses_creation_hour_and_grace(tmp_path):
    p = tmp_path / "2026-12-10.jsonl"
    rows = [
        {"h": "a", "title": "x", "feed": "f", "pub_ts": "2026-12-10T12:10:00+00:00", "seen_ts": "2026-12-10T12:19:00+00:00", "tickers": ["BTC"], "tone": 0},
        {"h": "b", "title": "y", "feed": "f", "pub_ts": "2026-12-10T12:30:00+00:00", "seen_ts": "2026-12-10T20:00:00+00:00", "tickers": ["BTC"], "tone": 0},
        {"h": "c", "title": "z", "feed": "f", "pub_ts": "2026-12-10T19:00:00+00:00", "seen_ts": "2026-12-10T18:00:00+00:00", "tickers": ["BTC"], "tone": 0},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s = D.Store(tmp_path)
    lo, hi = datetime(2026, 12, 10, 12, tzinfo=UTC), datetime(2026, 12, 10, 18, tzinfo=UTC)
    # a: in window, seen in time; b: created in window but seen after hi + 1 h -> excluded; c: created = min(pub, seen) = 18:00 -> not < hi
    assert s.count("BTC", lo, hi, cut=datetime(2027, 1, 1, tzinfo=UTC)) == 1
    assert s.count("BTC", lo, hi + timedelta(hours=1), cut=datetime(2027, 1, 1, tzinfo=UTC)) == 3  # b seen 20:00 = hi + 1 h + grace
    assert s.count("ETH", lo, hi) == 0
    assert len(s.items_for(datetime(2026, 12, 11, tzinfo=UTC))) == 3


def test_parse_collect_log(tmp_path):
    p = tmp_path / "desk_collect.log"
    p.write_text("2026-12-10T00:04:11+00:00 news +1 reddit pending keys +0 store 0.1 MB\n"
                 "  news coindesk: <urlopen error>\n  news theblock: timed out\n"
                 "2026-12-10T00:19:11+00:00 news +0 reddit pending keys +0 store 0.1 MB\n", encoding="utf-8")
    ps = D.parse_collect_log(p)
    assert [x["feed_errors"] for x in ps] == [0, 2] and ps[0]["new"] == 1


def test_day_bootstrap_and_helpers():
    days = np.array(["a", "a", "b", "c"])
    draws = list(C.day_draw_index(days, B=5, seed=1))
    assert len(draws) == 5 and all(len(set(days[i])) >= 1 for i in draws)
    assert C.q05_q95([1.0, 2.0, float("nan")])[0] is not None
    assert abs(C.norm_cdf(0.0) - 0.5) < 1e-12 and C.norm_cdf(5) > 0.999
    assert D.norm_title("Bitcoin  Hits $100K!") == "bitcoin hits 100k"
    assert math.isclose(C.sidak(0.01, 1), 0.01)


# ---------------------------------------------------------------------------- estimators (run.py) and the later reads
def test_hour_matched_diff_by_hand_and_cr_se():
    from ai_trader.research.sentaud import run as R

    hit = np.array([1, 0, 1, 1, 0, 0, 1, 0], float)
    is_r = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
    hour = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    d, sr, sf = R.hour_matched_diff(hit, is_r, hour)
    assert math.isclose(sr, 1 / 3) and math.isclose(sf, 2 / 3 * 1 + 1 / 3 * 1 / 3) and math.isclose(d, sr - sf)
    se, deff = R.cr_se_diff(hit, is_r, hour, np.array(["a", "a", "b", "b", "c", "c", "d", "d"]))
    assert se > 0 and np.isfinite(deff)


def test_tost_p_values():
    from ai_trader.research.sentaud import run as R

    assert R.tost_p_analytic(0.0, 0.0) is None
    assert R.tost_p_analytic(0.0, 0.02) < 1e-4
    assert R.tost_p_analytic(0.2, 0.02) > 0.99
    assert R.tost_p_boot(np.zeros(100)) == 1 / 101
    assert R.tost_p_boot(np.full(100, 0.5)) == 1.0


def test_kappa_and_kappa_max():
    from ai_trader.research.sentaud import run as R

    assert math.isclose(R.kappa([1, -1, 1, -1], [1, -1, 1, -1])["kappa"], 1.0)
    assert np.isnan(R.kappa([1, 1], [1, 1])["kappa"])
    k = R.kappa([1, 1, -1, -1], [1, -1, 1, -1])
    assert abs(k["kappa"]) < 1e-12 and k["se"] > 0
    # lexicon mostly neutral, LLM never neutral: kappa is capped well below 1
    a = [0] * 6 + [1, -1, 1, -1]
    b = [1, -1] * 5
    assert R.kappa_max(a, b) < 0.5


def test_cells_gate_small_samples():
    from ai_trader.research.sentaud import run as R

    c = R.clock_cell([1, 0, 1], [True, False, False], [1, 1, 1], ["a", "a", "b"], B=10)
    assert not c["gate"] and not c["pass"] and not c["fail"]
    t = R.tone_cell([1, -1], [1, -1], ["a", "b"], B=10)
    assert not t["gate"] and not t["pass"] and not t["fail"]


def test_later_clock_refuses_before_read_date():
    import pytest

    from ai_trader.research.sentaud import later as L

    with pytest.raises(SystemExit):
        L.read_clock(now=datetime(2027, 3, 7, tzinfo=UTC))


def test_cls3_bands():
    from ai_trader.research.sentaud import events as EV

    assert EV.cls3([0.05, 0.049, -0.05, -0.049, 0.0], 0.05).tolist() == [1, 0, -1, 0, 0]
