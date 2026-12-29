"""DESKFIX-6: news card display fixes found by SENTAUD (D-NEWS-1 stale from poll success, D-NEWS-3 per-expiry underlying)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from ai_trader.desk import news as N

AS_OF = datetime(2026, 12, 28, 12, 0, 5, tzinfo=UTC)


def _item(store, seen):
    d = store / "news"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{seen.date().isoformat()}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"h": seen.isoformat(), "feed": "coindesk", "title": "x", "link": None, "pub_ts": None,
                            "seen_ts": seen.isoformat(timespec="seconds"), "tickers": [], "tone": 0.0}) + "\n")


def _status(store, last_collect, news):
    store.mkdir(parents=True, exist_ok=True)
    (store / "status.json").write_text(json.dumps({"collected_since": "2026-12-01T00:00:00+00:00", "last_collect": last_collect.isoformat(timespec="seconds"),
                                                   "last": {"ts": last_collect.isoformat(timespec="seconds"), "news": news}}), encoding="utf-8")


def _collector(store, as_of=AS_OF):
    return N.build_news(as_of, store, root=store)["collector"]


def test_stale_follows_successful_poll_not_item_arrival(tmp_path):
    _item(tmp_path, AS_OF - timedelta(minutes=120))                       # quiet feeds: newest item 2 h old
    _status(tmp_path, AS_OF - timedelta(minutes=10), {"new": 0, "coindesk": 25, "theblock": "error: URLError"})
    c = _collector(tmp_path)
    assert not c["stale"] and c["last_collect"] == (AS_OF - timedelta(minutes=10)).isoformat()
    assert c["last_item_seen"] == (AS_OF - timedelta(minutes=120)).isoformat()


def test_stale_when_collector_stopped(tmp_path):
    _item(tmp_path, AS_OF - timedelta(minutes=120))
    _status(tmp_path, AS_OF - timedelta(minutes=50), {"new": 0, "coindesk": 25})
    assert _collector(tmp_path)["stale"]


def test_pass_with_every_feed_failing_is_not_a_success(tmp_path):
    _item(tmp_path, AS_OF - timedelta(minutes=120))
    _status(tmp_path, AS_OF - timedelta(minutes=5), {"new": 0, **{f: "error: URLError" for f in N.FEEDS}})
    c = _collector(tmp_path)
    assert c["stale"] and c["last_collect"] == (AS_OF - timedelta(minutes=120)).isoformat()   # falls back to the newest item


def test_status_written_after_as_of_is_ignored(tmp_path):
    _item(tmp_path, AS_OF - timedelta(minutes=120))
    _status(tmp_path, AS_OF + timedelta(minutes=5), {"new": 0, "coindesk": 25})                # a replay: not known at as_of
    assert _collector(tmp_path)["stale"]
    _item(tmp_path, AS_OF - timedelta(minutes=30))
    assert not _collector(tmp_path)["stale"]                                                  # item fallback, as before the fix


def test_no_status_no_items(tmp_path):
    c = _collector(tmp_path)
    assert c["stale"] and c["last_collect"] is None and c["last_item_seen"] is None


def test_option_oi_usd_uses_each_expirys_underlying():
    book = [{"instrument_name": "BTC-29DEC26-90000-C", "open_interest": 10, "underlying_price": 90000.0},
            {"instrument_name": "BTC-29DEC26-85000-P", "open_interest": 30, "underlying_price": 90000.0},
            {"instrument_name": "BTC-26MAR27-100000-C", "open_interest": 5, "underlying_price": 92000.0},
            {"instrument_name": "BTC-30DEC26-90000-C", "open_interest": 2, "estimated_delivery_price": 89900.0}]
    o = N.option_expiries(book, AS_OF)
    assert o["underlying"] == 90000.0                                   # block field unchanged: first book row (H-GEOM-7's S_m)
    by = {e["expiry"][:10]: e for e in o["expiries"]}
    assert by["2026-12-29"]["oi_usd"] == round(40 * 90000.0) and by["2026-12-29"]["underlying"] == 90000.0
    assert by["2026-12-30"]["oi_usd"] == round(2 * 89900.0)             # estimated_delivery_price when no underlying_price
    assert by["2027-03-26"]["oi_usd"] == round(5 * 92000.0) and by["2027-03-26"]["underlying"] == 92000.0
    assert by["2027-03-26"]["max_pain"] == pytest.approx(100000.0)


def test_option_expiry_without_price_falls_back_to_book_underlying():
    book = [{"instrument_name": "ETH-29DEC26-3000-C", "open_interest": 4, "underlying_price": 3000.0},
            {"instrument_name": "ETH-30DEC26-3000-P", "open_interest": 2}]
    by = {e["expiry"][:10]: e for e in N.option_expiries(book, AS_OF)["expiries"]}
    assert by["2026-12-30"]["oi_usd"] == 6000 and by["2026-12-30"]["underlying"] == 3000.0
