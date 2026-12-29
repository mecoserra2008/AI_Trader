"""READAUD D-XS-1 fixes: REST funding paged back to 90 days (with the per-symbol cache), the real window length in the
read-out, the calendar 7-day run-rate across an interval switch, and the decay-adjusted 24 h cost. No network: the Bybit
client is fed canned funding/history pages built from a synthetic settlement series."""

from __future__ import annotations

import json
import math
import urllib.parse
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import funding_cache as FC
from ai_trader.desk import snapshot as SN
from ai_trader.desk import xs as X
from ai_trader.desk.public import Bybit, Http

NOW = datetime.now(UTC).replace(microsecond=0)   # REST rows are stamped with the real receive time, so the clock anchors NOW
US = pl.Datetime("us", "UTC")


def series(start: datetime, end: datetime, interval_h: float, seed: int = 0) -> list[tuple[int, float]]:
    """Settlements every interval_h hours on the UTC grid in [start, end], as (ms, rate)."""
    step = int(interval_h * 3600 * 1000)
    t0 = (int(start.timestamp() * 1000) // step + 1) * step
    ts = np.arange(t0, int(end.timestamp() * 1000) + 1, step)
    rng = np.random.default_rng(seed)
    return list(zip(ts.tolist(), (1e-4 + 1e-4 * rng.standard_normal(len(ts))).tolist(), strict=True))


class FakeBybit:
    """funding/history semantics of Bybit v5: newest first, <= limit rows, endTime (inclusive) alone pages backwards."""

    def __init__(self, data: dict[str, list[tuple[int, float]]], fail_after: int | None = None):
        self.data, self.calls, self.fail_after = data, 0, fail_after

    def raw(self, url: str) -> bytes:
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise OSError("boom")
        rows = [x for x in self.data[q["symbol"]] if "endTime" not in q or x[0] <= int(q["endTime"])]
        page = sorted(rows, reverse=True)[: int(q.get("limit", 200))]
        return json.dumps({"retCode": 0, "result": {"list": [{"symbol": q["symbol"], "fundingRate": str(r), "fundingRateTimestamp": str(t)}
                                                              for t, r in page]}}).encode()

    def client(self) -> Bybit:
        return Bybit(Http(min_gap=0.0, attempts=1, get_raw=self.raw))


def test_paging_reaches_90_days_at_1h_in_11_pages():
    data = {"AUSDT": series(NOW - timedelta(days=200), NOW, 1.0)}
    fb = FakeBybit(data)
    f, info = fb.client().funding_history_paged("AUSDT", NOW - FC.WINDOW)
    assert info == {"pages": 11, "reached": "start"} and fb.calls == 11          # 91 d x 24 = 2,184 prints -> 11 pages of 200
    ts = f["event_ts"].to_list()
    assert ts[0] >= NOW - FC.WINDOW and ts[0] - (NOW - FC.WINDOW) < timedelta(hours=1)
    assert ts[-1] == datetime.fromtimestamp(data["AUSDT"][-1][0] / 1000, UTC)
    gaps = np.diff(f["event_ts"].dt.epoch("ms").to_numpy())
    assert f["event_ts"].is_unique().all() and (gaps == 3_600_000).all()          # contiguous, no page seam lost or doubled
    assert f["known_ts"].null_count() == 0


def test_paging_stops_at_listing_and_at_page_cap():
    young = {"YUSDT": series(NOW - timedelta(days=20), NOW, 1.0)}             # 480 prints: 3 pages, the last one short
    f, info = FakeBybit(young).client().funding_history_paged("YUSDT", NOW - FC.WINDOW)
    assert info["reached"] == "listing" and info["pages"] == 3 and f.height == len(young["YUSDT"])
    old = {"AUSDT": series(NOW - timedelta(days=200), NOW, 1.0)}
    f2, info2 = FakeBybit(old).client().funding_history_paged("AUSDT", NOW - FC.WINDOW, max_pages=4)
    assert info2 == {"pages": 4, "reached": "max_pages"} and f2.height == 800


def test_cache_first_run_pages_then_fetches_only_new_prints(tmp_path):
    full = series(NOW - timedelta(days=200), NOW + timedelta(days=2), 1.0)
    cut1 = int(NOW.timestamp() * 1000)
    fb = FakeBybit({"AUSDT": [x for x in full if x[0] <= cut1]})
    out, info = FC.funding_rest(fb.client(), tmp_path, ["AUSDT"], NOW)
    assert info["AUSDT"]["pages"] == 11 and info["AUSDT"]["floor"] == (NOW - FC.WINDOW).isoformat()
    assert (tmp_path / FC.CACHE_FILE).is_file() and (tmp_path / FC.META_FILE).is_file()
    first_known = out["AUSDT"]["known_ts"].min()
    # 30 minutes later, two new prints: one page, merged onto the cache without a gap; old rows keep their known_ts
    later = NOW + timedelta(hours=2)
    fb2 = FakeBybit({"AUSDT": [x for x in full if x[0] <= int(later.timestamp() * 1000)]})
    out2, info2 = FC.funding_rest(fb2.client(), tmp_path, ["AUSDT"], later)
    assert fb2.calls == 1 and info2["AUSDT"]["reached"] == "stop_at"
    f = out2["AUSDT"]
    gaps = np.diff(f["event_ts"].dt.epoch("ms").to_numpy())
    assert (gaps == 3_600_000).all() and f["event_ts"].max() == datetime.fromtimestamp(fb2.data["AUSDT"][-1][0] / 1000, UTC)
    assert f["event_ts"].min() >= later - FC.WINDOW
    assert f.filter(pl.col("event_ts") <= NOW)["known_ts"].max() <= first_known + timedelta(seconds=5)
    st = X.funding_stats(f, later + timedelta(seconds=10), interval_h=1.0)
    assert st["window_days"] == pytest.approx(90.0, abs=0.05) and st["n"] == 90 * 24


def test_cache_incomplete_fetch_repages_next_run(tmp_path):
    data = {"AUSDT": series(NOW - timedelta(days=200), NOW, 1.0)}
    fb = FakeBybit(data, fail_after=3)                                          # pages 4.. fail: partial, floor null
    out, info = FC.funding_rest(fb.client(), tmp_path, ["AUSDT"], NOW)
    assert info["AUSDT"]["reached"] == "error" and info["AUSDT"]["floor"] is None and out["AUSDT"].height == 600
    st = X.funding_stats(out["AUSDT"], datetime.now(UTC) + timedelta(minutes=1), interval_h=1.0)
    assert st["window_days"] < 30                                               # the short window stays visible
    assert SN._fpct(st).endswith(f"/{st['window_days']:.0f}d")
    fb2 = FakeBybit(data)
    out2, info2 = FC.funding_rest(fb2.client(), tmp_path, ["AUSDT"], NOW + timedelta(minutes=30))
    assert info2["AUSDT"]["reached"] == "start" and fb2.calls == 11 and out2["AUSDT"].height >= 90 * 24


def test_cache_failed_symbol_keeps_cached_rows(tmp_path):
    data = {"AUSDT": series(NOW - timedelta(days=200), NOW, 8.0)}
    FC.funding_rest(FakeBybit(data).client(), tmp_path, ["AUSDT"], NOW)
    errors: list = []
    out, _ = FC.funding_rest(FakeBybit(data, fail_after=0).client(), tmp_path, ["AUSDT"], NOW + timedelta(minutes=30), errors=errors)
    cut = int((NOW + timedelta(minutes=30) - FC.WINDOW).timestamp() * 1000)
    assert errors and errors[0].startswith("funding AUSDT") and out["AUSDT"].height == sum(t >= cut for t, _ in data["AUSDT"])


def frame(rows: list[tuple[int, float]]) -> pl.DataFrame:
    ev = [datetime.fromtimestamp(t / 1000, UTC) for t, _ in rows]
    return pl.DataFrame({"event_ts": ev, "rate": [r for _, r in rows], "known_ts": [e + timedelta(seconds=2) for e in ev]}).with_columns(
        pl.col("event_ts", "known_ts").cast(US))


def test_ann_pct_7d_is_the_calendar_sum_across_an_interval_switch():
    switch = NOW - timedelta(days=3)
    rows = [(t, 5e-4) for t, _ in series(NOW - timedelta(days=60), switch, 1.0)]  # 1 h prints of 5 bp until 3 days ago
    rows += [(t, 5e-4) for t, _ in series(switch, NOW, 4.0)]                    # then 4 h prints of 5 bp
    f = frame(rows)
    st = X.funding_stats(f, NOW, interval_h=4.0)
    in7 = [r for t, r in rows if t > int((NOW - timedelta(days=7)).timestamp() * 1000)]
    assert st["ann_pct_7d"] == pytest.approx(100 * sum(in7) * 365 / 7, abs=0.06)
    old = 100 * float(np.mean(in7)) * (24 / 4.0) * 365                        # the old read-out: mean x current interval
    assert len(in7) == 4 * 24 + 18 and old < 0.4 * st["ann_pct_7d"]            # it understated this switch (1 h -> 4 h)
    # without a switch the calendar sum equals the old interval annualisation (8 h, 21 prints in 7 days)
    f8 = frame([(t, 2e-4) for t, _ in series(NOW - timedelta(days=60), NOW, 8.0)])
    st8 = X.funding_stats(f8, NOW, interval_h=8.0)
    assert st8["ann_pct_7d"] == pytest.approx(100 * 2e-4 * 3 * 365, abs=0.06) == pytest.approx(st8["ann_pct_last"], abs=0.06)
    # a contract younger than 7 days has no 7-day run-rate (a partial sum would read low)
    fy = frame([(t, 2e-4) for t, _ in series(NOW - timedelta(days=3), NOW, 8.0)])
    assert X.funding_stats(fy, NOW, interval_h=8.0)["ann_pct_7d"] is None


def test_decay_cost_matches_readaud_formula():
    from ai_trader.research.readaud import fread

    assert X.FUNDING_PHI_8H == fread.PHI_8H == 0.85
    # fread.origin_features decay7 on a regular 8 h series equals decay_cost(hours=168) with mu = the 90-day window mean
    ts = np.array([t for t, _ in series(NOW - timedelta(days=120), NOW + timedelta(days=8), 8.0)], np.int64)
    rng = np.random.default_rng(3)
    r = 1e-4 + 2e-4 * rng.standard_normal(len(ts))
    i = int(np.searchsorted(ts, int(NOW.timestamp() * 1000))) - 1
    feats = fread.origin_features(ts, r, np.array([i]), realised=True)
    lo = np.searchsorted(ts, ts[i] - fread.WIN90, "right")
    assert X.decay_cost(r[i], float(np.mean(r[lo:i + 1])), 8.0, 168.0) == pytest.approx(feats["decay7"][0], rel=1e-12)
    # 24 h at 8 h: three settlements
    last, mu = 1e-3, 1e-4
    exp = sum(mu + 0.85 ** j * (last - mu) for j in (1, 2, 3))
    assert X.decay_cost(last, mu, 8.0, 24.0) == pytest.approx(exp, rel=1e-12)
    f = frame([(t, 1e-4) for t, _ in series(NOW - timedelta(days=60), NOW - timedelta(hours=9), 8.0)] + [(int((NOW - timedelta(hours=1)).timestamp() * 1000), 1e-3)])
    st = X.funding_stats(f, NOW, interval_h=8.0)
    mu_w = float(f.filter(pl.col("event_ts") > NOW - X.FUNDING_WINDOW)["rate"].mean())
    assert st["decay_24h_pct"] == pytest.approx(100 * X.decay_cost(1e-3, mu_w, 8.0, 24.0), abs=1e-4)
    assert st["ann_pct_decay_24h"] < st["ann_pct_last"] and math.isclose(st["ann_pct_decay_24h"], st["decay_24h_pct"] * 365, abs_tol=0.1)
