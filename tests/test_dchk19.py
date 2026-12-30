"""Offline tests for the DCHK19 part 1 exact checks (no lake, no network, no event log, no shared-file writes)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ai_trader.research.dchk19 import common as C
from ai_trader.research.dchk19 import gap as G
from ai_trader.research.dchk19 import harcard as H
from ai_trader.research.dchk19 import opthist as O
from ai_trader.research.dchk19 import rl1d as R

UTC = timezone.utc


def _slot(tmp_path, as_of: datetime, v3_age=30.0, geo_age=30.0, flow_lag_s=200, funding_age_h=1.0, feeds=True, v3_null=False):
    s = tmp_path / as_of.strftime("%Y-%m-%d") / as_of.strftime("%H%M")
    s.mkdir(parents=True)
    iso = lambda m: (as_of - timedelta(minutes=m)).isoformat()
    (s / "index.json").write_text(json.dumps({"as_of": as_of.isoformat(), "errors": []}))
    v3 = None if v3_null else {"line_as_of": iso(v3_age)}
    (s / "xs.json").write_text(json.dumps({"v3": v3, "tokens": [{"symbol": "BTCUSDT", "funding": {"last_ts": iso(60 * funding_age_h), "interval_h": 8.0}}]}))
    (s / "tape.json").write_text(json.dumps({"tokens": [{"symbol": "BTCUSDT", "flow": {"status": "ok", "last_candle": iso(flow_lag_s / 60)}}]}))
    (s / "geometry.json").write_text(json.dumps({"btc_field": {"line_as_of": iso(geo_age)}}))
    if feeds:
        (s / "feeds.json").write_text(json.dumps({"as_of": as_of.isoformat(), "loops": [
            {"name": "xs_v4", "cadence_s": 3600, "state": "OK", "outputs": [{"age_s": 400, "cadence_s": 3600}]},
            {"name": "tape", "cadence_s": None, "state": "OK", "outputs": [{"age_s": 5, "cadence_s": 600}]},
            {"name": "fundx_feed", "state": "AMBER", "outputs": [{"age_s": 10, "cadence_s": 86400}]}]}))
    return s


def test_slot_status_fresh_and_stale(tmp_path):
    t = datetime(2026, 12, 21, 10, 9, tzinfo=UTC)
    r = G.slot_status(_slot(tmp_path, t))
    assert all(r[k]["state"] == "fresh" for k in ("xs_v3", "xs_v4", "tape", "feeds", "funding", "geometry"))
    assert r["feeds"]["amber"] == ["fundx_feed"]
    r2 = G.slot_status(_slot(tmp_path, t + timedelta(minutes=30), v3_age=121, geo_age=200, flow_lag_s=1300, funding_age_h=17, feeds=False))
    assert r2["xs_v3"]["state"] == "stale" and r2["geometry"]["state"] == "stale" and r2["tape"]["state"] == "stale"
    assert r2["funding"]["state"] == "stale"                     # 17 h > 2 x 8 h
    assert r2["xs_v4"]["state"] == "unobserved" and r2["feeds"]["state"] == "unobserved"
    r3 = G.slot_status(_slot(tmp_path, t + timedelta(minutes=60), v3_null=True))
    assert r3["xs_v3"]["state"] == "stale" and r3["xs_v3"]["why"]


def test_runs_and_overlap():
    t0 = datetime(2026, 12, 21, tzinfo=UTC)
    rows = [{"as_of": (t0 + timedelta(minutes=30 * i)).isoformat(), "p": {"state": s}} for i, s in enumerate("FSSSFSUS")]
    rows = [{**r, "p": {"state": {"F": "fresh", "S": "stale", "U": "unobserved"}[r["p"]["state"]]}} for r in rows]
    rr = G.runs(rows, "p")
    assert [r["slots"] for r in rr] == [3, 1, 1]
    assert rr[0]["hours"] == 1.5
    ivs = [{"a": t0, "b": t0 + timedelta(hours=1)}, {"a": t0 + timedelta(minutes=30), "b": t0 + timedelta(hours=2)}]
    assert G._overlap(t0, t0 + timedelta(hours=4), ivs) == 2 * 3600       # union, not the sum
    ev = [{"k": "pt1", "t": "2026-12-08T20:36:14Z", "a": "2026-12-08T18:03:03Z", "b": "2026-12-08T20:36:11Z"},
          {"k": "kp506", "t": "2026-12-08T10:00:00Z"}, {"k": "kp507", "t": "2026-12-08T10:30:00Z"},
          {"k": "el6006", "t": "2026-12-18T01:31:53Z"}, {"k": "el6005", "t": "2026-12-18T01:32:26Z"}]
    kinds = sorted(i["kind"] for i in G.intervals(ev, []))
    assert kinds == ["shutdown", "sleep", "standby"]


def test_harcard_parsers():
    cards = ("BTCUSDT 48,870.1000  Wed 15:00 UTC  R5 balanced range\n  vol: risk σ/h 0.44%, risk σ/4h 0.98%, central σ/h 0.45% (m 0.70), HAR day 2.50%\n"
             "\nNEWUSDT 1.0  Wed 15:00 UTC  R5\n  vol: risk σ/h 1.0%, HAR day nan%\n")
    assert H.parse_cards(cards) == {"BTCUSDT": "2.50", "NEWUSDT": "nan"}
    pk = "- ETHUSDT 1,577.09 | bar 2026-12-30T15:00 | cell R5\n- vol: risk sigma/4h 1.18% (trend stops, R-VOL-2) | HAR day 2.73% (R-VOL-20)\n"
    assert H.parse_packet(pk) == {"ETHUSDT": "2.73"}


def test_rl1d_classify():
    own = R.classify({"file": "research/reports/dchk18_2026-12-30.md", "line": 1, "text": "daily R9 0.159 / 0.113 -> 0.192 / 0.300"})
    assert own["class"].startswith("the defect")
    inh = R.classify({"file": "research/rules.yaml", "line": 385, "text": "a 1h R9 is a daily R9 only 11-16 % of the time (D-RL-RULE-8)"})
    assert inh["class"] == "inherits a daily-frame figure" and inh["corrected"] == ["19-30 % (0.192 IS / 0.300 HO)"]
    other = R.classify({"file": "research/reports/sighar_premise_2026-12-30.md", "line": 92, "text": "false-contradiction rate was 11-16 %."})
    assert other["class"].startswith("same digits")
    diary = R.classify({"file": "research/diary/2026-12-29.md", "line": 3, "text": "daily cell 11-16 %"})
    assert diary["class"].startswith("diary")


def test_opthist_on_synthetic_file(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    hours = [datetime(2020, 2, 1, h, tzinfo=UTC) for h in range(24)] + [datetime(2020, 2, 3, 5, tzinfo=UTC)]
    n = len(hours)
    t = pa.table({"instrument": ["BTC-7FEB20-9000-C"] * n, "expiry": pa.array([datetime(2020, 2, 7).date()] * n, pa.date32()),
                  "n": pa.array([2] * n, pa.uint32()), "n_block": pa.array([0] * (n - 1) + [1], pa.uint32()),
                  "hour": pa.array(hours, pa.timestamp("ms", tz="UTC")), "last_iv": [50.0] * (n - 1) + [None], "last_mark": [0.01] * n})
    p = tmp_path / "btc_2020-02.parquet"
    pq.write_table(t, p)
    before = p.read_bytes()
    s = O.file_stats(p, "2020-02", "2020-02-29")
    assert p.read_bytes() == before                     # read only
    assert s["rows"] == 25 and s["trades"] == 50 and s["n_block"] == 1
    assert s["hours_expected"] == 29 * 24 and s["hours_empty"] == 29 * 24 - 25
    assert s["days_empty"] == 27 and s["dup_instrument_hour"] == 0 and s["rows_outside_month"] == 0
    assert s["per_day_expiries_instruments_rows_hours"][0] == [1, 1, 24, 24]
    assert abs(s["null_last_iv_share"] - 1 / 25) < 1e-9
    assert O.longest_run(np.array([0, 1, 1, 0, 1, 1, 1], bool)) == 3
    assert O.months("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_guard_refuses_protected_paths():
    for bad in (C.ROOT / "data" / "lake" / "x.json", C.ROOT / "research" / "desk" / "x.json", C.ROOT / "data" / "research" / "options" / "x.json",
                C.ROOT / "data" / "research" / "options_eth" / "x.json", C.ROOT / "research" / "x.json"):
        with pytest.raises(PermissionError):
            C.guard(bad)
    assert C.guard(C.OUT / "t.json").name == "t.json"
