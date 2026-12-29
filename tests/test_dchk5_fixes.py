"""DESKFIX-2: the safe-to-fix-now display fixes from DCHK5 (research/reports/dchk5_2026-12-29.md section 3).

D-SECT-2 (desk sector = sectors + overrides, as the live engine), D-SECT-4 (LINK 'oracle' in the session cluster),
D-CAL-3 (NYSE / CME holiday table in the printed catalysts), D-FLD-1 (BTC field line age and anchor offset).
All offline: config/sectors.yaml is the only repo file read; everything else is synthetic."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from ai_trader.desk import challenge as C
from ai_trader.desk import geometry as G
from ai_trader.desk import news as N
from ai_trader.desk import xs as X

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")


# ---------------------------------------------------------------- D-SECT-2 / D-SECT-4

def test_load_sectors_applies_overrides(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "sectors.yaml").write_text(yaml.safe_dump(
        {"sectors": {"BTCUSDT": "meme", "WLDUSDT": "l1", "SOLUSDT": "l1"}, "overrides": {"BTCUSDT": "btc", "WLDUSDT": "ai", "XAUTUSDT": "gold"}}),
        encoding="utf-8")
    m = X.load_sectors(tmp_path)
    assert m == {"BTCUSDT": "btc", "WLDUSDT": "ai", "SOLUSDT": "l1", "XAUTUSDT": "gold"}
    assert X.sector_of("WLDUSDT", {}, None, m) == "ai"
    assert X.load_sectors(tmp_path / "missing") == {}


def test_load_sectors_matches_live_rule_on_repo_config():
    doc = yaml.safe_load((ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))
    m = X.load_sectors(ROOT)
    # crates/atx/src/live.rs sectors(): insert sectors, then overrides (the later insert wins)
    for s, lab in (doc.get("overrides") or {}).items():
        assert m[s] == lab
    for s, lab in (doc.get("sectors") or {}).items():
        if s not in (doc.get("overrides") or {}):
            assert m[s] == lab


def test_session_cluster_link_matches_live_map():
    from ai_trader.agent.session import CLUSTER

    doc = yaml.safe_load((ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))
    live = {**(doc.get("sectors") or {}), **(doc.get("overrides") or {})}
    assert CLUSTER["LINKUSDT"] == live["LINKUSDT"] == "oracle"


# ---------------------------------------------------------------- D-CAL-3

def _sweep(lo: datetime, hi: datetime) -> list[dict]:
    seen: dict[str, dict] = {}
    t = lo
    while t < hi:
        for e in C.tradfi_schedule(t, 72) + N.recurring_events(t, 72):
            seen.setdefault(e["ts"] + e["name"], e)
        t += timedelta(hours=1)
    return sorted(seen.values(), key=lambda e: e["ts"])


def _et(e: dict) -> datetime:
    return datetime.fromisoformat(e["ts"]).astimezone(ET)


def test_holiday_table_matches_seasonality_list():
    from ai_trader.features.seasonality import NYSE_HOLIDAYS

    assert {d for d in NYSE_HOLIDAYS if d.year in N.HOLIDAY_YEARS} == set(N.NYSE_CLOSED)
    assert all(d.weekday() < 5 for d in N.NYSE_CLOSED | N.NYSE_EARLY_CLOSE)
    assert N.CME_CLOSED <= N.NYSE_CLOSED
    assert not N.nyse_closed(date(2027, 12, 31))          # New Year's 2028 is a Saturday: not observed
    assert N.nyse_close_et(date(2026, 12, 24)) == (13, 0) and N.nyse_close_et(date(2026, 12, 25)) is None
    assert N.prev_nyse_session(date(2027, 1, 19)) == date(2027, 1, 15)


def test_no_print_on_closures_and_early_close():
    ev = _sweep(datetime(2026, 12, 20, tzinfo=UTC), datetime(2027, 1, 25, tzinfo=UTC))
    for e in ev:
        d, n = _et(e).date(), e["name"]
        if d in (date(2026, 12, 25), date(2027, 1, 1)):
            assert not any(k in n for k in ("US cash weekend close", "NYMEX weekend close", "NYSE cash", "Baker Hughes", "options expiry",
                                            "CME weekly close", "CME daily break")), (e["ts"], n)
        if d == date(2027, 1, 18):
            assert "NYSE cash" not in n, n
        if d in (date(2026, 12, 24), date(2026, 12, 31)):
            assert "CME daily break" not in n, n
        if d == date(2026, 12, 24) and "NYSE cash" in n:
            assert "16:00" not in n, n
    by = {(_et(e).strftime("%Y-%m-%d %H:%M"), e["name"].split(" (")[0]) for e in ev}
    assert ("2026-12-24 13:00", "NYSE cash early close 13:00 ET") in by
    assert ("2026-12-24 13:00", "US cash weekend close") in by           # Friday closure: the weekend starts at Thursday's early close
    assert ("2026-12-31 16:00", "US cash weekend close") in by
    assert ("2026-12-24 13:00", "Baker Hughes rig count") in by
    assert any(k[0].startswith("2026-12-25") and "NYSE holiday closure" in k[1] for k in by)


def test_mlk_week_oil_reports_slip_one_day():
    ev = _sweep(datetime(2027, 1, 12, tzinfo=UTC), datetime(2027, 1, 23, tzinfo=UTC))
    api = [_et(e) for e in ev if e["name"].startswith("API weekly")]
    eia = [_et(e) for e in ev if e["name"].startswith("EIA Weekly")]
    assert [t.strftime("%a %H:%M") for t in api if date(2027, 1, 18) <= t.date() <= date(2027, 1, 22)] == ["Wed 16:30"]
    assert [t.strftime("%a %H:%M") for t in eia if date(2027, 1, 18) <= t.date() <= date(2027, 1, 22)] == ["Thu 11:00"]
    fri = [e["name"] for e in ev if _et(e).date() == date(2027, 1, 15) and e["name"].startswith("US cash weekend close")]
    assert fri and "until Tue 09:30 ET" in fri[0]


def test_ordinary_week_unchanged():
    ev = C.tradfi_schedule(datetime(2026, 12, 8, 12, 0, tzinfo=UTC), 96)    # Tue 12-08 .. Sat 12-12: no holiday
    names = [(_et(e).strftime("%a %H:%M"), e["name"]) for e in ev]
    assert ("Tue 16:30", "API weekly crude inventories") in names
    assert ("Wed 10:30", "EIA Weekly Petroleum Status Report") in names
    assert ("Fri 13:00", "Baker Hughes rig count") in names
    assert any(n.startswith("US cash weekend close") and "until Mon" in n and t == "Fri 16:00" for t, n in names)
    rec = N.recurring_events(datetime(2026, 12, 8, 12, 0, tzinfo=UTC), 24)
    assert any(e["name"] == "NYSE cash close 16:00 ET" for e in rec) and any(e["name"] == "NYSE cash open 09:30 ET" for e in rec)


def test_juneteenth_opex_moves_to_thursday():
    ev = C.tradfi_schedule(datetime(2026, 6, 17, 12, 0, tzinfo=UTC), 72)
    opx = [e for e in ev if "options expiry" in e["name"]]
    assert len(opx) == 1 and _et(opx[0]).strftime("%Y-%m-%d %H:%M") == "2026-06-18 16:00" and "quad witching" in opx[0]["name"]


def test_dchk5_reference_rules_after_fix():
    """DCHK5's registered R1-R3 checker over Dec 2026 - Jan 2027: 19 violations before the fix. The one row left is
    the checker's time-blind R2 clause ('US cash weekend close' on 12-24), which now prints at the correct 13:00 ET."""
    from ai_trader.research.dchk5 import cal

    viol = []
    for e in _sweep(datetime(2026, 12, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC)):
        viol += [(e["ts"], e["name"], r) for r in cal._ref_violations(e)]
    assert len(viol) == 1
    ts, name, rule = viol[0]
    assert rule.startswith("R2") and name.startswith("US cash weekend close") and _et({"ts": ts}).strftime("%m-%d %H:%M") == "12-24 13:00"


# ---------------------------------------------------------------- D-FLD-1

def _write_line(d: Path, as_of: datetime, close: float) -> None:
    d.mkdir(parents=True, exist_ok=True)
    ln = {"id": f"nn-{as_of:%Y%m%dT%H%M}", "as_of": as_of.isoformat(), "close": close,
          "field": {"close": close, "cell": "calm_up", "horizons": {
              "1h": {"p_touch": {"+1%": 0.2, "-1%": 0.18}, "quantiles_pct": {"q05": -0.8, "q95": 0.9}},
              "4h": {"p_touch": {"+1%": 0.5, "-1%": 0.45, "+2%": 0.2, "-2%": 0.18}, "quantiles_pct": {"q05": -1.6, "q95": 1.7}}}}}
    with (d / f"{as_of.date().isoformat()}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(ln) + "\n")


def test_field_card_age_and_anchor(tmp_path):
    t0 = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    _write_line(tmp_path, t0, 100_000.0)
    _write_line(tmp_path, t0 + timedelta(hours=2), 999_999.0)     # after as_of: never used
    as_of = t0 + timedelta(minutes=36)
    f = G.field_card(tmp_path, as_of, price=100_100.0)
    assert f["line_as_of"] == t0.isoformat() and f["line_age_min"] == 36.0
    assert f["close"] == 100_000.0 and abs(f["anchor_off_pct"] - 0.1) < 0.001 and f["stale"] == []
    h4 = f["horizons"]["4h"]
    assert h4["touch_prices"]["+1%"] == 101_000.0                  # still anchored on the line's close (what p_touch means)
    assert abs(h4["touch_dist_now_pct"]["+1%"] - 100 * __import__("math").log(101_000 / 100_100)) < 0.01
    # stale line, drifted anchor
    g = G.field_card(tmp_path, t0 + timedelta(minutes=90), price=101_000.0)
    assert len(g["stale"]) == 2 and "90 min" in g["stale"][0] and "+1.00%" in g["stale"][1]
    # no price: unchanged keys, no offset
    h = G.field_card(tmp_path, as_of)
    assert h["anchor_off_pct"] is None and "touch_dist_now_pct" not in h["horizons"]["1h"] and h["line_age_min"] == 36.0


def test_geometry_digest_prints_field_age(tmp_path):
    from ai_trader.desk import snapshot as SN

    t0 = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    _write_line(tmp_path, t0, 100_000.0)
    f = G.field_card(tmp_path, t0 + timedelta(minutes=80), price=100_800.0)
    g = {"as_of": (t0 + timedelta(minutes=80)).isoformat(), "note": "n", "tokens": [], "btc_field": f}
    line = next(x for x in SN.digest_geometry(g) if x.startswith("BTC field"))
    assert "as of 08:00Z" in line and "80 min old" in line and "anchor 100,000 (+0.80% vs now)" in line and "STALE" in line
