"""D-CAL-1..3: the release table, NYSE holidays vs the TradFi weekend rule, and the challenge card's recurring catalysts."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ai_trader.research.dchk5 import common as C

ROOT = C.ROOT
ET = ZoneInfo("America/New_York")
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
EXPECT_ET = {"cpi": (8, 30), "nfp": (8, 30), "fomc": (14, 0)}
# NYSE full-day closures 2025-2026 (rule-derived; registered list)
NYSE_CLOSED = [date(2025, 1, 1), date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18), date(2025, 5, 26), date(2025, 6, 19),
               date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27), date(2025, 12, 25), date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16),
               date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25)]


def _btc_bars(lo: datetime, hi: datetime, freq: str = "5m") -> pl.DataFrame:
    """DEVIATION (disclosed): the registered Binance BTCUSDT 1m bars are not in the lake (Binance 1m holds ETHUSDT only,
    to 2026-07-31), so the spike check uses Bybit BTCUSDT 5m last bars (Lake.read_asof)."""
    from ai_trader.research.readaud import common as RC

    return RC.lake().read_asof("bars", datetime(2026, 12, 29, 9, tzinfo=UTC), symbols=["BTCUSDT"], start=lo,
                               filters={"venue": "bybit", "price_type": "last", "freq": freq},
                               columns=["symbol", "event_ts", "volume"]).filter(pl.col("event_ts") < hi).sort("event_ts")


def d_cal_1() -> dict:
    e = pl.read_parquet(EVENTS).filter(pl.col("kind").is_in(list(EXPECT_ET)))
    off, known_bad = [], []
    for r in e.iter_rows(named=True):
        t = r["scheduled_ts"].astimezone(ET)
        if (t.hour, t.minute) != EXPECT_ET[r["kind"]]:
            off.append({"kind": r["kind"], "name": r["name"], "utc": r["scheduled_ts"], "et": t.strftime("%Y-%m-%d %H:%M")})
        if r["schedule_known_ts"] is None or r["schedule_known_ts"] >= r["scheduled_ts"]:
            known_bad.append({"kind": r["kind"], "utc": r["scheduled_ts"]})
    last = {k: e.filter(pl.col("kind") == k)["scheduled_ts"].max() for k in EXPECT_ET}
    short = [k for k, v in last.items() if v < datetime(2027, 12, 1, tzinfo=UTC)]
    # 2026-H2 releases: BTC 1m volume at the scheduled minute vs the median of the previous 60 minutes
    h2 = e.filter((pl.col("scheduled_ts") >= datetime(2026, 7, 1, tzinfo=UTC)) & (pl.col("scheduled_ts") <= datetime(2026, 12, 29, tzinfo=UTC))).sort("scheduled_ts")
    b = _btc_bars(datetime(2026, 6, 30, tzinfo=UTC), datetime(2026, 12, 30, tzinfo=UTC))
    spikes = []
    if b.height:
        ts = b["event_ts"].dt.epoch("ms").to_numpy()
        vol = b["volume"].to_numpy().astype(float)
        b1 = _btc_bars(datetime(2026, 6, 29, tzinfo=UTC), datetime(2026, 12, 30, tzinfo=UTC), "1h")
        ts1, v1 = b1["event_ts"].dt.epoch("ms").to_numpy(), b1["volume"].to_numpy().astype(float)
        for r in h2.iter_rows(named=True):
            t = C.ms(r["scheduled_ts"])
            j = int(np.searchsorted(ts, t))
            if j >= len(ts) or ts[j] != t:
                # fallback: the Bybit 1h bar holding the release vs the median of the previous 24 hours
                h = t // 3_600_000 * 3_600_000
                k = int(np.searchsorted(ts1, h))
                if k < len(ts1) and ts1[k] == h:
                    p24 = v1[(ts1 >= h - 24 * 3_600_000) & (ts1 < h)]
                    rr = float(v1[k] / np.median(p24)) if len(p24) >= 12 and np.median(p24) > 0 else None
                    spikes.append({"kind": r["kind"], "utc": r["scheduled_ts"], "bars": "bybit 1h (no 5m bar)", "ratio": rr, "flag": rr is not None and rr < 2})
                else:
                    spikes.append({"kind": r["kind"], "utc": r["scheduled_ts"], "status": "no 5m or 1h bar"})
                continue
            prev = vol[(ts >= t - 60 * 60_000) & (ts < t)]
            ratio = float(vol[j] / np.median(prev)) if len(prev) >= 6 and np.median(prev) > 0 else None
            best = max(range(max(0, j - 3), min(len(ts), j + 4)), key=lambda i: vol[i])
            spikes.append({"kind": r["kind"], "utc": r["scheduled_ts"], "bars": "bybit 5m", "ratio": ratio,
                           "peak_offset_min": int((ts[best] - t) // 60_000), "flag": ratio is not None and ratio < 2})
    flagged = [s for s in spikes if s.get("flag")]
    nob = [s for s in spikes if s.get("status")]
    bad = bool(off or known_bad or short)
    return {"result": "mismatch" if bad else "match", "bug": bad, "deviation": "spike check on Bybit BTCUSDT 5m bars (Binance BTC 1m not in the lake)", "rows_by_kind": {k: int(e.filter(pl.col("kind") == k).height) for k in EXPECT_ET},
            "off_et_time": off, "known_not_before_scheduled": known_bad, "last_scheduled": last, "coverage_short": short,
            "h2_releases": h2.height, "h2_with_bar": len(spikes) - len(nob), "h2_no_bar": len(nob),
            "spike_ratio_median": float(np.median([s["ratio"] for s in spikes if s.get("ratio")])) if any(s.get("ratio") for s in spikes) else None,
            "soft_flags_ratio_lt_2": flagged, "spikes": spikes}


def d_cal_2() -> dict:
    from ai_trader.research.calendar import add_calendar

    hrs = []
    for d in NYSE_CLOSED:
        for h in range(24):
            hrs.append(datetime(d.year, d.month, d.day, h, tzinfo=ET).astimezone(UTC))
    f = add_calendar(pl.DataFrame({"event_ts": hrs}).with_columns(pl.col("event_ts").dt.cast_time_unit("us")))
    wk_col = next(c for c in f.columns if "weekend" in c.lower())
    nyse_col = next((c for c in f.columns if c.lower().startswith("nyse")), None)
    f = f.with_columns(pl.col("event_ts").dt.convert_time_zone("America/New_York").dt.date().alias("et_date"))
    by_day = f.group_by("et_date").agg(pl.col(wk_col).sum().alias("weekend_hours"), (pl.col(nyse_col).sum() if nyse_col else pl.lit(None)).alias("nyse_open_hours"))
    weekday_closures = [d for d in NYSE_CLOSED if d.weekday() < 5]
    unblocked = by_day.filter(pl.col("weekend_hours") == 0).height
    # TradFi candidates and takes in the paper sessions on those days
    days = set(NYSE_CLOSED)
    tf_c, tf_take, sess = 0, 0, []
    for sd in C.session_dirs():
        m = C.read_json(sd / "session.json") or {}
        a = m.get("as_of")
        if not a:
            continue
        dd = datetime.fromisoformat(a.replace("Z", "+00:00")).astimezone(ET).date()
        if dd not in days:
            continue
        cands = C.read_json(sd / "candidates.json") or []
        dec = (C.read_json(sd / "decisions.json") or {}).get("decisions", [])
        tfc = [c for c in cands if isinstance(c, dict) and c.get("asset_class") not in (None, "crypto")]
        ids = {c.get("id") for c in tfc}
        tk = [d for d in dec if d.get("action") == "take" and d.get("candidate_id") in ids]
        tf_c += len(tfc)
        tf_take += len(tk)
        sess.append({"session": sd.name, "et_date": dd, "tradfi_candidates": len(tfc), "tradfi_unblocked": sum(not c.get("blocked") for c in tfc), "tradfi_takes": len(tk)})
    from ai_trader.research.dchk5.sect import risk_decisions

    live_tf = []
    for x in risk_decisions():
        d = x.get("decision") if isinstance(x.get("decision"), dict) else {}
        it = x.get("intent") or {}
        ts = x.get("ts")
        if not ts or not d.get("symbol"):
            continue
        dd = datetime.fromisoformat(ts).astimezone(ET).date()
        if dd in days and (it.get("asset_class") not in (None, "crypto") or d.get("symbol") in ("TSLAUSDT", "QQQUSDT", "SPYUSDT", "NVDAUSDT", "AAPLUSDT")):
            live_tf.append({"ts": ts, "symbol": d.get("symbol"), "decision": d.get("decision")})
    return {"result": "gap", "bug": False, "closures": len(NYSE_CLOSED), "live_tradfi_decisions_on_closures": live_tf, "weekday_closures": len(weekday_closures),
            "closure_days_with_no_weekend_hour": unblocked, "nyse_open_hours_flagged_on_closures": int(by_day["nyse_open_hours"].sum()) if nyse_col else None,
            "calendar_columns_used": [wk_col, nyse_col], "sessions_on_closures": sess, "tradfi_candidates_on_closures": tf_c, "tradfi_takes_on_closures": tf_take}


def _ref_violations(ev: dict) -> list[str]:
    """R1-R4 of the D-CAL-3 registration for one printed event {ts, name}."""
    t = datetime.fromisoformat(ev["ts"])
    et = t.astimezone(ET)
    d = et.date()
    n = ev["name"]
    v = []
    full = {date(2026, 12, 25), date(2027, 1, 1)}
    if d in full and any(k in n for k in ("US cash weekend close", "NYMEX weekend close", "NYSE cash", "Baker Hughes", "options expiry")):
        v.append("R1: printed on a NYSE / CME full-closure day")
    if d == date(2027, 1, 18) and "NYSE cash" in n:
        v.append("R1: NYSE closed (MLK day)")
    if d == date(2026, 12, 24) and ("US cash weekend close" in n or "NYSE cash close 16:00" in n):
        v.append("R2: NYSE early close 13:00 ET on 2026-12-24")
    if d == date(2027, 1, 19) and "API weekly" in n:
        v.append("R3: API moves to Wednesday in the MLK week")
    if d == date(2027, 1, 20) and "EIA Weekly" in n:
        v.append("R3: EIA moves to Thursday in the MLK week")
    if "CME weekly close" in n and d in full:
        v.append("R1: CME closed (no Friday session to close)")
    if "CME daily break" in n and d in {date(2026, 12, 24), date(2026, 12, 31)}:
        v.append("R2: CME early halt on the holiday eve (no regular 16:00 CT break)")
    if "CME Globex reopen" in n and d in {date(2026, 12, 27), date(2027, 1, 3)}:
        pass  # Sunday reopen holds after Friday holidays
    return v


def d_cal_3() -> dict:
    from ai_trader.desk.challenge import tradfi_schedule
    from ai_trader.desk.news import recurring_events

    seen: dict[str, dict] = {}
    t = datetime(2026, 12, 1, tzinfo=UTC)
    while t < datetime(2027, 2, 1, tzinfo=UTC):
        for e in tradfi_schedule(t, 72):
            seen.setdefault(e["ts"] + e["name"], {**e, "src": "challenge.tradfi_schedule"})
        for e in recurring_events(t, 72):
            seen.setdefault(e["ts"] + e["name"], {**e, "src": "news.recurring_events"})
        t += timedelta(hours=1)
    ev = sorted(seen.values(), key=lambda e: e["ts"])
    ev = [e for e in ev if datetime.fromisoformat(e["ts"]) < datetime(2027, 2, 1, tzinfo=UTC)]
    viol = []
    for e in ev:
        for r in _ref_violations(e):
            viol.append({"ts": e["ts"], "et": datetime.fromisoformat(e["ts"]).astimezone(ET).strftime("%a %Y-%m-%d %H:%M"), "name": e["name"][:90], "src": e["src"], "rule": r})
    # R3 / R4 omissions (events the schedule should print but does not)
    names = {(datetime.fromisoformat(e["ts"]).astimezone(ET).date(), e["name"].split(" (")[0][:30]) for e in ev}
    omissions = []
    if (date(2027, 1, 20), "API weekly crude inventories") not in names:
        omissions.append("R3: no API print on Wed 2027-01-20 (MLK week shift)")
    if (date(2027, 1, 21), "EIA Weekly Petroleum Status Re") not in names:
        omissions.append("R3: no EIA print on Thu 2027-01-21 (MLK week shift)")
    omissions.append("R4: neither function prints CME Bitcoin futures expiries (the Dec 2026 expiry moves to Thu 2026-12-24); not a printed error")
    deribit = [e for e in ev if "Deribit" in e["name"] and ("quarterly" in e["name"] or "monthly" in e["name"])]
    return {"result": "mismatch" if viol else "match", "bug": bool(viol), "events_printed": len(ev), "violations": len(viol),
            "by_rule": dict(Counter(v["rule"].split(":")[0] for v in viol)), "violation_rows": viol, "omissions": omissions,
            "deribit_month_quarter_expiries": [(e["ts"], e["name"]) for e in deribit],
            "reference": "rule-derived (registered R1-R4), no download"}
