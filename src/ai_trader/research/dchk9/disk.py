"""D-DISK-1 (free-disk trajectory and floors), D-GX-1 (GX option days reachable), D-OPT-1 (deribit_rec retention / cache).

Free disk comes from deribit_rec's flush lines (free_gb, decimal GB, the whole C: volume). Rates: the slope of the
hourly series over the last 4 days excluding hourly steps of more than 1 GB (registered), and the writer sum (bytes of
files per UTC mtime day over the last 7 complete days) as a check."""

from __future__ import annotations

import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.dchk9 import common as C

FLUSH = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\.\d+Z\s+INFO flush .*free_gb=([0-9.]+)")
LEVELS = {"gx_restart_22.02": 21_500_000 * 1024 / 1e9, "gx_stop_20.99": 20_500_000 * 1024 / 1e9, "deribit_stoptail_20.0": 20.0}
END = datetime(2027, 2, 15, tzinfo=UTC)


# ----------------------------------------------------------------------------------------------------------- inputs
def free_series() -> list[tuple[datetime, float]]:
    out = []
    for p in sorted((C.ROOT / "logs").glob("deribit_rec_*.log")):
        with p.open(encoding="utf-8", errors="replace") as f:
            for ln in f:
                m = FLUSH.match(ln)
                if m:
                    out.append((datetime.fromisoformat(m.group(1)).replace(tzinfo=UTC), float(m.group(2))))
    return sorted(out)


def hourly(series: list[tuple[datetime, float]]) -> list[tuple[datetime, float]]:
    last: dict[datetime, float] = {}
    for t, v in series:
        last[t.replace(minute=0, second=0, microsecond=0)] = v
    return sorted(last.items())


def gov_names_between(t0: datetime, t1: datetime) -> list[str]:
    a, b = t0.timestamp() - 3600, t1.timestamp() + 600
    names = Counter()
    for r in C.jsonl(C.ROOT / "data" / "run" / "governor.jsonl"):
        if r.get("event") == "start" and a <= float(r.get("ts", 0)) <= b:
            names[r.get("name")] += 1
    return [n for n, _ in names.most_common(6)]


def dir_bytes(p: Path) -> int:
    tot = 0
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                tot += os.stat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return tot


def mtime_day_bytes(p: Path, days: list[date]) -> dict[str, int]:
    want = {d.isoformat(): 0 for d in days}
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                st = os.stat(os.path.join(dp, f))
            except OSError:
                continue
            k = datetime.fromtimestamp(st.st_mtime, UTC).date().isoformat()
            if k in want:
                want[k] += st.st_size
    return want


def project(free_now: float, rate_gb_d: float, t_now: datetime, extra: dict[date, float]) -> dict[str, str | None]:
    """Date each level is first reached: free(t) = free_now - rate x days - cumulative scheduled extra volumes."""
    out = {}
    for name, lvl in LEVELS.items():
        f, d, hit = free_now, t_now, None
        for _ in range(400):
            d2 = d + timedelta(days=1)
            f -= rate_gb_d + extra.get(d2.date(), 0.0)
            if f < lvl:
                hit = d2.date().isoformat()
                break
            d = d2
        out[name] = hit
    return out


# ----------------------------------------------------------------------------------------------------------- D-DISK-1
def d_disk_1(now: datetime) -> dict:
    pre = [C.cited("config/settings.yaml", 207, 210, ["budget_gb: 50", "flow_3s_min_days: 14"]),
           C.cited("crates/atx/src/main.rs", 268, 269, ["min_free_gb", "20.0"]),
           C.cited("scripts/ops/desk_start.sh", 130, 130, ["20500000", "21500000"]),
           C.cited("src/ai_trader/research/stoptail/common.py", 71, 71, ["MIN_FREE_BYTES = 20e9"])]
    guards = {}
    for m in ("repl2b/pegf.py", "repl/as1f.py", "fwdrep/extract.py", "repl2b/common.py", "repl/common.py", "fwdrep/common.py"):
        src = C.origin_text(f"src/ai_trader/research/{m}")
        guards[m] = bool(re.search(r"disk_usage|MIN_FREE|free_gb|free disk", src))
    s = free_series()
    h = hourly(s)
    du = shutil.disk_usage(str(C.ROOT))
    free_now = du.free / 1e9
    # steps and slope
    steps, keep = [], []
    for (t0, v0), (t1, v1) in zip(h[:-1], h[1:], strict=False):
        dv = v1 - v0
        if abs(dv) > 1.0:
            steps.append({"from": t0.isoformat()[:16], "to": t1.isoformat()[:16], "delta_gb": round(dv, 2), "governor_jobs": gov_names_between(t0, t1)})
        elif t1 >= now - timedelta(days=4):
            keep.append((t0, t1, dv))
    span_d = sum((b - a).total_seconds() for a, b, _ in keep) / 86400
    slope = -sum(dv for _, _, dv in keep) / span_d if span_d > 0 else float("nan")       # GB per day consumed
    days_t = defaultdict(list)
    for t, v in h:
        days_t[t.date().isoformat()].append(v)
    daily = {k: {"first": round(v[0], 2), "last": round(v[-1], 2), "hours": len(v)} for k, v in sorted(days_t.items())}
    # writers
    lake = C.LAKE
    last7 = [(now - timedelta(days=k)).date() for k in range(7, 0, -1)]
    f3 = lake / "flow_3s" / "venue=bybit"
    f3_day = {}
    for cat in ("category=linear", "category=spot"):
        for dd in sorted((f3 / cat).glob("date=*")):
            f3_day[(cat, dd.name[5:])] = dir_bytes(dd)
    f3_by_day = defaultdict(int)
    for (_c, d), b in f3_day.items():
        f3_by_day[d] += b
    f3_rate = np.mean([f3_by_day.get(d.isoformat(), 0) for d in last7]) / 1e9
    lake_total = dir_bytes(lake) / 1e9
    f3_total = sum(f3_day.values()) / 1e9
    tmp = sum(os.path.getsize(os.path.join(dp, f)) for dp, _d, fn in os.walk(lake / "flow_3s") for f in fn if ".tmp" in f) / 1e9
    # archive overlap
    arch = C.ROOT / "data" / "archive" / "flow_3s" / "venue=bybit"
    a_days = {(cat.name, dd.name[5:]) for cat in arch.glob("category=*") for dd in cat.glob("date=*")}
    both = sorted(k for k in a_days if k in f3_day)
    both_bytes = sum(f3_day[k] for k in both) / 1e9
    arch_bytes = dir_bytes(C.ROOT / "data" / "archive") / 1e9
    writers = {"lake/flow_3s (by date dir)": round(f3_rate, 3)}
    wdirs = {"lake/flow_1m": lake / "flow_1m", "lake/other tables": None, "data/research/deribit_rec": C.ROOT / "data/research/deribit_rec",
             "data/research/gx/raw": C.ROOT / "data/research/gx/raw", "data/desk": C.ROOT / "data/desk", "research/desk": C.ROOT / "research/desk",
             "logs": C.ROOT / "logs", "data/journal": C.ROOT / "data/journal"}
    for k, p in wdirs.items():
        if p is None:
            tot = 0
            for t in lake.iterdir():
                if t.is_dir() and t.name not in ("flow_3s", "flow_1m"):
                    tot += sum(mtime_day_bytes(t, last7).values())
            writers[k] = round(tot / 7 / 1e9, 3)
        else:
            writers[k] = round(sum(mtime_day_bytes(p, last7).values()) / 7 / 1e9, 3)
    research_big = {}
    for sub in sorted((C.ROOT / "data" / "research").iterdir()):
        if not sub.is_dir() or sub.name in ("deribit_rec", "gx", "dchk9"):
            continue
        b = dir_bytes(sub)
        if b > 100e6:
            research_big[sub.name] = {"gb": round(b / 1e9, 2), "gb_per_day_mtime_7d": round(sum(mtime_day_bytes(sub, last7).values()) / 7 / 1e9, 3)}
    writers["data/research other (>100 MB dirs, mtime)"] = round(sum(v["gb_per_day_mtime_7d"] for v in research_big.values()), 3)
    wsum = sum(writers.values())
    # scheduled January volumes (registered): repl2b_pegf 1.6 GB over its 20 collected days from 01-01
    extra: dict[date, float] = {}
    for k in range(20):
        dd = date(2027, 1, 1) + timedelta(days=k)
        extra[dd] = extra.get(dd, 0.0) + 1.6 / 20
    vols = {"repl2b_pegf": "1.6 GB over 20 days from 2027-01-01 (docstring)", "repl_as1f": "not stated in its docstring; extract sizes unknown before 01-02 (not added)",
            "fwdrep_x": "not stated; not added", "stoptail_tape": "streams and deletes its raw dumps; keeps >= 20 GB (not added)"}
    p_slope = project(free_now, slope, now, extra)
    p_wsum = project(free_now, wsum, now, extra)
    # sensitivity (not registered): desk writers only (research outputs net zero), GX at its observed recording rate
    gx_rate = dir_bytes(C.ROOT / "data" / "research" / "gx" / "raw") / 1e9 / 14.0
    desk_keys = [k for k in writers if not k.startswith("data/research other")]
    desk_rate = sum(writers[k] for k in desk_keys) + gx_rate
    p_desk = project(free_now, desk_rate, now, extra)
    # reads fed by each stopping writer
    stops = {"deribit_rec": "deribit_stoptail_20.0", "stoptail_tape": "deribit_stoptail_20.0", "gx_rec": "gx_stop_20.99"}
    out = {"premise": C.premise(*pre), "cites": pre, "extractors_with_free_disk_guard": guards,
           "free_now_gb": round(free_now, 2), "volume_total_gb": round(du.total / 1e9, 1),
           "free_series": {"first": [s[0][0].isoformat()[:16], s[0][1]] if s else None, "last": [s[-1][0].isoformat()[:16], s[-1][1]] if s else None,
                           "hours": len(h)},
           "daily_free_gb": daily, "steps_gt_1gb_per_hour": steps,
           "slope_gb_per_day_last4d_ex_steps": round(slope, 3), "slope_hours_used": len(keep),
           "writers_gb_per_day": writers, "writer_sum_gb_per_day": round(wsum, 3), "data_research_dirs_gt_100mb": research_big,
           "lake_total_gb": round(lake_total, 2), "lake_budget_gb": 50, "flow_3s_gb": round(f3_total, 2), "flow_3s_tmp_gb": round(tmp, 2),
           "flow_3s_days": len(f3_by_day), "flow_3s_gb_per_day_last7": round(f3_rate, 3),
           "budget_reached_on_lake_growth_only": (now + timedelta(days=(50 - lake_total) / f3_rate)).date().isoformat() if f3_rate > 0 else None,
           "archive_gb": round(arch_bytes, 2), "archive_flow_3s_days": len(a_days), "days_in_archive_and_lake": len(both),
           "bytes_in_lake_duplicated_gb": round(both_bytes, 2),
           "scheduled_volumes": vols, "floor_dates_slope": p_slope, "floor_dates_writer_sum": p_wsum, "writer_floors": stops,
           "sensitivity_desk_only": {"rate_gb_per_day": round(desk_rate, 3), "gx_gb_per_day": round(gx_rate, 3), "floor_dates": p_desk,
                                     "note": "not registered: desk writers only (lake, recorders, desk archives, journal, logs) plus GX at 1.2 GB / 14 recorded days"},
           "net_change_since_first_gb_per_day": round((s[-1][1] - s[0][1]) / ((s[-1][0] - s[0][0]).total_seconds() / 86400), 2) if len(s) > 1 else None}
    hit = [v for v in list(p_slope.values()) + list(p_wsum.values()) if v and v < END.date().isoformat()]
    out["rate"] = None
    out["result"], out["bug"] = ("gap" if hit else "match"), False
    return out


# ----------------------------------------------------------------------------------------------------------- D-GX-1
def gx_ts(day: date) -> np.ndarray:
    p = C.ROOT / "data" / "research" / "gx" / "raw" / "quotes" / f"date={day.isoformat()}"
    files = sorted(p.glob("*.parquet")) if p.is_dir() else []
    if not files:
        return np.zeros(0, dtype=np.int64)
    con = C.duck("250MB")
    fl = ", ".join(f"'{C.q(f)}'" for f in files)
    r = con.sql(f"SELECT DISTINCT recv_ts FROM read_parquet([{fl}])").fetchnumpy()["recv_ts"]
    con.close()
    return np.sort(np.asarray(r, dtype=np.int64))


def d_gx_1(now: datetime, disk: dict) -> dict:
    qdir = C.ROOT / "data" / "research" / "gx" / "raw" / "quotes"
    days = sorted(date.fromisoformat(p.name[5:]) for p in qdir.glob("date=*"))
    ts = {d: gx_ts(d) for d in days}
    allts = np.concatenate([v for v in ts.values() if len(v)]) if ts else np.zeros(0, dtype=np.int64)
    allts.sort()
    rows = []
    q = 0
    for d in days:
        e = datetime(d.year, d.month, d.day, 8, 5, tzinfo=UTC)
        e_ms = int(e.timestamp() * 1000)
        entry_ok = bool(((allts >= e_ms - 30_000) & (allts <= e_ms)).any())
        bks = np.arange(e_ms, e_ms + int(23.9167 * 3600 * 1000), 600_000)
        idx = np.searchsorted(allts, bks)
        idx2 = np.searchsorted(allts, bks + 600_000)
        cov = float(((idx2 - idx) > 0).mean())
        complete = (e + timedelta(hours=24)) <= now
        ok = entry_ok and cov >= 0.9 and complete
        sunday = d.weekday() == 6
        s0 = int(datetime(d.year, d.month, d.day, 7, 59, tzinfo=UTC).timestamp() * 1000)
        w = allts[(allts >= s0) & (allts <= s0 + 3_600_000)]
        pause = None
        if len(w) > 1:
            g = np.diff(w)
            i = int(np.argmax(g))
            pause = {"start": datetime.fromtimestamp(w[i] / 1000, UTC).strftime("%H:%M:%S"), "secs": round(float(g[i]) / 1000)}
        rows.append({"day": d.isoformat(), "entry_quote": entry_ok, "cov_10min": round(cov, 3), "complete": complete, "qualifies": ok, "sunday_entry": sunday,
                     "longest_pause_07_59_to_08_59": pause})
        q += ok and not sunday
    q_sun = sum(1 for r in rows if r["qualifies"] and r["sunday_entry"])
    # observed rate per calendar day while the loop ran: days with any quote, excluding the first day and incomplete ones
    run_days = [r for r in rows[1:] if r["complete"]]
    rate = sum(r["qualifies"] and not r["sunday_entry"] for r in run_days) / len(run_days) if run_days else 0.0
    rate_cal = sum(r["qualifies"] and not r["sunday_entry"] for r in run_days) / max(1, len([d for d in run_days if d["day"] <= "2026-12-18"]))
    tomorrow = (now + timedelta(days=1)).date()
    reach = {}
    for k in ("floor_dates_slope", "floor_dates_writer_sum"):
        stop = disk[k].get("gx_stop_20.99")
        stop_d = date.fromisoformat(stop) if stop else END.date()
        last = min(stop_d - timedelta(days=1), date(2027, 2, 14))
        n_days = max(0, (last - tomorrow).days + 1)
        mon = sum(1 for i in range(n_days) if (tomorrow + timedelta(days=i)).weekday() != 6)
        reach[k] = {"gx_stop_date": stop, "calendar_days_left": n_days, "non_sunday_days_left": mon, "expected_new_days": round(mon * rate, 1),
                    "reachable_total": round(q + mon * rate, 1)}
    cov_only = [r for r in run_days if r["cov_10min"] >= 0.9 and not r["sunday_entry"]]
    rate_cov = len(cov_only) / len(run_days) if run_days else 0.0
    entry_fail_only = [r["day"] for r in run_days if r["cov_10min"] >= 0.9 and not r["entry_quote"]]
    noflo = (date(2027, 2, 14) - tomorrow).days + 1
    mon_all = sum(1 for i in range(noflo) if (tomorrow + timedelta(days=i)).weekday() != 6)
    out = {"premise": C.premise(C.cited("scripts/ops/desk_start.sh", 130, 130, ["20500000", "21500000"])), "days": rows,
           "qualifying_non_sunday": q, "qualifying_sunday": q_sun, "qualify_rate_per_running_day": round(rate, 3), "rate_note": f"{rate_cal:.3f} using 12-06..12-18 only",
           "reachable": reach, "reachable_if_no_disk_stop": round(q + mon_all * rate, 1), "needed": 40,
           "non_sunday_days_left_to_02_14": mon_all,
           "sensitivity": {"days_failing_only_on_entry_quote": entry_fail_only, "rate_if_entry_pause_fixed": round(rate_cov, 3),
                           "reachable_if_no_disk_stop_and_pause_fixed": round(len(cov_only) + q_sun * 0 + mon_all * rate_cov, 1),
                           "reachable_if_full_uptime_no_disk_stop": q + mon_all,
                           "note": "not registered; the recorder pauses after the 08:00 settlement on recorded days (see longest_pause)"}}
    short = all(v["reachable_total"] < 40 for v in reach.values())
    out["rate"] = q / 40
    out["result"], out["bug"] = ("gap" if short else "match"), False
    return out


# ----------------------------------------------------------------------------------------------------------- D-OPT-1
def d_opt_1(now: datetime, disk: dict) -> dict:
    pre = [C.cited("crates/atx/src/main.rs", 264, 269, ["default_value_t = 60", "retention_days", "default_value_t = 20.0"]),
           C.cited("scripts/ops/desk_start.sh", 98, 98, ["deribit-rec >>"]),
           C.cited("src/ai_trader/research/optms/f6.py", 142, 147, ["def collect", "completed UTC days only"])]
    ds = C.origin_text("scripts/ops/desk_start.sh").split("\n")[97]
    overrides = re.findall(r"--(retention-days|min-free-gb)\s+\S+", ds)
    root = C.ROOT / "data" / "research" / "deribit_rec"
    per = {sub.name: sorted(p.name for p in sub.iterdir() if p.is_dir()) for sub in root.iterdir() if sub.is_dir()}
    wdis = Counter()
    for p in sorted((C.ROOT / "logs").glob("deribit_rec_*.log")):
        with p.open(encoding="utf-8", errors="replace") as f:
            for ln in f:
                if "write_enabled=false" in ln or "writing disabled" in ln.lower() or "free disk" in ln.lower() and "stop" in ln.lower():
                    wdis[ln[:10]] += 1
    import importlib

    f6 = importlib.import_module("ai_trader.research.optms.f6")
    cache = f6.CACHE
    cached = []
    if cache.exists():
        import polars as pl

        cached = [str(x) for x in pl.read_parquet(cache)["day"].to_list()]
    last_done = (now - timedelta(hours=2)).date() - timedelta(days=1)
    due = []
    d = f6.START
    while d <= last_done:
        due.append(d.isoformat())
        d += timedelta(days=1)
    missing = [x for x in due if x not in cached]
    recs = {}
    for k in ("floor_dates_slope", "floor_dates_writer_sum"):
        stop = disk[k].get("deribit_stoptail_20.0")
        stop_d = date.fromisoformat(stop) if stop else date(2027, 6, 30)
        days_all = sorted(set().union(*per.values())) if per else []
        first = date.fromisoformat(days_all[0]) if days_all else now.date()
        by_0125 = (min(stop_d, date(2027, 1, 25)) - first).days
        f6_days_by_stop = max(0, (stop_d - f6.START).days)
        recs[k] = {"deribit_stop_date": stop, "recorder_days_by_2027_01_25": by_0125, "optms6_days_from_12_30_before_stop": f6_days_by_stop}
    out = {"premise": C.premise(*pre), "cites": pre, "desk_start_overrides": overrides, "effective_retention_days": 60, "effective_min_free_gb": 20.0,
           "dataset_days": {k: (v[0], v[-1], len(v)) if v else None for k, v in per.items()}, "write_disabled_log_lines_by_day": dict(wdis),
           "f6_start": f6.START.isoformat(), "f6_needed": f6.N_READ, "f6_cached": len(cached), "f6_due_completed_days": due, "f6_missing": missing,
           "projection": recs}
    mism = bool(overrides) or bool(missing)
    gap = any(v["recorder_days_by_2027_01_25"] < 30 or v["optms6_days_from_12_30_before_stop"] < f6.N_READ for v in recs.values())
    out["rate"] = len(missing) / len(due) if due else 0.0
    out["result"] = "mismatch" if mism else ("gap" if gap else "match")
    out["bug"] = mism
    return out
