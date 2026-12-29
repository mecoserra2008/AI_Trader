"""D-LIV-1..4 (liveness), D-GOV-2 / D-GOV-4 (governor), D-SENT-3 (sentiment label), D-GX-2 (STOP_gx lifecycle).

Liveness replays run origin's liveness module (imported from a scratch copy of origin's text, read-only) on synthetic
log roots under data/research/dchk9/liv_sim/, so the live logs are never touched."""

from __future__ import annotations

import re
import shutil
import sys
import time
import types
from collections import Counter, defaultdict, deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from ai_trader.research.dchk9 import common as C

LIVE_LOOPS = ("gx_rec", "stoptail_tape", "wkmmq_rec")
# declared extra needles for D-LIV-3 (outputs / feed names the ledger uses instead of the loop name)
EXTRA_NEEDLES = {"annfeed": ["notice-feed", "announcement scrape", "events_refresh"], "allperp": ["all-perp", "data/research/allperp"],
                 "gx_rec": ["gx/raw", "GX recorder"], "wkmmq_rec": ["weekend_mm_runner"], "optms_f6": ["f6_daily", "optms.f6"],
                 "stoptail_tape": ["stoptail"], "v1c_k1": ["v1c_k1"], "watchdog": ["watchdog"]}


def origin_liveness() -> types.ModuleType:
    """liveness.py as it is at origin (the working-tree copy may lag)."""
    m = types.ModuleType("liveness_origin")
    m.__file__ = str(C.ROOT / "src" / "ai_trader" / "ops" / "liveness.py")
    sys.modules["liveness_origin"] = m
    exec(compile(C.origin_text("src/ai_trader/ops/liveness.py"), "liveness_origin", "exec"), m.__dict__)  # noqa: S102
    return m


def loops_yaml() -> dict:
    return (yaml.safe_load(C.origin_text("research/ledger/loops.yaml")) or {}).get("loops") or {}


def _sim_root(name: str, desk_start: str, logs: dict[str, str], loops: dict) -> Path:
    r = C.OUT / "liv_sim" / name
    if r.exists():
        shutil.rmtree(r)
    (r / "scripts" / "ops").mkdir(parents=True)
    (r / "logs" / "run").mkdir(parents=True)
    (r / "research" / "ledger").mkdir(parents=True)
    (r / "scripts" / "ops" / "desk_start.sh").write_text(desk_start, encoding="utf-8")
    (r / "research" / "ledger" / "loops.yaml").write_text(yaml.safe_dump({"loops": loops}), encoding="utf-8")
    for rel, text in logs.items():
        (r / rel).write_text(text, encoding="utf-8")
    return r


def _sim(lv, loop, name: str, ds: str, logs: dict[str, str], now: float) -> dict:
    root = _sim_root(name, ds, logs, loops_yaml())
    (root / "logs" / "run" / f"{loop.name}.pid").write_text("4242", encoding="utf-8")
    procs = {4242: (1, lv._norm(loop.body))}
    ov = loops_yaml().get(loop.name)
    st = lv.check_loop(loop, root, now, procs, ov, [])
    return {"state": st.state, "red": st.red, "amber": st.amber, "last_pass": st.last_pass, "missed_24h": st.missed_24h, "overdue": st.overdue}


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ----------------------------------------------------------------------------------------------------------- D-LIV-1..4
def d_liv(now_dt: datetime) -> dict[str, dict]:
    lv = origin_liveness()
    ds = C.origin_text("scripts/ops/desk_start.sh")
    loops = lv.parse_desk_start(ds)
    ly = loops_yaml()
    now = now_dt.timestamp()
    pre_parse = C.cited("src/ai_trader/ops/liveness.py", 88, 104, ['kind = "bounded"', 'kind = "scheduled"', 'body.startswith("while true")', 'kind = "service"'])
    pre_slot = C.cited("src/ai_trader/ops/liveness.py", 423, 423, ['loop.kind == "scheduled"'])
    pre_pass = C.cited("src/ai_trader/ops/liveness.py", 59, 59, ["_PASS = re.compile"])
    out: dict[str, dict] = {}

    # D-LIV-1: gx_rec
    g = loops["gx_rec"]
    line_stop = f"### {_iso(now - 1200)} free disk 20 GB < 22: not starting"
    m_pass = bool(lv._PASS.match(line_stop))
    m_exit = bool(lv._EXIT.match(line_stop))
    m_warn = line_stop.startswith("### WARN")
    day = now_dt.strftime("%Y%m%d")
    stop_log = "".join(f"### {_iso(now - 3600 * k)} free disk 20 GB < 22: not starting\n" for k in range(30, 0, -1))
    sim_stop = _sim(lv, g, "gx_stop", ds, {f"logs/gx_rec_{day}.log": stop_log}, now)
    real_lines = Counter()
    for p in sorted((C.ROOT / "logs").glob("gx_rec*.log")):
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "not starting" in ln:
                real_lines["not_starting"] += 1
            if "STOP_gx" in ln:
                real_lines["STOP_gx"] += 1
            if ln.startswith("### start"):
                real_lines["start"] += 1
    r1 = {"premise": C.premise(pre_parse, pre_pass), "cites": [pre_parse, pre_pass, C.cited("scripts/ops/desk_start.sh", 130, 130, ["G=data/research/gx/raw", "not starting"])],
          "kind": g.kind, "period_s": g.period_s, "until": g.until, "log_stem": g.log_stem, "in_loops_yaml": "gx_rec" in ly,
          "stop_line_matches": {"pass": m_pass, "exit": m_exit, "warn": m_warn},
          "replay_30h_of_disk_stop_lines": sim_stop, "real_log_counts": dict(real_lines)}
    bug = sim_stop["state"] == "OK"
    r1.update(result="mismatch" if bug else "match", bug=bug, rate=1.0 if bug else 0.0)
    out["D-LIV-1"] = r1

    # D-LIV-2: stoptail_tape (bounded, daily 04:40); replay: in January, last pass 3 days ago
    s = loops["stoptail_tape"]
    t_jan = datetime(2027, 1, 20, 12, 0, tzinfo=UTC).timestamp()
    last = datetime(2027, 1, 17, 4, 40, 5, tzinfo=UTC).timestamp()
    log = f"### {_iso(last)}\n### exit 0\n"
    sim2 = _sim(lv, s, "stoptail_missed", ds, {"logs/stoptail_tape_202701.log": log}, t_jan)
    reach = s.kind == "scheduled"
    real2 = sum(1 for p in (C.ROOT / "logs").glob("stoptail_tape_*.log") for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if lv._PASS.match(ln))
    r2 = {"premise": C.premise(pre_parse, pre_slot), "cites": [pre_parse, pre_slot, C.cited("scripts/ops/desk_start.sh", 121, 121, ["1804204800", "16800"])],
          "kind": s.kind, "period_s": s.period_s, "offset_s": s.offset_s, "until": s.until, "slot_check_reached": reach,
          "in_loops_yaml": "stoptail_tape" in ly, "replay_3_missed_days_2027_01_20": sim2, "passes_logged": real2}
    bug = sim2["state"] == "OK"
    r2.update(result="mismatch" if bug else "match", bug=bug, rate=1.0 if bug else 0.0)
    out["D-LIV-2"] = r2

    # D-LIV-3: loops without loops.yaml entries, and the ledger reads naming them
    fr = yaml.safe_load(C.origin_text("research/ledger/forward_reads.yaml")) or {}
    reads = fr.get("reads") or []
    rbl = defaultdict(list)
    for r in reads:
        if r.get("loop"):
            rbl[r["loop"]].append((r["id"], r.get("status"), r.get("feed")))
    missing = sorted(set(loops) - set(ly))
    rows = []
    for nm in missing:
        lp = loops[nm]
        pidf = C.ROOT / "logs" / "run" / f"{nm}.pid"
        logs = lv.log_files(lp, C.ROOT)
        newest = max((p.stat().st_mtime for p in logs), default=None)
        started = pidf.stat().st_mtime if pidf.exists() else None
        live = pidf.exists() and ((newest is not None and now - newest < 48 * 3600) or (started is not None and now - started < 48 * 3600))
        rows.append({"loop": nm, "kind": lp.kind, "pidfile": pidf.exists(), "log_age_h": None if newest is None else round((now - newest) / 3600, 1),
                     "live_48h": live, "ledger_reads": [x[0] for x in rbl.get(nm, [])],
                     "ledger_reads_active": [x[0] for x in rbl.get(nm, []) if x[1] in ("running", "running_passive", "stalled")]})
    feeding = [r for r in rows if r["ledger_reads"]]
    # text mentions of the missing loops in ledger reads that carry no loop field (feed none / other)
    # reads whose ledger entry names the loop, its module or its output in any field (loop field null): declared needles
    texty = {}
    for nm in missing:
        body = loops[nm].body
        mod = re.search(r"-m ai_trader\.research\.([A-Za-z0-9_.]+)", body)
        nd = [nm] + ([mod.group(1), mod.group(1).replace(".", "/")] if mod else []) + EXTRA_NEEDLES.get(nm, [])
        hits = []
        for r in reads:
            if r.get("loop") == nm:
                continue
            txt = str(r)
            if any(n in txt for n in nd):
                hits.append((r["id"], r.get("status"), str((r.get("registered") or {}).get("date"))))
        if hits:
            texty[nm] = hits
    n_feed = sum(1 for r in rows if r["ledger_reads"] or r["loop"] in texty)
    n_feed_live = sum(1 for r in rows if (r["ledger_reads"] or r["loop"] in texty) and r["pidfile"])
    r3 = {"premise": "confirmed", "n_missing_feeding_ledger_reads (loop field or text)": n_feed, "of_which_with_pidfile": n_feed_live, "loops_started": len(loops), "kinds": dict(Counter(lp.kind for lp in loops.values())),
          "loops_yaml_entries": len(ly), "missing": rows, "n_missing": len(missing),
          "n_missing_live_48h": sum(r["live_48h"] for r in rows), "n_missing_with_ledger_reads": len(feeding),
          "ledger_reads_naming_missing_loops_in_text_only": texty,
          "ledger_reads_total": len(reads)}
    gap = len(feeding) > 0
    r3.update(result="gap" if gap else ("gap" if missing else "match"), bug=False,
              rate=len(missing) / len(loops) if loops else None)
    out["D-LIV-3"] = r3

    # D-LIV-4: wkmmq_rec (weekly arm Friday 21:00 UTC); replay: a missed Friday, now = Sunday 12:00 nine days after the last arm
    w = loops["wkmmq_rec"]
    m_arm = bool(lv._PASS.match("### arm 2026-12-18T21:00:30Z"))
    m_ex = lv._EXIT.match("### exit 0 2026-12-20T22:30:01Z")
    t_sun = datetime(2027, 1, 10, 12, 0, tzinfo=UTC).timestamp()
    logw = "### arm 2027-01-01T21:00:30Z\n### exit 0 2027-01-03T22:30:02Z\n"
    sim4 = _sim(lv, w, "wkmmq_missed", ds, {"logs/wkmmq_rec_loop_202701.log": logw}, t_sun)
    real4 = Counter()
    for p in (C.ROOT / "logs").glob("wkmmq_rec_loop_*.log"):
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("### arm"):
                real4["arm"] += 1
            elif ln.startswith("### exit"):
                real4["exit"] += 1
    r4 = {"premise": C.premise(pre_parse, pre_pass), "cites": [pre_parse, pre_pass, C.cited("scripts/ops/desk_start.sh", 115, 115, ["(now/86400 + d)*86400 + 75600", "### arm"])],
          "kind": w.kind, "period_s": w.period_s, "in_loops_yaml": "wkmmq_rec" in ly, "cadence_override": (ly.get("wkmmq_rec") or {}).get("cadence_s"),
          "arm_line_matches_pass": m_arm, "exit_line_matches_exit": bool(m_ex), "exit_code_parsed": int(m_ex.group(2)) if m_ex and m_ex.group(2) else None,
          "replay_missed_friday_2027_01_08": sim4, "real_log_counts": dict(real4)}
    bug = sim4["state"] in ("OK", "AMBER") and not sim4["red"]
    r4.update(result="mismatch" if bug else "match", bug=bug, rate=1.0 if bug else 0.0)
    out["D-LIV-4"] = r4
    return out


# ----------------------------------------------------------------------------------------------------------- governor
def _gov_rows() -> list[dict]:
    return C.jsonl(C.ROOT / "data" / "run" / "governor.jsonl")


def _pair(rows: list[dict]) -> tuple[list[tuple[dict, dict | None]], list[dict]]:
    """Match each end / error to the latest unmatched start with the same name and slot."""
    open_: dict[tuple, list[dict]] = defaultdict(list)
    pairs, orphans = [], []
    for r in rows:
        ev = r.get("event")
        key = (r.get("name"), r.get("slot"))
        if ev == "start":
            open_[key].append(r)
        elif ev in ("end", "error"):
            if open_[key]:
                pairs.append((open_[key].pop(), r))
            else:
                orphans.append(r)
    unmatched = [s for v in open_.values() for s in v]
    return pairs, unmatched + orphans


_LAKE_PAT = re.compile(r"Lake\(|read_asof|storage\.lake|from ai_trader\.storage|from ai_trader import storage")
_src_cache: dict[str, bool | None] = {}


def reads_lake(cmd: list) -> bool | None:
    """Static: does the module / script the command runs mention the Lake in its own source? None = not resolvable."""
    cmd = [str(c) for c in (cmd or [])]
    target = None
    if "-m" in cmd and cmd.index("-m") + 1 < len(cmd):
        mod = cmd[cmd.index("-m") + 1]
        base = C.ROOT / "src" / Path(*mod.split("."))
        target = base.with_suffix(".py") if base.with_suffix(".py").exists() else (base / "__main__.py" if (base / "__main__.py").exists() else base / "__init__.py")
    else:
        for c in cmd:
            if c.endswith(".py") and "governor" not in c:
                target = C.ROOT / c
                break
    if target is None:
        return None
    k = str(target)
    if k not in _src_cache:
        try:
            _src_cache[k] = bool(_LAKE_PAT.search(target.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            _src_cache[k] = None
    return _src_cache[k]


def d_gov_2() -> dict:
    pre = [C.cited("src/ai_trader/storage/lake.py", 53, 59, ["memory_limit", "SET threads"]),
           C.cited("config/settings.yaml", 83, 85, ["duckdb:", "memory_limit: 2GB", "threads: 4"]),
           C.cited("scripts/ops/governor.py", 146, 157, ["AI_TRADER_GOVERNOR_SLOT", "make_job(a.mb)"])]
    gsrc = C.origin_text("scripts/ops/governor.py")
    passes_mb = bool(re.search(r"env\[[\"'][A-Z_]*MB[A-Z_]*[\"']\]", gsrc))
    lsrc = C.origin_text("src/ai_trader/storage/lake.py")
    lake_reads_env = "AI_TRADER_GOVERNOR" in lsrc
    pairs, _ = _pair(_gov_rows())
    tab = Counter()
    names = defaultdict(Counter)
    lake_small_cap = Counter()
    for s, e in pairs:
        if e.get("event") != "end":
            continue
        lk = reads_lake(s.get("cmd"))
        lab = "lake" if lk else ("non-lake" if lk is False else "unknown")
        cap = e.get("cap_mb") or s.get("mb") or 0
        hit = cap and (e.get("peak_mb") or 0) >= 0.98 * cap
        rc_bad = e.get("rc") not in (0, None)
        tab[(lab, "ends")] += 1
        if hit:
            tab[(lab, "hit_rc!=0" if rc_bad else "hit_rc0")] += 1
            names[lab][s.get("name")] += 1
        if rc_bad:
            tab[(lab, "rc!=0")] += 1
        if lab == "lake" and cap < 2048:
            lake_small_cap["ends"] += 1
            lake_small_cap["hit_rc!=0"] += bool(hit and rc_bad)
    t = {f"{a}|{b}": v for (a, b), v in sorted(tab.items())}
    # log evidence (beyond the registered static rule): DuckDB 'Allocation failure' tracebacks and whether they pass lake.py
    oom = Counter()
    oom_lake = Counter()
    lake_marks = ("storage\\lake.py", "storage/lake.py")
    for lp in sorted((C.ROOT / "logs").glob("*.log")):
        stem = re.sub(r"_?\d{4,8}$", "", lp.stem)
        prev: deque[str] = deque(maxlen=80)
        try:
            with lp.open(encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if "Out of Memory Error" in ln and "Exception" in ln:
                        oom[stem] += 1
                        if any(m in x for x in prev for m in lake_marks):
                            oom_lake[stem] += 1
                    prev.append(ln[:300])
        except OSError:
            continue
    le, lh = tab[("lake", "ends")], tab[("lake", "hit_rc!=0")]
    ne, nh = tab[("non-lake", "ends")], tab[("non-lake", "hit_rc!=0")]
    out = {"premise": C.premise(*pre), "cites": pre, "governor_passes_mb_to_child": passes_mb, "lake_reads_governor_env": lake_reads_env,
           "counts": t, "names_cap_hits": {k: dict(v.most_common(12)) for k, v in names.items()},
           "lake_jobs_cap_lt_2048": dict(lake_small_cap),
           "duckdb_oom_tracebacks_by_log": dict(oom), "duckdb_oom_through_lake_py": dict(oom_lake),
           "rate_lake": lh / le if le else None, "rate_nonlake": nh / ne if ne else None,
           "lake_rule": "static: the command's own module / script source mentions Lake( / read_asof / storage.lake / from ai_trader.storage"}
    out["rate"] = out["rate_lake"]
    bug = (not lake_reads_env) and (not passes_mb) and pre[0]["premise"] != "wrong"
    out.update(result="mismatch" if bug else "match", bug=bug)
    return out


def d_gov_4(now_dt: datetime) -> dict:
    pre = [C.cited("scripts/ops/governor.py", 157, 157, ['"event": "start"']), C.cited("scripts/ops/governor.py", 176, 176, ['"event": "end"'])]
    rows = _gov_rows()
    starts = sum(1 for r in rows if r.get("event") == "start")
    ends = sum(1 for r in rows if r.get("event") == "end")
    errs = sum(1 for r in rows if r.get("event") == "error")
    pairs, un = _pair(rows)
    un_starts = [r for r in un if r.get("event") == "start"]
    # running now: unmatched starts younger than 12 h whose slot lock is held cannot be told apart cheaply; use age
    now = now_dt.timestamp()
    running = [r for r in un_starts if now - float(r.get("ts", 0)) < 6 * 3600]
    finished = [r for r in un_starts if now - float(r.get("ts", 0)) >= 6 * 3600]
    ds = C.origin_text("scripts/ops/desk_start.sh")
    timeout_names = set(re.findall(r"timeout \d+ [^']*?--name ([A-Za-z0-9_]+)", ds))
    by = Counter(r.get("name") for r in finished)
    out = {"premise": C.premise(*pre), "cites": pre, "starts": starts, "ends": ends, "errors": errs, "unmatched_starts": len(un_starts),
           "unmatched_younger_6h (may still run)": len(running), "unmatched_finished": len(finished),
           "by_name": dict(by.most_common(40)),
           "names_with_timeout_wrapper": sorted(n for n in by if n in timeout_names),
           "names_without_timeout_wrapper": sorted(n for n in by if n not in timeout_names),
           "first_last": [datetime.fromtimestamp(float(r["ts"]), UTC).isoformat()[:16] for r in (finished[:1] + finished[-1:])] if finished else []}
    out["rate"] = len(finished) / starts if starts else None
    bug = len(finished) > 0
    out.update(result="mismatch" if bug else "match", bug=bug)
    return out


# ----------------------------------------------------------------------------------------------------------- D-SENT-3
def d_sent_3() -> dict:
    pre = [C.cited("src/ai_trader/desk/sentiment.py", 293, 293, ["reddit (official OAuth API) + RSS headlines"]),
           C.cited("src/ai_trader/desk/sentiment.py", 286, 291, ["pending keys", "reddit_items_known"])]
    n = 0
    src, rst, ritems, keyst = Counter(), Counter(), Counter(), Counter()
    claims_reddit_zero = 0
    for p in sorted(C.DESK_ARCH.glob("*/*/sentiment.json")):
        d = C.read_json(p) or {}
        if d.get("domain") != "sentiment":
            continue
        n += 1
        s = ((d.get("method") or {}).get("sources")) or ""
        src[s] += 1
        rst[d.get("reddit")] += 1
        ri = int(d.get("reddit_items_known") or 0)
        ritems["gt0" if ri > 0 else "0"] += 1
        for k, v in (d.get("keys") or {}).items():
            keyst[f"{k}={v}"] += 1
        claims_reddit_zero += ("reddit" in s.lower()) and ri == 0
    st = C.read_json(C.ROOT / "data" / "research" / "sentiment" / "status.json") or {}
    st_keys = sorted(k for k in st.keys())
    out = {"premise": C.premise(*pre), "cites": pre, "snapshots": n, "sources": dict(src), "reddit_status": dict(rst),
           "reddit_items_known": dict(ritems), "key_status": dict(keyst), "status_json_fields": st_keys,
           "claims_reddit_with_zero_reddit_items": claims_reddit_zero}
    out["rate"] = claims_reddit_zero / n if n else None
    bug = claims_reddit_zero > 0
    out.update(result="mismatch" if bug else "match", bug=bug)
    return out


# ----------------------------------------------------------------------------------------------------------- D-GX-2
def d_gx_2() -> dict:
    pre = [C.cited("crates/at-gx/src/lib.rs", 813, 814, ['out.join("STOP_gx")', "remove_file(&stop_flag)"]),
           C.cited("crates/at-gx/src/lib.rs", 872, 872, ["stop_flag.exists()"]),
           C.cited("crates/at-gx/src/lib.rs", 1046, 1046, ["remove_file(&stop_flag)"]),
           C.cited("scripts/ops/desk_start.sh", 130, 130, ["20500000", "21500000", "touch $G/STOP_gx"])]
    src = C.origin_text("crates/at-gx/src/lib.rs").split("\n")
    i_rm = next(i for i, ln in enumerate(src) if "remove_file(&stop_flag)" in ln) + 1
    i_test = next(i for i, ln in enumerate(src) if "stop_flag.exists()" in ln) + 1
    stop_kib, start_kib = 20_500_000, 21_500_000
    logs = Counter()
    for p in sorted((C.ROOT / "logs").glob("gx_rec*.log")):
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "deadline or STOP_gx" in ln:
                logs["stop_flag_stops"] += 1
            if "gx start run=" in ln:
                logs["recorder_starts"] += 1
            if "not starting" in ln:
                logs["disk_refusals"] += 1
    flag_now = (C.ROOT / "data" / "research" / "gx" / "raw" / "STOP_gx").exists()
    clean = i_rm < i_test and start_kib > stop_kib
    out = {"premise": C.premise(*pre), "cites": pre, "remove_at_start_line": i_rm, "stop_test_line": i_test,
           "stop_below_gb": stop_kib * 1024 / 1e9, "restart_above_gb": start_kib * 1024 / 1e9,
           "hysteresis_gb": (start_kib - stop_kib) * 1024 / 1e9, "STOP_gx_present_now": flag_now, "log_counts": dict(logs),
           "note": "the side loop touches STOP_gx only while free < 20.99 GB; the main loop starts atx-gx only above 22.02 GB and "
                   "atx-gx deletes any old flag before its first stop test, so a stale flag cannot stop a restart. While the recorder "
                   "runs, a dip below 20.99 GB stops it within one poll; it restarts only after free rises above 22.02 GB"}
    out["rate"] = 0.0 if clean else 1.0
    out.update(result="match" if clean else "mismatch", bug=not clean)
    return out


def now_utc() -> datetime:
    return datetime.fromtimestamp(time.time(), UTC)


__all__ = ["d_liv", "d_gov_2", "d_gov_4", "d_sent_3", "d_gx_2", "now_utc", "timedelta"]
