"""DCHK6 section 7c: fwd-read infrastructure health (ledger, pins, feeds, retention). Read-only; ledger edits are made by
hand in the commit (origin blob plus new lines), never here."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ai_trader.research.dchk6 import common as C

LATER_IDS = ("H-AUD-D3-L", "H-AUD-CAP-L", "H-AUD-CORR-L", "H-AUD-NU-L", "H-AUD-PTP-L", "H-TRT-JMP-L", "H-TRT-JMP2-L")


def _origin_reads() -> dict:
    import yaml

    return yaml.load(C.origin_text("research/ledger/forward_reads.yaml"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _origin_registry() -> dict:
    from ai_trader.research.dchk6.mr import origin_registry

    return origin_registry()


def _last_mtime(p: Path) -> str | None:
    best = None
    if p.is_file():
        best = p.stat().st_mtime
    elif p.is_dir():
        for root, _dirs, files in os.walk(p):
            for f in files:
                try:
                    m = os.stat(os.path.join(root, f)).st_mtime
                except OSError:
                    continue
                best = m if best is None or m > best else best
    return datetime.fromtimestamp(best, UTC).isoformat() if best else None


# ------------------------------------------------------------------------------------------------------------ D-FRH-1
def d_frh_1() -> dict:
    from ai_trader.research import ledger as L

    cites = [C.cited("src/ai_trader/research/ledger.py", 141, 160, ["def detect_forward_candidates"])]
    doc = _origin_reads()
    reg = _origin_registry()
    reads = {r["id"]: r for r in doc.get("reads") or []}
    nf = {r["id"] for r in doc.get("not_forward") or []}
    rows = []
    for i in LATER_IDS:
        r = reads.get(i)
        txt = json.dumps(reg.get(i, {}))
        rows.append({"id": i, "in_ledger": r is not None, "start": r and r.get("start"), "read_date": r and r.get("read_date"),
                     "status": r and r.get("status"), "read_date_in_registry_text": bool(r and str(r.get("read_date")) in txt),
                     "start_in_registry_text": bool(r and str(r.get("start")) in txt), "registered_commit": r and (r.get("registered") or {}).get("commit")})
    pat = re.compile(r"\blater[- ]reads?\b", re.I)
    titled = sorted(k for k, v in reg.items() if pat.search(str(v.get("title", ""))))
    missing = [k for k in titled if k not in reads and k not in nf]
    absent = [r for r in rows if not r["in_ledger"]]
    bad_dates = [r for r in rows if r["in_ledger"] and not r["read_date_in_registry_text"]]
    return {"result": "gap" if (absent or missing) else ("mismatch" if bad_dates else "match"), "bug": bool(absent or missing or bad_dates),
            "premise": "wrong" if not absent else "confirmed", "cites": cites, "listed_seven": rows, "listed_absent": len(absent),
            "registry_ids_titled_later_read": len(titled), "titled_later_read_not_in_ledger": missing,
            "premise_note": "IDEATION-6 read the working-tree forward_reads.yaml (141 lines behind HEAD); on origin all seven are present (GATEAUD afd6e5a added six, REPL-2 4c97d56 added H-TRT-JMP2-L), dates equal the registry"}


# ------------------------------------------------------------------------------------------------------------ D-FRH-2
def d_frh_2() -> dict:
    cites = [C.cited("src/ai_trader/research/deskcal/common.py", 123, 126, ["def file_sha"]),
             C.cited("src/ai_trader/research/deskcal/proc.py", 64, 66, ["PINS = {"])]
    from ai_trader.research.deskcal import proc

    out = {}
    for rel, want in proc.PINS.items():
        wt = (C.ROOT / rel).read_bytes()
        head = subprocess.run(["git", "-C", str(C.ROOT), "show", f"origin/main:{rel}"], capture_output=True, check=True).stdout
        out[rel] = {"pinned": want, "sha_worktree": hashlib.sha256(wt).hexdigest(), "sha_git_blob": hashlib.sha256(head).hexdigest(),
                    "cr_worktree": wt.count(b"\r"), "cr_git": head.count(b"\r")}
        out[rel]["pin_equals"] = ("worktree" if out[rel]["sha_worktree"] == want else "") + ("+git" if out[rel]["sha_git_blob"] == want else "")
    attrs = subprocess.run(["git", "-C", str(C.ROOT), "check-attr", "text", "--", *proc.PINS.keys()], capture_output=True, text=True).stdout.strip()
    acrlf = subprocess.run(["git", "-C", str(C.ROOT), "config", "core.autocrlf"], capture_output=True, text=True).stdout.strip()
    only_one = any(v["pin_equals"] in ("worktree", "+git") for v in out.values())
    return {"result": "mismatch" if only_one else "match", "bug": bool(only_one), "latent": True, "premise": C.premise(*cites), "cites": cites,
            "files": out, "check_attr_text": attrs, "core_autocrlf": acrlf}


# ------------------------------------------------------------------------------------------------------------ D-FRH-3
def d_frh_3() -> dict:
    base = C.ROOT / "data" / "research"
    feeds = {"wkmmq_rec": base / "wkmmq" / "rec", "wkmmr_fwd": base / "wkmmr" / "fwd", "wkmmt_fwd": base / "wkmmt" / "fwd", "mmattr_fwd": base / "mmattr" / "fwd"}
    weekends = [date(2026, 12, 11) + timedelta(days=7 * k) for k in range(3)]   # Fridays 12-11, 12-18, 12-25
    out = {}
    for name, p in feeds.items():
        names = sorted(x.name for x in p.iterdir()) if p.is_dir() else []
        days = sorted({n[:10] for n in names if re.match(r"\d{4}-\d{2}-\d{2}", n)})
        cov = {}
        for fr in weekends:
            span = {(fr + timedelta(days=i)).isoformat() for i in range(0, 4)}
            cov[fr.isoformat()] = sorted(span & set(days))
        out[name] = {"dated_entries": days, "weekend_coverage": cov, "last_mtime": _last_mtime(p)}
    missing_1225 = [k for k, v in out.items() if not v["weekend_coverage"]["2026-12-25"]]
    ds = C.origin_text("scripts/ops/desk_start.sh")
    arm = [l.strip()[:200] for l in ds.splitlines() if "wkmmq_rec" in l][:2]
    return {"result": "gap" if missing_1225 else "match", "bug": bool(missing_1225), "premise": "confirmed", "feeds": out,
            "feeds_missing_2026-12-25_weekend": missing_1225, "arming_loop_083bb78": arm,
            "reads_affected": ["H-WKMM-18", "H-WKMMQ-10", "H-WKMMQ-11", "H-WKMMR-F", "H-WKMMR-F0", "H-WKMMX-19", "H-WKMMX-20", "H-MMATTR-F1", "H-WKMMT-F"]}


# ------------------------------------------------------------------------------------------------------------ D-FRH-4
def d_frh_4() -> dict:
    st = C.read_json(C.ROOT / "data" / "research" / "forward_tests" / "status.json", {}) or {}
    t = next((x for x in st.get("tests", []) if x.get("hypothesis") == "H-MS5b"), {})
    raw = sorted(p for p in (C.ROOT / "data" / "raw").glob("*/book_100ms"))
    led = next((r for r in _origin_reads().get("reads", []) if r["id"] == "H-MS5b"), {})
    days = (datetime.now(UTC).date() - date(2026, 11, 11)).days
    return {"result": "gap" if not t.get("n") else "match", "bug": not t.get("n"), "premise": "confirmed", "status_as_of": st.get("as_of"),
            "n": t.get("n"), "need": t.get("need"), "unit": t.get("unit"), "record": t.get("record"), "days_since_start": days,
            "book_100ms_dirs": [str(p.relative_to(C.ROOT)) for p in raw], "ledger_status": led.get("status"), "ledger_feed": led.get("feed")}


# ------------------------------------------------------------------------------------------------------------ D-FRH-5
def d_frh_5() -> dict:
    sess = []
    for s in C.sessions():
        j = C.read_json(s / "session.json", {}) or {}
        a = j.get("as_of")
        if not a or not j.get("harness"):
            continue
        sb = C.read_json(s / "submitted.json") or {}
        sess.append({"name": s.name, "as_of": C.parse_ts(a), "ids": sb.get("ids") or [], "accepted": sb.get("accepted") or [],
                     "skipped": sb.get("skipped") or [], "decided": bool(sb)})
    cut = datetime(2026, 12, 27, 6, 40, tzinfo=UTC)
    since = [x for x in sess if x["as_of"] >= cut]
    start = datetime(2026, 11, 26, tzinfo=UTC)
    span = [x for x in sess if x["as_of"] >= start]
    acc = sum(len(x["accepted"]) for x in span)
    days = max(1.0, (datetime.now(UTC) - start).total_seconds() / 86400)
    rate = acc / days
    sc = C.load_out("D-EXE-2") if (C.OUT / "D-EXE-2.json").is_file() else {}
    closed = (sc.get("ai_stats_accepted") or {}).get("H-AI1", {}).get("closed_ai")
    need = 60 - (closed or 0)
    return {"result": "descriptive", "bug": False, "sessions_since_cap_full": len(since), "decisions_since": sum(len(x["ids"]) + len(x["skipped"]) for x in since),
            "takes_since": sum(len(x["ids"]) for x in since), "accepted_since": sum(len(x["accepted"]) for x in since),
            "accepted_since_2026_11_26": acc, "accepted_per_day": rate, "closed_ai_now": closed,
            "days_to_60_closed_at_rate": (need / rate) if rate > 0 else None,
            "projected_date": (datetime.now(UTC) + timedelta(days=need / rate)).date().isoformat() if rate > 0 else None}


# ------------------------------------------------------------------------------------------------------------ D-FRH-6
def d_frh_6() -> dict:
    doc = _origin_reads()
    from ai_trader.research.dchk6.mr import origin_results

    rows = defaultdict(list)
    for r in origin_results():
        rows[r["id"]].append(r)
    today = datetime.now(UTC).date()
    over = []
    for r in doc.get("reads") or []:
        rd = r.get("read_date")
        if not rd or str(r.get("status")) in ("read", "conditional_resolved", "conditional_void"):
            continue
        if date.fromisoformat(str(rd)[:10]) >= today:
            continue
        rr = rows.get(r["id"], [])
        last = rr[-1] if rr else None
        closing = bool(last and re.search(r"data[- ]?(blocked|failed)|void|final|closing", json.dumps(last).lower()))
        over.append({"id": r["id"], "read_date": rd, "status": r.get("status"), "rows": len(rr), "closing_row": closing,
                     "last_note": (last or {}).get("note", "")[:160]})
    open_ = [x for x in over if not x["closing_row"]]
    return {"result": "gap" if open_ else "match", "bug": bool(open_), "overdue_reads": len(over), "without_closing_row": len(open_),
            "rate": len(open_) / len(over) if over else None, "overdue": over}


# ------------------------------------------------------------------------------------------------------------ D-FRH-7
def d_frh_7() -> dict:
    base = C.ROOT / "data" / "research"
    probes = {"H-REP-FIX5-BN-L": base / "relx" / "binance_funding", "H-REP-TAILX-BN-L": base / "casclong" / "bn1h",
              "H-REP-FCAP-BN-L": base / "casclong" / "bn1h", "H-TRT-JMP2-L": base / "relx" / "binance_klines_1m"}
    doc = {r["id"]: r for r in _origin_reads().get("reads") or []}
    out = {}
    now = datetime.now(UTC)
    for hid, p in probes.items():
        names = sorted(x.name for x in p.rglob("*") if x.is_file()) if p.is_dir() else []
        dates = sorted(set(re.findall(r"(20\d{2}-\d{2}(?:-\d{2})?)", " ".join(names))))
        out[hid] = {"path": str(p.relative_to(C.ROOT)), "exists": p.is_dir(), "files": len(names), "last_mtime": _last_mtime(p),
                    "last_date_in_names": dates[-1] if dates else None, "ledger_feed": (doc.get(hid) or {}).get("feed"),
                    "ledger_status": (doc.get(hid) or {}).get("status")}
    for hid in ("H-COTR-1L", "H-XMAC-1L", "H-LEADS1-VI1L", "H-LEADS1-RTYL", "H-LIFE-1L", "H-FIX-1L", "H-L2-XVD"):
        r = doc.get(hid) or {}
        out[hid] = {"ledger_feed": r.get("feed"), "ledger_status": r.get("status"), "note": str(r.get("note", ""))[:200]}
    stale = []
    for hid, v in out.items():
        lm = v.get("last_mtime")
        if lm and (now - datetime.fromisoformat(lm)).days > 7 and v.get("ledger_feed") == "passive":
            stale.append(hid)
    return {"result": "gap" if stale else "match", "bug": False, "label": True, "reads": out, "passive_with_stale_input_gt_7d": stale}


# ------------------------------------------------------------------------------------------------------------ D-FRH-8
def _du(p: Path) -> tuple[int, int, int]:
    """(bytes, files, tmp_bytes) under p."""
    b = n = tb = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                s = os.stat(os.path.join(root, f)).st_size
            except OSError:
                continue
            b += s
            n += 1
            if f.endswith(".tmp"):
                tb += s
    return b, n, tb


def d_frh_8() -> dict:
    import yaml

    cites = [C.cited("src/ai_trader/storage/flow.py", 159, 240, ["budget"])]
    lake = C.ROOT / "data" / "lake"
    tot = _du(lake)
    f3 = lake / "flow_3s"
    f1 = lake / "flow_1m"
    s3 = _du(f3) if f3.is_dir() else (0, 0, 0)
    s1 = _du(f1) if f1.is_dir() else (0, 0, 0)
    # daily growth of flow_3s: bytes per date partition over the last 14 complete days
    per_day = Counter()
    if f3.is_dir():
        for root, _dirs, files in os.walk(f3):
            m = re.search(r"date=(\d{4}-\d{2}-\d{2})", root)
            if not m:
                continue
            for f in files:
                try:
                    per_day[m.group(1)] += os.stat(os.path.join(root, f)).st_size
                except OSError:
                    pass
    days = sorted(per_day)
    today = datetime.now(UTC).date().isoformat()
    last14 = [d for d in days if d < today][-14:]
    g = sum(per_day[d] for d in last14) / len(last14) if last14 else None
    settings = yaml.safe_load(C.origin_text("config/settings.yaml"))
    budget = float(((settings.get("storage") or {}).get("budget_gb")) or 50)
    gb = tot[0] / 1e9
    days_to = (budget - gb) / (g / 1e9) if g else None
    return {"result": "descriptive", "bug": False, "premise": C.premise(*cites), "cites": cites, "lake_gb": gb, "lake_files": tot[1], "lake_tmp_gb": tot[2] / 1e9,
            "flow_3s_gb": s3[0] / 1e9, "flow_3s_tmp_gb": s3[2] / 1e9, "flow_1m_gb": s1[0] / 1e9, "budget_gb": budget,
            "flow_3s_days": len(days), "flow_3s_first_last_day": [days[0], days[-1]] if days else None,
            "flow_3s_gb_per_day_last14": g / 1e9 if g else None, "days_until_budget": days_to,
            "projected_bind_date": (datetime.now(UTC) + timedelta(days=days_to)).date().isoformat() if days_to else None,
            "steady_state_3s_days_if_rest_fixed": ((budget - (gb - s3[0] / 1e9)) / (g / 1e9)) if g else None}


# ------------------------------------------------------------------------------------------------------------ D-FRH-9
def d_frh_9() -> dict:
    J = C.ROOT / "data" / "journal"
    probes = {"live_claude": J / "live_claude", "confluence": J / "confluence", "theses": J / "theses", "gx": C.ROOT / "data" / "research" / "gx"}
    brain = sorted(set(p for p in (C.ROOT / "data").glob("*/brain*")) | set(p for p in J.glob("brain*")))
    out = {k: {"exists": p.exists(), "last_mtime": _last_mtime(p)} for k, p in probes.items()}
    out["brain"] = {"paths": [str(p.relative_to(C.ROOT)) for p in brain], "last_mtime": max((_last_mtime(p) or "" for p in brain), default=None)}
    reg = _origin_registry()
    uses = {w: sorted(k for k, v in reg.items() if re.search(rf"\b{w}\b", json.dumps(v), re.I))[:12] for w in ("brain", "theses")}
    led = {r["id"]: r.get("status") for r in _origin_reads().get("reads") or []}
    by_read = {"live_claude": ["H-LIVE1", "H-LIVE2"], "confluence": ["H-CONF1"], "gx": [f"H-GX-{i}" for i in (1, 2, 3, 4, 5, 6, 11)]}
    now = datetime.now(UTC)
    stopped = []
    for k, ids in by_read.items():
        lm = out[k]["last_mtime"]
        if lm and (now - datetime.fromisoformat(lm)).days > 3 and any(led.get(i) in ("running", "stalled", "running_passive") for i in ids):
            stopped.append(k)
    return {"result": "gap" if stopped else "match", "bug": bool(stopped), "feeds": out, "reads_by_feed": {k: {i: led.get(i) for i in v} for k, v in by_read.items()},
            "registry_ids_mentioning": uses, "stopped_feeds_with_open_reads": stopped}


# ------------------------------------------------------------------------------------------------------------ D-FRH-10
def d_frh_10() -> dict:
    base = C.ROOT / "data" / "research"
    files = {"tsx": base / "tsx" / "forward" / "status_history.jsonl", "tsx2": base / "tsx" / "forward2" / "status_history.jsonl",
             "pairs": base / "pairs" / "forward" / "status_history.jsonl", "rvx": base / "rvx" / "forward" / "cycles.jsonl",
             "acfr": base / "acfr" / "forward" / "cycles.jsonl"}
    days = [(date(2026, 12, 15) + timedelta(days=i)).isoformat() for i in range(15)]
    out = {}
    for k, p in files.items():
        per = Counter()
        no_date = n = 0
        as_of_1227 = []
        for r in C.jsonl(p):
            n += 1
            a = r.get("as_of") or r.get("ts") or r.get("date") or r.get("cycle_ts") or r.get("run_ts")
            if not a:
                m = re.search(r"20\d{2}-\d{2}-\d{2}", json.dumps(r)[:4000])
                a = m.group(0) if m else None
                if a is None:
                    no_date += 1
                    continue
                no_date += 1 if not any(isinstance(v, str) and re.match(r"20\d{2}-\d{2}-\d{2}", v) for v in r.values()) else 0
            d = str(a)[:10]
            per[d] += 1
            if d == "2026-12-27":
                as_of_1227.append(str(a))
        out[k] = {"lines": n, "lines_without_top_level_date": no_date, "per_day": {d: per.get(d, 0) for d in days},
                  "days_0": [d for d in days if per.get(d, 0) == 0 and d < datetime.now(UTC).date().isoformat()], "days_2plus": [d for d in days if per.get(d, 0) >= 2],
                  "as_of_2026_12_27": as_of_1227[:4], "top_level_keys": sorted((next(iter(C.jsonl(p)), {}) or {}).keys())[:20]}
    gaps = [k for k, v in out.items() if v["days_0"] or v["lines_without_top_level_date"]]
    return {"result": "gap" if gaps else "match", "bug": False, "files": out, "with_gaps": gaps}


# ------------------------------------------------------------------------------------------------------------ D-FRH-11
def d_frh_11() -> dict:
    res = {}

    def run(name, fn):
        try:
            v = fn()
            res[name] = v if isinstance(v, (dict, list, str, int, float, bool)) or v is None else str(v)
        except Exception as e:  # noqa: BLE001
            res[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}

    from ai_trader.research.deskcal import common as DC
    from ai_trader.research.deskcal import dcal3, dcal4, proc

    run("H-DCAL-3 pins", lambda: DC.check_pins("H-DCAL-3", dcal3.pins_now(), dcal3.PINS))
    run("H-DCAL-4 pins", lambda: DC.check_pins("H-DCAL-4", dcal4.pins_now(), dcal4.PINS))
    run("H-PROC pins (worktree bytes)", lambda: DC.check_pins("H-PROC", proc.pins_now(), proc.PINS))
    run("H-PROC registry prefix", lambda: (proc.check_prefix(), "ok")[1])
    for mod, fn in (("ai_trader.research.fwdreg.s3r", "status"), ("ai_trader.research.fwdreg.ofi5", "status"), ("ai_trader.research.fwdreg.f3b", "status"),
                    ("ai_trader.research.leads2.r9f", "status"), ("ai_trader.research.deskcal.dcal2", "status")):
        def f(mod=mod, fn=fn):
            import importlib

            return getattr(importlib.import_module(mod), fn)()
        run(f"{mod}.{fn}", f)
    txt = json.dumps(res, default=str).lower()
    bad = [k for k, v in res.items() if isinstance(v, dict) and (v.get("error") or v.get("ok") is False or v.get("bad"))]
    return {"result": "mismatch" if bad else "match", "bug": bool(bad), "checks": res, "failing": bad,
            "mentions_refuse_or_mismatch": ("refus" in txt) or ("mismatch" in txt)}


CHECKS = [("D-FRH-1", d_frh_1), ("D-FRH-2", d_frh_2), ("D-FRH-3", d_frh_3), ("D-FRH-4", d_frh_4), ("D-FRH-5", d_frh_5), ("D-FRH-6", d_frh_6),
          ("D-FRH-7", d_frh_7), ("D-FRH-9", d_frh_9), ("D-FRH-10", d_frh_10), ("D-FRH-11", d_frh_11), ("D-FRH-8", d_frh_8)]
