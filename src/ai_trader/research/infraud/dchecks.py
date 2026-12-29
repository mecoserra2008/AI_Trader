"""INFRAUD exact checks (block INFRAUD-D in research/hypotheses.yaml): D-LIV-5, D-GOV-3, D-UPD-1, D-COL-1. Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name infraud --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.infraud.dchecks [liv5 gov3 upd1 col1]

Writes data/research/infraud/<id>.json. Liveness replays run origin's liveness module on synthetic roots under
data/research/infraud/liv_sim/ (the live logs are never touched)."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import common as C

LIQUID_CONNS = ("linear/1000 BTCUSDT+1", "linear/200 SOLUSDT+17", "spot/1000 BTCUSDT+1", "spot/200 SOLUSDT+17")
LIMIT_8X_S, LIMIT_16X_S = 240, 480
GOV_WINDOW_S, HEADROOM_MB = 10.0, 1500
LIVE_WRITE_MAX_MS = 15 * C.MIN
UPD_START, UPD_END = C.ms(2026, 11, 7), C.ms(2026, 12, 29)       # bars with event_ts in [start, end)
_PART_MS = re.compile(r"part-(\d{13})-")
_STALE = re.compile(r"max staleness ([0-9.]+)h \(([^)]+)\)")


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================================================================================================ D-LIV-5
def _sim_root(name: str, desk_start: str, loops_yaml: str, logs: dict[str, str], mtime: float) -> Path:
    r = C.guard(C.OUT / "liv_sim" / name)
    if r.exists():
        shutil.rmtree(r)
    for d in ("scripts/ops", "logs/run", "research/ledger"):
        (r / d).mkdir(parents=True)
    (r / "scripts" / "ops" / "desk_start.sh").write_text(desk_start, encoding="utf-8")
    (r / "research" / "ledger" / "loops.yaml").write_text(loops_yaml, encoding="utf-8")
    for rel, text in logs.items():
        p = r / rel
        p.write_text(text, encoding="utf-8")
        os.utime(p, (mtime, mtime))
    return r


def hb_line(t: float, conn: int, label: str, msgs: int, silent_s: int, quiet: int) -> str:
    ts = datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
    return (f"{ts}  INFO heartbeat conn={conn} stream={label} msgs={msgs} trades={msgs // 5} book={msgs} liq=0 "
            f"quiet_syms={quiet} silent_s={silent_s} trade_lag_ms_mean=0 trade_lag_ms_max=0 late_trades=0 open_candles_max=1 "
            f"resets=0 silent_reconnects=0\n")


def _replay(lv, loop, name: str, ds: str, ly: str, ov: dict | None, logs: dict[str, str], now: float) -> dict:
    root = _sim_root(name, ds, ly, logs, now - 5)
    (root / "logs" / "run" / f"{loop.name}.pid").write_text("4242", encoding="utf-8")
    procs = {4242: (1, lv._norm(loop.body))}
    st = lv.check_loop(loop, root, now, procs, ov, [])
    return {"state": st.state, "red": st.red, "amber": st.amber, "outputs": st.outputs}


def d_liv_5() -> dict:
    import yaml

    from ai_trader.research.dchk9.ops import origin_liveness

    lv = origin_liveness()
    ds = C.origin_text("scripts/ops/desk_start.sh")
    ly = C.origin_text("research/ledger/loops.yaml")
    ov = (yaml.safe_load(ly) or {}).get("loops") or {}
    loops = lv.parse_desk_start(ds)
    col, upd = loops["collector"], loops["updater"]
    now = time.time()
    day = datetime.fromtimestamp(now, UTC).strftime("%Y%m%d")
    start = f"### start {_iso(now - 7200)}\n"
    conns = [(0, "linear/1000 BTCUSDT+1", 2), (1, "linear/200 SOLUSDT+17", 18), (2, "linear/200 ADAUSDT+16", 17)]

    def col_log(silent: set[int]) -> str:
        out = [start]
        for k in range(30, 0, -1):
            t = now - 60 * k
            for c, lab, n in conns:
                if c in silent:
                    out.append(hb_line(t, c, lab, 0, 60 * (31 - k), n))
                else:
                    out.append(hb_line(t, c, lab, 8000, 0, 0))
        return "".join(out)

    s1 = _replay(lv, col, "col_one_silent", ds, ly, ov.get("collector"), {f"logs/collector_{day}.log": col_log({1})}, now)
    s2 = _replay(lv, col, "col_all_silent", ds, ly, ov.get("collector"), {f"logs/collector_{day}.log": col_log({0, 1, 2})}, now)
    up = [start] + [f"{datetime.fromtimestamp(now - 20 * k, UTC).strftime('%Y-%m-%dT%H:%M:%S.000000Z')}  INFO heartbeat cycle {50000 - k}: "
                    f"due 0 written 0 (+0 rows) empty 0 errors 0 | max staleness 439.3h (bars/last/1h/MAVIAUSDT) | 0 streams without data | 0.0s\n"
                    for k in range(360, 0, -1)]
    s3 = _replay(lv, upd, "upd_stale_stream", ds, ly, ov.get("updater"), {f"logs/updater_{day}.log": "".join(up)}, now)
    s4 = _replay(lv, col, "col_old_name", ds, ly, ov.get("collector"), {"logs/collector_20261219.log": col_log(set())}, now)

    # real logs: the longest interval between consecutive timestamped collector lines inside one process run
    gaps: list[tuple[int, int, str]] = []
    prev, run_start = None, None
    n_runs = 0
    for kind, t, _s in C.iter_log(C.log_files("collector")):
        if kind == "start":
            prev, run_start = t, t
            n_runs += 1
            continue
        if kind == "exit":
            prev = None
            continue
        if kind == "line" and t is not None:
            if prev is not None and t - prev > 60_000:
                gaps.append((t - prev, prev, C.iso(prev)))
            prev = t
    g = np.array([x[0] for x in gaps], float) / 1000.0 if gaps else np.array([])
    top = sorted(gaps, reverse=True)[:10]
    # updater heartbeat staleness, last 7 days of logs
    t7 = (now - 7 * 86400) * 1000
    n_hb, n_stale, by_stream = 0, 0, Counter()
    for kind, t, s in C.iter_log(C.log_files("updater")):
        if kind != "line" or t is None or t < t7 or "heartbeat cycle" not in s:
            continue
        n_hb += 1
        m = _STALE.search(s)
        if m and float(m.group(1)) > 2.0:
            n_stale += 1
            by_stream[m.group(2)] += 1
    cites = [C.cited("research/ledger/loops.yaml", 19, 20, ['updater:      {outputs: [{path: "logs/updater_*.log", cadence_s: 600}]}',
                                                           'collector:    {outputs: [{path: "logs/collector_*.log", cadence_s: 600}]}']),
             C.cited("scripts/ops/desk_start.sh", 8, 9, ["L=logs/updater_$(date -u +%Y%m%d).log", "L=logs/collector_$(date -u +%Y%m%d).log"]),
             C.cited("crates/at-flow/src/collector.rs", 12, 14, ["heartbeat_secs", "silent symbols"])]
    states = {"i_one_connection_silent_30min": s1["state"], "ii_all_connections_silent_30min": s2["state"],
              "iii_updater_stream_stale_439h": s3["state"]}
    n_ok = sum(1 for v in states.values() if v == "OK")
    res = {"premise": C.premise(*cites), "cites": cites, "collector_kind": col.kind, "updater_kind": upd.kind,
           "replays": {"i": s1, "ii": s2, "iii": s3, "iv_old_dated_name": s4}, "states": states,
           "iv_old_name_state": s4["state"], "iv": "match" if s4["state"] == "OK" else "mismatch",
           "collector_runs": n_runs, "collector_line_gaps_over_60s": len(gaps),
           "collector_gap_s_quantiles": {q: float(np.quantile(g, q)) for q in (0.5, 0.9, 0.99)} if len(g) else None,
           "collector_gap_s_max": float(g.max()) if len(g) else None, "collector_top_gaps": [{"s": x[0] / 1000, "from": x[2]} for x in top],
           "updater_heartbeats_7d": n_hb, "updater_heartbeats_stale_gt_2h_7d": n_stale,
           "updater_stale_share_7d": n_stale / n_hb if n_hb else None, "updater_stale_streams_7d": dict(by_stream.most_common(10))}
    bug = n_ok > 0
    res.update(result="mismatch" if bug else "match", bug=bug, rate=n_ok / 3, rate_text=f"{n_ok} / 3 scenarios replay OK",
               fix_class="safe-to-fix-now" if bug else None,
               impact="liveness sees only process death / hang for the collector and updater; silent connections and stale updater streams stay OK")
    C.save("D-LIV-5.json", res)
    return res


# ============================================================================================================ D-GOV-3
def total_ram_mb() -> int:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullTotalPhys // (1024 * 1024))


def admission_overlap(ts: np.ndarray, mb: np.ndarray, window: float = GOV_WINDOW_S) -> np.ndarray:
    """S_i = summed mb of the admissions in (ts_i - window, ts_i) before i in time order (ties: earlier index first)."""
    order = np.argsort(ts, kind="stable")
    t, m = np.asarray(ts, float)[order], np.asarray(mb, float)[order]
    S = np.zeros(len(t))
    j = 0
    run = 0.0
    for i in range(len(t)):
        while j < i and t[i] - t[j] > window:
            run -= m[j]
            j += 1
        S[i] = run
        run += m[i]
    out = np.empty(len(t))
    out[order] = S
    return out


def pair_jobs(rows: list[dict]) -> list[dict]:
    """Starts with their end: by gpid when both carry one, else (name, slot) FIFO; a start with no end is closed by the
    next start in the same (pool, slot) (the slot lock implies it ended)."""
    starts = [r for r in rows if r.get("event") == "start"]
    ends = [r for r in rows if r.get("event") == "end"]
    by_gpid = {e["gpid"]: e for e in ends if e.get("gpid") is not None}
    fifo: dict[tuple, list] = defaultdict(list)
    for e in ends:
        if e.get("gpid") is None:
            fifo[(e.get("name"), e.get("slot"))].append(e)
    jobs = []
    for s in sorted(starts, key=lambda r: r["ts"]):
        e = by_gpid.get(s.get("gpid")) if s.get("gpid") is not None else None
        if e is None and s.get("gpid") is None:
            q = fifo.get((s.get("name"), s.get("slot"))) or []
            while q and q[0]["ts"] < s["ts"]:
                q.pop(0)
            e = q.pop(0) if q else None
        jobs.append({"ts": s["ts"], "name": s.get("name"), "pool": s.get("pool"), "slot": s.get("slot"), "mb": float(s.get("mb") or 0),
                     "end": e["ts"] if e else None, "rc": e.get("rc") if e else None, "peak": e.get("peak_mb") if e else None,
                     "cap": e.get("cap_mb") if e else None, "has_free": "free_mb" in s})
    nxt: dict[tuple, float] = {}
    for j in sorted(jobs, key=lambda r: -r["ts"]):
        k = (j["pool"], j["slot"])
        if j["end"] is None and k in nxt:
            j["end_implied"] = nxt[k]
        nxt[k] = j["ts"]
    return jobs


def d_gov_3() -> dict:
    rows = []
    with C.GOV_LOG.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    jobs = pair_jobs(rows)
    ts = np.array([j["ts"] for j in jobs], float)
    mb = np.array([j["mb"] for j in jobs], float)
    S = admission_overlap(ts, mb)
    order = np.argsort(ts, kind="stable")
    gaps = np.diff(ts[order])
    near = np.r_[False, gaps <= GOV_WINDOW_S]           # admitted <= 10 s after the previous admission
    clusters, cur = [], [order[0]] if len(order) else []
    for k in range(1, len(order)):
        if gaps[k - 1] <= GOV_WINDOW_S:
            cur.append(order[k])
        else:
            clusters.append(cur)
            cur = [order[k]]
    if cur:
        clusters.append(cur)
    multi = [c for c in clusters if len(c) > 1]
    ram = total_ram_mb()
    # committed caps at each admission (jobs started earlier and not yet ended)
    ends = np.array([j["end"] if j["end"] is not None else (j.get("end_implied") or np.inf) for j in jobs], float)
    committed = np.array([float(mb[(ts < ts[i]) & (ends > ts[i])].sum()) for i in range(len(jobs))]) if len(jobs) < 50_000 else None
    over_ram = int(np.sum(committed + mb + HEADROOM_MB > ram)) if committed is not None else None

    def outcome(idx) -> dict:
        c = Counter()
        for i in idx:
            j = jobs[i]
            rc = j["rc"]
            if rc is None:
                c["no_end"] += 1
            elif rc == "killed":
                c["killed"] += 1
            elif rc != 0:
                c["nonzero"] += 1
                if j["peak"] is not None and j["cap"] and j["peak"] >= 0.98 * j["cap"]:
                    c["nonzero_at_cap"] += 1
            else:
                c["ok"] += 1
        c["n"] = len(idx)
        return dict(c)

    hi = np.flatnonzero(S > HEADROOM_MB)
    rest = np.flatnonzero(S <= HEADROOM_MB)
    by_name = Counter(jobs[i]["name"] for i in hi)
    res = {"premise": C.premise(C.cited("scripts/ops/governor.py", 116, 125, ["def acquire_slot", "free_mb() - mb >= HEADROOM_MB"]),
                                C.cited("scripts/ops/governor.py", 40, 40, ["HEADROOM_MB = 1500"])),
           "cites": [C.cited("scripts/ops/governor.py", 116, 125, ["def acquire_slot", "free_mb() - mb >= HEADROOM_MB"]),
                     C.cited("scripts/ops/governor.py", 40, 40, ["HEADROOM_MB = 1500"])],
           "starts": len(jobs), "first": _iso(ts.min()) if len(ts) else None, "last": _iso(ts.max()) if len(ts) else None,
           "free_ram_logged_on_starts": int(sum(j["has_free"] for j in jobs)),
           "admissions_within_10s_of_previous": int(near.sum()), "clusters_multi": len(multi),
           "cluster_size_max": max((len(c) for c in multi), default=1),
           "cluster_size_counts": dict(Counter(len(c) for c in multi).most_common(10)),
           "S_gt_1500": int(len(hi)), "S_gt_750": int(np.sum(S > 750)), "S_gt_0": int(np.sum(S > 0)),
           "S_quantiles_when_positive": {q: float(np.quantile(S[S > 0], q)) for q in (0.5, 0.9, 0.99)} if np.any(S > 0) else None,
           "S_max": float(S.max()) if len(S) else None, "S_gt_1500_by_name": dict(by_name.most_common(12)),
           "outcome_S_gt_1500": outcome(hi), "outcome_rest": outcome(rest),
           "total_ram_mb": ram, "committed_caps_plus_mb_plus_headroom_over_ram": over_ram,
           "committed_caps_quantiles": {q: float(np.quantile(committed, q)) for q in (0.5, 0.9, 0.99, 1.0)} if committed is not None else None}
    res.update(result="gap", bug=None, rate=len(hi) / len(jobs) if jobs else None,
               rate_text=f"{len(hi)} / {len(jobs)} admissions with S > 1,500 MB", fix_class="safe-to-fix-now",
               impact="worst-case headroom unknown without a free-RAM field; the counts bound how often a race could matter")
    C.save("D-GOV-3.json", res)
    return res


# ============================================================================================================ D-UPD-1
def flow1m_hours(day_file: Path) -> "object":
    """Trade-built hourly H / L / C per symbol from one flow_1m day file (latest revision per (symbol, minute), known_ts <
    AS_OF): n_active = minutes with a row with trades or book updates; H = max high, L = min low, C = the last minute's
    close (carried forward = the hour's last trade); trades = summed n_buy + n_sell."""
    import polars as pl
    import pyarrow.parquet as pq

    cols = ["symbol", "event_ts", "high", "low", "close", "n_buy", "n_sell", "book_updates", "buy_vol", "sell_vol", "known_ts"]
    t = pl.from_arrow(pq.read_table(day_file, columns=cols))
    t = t.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t"), pl.col("known_ts").dt.epoch("ms").alias("k"))
    t = t.filter(pl.col("k") < C.AS_OF).sort(["symbol", "t", "k"], descending=[False, False, True]).unique(["symbol", "t"], keep="first")
    t = t.with_columns(((pl.col("n_buy") + pl.col("n_sell") + pl.col("book_updates")) > 0).alias("act"),
                       (pl.col("t") // C.H1 * C.H1).alias("h")).sort(["symbol", "t"])
    return t.group_by(["symbol", "h"]).agg(pl.col("act").sum().alias("n_active"), pl.len().alias("n_rows"),
                                            pl.col("high").max().alias("H"), pl.col("low").min().alias("L"),
                                            pl.col("close").last().alias("C"), (pl.col("n_buy") + pl.col("n_sell")).sum().alias("trades"),
                                            (pl.col("buy_vol").cast(pl.Float64) + pl.col("sell_vol").cast(pl.Float64)).sum().alias("cv"))


def compare_bars(b, tr) -> "object":
    """Join bars (symbol, h, high, low, close, tick) with trade-built hours; keep hours with 60 active minutes and >= 1
    trade; flag each field off by more than one tick (dH, dL, dC, d_any)."""
    import polars as pl

    j = b.join(tr, on=["symbol", "h"], how="inner")
    j = j.filter((pl.col("n_active") == 60) & (pl.col("trades") > 0) & pl.col("H").is_not_null() & pl.col("tick").is_not_null())
    eps = 1 + 1e-9
    j = j.with_columns(((pl.col("high") - pl.col("H")).abs() > pl.col("tick") * eps).alias("dH"),
                       ((pl.col("low") - pl.col("L")).abs() > pl.col("tick") * eps).alias("dL"),
                       ((pl.col("close") - pl.col("C")).abs() > pl.col("tick") * eps).alias("dC"))
    return j.with_columns((pl.col("dH") | pl.col("dL") | pl.col("dC")).alias("d_any"))


def read_parts(d: Path, cols: list[str], pred=None, recursive: bool = False) -> "object":
    """Read a lake table directory file by file (pyarrow, the given columns; a polars predicate per file), with the
    part file's write time (ms in its name) as column w. Streams: one file in memory at a time."""
    import polars as pl
    import pyarrow.parquet as pq

    out = []
    for f in sorted(d.rglob("*.parquet") if recursive else d.glob("*.parquet")):
        names = pq.ParquetFile(f).schema_arrow.names
        t = pl.from_arrow(pq.read_table(f, columns=[c for c in cols if c in names]))
        for c in cols:
            if c not in t.columns:
                t = t.with_columns(pl.lit(None).alias(c))
        for c in ("event_ts", "close_ts", "known_ts"):
            if c in t.columns and t[c].dtype != pl.Int64:
                t = t.with_columns(pl.col(c).dt.epoch("ms"))
        if pred is not None:
            t = t.filter(pred)
        m = _PART_MS.search(f.name)
        out.append(t.select(cols).with_columns(pl.lit(int(m.group(1)) if m else None, dtype=pl.Int64).alias("w")))
    return pl.concat(out, how="vertical_relaxed") if out else pl.DataFrame()


def d_upd_1() -> dict:
    import polars as pl

    cites = [C.cited("crates/atx/src/updater.rs", 7, 13, ["only rows strictly newer than the cursor are written"]),
             C.cited("config/settings.yaml", 237, 237, ["bar_grace_secs: 5"])]

    f1m = C.LAKE / "flow_1m" / "venue=bybit" / "category=linear"
    days = sorted(p for p in f1m.glob("date=*") if C.ms(*map(int, p.name[5:].split("-"))) < UPD_END)
    syms = set()
    trs = []
    for d in days:
        fs = sorted(d.glob("*.parquet"))
        if not fs:
            continue
        parts = [flow1m_hours(f) for f in fs]
        h = pl.concat(parts)
        if len(fs) > 1:          # several files: keep the hour row with more active minutes
            h = h.sort("n_active", descending=True).unique(["symbol", "h"], keep="first")
        trs.append(h)
        syms |= set(h["symbol"].unique().to_list())
        C.log("flow_1m", d.name, h.height)
    tr = pl.concat(trs)
    bars_dir = C.LAKE / "bars" / "venue=bybit" / "price_type=last" / "freq=1h" / "year=2026"
    rng = (pl.col("event_ts") >= UPD_START) & (pl.col("event_ts") < UPD_END)
    b = read_parts(bars_dir, ["symbol", "event_ts", "close_ts", "high", "low", "close", "volume", "known_ts"],
                   rng & pl.col("symbol").is_in(sorted(syms)))
    b = b.rename({"event_ts": "h", "close_ts": "ce", "known_ts": "k"})
    n_raw = b.height
    b = b.sort(["symbol", "h", "k", "w"], descending=[False, False, True, True]).unique(["symbol", "h"], keep="first")
    b = b.with_columns(((pl.col("w") >= pl.col("ce")) & (pl.col("w") <= pl.col("ce") + LIVE_WRITE_MAX_MS)).alias("live"))
    inst = read_parts(C.LAKE / "instruments", ["category", "symbol", "tick_size", "qty_step", "event_ts"],
                      pl.col("symbol").is_in(sorted(syms)), recursive=True)
    inst = inst.filter(pl.col("category") == "linear").rename({"tick_size": "tick", "qty_step": "qstep", "event_ts": "te"}).drop("w", "category")
    # tick per bar: newest snapshot at or before the bar, else the oldest snapshot
    inst = inst.sort(["symbol", "te"])
    b = b.sort(["h"]).join_asof(inst.sort("te"), left_on="h", right_on="te", by="symbol", strategy="backward")
    first = inst.group_by("symbol").agg(pl.col("tick").first().alias("tick0"), pl.col("qstep").first().alias("q0"))
    b = b.join(first, on="symbol", how="left").with_columns(pl.coalesce("tick", "tick0").alias("tick"), pl.coalesce("qstep", "q0").alias("qstep"))
    j = compare_bars(b, tr)

    def summ(x) -> dict:
        n = x.height
        if not n:
            return {"n": 0}
        bad = x.filter(pl.col("d_any"))
        ticks_off = {f: (x.filter(pl.col(f"d{f}")).select(((pl.col(c) - pl.col(f)).abs() / pl.col("tick")).alias("o"))["o"].median())
                     for f, c in (("H", "high"), ("L", "low"), ("C", "close"))}
        return {"n": n, "symbols": x["symbol"].n_unique(), "any": bad.height, "share_any": bad.height / n,
                "H": int(x["dH"].sum()), "L": int(x["dL"].sum()), "C": int(x["dC"].sum()),
                "median_ticks_off": ticks_off,
                "bar_high_above_trades": int(x.filter(pl.col("dH") & (pl.col("high") > pl.col("H"))).height),
                "bar_low_below_trades": int(x.filter(pl.col("dL") & (pl.col("low") < pl.col("L"))).height),
                "by_symbol_top": dict(bad.group_by("symbol").len().sort("len", descending=True).head(10).iter_rows()),
                "by_part": {"Nov": int(bad.filter(pl.col("h") < C.ms(2026, 12, 1)).height), "Dec": int(bad.filter(pl.col("h") >= C.ms(2026, 12, 1)).height)}}

    hlc = {"live": summ(j.filter(pl.col("live"))), "backfill": summ(j.filter(~pl.col("live")))}
    # archive volume (flow_bars 1h)
    fb = read_parts(C.LAKE / "flow_bars" / "venue=bybit" / "freq=1h", ["symbol", "event_ts", "buy_volume", "sell_volume", "n_trades", "known_ts"],
                    rng, recursive=True)
    fb = fb.rename({"event_ts": "h", "known_ts": "k", "n_trades": "an"}).with_columns((pl.col("buy_volume") + pl.col("sell_volume")).alias("av"))
    fb = fb.drop("buy_volume", "sell_volume", "w")
    fb = fb.sort(["symbol", "h", "k"], descending=[False, False, True]).unique(["symbol", "h"], keep="first").drop("k")
    v = b.join(fb, on=["symbol", "h"], how="inner").filter(pl.col("volume").is_not_null())
    v = v.with_columns((pl.col("volume") - pl.col("av")).alias("dv"))
    v = v.with_columns((pl.col("dv").abs() > pl.max_horizontal(pl.col("qstep").fill_null(0.0), 1e-6 * pl.col("av").abs())).alias("vbad"))

    def vsum(x) -> dict:
        n = x.height
        if not n:
            return {"n": 0}
        bad = x.filter(pl.col("vbad"))
        rel = (bad["dv"] / bad["av"]).to_numpy() if bad.height else np.array([])
        return {"n": n, "symbols": x["symbol"].n_unique(), "differ": bad.height, "share": bad.height / n,
                "bar_below_archive": int(bad.filter(pl.col("dv") < 0).height), "bar_above_archive": int(bad.filter(pl.col("dv") > 0).height),
                "median_rel_diff": float(np.median(rel)) if len(rel) else None,
                "rel_diff_quantiles": {q: float(np.quantile(rel, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)} if len(rel) else None,
                "by_symbol_top": dict(bad.group_by("symbol").len().sort("len", descending=True).head(10).iter_rows())}

    vol = {"live": vsum(v.filter(pl.col("live"))), "backfill": vsum(v.filter(~pl.col("live")))}
    # do H/L/C mismatches coincide with short volume? (live bars on flow_bars symbols)
    jv = j.filter(pl.col("live")).join(v.select("symbol", "h", "vbad", "dv"), on=["symbol", "h"], how="inner")
    jv = jv.join(fb.select("symbol", "h", "av"), on=["symbol", "h"], how="left")
    # companion (not registered): did the collector see the archive's volume in the hours where H / L / C differ?
    # flow_1m volumes are f32 sums, so agreement is judged at 1e-4 relative.
    jv = jv.with_columns(((pl.col("cv") - pl.col("av")).abs() <= 1e-4 * pl.col("av").abs()).alias("cv_ok"))
    cross = {"n": jv.height, "hlc_bad": int(jv["d_any"].sum()), "vol_bad": int(jv["vbad"].sum()),
             "both": int(jv.filter(pl.col("d_any") & pl.col("vbad")).height),
             "hlc_bad_vol_ok": int(jv.filter(pl.col("d_any") & ~pl.col("vbad")).height),
             "companion_collector_volume_matches_archive": {"hlc_bad": int(jv.filter(pl.col("d_any") & pl.col("cv_ok")).height),
                                                            "hlc_ok": int(jv.filter(~pl.col("d_any") & pl.col("cv_ok")).height),
                                                            "hlc_bad_n": int(jv["d_any"].sum()), "hlc_ok_n": int((~jv["d_any"]).sum())},
             "hlc_bad_symbols": dict(jv.filter(pl.col("d_any")).group_by("symbol").len().sort("len", descending=True).head(10).iter_rows())}
    r_hlc = hlc["live"].get("share_any") or 0.0
    r_vol = vol["live"].get("share") or 0.0
    bug = r_hlc >= 0.01 or r_vol >= 0.01
    res = {"premise": C.premise(*cites), "cites": cites, "bars_raw_rows": n_raw, "bars_unique": b.height,
           "bars_live": int(b["live"].sum()), "bars_backfill": int((~b["live"]).sum()),
           "write_lag_s_live_quantiles": {q: float(np.quantile(((b.filter(pl.col("live"))["w"] - b.filter(pl.col("live"))["ce"]) / 1000).to_numpy(), q))
                                          for q in (0.01, 0.5, 0.99)} if b["live"].sum() else None,
           "flow1m_symbols": len(syms), "hlc": hlc, "volume": vol, "cross_live": cross}
    res.update(result="mismatch" if bug else "match", bug=bug, rate=max(r_hlc, r_vol),
               rate_text=f"H/L/C > 1 tick {hlc['live'].get('any')} / {hlc['live'].get('n')} live bars; volume {vol['live'].get('differ')} / {vol['live'].get('n')}",
               fix_class="needs-new-version" if bug else None,
               impact="1h LAST bars feed every 1h feature, sigma and stop budget; a wrong bar is never rewritten")
    C.save("D-UPD-1.json", res)
    return res


# ============================================================================================================ D-COL-1
def n_topics(label: str | None) -> int | None:
    """Topics of a connection from its heartbeat label '<category>/<depth> <first>+<n-1>': 2 per symbol, plus
    allLiquidation per symbol on linear (collector.rs run)."""
    if not label:
        return None
    m = re.match(r"(\w+)/\d+ \S+\+(\d+)$", label)
    if not m:
        return None
    n = int(m.group(2)) + 1
    return 3 * n if m.group(1) == "linear" else 2 * n


def silence_runs(paths: list[Path]) -> dict:
    """Per (run, conn): label (first heartbeat), heartbeats, silent-reconnect lines, max next_limit_s, and the limit IN
    FORCE for each reconnect (30 s at the run start, then the previous line's next_limit_s: collector.rs supervise keeps a
    session's limit until that session ends). Lines at a limit in force >= 240 s are split into healthy sessions
    (session_msgs > 4 x topics: a stall caught only at the doubled limit) and snapshot-only sessions."""
    run = -1
    S: dict[tuple[int, int], dict] = {}
    run_ts: dict[int, int] = {}
    pending: list[tuple[int, int, dict]] = []

    def cell(r: int, c: int) -> dict:
        return S.setdefault((r, c), {"label": None, "hb": 0, "silent": 0, "max_next": 0, "cur": 30, "silent_s_sum": 0,
                                     "lines_ge_240": 0, "silent_s_ge_240": 0, "healthy_ge_240": 0, "healthy_ge_240_silent_s": [],
                                     "first_ge_240": None, "since_ge_240": None, "secs_at_ge_240": 0})

    def close_run(r: int, t_end: int | None) -> None:
        for (rr, _c), x in S.items():
            if rr == r and x["since_ge_240"] is not None and t_end is not None:
                x["secs_at_ge_240"] += max(0, (t_end - x["since_ge_240"]) // 1000)
                x["since_ge_240"] = None

    last_t = None
    for kind, t, s in C.iter_log(paths):
        if kind == "start":
            if run >= 0:
                close_run(run, last_t)
            run += 1
            run_ts[run] = t
            continue
        if kind == "exit":
            close_run(run, last_t)
            continue
        if kind != "line":
            continue
        last_t = t
        if " heartbeat " in s and "conn=" in s:
            d = C.kv(s)
            if "conn" not in d:
                continue
            x = cell(run, int(d["conn"]))
            x["hb"] += 1
            if x["label"] is None:
                x["label"] = C.heartbeat_label(s)
        elif "stream silent: reconnecting" in s:
            d = C.kv(s)
            if "conn" not in d:
                continue
            x = cell(run, int(d["conn"]))
            pending.append((run, int(d["conn"]), d))
            x["silent"] += 1
            sil, nxt, msgs = int(d.get("silent_s", 0)), int(d.get("next_limit_s", 0)), int(d.get("session_msgs", 0))
            force = x["cur"]
            x["max_next"] = max(x["max_next"], nxt)
            x["silent_s_sum"] += sil
            if force >= LIMIT_8X_S:
                x["lines_ge_240"] += 1
                x["silent_s_ge_240"] += sil
                x["_msgs_ge_240"] = x.get("_msgs_ge_240", []) + [msgs]
                x["_sil_ge_240"] = x.get("_sil_ge_240", []) + [sil]
            if x["since_ge_240"] is not None:
                x["secs_at_ge_240"] += max(0, (t - x["since_ge_240"]) // 1000)
                x["since_ge_240"] = None
            if nxt >= LIMIT_8X_S:
                x["since_ge_240"] = t
                if x["first_ge_240"] is None:
                    x["first_ge_240"] = C.iso(t)
            x["cur"] = nxt
    if run >= 0:
        close_run(run, last_t)
    for x in S.values():
        nt = n_topics(x["label"])
        ms_, sl_ = x.pop("_msgs_ge_240", []), x.pop("_sil_ge_240", [])
        for m_, s_ in zip(ms_, sl_, strict=True):
            if nt is not None and m_ > 4 * nt:
                x["healthy_ge_240"] += 1
                x["healthy_ge_240_silent_s"].append(s_)
    return {"cells": S, "runs": run + 1, "run_ts": run_ts}


def d_col_1() -> dict:
    R = silence_runs(C.log_files("collector"))
    cells = R["cells"]
    with_hb = {k: v for k, v in cells.items() if v["hb"] > 0}
    ge8 = {k: v for k, v in cells.items() if v["max_next"] >= LIMIT_8X_S}
    ge16 = {k: v for k, v in cells.items() if v["max_next"] >= LIMIT_16X_S}
    liq = {k: v for k, v in with_hb.items() if v["label"] in LIQUID_CONNS}
    liq8 = {k: v for k, v in liq.items() if v["max_next"] >= LIMIT_8X_S}
    lab = lambda d: dict(Counter(v["label"] for v in d.values()).most_common(20))  # noqa: E731
    res = {"premise": C.premise(C.cited("crates/at-flow/src/collector.rs", 120, 121, ["pub fn next_silence_limit", "base * 16"]),
                                C.cited("config/settings.yaml", 153, 153, ["silence_secs: 30"])),
           "cites": [C.cited("crates/at-flow/src/collector.rs", 120, 121, ["pub fn next_silence_limit", "base * 16"]),
                     C.cited("config/settings.yaml", 153, 153, ["silence_secs: 30"])],
           "runs": R["runs"], "run_conn_cells": len(cells), "cells_with_heartbeat": len(with_hb),
           "silent_reconnect_lines": int(sum(v["silent"] for v in cells.values())),
           "silent_reconnect_lines_by_label": dict(Counter({v["label"]: v["silent"] for v in cells.values()}).most_common(20)) if cells else {},
           "cells_ge_240": len(ge8), "cells_ge_480": len(ge16), "cells_ge_240_by_label": lab(ge8), "cells_ge_480_by_label": lab(ge16),
           "silence_s_logged_at_ge_240": int(sum(v["silent_s_ge_240"] for v in cells.values())),
           "secs_run_at_limit_ge_240": int(sum(v["secs_at_ge_240"] for v in cells.values())),
           "healthy_session_stalls_at_ge_240": int(sum(v["healthy_ge_240"] for v in cells.values())),
           "healthy_session_stall_silent_s": sorted(x for v in cells.values() for x in v["healthy_ge_240_silent_s"]),
           "liquid_secs_run_at_limit_ge_240": int(sum(v["secs_at_ge_240"] for v in liq.values())),
           "liquid_healthy_session_stalls_at_ge_240": int(sum(v["healthy_ge_240"] for v in liq.values())),
           "liquid_healthy_stalls_by_label": dict(Counter({v["label"]: v["healthy_ge_240"] for v in liq.values() if v["healthy_ge_240"]})),
           "first_ge_240_liquid": sorted({v["first_ge_240"] for v in liq8.values()}),
           "reconnect_lines_at_ge_240": int(sum(v["lines_ge_240"] for v in cells.values())),
           "liquid_cells": len(liq), "liquid_cells_ge_240": len(liq8), "liquid_ge_240_by_label": lab(liq8),
           "liquid_silence_s_at_ge_240": int(sum(v["silent_s_ge_240"] for v in liq.values())),
           "liquid_reconnect_lines": int(sum(v["silent"] for v in liq.values())),
           "max_next_by_label": {lbl: max(v["max_next"] for v in cells.values() if v["label"] == lbl) for lbl in {v["label"] for v in cells.values()}}}
    bug = len(liq8) > 0
    res.update(result="mismatch" if bug else "match", bug=bug, rate=len(liq8) / len(liq) if liq else None,
               rate_text=f"{len(liq8)} / {len(liq)} liquid (run x conn) reached >= 240 s; all connections {len(ge8)} / {len(with_hb)}",
               fix_class="needs-new-version" if bug else None,
               impact="a doubled limit lets a connection sit silent 4-8 min before a reconnect, with heartbeats still logged")
    C.save("D-COL-1.json", res)
    return res


RUN = {"liv5": d_liv_5, "gov3": d_gov_3, "upd1": d_upd_1, "col1": d_col_1}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        r = RUN[name]()
        C.log(name, r.get("result"), r.get("rate_text"), f"{time.time() - t0:.0f}s")
