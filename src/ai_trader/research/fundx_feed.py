"""FUNDX-FEED: month-end snapshots of the scanner inputs and the FUNDX forward scorer (H-FUNDX-F1..F5).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_feed status   --month-end 2026-12-31   # read-only
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_feed snapshot --month-end 2026-12-31   # on D + 1
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_feed auto        # daily loop: snapshot + signals + score
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_feed signals  --month-end 2026-12-31 [--dry-run]
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_feed score [--interim]

Why: the scanner (STOCK_SCANNER / BiG360, the user's, READ ONLY) rewrites scores/forecast_valuation in place and keeps one
current vintage of everything else, so the point-in-time inputs of the FUNDX forward tests cannot be rebuilt later. Each
month-end D a snapshot of the `fundx_data extract` tables is written once to data/research/fundx/forward/snap_<D>/ with a
manifest (as_of, source file mtimes / sizes / sha256, output rows / sha256, staleness), and never overwritten.

Snapshot rules:
* runs on D + 1 or later (refuses earlier); refuses if snap_<D> exists; at most CATCH_UP_DAYS late (late_days recorded);
* staleness: a table is stale when its source as_of (max date column, rows dated after the snapshot day ignored) is older
  than D - 21 days; prices are stale unless they reach the last weekday <= D. Stale snapshots are written and marked
  stale (per table and per hypothesis); nothing is ever filled in or fabricated;
* disk: free disk >= 20 GB after the write and the FUNDX forward folder <= FWD_BUDGET_GB (data/research has no configured
  cap; storage.budget_gb is the lake's).
Scorer rules (registrations H-FUNDX-F1..F5, research/hypotheses.yaml): every number comes from snapshots only. The
cross-section at month-end D is built by the registered FUNDX panel code (fundx_panel.build_panel, open-ended at D) from
snap_<D> with prices cut at D; outcomes (AR_sec h21, CAR(+2,+63), next-month book returns) come from the latest snapshot.
Month-ends before 2026-12-31 are never scored (the dry run builds signals only). No orders, no downloads.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.core.atomic import atomic_write_parquet, atomic_write_text, run_lock
from ai_trader.research import fundx_data as fd

FWD = fd.OUT / "forward"
SCHEMA = "fundx_snapshot/1"
STALE_DAYS = 21
CATCH_UP_DAYS = 6
MIN_FREE_GB = 20.0
EST_SNAPSHOT_GB = 0.30
FWD_BUDGET_GB = 5.0
WIN_START, WIN_END = date(2026, 12, 31), date(2027, 8, 31)           # F1-F3: 9 month-ends
F5_END = date(2027, 11, 30)                                           # F5: 12 month-ends
F4_FILED = (date(2026, 12, 21), date(2027, 9, 30))
F4_MIN_EVENTS = 100
MODEL_F3 = fd.ROOT / "data" / "models" / "fundx" / "gbr_d3_F3.pkl"
MODEL_F3_META = MODEL_F3.with_suffix(".json")
# H-FUNDX-F3 paired ridge baseline, frozen 2026-12-27 by fundx_signals.freeze_ridge (desk decision, FUNDX-FEED item 3),
# before the first F3 outcome exists. The sha256 is pinned in code as well as in the manifest: both must match the file.
MODEL_F3_RIDGE = MODEL_F3.with_name("ridge_a10_F3.pkl")
MODEL_F3_RIDGE_META = MODEL_F3_RIDGE.with_suffix(".json")
F3_RIDGE_SHA256 = "75b7ccdf7cffdd88ecb35ebce145999ea6311b425f4b20d5da5f4b4d0809c782"
F3_RIDGE_HID = "H-FUNDX-F3:ridge"     # IC rows of the paired ridge baseline (reported; never a verdict of its own)
Q_SIGS = ["S3_fcfy", "S4_gpa", "S6_gmstab"]
RET_COLS = ["r5", "r21", "r63", "ar_r5", "ar_r21", "ar_r63"]

# scanner tables read by fundx_data.extract (+ the F5 price extract): fingerprinted for every snapshot
SCANNER_TABLES = ["reference/securities_master", "reference/listings", "reference/issuers", "normalized/prices_daily/region=US",
                  "features/fundamentals_wide/currency_basis=LOCAL", "features/company_debt", "features/earnings_events",
                  "normalized/short_interest", "normalized/fails_to_deliver", "normalized/activist_filings", "scores/insider_signals",
                  "scores/moat", "scores/forecast_valuation", "features/sentiment_daily", "features/conformal_peer_scores",
                  "normalized/ccnews_articles", "normalized/macro_observations", "normalized/macro_series", "scores/cb_policy_rates",
                  "scores/cb_rate_cycle", "scores/cb_stance", "scores/cb_tone", "scores/cb_implied_paths", "scores/macro_regimes"]
# output table -> (as_of column, scanner table it comes from)
OUT_ASOF = {"daily": ("date", "normalized/prices_daily/region=US"), "fund": ("knowledge_date", "features/fundamentals_wide/currency_basis=LOCAL"),
            "debt": ("knowledge_date", "features/company_debt"), "earnings": ("knowledge_date", "features/earnings_events"),
            "short_interest": ("knowledge_date", "normalized/short_interest"), "ftd": ("knowledge_date", "normalized/fails_to_deliver"),
            "activist": ("knowledge_date", "normalized/activist_filings"), "insider": ("as_of_date", "scores/insider_signals"),
            "moat": ("as_of_date", "scores/moat"), "dcf": ("as_of_date", "scores/forecast_valuation"),
            "sentiment": ("date", "features/sentiment_daily"), "conformal": ("as_of_date", "features/conformal_peer_scores"),
            "ccnews_daily": ("date", "normalized/ccnews_articles"), "macro_obs": ("knowledge_date", "normalized/macro_observations"),
            "cb_rates": ("date", "scores/cb_policy_rates"), "cb_cycle": ("date", "scores/cb_rate_cycle"), "cb_stance": ("date", "scores/cb_stance"),
            "cb_tone": ("date", "scores/cb_tone"), "cb_paths": ("as_of", "scores/cb_implied_paths"),
            "scanner_regimes": ("date", "scores/macro_regimes"), "port_daily": ("date", "normalized/prices_daily/region=US")}
PRICE_TABLES = {"daily", "port_daily"}
NEEDS = {"F1": ["daily", "fund"], "F2": ["daily", "dcf"], "F3": ["daily", "fund", "debt", "earnings", "short_interest", "ftd", "insider"],
         "F4": ["daily", "activist"], "F5": ["port_daily", "macro_obs", "cb_cycle", "cb_rates"]}
LOCAL_INPUTS = {"french_monthly.parquet": fd.RAW / "french_monthly.parquet",     # Ken French (public, refreshed only by `fundx_data french`)
                "port_assets.parquet": fd.OUT / "port_assets.parquet"}          # F5 asset list frozen 2026-12-19


# ------------------------------------------------------------------ dates


def month_end_of(y: int, m: int) -> date:
    return date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)


def is_month_end(d: date) -> bool:
    return d == month_end_of(d.year, d.month)


def prev_month_end(today: date) -> date:
    return date(today.year, today.month, 1) - timedelta(days=1)


def next_month_end(d: date) -> date:
    return month_end_of(d.year + (d.month == 12), d.month % 12 + 1)


def last_weekday(d: date) -> date:
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def window_month_ends(d0: date, d1: date) -> list[date]:
    out, d = [], d0
    while d <= d1:
        out.append(d)
        d = next_month_end(d)
    return out


def snap_dir(D: date, root: Path = FWD) -> Path:
    return Path(root) / f"snap_{D.isoformat()}"


# ------------------------------------------------------------------ hashing / fingerprints


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _stat_tables(scanner: Path, tables: list[str]) -> dict[str, list[tuple[str, int, int]]]:
    out = {}
    for t in tables:
        base = scanner / t
        files = sorted(base.rglob("*.parquet")) if base.exists() else []
        out[t] = [(f.relative_to(scanner).as_posix(), f.stat().st_mtime_ns, f.stat().st_size) for f in files]
    return out


def fingerprint(scanner: Path, tables: list[str]) -> dict:
    """Per scanner table: every parquet file's relative path, mtime (UTC ISO), size and sha256 (read-only)."""
    out = {}
    for t, files in _stat_tables(scanner, tables).items():
        rows = []
        for rel, mt, sz in files:
            rows.append({"path": rel, "mtime": datetime.fromtimestamp(mt / 1e9, tz=UTC).isoformat(timespec="seconds"),
                         "size": sz, "sha256": sha256_file(scanner / rel)})
        out[t] = {"files": rows, "newest_mtime": max((r["mtime"] for r in rows), default=None)}
    return out


# ------------------------------------------------------------------ staleness


def table_asof(path: Path, col: str, taken: date) -> dict:
    """Source as_of of an extracted table: max of `col` over rows dated <= the snapshot day (future-dated rows, e.g.
    scheduled earnings, are counted, not used)."""
    lf = pl.scan_parquet(path).select(pl.col(col).cast(pl.Date, strict=False).alias("d"))
    r = lf.select(pl.col("d").filter(pl.col("d") <= taken).max().alias("asof"), pl.col("d").max().alias("max_raw"),
                  (pl.col("d") > taken).sum().alias("future_rows"), pl.len().alias("rows")).collect().to_dicts()[0]
    return {"asof": r["asof"].isoformat() if r["asof"] else None, "max_raw": r["max_raw"].isoformat() if r["max_raw"] else None,
            "future_rows": int(r["future_rows"] or 0), "rows": int(r["rows"])}


def assess(asof: dict[str, str | None], D: date, french_max_month: date | None = None) -> dict:
    """Staleness of a snapshot for month-end D (pure). asof: {table: ISO date or None}."""
    cut = D - timedelta(days=STALE_DAYS)
    lw = last_weekday(D)
    tables = {}
    for t, a in asof.items():
        d = date.fromisoformat(a) if a else None
        if t in PRICE_TABLES:
            stale = d is None or d < lw
            rule = f"prices must reach the last weekday <= D ({lw})"
        else:
            stale = d is None or d < cut
            rule = f"as_of >= D - {STALE_DAYS} d ({cut})"
        tables[t] = {"asof": a, "stale": bool(stale), "age_days": (D - d).days if d else None, "rule": rule}
    by_h = {}
    for h, need in NEEDS.items():
        bad = [t for t in need if tables.get(t, {"stale": True})["stale"]]
        by_h[h] = {"stale": bool(bad), "stale_inputs": bad}
    french = None
    if french_max_month is not None:
        lag = (D.year - french_max_month.year) * 12 + (D.month - french_max_month.month)
        french = {"max_month": french_max_month.isoformat(), "lag_months": lag, "stale": lag > 2,
                  "rule": "Ken French months must reach D - 2 months (publication lag ~1 month); refreshed only by `fundx_data french` (a download)"}
        if lag > 2:
            by_h["F5"]["stale"] = True
            by_h["F5"]["stale_inputs"].append("french_monthly")
    stale_tables = sorted(t for t, v in tables.items() if v["stale"] and any(t in n for n in NEEDS.values()))
    return {"month_end": D.isoformat(), "stale": bool(stale_tables) or bool(french and french["stale"]),
            "stale_tables": stale_tables, "tables": tables, "by_hypothesis": by_h, "french": french}


# ------------------------------------------------------------------ disk


def disk_check(root: Path, est_gb: float = EST_SNAPSHOT_GB, free_gb: float | None = None, fwd_gb: float | None = None) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if free_gb is None:
        free_gb = shutil.disk_usage(root).free / 1e9
    if fwd_gb is None:
        fwd_gb = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9
    ok_free = free_gb - est_gb >= MIN_FREE_GB
    ok_budget = fwd_gb + est_gb <= FWD_BUDGET_GB
    return {"free_gb": round(free_gb, 2), "fundx_forward_gb": round(fwd_gb, 3), "est_snapshot_gb": est_gb, "min_free_gb": MIN_FREE_GB,
            "fwd_budget_gb": FWD_BUDGET_GB, "ok": bool(ok_free and ok_budget),
            "reason": None if ok_free and ok_budget else ("free disk below 20 GB after the write" if not ok_free else "FUNDX forward folder over budget")}


# ------------------------------------------------------------------ snapshot


def extract_port(out_dir: Path) -> dict[str, int]:
    """F5 prices: the frozen 2026-12-19 asset list (port_assets.parquet), same SQL as fundx_portfolio.extract."""
    a = pl.read_parquet(LOCAL_INPUTS["port_assets.parquet"]).filter(pl.col("security_id").is_not_null())
    ids = ",".join(f"'{s}'" for s in a["security_id"].to_list())
    c = fd.con("800MB")
    n = fd.copy(c, f"""SELECT security_id, date, CAST(close AS DOUBLE) AS close, CAST(close AS DOUBLE) * adj_factor AS adj_close, split_factor AS sf
                FROM {fd.src('normalized/prices_daily/region=US')} WHERE security_id IN ({ids}) AND date >= DATE '1994-01-01' AND close > 0""",
                "port_daily", out_dir)
    c.close()
    return {"port_daily": n}


def default_extract(out_dir: Path) -> dict[str, int]:
    rows = fd.extract(out_dir)
    rows.update(extract_port(out_dir))
    for name, srcp in LOCAL_INPUTS.items():                     # local, non-scanner inputs: copied, never downloaded
        if srcp.exists():
            shutil.copy2(srcp, out_dir / name)
    return rows


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=fd.ROOT, capture_output=True, text=True, timeout=20, check=False).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def snapshot(D: date, *, today: date | None = None, root: Path = FWD, scanner: Path | None = None,
             extract_fn: Callable[[Path], dict[str, int]] | None = None, allow_late_days: int = CATCH_UP_DAYS,
             disk: dict | None = None, now: datetime | None = None) -> dict:
    """Write snap_<D> once. Returns the manifest. Raises ValueError (bad / early / too-late date), FileExistsError (exists),
    OSError (disk), RuntimeError (sources kept changing during the extraction)."""
    root = Path(root)
    scanner = Path(scanner) if scanner is not None else fd.SCANNER
    now = now or datetime.now(UTC)
    today = today or now.date()
    if not is_month_end(D):
        raise ValueError(f"{D} is not a calendar month-end")
    if today < D + timedelta(days=1):
        raise ValueError(f"too early: the snapshot of {D} runs on {D + timedelta(days=1)} or later (today {today})")
    late = (today - (D + timedelta(days=1))).days
    if late > allow_late_days:
        raise ValueError(f"{late} days late (> {allow_late_days}): pass a larger allow_late_days to take it anyway (vintage weaker)")
    target = snap_dir(D, root)
    if target.exists():
        raise FileExistsError(f"{target} exists: snapshots are never overwritten")
    fd._assert_out(target)
    dk = disk if disk is not None else disk_check(root)
    if not dk["ok"]:
        raise OSError(f"disk check failed: {dk['reason']} ({dk})")
    partial = root / f".snap_{D.isoformat()}.partial"
    with run_lock(root / f".snap_{D.isoformat()}.lock") as got:
        if not got:
            raise RuntimeError("another snapshot of this month-end is running")
        if partial.exists():
            shutil.rmtree(partial)                              # a crashed earlier attempt of ours
        extract_fn = extract_fn or default_extract
        changed: list[str] = []
        retried = False
        for attempt in range(2):
            partial.mkdir(parents=True)
            before = _stat_tables(scanner, SCANNER_TABLES)
            rows = extract_fn(partial)
            after = _stat_tables(scanner, SCANNER_TABLES)
            changed = sorted(t for t in SCANNER_TABLES if before.get(t) != after.get(t))
            if not changed:
                break
            shutil.rmtree(partial)                              # the scanner rewrote a table mid-copy: retry once
            retried = True
            if attempt == 1:
                raise RuntimeError(f"scanner tables changed during both extraction attempts: {changed}")
        sources = fingerprint(scanner, SCANNER_TABLES)
        outputs, asof = {}, {}
        for f in sorted(partial.glob("*.parquet")):
            name = f.stem
            o = {"rows": rows.get(name), "bytes": f.stat().st_size, "sha256": sha256_file(f)}
            if name in OUT_ASOF:
                col, srct = OUT_ASOF[name]
                o.update(table_asof(f, col, today))
                o["asof_col"], o["source_table"] = col, srct
                asof[name] = o["asof"]
            elif o["rows"] is None:
                o["rows"] = pl.scan_parquet(f).select(pl.len()).collect().item()
            outputs[name] = o
        french_max = None
        if (partial / "french_monthly.parquet").exists():
            ym = pl.scan_parquet(partial / "french_monthly.parquet").select(pl.col("yyyymm").max()).collect().item()
            french_max = month_end_of(int(ym) // 100, int(ym) % 100) if ym else None
        st = assess(asof, D, french_max)
        dcf_meta = {}
        if (partial / "dcf.parquet").exists():
            x = pl.scan_parquet(partial / "dcf.parquet").select(pl.col("as_of_date").max().alias("a"), pl.col("computed_at").max().alias("c")).collect().to_dicts()[0]
            dcf_meta = {"max_as_of": str(x["a"]), "max_computed_at": str(x["c"]),
                        "note": "scores/forecast_valuation is rewritten in place by the scanner: this snapshot is the only record of this vintage"}
        man = {"schema": SCHEMA, "month_end": D.isoformat(), "taken_at_utc": now.isoformat(timespec="seconds"), "taken_day": today.isoformat(),
               "late_days": late, "late": late > 0, "scanner_root": str(scanner), "git_head": _git_head(),
               "code_sha256": {m: sha256_file(Path(__file__).with_name(m)) for m in ("fundx_data.py", "fundx_feed.py", "fundx_panel.py")},
               "sources": sources, "outputs": outputs, "staleness": st, "dcf_vintage": dcf_meta, "disk": dk,
               "stale": st["stale"], "retried_after_source_change": retried}
        atomic_write_text(partial / "manifest.json", json.dumps(man, indent=1, default=str))
        os.replace(partial, target)
    return man


def load_manifest(snap: Path, verify: bool = True) -> dict:
    """Manifest of a snapshot; verify=True re-hashes every output (proves the files are the recorded vintage)."""
    man = json.loads((Path(snap) / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != SCHEMA:
        raise ValueError(f"{snap}: unknown manifest schema {man.get('schema')}")
    if verify:
        for name, o in man["outputs"].items():
            p = Path(snap) / f"{name}.parquet"
            if not p.exists() or sha256_file(p) != o["sha256"]:
                raise ValueError(f"{snap}: {name}.parquet does not match its manifest sha256")
    man["_manifest_sha256"] = sha256_file(Path(snap) / "manifest.json")
    return man


def snapshots(root: Path = FWD) -> list[Path]:
    return sorted(p for p in Path(root).glob("snap_*") if (p / "manifest.json").exists())


def status(D: date, scanner: Path | None = None, today: date | None = None) -> dict:
    """Read-only staleness of the scanner sources for month-end D (no snapshot written)."""
    import duckdb

    scanner = Path(scanner) if scanner is not None else fd.SCANNER
    today = today or datetime.now(UTC).date()
    c = duckdb.connect()
    c.execute("SET threads=2; SET memory_limit='600MB';")
    asof, detail = {}, {}
    for name, (col, t) in OUT_ASOF.items():
        if name in ("port_daily",):
            continue
        p = (scanner / t).as_posix()
        try:
            r = c.execute(f"SELECT max(CAST({col} AS DATE)) FILTER (WHERE CAST({col} AS DATE) <= DATE '{today}'), max(CAST({col} AS DATE)) "
                          f"FROM read_parquet('{p}/**/*.parquet', hive_partitioning=true, union_by_name=true)").fetchone()
            asof[name] = r[0].isoformat() if r[0] else None
            detail[name] = {"asof": asof[name], "max_raw": r[1].isoformat() if r[1] else None, "source_table": t}
        except Exception as e:  # noqa: BLE001
            asof[name], detail[name] = None, {"error": repr(e)[:200], "source_table": t}
    c.close()
    asof["port_daily"] = asof.get("daily")
    fm_ = None
    if LOCAL_INPUTS["french_monthly.parquet"].exists():
        ym = pl.scan_parquet(LOCAL_INPUTS["french_monthly.parquet"]).select(pl.col("yyyymm").max()).collect().item()
        fm_ = month_end_of(int(ym) // 100, int(ym) % 100)
    st = assess(asof, D, fm_)
    st["sources"] = detail
    newest = _stat_tables(scanner, SCANNER_TABLES)
    st["newest_mtime"] = {t: (datetime.fromtimestamp(max(x[1] for x in v) / 1e9, tz=UTC).isoformat(timespec="seconds") if v else None)
                          for t, v in newest.items()}
    return st


# ------------------------------------------------------------------ cross-section at D (signals)


@contextlib.contextmanager
def _dirs(raw: Path, out: Path) -> Iterator[None]:
    """Point the FUNDX modules' RAW / OUT at a snapshot work area for the duration (restored after)."""
    from ai_trader.research import fundx_macro as fm
    from ai_trader.research import fundx_panel as fp
    from ai_trader.research import fundx_portfolio as fpo
    from ai_trader.research import fundx_signals as fs
    mods = [fd, fp, fs, fm, fpo]
    saved = [(m, m.__dict__.get("RAW"), m.__dict__.get("OUT")) for m in mods]
    try:
        for m in mods:
            if "RAW" in m.__dict__:
                m.RAW = Path(raw)
            if "OUT" in m.__dict__:
                m.OUT = Path(out)
        yield
    finally:
        for m, r, o in saved:
            if r is not None:
                m.RAW = r
            if o is not None:
                m.OUT = o


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def work_raw(snap: Path, work: Path, cap: date, daily_from: date | None = None) -> Path:
    """work/raw: hard links to the snapshot tables, with the price tables cut at `cap` (no row after D is ever read)."""
    wr = Path(work) / "raw"
    if wr.exists():
        shutil.rmtree(wr)
    wr.mkdir(parents=True)
    for f in Path(snap).glob("*.parquet"):
        if f.stem in PRICE_TABLES:
            lf = pl.scan_parquet(f).filter(pl.col("date") <= cap)
            if daily_from is not None and f.stem == "daily":
                lf = lf.filter(pl.col("date") >= daily_from)
            lf.sink_parquet(wr / f.name)
        else:
            _link(f, wr / f.name)
    return wr


def trading_month_end(snap: Path, D: date) -> date | None:
    """Last trading day of D's calendar month present in the snapshot prices (>= 300 names printed), or None."""
    lf = pl.scan_parquet(Path(snap) / "daily.parquet").filter((pl.col("date") <= D) & (pl.col("date") >= date(D.year, D.month, 1)))
    days = lf.group_by("date").agg(pl.len().alias("n")).filter(pl.col("n") >= 300).select(pl.col("date").max()).collect().item()
    return days


def cross_section(snap: Path, D: date, work: Path, history_days: int = 1000) -> pl.DataFrame:
    """Eligible U_US cross-section at the trading month-end of D with the registered FUNDX characteristics, built by
    fundx_panel.build_panel from the snapshot (prices cut at D, the last ~1000 calendar days; returns empty)."""
    from ai_trader.research import fundx_panel as fp
    Dt = trading_month_end(snap, D)
    if Dt is None or Dt < last_weekday(D):
        raise ValueError(f"snapshot prices do not reach the last trading day of {D} (last day in month: {Dt}); no cross-section")
    wr = work_raw(snap, work, Dt, Dt - timedelta(days=history_days))
    wo = Path(work) / "out"
    if wo.exists():
        shutil.rmtree(wo)
    wo.mkdir(parents=True)
    with _dirs(wr, wo):
        fp.build_panel(only=[Dt], open_end=Dt)
    p = pl.read_parquet(wo / "panel.parquet")
    return p.filter(pl.col("D") == Dt)


def rank_gauss_col(x: np.ndarray) -> np.ndarray:
    from ai_trader.research.fundx_signals import rank_gauss
    return np.nan_to_num(rank_gauss(np.asarray(x, float)), nan=0.0)


def f1_composite(df: pl.DataFrame) -> np.ndarray:
    """H-FUNDX-F1: mean of the per-month rank-gauss scores of S3, S4, S6 over the eligible cross-section; missing -> 0."""
    return np.mean([rank_gauss_col(df[s].cast(pl.Float64).to_numpy()) for s in Q_SIGS], axis=0)


def load_f3_model(path: Path = MODEL_F3, meta: Path = MODEL_F3_META) -> dict:
    want = json.loads(Path(meta).read_text(encoding="utf-8"))["sha256"]
    got = sha256_file(path)
    if got != want:
        raise ValueError(f"F3 model sha256 {got} != registered {want}")
    obj = pickle.loads(Path(path).read_bytes())
    obj["sha256"] = got
    return obj


def load_f3_ridge(path: Path = MODEL_F3_RIDGE, meta: Path = MODEL_F3_RIDGE_META, pinned: str | None = None) -> dict:
    """The frozen F3 ridge baseline; refuses unless the file's sha256 equals both the manifest's and the pinned one
    (F3_RIDGE_SHA256) and the unpickled coefficients equal the manifest's."""
    pinned = F3_RIDGE_SHA256 if pinned is None else pinned
    man = json.loads(Path(meta).read_text(encoding="utf-8"))
    got = sha256_file(path)
    if got != man["sha256"] or got != pinned:
        raise ValueError(f"F3 ridge sha256 {got} != manifest {man['sha256']} / pinned {pinned}")
    obj = pickle.loads(Path(path).read_bytes())
    m = obj["model"]
    if (obj["features"] != man["features"] or not np.array_equal(np.asarray(m.coef_, float), np.asarray(man["coef"], float))
            or float(m.intercept_) != float(man["intercept"])):
        raise ValueError("F3 ridge pickle does not match its manifest (features / coefficients)")
    obj["sha256"] = got
    return obj


def f3_predict(df: pl.DataFrame, model: dict) -> np.ndarray:
    """H-FUNDX-F3: frozen GBR(d3) (or the frozen ridge baseline) on the 14 F1 signals, rank-gauss per month over the
    eligible cross-section, NaN -> 0."""
    X = np.column_stack([rank_gauss_col(df[s].cast(pl.Float64).to_numpy()) for s in model["features"]])
    return model["model"].predict(X)


def bybit_map() -> dict[str, str]:
    """Scanner ticker -> Bybit US stock perp (the frozen 2026-12-19 instruments list, as fundx_signals.load_panel)."""
    by = json.loads((fd.OUT.parent / "dcxt" / "universe.json").read_text(encoding="utf-8"))["symbols"]
    tick = {r["underlying"].replace(".", "-").upper(): s for s, r in by.items() if r["type"] == "stock" and r["region"] == "US"}
    tick.update({r["underlying"].upper(): s for s, r in by.items() if r["type"] == "stock" and r["region"] == "US"})
    return tick


def finish_signals(p: pl.DataFrame, model: dict | None, tick: dict[str, str], ridge: dict | None = None) -> pl.DataFrame:
    """Cleaned eligible cross-section (2026-12-21 mcap unit-error rule) + the forward signals; no return column."""
    from ai_trader.research.fundx_signals import drop_mcap_unit_errors
    p = p.drop([c for c in RET_COLS if c in p.columns])
    p = drop_mcap_unit_errors(p)
    p = p.with_columns(pl.col("ticker").str.to_uppercase().replace_strict(tick, default=None).alias("bybit"))
    p = p.with_columns(pl.Series("F1_qcomp", f1_composite(p)), pl.col("S11_dcf").alias("F2_dcf"))
    if model is not None:
        p = p.with_columns(pl.Series("F3_gbr", f3_predict(p, model)))
    if ridge is not None:
        p = p.with_columns(pl.Series("F3_ridge", f3_predict(p, ridge)))
    return p


def signals(D: date, root: Path = FWD, dry_run: bool = False, keep_work: bool = False) -> dict:
    """Freeze the forward signals of month-end D from snap_<D> only. Writes signals_<D>.parquet + .json (never overwritten,
    except dry runs, which write to dryrun_signals_<D>.*)."""
    snap = snap_dir(D, root)
    man = load_manifest(snap)
    if man["month_end"] != D.isoformat():
        raise ValueError("manifest month-end mismatch")
    tag = "dryrun_signals" if dry_run else "signals"
    out_p = Path(root) / "signals" / f"{tag}_{D.isoformat()}.parquet"
    if out_p.exists() and not dry_run:
        raise FileExistsError(f"{out_p} exists")
    work = Path(root) / "work" / f"{tag}_{D.isoformat()}"
    meta: dict = {"month_end": D.isoformat(), "snapshot": snap.name, "manifest_sha256": man["_manifest_sha256"], "dry_run": dry_run,
                  "snapshot_stale": man["stale"], "stale_by_hypothesis": man["staleness"]["by_hypothesis"], "late_days": man["late_days"],
                  "pre_window": D < WIN_START, "computed_at_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    try:
        p = cross_section(snap, D, work)
        model = load_f3_model() if MODEL_F3.exists() else None
        ridge = load_f3_ridge() if MODEL_F3_RIDGE.exists() else None          # a hash mismatch raises: no signals
        p = finish_signals(p, model, bybit_map(), ridge)
        meta.update({"D_trade": str(p["D"][0]) if p.height else None, "n_eligible": p.height, "n_bybit": int(p["bybit"].is_not_null().sum()),
                     "n_dcf": int(p["F2_dcf"].is_not_null().sum()), "f3_model_sha256": model["sha256"] if model else None,
                     "f3_ridge": "frozen" if ridge else "missing (artefact absent)", "f3_ridge_sha256": ridge["sha256"] if ridge else None,
                     "coverage": {s: int(p[s].is_not_null().sum()) for s in [c for c in p.columns if c.startswith("S") and "_" in c]}})
        atomic_write_parquet(p, out_p)
        try:
            meta["F5"] = f5_book(snap, D, work, Path(root) / "signals" / f"{tag}_F5_{D.isoformat()}.parquet")
        except Exception as e:  # noqa: BLE001 - F5 failure must not lose the F1-F4 freeze; recorded
            meta["F5"] = {"error": repr(e)[:400]}
    finally:
        if not keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)
    atomic_write_text(out_p.with_suffix(".json"), json.dumps(meta, indent=1, default=str))
    return meta


# ------------------------------------------------------------------ F5 book at D


def f5_book(snap: Path, D: date, work: Path, out_path: Path) -> dict:
    """H-FUNDX-F5 weights at calendar month-end D: mu = B x sum_s p_s lambda(s) (p_s = current quadrant probabilities from
    fundx_macro.current_read at D on the snapshot's macro vintages), L/S MV at 10 % ex-ante vol; paired baselines EW
    long-only and inverse-vol. Prices cut at D; Ken French months as in the snapshot (lag recorded)."""
    from ai_trader.research import fundx_macro as fm
    from ai_trader.research import fundx_portfolio as fpo
    wr = work_raw(snap, Path(work) / "f5", D)
    wo = Path(work) / "f5" / "out"
    wo.mkdir(parents=True, exist_ok=True)
    if not (Path(snap) / "port_assets.parquet").exists() or not (Path(snap) / "french_monthly.parquet").exists():
        raise FileNotFoundError("snapshot lacks port_assets.parquet / french_monthly.parquet")
    shutil.copy2(Path(snap) / "port_assets.parquet", wo / "port_assets.parquet")
    with _dirs(wr, wo):
        state = fm.build_state(D)
        state.write_parquet(wo / "macro_state.parquet")
        bs = fm.block_scores(state, fm.clusters(state))
        sc = fm.scenarios(bs.drop("_loadings"), state)
        sc.write_parquet(wo / "scenarios.parquet")
        cur = fm.current_read(as_of=D)
        a, m, d = fpo.monthly_panel()
        ff = fpo.french()
        lam, _, ns = fpo.scenario_premia(sc, ff, D)
        B = fpo.betas(m, ff, a, D)
        recent = set(d.filter(pl.col("date") > D - timedelta(days=10))["security_id"].unique().to_list())
        alive = [sid for sid in B if sid in recent]
        ids, S = fpo.cov_at(d, alive, D)
    p = cur["p_quadrant"]
    lam_b = sum(p[s] * lam[s] for s in fm.QSTATES)
    ind_of = dict(zip(a["security_id"].to_list(), a["ff_ind"].to_list(), strict=True))
    sym_of = dict(zip(a["security_id"].to_list(), a["symbol"].to_list(), strict=True))
    mu = fpo.mu_vec(ids, B, lam_b, ind_of)
    books = {"ls": fpo.long_short(mu, S), "lo": fpo.long_only(mu, S), "iv": fpo.inv_vol(S), "ew": np.full(len(ids), 1 / max(len(ids), 1))}
    w = pl.DataFrame({"security_id": ids, "symbol": [sym_of[i] for i in ids], "mu": mu, **{f"w_{k}": v for k, v in books.items()}})
    atomic_write_parquet(w, out_path)
    ffmax = ff["M"].max()
    return {"weights": out_path.name, "n_assets": len(ids), "p_quadrant": p, "lambda_months": ns, "french_max_month": str(ffmax),
            "exante_vol_ls": float(math.sqrt(max(books["ls"] @ S @ books["ls"], 0) * 12)), "gross_ls": float(np.abs(books["ls"]).sum()),
            "net_ls": float(books["ls"].sum()), "state_month_end": cur.get("state_month_end")}


# ------------------------------------------------------------------ outcomes (latest snapshot)


def daily_window(daily: pl.DataFrame, ids: list[str]) -> dict:
    """Wide matrices over the rows given (already windowed): calendar = days with >= 300 names; bad prints masked exactly
    as fundx_panel.build_mats (jump > log 3 reversed next day); log adj close and close forward-filled."""
    from ai_trader.research.fundx_panel import BAD_JUMP, ffill
    cnt = daily.group_by("date").len()
    days = np.array(sorted(cnt.filter(pl.col("len") >= 300)["date"].to_list()), dtype="datetime64[D]")
    col = {s: i for i, s in enumerate(ids)}
    nd, ns = len(days), len(ids)
    la = np.full((nd, ns), np.nan)
    cl = np.full((nd, ns), np.nan)
    dmap = pl.DataFrame({"date": pl.Series("date", days).cast(pl.Date), "r": np.arange(nd, dtype=np.int32)})
    smap = pl.DataFrame({"security_id": ids, "c": np.arange(ns, dtype=np.int32)})
    j = daily.join(dmap, on="date").join(smap, on="security_id")
    r, c = j["r"].to_numpy(), j["c"].to_numpy()
    la[r, c] = np.log(j["adj_close"].to_numpy())
    cl[r, c] = j["close"].to_numpy()
    traded = ~np.isnan(la)
    if nd > 2:
        r1 = np.diff(la, axis=0)
        bad = (np.abs(r1[:-1]) > BAD_JUMP) & (np.abs(r1[1:]) > BAD_JUMP) & (np.sign(r1[:-1]) != np.sign(r1[1:]))
        bi, bj = np.nonzero(bad)
        la[bi + 1, bj] = np.nan
        cl[bi + 1, bj] = np.nan
        traded[bi + 1, bj] = False
    return {"days": days, "col": col, "la": ffill(la), "cl": ffill(cl), "traded": traded}


def sector_cum(W: dict, sec_of: np.ndarray, is_common: np.ndarray, min_px: float = 5.0) -> tuple[np.ndarray, dict[str, int]]:
    """Cumulative EW daily log return per sector (alive common stocks, close >= 5), as fundx_panel.build_panel."""
    la, cl, tr = W["la"], W["cl"], W["traded"]
    nd = la.shape[0]
    r1 = np.vstack([np.full((1, la.shape[1]), np.nan), np.diff(la, axis=0)])
    r1[~tr] = np.nan
    sectors = sorted(set(sec_of[is_common]))
    out = np.zeros((nd, len(sectors)))
    for k, s in enumerate(sectors):
        msk = (sec_of == s) & is_common
        x = np.where((cl[:, msk] >= min_px) & tr[:, msk], r1[:, msk], np.nan)
        with np.errstate(all="ignore"):
            out[:, k] = np.nan_to_num(np.nanmean(x, axis=1))
    out[0] = 0.0
    return np.cumsum(out, axis=0), {s: k for k, s in enumerate(sectors)}


def h21_returns(W: dict, ids: list[str], D_trade: date) -> np.ndarray | None:
    """Registered period return: close(first trading day after D) -> close(first trading day after the next month's last
    trading day). None while the next month is not complete in the data."""
    days = W["days"]
    i = int(np.searchsorted(days, np.datetime64(D_trade, "D")))
    if i >= len(days) or days[i] != np.datetime64(D_trade, "D"):
        return None
    k0 = i + 1
    nm = days.astype("datetime64[M]") == (np.datetime64(D_trade, "M") + np.timedelta64(1, "M"))
    if not nm.any():
        return None
    k1 = int(np.nonzero(nm)[0][-1]) + 1
    if k1 >= len(days):
        return None                                              # next month not finished (no day after it yet)
    cc = np.array([W["col"].get(s, -1) for s in ids])
    r = W["la"][k1, cc] - W["la"][k0, cc]
    r[cc < 0] = np.nan                                           # security unknown to the latest snapshot
    return r


def ic_rows(sig: pl.DataFrame, r21: np.ndarray, D: date) -> list[dict]:
    """Per-month ICs of the forward signals vs AR_sec h21 (sector EW mean over the eligible cross-section)."""
    from scipy import stats
    p = sig.with_columns(pl.Series("r21", r21)).with_columns((pl.col("r21") - pl.col("r21").mean().over("sector_id")).alias("ar_r21"))
    out = []
    for hid, col, min_n in (("H-FUNDX-F1", "F1_qcomp", 30), ("H-FUNDX-F2", "F2_dcf", 10), ("H-FUNDX-F3", "F3_gbr", 30),
                            (F3_RIDGE_HID, "F3_ridge", 30)):
        if col not in p.columns:
            continue
        for subset, q in (("U_US", p), ("U_BY", p.filter(pl.col("bybit").is_not_null()))):
            x = q[col].cast(pl.Float64).to_numpy()
            y = q["ar_r21"].cast(pl.Float64).to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            need = min_n if subset == "U_US" else 10
            ic = float(stats.spearmanr(x[ok], y[ok]).statistic) if ok.sum() >= need and np.nanstd(x[ok]) > 0 else float("nan")
            out.append({"hid": hid, "subset": subset, "month_end": D, "ic": ic, "n": int(ok.sum())})
    return out


def verdict_ic(ics: list[float], months_needed: int = 9, interim: bool = False) -> dict:
    """F1-F3 rule: NW(1) t of the monthly IC, one-sided; supports iff t > 1.645 after >= 9 months; contradicts iff mean
    IC <= 0; else inconclusive. Before 9 months: 'running' and no statistic unless interim (labelled, never a verdict)."""
    from ai_trader.research.fundx_signals import nw_t
    x = np.array([v for v in ics if np.isfinite(v)])
    if len(x) < months_needed and not interim:
        return {"status": "running", "months": len(x), "months_needed": months_needed}
    m, t, n = nw_t(x, 1)
    if len(x) < months_needed:
        return {"status": "interim (not a verdict)", "months": n, "mean_ic": m, "t_nw1": t}
    v = "supports" if t > 1.645 else ("contradicts" if m <= 0 else "inconclusive")
    return {"status": "complete", "verdict": v, "months": n, "mean_ic": m, "t_nw1": t}


def verdict_f4(car: np.ndarray, month: list, interim: bool = False, complete: bool = False) -> dict:
    """F4 rule: monthly-clustered mean CAR(+2,+63), NW(3) t one-sided negative; supports iff t < -1.645 with >= 100 events;
    contradicts iff mean >= 0; else inconclusive. Winsorised 1/99 reported."""
    from ai_trader.research.fundx_signals import nw_t
    ok = np.isfinite(car)
    car, month = car[ok], np.array(month, dtype=object)[ok]
    if not complete and not interim:
        return {"status": "running", "events": len(car)}
    def clustered(v: np.ndarray) -> tuple[float, float, int]:
        ms = sorted(set(month))
        return nw_t(np.array([v[month == mm].mean() for mm in ms]), 3)
    m, t, n = clustered(car)
    lo, hi = (np.percentile(car, [1, 99]) if len(car) else (np.nan, np.nan))
    mw, tw, _ = clustered(np.clip(car, lo, hi)) if len(car) else (np.nan, np.nan, 0)
    res = {"events": len(car), "months": n, "mean_car": m, "t_nw3": t, "mean_car_wins": mw, "t_wins": tw}
    if not complete:
        return {"status": "interim (not a verdict)", **res}
    v = "supports" if (t < -1.645 and len(car) >= F4_MIN_EVENTS) else ("contradicts" if m >= 0 else "inconclusive")
    return {"status": "complete", "verdict": v, **res}


def verdict_f5(net: list[float], interim: bool = False) -> dict:
    """F5 rule: NW(3) t of the monthly net L/S return, one-sided; supports iff t > 1.645 after 12 months; contradicts iff
    mean <= 0; else inconclusive."""
    from ai_trader.research.fundx_signals import nw_t
    x = np.array([v for v in net if np.isfinite(v)])
    if len(x) < 12 and not interim:
        return {"status": "running", "months": len(x), "months_needed": 12}
    m, t, n = nw_t(x, 3)
    if len(x) < 12:
        return {"status": "interim (not a verdict)", "months": n, "mean": m, "t_nw3": t}
    return {"status": "complete", "verdict": "supports" if t > 1.645 else ("contradicts" if m <= 0 else "inconclusive"),
            "months": n, "mean": m, "t_nw3": t}


def score(root: Path = FWD, interim: bool = False) -> dict:
    """Outcomes of every frozen in-window signal month from the LATEST snapshot's prices. Month-ends before 2026-12-31 are
    never scored. Writes scores/ic_monthly.parquet, f4_events.parquet, f5_monthly.parquet and scores/summary.json."""
    root = Path(root)
    snaps = snapshots(root)
    if not snaps:
        return {"status": "no snapshot"}
    latest = snaps[-1]
    man = load_manifest(latest)
    sig_files = sorted((root / "signals").glob("signals_????-??-??.parquet"))
    months = [(date.fromisoformat(f.stem.split("_")[1]), f) for f in sig_files]
    months = [(D, f) for D, f in months if WIN_START <= D <= F5_END]
    out_dir = root / "scores"
    res: dict = {"latest_snapshot": latest.name, "latest_manifest_sha256": man["_manifest_sha256"], "months_frozen": [str(D) for D, _ in months]}
    secs = pl.read_parquet(latest / "secs.parquet")
    W = None
    ic_all: list[dict] = []
    if months:
        d0 = min(min(D for D, _ in months), F4_FILED[0]) - timedelta(days=15)
        daily = (pl.scan_parquet(latest / "daily.parquet").select("security_id", "date", "close", "adj_close")
                 .filter(pl.col("date") >= d0).collect())
        W = daily_window(daily, secs["security_id"].to_list())
        del daily
        for D, f in months:
            if D > WIN_END:
                continue
            sig = pl.read_parquet(f)
            r = h21_returns(W, sig["security_id"].to_list(), sig["D"][0])
            if r is not None:
                ic_all += ic_rows(sig, r, D)
    if ic_all:
        atomic_write_parquet(pl.DataFrame(ic_all), out_dir / "ic_monthly.parquet")
    res["F1_F3"] = {}
    for hid in ("H-FUNDX-F1", "H-FUNDX-F2", "H-FUNDX-F3"):
        for subset in ("U_US", "U_BY"):
            ics = [r["ic"] for r in ic_all if r["hid"] == hid and r["subset"] == subset]
            res["F1_F3"][f"{hid}:{subset}"] = verdict_ic(ics, 9, interim)
    # paired baselines of F3 (registration: F1 composite and ridge, reported): same gating as the verdict (no statistic
    # before 9 months unless interim)
    res["F3_ridge_baseline"] = {}
    for subset in ("U_US", "U_BY"):
        v = verdict_ic([r["ic"] for r in ic_all if r["hid"] == F3_RIDGE_HID and r["subset"] == subset], 9, interim)
        v.pop("verdict", None)
        res["F3_ridge_baseline"][subset] = {**v, "role": "paired baseline (reported, no verdict)"}
    f3_months = sum(np.isfinite(r["ic"]) for r in ic_all if r["hid"] == "H-FUNDX-F3" and r["subset"] == "U_US")
    if ic_all and (interim or f3_months >= 9):
        g = {D: {r["hid"]: r["ic"] for r in ic_all if r["month_end"] == D and r["subset"] == "U_US"} for D in {r["month_end"] for r in ic_all}}
        for base, key in (("H-FUNDX-F1", "F3_minus_F1_ic_mean"), (F3_RIDGE_HID, "F3_minus_ridge_ic_mean")):
            d3 = [v["H-FUNDX-F3"] - v[base] for v in g.values() if "H-FUNDX-F3" in v and base in v]
            res[key] = float(np.nanmean(d3)) if d3 and np.isfinite(d3).any() else None
    res["F4"] = score_f4(root, latest, W, secs, interim) if W is not None else {"status": "running", "events": 0}
    res["F5"] = score_f5(root, latest, interim)
    atomic_write_text(out_dir / "summary.json", json.dumps(res, indent=1, default=str))
    return res


def score_f4(root: Path, latest: Path, W: dict, secs: pl.DataFrame, interim: bool) -> dict:
    """Initial 13D filings (filed in the registered window) on U_US names (eligible at the latest frozen month-end before the
    filing; close >= 5 the day before): CAR(+2,+63) vs the sector EW, from the latest snapshot."""
    act = pl.read_parquet(latest / "activist.parquet").filter(pl.col("filed_date").is_between(*F4_FILED)).select("security_id", "filed_date").unique()
    elig = {}
    for f in sorted((Path(root) / "signals").glob("signals_????-??-??.parquet")):
        D = date.fromisoformat(f.stem.split("_")[-1])
        if D >= date(2026, 11, 30):
            elig[D] = set(pl.read_parquet(f, columns=["security_id"])["security_id"].to_list())
    sec_of = secs["sector_id"].fill_null("_none").to_numpy()
    is_common = (secs["security_type"] != "etf").to_numpy()
    cum, kmap = sector_cum(W, sec_of, is_common)
    days, la, cl = W["days"], W["la"], W["cl"]
    rows = []
    for sid, fdt in act.iter_rows():
        prior = [D for D in elig if D < fdt]
        if not prior or sid not in elig[max(prior)] or sid not in W["col"]:
            continue
        c = W["col"][sid]
        k = kmap.get(sec_of[c])
        ii = int(np.searchsorted(days, np.datetime64(fdt, "D")))
        if k is None or ii < 1 or ii + 1 >= len(days):
            continue
        px = cl[ii - 1, c]
        if not np.isfinite(px) or px < 5:
            continue
        car = ((la[ii + 63, c] - la[ii + 1, c]) - (cum[ii + 63, k] - cum[ii + 1, k])) if ii + 63 < len(days) else np.nan
        rows.append({"security_id": sid, "filed_date": fdt, "px_before": float(px), "car_2_63": float(car), "month": fdt.replace(day=1)})
    ev = pl.DataFrame(rows, schema={"security_id": pl.Utf8, "filed_date": pl.Date, "px_before": pl.Float64, "car_2_63": pl.Float64, "month": pl.Date})
    atomic_write_parquet(ev, Path(root) / "scores" / "f4_events.parquet")
    last_needed = F4_FILED[1]
    ii_last = int(np.searchsorted(days, np.datetime64(last_needed, "D")))
    complete = ii_last + 63 < len(days) and days[-1] > np.datetime64(last_needed, "D")
    return verdict_f4(ev["car_2_63"].to_numpy(), ev["month"].to_list(), interim, complete)


def score_f5(root: Path, latest: Path, interim: bool) -> dict:
    """Next-month net return of the frozen F5 books (perp price return, fee 2.75 bp + modelled half-spread on turnover vs
    the drifted previous book, frozen funding), from the latest snapshot's prices."""
    from ai_trader.research import fundx_portfolio as fpo
    files = sorted((Path(root) / "signals").glob("signals_F5_????-??-??.parquet"))
    files = [(date.fromisoformat(f.stem.split("_")[-1]), f) for f in files]
    files = [(D, f) for D, f in files if WIN_START <= D <= F5_END]
    if not files:
        return verdict_f5([], interim)
    wo = Path(root) / "work" / "score_f5"
    wo.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest / "port_assets.parquet", wo / "port_assets.parquet")
    with _dirs(latest, wo):
        a, m, _ = fpo.monthly_panel()
    shutil.rmtree(wo, ignore_errors=True)
    ci = fpo.costs_inputs(a)
    sym_of = dict(zip(a["security_id"].to_list(), a["symbol"].to_list(), strict=True))
    nxt = {(r["security_id"], r["M"]): r["r_px_next"] for r in m.select("security_id", "M", "r_px_next").to_dicts()}
    port_max = pl.scan_parquet(latest / "port_daily.parquet").select(pl.col("date").max()).collect().item()
    prev = {k: {} for k in ("ls", "lo", "iv", "ew")}
    rows = []
    for D, f in files:
        w = pl.read_parquet(f)
        ids = w["security_id"].to_list()
        if port_max is None or port_max < last_weekday(next_month_end(D)):
            break                                                # month after D not complete in the latest snapshot
        rp_raw = [nxt.get((i, D)) for i in ids]
        rp = np.array([math.exp(v) - 1 if v is not None else 0.0 for v in rp_raw])
        hs = np.array([ci.get(sym_of[i], (5.0, 0.0))[0] for i in ids])
        fu = np.array([ci.get(sym_of[i], (5.0, 0.0))[1] for i in ids])
        row = {"month_end": D, "n_assets": len(ids), "n_missing_next": int(sum(v is None for v in rp_raw))}
        for k in ("ls", "lo", "iv", "ew"):
            wk = w[f"w_{k}"].to_numpy()
            w_old = np.array([prev[k].get(i, 0.0) for i in ids])
            cost = float(np.sum(np.abs(wk - w_old) * (fpo.FEE_BP + hs)) / 1e4)          # as fundx_portfolio.run
            row[f"{k}_net"] = float(wk @ rp) - float(np.sum(wk * fu)) - cost
            g = wk * (1 + rp)
            denom = 1 + float(wk @ rp) if k != "ls" else 1.0
            prev[k] = {i: float(v / denom) for i, v in zip(ids, g, strict=True)}
        rows.append(row)
    if rows:
        atomic_write_parquet(pl.DataFrame(rows), Path(root) / "scores" / "f5_monthly.parquet")
    out = verdict_f5([r["ls_net"] for r in rows], interim)
    if interim and rows:
        out["baselines_mean"] = {k: float(np.mean([r[f"{k}_net"] for r in rows])) for k in ("lo", "iv", "ew")}
    return out


# ------------------------------------------------------------------ daily loop


def auto(today: date | None = None, root: Path = FWD, catch_up: int = CATCH_UP_DAYS, run_signals: bool = True,
         run_score: bool = True, snap_fn: Callable[..., dict] | None = None, signals_fn: Callable[..., dict] | None = None) -> dict:
    """Daily check: on the first pass after a month-end (within `catch_up` days) take the snapshot of the previous month-end,
    freeze its signals, then refresh the scores; otherwise do nothing (cheap)."""
    today = today or datetime.now(UTC).date()
    D = prev_month_end(today)
    late = (today - (D + timedelta(days=1))).days
    out: dict = {"today": today.isoformat(), "month_end": D.isoformat(), "late_days": late}
    if snap_dir(D, root).exists():
        out["snapshot"] = "exists"
    elif late > catch_up:
        out["snapshot"] = f"missed (more than {catch_up} days after {D}; take it by hand with --allow-late if wanted)"
        return out
    else:
        man = (snap_fn or snapshot)(D, today=today, root=root, allow_late_days=catch_up)
        out["snapshot"] = "written"
        out["stale"] = man["stale"]
        out["stale_tables"] = man["staleness"]["stale_tables"]
    sigp = Path(root) / "signals" / f"signals_{D.isoformat()}.parquet"
    errp = sigp.with_name(f"signals_{D.isoformat()}.error.json")
    if run_signals and snap_dir(D, root).exists() and not sigp.exists() and not errp.exists() and D >= WIN_START:
        try:
            out["signals"] = (signals_fn or signals)(D, root=root)
        except Exception as e:  # noqa: BLE001 - e.g. stale prices: recorded once (snapshots never change), snapshot kept
            out["signals"] = {"error": repr(e)[:400]}
            atomic_write_text(errp, json.dumps({"month_end": D.isoformat(), "error": repr(e)[:2000], "at": today.isoformat()}, indent=1))
    if run_score and out.get("snapshot") == "written":
        out["score"] = score(root)
    return out


def _arg(a: list[str], k: str, default: str | None = None) -> str | None:
    if k in a:
        i = a.index(k)
        return a[i + 1] if i + 1 < len(a) else default
    return default


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["auto"]
    me = _arg(a, "--month-end")
    D = date.fromisoformat(me) if me else None
    cmd = a[0]
    if cmd == "status":
        print(json.dumps(status(D or prev_month_end(datetime.now(UTC).date())), indent=1, default=str))
    elif cmd == "snapshot":
        if D is None:
            raise SystemExit("snapshot needs --month-end YYYY-MM-DD")
        late = int(_arg(a, "--allow-late", str(CATCH_UP_DAYS)))
        try:
            man = snapshot(D, allow_late_days=late)
        except FileExistsError as e:
            print(f"refused: {e}")
            return 3
        except ValueError as e:
            print(f"refused: {e}")
            return 2
        print(json.dumps({"snapshot": snap_dir(D).name, "stale": man["stale"], "stale_tables": man["staleness"]["stale_tables"],
                          "by_hypothesis": man["staleness"]["by_hypothesis"], "late_days": man["late_days"]}, indent=1))
    elif cmd == "signals":
        if D is None:
            raise SystemExit("signals needs --month-end YYYY-MM-DD")
        print(json.dumps(signals(D, dry_run="--dry-run" in a, keep_work="--keep-work" in a), indent=1, default=str))
    elif cmd == "score":
        print(json.dumps(score(interim="--interim" in a), indent=1, default=str))
    elif cmd == "auto":
        print(json.dumps(auto(), indent=1, default=str))
    else:
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
