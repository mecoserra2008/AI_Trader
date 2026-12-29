"""STOPTAIL forward extractor: January-February 2027 mid-tier crypto stop events and their millisecond-tape facts, built
exactly as COSTAUD (events) and MSTAPE (tape) built November-December's. Idempotent and resumable: run it daily.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name stoptail_tape --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stoptail.extract run
    ... extract status

DATA PREPARATION ONLY: no quantile, test or verdict of a STOPTAIL target is computed here.

Per trigger day D (UTC) from 2027-01-01, once D + 1 day + 4 h has passed (the point-in-time read time of D):
  1. c3: the 3 s cache of flow_3s days D - 2, D - 1, D (costaud.build.compact on Lake.read_asof over one day partition,
     as of the day's read time; batches of 8 symbols). Own temp files: only the last 2 days are kept.
  2. turnover: per day and symbol (costaud.measure.turnover's formula: notional x 28,800 / candles, kept iff >= 14,400
     candles; rank among the collected linear symbols). Kept (small).
  3. events: decisions every 15 min (costaud.measure.grid_idx), tier from the previous UTC day's rank / turnover and the
     decision spread (costaud.common.tier_for), stops at k = 1 / 2 / 4 trailing-1h sigma (costaud.measure.stop_rows, trade
     trigger, 24 h horizon, gap censoring) for symbols whose latest instruments snapshot has symbol_type '' (crypto);
     kept: tier 1 (mid) stops whose trigger candle j falls on D. Listing time from common.launch_sources.
Per processing day P (the UTC day holding the end of an event's [ms_j - 6 s, ms_j + 13 s) window), once P + 1 day + 2 h
has passed and the events of P - 1 and P are built:
  4. tape: per symbol, the Bybit dump https://public.bybit.com/trading/<SYM>/<SYM><P>.csv.gz is streamed with mstape's own
     functions (_download: size checked, refused below 20 GB free; _window_prints: 16 MB chunks, window prints only), the
     rows come from mstape._event_rows, the symbol's part file is written atomically and read back by row count, and only
     then is the raw file deleted. The last 19 s of P's prints are kept as a tail for P + 1's first events (mstape kept 9
     s, which truncated windows of events in a day's last 13 s; about 0.015 % of events). A missing tail (symbol not
     streamed on P - 1) is filled by streaming P - 1's dump for those events only. A dump still 404 at P + 3 days is
     recorded missing (its events get found = false); before that the run stops and retries next time.
  5. When every symbol of P is done, the parts are merged into tape/<P>.parquet (read back), the parts and P - 1's tail
     are removed.
Stops building new days once 30 trigger days qualify (extract.day_status: flow_3s coverage of D >= 0.50, at least one
event, at most 1 % of D's events on symbol-days whose dump is missing; outcome-blind). Never
writes data/lake or config/; SPYUSDT refused; free disk is kept at or above 20 GB (checked before each c3 day and by
mstape._download before each dump).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import mstape as MS
from ai_trader.research.costaud import common as CC
from ai_trader.research.stoptail import common as C

MS.TMP = C.RAW_TMP              # mstape._download writes its one temp file here (own temp folder)
TAIL_S = MS.W_LO + MS.W_HI      # 19 s of prints kept at the end of each processing day
BATCH = 8
DUCK_MB = "192MB"


class Defer(RuntimeError):
    """A dump is not published yet: stop and retry on the next run."""


class DiskLow(RuntimeError):
    pass


def free_ok(extra: float = 1e9) -> bool:
    return shutil.disk_usage(C.ROOT).free - extra >= C.MIN_FREE_BYTES


# ============================================================================ 1-2. c3 cache and turnover
def c3_path(di: int):
    return C.C3 / f"{C.day_str(di)}.parquet"


def build_c3(lake, di: int) -> dict:
    """One flow_3s LINEAR day as of as_of_for(di) into c3/<day>.parquet (costaud.build.compact), plus turnover/<day>.parquet
    and status/c3_<day>.json (rows, symbols, coverage). Skips if the file exists."""
    from ai_trader.research.costaud import build as CB
    from ai_trader.research.untested2.flow3s import DayPart

    out = c3_path(di)
    st = C.STATUS / f"c3_{C.day_str(di)}.json"
    if out.exists() and st.exists():
        return {"day": C.day_str(di), "skipped": True}
    if not free_ok(1.5e9):
        raise DiskLow(f"c3 {C.day_str(di)}: free disk would fall below 20 GB")
    as_of = C.as_of_for(di)
    day = C.day_dt(di)
    part = DayPart(lake, day, "linear")
    res = {"day": C.day_str(di), "as_of": as_of.isoformat(), "rows": 0, "symbols": 0, "coverage": 0.0}
    if part.exists():
        q = (f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) "
             f"WHERE known_ts <= ? ORDER BY symbol")
        syms = [r[0] for r in part.con.execute(q, [as_of]).fetchall()]
        tmp = C.guard(out.with_suffix(".parquet.part"))
        import pyarrow.parquet as pq

        w, kmax = None, None
        for i in range(0, len(syms), BATCH):
            df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + BATCH], start=day, end=day + timedelta(days=1),
                                filters={"venue": "bybit", "category": "linear"}, columns=CB.COLS)
            if df.height == 0:
                continue
            k = df["known_ts"].max()
            kmax = k if kmax is None or k > kmax else kmax
            c = CB.compact(df)
            res["rows"] += c.height
            t = c.to_arrow()
            if w is None:
                w = pq.ParquetWriter(str(tmp), t.schema, compression="zstd")
            w.write_table(t, row_group_size=28_800)
            del df, c, t
        if w is not None:
            w.close()
        if kmax is not None and kmax > as_of:
            raise RuntimeError("look-ahead: flow_3s known_ts > as_of")
        if res["rows"]:
            tmp.replace(out)
            res["symbols"] = len(syms)
    if out.exists():
        t = turnover_day(out, C.day_str(di))
        t.write_parquet(C.guard(C.TURN / f"{C.day_str(di)}.parquet"))
        res["symbols"] = int(t.height)
        res["coverage"] = float(t["n"].sum() / (t.height * 28_800)) if t.height else 0.0
    C.save(f"status/c3_{C.day_str(di)}.json", res)
    return res


def turnover_day(f, day: str) -> pl.DataFrame:
    """costaud.measure.turnover for one c3 day file (same formula, same rank; rows sorted by symbol before the ordinal rank,
    so ties, which occur only at zero turnover and never reach a tier, are ordered deterministically)."""
    d = (pl.scan_parquet(f).group_by("symbol").agg(
        pl.len().alias("n"), (pl.col("bn") + pl.col("sn")).cast(pl.Float64).sum().alias("notional"),
        (pl.col("book_cov") >= 0.5).sum().alias("n_book")).collect()).with_columns(pl.lit(day).alias("day")).sort("symbol")
    d = d.with_columns((pl.col("notional") * 28_800 / pl.col("n")).alias("turnover"), (pl.col("n") >= 14_400).alias("cov_ok"))
    d = d.with_columns(pl.when(pl.col("cov_ok")).then(pl.col("turnover")).otherwise(None).alias("turnover_ok"))
    return d.with_columns(pl.col("turnover_ok").rank("ordinal", descending=True).over("day").alias("rank")).sort("symbol")


# ============================================================================ 3. events
def stypes_asof(lake, as_of: datetime) -> dict[str, str]:
    inst = lake.read_asof("instruments", as_of, filters={"venue": "bybit", "category": "linear"},
                          columns=["symbol", "symbol_type", "known_ts"])
    if inst.height and inst["known_ts"].max() > as_of:
        raise RuntimeError("look-ahead: instruments known_ts > as_of")
    return {s: (t if t is not None else "") for s, t in inst.select("symbol", "symbol_type").iter_rows()}


def load_sym(sym: str, start: datetime, end: datetime, files: list) -> pl.DataFrame:
    """costaud.measure.load_sym with an explicit file list, read by pyarrow row-group filters (the c3 files are sorted by
    symbol, so only that symbol's row groups are read): one symbol's candles on the full 3 s grid over [start, end)
    (missing candles = nulls; duplicate ms keep last)."""
    import pyarrow.parquet as pq

    parts = []
    for f in files:
        t = pq.read_table(str(f), filters=[("symbol", "=", sym)])
        if t.num_rows:
            parts.append(pl.from_arrow(t).drop("symbol"))
    if not parts:
        return pl.DataFrame()
    g = pl.DataFrame({"ms": np.arange(C.ms_of(start), C.ms_of(end), CC.S3, dtype=np.int64)})
    d = pl.concat(parts, how="vertical_relaxed").sort("ms").unique("ms", keep="last", maintain_order=True)
    return g.join(d, on="ms", how="left").sort("ms")


def events_for_day(di: int, c3_files: list, turn: pl.DataFrame, stype: dict[str, str]) -> pl.DataFrame:
    """Mid-tier (1) crypto stop events whose trigger candle falls on day di (COSTAUD's design; see the module docstring).
    c3_files: the c3 day files of di - 2 (if any), di - 1 and di; turn: turnover rows (day, symbol, rank, turnover_ok) of
    at least di - 2 and di - 1; stype: symbol -> symbol_type at the day's read time."""
    from ai_trader.research.costaud import measure as CM

    start = C.day_dt(di - 2)
    end = C.day_dt(di + 1)
    out = []
    syms = []
    prev = turn.filter(pl.col("day").is_in([C.day_str(di - 2), C.day_str(di - 1)]))
    cand = prev.filter((pl.col("rank") <= CC.TIERS[1]["max_rank"]) & (pl.col("turnover_ok") >= CC.TIERS[1]["min_turnover"]))
    if c3_files:
        syms = sorted(s for s in cand["symbol"].unique().to_list() if stype.get(s) == "" and s not in C.REFUSED)
    for sym in syms:
        d = load_sym(sym, start, end, c3_files)
        if d.height == 0:
            continue
        a = CM.arrays(d)
        del d
        ms_ = a["ms"]
        sig = CM.sigma_1h(a["mid"], a["usable"])
        dec = CM.grid_idx(ms_, CC.GRID_C)
        dec = dec[a["usable"][dec]]
        if not len(dec):
            continue
        t_dec = ms_[dec] + CC.S3
        rk, tv = CM.tier_inputs(sym, t_dec, turn)
        tier = CC.tier_for(rk, tv, a["spread_bps"][dec])
        sel = tier == C.MID
        if not sel.any():
            continue
        q = np.full(int(sel.sum()), C.TIER_Q_MID)
        S = CM.stop_rows(a, dec[sel], sig[dec][sel], q, True, "trade")
        if S.height == 0:
            continue
        S = S.filter(pl.col("j") >= 0)
        if S.height == 0:
            continue
        il = S["i"].to_numpy()
        jl = S["j"].to_numpy()
        ms_j = ms_[jl]
        keep = C.day_of(ms_j) == di
        if not keep.any():
            continue
        pos = {int(x): n for n, x in enumerate(dec[sel])}
        k_dec = np.array([pos[int(x)] for x in il])
        r = pl.DataFrame({
            "symbol": sym,
            "i": (ms_[il] - C.DAY0_MS) // CC.S3,
            "side": S["side"].to_numpy(), "k": S["k"].to_numpy(), "level": S["level"].to_numpy(),
            "j": (ms_j - C.DAY0_MS) // CC.S3,
            "tier": np.full(len(il), C.MID, np.int8), "q": S["q"].to_numpy(), "ms_j": ms_j,
            "t_dec": t_dec[sel][k_dec], "rank": rk[sel][k_dec], "turnover": tv[sel][k_dec],
            "spread_dec": a["spread_bps"][dec][sel][k_dec], "sig1h": sig[dec][sel][k_dec],
        }).filter(pl.Series(keep))
        out.append(r)
        del a, S
        gc.collect()
    if not out:
        return pl.DataFrame(schema={"symbol": pl.String, "i": pl.Int64, "side": pl.Int8, "k": pl.Float32, "level": pl.Float64,
                                    "j": pl.Int64, "tier": pl.Int8, "q": pl.Float64, "ms_j": pl.Int64, "t_dec": pl.Int64,
                                    "rank": pl.Float64, "turnover": pl.Float64, "spread_dec": pl.Float64, "sig1h": pl.Float64})
    E = pl.concat(out).sort(["symbol", "ms_j", "i", "side", "k"])
    return E


def add_keys(E: pl.DataFrame, di: int, launch: dict) -> pl.DataFrame:
    lm = [launch.get(s, (None, "missing"))[0] for s in E["symbol"].to_list()]
    src = [launch.get(s, (None, "missing"))[1] for s in E["symbol"].to_list()]
    return E.with_columns(
        ((pl.col("ms_j") + MS.W_HI - 1) // C.DAY).alias("day_idx"), ((pl.col("ms_j") - MS.W_LO) // C.DAY).alias("day_lo"),
        pl.lit(di).alias("trig_day"), pl.lit("").alias("stype"), pl.lit("crypto").alias("cls"),
        pl.Series("launch_ms", lm, dtype=pl.Int64), pl.Series("launch_src", src, dtype=pl.String))


def build_events(lake, di: int) -> dict:
    """events/<D>.parquet for trigger day di (needs c3 of di - 1 and di; di - 2 if present). Skips if it exists."""
    out = C.EVENTS / f"{C.day_str(di)}.parquet"
    if out.exists():
        return {"day": C.day_str(di), "skipped": True}
    for x in (di - 2, di - 1, di):
        build_c3(lake, x)
    files = [c3_path(x) for x in (di - 2, di - 1, di) if c3_path(x).exists()]
    tf = [C.TURN / f"{C.day_str(x)}.parquet" for x in (di - 2, di - 1) if (C.TURN / f"{C.day_str(x)}.parquet").exists()]
    turn = pl.concat([pl.read_parquet(f) for f in tf]) if tf else pl.DataFrame(
        schema={"day": pl.String, "symbol": pl.String, "rank": pl.UInt32, "turnover_ok": pl.Float64})
    as_of = C.as_of_for(di)
    stype = stypes_asof(lake, as_of)
    have_day = c3_path(di).exists() and c3_path(di - 1).exists()
    E = events_for_day(di, files if have_day else [], turn, stype)
    launch = C.launch_sources(E["symbol"].unique().to_list(), as_of, lake)
    E = add_keys(E, di, launch)
    tmp = C.guard(out.with_suffix(".parquet.tmp"))
    E.write_parquet(tmp, compression="zstd")
    tmp.replace(out)
    if pl.read_parquet(out, columns=["i"]).height != E.height:
        raise RuntimeError(f"events {C.day_str(di)}: read-back mismatch")
    res = {"day": C.day_str(di), "as_of": as_of.isoformat(), "events": E.height, "symbols": int(E["symbol"].n_unique()),
           "launch_src": {k: int(v) for k, v in E.group_by("launch_src").len().iter_rows()} if E.height else {},
           "c3_present": [C.day_str(x) for x in (di - 2, di - 1, di) if c3_path(x).exists()]}
    C.save(f"status/events_{C.day_str(di)}.json", res)
    # rolling c3: keep only di - 1 and di (the next trigger day needs di - 1, di, di + 1)
    for f in C.C3.glob("*.parquet"):
        try:
            fd = C.di_of(datetime.fromisoformat(f.stem).replace(tzinfo=UTC))
        except ValueError:
            continue
        if fd < di - 1:
            f.unlink()
    return res


# ============================================================================ 4-5. tape
def _empty_prints() -> pl.DataFrame:
    return pl.DataFrame(schema={"t_us": pl.Int64, "seq": pl.Int64, "px": pl.Float64, "sz": pl.Float64, "sd": pl.Int8, "rpi": pl.Int8})


def events_for_proc_day(pi: int) -> pl.DataFrame:
    parts = []
    for di in (pi - 1, pi):
        f = C.EVENTS / f"{C.day_str(di)}.parquet"
        if f.exists():
            parts.append(pl.read_parquet(f).filter(pl.col("day_idx") == pi))
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="vertical_relaxed").sort(["symbol", "ms_j", "i", "side", "k"])


def stream_windows(sym: str, day: str, lo: np.ndarray, hi: np.ndarray, missing_final: bool):
    """(window prints, MB, raw path) of one dump; (None, 0.0, None) if the dump is missing for good. Raises Defer while
    it may still appear. The caller deletes the raw file after its rows are written and read back."""
    p = MS._download(sym, day)
    if p is None:
        if missing_final:
            return None, 0.0, None
        raise Defer(f"{sym} {day}: dump not published yet")
    mb = p.stat().st_size / 1e6
    try:
        pr = MS._window_prints(p, lo, hi)
    except Exception:
        p.unlink(missing_ok=True)
        raise
    return pr, mb, p


def tape_symbol(pi: int, sym: str, ev: pl.DataFrame, now: datetime) -> dict:
    day = C.day_str(pi)
    part = C.PARTS / day / f"{sym}.parquet"
    if part.exists() and pl.read_parquet(part, columns=["i"]).height == ev.height:
        return {"symbol": sym, "skipped": True}
    final = now >= C.day_dt(pi) + C.MISSING_AFTER
    ev = ev.sort("ms_j")
    lo = (ev["ms_j"].to_numpy() - MS.W_LO) * 1000
    hi = (ev["ms_j"].to_numpy() + MS.W_HI) * 1000
    tail_lo = ((pi + 1) * C.DAY - TAIL_S) * 1000
    L, H = MS._union(np.r_[lo, tail_lo].astype(np.int64), np.r_[hi, (pi + 1) * C.DAY * 1000].astype(np.int64))
    res = {"symbol": sym, "events": ev.height, "mb": 0.0, "missing_dump": False, "tail_fallback": False}
    pr, mb, raw = stream_windows(sym, day, L, H, final)
    if pr is None:
        pr = _empty_prints()
        res["missing_dump"] = True
    res["mb"] += mb
    # previous day's tail
    prev = _empty_prints()
    raw2 = None
    tf = C.TAIL / C.day_str(pi - 1) / f"{sym}.parquet"
    need_prev = bool((ev["day_lo"] < pi).any())
    if tf.exists():
        prev = pl.read_parquet(tf)
    elif need_prev:
        e2 = ev.filter(pl.col("day_lo") < pi)
        l2, h2 = MS._union(((e2["ms_j"].to_numpy() - MS.W_LO) * 1000).astype(np.int64), ((e2["ms_j"].to_numpy() + MS.W_HI) * 1000).astype(np.int64))
        p2, mb2, raw2 = stream_windows(sym, C.day_str(pi - 1), l2, h2, True)
        if p2 is not None:
            prev = p2.filter(pl.col("t_us") < pi * C.DAY * 1000)
            res["mb"] += mb2
        res["tail_fallback"] = True
    allp = pl.concat([prev, pr]) if prev.height else pr
    rows = MS._event_rows(ev.select("symbol", "i", "side", "k", "level", "j", "tier", "q", "ms_j", "day_idx", "day_lo", "trig_day"),
                          allp).with_columns(pl.lit(day).alias("day"))
    tmp = C.guard(part.with_suffix(".parquet.tmp"))
    rows.write_parquet(tmp, compression="zstd")
    tmp.replace(part)
    if pl.read_parquet(part, columns=["i"]).height != ev.height:
        raise RuntimeError(f"{sym} {day}: read-back row count mismatch; raw kept")
    tail = pr.filter(pl.col("t_us") >= tail_lo)
    tail.write_parquet(C.guard(C.TAIL / day / f"{sym}.parquet"))
    mk = C.PARTS / day / f"{sym}.missing"
    if res["missing_dump"]:
        C.guard(mk).write_text(day, encoding="utf-8")
    else:
        mk.unlink(missing_ok=True)
    for r_ in (raw, raw2):
        if r_ is not None:
            r_.unlink()                               # only after the symbol's rows were written and read back
    return res


def tape_day(pi: int, now: datetime, workers: int = 2) -> dict:
    day = C.day_str(pi)
    out = C.TAPE / f"{day}.parquet"
    if out.exists():
        return {"day": day, "skipped": True}
    E = events_for_proc_day(pi)
    res = {"day": day, "events": E.height, "symbols": 0, "mb": 0.0, "missing_dumps": [], "tail_fallbacks": []}
    if E.height:
        syms = E.group_by("symbol").len().sort(["len", "symbol"], descending=[True, False])["symbol"].to_list()
        res["symbols"] = len(syms)
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(tape_symbol, pi, s, E.filter(pl.col("symbol") == s), now): s for s in syms}
            errs = []
            for f in as_completed(futs):
                try:
                    r = f.result()
                except (Defer, MS.DiskGuard) as e:
                    errs.append(e)
                    for g in futs:
                        g.cancel()
                    continue
                res["mb"] += r.get("mb", 0.0)
                if r.get("tail_fallback"):
                    res["tail_fallbacks"].append(r["symbol"])
            if errs:
                raise errs[0]
        R = pl.concat([pl.read_parquet(C.PARTS / day / f"{s}.parquet") for s in syms], how="vertical_relaxed")
        res["missing_dumps"] = sorted(s for s in syms if (C.PARTS / day / f"{s}.missing").exists())
    else:
        R = pl.DataFrame()
    tmp = C.guard(out.with_suffix(".parquet.tmp"))
    R.write_parquet(tmp, compression="zstd")
    tmp.replace(out)
    if pl.read_parquet(out).height != E.height:
        raise RuntimeError(f"tape {day}: merged row count mismatch")
    res["missing_events"] = int(E.filter(pl.col("symbol").is_in(res["missing_dumps"])).height) if E.height else 0
    C.save(f"status/tape_{day}.json", res)
    shutil.rmtree(C.guard(C.PARTS / day), ignore_errors=True)
    shutil.rmtree(C.guard(C.TAIL / C.day_str(pi - 1)), ignore_errors=True)
    return res


# ============================================================================ qualifying days (outcome-blind)
def day_status(di: int) -> dict:
    """Decided / qualifying status of trigger day di from status files only (coverage, counts, missing dumps)."""
    d = C.day_str(di)
    s = {"day": d, "decided": False, "qualifying": False, "reasons": []}
    ev = C.STATUS / f"events_{d}.json"
    t0 = C.STATUS / f"tape_{d}.json"
    t1 = C.STATUS / f"tape_{C.day_str(di + 1)}.json"
    if not (ev.exists() and t0.exists() and t1.exists()):
        return s
    s["decided"] = True
    cov = {}
    for x in (di - 1, di):
        f = C.STATUS / f"c3_{C.day_str(x)}.json"
        cov[C.day_str(x)] = json.loads(f.read_text(encoding="utf-8")).get("coverage", 0.0) if f.exists() else 0.0
    s["coverage"] = cov
    if cov[d] < C.COV_MIN:
        s["reasons"].append("coverage")
    E = pl.read_parquet(C.EVENTS / f"{d}.parquet", columns=["symbol", "day_idx"])
    s["events"] = E.height
    miss = 0
    for pi, tf in ((di, t0), (di + 1, t1)):
        md = json.loads(tf.read_text(encoding="utf-8")).get("missing_dumps", [])
        miss += E.filter((pl.col("day_idx") == pi) & pl.col("symbol").is_in(md)).height
    s["missing_tape_events"] = miss
    s["missing_share"] = miss / E.height if E.height else 0.0
    if E.height and s["missing_share"] > C.MISS_TAPE_MAX:
        s["reasons"].append("missing_tape")
    if E.height == 0:
        s["reasons"].append("no_events")
    s["qualifying"] = not s["reasons"]
    return s


def sample_days(now: datetime | None = None) -> dict:
    """The registered sample: the first N_QUAL qualifying trigger days from START_DAY, taken in calendar order, every
    earlier day decided. complete = True once N_QUAL are found; at or after READ_BACKSTOP the qualifying days through
    LAST_DAY are returned (undecided days count as non-qualifying)."""
    now = now or datetime.now(UTC)
    back = now >= C.READ_BACKSTOP
    days, skipped, pending = [], [], []
    di, last = C.di_of(C.START_DAY), C.di_of(C.LAST_DAY)
    while di <= last and len(days) < C.N_QUAL:
        s = day_status(di)
        if not s["decided"]:
            if not back:
                pending.append(s["day"])
                break
            skipped.append({"day": s["day"], "reasons": ["undecided_at_backstop"]})
        elif s["qualifying"]:
            days.append(s["day"])
        else:
            skipped.append({"day": s["day"], "reasons": s["reasons"]})
        di += 1
    return {"days": days, "skipped": skipped, "pending": pending, "complete": len(days) >= C.N_QUAL, "backstop": back,
            "n": len(days)}


# ============================================================================ orchestration
def run(workers: int = 2, now: datetime | None = None) -> dict:
    from ai_trader.storage.lake import Lake

    now = now or datetime.now(UTC)
    if not C.RAW_TMP.exists():
        C.guard(C.RAW_TMP / "x").parent.mkdir(parents=True, exist_ok=True)
    stale = len(list(C.RAW_TMP.glob("*.csv.gz")))    # an interrupted download is overwritten when its (symbol, day) reruns
    res = {"built": [], "taped": [], "stopped": None, "stale_tmp_files": stale}
    lake = Lake()
    lake.con.execute(f"SET memory_limit = '{DUCK_MB}'")
    lake.con.execute("SET threads = 1")
    first, last = C.di_of(C.START_DAY), C.di_of(C.LAST_DAY)
    try:
        di = first
        while di <= last and now >= C.as_of_for(di):
            if sample_days(now)["complete"]:
                break
            r = build_events(lake, di)
            if not r.get("skipped"):
                res["built"].append(r)
                C.log({"build": r})
            di += 1
        pi = first
        while pi <= last + 1 and now >= C.day_dt(pi + 1) + C.DUMP_LAG:
            ready = (C.EVENTS / f"{C.day_str(pi)}.parquet").exists() or pi > last
            if pi - 1 >= first:
                ready = ready and (C.EVENTS / f"{C.day_str(pi - 1)}.parquet").exists()
            if not ready:
                break
            t = time.time()
            r = tape_day(pi, now, workers)
            if not r.get("skipped"):
                r["secs"] = round(time.time() - t)
                res["taped"].append(r)
                C.log({"tape": r})
            pi += 1
    except Defer as e:
        res["stopped"] = f"defer: {e}"
    except (DiskLow, MS.DiskGuard) as e:
        res["stopped"] = f"disk: {e}"
    res["sample"] = sample_days(now)
    res["free_gb"] = round(shutil.disk_usage(C.ROOT).free / 1e9, 1)
    C.log({"run_end": {k: v for k, v in res.items() if k not in ("built", "taped")}, "n_built": len(res["built"]),
           "n_taped": len(res["taped"])})
    return res


def status() -> dict:
    s = sample_days()
    tape = sorted(p.stem for p in C.TAPE.glob("*.parquet")) if C.TAPE.exists() else []
    ev = sorted(p.stem for p in C.EVENTS.glob("*.parquet")) if C.EVENTS.exists() else []
    mb = sum(p.stat().st_size for p in C.OUT.rglob("*") if p.is_file()) / 1e6 if C.OUT.exists() else 0.0
    return {"events_days": ev, "tape_days": tape, "sample": s, "mb_on_disk": round(mb, 1),
            "tmp_files": len(list(C.RAW_TMP.glob("*"))) if C.RAW_TMP.exists() else 0,
            "free_gb": round(shutil.disk_usage(C.ROOT).free / 1e9, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stoptail.extract")
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        r = run(a.workers)
        print(json.dumps(C.jsonable({k: v for k, v in r.items() if k not in ("built", "taped")}), indent=1))
        return 3 if (r["stopped"] or "").startswith("disk") else 0
    print(json.dumps(status(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
