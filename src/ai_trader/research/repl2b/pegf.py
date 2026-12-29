"""H-REP-PEGF (+ H-REP-PEGF-RK): forward replication of H-AUD-SLIPT-P and H-TRT-PEG on the first 20 collected days of 2027.

Two commands:

  extract  (the daily loop the desk adds; idempotent, read-only on the lake):
      PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 \
          --name repl2b_pegf -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl2b.pegf extract
    For each UTC day D in [2026-12-31, 2027-02-14] that is complete (now >= D + 1 d + 2 h) and has no file yet, one
    point-in-time read (Lake.read_asof at now) of the day's flow_3s LINEAR partition, every symbol, into COSTAUD's compact
    3 s format (costaud.build.compact), written to data/research/repl2b/c3/<D>.parquet through a .part file and an atomic
    rename. A day already on disk is never rewritten; days the lake no longer holds (14-day retention) are logged as
    missing. It stops once 2026-12-31 and 20 collected days of 2027 are on disk. No-op before 2027-01-01 02:00 UTC.

  read  (once, on or after 2027-01-21, after the 20th collected day of 2027):
      ... -m ai_trader.research.repl2b.pegf read
    Frozen COSTAUD code (costaud.measure.arrays / tier_inputs / peg_rows / grid_idx / sym_meta, costaud.common.tier_for,
    cluster2_mean, t_test, spearman_boot; file hashes pinned in the registration): tiers from the previous day's turnover
    rank (COSTAUD's rule), REPEG at the touch with a taker chase after 15 minutes, every 15 minutes on the UTC clock, crypto
    ('' type) tiered perps; instruments (tick, symbol_type) from the lake instruments snapshots known at each day's end
    (pegf.instruments_history), the latest with known_ts <= the decision.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.repl2b import common as C

C3 = C.OUT / "c3"
FIRST = datetime(2026, 12, 31, tzinfo=UTC)          # the tier input day of 2027-01-01
LAST = datetime(2027, 2, 14, tzinfo=UTC)            # extraction backstop
N_DAYS = 20
MIN_SYMBOLS = 150                                   # a collected day holds >= 150 linear symbols (Dec: 238)
EARLIEST = date(2027, 1, 21)
READY_LAG = timedelta(hours=2)
FROZEN = ("src/ai_trader/research/costaud/measure.py", "src/ai_trader/research/costaud/common.py",
          "src/ai_trader/research/costaud/build.py", "src/ai_trader/research/repl2b/pegf.py")
PEG_SLIP = 1.3
MID, ILL = 1, 2
RHO_MIN, RHO_LB, MIN_N4H = 0.5, 0.3, 60
DUCK_MB = "192MB"


# ============================================================================ extraction (the daily loop)
def day_symbols(part, as_of) -> list[str]:
    q = (f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) "
         f"WHERE known_ts <= ? ORDER BY symbol")
    return [r[0] for r in part.con.execute(q, [as_of]).fetchall()]


def build_day(lake, day: datetime, as_of: datetime, out_dir=C3) -> dict:
    """costaud.build.build_day with an explicit as_of and output directory (same columns, batches, compaction)."""
    import pyarrow.parquet as pq

    from ai_trader.research.costaud import build as B
    from ai_trader.research.untested2.flow3s import DayPart

    out = out_dir / f"{day.date().isoformat()}.parquet"
    if out.is_file():
        return {"day": day.date().isoformat(), "skipped": True}
    part = DayPart(lake, day, "linear")
    if not part.exists():
        return {"day": day.date().isoformat(), "missing": True}
    syms = day_symbols(part, as_of)
    tmp = C.guard(out.with_suffix(".parquet.part"))
    w, rows, kmax, nlate = None, 0, None, 0
    for i in range(0, len(syms), B.BATCH):
        df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + B.BATCH], start=day, end=day + timedelta(days=1),
                            filters={"venue": "bybit", "category": "linear"}, columns=B.COLS)
        if df.height == 0:
            continue
        k = df["known_ts"].max()
        kmax = k if kmax is None or k > kmax else kmax
        c = B.compact(df)
        rows += c.height
        nlate += int(c["late"].sum())
        t = c.to_arrow()
        if w is None:
            w = pq.ParquetWriter(str(tmp), t.schema, compression="zstd")
        w.write_table(t, row_group_size=28_800)
        del df, c, t
    if w is not None:
        w.close()
    if kmax is not None and kmax > as_of:
        raise RuntimeError("look-ahead: known_ts > as_of")
    if rows:
        tmp.replace(out)
    return {"day": day.date().isoformat(), "symbols": len(syms), "rows": rows, "late": nlate, "kmax": str(kmax) if kmax is not None else None}


def collected_days(c3=C3) -> list[date]:
    """2027 days on disk whose file holds >= MIN_SYMBOLS symbols, in order (at most N_DAYS)."""
    out = []
    for f in sorted(c3.glob("2027-*.parquet")):
        n = pl.scan_parquet(f).select(pl.col("symbol").n_unique()).collect().item()
        if n >= MIN_SYMBOLS:
            out.append(date.fromisoformat(f.stem))
    return out[:N_DAYS]


def extract(now: datetime | None = None) -> dict:
    from ai_trader.research.forward_tests import _flow_lake

    now = now or datetime.now(UTC)
    log = []
    if now < datetime(2027, 1, 1, tzinfo=UTC) + READY_LAG:
        return {"noop": "before 2027-01-01 02:00 UTC", "now": now.isoformat()}
    lake = None
    d = FIRST
    while d <= LAST and d + timedelta(days=1) + READY_LAG <= now:
        if (C3 / f"{FIRST.date().isoformat()}.parquet").is_file() and len(collected_days()) >= N_DAYS:
            break
        if not (C3 / f"{d.date().isoformat()}.parquet").is_file():
            if lake is None:
                lake = _flow_lake(None, DUCK_MB)
                lake.con.execute("SET threads = 1")
            r = build_day(lake, d, now)
            log.append(r)
            print(json.dumps(r), flush=True)
            with C.out("pegf_extract_log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({**r, "run": now.isoformat()}) + "\n")
        d += timedelta(days=1)
    return {"extracted": log, "collected_2027": len(collected_days())}


# ============================================================================ read (frozen COSTAUD code)
def file_hash(rel: str) -> str:
    b = (C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def check_frozen(pins: dict[str, str]) -> None:
    for rel, h in pins.items():
        if file_hash(rel) != h:
            raise SystemExit(f"H-REP-PEGF: {rel} changed since the registration (sha256 {h[:12]})")


def turnover(files: list) -> pl.DataFrame:
    """costaud.measure.turnover on an explicit file list, without writing (same formula, same rank rule; read in row batches
    to bound memory, so sums can differ from COSTAUD's in the last bits)."""
    import pyarrow.parquet as pq

    rows = []
    for f in files:
        parts = []
        for b in pq.ParquetFile(str(f)).iter_batches(batch_size=400_000, columns=["symbol", "bn", "sn", "book_cov"]):
            x = pl.from_arrow(b)
            parts.append(x.group_by("symbol").agg(pl.len().alias("n"), (pl.col("bn") + pl.col("sn")).cast(pl.Float64).sum().alias("notional"),
                                                  (pl.col("book_cov") >= 0.5).sum().alias("n_book")))
        d = pl.concat(parts).group_by("symbol").agg(pl.col("n").sum(), pl.col("notional").sum(), pl.col("n_book").sum())
        rows.append(d.with_columns(pl.lit(f.stem).alias("day")))
    t = pl.concat(rows)
    t = t.with_columns((pl.col("notional") * 28_800 / pl.col("n")).alias("turnover"), (pl.col("n") >= 14_400).alias("cov_ok"))
    t = t.with_columns(pl.when(pl.col("cov_ok")).then(pl.col("turnover")).otherwise(None).alias("turnover_ok"))
    return t.with_columns(pl.col("turnover_ok").rank("ordinal", descending=True).over("day").alias("rank"))


def instruments_lake(as_of: datetime) -> pl.DataFrame:
    """Lake instruments (linear) as known at as_of, in MICRO's layout (category, symbol, symbol_type, tick_size, k_ms). The lake
    keys instruments by (venue, symbol), so one read returns each symbol's latest snapshot only."""
    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("instruments", as_of, filters={"venue": "bybit"}, columns=["category", "symbol", "symbol_type", "tick_size", "event_ts", "known_ts"])
    d = d.filter(pl.col("category") == "linear").with_columns(pl.col("symbol_type").fill_null(""))
    return d.with_columns(pl.col("known_ts").dt.epoch("ms").alias("k_ms")).sort("k_ms")


def instruments_history(days: list[date]) -> pl.DataFrame:
    """A point-in-time instruments history: the latest snapshot per symbol as known at the end of each day (and of the day
    before the first), concatenated and de-duplicated, so tick changes inside the window apply from the snapshot that showed
    them (costaud.measure.sym_meta picks the latest snapshot with known_ts <= t)."""
    ends = [datetime.combine(d, datetime.min.time(), UTC) + timedelta(days=1) for d in [days[0] - timedelta(days=1), *days]]
    h = pl.concat([instruments_lake(e) for e in ends], how="diagonal_relaxed")
    return h.unique(["symbol", "k_ms"], keep="first").sort("k_ms")


def peg_symbol(sym: str, files: list, start: datetime, end: datetime, inst: pl.DataFrame, turn: pl.DataFrame) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """costaud.measure.run_symbol restricted to the pegged entries (15-min grid, tiered crypto) and the 4 h closes."""
    import gc

    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M

    d = M.load_sym(sym, start, end, files)
    if d.height == 0:
        return None, None
    a = M.arrays(d)
    del d
    gc.collect()
    ms_ = a["ms"]
    stype, tick = M.sym_meta(inst, sym, ms_)
    st = stype[-1] if len(stype) else None
    if st != "":
        return None, None
    dec = M.grid_idx(ms_, CC.GRID_C)
    dec = dec[a["usable"][dec]]
    t_dec = ms_[dec] + CC.S3
    rk, tv = M.tier_inputs(sym, t_dec, turn)
    tier = CC.tier_for(rk, tv, a["spread_bps"][dec])
    caps = np.array([t["cap"] for t in CC.TIERS] + [np.nan])
    q = np.where(tier >= 0, caps[tier], np.nan)
    q_cap = np.where(np.isfinite(q), q, 50.0)
    sel = tier >= 0
    P = None
    if sel.any():
        fee_gap = CC.TAKER_BPS["crypto"] - CC.MAKER_BPS["crypto"]
        P = M.peg_rows(a, dec[sel], tick[dec][sel], q_cap[sel], False, fee_gap)
        key = pl.DataFrame({"i": dec[sel], "tier": tier[sel], "t": t_dec[sel]})
        P = P.join(key, on="i", how="left").with_columns(pl.lit(sym).alias("symbol"))
    P4 = None
    d4 = M.grid_idx(ms_, CC.H4_C)
    d4 = d4[a["usable"][d4]]
    if len(d4):
        P4 = M.peg_rows(a, d4, tick[d4], np.full(len(d4), 100.0), False, CC.TAKER_BPS["crypto"] - CC.MAKER_BPS["crypto"])
        P4 = P4.with_columns(pl.lit(sym).alias("symbol"), pl.Series("t", ms_[P4["i"].to_numpy()] + CC.S3))
    return P, P4


def tier_tests(P: pl.DataFrame) -> dict:
    from ai_trader.research.costaud import common as CC

    cr = P.filter(pl.col("cost").is_not_nan() & pl.col("cost").is_not_null()).with_columns((pl.col("t") // CC.MS_D).alias("day"))
    per = {}
    for name, code in (("mid", MID), ("illiquid", ILL)):
        g = cr.filter(pl.col("tier") == code)
        per[name] = CC.t_test(CC.cluster2_mean(g["cost"].to_numpy(), g["day"].to_numpy(), g["symbol"].to_numpy()), PEG_SLIP) if g.height else {"n": 0}
        per[name]["fill_15m"] = float(g["filled"].mean()) if g.height else None
        per[name]["symbols"] = g["symbol"].n_unique() if g.height else 0
    liq = cr.filter(pl.col("tier") == 0)
    per["liquid_desc"] = {"n": liq.height, "mean": float(liq["cost"].mean()) if liq.height else None}
    hp = C.holm({k: per[k].get("p_gt") for k in ("mid", "illiquid")})
    tv = {}
    for k in ("mid", "illiquid"):
        tv[k] = "supports" if (hp.get(k) is not None and hp[k] < 0.05) else ("contradicts" if (per[k].get("p_lt") is not None and per[k]["p_lt"] < 0.05) else "inconclusive")
    verdict = "supports" if "supports" in tv.values() else ("contradicts" if all(v == "contradicts" for v in tv.values()) else "inconclusive")
    ps = [v for v in hp.values() if v is not None]
    return {"tiers": per, "holm": hp, "tier_verdicts": tv, "verdict": verdict, "p_id": min(ps) if ps else None}


def fill_rank(P4_dec: pl.DataFrame, P4_jan: pl.DataFrame) -> dict:
    from ai_trader.research.costaud import common as CC

    a = P4_dec.group_by("symbol").agg(pl.len().alias("n"), pl.col("filled").mean().alias("fill"))
    b = P4_jan.group_by("symbol").agg(pl.len().alias("n_B"), pl.col("filled").mean().alias("fill_B"))
    j = a.join(b, on="symbol").filter((pl.col("n") >= MIN_N4H) & (pl.col("n_B") >= MIN_N4H))
    r = CC.spearman_boot(j["fill"].to_numpy(), j["fill_B"].to_numpy())
    r["p_analytic"] = C.fisher_z_p(r.get("rho"), r.get("n"), RHO_LB)
    passed = r.get("rho") is not None and r["rho"] >= RHO_MIN and r["p10"] > RHO_LB
    failed = r.get("rho") is not None and r["p95"] < RHO_MIN
    return {**r, "coins": j.height, "verdict": "supports" if passed else ("contradicts" if failed else "inconclusive")}


def december_peg4h() -> pl.DataFrame:
    """COSTAUD's December (Part B) 4 h-close pegs, fixed on disk (data/research/costaud/meas/full/peg4h)."""
    from ai_trader.research.costaud import common as CC

    fs = sorted((CC.MEAS / "full" / "peg4h").glob("*.parquet"))
    P = pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed")
    return P.filter(pl.col("t") >= CC.ms(CC.SPLIT))


GROUP = 12


def _files_for(days: list[date], c3) -> list:
    prev = [d - timedelta(days=1) for d in days]
    return sorted({c3 / f"{d.isoformat()}.parquet" for d in days + prev if (c3 / f"{d.isoformat()}.parquet").is_file()})


def run_group(syms: list[str], days: list[date], c3, tag: str) -> None:
    """One process per group of symbols (allocator retention, as costaud.measure.run): pegs of the group's symbols on the
    given days, written to data/research/repl2b/pegf_<tag>/{peg,peg4h}_<first symbol>.parquet."""
    import gc

    files = _files_for(days, c3)
    turn = turnover(files)
    start = datetime.combine(days[0], datetime.min.time(), UTC)
    end = datetime.combine(days[-1], datetime.min.time(), UTC) + timedelta(days=1)
    inst = instruments_history(days)
    keep = {d.isoformat() for d in days}
    Ps, P4s = [], []
    for s in syms:
        P, P4 = peg_symbol(s, files, start, end, inst, turn)
        if P is not None and P.height:
            Ps.append(P.filter(pl.Series([C.iso(int(t))[:10] in keep for t in P["t"].to_list()])))
        if P4 is not None and P4.height:
            P4s.append(P4.filter(pl.Series([C.iso(int(t))[:10] in keep for t in P4["t"].to_list()])))
        gc.collect()
    od = C.OUT / f"pegf_{tag}"
    if Ps:
        pl.concat(Ps, how="diagonal_relaxed").write_parquet(C.guard(od / f"peg_{syms[0]}.parquet"))
    if P4s:
        pl.concat(P4s, how="diagonal_relaxed").write_parquet(C.guard(od / f"peg4h_{syms[0]}.parquet"))


def run_read(days: list[date], c3, tag: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """All symbols of the given days, in fresh processes of GROUP symbols; returns (peg, peg4h)."""
    import subprocess

    od = C.OUT / f"pegf_{tag}"
    for f in od.glob("*.parquet") if od.is_dir() else []:
        f.unlink()
    files = _files_for(days, c3)
    syms = sorted(turnover([f for f in files if f.stem in {d.isoformat() for d in days}])["symbol"].unique().to_list())
    for g in range(0, len(syms), GROUP):
        grp = syms[g:g + GROUP]
        cmd = [sys.executable, "-W", "ignore", "-m", "ai_trader.research.repl2b.pegf", "group", ",".join(grp), ",".join(d.isoformat() for d in days),
               str(c3), tag]
        subprocess.run(cmd, check=True)
    P = pl.concat([pl.read_parquet(f) for f in sorted(od.glob("peg_*.parquet"))], how="diagonal_relaxed")
    P4 = pl.concat([pl.read_parquet(f) for f in sorted(od.glob("peg4h_*.parquet"))], how="diagonal_relaxed")
    return P, P4


def read(pins: dict[str, str], today: date | None = None, c3=C3) -> dict:
    today = today or datetime.now(UTC).date()
    if today < EARLIEST:
        raise SystemExit(f"H-REP-PEGF is read on or after {EARLIEST}; today is {today}")
    check_frozen(pins)
    days = collected_days(c3)
    if len(days) < N_DAYS:
        raise SystemExit(f"H-REP-PEGF needs {N_DAYS} collected days of 2027; {len(days)} on disk")
    P, P4 = run_read(days, c3, "read")
    res = {"days": [d.isoformat() for d in days], "H-REP-PEGF": tier_tests(P), "H-REP-PEGF-RK": fill_rank(december_peg4h(), P4)}
    C.save("res_pegf.json", res)
    return res


if __name__ == "__main__":
    from pathlib import Path as _P

    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"
    if cmd == "extract":
        print(json.dumps(extract()))
    elif cmd == "group":
        run_group(sys.argv[2].split(","), [date.fromisoformat(x) for x in sys.argv[3].split(",")], _P(sys.argv[4]), sys.argv[5])
    elif cmd == "read":
        pins = json.loads((C.ROOT / "research" / "hypotheses_pending" / "REPL2B_pegf_pins.json").read_text(encoding="utf-8"))
        print(json.dumps(C.jsonable(read(pins)), indent=1))
