"""D-EXECCOST-P (charter v3 PS-1 / RB-1): the premise step, run and committed before the registration. Reproductions,
mechanics and counts only; no statistic on an EXECCOST target is computed or printed (no post-fill markout split by an
OFI flag, no markout beyond 300 s, no delayed-peg cost, no 1-minute markout, no 3 s / 1 m agreement).

Parts (each writes into data/research/execcost/premise_parts.json; `all_pass` in premise.json gates every test run):
  a  H-AS1 frozen: untested2.flow3s.as1 (source sha256 = repl.as1f.AS1_SHA256) re-run on UNTESTED-2's cache (writes
     redirected into data/research/execcost); equal to the published Part A / B h30 / h60 means and t and event counts.
  b  The port on the parents' cache: EXStream (H-AS1's horizons, carry 1,300) equals as1() on every part and horizon; the
     run configuration (carry 1,800, the seven DECAY horizons) scores the same candles (own-horizon sums equal).
  c  One lake pass 2026-11-07 .. 12-28 (Lake.read_asof at AS_OF, one UTC day partition at a time; linear every symbol,
     spot the 20 books): EXStream symbol-hour tables equal MICROREP's published tables (Tier-A lake, non-Tier-A crypto,
     spot); events of COSTAUD's peg symbols kept; COSTAUD c3 mid = flow_3s mid on three days; per symbol-day counts.
  d  COSTAUD: H-AUD-SLIPT-P's published peg table rebuilt with costaud.stats; the port peg_sim (skip 0, W 300) equals the
     stored peg rows of every symbol (filled, w, slip, chase, cost, mark5); the peg rows annotated with the AS1 flags
     (counts per tier and part only: affected decisions, fills after an adverse candle).
  e  flow_1m mechanics: on three days flow_1m equals the flow_3s rollup (mid = last candle's mid, ofi = sum, book_cov =
     mean); per symbol-day counts of 1-minute events (the 1M gate) over every flow_1m day; spot flow_1m coverage.
  f  Metric sanity on synthetic extremes.
  g  Pilots and power: 2026-12-29 00:00-21:00 (outside the window; flow_3s from the lake with 2026-12-28 as warm-up):
     standard errors of the four registered estimators (means not printed or stored), projected to each part.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name execcost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.execcost.premise a|b|c|d|e|f|g|summary
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.execcost import common as C

TOL = 1e-9


def _close(a, b, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


def _part(name: str, obj: dict) -> dict:
    """One file per part (parts can run concurrently): data/research/execcost/premise_part_<name>.json."""
    C.save(f"premise_part_{name}.json", obj)
    return obj


def _parts() -> dict:
    """premise_parts.json (parts written before the per-part files existed) overlaid by the per-part files."""
    p = C.OUT / "premise_parts.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    for f in sorted(C.OUT.glob("premise_part_*.json")):
        cur[f.stem[len("premise_part_"):]] = json.loads(f.read_text(encoding="utf-8"))
    return cur


def origin_row(hid: str) -> dict:
    txt = subprocess.run(["git", "show", "origin/main:research/hypotheses_results.jsonl"], cwd=C.ROOT, capture_output=True, check=True).stdout
    rows = [json.loads(x) for x in txt.decode("utf-8").splitlines() if x.strip() and f'"id": "{hid}"' in x]
    return rows[0] if rows else {}


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def days(start=C.START, end=C.END) -> list[datetime]:
    out, d = [], start
    while d < end:
        out.append(d)
        d += timedelta(days=1)
    return out


# ============================================================================ a: frozen H-AS1
def a_frozen_as1() -> dict:
    from ai_trader.research.repl.as1f import AS1_SHA256
    from ai_trader.research.untested2 import flow3s as U

    captured: dict = {}
    U.save_json = lambda name, obj: captured.setdefault(name, obj)
    U.guard = lambda p: C.guard(C.OUT / f"u2_redirect_{p.name}")
    sha = src_sha(U.as1)
    r = U.as1()
    pub = json.loads((C.ROOT / "data/research/untested2/as1_results.json").read_text(encoding="utf-8"))
    row = origin_row("H-AS1")["metrics"]
    checks = {"as1 source sha256 = repl.as1f.AS1_SHA256": {"got": sha, "pinned": AS1_SHA256, "pass": sha == AS1_SHA256}}
    for part in ("A", "B"):
        for h in (30, 60):
            g, p, q = r[part][f"h{h}"], pub[part][f"h{h}"], row[part][f"h{h}"]
            checks[f"H-AS1 {part} h{h}"] = {"got": {"mean": g["mean"], "t": g["t"], "n_hours": g["n"]},
                                           "published_file": {"mean": p["mean"], "t": p["t"]}, "published_row": {"mean": q["mean"], "t": q["t"]},
                                           "pass": bool(_close(g["mean"], p["mean"]) and _close(g["t"], p["t"]) and _close(g["mean"], q["mean"]) and _close(g["t"], q["t"]))}
        checks[f"H-AS1 {part} n_events"] = {"got": r[part]["n_events"], "published_row": row[part]["n_events"], "pass": r[part]["n_events"] == row[part]["n_events"]}
    out = {"checks": checks, "verdict_rebuilt": r["verdict"],
           "frozen_output": {part: {f"h{h}": r[part][f"h{h}"] for h in C.AS_H} | {"n_events": r[part]["n_events"]} for part in ("A", "B", "all")}}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("a_frozen_as1", out)


# ============================================================================ b: the port on the parents' cache
def _cache_stream(st: C.EXStream) -> pl.DataFrame:
    from ai_trader.research.microrep import flow as F
    from ai_trader.research.untested2 import flow3s as U

    C.run_stream(st, lambda d: F.cache_day("linear", d, U.PERPS), lambda d: U.PERPS, days(), C.END)
    return st.table()


def b_port() -> dict:
    from ai_trader.research.microrep.common import parent_stat

    pa = _parts().get("a_frozen_as1")
    if not pa:
        raise SystemExit("run part a first")
    H = _cache_stream(C.EXStream(C.AS_H, None, C.H_MAX_RB))
    P = parent_stat(H)
    fr = pa["frozen_output"]
    checks = {}
    for part in ("A", "B", "all"):
        ok = P[part]["n_events"] == fr[part]["n_events"]
        diffs = {}
        for h in C.AS_H:
            g, f = P[part][f"h{h}"], fr[part][f"h{h}"]
            ok &= g["n"] == f["n"] and _close(g["mean"], f["mean"]) and _close(g["t"], f["t"])
            diffs[f"h{h}"] = {"port": [g["mean"], g["t"], g["n"]], "frozen": [f["mean"], f["t"], f["n"]]}
        checks[f"EXStream = as1() part {part}"] = {"n_events": [P[part]["n_events"], fr[part]["n_events"]], "h": diffs, "pass": bool(ok)}
    H2 = _cache_stream(C.EXStream(C.AS_H, C.DECAY_H, C.H_MAX_RUN))
    j = H.join(H2, on=["symbol", "hour"], how="full", suffix="_run", coalesce=True)
    same = j.height == H.height == H2.height and bool((j["n"] == j["n_run"]).all())
    for h in C.AS_H:
        same &= bool((j[f"nv{h}"] == j[f"nv{h}_run"]).all()) and np.allclose(j[f"s{h}"].to_numpy(), j[f"s{h}_run"].to_numpy(), rtol=1e-12, atol=1e-9)
    checks["run configuration (carry 1,800) scores the same candles"] = {"rows": [H.height, H2.height], "pass": bool(same)}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values())}
    return _part("b_port", out)


# ============================================================================ c: the lake pass
def peg_symbols() -> list[str]:
    return sorted(p.stem for p in (C.CA / "meas" / "full" / "peg").glob("*.parquet"))


def symbol_types() -> dict[str, str]:
    from ai_trader.research.microrep import flow as F

    lk = F.lake()
    d = lk.read_asof("instruments", C.AS_OF, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "event_ts", "symbol_type", "known_ts"])
    d = d.sort("event_ts").group_by("symbol").agg(pl.col("symbol_type").last())
    return {s: (t or "") for s, t in d.iter_rows()}


C3_CHECK_DAYS = (datetime(2026, 11, 20, tzinfo=C.START.tzinfo), datetime(2026, 12, 10, tzinfo=C.START.tzinfo), datetime(2026, 12, 24, tzinfo=C.START.tzinfo))


def lake_pass(st_linear: C.EXStream, st_spot: C.EXStream, counts: list | None = None, c3_check: dict | None = None) -> None:
    """flow_3s linear (every symbol) and spot (the 20 books), one UTC day partition at a time at AS_OF."""
    from ai_trader.research.microrep import flow as F
    from ai_trader.research.untested2 import flow3s as U

    lk = F.lake()

    def c3_of(day, sym):
        from ai_trader.research.microrep.common import day_grid

        g = (pl.scan_parquet(C.CA / "c3" / f"{day.date().isoformat()}.parquet").filter(pl.col("symbol") == sym).select("ms", "mid").collect()
             .unique("ms", keep="last", maintain_order=True))
        if g.height == 0:
            return None
        return day_grid(C.ms(day), g["ms"].to_numpy(), {"mid": g["mid"].to_numpy()})[0]["mid"]

    def on_day(day, sym, a):
        if counts is not None:
            cov = np.nan_to_num(a["cov"], nan=0.0)
            usable = np.isfinite(a["mid"]) & (a["mid"] > 0) & (cov >= 0.5)
            counts.append({"day": day.date().isoformat(), "symbol": sym, "rows": int(a["rows"]), "usable": int(usable.sum()),
                           "ofi_ok": int((usable & np.isfinite(a["ofi"])).sum())})
        m3 = c3_of(day, sym) if (c3_check is not None and day in C3_CHECK_DAYS) else None
        if m3 is not None:
            both = np.isfinite(m3) | np.isfinite(a["mid"])
            eq = (np.isfinite(m3) & np.isfinite(a["mid"]) & (np.abs(m3 - a["mid"]) <= 1e-12 * np.abs(np.nan_to_num(a["mid"])))) | (np.isnan(m3) & np.isnan(a["mid"]))
            c3_check.setdefault(day.date().isoformat(), {"candles": 0, "equal": 0, "symbols": 0})
            r = c3_check[day.date().isoformat()]
            r["candles"] += int(both.sum())
            r["equal"] += int((eq & both).sum())
            r["symbols"] += 1

    def src_lin(day):
        import gc

        gc.collect()
        yield from F.read_day(lk, day, "linear", F.day_symbols(lk, day, "linear", C.AS_OF), as_of=C.AS_OF)

    C.run_stream(st_linear, src_lin, lambda d: F.day_symbols(lk, d, "linear", C.AS_OF), days(), C.END, on_day=on_day)
    C.run_stream(st_spot, lambda d: F.read_day(lk, d, "spot", U.SPOT, as_of=C.AS_OF), lambda d: U.SPOT, days(), C.END)


def _eq_tables(mine: pl.DataFrame, theirs: pl.DataFrame) -> dict:
    j = theirs.join(mine, on=["symbol", "hour"], how="left", suffix="_x")
    miss = int(j["n_x"].null_count())
    ok = miss == 0 and bool((j["n"] == j["n_x"]).all())
    for h in C.AS_H:
        ok = ok and bool((j[f"nv{h}"] == j[f"nv{h}_x"]).all()) and bool(np.allclose(j[f"s{h}"].to_numpy(), j[f"s{h}_x"].to_numpy(), rtol=1e-9, atol=1e-9))
        ok = ok and bool((j[f"nan{h}"] == j[f"nan{h}_x"]).all())
    return {"rows_published": theirs.height, "rows_missing": miss, "pass": bool(ok)}


def c_lake() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    syms = peg_symbols()
    stl = C.EXStream(C.AS_H, None, C.H_MAX_RB, keep=syms)
    sts = C.EXStream(C.AS_H, None, C.H_MAX_RB)
    counts: list = []
    c3c: dict = {}
    lake_pass(stl, sts, counts, c3c)
    Hl, Hs = stl.table(), sts.table()
    Hl.write_parquet(C.guard(C.OUT / "premise_as1h_linear.parquet"))
    Hs.write_parquet(C.guard(C.OUT / "premise_as1h_spot.parquet"))
    rows = []
    for s in syms:
        g, sg = stl.events_of(s)
        if len(g):
            rows.append(pl.DataFrame({"symbol": [s] * len(g), "g": g.astype(np.int32), "sign": sg}))
    E = pl.concat(rows)
    E.write_parquet(C.guard(C.OUT / "events_peg_symbols.parquet"), compression="zstd")
    cnt = pl.DataFrame(counts)
    cnt.write_parquet(C.guard(C.OUT / "symday_counts.parquet"))
    tierA = pl.read_parquet(C.MR / "as1_tierA_lake.parquet")
    lin = pl.read_parquet(C.MR / "as1_linear.parquet")
    spot = pl.read_parquet(C.MR / "as1_spot.parquet")
    checks = {"Tier-A perps = MICROREP as1_tierA_lake": _eq_tables(Hl.filter(pl.col("symbol").is_in(U.PERPS)), tierA),
              "non-Tier-A crypto = MICROREP as1_linear": _eq_tables(Hl, lin),
              "spot books = MICROREP as1_spot": _eq_tables(Hs, spot)}
    for d, r in c3c.items():
        checks[f"COSTAUD c3 mid = flow_3s mid {d}"] = r | {"share_equal": r["equal"] / max(r["candles"], 1), "pass": r["candles"] > 0 and r["equal"] / r["candles"] >= 0.999}
    out = {"checks": checks, "linear_symbol_days": cnt.height, "linear_symbols": int(cnt["symbol"].n_unique()),
           "peg_symbols": len(syms), "peg_symbol_events": E.height, "events_linear_total": int(Hl["n"].sum()), "events_spot_total": int(Hs["n"].sum())}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("c_lake", out)


# ============================================================================ d: COSTAUD peg reproduction and annotation
def taker_meta() -> pl.DataFrame:
    fs = sorted((C.CA / "meas" / "full" / "taker").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=["symbol", "i", "t", "tier", "cls", "stype", "spread_dec"]) for f in fs], how="diagonal_relaxed")


def peg_inputs(sym: str, inst, T: pl.DataFrame):
    """COSTAUD run_symbol's peg call inputs: decisions with tier >= 0 or TradFi, q_cap per tier (TradFi USD 100), tick known
    at each candle, fee gap per class."""
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M

    d = M.load_sym(sym)
    a = M.arrays(d)
    del d
    _, tick = M.sym_meta(inst, sym, a["ms"])
    t = T.filter(pl.col("symbol") == sym).sort("i")
    cls = t["cls"][0] if t.height else None
    is_tf = cls == "tradfi"
    tier = t["tier"].to_numpy()
    sel = (tier >= 0) | is_tf
    dec = t["i"].to_numpy()[sel]
    caps = np.array([x["cap"] for x in CC.TIERS] + [np.nan])
    q = np.where(tier >= 0, caps[tier], np.nan) if not is_tf else np.full(len(tier), CC.TF_NOTIONAL)
    q_cap = np.where(np.isfinite(q), q, 50.0)[sel]
    fee_gap = CC.TAKER_BPS[cls or "crypto"] - CC.MAKER_BPS[cls or "crypto"]
    return a, dec, tick[dec], q_cap, fee_gap


def _same(x, y, tol=1e-9) -> bool:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape:
        return False
    nx, ny = np.isnan(x), np.isnan(y)
    return bool((nx == ny).all() and np.allclose(x[~nx], y[~ny], rtol=tol, atol=tol))


def d_costaud() -> dict:
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costaud import stats as CS

    checks = {}
    # (i) the published table
    r = CS.slipt_p(CS.taker())
    pub = origin_row("H-AUD-SLIPT-P")["metrics"]
    ok = True
    det = {}
    for tier in ("mid", "illiquid"):
        for p in ("A", "B"):
            g, q = r["tests"][tier][p], pub["tests"][tier][p]
            det[f"{tier} {p}"] = {"got": [g["n"], g["mean"], g["t"]], "published": [q["n"], q["mean"], q["t"]]}
            ok &= g["n"] == q["n"] and _close(g["mean"], q["mean"]) and _close(g["t"], q["t"])
    for tier in ("liquid", "mid", "illiquid"):
        g, q = r["desc"][tier], pub["desc"][tier]
        det[f"desc {tier}"] = {k: [g[k], q[k]] for k in ("n", "mean_cost", "fill_15m", "mean_slip_filled", "mean_chase_unfilled")}
        ok &= g["n"] == q["n"] and all(_close(g[k], q[k]) for k in ("mean_cost", "fill_15m", "mean_slip_filled", "mean_chase_unfilled"))
    checks["H-AUD-SLIPT-P peg table rebuilt (costaud.stats.slipt_p)"] = {"detail": det, "pass": bool(ok)}
    # (ii) the port equals the stored rows, every symbol
    inst = M.instruments()
    T = taker_meta()
    n_ok, n_sym, bad = 0, 0, []
    for sym in peg_symbols():
        P = pl.read_parquet(C.CA / "meas" / "full" / "peg" / f"{sym}.parquet")
        a, dec, tick, q, fg = peg_inputs(sym, inst, T)
        R = C.peg_sim(a, dec, tick, q, fg, marks={300: 100})
        same = (len(R["i"]) == P.height and np.array_equal(R["i"], P["i"].to_numpy()) and np.array_equal(R["side"], P["side"].to_numpy())
                and np.array_equal(R["filled"], P["filled"].to_numpy()) and np.array_equal(R["w"], P["w"].to_numpy())
                and all(_same(R[k], P[k].to_numpy()) for k in ("slip_fill", "chase", "cost")) and _same(R["mark300"], P["mark5"].to_numpy()))
        n_sym += 1
        n_ok += int(same)
        if not same:
            bad.append(sym)
        del a
    checks["peg_sim(skip 0, W 300) = stored COSTAUD peg rows"] = {"symbols": n_sym, "equal": n_ok, "unequal": bad[:20], "pass": n_ok == n_sym and n_sym > 0}
    # (iii) AS1 flags on the peg rows (counts only)
    E = pl.read_parquet(C.OUT / "events_peg_symbols.parquet")
    fl = flags_table(E, T)
    fl.write_parquet(C.guard(C.OUT / "peg_flags.parquet"))
    cnt = flag_counts(fl)
    out = {"checks": checks, "flag_counts": cnt}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("d_costaud", out)


def flags_table(E: pl.DataFrame, T: pl.DataFrame) -> pl.DataFrame:
    """Every stored peg row with its AS1 flags, tier, class, symbol type, decision time, part and symbol-day."""
    rows = []
    ev_by = {s: (g["g"].to_numpy().astype(np.int64), g["sign"].to_numpy()) for (s,), g in E.group_by(["symbol"])}
    for sym in peg_symbols():
        P = pl.read_parquet(C.CA / "meas" / "full" / "peg" / f"{sym}.parquet", columns=["i", "side", "filled", "w"])
        g, s = ev_by.get(sym, (np.zeros(0, np.int64), np.zeros(0, np.int8)))
        i = P["i"].to_numpy()
        f = np.where(P["filled"].to_numpy(), i + 1 + np.maximum(P["w"].to_numpy(), 0), -1)
        A = C.annotate(g, s, i, P["side"].to_numpy(), f)
        rows.append(P.with_columns(pl.lit(sym).alias("symbol"), pl.Series("f", f), *[pl.Series(k, v) for k, v in A.items()]))
    F_ = pl.concat(rows)
    F_ = F_.join(T, on=["symbol", "i"], how="left")
    return F_.with_columns(pl.Series("part", C.part_of_ms(F_["t"].to_numpy())), (pl.col("t") // C.DAY).alias("day"))


def flag_counts(fl: pl.DataFrame) -> dict:
    out = {}
    fl = fl.with_columns(pl.when(pl.col("cls") == "tradfi").then(pl.lit("tradfi_") + pl.col("stype")).otherwise(pl.col("tier").cast(pl.Utf8)).alias("grp"))
    names = {"0": "liquid", "1": "mid", "2": "illiquid"}
    for (grp, part), g in fl.group_by(["grp", "part"]):
        k = f"{names.get(grp, grp)} {part}"
        fil = g.filter(pl.col("filled"))
        out[k] = {"decision_sides": g.height, "symbols": int(g["symbol"].n_unique()), "symbol_days": int(g.select("symbol", "day").unique().height),
                  "dec_adv": int(g["dec_adv"].sum()), "dec_sup": int(g["dec_sup"].sum()), "fills": fil.height,
                  "fill_adv": int(fil["fill_adv"].sum()), "fill_adv_strict": int(fil["fill_adv_strict"].sum()), "fill_sup": int(fil["fill_sup"].sum()),
                  "share_dec_adv": float(g["dec_adv"].mean()), "share_fill_adv": float(fil["fill_adv"].mean()) if fil.height else None,
                  "symbol_days_with_both_fill_groups": int(fil.group_by("symbol", "day").agg(pl.col("fill_adv").any().alias("a"), (~pl.col("fill_adv")).any().alias("o"))
                                                           .filter(pl.col("a") & pl.col("o")).height) if fil.height else 0}
    return dict(sorted(out.items()))


# ============================================================================ e: flow_1m mechanics and counts
def _day1m(lk, day, cat, syms=None):
    """flow_1m one UTC day partition at AS_OF: per symbol arrays on the day's 1-minute grid (mid, ofi, cov)."""
    part = C.DayPart1m(lk, day, cat)
    if not part.exists():
        return {}
    q = dict(start=day, end=day + timedelta(days=1), filters={"venue": "bybit", "category": cat}, columns=["symbol", "event_ts", "mid", "ofi", "book_cov", "known_ts"])
    if syms is not None:
        q["symbols"] = syms
    df = part.read_asof("flow_1m", C.AS_OF, **q)
    if df.height == 0:
        return {}
    if df["known_ts"].max() > C.AS_OF:
        raise RuntimeError("look-ahead: known_ts > AS_OF")
    df = df.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort(["symbol", "ms", "known_ts"])
    out = {}
    d0 = C.ms(day)
    for (sym,), g in df.group_by(["symbol"], maintain_order=True):
        g = g.unique("ms", keep="last", maintain_order=True)
        off = g["ms"].to_numpy() - d0
        okg = (off % C.MIN == 0) & (off >= 0) & (off < 1440 * C.MIN)
        idx = off[okg] // C.MIN
        arr = {}
        for k, c in (("mid", "mid"), ("ofi", "ofi"), ("cov", "book_cov")):
            a = np.full(1440, np.nan)
            a[idx] = g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[okg]
            arr[k] = a
        out[sym] = arr
    return out


def rollup(a3: dict) -> dict:
    """flow_1m from the 3 s grid: mid = the last candle's mid of the minute, ofi = sum, book_cov = mean (NaN-aware;
    a minute with no candle is NaN)."""
    m = a3["mid"].reshape(1440, 20)
    o = a3["ofi"].reshape(1440, 20)
    c = a3["cov"].reshape(1440, 20)
    present = np.isfinite(c) | np.isfinite(m)
    has = present.any(axis=1)
    last = np.where(has, 19 - np.argmax(present[:, ::-1], axis=1), 0)
    mid = np.where(has, m[np.arange(1440), last], np.nan)
    with np.errstate(all="ignore"):
        ofi = np.where(has, np.nansum(o, axis=1), np.nan)
        cov = np.where(has, np.nanmean(c, axis=1), np.nan)
    return {"mid": mid, "ofi": ofi, "cov": cov}


def e_flow1m() -> dict:
    from ai_trader.research.microrep import flow as F

    lk = F.lake()
    checks = {}
    for day in C3_CHECK_DAYS:
        one = _day1m(lk, day, "linear")
        syms = sorted(one)
        tot = {"minutes": 0, "mid_eq": 0, "ofi_eq": 0, "cov_eq": 0}
        for sym, a3 in F.read_day(lk, day, "linear", syms, as_of=C.AS_OF):
            r = rollup(a3)
            b = one.get(sym)
            if b is None:
                continue
            both = np.isfinite(b["mid"]) & np.isfinite(r["mid"])
            tot["minutes"] += int(both.sum())
            tot["mid_eq"] += int((both & (np.abs(b["mid"] - r["mid"]) <= 1e-12 * np.abs(np.nan_to_num(r["mid"])))).sum())
            tot["ofi_eq"] += int((both & (np.abs(b["ofi"] - r["ofi"]) <= 1e-3 * np.maximum(1.0, np.abs(np.nan_to_num(r["ofi"]))))).sum())
            tot["cov_eq"] += int((both & (np.abs(b["cov"] - r["cov"]) <= 1e-4)).sum())
        sh = {k: tot[k] / max(tot["minutes"], 1) for k in ("mid_eq", "ofi_eq", "cov_eq")}
        checks[f"flow_1m = rollup(flow_3s) {day.date()}"] = tot | sh | {"symbols": len(syms), "pass": tot["minutes"] > 0 and sh["mid_eq"] >= 0.99 and sh["ofi_eq"] >= 0.99}
    # 1-minute event counts per symbol-day (the gate), every flow_1m day
    st = Stream1m()
    for day in days():
        one = _day1m(lk, day, "linear")
        for sym, a in one.items():
            st.step(sym, day, a)
        for sym in st.tracked - set(one):
            st.step(sym, day, None)
        st.tracked |= set(one)
        C.log("1m day", day.date(), len(one))
    st.flush_all(C.END)
    cnt = st.counts_table()
    cnt.write_parquet(C.guard(C.OUT / "symday_counts_1m.parquet"))
    spot_days = sum(1 for d in days() if (lk.root / "flow_1m" / "venue=bybit" / "category=spot" / f"date={d.date().isoformat()}").is_dir())
    out = {"checks": checks, "linear_symbol_days_1m": cnt.height, "spot_flow_1m_days": spot_days,
           "events_1m_per_symbol_day": {q: float(cnt["n"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if cnt.height else None}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("e_flow1m", out)


class Stream1m:
    """H-AS1's event rule on the 1-minute grid (trailing 60 minutes, >= 30 valid), one UTC day at a time with a carry of
    61 minutes; markout = sign x 1e4 x (ln mid_{t+1} - ln mid_t) (registered in MEC-AS1-1M). `marks=False` counts events
    only (premise). Output per (symbol, day of the event): n events, valid markouts, sum, sum of squares."""

    def __init__(self, marks: bool = False):
        self.marks = marks
        self.K = W1 = C.W1M + 1
        self.W = W1
        self.carry: dict = {}
        self.rows: list = []
        self.tracked: set = set()

    def step(self, sym, day, a) -> None:
        K = self.K
        c = self.carry.get(sym)
        clm, cof = c if c is not None else (np.full(K, np.nan), np.full(K, np.nan))
        if a is None:
            lm_t, of_t = np.full(1440, np.nan), np.full(1440, np.nan)
        else:
            lm_t, of_t = C.as1_inputs(a["mid"], a["ofi"], a["cov"])
        lm = np.concatenate([clm, lm_t])
        of = np.concatenate([cof, of_t])
        self.carry[sym] = (lm[-K:].copy(), of[-K:].copy())
        self._score(sym, C.ms(day) - K * C.MIN, lm, of, K - 1, len(lm) - 1)

    def flush_all(self, end_day) -> None:
        for sym in sorted(self.carry):
            lm, of = self.carry[sym]
            self._score(sym, C.ms(end_day) - self.K * C.MIN, lm, of, self.K - 1, self.K)
        self.carry.clear()

    def _score(self, sym, ms0, lm, of, lo, hi) -> None:
        ok, sg = C.events(lm, of, C.W1M, C.WMIN1M)
        ev = np.flatnonzero(ok[lo:hi]) + lo
        if len(ev) == 0:
            return
        t = ms0 + C.MIN * ev.astype(np.int64)
        dd = t // C.DAY
        ud, inv = np.unique(dd, return_inverse=True)
        rec = {"symbol": [sym] * len(ud), "day": ud, "n": np.bincount(inv, minlength=len(ud))}
        if self.marks:
            j = ev + 1
            m = np.full(len(ev), np.nan)
            okj = j < len(lm)
            m[okj] = sg[ev][okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
            v = np.isfinite(m)
            mv = np.where(v, m, 0.0)
            rec["n1"] = np.bincount(inv, weights=v.astype(float), minlength=len(ud))
            rec["s1"] = np.bincount(inv, weights=mv, minlength=len(ud))
            rec["ss1"] = np.bincount(inv, weights=mv * mv, minlength=len(ud))
        self.rows.append(rec)

    def counts_table(self) -> pl.DataFrame:
        if not self.rows:
            return pl.DataFrame()
        df = pl.concat([pl.DataFrame(r) for r in self.rows], how="vertical_relaxed")
        return df.group_by(["symbol", "day"]).agg(pl.all().sum()).sort(["symbol", "day"])


# ============================================================================ f: metric sanity
def f_sanity() -> dict:
    rng = np.random.default_rng(1)
    checks = {}
    s, h, na, no = C.within_parts([1.0, 2.0, np.nan], [True, True, False], ["a", "a", "a"])
    checks["within: a cluster without an 'other' fill is dropped"] = {"pass": len(h) == 0}
    r = C.test_lower(np.array([]), np.array([]), C.H0_PEG, C.MAT_PEG)
    checks["test_lower: empty sample gives no verdict"] = {"pass": (not r["pass"]) and (not r["contra"]) and r["p_ge_h0"] is None}
    S = np.tile(np.array([[0.01, 0.02, 0.03, 0.02, 0.01, 0.0, 0.0]]), (30, 1))
    rr = C.decay_test(S, np.ones(30), list(C.DECAY_H))
    checks["decay: peak below the 0.05 bp floor gives R = inf, no pass"] = {"R": rr["R"], "pass": (not np.isfinite(rr["R"])) and not rr["pass"]}
    S2 = np.tile(np.array([[0.4, 0.5, 0.5, 0.45, 0.3, 0.2, 0.1]]), (40, 1)) + rng.normal(0, 0.01, (40, 7))
    rr2 = C.decay_test(S2, np.ones(40), list(C.DECAY_H))
    checks["decay: a clean transient profile passes with finite p and bounds"] = {"R": rr2["R"], "pass": bool(rr2["pass"] and np.isfinite(rr2["ub95"]))}
    o = C.onem_test(np.zeros(5), np.ones(5), np.ones(5), np.ones(5), np.ones(5), np.ones(5), np.ones(5))
    checks["1M: n < 10 gives no verdict"] = {"pass": (not o["pass"]) and (not o["contra"])}
    x = rng.normal(0, 1, 300)
    o2 = C.onem_test(np.repeat(np.arange(30), 10), x, x + rng.normal(0, 0.1, 300), np.ones(300), np.ones(300), np.ones(300), np.ones(300))
    checks["1M: equal measures pass (rho near 1, L = 1)"] = {"rho": o2["rho"], "pass": bool(o2["pass"])}
    u = C.test_upper(np.array([0.5] * 20), np.ones(20), 0.0, C.MAT_DELAY)
    checks["test_upper: zero within-cluster variance gives finite p"] = {"pass": u["p_le_h0"] is not None and np.isfinite(u["p_le_h0"])}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values())}
    return _part("f_sanity", out)


# ============================================================================ g: pilots (2026-12-29, outside the window)
def _read_full(lk, day, syms, end):
    """flow_3s with COSTAUD's c3 columns plus ofi, one UTC day partition, compacted like costaud.build.compact."""
    from ai_trader.research.costaud.build import COLS, compact
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lk, day, "linear")
    if not part.exists():
        return pl.DataFrame()
    df = part.read_asof("flow_3s", C.AS_OF, symbols=syms, start=day, end=end, filters={"venue": "bybit", "category": "linear"}, columns=COLS + ["ofi"])
    if df.height == 0:
        return df
    if df["known_ts"].max() > C.AS_OF:
        raise RuntimeError("look-ahead: known_ts > AS_OF")
    c = compact(df)
    o = df.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("ofi").cast(pl.Float64), "known_ts").sort("symbol", "ms", "known_ts").unique(["symbol", "ms"], keep="last")
    return c.unique(["symbol", "ms"], keep="last").join(o.drop("known_ts"), on=["symbol", "ms"], how="left").sort("symbol", "ms")


def g_pilots() -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.microrep import flow as F
    from ai_trader.research.untested2 import flow3s as U

    types = symbol_types()
    lk = F.lake()
    inst = M.instruments()
    turn = pl.read_parquet(C.CA / "turnover.parquet")
    d0, d1 = C.PILOT_DAY - timedelta(days=1), C.PILOT_DAY
    g0 = C.ms(d0)
    syms = [s for s in peg_symbols()]
    pf, mon, dec_rows, onem = [], [], [], []
    S_dec, n_dec = [], []
    for b in range(0, len(syms), 16):
        batch = syms[b:b + 16]
        A = pl.concat([x for x in (_read_full(lk, d0, batch, d1), _read_full(lk, d1, batch, C.AS_OF)) if x.height], how="vertical_relaxed")
        for sym in batch:
            g = A.filter(pl.col("symbol") == sym)
            if g.height == 0:
                continue
            grid = pl.DataFrame({"ms": np.arange(g0, C.ms(d1) + C.DAY, C.S3, dtype=np.int64)})
            d = grid.join(g.drop("symbol"), on="ms", how="left").sort("ms")
            a = M.arrays(d)
            ofi = d["ofi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            lm, of = C.as1_inputs(a["mid"], ofi, a["book_cov"])
            ok, sg = C.events(lm, of)
            ev = np.flatnonzero(ok)
            st, tick = M.sym_meta(inst, sym, a["ms"])
            stp = st[-1] if len(st) else None
            cls = "crypto" if stp in ("", "innovation") else ("tradfi" if stp is not None else None)
            # decisions on the pilot day before PILOT_END - 15 min (window inside the cut)
            dec = M.grid_idx(a["ms"], CC.GRID_C)
            dec = dec[(a["ms"][dec] >= C.ms(d1)) & (a["ms"][dec] + C.S3 <= C.ms(C.PILOT_END) - 15 * C.MIN)]
            dec = dec[a["usable"][dec]]
            if len(dec) == 0:
                continue
            t_dec = a["ms"][dec] + C.S3
            rk, tv = M.tier_inputs(sym, t_dec, turn)
            tier = CC.tier_for(rk, tv, a["spread_bps"][dec])
            is_tf = cls == "tradfi"
            if stp != "" and not is_tf:
                tier = np.full(len(dec), -1, np.int8)
            sel = (tier >= 0) | is_tf
            if not sel.any():
                continue
            caps = np.array([x["cap"] for x in CC.TIERS] + [np.nan])
            q = np.where(tier >= 0, caps[tier], np.nan) if not is_tf else np.full(len(dec), CC.TF_NOTIONAL)
            qc = np.where(np.isfinite(q), q, 50.0)[sel]
            fg = CC.TAKER_BPS[cls or "crypto"] - CC.MAKER_BPS[cls or "crypto"]
            base = C.peg_sim(a, dec[sel], tick[dec][sel], qc, fg, marks={60: 20})
            dl = C.peg_sim(a, dec[sel], tick[dec][sel], qc, fg, skip=C.DELAY_C)
            evs = sg[ev].astype(np.int8)
            ann = C.annotate(ev.astype(np.int64), evs, base["i"], base["side"], base["f"])
            tmap = dict(zip(dec[sel].tolist(), tier[sel].tolist(), strict=True))
            trow = np.array([tmap[i] for i in base["i"]])
            pf.append(pl.DataFrame({"symbol": sym, "tier": trow, "cls": cls, "y": base["mark60"], "adv": ann["fill_adv"], "filled": base["filled"]}))
            sav = base["cost"] - dl["cost"]
            mon.append(pl.DataFrame({"symbol": sym, "tier": trow, "cls": cls, "s": sav, "aff": ann["dec_adv"]}))
            # DECAY pilot (Tier-A) and 1M pilot (crypto): events on the pilot day before PILOT_END
            if sym in U.PERPS:
                evd = ev[(a["ms"][ev] >= C.ms(d1)) & (a["ms"][ev] < C.ms(C.PILOT_END))]
                Mh = []
                for h, k in C.DECAY_H.items():
                    j = evd + k
                    m = np.full(len(evd), np.nan)
                    okj = j < len(lm)
                    m[okj] = sg[evd][okj] * 1e4 * (lm[j[okj]] - lm[evd[okj]])
                    Mh.append(m)
                Mh = np.array(Mh).T
                v = np.isfinite(Mh).all(axis=1)
                S_dec.append(Mh[v].sum(axis=0))
                n_dec.append(int(v.sum()))
            if types.get(sym) == "":
                evd = ev[(a["ms"][ev] >= C.ms(d1)) & (a["ms"][ev] < C.ms(C.PILOT_END))]
                j = evd + 10
                m3 = sg[evd] * 1e4 * (lm[np.minimum(j, len(lm) - 1)] - lm[evd])
                m3 = m3[np.isfinite(m3) & (j < len(lm))]
                i1 = np.flatnonzero(a["ms"] >= C.ms(d1))[0]
                a3 = {"mid": a["mid"][i1:i1 + 28_800], "ofi": ofi[i1:i1 + 28_800], "cov": a["book_cov"][i1:i1 + 28_800]}
                a0 = {"mid": a["mid"][:28_800], "ofi": ofi[:28_800], "cov": a["book_cov"][:28_800]}
                r0, r1 = rollup(a0), rollup(a3)
                lm1, of1 = C.as1_inputs(np.r_[r0["mid"], r1["mid"]], np.r_[r0["ofi"], r1["ofi"]], np.r_[r0["cov"], r1["cov"]])
                ok1, sg1 = C.events(lm1, of1, C.W1M, C.WMIN1M)
                e1 = np.flatnonzero(ok1[1440:1440 + 1260]) + 1440
                m1 = sg1[e1] * 1e4 * (lm1[np.minimum(e1 + 1, len(lm1) - 1)] - lm1[e1])
                m1 = m1[np.isfinite(m1)]
                onem.append({"symbol": sym, "n3": len(m3), "n1": len(m1), "m3": float(m3.mean()) if len(m3) else np.nan, "m1": float(m1.mean()) if len(m1) else np.nan,
                             "s3": float(m3.sum()), "s1": float(m1.sum())})
            del a, d
        del A
        C.log("pilot batch", b // 16 + 1, "of", (len(syms) + 15) // 16)
    res = {}
    PF = pl.concat(pf)
    for name, flt in (("pooled_crypto", (pl.col("cls") == "crypto") & (pl.col("tier") >= 0)),) + tuple(
            (C.TIER_NAMES[k], (pl.col("cls") == "crypto") & (pl.col("tier") == k)) for k in range(3)):
        g = PF.filter(flt & pl.col("filled"))
        s, h, na, no = C.within_parts(g["y"].to_numpy(), g["adv"].to_numpy(), g["symbol"].to_numpy())
        c = C.cr1_ratio(s, h)
        res[f"pegfill_{name}"] = {"clusters": c["G"], "se_cr1": c["se"], "fills": g.height, "adv_fills": int(g["adv"].sum())}
    MO = pl.concat(mon)
    for name, flt in (("pooled_crypto", (pl.col("cls") == "crypto") & (pl.col("tier") >= 0)), ("tradfi", pl.col("cls") == "tradfi")):
        g = MO.filter(flt & pl.col("aff") & pl.col("s").is_finite())
        sm = g.group_by("symbol").agg(pl.col("s").sum().alias("s"), pl.len().alias("n"))
        c = C.cr1_ratio(sm["s"].to_numpy(), sm["n"].to_numpy())
        res[f"delay_{name}"] = {"clusters": c["G"], "se_cr1": c["se"], "affected": g.height}
    Sd, nd = np.array(S_dec), np.array(n_dec, float)
    dt = C.decay_test(Sd, nd, list(C.DECAY_H), reps=500)
    res["decay_tierA"] = {"clusters": len(nd), "se_delta": dt.get("se_delta"), "boot_sd_finite": dt.get("boot_sd_finite"), "events": int(nd.sum())}
    O = pl.DataFrame(onem).filter((pl.col("n3") >= C.MIN_EV3) & (pl.col("n1") >= C.MIN_EV1))
    rng = np.random.default_rng(C.SEED)
    if O.height >= 10:
        m3, m1 = O["m3"].to_numpy(), O["m1"].to_numpy()
        bs = [C.spearman(m3[k], m1[k]) for k in (rng.integers(0, O.height, O.height) for _ in range(500))]
        res["onem"] = {"symbol_days": O.height, "rho_se_symbol_boot": float(np.nanstd(bs, ddof=1))}
    else:
        res["onem"] = {"symbol_days": O.height, "rho_se_symbol_boot": None}
    out = {"pilot_day": C.PILOT_DAY.date().isoformat(), "pilot_end": C.PILOT_END.isoformat(), "read_time": C.AS_OF.isoformat(), "pilot_se": res,
           "note": "standard errors only; pilot means were computed inside the estimators and neither printed nor stored"}
    out["pass"] = True
    return _part("g_pilots", out)


def projections() -> dict:
    """Pilot SE scaled to each part's cluster count (sqrt(G_pilot / G_part)) and inflated x2 (MICROREP: a one-day pilot
    under-stated the SE about 2x); power at the registered effects."""
    P = _parts()
    pil = P["g_pilots"]["pilot_se"]
    fc = P["d_costaud"]["flag_counts"]
    out = {}
    for tier in ("pooled_crypto",) + C.TIER_NAMES:
        se_p, Gp = pil[f"pegfill_{tier}"]["se_cr1"], pil[f"pegfill_{tier}"]["clusters"]
        for part in ("A", "B"):
            keys = [f"{t} {part}" for t in C.TIER_NAMES] if tier == "pooled_crypto" else [f"{tier} {part}"]
            G = sum(fc[k]["symbol_days_with_both_fill_groups"] for k in keys if k in fc)
            if se_p and G:
                se = 2.0 * se_p * math.sqrt(Gp / G)
                out[f"pegfill {tier} {part}"] = {"G": G, "se_proj": se, "power_at_0.3_vs_0.1": C.power_one_sided(-0.3, se, -0.1),
                                                 "power_at_0.5_vs_0.1": C.power_one_sided(-0.5, se, -0.1)}
    for part in ("A", "B"):
        keys = [f"{t} {part}" for t in C.TIER_NAMES]
        G = sum(fc[k]["symbol_days"] for k in keys if k in fc)
        aff = sum(fc[k]["dec_adv"] for k in keys if k in fc)
        se_p, Gp = pil["delay_pooled_crypto"]["se_cr1"], pil["delay_pooled_crypto"]["clusters"]
        if se_p and G:
            se = 2.0 * se_p * math.sqrt(Gp / G)
            out[f"delay pooled_crypto {part}"] = {"G": G, "affected": aff, "se_proj": se, "power_at_0.3_vs_0": C.power_one_sided(0.3, se, 0.0),
                                                  "power_at_0.6_vs_0": C.power_one_sided(0.6, se, 0.0)}
    d = pil["decay_tierA"]
    for part, ndays in (("A", 25), ("B", 26)):
        if d["se_delta"]:
            se = 2.0 * d["se_delta"] * math.sqrt(d["clusters"] / (20 * ndays))
            out[f"decay tierA {part}"] = {"G_approx": 20 * ndays, "se_proj": se, "power_at_R0.4_vs_0.75": C.power_one_sided(0.4, se, 0.75),
                                          "power_at_R0.25_vs_0.75": C.power_one_sided(0.25, se, 0.75)}
    o = pil["onem"]
    if o.get("rho_se_symbol_boot"):
        import polars as _pl

        c1 = _pl.read_parquet(C.OUT / "symday_counts_1m.parquet")
        for part in ("A", "B"):
            n = c1.filter((_pl.col("n") >= C.MIN_EV1) & ((_pl.col("day") * C.DAY < C.ms(C.PART_B)) if part == "A" else (_pl.col("day") * C.DAY >= C.ms(C.PART_B)))).height
            if n:
                se = 2.0 * o["rho_se_symbol_boot"] * math.sqrt(o["symbol_days"] / n)
                out[f"1m rho {part}"] = {"symbol_days_upper_bound": n, "se_proj": se, "power_at_rho0.7_vs_0.4": C.power_one_sided(0.7, se, 0.4)}
    return out


def summary() -> dict:
    P = _parts()
    gating = ("a_frozen_as1", "b_port", "c_lake", "d_costaud", "e_flow1m", "f_sanity", "g_pilots")
    gates = {k: bool(P.get(k, {}).get("pass")) for k in gating}
    out = {"gates": gates, "all_pass": all(gates.values()), "projections": projections() if gates["g_pilots"] and gates["d_costaud"] else None}
    C.save("premise.json", P | out)
    return out


def main(argv: list[str]) -> None:
    fn = {"a": a_frozen_as1, "b": b_port, "c": c_lake, "d": d_costaud, "e": e_flow1m, "f": f_sanity, "g": g_pilots, "summary": summary}
    r = fn[argv[0]]()
    print(json.dumps(C.jsonable({k: v for k, v in r.items() if k not in ("frozen_output",)}), indent=1)[:12000])


if __name__ == "__main__":
    main(sys.argv[1:])
