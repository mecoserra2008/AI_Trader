"""STOPTAIL premise step D-STOPTAIL-P (charter v3 PS-1) and the reproduction that gates the read (RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name stoptail_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stoptail.premise all [--tape]

Counts, mechanics and reproductions only, on November-December data (pre-registration). No statistic of a STOPTAIL
target is computed: no slip quantile by listing age is read. Steps:
  c3      the extractor's c3 build (flow_3s from the lake, read only) equals COSTAUD's c3 cache on 4 symbols of 2026-12-20,
          at COSTAUD's read time (exact) and at STOPTAIL's own read-time rule (differences counted).
  events  the extractor's event builder on COSTAUD's c3 cache reproduces MSTAPE / COSTAUD's mid-tier crypto stop events of
          trigger days 2026-12-20 and 2026-12-06 key for key (symbol, i, side, k, j) and level; turnover equals COSTAUD's.
  tape    (--tape; one download) the extractor's tape step on GALAUSDT 2026-12-20 (5 mid events, one small dump) equals
          MSTAPE's stored rows column for column.
  counts  December / November mid-tier crypto events by listing-age group (< 730 / >= 730 days; counts of events, days,
          symbols only) and the listing-time sources.
  repro   the labelled dry run of the read code on STOPTAPE's sample: mid p99 per part, and STOPTAPE's post hoc markk-17
          split (published 22.9 / 45.5 November, 19.9 / 89.2 December), with day-bootstrap SDs used for the MDE. No result
          row is written.
Writes data/research/stoptail/premise.json and repro.json (all_pass gates stoptail.read).
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.stoptail import common as C

COSTAUD_C3 = C.ROOT / "data" / "research" / "costaud" / "c3"
COSTAUD_TURN = C.ROOT / "data" / "research" / "costaud" / "turnover.parquet"
MSTAPE = C.ROOT / "data" / "research" / "mstape"
COSTAUD_AS_OF = datetime(2026, 12, 29, 6, 30, tzinfo=UTC)
EVENT_DAYS = ("2026-12-20", "2026-12-06")
C3_DAY = "2026-12-20"
C3_SYMS = ("GALAUSDT", "DOGEUSDT", "BTWUSDT", "WLDUSDT")
TAPE_SYM, TAPE_DAY = "GALAUSDT", "2026-12-20"
PUBLISHED = {"mid_A": 29.1, "mid_B": 52.0, "markk_A": 22.9, "markk_B": 19.9, "other_A": 45.5, "other_B": 89.2}


def _di(s: str) -> int:
    return C.di_of(datetime.fromisoformat(s).replace(tzinfo=UTC))


def _lake():
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET memory_limit = '192MB'")
    lake.con.execute("SET threads = 1")
    return lake


# ============================================================================ c3
def c3_check() -> dict:
    from ai_trader.research.costaud import build as CB
    from ai_trader.research.untested2.flow3s import DayPart

    lake = _lake()
    di = _di(C3_DAY)
    day = C.day_dt(di)
    part = DayPart(lake, day, "linear")
    ref = pl.read_parquet(COSTAUD_C3 / f"{C3_DAY}.parquet").filter(pl.col("symbol").is_in(list(C3_SYMS))).sort("symbol", "ms")
    out = {"day": C3_DAY, "symbols": list(C3_SYMS), "ref_rows": ref.height}
    for name, as_of in (("costaud_as_of", COSTAUD_AS_OF), ("stoptail_as_of", C.as_of_for(di))):
        df = part.read_asof("flow_3s", as_of, symbols=list(C3_SYMS), start=day, end=C.day_dt(di + 1),
                            filters={"venue": "bybit", "category": "linear"}, columns=CB.COLS)
        c = CB.compact(df).sort("symbol", "ms")
        same = c.height == ref.height and c.equals(ref)
        diff = None
        if not same:
            j = c.join(ref, on=["symbol", "ms"], how="full", suffix="_r")
            diff = {"rows": c.height, "only_new": int(j["ms_r"].is_null().sum()), "only_ref": int(j["ms"].is_null().sum())}
        out[name] = {"as_of": as_of.isoformat(), "rows": c.height, "identical": bool(same), "diff": diff}
    out["pass"] = out["costaud_as_of"]["identical"]
    return out


# ============================================================================ events
def events_check() -> dict:
    from ai_trader.research.stoptail import extract as X
    from ai_trader.research.stoptape import data as SD

    lake = _lake()
    T = pl.read_parquet(COSTAUD_TURN)
    ix = pl.read_parquet(MSTAPE / "events_index.parquet").filter(pl.col("tier") == 1)
    out = {"days": {}}
    for d in EVENT_DAYS:
        di = _di(d)
        files = [COSTAUD_C3 / f"{C.day_str(x)}.parquet" for x in (di - 2, di - 1, di)]
        turn = pl.concat([X.turnover_day(f, f.stem) for f in files[:2]])
        ref_t = T.filter(pl.col("day").is_in([f.stem for f in files[:2]])).select("day", "symbol", "n", "turnover_ok", "rank").sort("day", "symbol")
        mine_t = turn.select("day", "symbol", "n", "turnover_ok", "rank").sort("day", "symbol")
        pos = (ref_t["turnover_ok"].fill_null(0) > 0).to_numpy()      # zero-turnover ties are ordered arbitrarily (no tier)
        t_same = mine_t.height == ref_t.height and bool((mine_t["symbol"] == ref_t["symbol"]).all()) \
            and bool((mine_t["n"] == ref_t["n"]).all()) \
            and np.allclose(mine_t["turnover_ok"].fill_null(-1).to_numpy(), ref_t["turnover_ok"].fill_null(-1).to_numpy(), rtol=1e-9) \
            and bool((mine_t["rank"].fill_null(0).cast(pl.Int64).to_numpy()[pos]
                      == ref_t["rank"].fill_null(0).cast(pl.Int64).to_numpy()[pos]).all())
        stype = X.stypes_asof(lake, C.as_of_for(di))
        E = X.events_for_day(di, files, turn, stype)
        r = ix.filter((pl.col("ms_j") // C.DAY) == di)
        cls = []
        for s in r["symbol"].unique().to_list():
            t = SD._cls(s)
            cls.append(t.with_columns(pl.lit(s).alias("symbol")))
        r = r.join(pl.concat(cls), on=["symbol", "i"], how="left").filter(pl.col("cls") == "crypto")
        keys = ["symbol", "i", "side", "k", "j"]
        a = E.select(keys + ["level"]).with_columns(pl.col("side").cast(pl.Int8), pl.col("k").cast(pl.Float32))
        b = r.select(keys + ["level"]).with_columns(pl.col("side").cast(pl.Int8), pl.col("k").cast(pl.Float32))
        j = a.join(b, on=keys, how="full", suffix="_r", coalesce=True)
        only_new = int(j["level_r"].is_null().sum())
        only_ref = int(j["level"].is_null().sum())
        both = j.filter(pl.col("level").is_not_null() & pl.col("level_r").is_not_null())
        lv = float(np.max(np.abs(both["level"].to_numpy() / both["level_r"].to_numpy() - 1))) if both.height else 0.0
        out["days"][d] = {"events_new": E.height, "events_ref": r.height, "only_new": only_new, "only_ref": only_ref,
                          "max_rel_level_diff": lv, "symbols": int(E["symbol"].n_unique()) if E.height else 0,
                          "turnover_identical": bool(t_same),
                          "pass": only_new == 0 and only_ref == 0 and lv < 1e-9 and bool(t_same) and E.height > 0}
    out["pass"] = all(v["pass"] for v in out["days"].values())
    return out


# ============================================================================ tape (one download)
def tape_check() -> dict:
    from ai_trader.research.stoptail import extract as X

    pi = _di(TAPE_DAY)
    ref = pl.read_parquet(MSTAPE / "events" / f"{TAPE_SYM}.parquet").filter((pl.col("day") == TAPE_DAY) & (pl.col("tier") == 1))
    ev = ref.select("symbol", "i", "side", "k", "level", "j", "tier", "q", "ms_j").with_columns(
        ((pl.col("ms_j") + 13_000 - 1) // C.DAY).alias("day_idx"), ((pl.col("ms_j") - 6_000) // C.DAY).alias("day_lo"),
        (pl.col("ms_j") // C.DAY).alias("trig_day"))
    ev = ev.filter((pl.col("day_lo") == pi) & (pl.col("day_idx") == pi))
    free0 = shutil.disk_usage(C.ROOT).free
    r = X.tape_symbol(pi, TAPE_SYM, ev, datetime.now(UTC))
    got = pl.read_parquet(C.PARTS / TAPE_DAY / f"{TAPE_SYM}.parquet").sort("ms_j", "i", "side", "k")
    want = ref.join(ev.select("i", "side", "k", "j"), on=["i", "side", "k", "j"], how="semi").sort("ms_j", "i", "side", "k")
    cols = [c for c in got.columns if c in want.columns and c not in ("day",)]
    bad = []
    for c in cols:
        x, y = got[c], want[c]
        if x.dtype.is_float():
            ok = np.allclose(x.to_numpy(), y.cast(pl.Float64).to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
        else:
            ok = (x.cast(pl.Int64, strict=False).to_list() == y.cast(pl.Int64, strict=False).to_list()) if x.dtype.is_numeric() \
                else x.to_list() == y.to_list()
        if not ok:
            bad.append(c)
    tmp_left = len(list(C.RAW_TMP.glob("*"))) if C.RAW_TMP.exists() else 0
    # own temp output of the check (a December day is outside the forward window)
    shutil.rmtree(C.guard(C.PARTS / TAPE_DAY), ignore_errors=True)
    shutil.rmtree(C.guard(C.TAIL / TAPE_DAY), ignore_errors=True)
    return {"symbol": TAPE_SYM, "day": TAPE_DAY, "events": ev.height, "mb_streamed": r.get("mb"), "columns_compared": len(cols),
            "mismatched_columns": bad, "raw_tmp_files_left": tmp_left, "free_gb_before": round(free0 / 1e9, 1),
            "pass": ev.height > 0 and not bad and tmp_left == 0 and len(cols) >= 30}


# ============================================================================ counts by listing age (no outcome)
def counts() -> dict:
    from ai_trader.research.stoptape import data as SD

    lake = _lake()
    E = SD.raw_events().filter((pl.col("tier") == 1) & (pl.col("cls") == "crypto") & pl.col("found").fill_null(False))
    E = E.select("symbol", "ms_j", "dayi", "part")
    launch = C.launch_sources(E["symbol"].unique().to_list(), COSTAUD_AS_OF, lake)
    E = E.with_columns(pl.Series("launch_ms", [launch[s][0] for s in E["symbol"].to_list()], dtype=pl.Int64))
    age = C.age_days(E["ms_j"].to_numpy(), E["launch_ms"].cast(pl.Float64).fill_null(np.nan).to_numpy())
    E = E.with_columns(pl.Series("age", age), pl.Series("group", C.age_group(age).astype(str)))
    out = {"sources": {}, "by_part": {}}
    for s, (_, src) in launch.items():
        out["sources"][src] = out["sources"].get(src, 0) + 1
    for p in ("A", "B"):
        g = E.filter(pl.col("part") == p)
        out["by_part"][p] = {lab: {"events": int(h.height), "days": int(h["dayi"].n_unique()), "symbols": int(h["symbol"].n_unique()),
                                   "symbol_list": sorted(h["symbol"].unique().to_list())}
                             for lab in ("recent", "established", "unknown") for h in [g.filter(pl.col("group") == lab)]}
    tail5 = ("BTWUSDT", "RIVERUSDT", "INITUSDT", "WLDUSDT", "ICNTUSDT")
    mid_dec = C.ms_of(datetime(2026, 12, 15, tzinfo=UTC))
    out["named_tail_coins_age_days_at_2026-12-15"] = {s: round((mid_dec - launch[s][0]) / C.DAY) if launch.get(s, (None,))[0] else None
                                                     for s in tail5}
    # who crosses 730 days inside the forward window (2027-01-01 .. 2027-02-28), among December's mid crypto symbols
    w0, w1 = C.ms_of(C.START_DAY), C.ms_of(C.LAST_DAY) + C.DAY
    out["cross_730_in_window"] = sorted(s for s, (lm, _) in launch.items() if lm and w0 <= lm + C.AGE_N_DAYS * C.DAY < w1)
    # proxy check (PS-1 b): the lake launch_ts against allperp's launch_ms and the first Bybit perp-listing announcement
    uu = json.loads((C.ROOT / "data" / "research" / "allperp" / "universe.json").read_text(encoding="utf-8"))["symbols"]
    ann = (pl.read_parquet(C.ROOT / "data" / "research" / "wmn" / "events_refresh.parquet", columns=["source", "category", "symbols", "occur_ts"])
           .filter((pl.col("source") == "bybit_ann") & (pl.col("category") == "listing_perp")).explode("symbols")
           .group_by("symbols").agg(pl.col("occur_ts").min()))
    am = dict(ann.iter_rows())
    ag = {"n": 0, "allperp_equal": 0, "announcement_found": 0, "announcement_within_2d": 0, "same_group_by_announcement": 0,
          "announcement_far": []}
    for s, (lm, _) in launch.items():
        if lm is None:
            continue
        ag["n"] += 1
        ag["allperp_equal"] += int((uu.get(s) or {}).get("launch_ms") == lm)
        a = am.get(s)
        if a is not None:
            ag["announcement_found"] += 1
            ag["announcement_within_2d"] += int(abs(a - lm) <= 2 * C.DAY)
            ag["same_group_by_announcement"] += int((mid_dec - a < C.AGE_N_DAYS * C.DAY) == (mid_dec - lm < C.AGE_N_DAYS * C.DAY))
            if abs(a - lm) > 2 * C.DAY:
                ag["announcement_far"].append([s, round((lm - a) / C.DAY, 1)])
    out["source_agreement"] = ag
    return out


# ============================================================================ reproduction (dry run of the read code; no result row)
def repro() -> dict:
    from ai_trader.research.stoptail import read as R
    from ai_trader.research.stoptape import data as SD

    cr, _, _ = SD.sample()
    m = cr.filter(pl.col("tier") == 1)
    out = {"label": "REPRODUCTION of STOPTAPE (dry run of stoptail.read functions on November-December; no result row)",
           "values": {}, "checks": {}, "boot": {}}
    for p in ("A", "B"):
        g = m.filter(pl.col("part") == p)
        grp = np.where(np.isin(g["symbol"].to_numpy(), list(C.MARKK17)), "markk", "other")
        out["values"][f"mid_{p}"] = R.q99(g["S"].to_numpy())
        out["values"][f"markk_{p}"] = R.q99(g["S"].to_numpy()[grp == "markk"])
        out["values"][f"other_{p}"] = R.q99(g["S"].to_numpy()[grp == "other"])
        out["values"][f"n_markk_{p}"] = int((grp == "markk").sum())
        out["values"][f"n_other_{p}"] = int((grp == "other").sum())
        out["values"][f"days_{p}"] = int(g["dayi"].n_unique())
        if p == "B":
            dr = R.joint_draws(g["dayi"].to_numpy(), grp, g["S"].to_numpy())
            d = dr["other"] - dr["markk"]
            out["boot"]["B"] = {"sd_markk": float(np.nanstd(dr["markk"], ddof=1)), "sd_other": float(np.nanstd(dr["other"], ddof=1)),
                                "sd_diff": float(np.nanstd(d, ddof=1)), "diff_lo5": float(np.nanquantile(d, 0.05)),
                                "diff_hi95": float(np.nanquantile(d, 0.95)), "draws": int(np.isfinite(d).sum())}
    for k, v in PUBLISHED.items():
        out["checks"][k] = {"published": v, "reproduced": round(out["values"][k], 2), "pass": abs(out["values"][k] - v) <= 0.051}
    out["all_pass"] = all(c["pass"] for c in out["checks"].values())
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "all"
    p = C.OUT / "premise.json"
    res = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if cmd in ("c3", "all"):
        res["c3"] = c3_check()
        print(json.dumps(C.jsonable(res["c3"]))[:800], flush=True)
    if cmd in ("events", "all"):
        res["events"] = events_check()
        print(json.dumps(C.jsonable(res["events"]))[:1200], flush=True)
    if cmd == "tape" or (cmd == "all" and "--tape" in argv):
        res["tape"] = tape_check()
        print(json.dumps(C.jsonable(res["tape"])), flush=True)
    if cmd in ("counts", "all"):
        res["counts"] = counts()
        print(json.dumps(C.jsonable(res["counts"]))[:3000], flush=True)
    gating = [k for k in ("c3", "events", "tape") if k in res]
    res["all_pass"] = all(res[k]["pass"] for k in gating) and len(gating) == 3
    res["generated"] = datetime.now(UTC).isoformat(timespec="seconds")
    C.save("premise.json", res)
    if cmd in ("repro", "all"):
        r = repro()
        r["premise_all_pass"] = res["all_pass"]
        r["all_pass"] = bool(r["all_pass"] and res["all_pass"])
        C.save("repro.json", r)
        print(json.dumps(C.jsonable(r), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
