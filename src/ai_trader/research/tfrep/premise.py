"""D-TFREP-P (charter v3 PS-1; committed before the TFREP registration). Counts and mechanics only: no statistic of any
TFREP target (TradFi markout, TradFi liquidation hazard ratio, TradFi print offset, TradFi open-window slip ratio) is
computed here. Pilots are off target (Tier-A crypto perps for AS1, a 12:00 ET placebo window for the stop slip, the gate's
own baseline rate for the hazard).

Steps (each its own governor job; outputs data/research/tfrep/premise_<step>.json with a `checks` dict):
  repro_as1   RB-1: H-AS1's frozen as1 on UNTESTED-2's own cache (PERPS / load untouched, save captured) = the published
              A +0.4358 / B +0.4414 bp, 1,095,926 events; the replica table rebuilds as1's output exactly; corrected pooling
              vs COSTAUD's +0.444 / +0.433 (diagnostic); Tier-A bootstrap SD per part (power pilot).
  repro_liq   RB-1: LIQGATE's published H-REP-WS05-10-NP RR (2.468 / 4.285) from its events file with its rr_stats;
              np_.symbol_events (outcome off) on SOXL, XAU, NVDA equals LIQGATE's event rows on the non-outcome columns;
              the R-FLOW-2 cluster minutes rebuilt from fresh lake reads (Lake.read_asof liquidations and flow_1m) on 3
              TradFi symbol-days equal clusters.parquet.
  repro_lqpx  RB-1: LIQCOST's run.lqpx unmodified on px_units = the published medians (-46.2 / +46.9 / -45.2 / +48.8 bp);
              data.px_join_day from fresh lake reads (flow_3s day partition, liquidations) on 3 TradFi symbol-days equals
              px_units row for row (equality only; no TradFi offset is aggregated).
  repro_slip  RB-1: STOPTAPE's TradFi sample rebuilt from the TradFi MSTAPE files has STOPTAPE's counts; stoptape.run.tradfi
              reproduces res_tradfi.json's by-session table.
  counts      universe, coverage per symbol / part / session, episodes, prints, stop events per window (counts only).
  sanity      synthetic extremes of every registered statistic.
  power       off-target pilots.
  combine     premise_repro.json = all repro checks.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name tfrep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfrep.premise <step>
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

AS1_PUB = {"A_h30": 0.43576989363224816, "B_h30": 0.44136329217567644, "n_events": 1_095_926}
AS1_FIX_REF = {"A_h30": 0.444, "B_h30": 0.433}
NP_PUB = {"A": 2.467768585882912, "B": 4.284945207319473}
LQPX_PUB = {("A", "long"): -46.24798385435747, ("A", "short"): 46.85570610216137, ("B", "long"): -45.212275780129985,
            ("B", "short"): 48.78267452164235}


def _close(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return abs(a - b) <= tol


# ============================================================================ repro_as1
def repro_as1() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    from . import as1 as A

    sha = A.check_frozen()
    r, T = A.run_frozen(U.PERPS)                         # UNTESTED-2's own cache and loader
    pub = {"A_h30": r["A"]["h30"]["mean"], "B_h30": r["B"]["h30"]["mean"], "n_events": r["all"]["n_events"],
           "A_t30": r["A"]["h30"]["t"], "B_t30": r["B"]["h30"]["t"]}
    published = json.loads((C.ROOT / "data" / "research" / "untested2" / "as1_results.json").read_text(encoding="utf-8"))
    ok_pub = (_close(pub["A_h30"], AS1_PUB["A_h30"], 1e-9) and _close(pub["B_h30"], AS1_PUB["B_h30"], 1e-9)
              and pub["n_events"] == AS1_PUB["n_events"]
              and _close(pub["A_h30"], published["A"]["h30"]["mean"], 1e-12) and _close(pub["B_h30"], published["B"]["h30"]["mean"], 1e-12))
    pb = int(U.PART_B.timestamp() * 1000)
    mine = A.parent_stat(T, pb)
    cmp_ = A.compare_parent(r, mine)
    fix = A.stats_by_part(T, pb, 30, None, C.SEED, 0.1)
    fixd = {"A_h30": fix["A"]["point"], "B_h30": fix["B"]["point"]}
    ok_fix = abs(fixd["A_h30"] - AS1_FIX_REF["A_h30"]) <= 2e-3 and abs(fixd["B_h30"] - AS1_FIX_REF["B_h30"]) <= 2e-3
    T.write_parquet(C.guard(C.OUT / "as1_tierA_table.parquet"), compression="zstd")
    out = {"as1_sha256": sha, "published_ref": AS1_PUB, "got": pub, "replica_vs_frozen": cmp_,
           "corrected_tierA": {p: {k: fix[p][k] for k in ("point", "lb95", "ub95", "boot_sd", "n_hours", "n_symbols", "n_symbol_days")}
                               for p in ("A", "B")},
           "corrected_ref_costaud_micro": AS1_FIX_REF, "corrected_within_2e-3": bool(ok_fix),
           "checks": {"as1_source_hash": True, "as1_published_reproduced": bool(ok_pub), "replica_equals_frozen": bool(cmp_["pass"])},
           "note": "corrected pooling compared with COSTAUD's MICRO-code reference (other event code); diagnostic, not a gate"}
    C.save("premise_repro_as1.json", out)
    return out


# ============================================================================ repro_liq
def _fresh_liq(as_of_ms: int, lo_ms: int, hi_ms: int) -> pl.DataFrame:
    """Fresh lake read of every liquidation print in [lo, hi), known by as_of (Lake.read_asof: latest revision per key),
    as LIQGATE's columns (symbol, ts, side, price, size)."""
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET threads = 1")
    lake.con.execute("SET memory_limit = '600MB'")
    d = lake.read_asof("liquidations", C.dt(as_of_ms), start=C.dt(lo_ms), end=C.dt(hi_ms), filters={"venue": "bybit"},
                       columns=["symbol", "event_ts", "side", "price", "size"])
    d = d.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).drop("event_ts")
    return d.unique(["symbol", "ts", "side", "price", "size"]).sort("symbol", "ts")


def _fresh_flow1m_minutes(sym: str, as_of_ms: int, lo_ms: int, hi_ms: int) -> np.ndarray:
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET threads = 1")
    lake.con.execute("SET memory_limit = '600MB'")
    d = lake.read_asof("flow_1m", C.dt(as_of_ms), symbols=[sym], start=C.dt(lo_ms), end=C.dt(hi_ms), filters={"category": "linear"},
                       columns=["event_ts", "close"])
    d = d.filter(pl.col("close").is_not_null() & (pl.col("close") > 0))
    return np.sort(np.unique((d["event_ts"].dt.epoch("ms").to_numpy() // C.MIN).astype(np.int64)))


def repro_liq() -> dict:
    from ai_trader.live import gates as G
    from ai_trader.research.liqgate import common as LC
    from ai_trader.research.liqgate import data as LD
    from ai_trader.research.liqgate import np_ as LN

    ev = pl.read_parquet(LC.OUT / "np_events.parquet")
    pub = {}
    ok_pub = True
    for p in ("A", "B"):
        s = LN.rr_stats(LN.eligible(ev.filter(~pl.col("symbol").is_in(G.POOL)), p))
        pub[p] = {k: s.get(k) for k in ("rr", "lb95", "ub95", "events", "symbols")}
        ok_pub &= _close(s["rr"], NP_PUB[p], 1e-12)
    # np_.symbol_events with the outcome off, against LIQGATE's rows (non-outcome columns)
    cl = LD.clusters()
    cols = ["part", "start_min", "end_min", "day", "n_bins", "mu_sum"]
    sev = {}
    ok_ev = True
    for sym in ("SOXLUSDT", "XAUUSDT", "NVDAUSDT"):
        e, _ = LN.symbol_events(sym, cl.filter(pl.col("symbol") == sym)["minute"].to_numpy(), None, outcome=False)
        a = e.select(cols).sort("end_min")
        b = ev.filter(pl.col("symbol") == sym).select(cols).sort("end_min")
        same = a.height == b.height and all(
            (np.allclose(a[c].to_numpy().astype(float), b[c].to_numpy().astype(float), rtol=0, atol=1e-9) if c != "part" else a[c].to_list() == b[c].to_list())
            for c in cols)
        sev[sym] = {"rows_mine": a.height, "rows_liqgate": b.height, "equal": bool(same)}
        ok_ev &= bool(same)
    # cluster minutes from fresh lake reads on 3 TradFi symbol-days (the symbol's day with the most cluster minutes)
    liq = _fresh_liq(LC.AS_OF, LC.LIQ_START, LC.AS_OF)
    hours = LD.covered_hours(liq)
    t0, t1 = LC.LIQ_START // LC.MIN, LC.AS_OF // LC.MIN
    ccheck = {}
    ok_cl = True
    lp = LD.liq_prints()
    for sym in ("SOXLUSDT", "XAUUSDT", "NVDAUSDT"):
        mine_prints = liq.filter(pl.col("symbol") == sym)
        their_prints = lp.filter(pl.col("symbol") == sym)
        fm = _fresh_flow1m_minutes(sym, LC.AS_OF, LC.LIQ_START, LC.AS_OF)
        cm = fm[LD.covered_mask(fm, hours)]
        clm = LD.cluster_minutes(sym, mine_prints, cm, t0, t1)
        ref = cl.filter(pl.col("symbol") == sym)["minute"].to_numpy().astype(np.int64)
        days = pl.DataFrame({"m": ref}).with_columns((pl.col("m") * LC.MIN // LC.DAY).alias("d")).group_by("d").len().sort("len", descending=True)
        dsel = int(days["d"][0])
        a = np.sort(clm[(clm * LC.MIN) // LC.DAY == dsel])
        b = np.sort(ref[(ref * LC.MIN) // LC.DAY == dsel])
        eq = bool(len(a) == len(b) and np.array_equal(a, b))
        ccheck[sym] = {"day": C.iso(dsel * LC.DAY), "clusters_fresh": int(len(a)), "clusters_liqgate": int(len(b)), "equal_day": eq,
                       "equal_all_days": bool(np.array_equal(np.sort(clm), np.sort(ref))), "prints_fresh": mine_prints.height,
                       "prints_liqgate": their_prints.height}
        ok_cl &= eq
    out = {"np_published": pub, "np_ref": NP_PUB, "symbol_events": sev, "clusters_fresh": ccheck,
           "fresh_prints_total": liq.height, "liqgate_prints_total": lp.height,
           "checks": {"np_published_reproduced": bool(ok_pub), "np_symbol_events_equal": bool(ok_ev), "cluster_minutes_fresh_equal": bool(ok_cl)}}
    C.save("premise_repro_liq.json", out)
    return out


# ============================================================================ repro_lqpx
def _fresh_c3(sym: str, day: datetime) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    from .as1 import DirPart, day_dir

    lake = Lake()
    lake.con.execute("SET threads = 1")
    lake.con.execute("SET memory_limit = '600MB'")
    d = DirPart(lake, day_dir(day)).read_asof("flow_3s", C.dt(C.READ_AS_OF), symbols=[sym], start=day, end=day + timedelta(days=1),
                                              filters={"venue": "bybit", "category": "linear"},
                                              columns=["symbol", "event_ts", "mid", "low", "high", "spread_bps", "book_cov"])
    d = d.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).drop("event_ts")
    return d.unique(["symbol", "ms"], keep="last")


def repro_lqpx() -> dict:
    from ai_trader.research.liqcost import common as LCc
    from ai_trader.research.liqcost import data as LDd

    from . import lqpx as Q

    r = Q.run_lqpx(None)
    pub, ok_pub = {}, True
    for (p, sd), ref in LQPX_PUB.items():
        got = r["parts"][p][sd]["median"]
        pub[f"{p}_{sd}"] = {"median": got, "ref": ref, "lb95": r["parts"][p][sd].get("lb95"), "ub95": r["parts"][p][sd].get("ub95")}
        ok_pub &= _close(got, ref, 1e-9)
    X = pl.read_parquet(LCc.OUT / LDd.PXF)
    tf = X.filter(pl.col("symbol").is_in(list(C.TF_ALL)))
    # three TradFi symbol-days: the busiest day of SOXL, XAU and NVDA
    chk, ok_fr = {}, True
    liq_all = None
    for sym in ("SOXLUSDT", "XAUUSDT", "NVDAUSDT"):
        g = tf.filter(pl.col("symbol") == sym)
        dsel = int(g.group_by("day").len().sort("len", descending=True)["day"][0])
        day = datetime.fromtimestamp(dsel * 86400, UTC)
        if liq_all is None:
            liq_all = _fresh_liq(LCc.AS_OF, LCc.LIQ_START, LCc.AS_OF)
        pr = liq_all.filter((pl.col("symbol") == sym) & ((pl.col("ts") // C.DAY) == dsel)).with_columns((pl.col("price") * pl.col("size")).alias("usd"))
        c3 = _fresh_c3(sym, day)
        mine = LDd.px_join_day(pr, c3).sort(["ts", "side", "price", "size"])
        ref = g.filter(pl.col("day") == dsel).sort(["ts", "side", "price", "size"])
        same_n = mine.height == ref.height
        eq = same_n
        if same_n:
            for c in ("o", "o_pre", "o_post"):
                a, b = mine[c].to_numpy().astype(float), ref[c].to_numpy().astype(float)
                eq &= bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-9)))
            eq &= mine["in_range"].to_list() == ref["in_range"].to_list()
        chk[sym] = {"day": day.date().isoformat(), "rows_fresh": mine.height, "rows_px_units": ref.height, "equal": bool(eq)}
        ok_fr &= bool(eq)
    out = {"lqpx_published": pub, "fresh_join": chk, "tradfi_rows_in_px_units": tf.height,
           "checks": {"lqpx_published_reproduced": bool(ok_pub), "px_join_fresh_equal": bool(ok_fr)}}
    C.save("premise_repro_lqpx.json", out)
    return out


# ============================================================================ repro_slip
def repro_slip() -> dict:
    from ai_trader.research.stoptape import common as SC
    from ai_trader.research.stoptape import run as SR

    from . import slip as S

    tf, cnt = S.tradfi_sample()
    pr = SC.load("premise.json")["counts"]["exclusions"]
    ok_cnt = cnt["tradfi_removed"] == pr["tradfi_removed"] and cnt["final_tradfi"] == pr["final_tradfi"]
    res = SR.tradfi(tf)
    pub = SC.load("res_tradfi.json")
    ok_tab = True
    for sess, tiers in pub["by_session"].items():
        for tier, d in tiers.items():
            for k, v in d.items():
                ok_tab &= _close(res["by_session"][sess][tier].get(k), v, 1e-9)
    out = {"symbols": S.tf_mstape_symbols(), "counts_mine": {k: cnt[k] for k in ("tradfi_removed", "final_tradfi")},
           "counts_stoptape": {k: pr[k] for k in ("tradfi_removed", "final_tradfi")},
           "us_cash_p99": {t: res["by_session"]["us_cash"][t]["p99"] for t in ("mid", "illiquid")},
           "checks": {"stoptape_tradfi_counts_equal": bool(ok_cnt), "stoptape_by_session_reproduced": bool(ok_tab)}}
    C.save("premise_repro_slip.json", out)
    return out


# ============================================================================ counts
def counts() -> dict:
    from ai_trader.live import gates as G
    from ai_trader.research.liqcost import common as LCc
    from ai_trader.research.liqcost import data as LDd
    from ai_trader.research.liqgate import common as LC
    from ai_trader.research.liqgate import data as LD
    from ai_trader.research.tfrisk import common as T
    from ai_trader.storage.lake import Lake

    from . import slip as S

    out, chk = {}, {}
    # universe
    types = T.tradfi_types()
    flow_syms = set(LD.flow_symbols())
    tf_flow = sorted(s for s in flow_syms if s in types)
    out["universe"] = {"tradfi_in_flow1m": tf_flow, "n": len(tf_flow), "types": {s: types[s] for s in tf_flow},
                       "spy_in_flow1m": "SPYUSDT" in flow_syms}
    chk["universe_equals_TF_ALL"] = tf_flow == sorted(C.TF_ALL)
    chk["spy_excluded"] = "SPYUSDT" not in C.TF_ALL
    # AS1 coverage: flow_1m minutes with book_cov >= 0.5 per symbol x part x session
    lake = Lake()
    lake.con.execute("SET threads = 1")
    lake.con.execute("SET memory_limit = '700MB'")
    f1 = lake.read_asof("flow_1m", C.dt(C.READ_AS_OF), symbols=list(C.TF_ALL), start=datetime(2026, 11, 7, tzinfo=UTC),
                        end=datetime(2026, 12, 29, tzinfo=UTC), filters={"category": "linear"}, columns=["symbol", "event_ts", "book_cov"])
    t = f1["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    f1 = f1.with_columns(pl.Series("sess", C.session_of(t).astype(str)),
                         pl.Series("part", np.where(t < C.ms(2026, 12, 3), "A", "B")),
                         (pl.col("book_cov").fill_null(0.0) >= 0.5).alias("ok"))
    cov = (f1.group_by("symbol", "part", "sess").agg(pl.len().alias("minutes"), pl.col("ok").sum().alias("book_ok"))
           .sort("symbol", "part", "sess"))
    out["as1_coverage"] = cov.to_dicts()
    tot = f1.group_by("symbol", "part").agg(pl.len().alias("minutes"), pl.col("ok").mean().alias("book_ok_share")).sort("symbol", "part")
    out["as1_coverage_symbol_part"] = tot.to_dicts()
    out["as1_dead_books"] = tot.filter(pl.col("symbol").is_in(list(C.DEAD_BOOKS))).to_dicts()
    out["as1_symbols"] = list(C.TF_AS1)
    chk["as1_both_parts_reachable"] = bool(tot.filter(pl.col("symbol").is_in(list(C.TF_AS1))).group_by("part").len().height == 2)
    del f1
    # WS05: TradFi episodes in LIQGATE's events (non-outcome columns), per part
    ev = pl.read_parquet(LC.OUT / "np_events.parquet", columns=["symbol", "part", "n_bins", "mu_sum", "day"])
    from ai_trader.research.liqgate import np_ as LN

    tfe = ev.filter(pl.col("symbol").is_in(list(C.TF_ALL)))
    ws = {}
    for p in ("A", "B"):
        q = LN.eligible(tfe, p)
        allnp = LN.eligible(ev.filter(~pl.col("symbol").is_in(G.POOL)), p)
        ws[p] = {"episodes_eligible": q.height, "symbols": sorted(q["symbol"].unique().to_list()), "days": int(q["day"].n_unique()),
                 "by_symbol": q.group_by("symbol").len().sort("len", descending=True).to_dicts(), "mu_sum": float(q["mu_sum"].sum()),
                 "share_of_np_primary_events": q.height / max(allnp.height, 1), "np_primary_events": allnp.height,
                 "episodes_all_tradfi": int(tfe.filter(pl.col("part") == p).height)}
    out["ws05"] = ws
    out["ws05_cluster_symbols"] = sorted(set(LD.clusters()["symbol"].unique().to_list()) & set(C.TF_ALL))
    chk["ws05_gate_60_episodes_A"] = ws["A"]["episodes_eligible"] >= 60
    chk["ws05_gate_60_episodes_B"] = ws["B"]["episodes_eligible"] >= 60
    # LQPX: TradFi prints with a finite offset per side x part (counts only)
    X = pl.read_parquet(LCc.OUT / LDd.PXF, columns=["symbol", "side", "part", "day", "o"]).filter(pl.col("symbol").is_in(list(C.TF_ALL)))
    lq = {}
    for p in ("A", "B"):
        for sd in ("long", "short"):
            g = X.filter((pl.col("part") == p) & (pl.col("side") == sd))
            gf = g.filter(pl.col("o").is_finite())
            lq[f"{p}_{sd}"] = {"prints": g.height, "finite_o": gf.height, "days": int(gf["day"].n_unique()), "symbols": int(gf["symbol"].n_unique()),
                               "symbols_ge50": int(gf.group_by("symbol").len().filter(pl.col("len") >= 50).height)}
            chk[f"lqpx_gate_1000_{p}_{sd}"] = gf.height >= LCc.MIN_PRINTS
    out["lqpx"] = lq
    out["lqpx_by_symbol"] = X.group_by("symbol").len().sort("len", descending=True).to_dicts()
    allp = pl.read_parquet(LCc.OUT / LDd.PXF, columns=["symbol", "o"])
    out["lqpx_share_of_mec_lqpx_sample"] = float(X.filter(pl.col("o").is_finite()).height / max(allp.filter(pl.col("o").is_finite()).height, 1))
    lp = LD.liq_prints()
    out["liq_prints_tradfi_liqgate"] = lp.filter(pl.col("symbol").is_in(list(C.TF_ALL))).height
    out["liq_prints_spy_liqgate"] = lp.filter(pl.col("symbol") == "SPYUSDT").height
    # SLIP: STOPTAPE TradFi stop events per window (counts only)
    tf, _ = S.tradfi_sample()
    d = S.label(tf)
    out["slip_stypes"] = d.group_by("stype").len().sort("stype").to_dicts()
    se = S.stock_etf(d)
    om = S.window_mask(se, S.OPEN, "us_cash")
    pm = S.window_mask(se, S.PRE, "extended")
    plm = S.window_mask(se, S.PLACEBO, "us_cash")
    cash = (se["session"] == "us_cash").to_numpy()
    ext = (se["session"] == "extended").to_numpy()
    se = se.with_columns(pl.Series("w_open", om), pl.Series("w_pre", pm), pl.Series("w_placebo", plm), pl.Series("cash", cash), pl.Series("ext", ext),
                         pl.Series("month", np.where(se["part"].to_numpy() == "A", "Nov", "Dec")))
    sl = {}
    for key, sub in (("all", se), ("Nov", se.filter(pl.col("month") == "Nov")), ("Dec", se.filter(pl.col("month") == "Dec")),
                     ("week_even", se.filter(pl.col("week_parity") == 0)), ("week_odd", se.filter(pl.col("week_parity") == 1))):
        sl[key] = {"open": int(sub["w_open"].sum()), "open_days": int(sub.filter(pl.col("w_open"))["dayi"].n_unique()),
                   "other_cash": int((sub["cash"] & ~sub["w_open"]).sum()), "pre": int(sub["w_pre"].sum()),
                   "pre_days": int(sub.filter(pl.col("w_pre"))["dayi"].n_unique()), "other_ext": int((sub["ext"] & ~sub["w_pre"]).sum()),
                   "placebo": int(sub["w_placebo"].sum()), "events": sub.height, "symbols": int(sub["symbol"].n_unique()),
                   "tiers": sub.group_by("tier").len().sort("tier").to_dicts()}
    out["slip"] = sl
    chk["slip_open_events_ge_100"] = sl["all"]["open"] >= 100
    chk["slip_open_days_ge_10"] = sl["all"]["open_days"] >= 10
    out["checks"] = {k: bool(v) for k, v in chk.items()}
    C.save("premise_counts.json", out)
    return out


# ============================================================================ sanity
def sanity() -> dict:
    from ai_trader.research.liqgate import np_ as LN
    from ai_trader.research.tfrisk import common as T

    from . import as1 as A
    from . import slip as S
    from . import ws05 as W

    chk, det = {}, {}
    empty = pl.DataFrame(schema={"symbol": pl.Utf8, "hour": pl.Int64, "day": pl.Int64, "s": pl.Float64, "nv": pl.Int64, "m": pl.Float64})
    r = A.corrected_stats(empty, 1, 0.1, B=50)
    chk["as1_empty"] = r["point"] is None and not r["pass"] and not r["fail"]
    const = pl.DataFrame({"symbol": ["X"] * 48 + ["Y"] * 48, "hour": list(range(48)) * 2, "day": [h // 24 for h in range(48)] * 2,
                          "s": [0.0] * 96, "nv": [5] * 96}).with_columns((pl.col("s") / pl.col("nv")).alias("m"))
    r = A.corrected_stats(const, 1, 0.1, B=50)
    det["as1_zero_markouts"] = {k: r[k] for k in ("point", "lb95", "ub95", "p", "pass", "fail")}
    chk["as1_zero_markouts_fail_not_pass"] = r["point"] == 0.0 and not r["pass"] and r["fail"]
    s = np.r_[np.zeros(50), np.zeros(50)]
    ins = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    days = np.r_[np.arange(50) % 10, np.arange(50) % 10]
    rc = S.ratio_cell(s, ins, days, 1, B=50)
    det["slip_zero_outside_p99"] = {k: rc.get(k) for k in ("ratio", "pass", "fail")}
    chk["slip_zero_denominator_no_pass"] = (rc["ratio"] is None or not np.isfinite(rc["ratio"])) and not rc["pass"]
    rc = S.ratio_cell(np.ones(10), np.r_[np.ones(5, bool), np.zeros(5, bool)], np.arange(10), 1, B=50)
    chk["slip_tiny_sample_gated"] = not rc["gate_ok"] and not rc["pass"]
    e = LN.rr_stats(pl.DataFrame(schema={"day": pl.Int64, "obs": pl.Float64, "exp": pl.Float64, "symbol": pl.Utf8}))
    chk["ws05_empty"] = e["rr"] is None and not e["pass"]
    chk["ws05_rule_gate"] = W.part_rule({"lb95": 2, "p": 0.01}, {"lb95": 2, "p": 0.01}, False) == (False, False)
    chk["ws05_rule_pass"] = W.part_rule({"lb95": 1.1, "p": 0.01, "ub95": 3}, {"lb95": 1.2, "p": 0.02, "ub95": 3}, True) == (True, False)
    chk["ws05_rule_fail"] = W.part_rule({"lb95": 0.5, "p": 0.5, "ub95": 1.1}, {"lb95": 1.2, "p": 0.02, "ub95": 3}, True) == (False, True)
    grid = np.arange(C.ms(2026, 11, 1), C.ms(2027, 1, 1), 7 * C.MIN + 13_000, dtype=np.int64)[:3000]
    chk["session_vectorised_equals_tfrisk"] = bool(np.array_equal(C.session_of(grid), T.session_of(grid)))
    em = C.et_minutes(grid)
    ref = np.array([(lambda d: d.hour * 60 + d.minute)(C.dt(int(x)).astimezone(C.NY)) for x in grid])
    chk["et_minutes_exact"] = bool(np.array_equal(em, ref))
    out = {"details": det, "checks": {k: bool(v) for k, v in chk.items()}}
    C.save("premise_sanity.json", out)
    return out


# ============================================================================ power (off target)
def _sd1m(symbols: list[str], lo: int, hi: int) -> float:
    from ai_trader.research.liqgate import data as LD

    sds = []
    for s in symbols:
        fm = LD.flow_minutes(s)
        fm = fm.filter((pl.col("minute") * C.MIN >= lo) & (pl.col("minute") * C.MIN < hi))
        m, c = fm["minute"].to_numpy(), fm["close"].to_numpy().astype(float)
        if len(m) < 1000:
            continue
        ok = np.diff(m) == 1
        r = np.diff(np.log(c))[ok]
        r = r[np.isfinite(r)]
        if len(r) > 500:
            sds.append(float(np.std(r) * 1e4))
    return float(np.median(sds)) if sds else float("nan")


def power() -> dict:
    from scipy import stats

    from ai_trader.research.untested2 import flow3s as U

    from . import slip as S

    out, chk = {}, {}
    rep = C.load("premise_repro_as1.json")
    z = stats.norm.ppf(0.95)
    # AS1: Tier-A bootstrap SD of the corrected statistic, scaled by the 1-minute return sd ratio and sqrt(symbols)
    pw = {}
    for p, (lo, hi) in (("A", (C.ms(2026, 11, 7), C.ms(2026, 12, 3))), ("B", (C.ms(2026, 12, 3), C.ms(2026, 12, 29)))):
        sd_t = rep["corrected_tierA"][p]["boot_sd"]
        s_tf, s_ta = _sd1m(list(C.TF_AS1), lo, hi), _sd1m(list(U.PERPS), lo, hi)
        se = sd_t * (s_tf / s_ta) * math.sqrt(len(U.PERPS) / len(C.TF_AS1))
        pw[p] = {"tierA_boot_sd_bp": sd_t, "sd1m_tradfi_bp": s_tf, "sd1m_tierA_bp": s_ta, "se_tradfi_bp": se,
                 "power_at_0.1bp": float(stats.norm.cdf(0.1 / se - z)), "power_at_0.2bp": float(stats.norm.cdf(0.2 / se - z)),
                 "power_at_0.44bp": float(stats.norm.cdf(0.44 / se - z))}
    out["REP-AS1-TF"] = pw
    # WS05: expected jumps under the gate's baseline in the eligible TradFi windows; SE(ln RR) ~ sqrt(2 / E0)
    cnt = C.load("premise_counts.json")
    wp = {}
    for p in ("A", "B"):
        e0 = cnt["ws05"][p]["mu_sum"]
        se = math.sqrt(2.0 / e0) if e0 > 0 else float("inf")
        wp[p] = {"expected_jumps_gate_baseline": e0, "se_ln_rr_de2": se, "power_at_rr2": float(stats.norm.cdf(math.log(2) / se - z)),
                 "power_at_rr1.5": float(stats.norm.cdf(math.log(1.5) / se - z))}
    out["REP-WS05-10-TF"] = wp
    # LQPX: the parent's day-bootstrap band width, scaled by sqrt(prints) (near-mechanical; the margin is large)
    from ai_trader.research.liqcost import common as LCc

    res = json.loads((LCc.OUT / "res_lqpx.json").read_text(encoding="utf-8"))
    lp = {}
    for p in ("A", "B"):
        for sd in ("long", "short"):
            r = res["parts"][p][sd]
            se_parent = (r["ub95"] - r["lb95"]) / (2 * z)
            n_tf = cnt["lqpx"][f"{p}_{sd}"]["finite_o"]
            se = se_parent * math.sqrt(r["n"] / max(n_tf, 1))
            lp[f"{p}_{sd}"] = {"se_parent_bp": se_parent, "n_parent": r["n"], "n_tradfi": n_tf, "se_tradfi_bp_scaled": se,
                               "power_if_true_45bp": float(stats.norm.cdf((45 - 20) / se - z)), "power_if_true_30bp": float(stats.norm.cdf((30 - 20) / se - z))}
    out["REP-LQPX-TF"] = lp
    # SLIP: placebo window [12:00, 12:05) ET vs other cash (open window excluded), stock / ETF, pooled
    tf, _ = S.tradfi_sample()
    d = S.stock_etf(S.label(tf))
    cash = d.filter((pl.col("session") == "us_cash") & ~pl.Series(S.window_mask(d, S.OPEN, "us_cash")))
    plm = S.window_mask(cash, S.PLACEBO, "us_cash")
    rc = S.ratio_cell(cash["S"].to_numpy(), plm, cash["dayi"].to_numpy(), C.SEED + 900)
    sdl = rc.get("boot_sd_ln")
    out["MEC-TFOPEN-SLIP"] = {"placebo_n_in": rc["n_in"], "placebo_days": rc["days_in"], "placebo_boot_sd_ln": sdl,
                              "power_at_R2_one_sided": float(stats.norm.cdf(math.log(2) / sdl - z)) if sdl else None,
                              "note": "the pre-stated point condition R >= 2 caps the pass probability near 0.5 at a true R of 2"}
    chk["as1_power_computed"] = all(math.isfinite(pw[p]["se_tradfi_bp"]) for p in pw)
    chk["ws05_power_computed"] = all(math.isfinite(wp[p]["se_ln_rr_de2"]) for p in wp)
    chk["slip_power_computed"] = sdl is not None
    out["checks"] = chk
    C.save("premise_power.json", out)
    return out


def combine() -> dict:
    parts = {s: C.load(f"premise_repro_{s}.json") for s in ("as1", "liq", "lqpx", "slip")}
    checks = {f"{s}.{k}": v for s, r in parts.items() for k, v in r["checks"].items()}
    out = {"checks": checks, "files": [f"premise_repro_{s}.json" for s in parts]}
    C.save("premise_repro.json", out)
    return out


STEPS = {"repro_as1": repro_as1, "repro_liq": repro_liq, "repro_lqpx": repro_lqpx, "repro_slip": repro_slip, "counts": counts,
         "sanity": sanity, "power": power, "combine": combine}

if __name__ == "__main__":
    r = STEPS[sys.argv[1]]()
    print(json.dumps(C.jsonable(r.get("checks", r)), indent=1)[:4000])
