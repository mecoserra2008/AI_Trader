"""REPL-2b premise step D-REPL2B-P and reproductions D-REPL2B-0 (charter v3 PS-1 / RB-1). Counts, mechanics, comparators
and reproductions only: no statistic of a REPL-2b target is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name repl2b_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl2b.premise <part> [...]
    parts: filler fread rsf lq4f wick pegf basis pit       (pegx = one December flow_3s day; heavy slot)

Each part writes data/research/repl2b/premise_<part>.json = {"checks": {name: bool}, "counts": {...}}.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.repl2b import common as C

RNG = np.random.default_rng(C.SEED)


def _save(part: str, checks: dict, counts: dict) -> dict:
    r = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": bool(all(checks.values())), "counts": counts}
    C.save(f"premise_{part}.json", r)
    return r


# ============================================================================ filler
def filler_infos(save: bool = False) -> dict[str, dict]:
    """Filler info for every Binance kline symbol; cached in data/research/repl2b/filler_runs.parquet + filler_meta.json."""
    pq_, js = C.OUT / "filler_runs.parquet", C.OUT / "filler_meta.json"
    if pq_.is_file() and js.is_file() and not save:
        runs = pl.read_parquet(pq_)
        meta = json.loads(js.read_text(encoding="utf-8"))
        g = {s: np.sort(x["minute"].to_numpy()) for (s,), x in runs.group_by(["symbol"])}
        return {s: {**m, "run_minutes": g.get(s, np.array([], np.int64))} for s, m in meta.items()}
    infos, rows = {}, []
    for p in sorted(C.BNK.iterdir()):
        if not p.is_dir():
            continue
        inf = C.filler_info(p.name)
        infos[p.name] = inf
        if len(inf["run_minutes"]):
            rows.append(pl.DataFrame({"symbol": p.name, "minute": inf["run_minutes"]}))
    pl.concat(rows).write_parquet(C.out("filler_runs.parquet"))
    C.save("filler_meta.json", {s: {k: v for k, v in i.items() if k != "run_minutes"} for s, i in infos.items()})
    return infos


def part_filler() -> dict:
    infos = filler_infos(save=True)
    tot = {k: sum(i["counts"].get(k, 0) for i in infos.values()) for k in ("rows", "filler_rows", "run_rows", "dead_tail_rows", "runs")}
    ref = json.loads((C.ROOT / "data" / "research" / "repl2" / "premise_filler.json").read_text(encoding="utf-8"))["counts"]
    checks = {"files_180": len(infos) == 180, "rows_equal_repl2": tot["rows"] == ref["rows"], "filler_rows_equal_repl2": tot["filler_rows"] == ref["filler_rows"],
              "dead_tail_equal_repl2": tot["dead_tail_rows"] == ref["dead_tail_rows"]}
    return _save("filler", checks, {"totals": tot, "repl2": {k: ref.get(k) for k in ("rows", "filler_rows", "dead_tail_rows", "runs")},
                                    "bn1h_files": len(list(C.BN1H.glob("*.parquet"))), "funding_files": len(list(C.BNF.glob("*.parquet")))})


# ============================================================================ FREAD-BN
def part_fread() -> dict:
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.repl2b import freadbn as FB

    infos = filler_infos()
    _, cnt = FB.build_origins(infos, counts_only=True)
    checks, counts = {}, {"origins": cnt}
    # (a) comparator: live funding_stats on Binance prints = FREAD's origin features (pct, last, interval, run-rate)
    rows = []
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "LINKUSDT"):
        ts, r, _ = FB.series(sym, infos.get(sym))
        o = F.origins(ts)
        for i in RNG.choice(o, 3, replace=False):
            f = F.origin_features(ts, r, np.array([i]))
            t = C.datetime.fromtimestamp(ts[i] / 1000, C.UTC)
            hist = pl.DataFrame({"event_ts": pl.Series(ts, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")),
                                 "known_ts": pl.Series(ts, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")), "rate": r})
            live = X.funding_stats(hist, t)
            ok = (abs(live["pct"] - f["pct"][0]) < 1e-9 and abs(live["last"] - f["last"][0]) < 1e-15 and abs(live["interval_h"] - f["interval_h"][0]) < 1e-9
                  and abs(live["ann_pct_last"] - X.annualise(f["last"][0], f["interval_h"][0])) <= 0.05 + 1e-9 and live["n"] == f["n"][0])
            rows.append({"symbol": sym, "t": t.isoformat(), "ok": bool(ok), "pct": live["pct"], "ann_pct_last": live["ann_pct_last"]})
    checks["funding_stats_equal"] = all(x["ok"] for x in rows)
    counts["funding_stats"] = rows
    # (b) READAUD's published FREAD numbers from its origins file (exact)
    df = pl.read_parquet(C.ROOT / "data" / "research" / "readaud" / "fread_origins.parquet")
    pub = json.loads((C.ROOT / "data" / "research" / "readaud" / "fread.json").read_text(encoding="utf-8"))
    el = F.eligible(df)
    rep = {}
    for arm in ("7D_LAST", "24H_LAST"):
        for sg in ("IS", "HO"):
            y, g = F.arm_values(el.filter(pl.col("seg") == sg), arm)
            rep[f"{arm}_{sg}"] = {"n": int(len(y)), "median": float(np.median(y)), "pub_n": pub[arm][sg]["n"], "pub_median": pub[arm][sg]["median"]}
    checks["readaud_fread_medians_exact"] = all(v["n"] == v["pub_n"] and abs(v["median"] - v["pub_median"]) < 1e-12 for v in rep.values())
    counts["readaud_repro"] = rep
    # rebuild 3 symbols' origins from raw prints with READAUD's builder and compare to its saved file
    rr = []
    for sym in ("BTCUSDT", "SOLUSDT", "ARBUSDT"):
        ts, r = F.merged_series(sym)
        o = F.origins(ts)
        seg = F.segment_of(ts[o])
        o = o[seg != ""]
        f = F.origin_features(ts, r, o, realised=True)
        sv = df.filter(pl.col("symbol") == sym).sort("t")
        rr.append(bool(len(o) == sv.height and np.allclose(f["real7"], sv["real7"].to_numpy(), equal_nan=True, rtol=0, atol=1e-15)))
    checks["readaud_origins_rebuilt"] = all(rr)
    # (c) timing on Binance funding: ts on the hour grid; calc_ts within 60 s of ts; interval column vs spacing
    tchk = {"files": 0, "prints": 0, "off_grid": 0, "calc_gt_60s": 0, "interval_col_vs_spacing_mismatch": 0}
    for p in sorted(C.BNF.glob("*.parquet")):
        ts, r, calc = FB.raw_series(p.stem)
        d = pl.read_parquet(p, columns=["ts", "interval_h"]).sort("ts").unique("ts", keep="last", maintain_order=True)
        tchk["files"] += 1
        tchk["prints"] += len(ts)
        tchk["off_grid"] += int(np.sum(ts % C.H1 != 0))
        tchk["calc_gt_60s"] += int(np.sum(np.abs(calc - ts) > 60_000))
        sp = np.diff(ts) / C.H1
        tchk["interval_col_vs_spacing_mismatch"] += int(np.sum(np.abs(sp - d["interval_h"].to_numpy()[1:]) > 1e-9))
    counts["timing"] = tchk
    checks["funding_on_hour_grid"] = tchk["off_grid"] == 0
    checks["calc_ts_within_60s"] = tchk["calc_gt_60s"] == 0
    return _save("fread", checks, counts)


# ============================================================================ RSF-BN
def part_rsf() -> dict:
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import rsf as R
    from ai_trader.research.repl2b import rsfbn as RB

    infos = filler_infos()
    checks, counts = {}, {}
    syms, grid, L, lcnt = RB.load_closes(infos)
    pan = RB.rs4_blocked(L)
    counts["panel"] = {"load": lcnt}
    for sg in ("IS", "HO"):
        cols = RB.seg_cols(grid, sg)
        fin = np.isfinite(pan[:, cols])
        counts["panel"][sg] = {"coin_hours": int(fin.sum()), "hours": int(cols.sum()), "days": int(len(np.unique(grid[cols] // C.DAY))),
                               "symbols": int((fin.sum(axis=1) > 0).sum()), "median_members": float(np.median(fin.sum(axis=0)))}
        del fin
    # (a) live relative_strength on the Binance panel at 3 hours = rs_sigma_panel
    rows = []
    for jj in RNG.choice(np.flatnonzero(grid >= C.CUT), 3, replace=False):
        win = L[:, jj - 168: jj + 1]
        closes = {s: np.exp(win[i]) for i, s in enumerate(syms)}          # every symbol (NaN where missing), all basket members
        live = X.relative_strength(closes, set(syms), {"4h": 4})
        diffs = [abs(live["tokens"][s]["rs_sigma"]["4h"] - pan[i, jj]) for i, s in enumerate(syms)
                 if live["tokens"][s]["rs_sigma"].get("4h") is not None and np.isfinite(pan[i, jj])]
        n_live = sum(1 for s in syms if live["tokens"][s]["rs_sigma"].get("4h") is not None)
        rows.append({"close": C.iso(int(grid[jj])), "tokens_live": n_live, "tokens_panel": int(np.isfinite(pan[:, jj]).sum()),
                     "compared": len(diffs), "max_abs_diff": float(max(diffs)) if diffs else None})
    del L, pan
    import gc

    gc.collect()
    counts["relative_strength_live"] = rows
    # tolerance 1e-6: the panel's rolling variance uses cumulative sums over the whole history
    checks["relative_strength_equal"] = all(r["max_abs_diff"] is not None and r["max_abs_diff"] < 1e-6 and r["compared"] == r["tokens_panel"] for r in rows)
    # (b) READAUD's published H-AUD-RSF point numbers (lake bars at LAKE_AS_OF)
    s2, g2, L2 = R._panel()
    p2 = R.rs_sigma_panel(L2, horizons=(4,))[4]
    p2b = RB.rs4_blocked(L2)
    both = np.isfinite(p2) & np.isfinite(p2b)
    counts["blocked_vs_full_lake_panel"] = {"finite_equal_mask": bool((np.isfinite(p2) == np.isfinite(p2b)).all()),
                                            "max_abs_diff": float(np.max(np.abs(p2[both] - p2b[both])))}
    checks["blocked_equals_full"] = counts["blocked_vs_full_lake_panel"]["finite_equal_mask"] and counts["blocked_vs_full_lake_panel"]["max_abs_diff"] < 1e-9
    del p2b, both
    keep = g2 >= RC.ms(R.START)
    pub = json.loads((C.ROOT / "data" / "research" / "readaud" / "rsf.json").read_text(encoding="utf-8"))["4h"]
    rep = {}
    for sg in ("IS", "HO"):
        cols = keep & ((g2 < RC.CUT_MS) if sg == "IS" else (g2 >= RC.CUT_MS))
        sub = p2[:, cols]
        fin = np.isfinite(sub)
        rate = float(((np.abs(np.where(fin, sub, 0)) >= 2.5) & fin).sum() / fin.sum())
        rep[sg] = {"coin_hours": int(fin.sum()), "ratio": rate / R.NOMINAL["4h"], "q": float(np.quantile(np.abs(sub[fin]), 1 - R.NOMINAL["4h"])),
                   "pub_coin_hours": pub[sg]["coin_hours"], "pub_ratio": pub[sg]["ratio"], "pub_q": pub[sg]["empirical_threshold_at_nominal"]}
    checks["readaud_rsf_exact"] = all(v["coin_hours"] == v["pub_coin_hours"] and abs(v["ratio"] - v["pub_ratio"]) < 1e-12 and abs(v["q"] - v["pub_q"]) < 1e-12
                                      for v in rep.values())
    counts["readaud_repro"] = rep
    # (c) timing: bn1h close = the hour's last 1m kline close (12 random perp-hours on unfiltered rows)
    from ai_trader.research.repl2 import common as R2

    tm = []
    for s in RNG.choice(syms, 12, replace=False):
        b = pl.read_parquet(C.BN1H / f"{s}.parquet", columns=["ts", "close"])
        k = R2.read_raw(str(s))
        h = int(b["ts"][int(RNG.integers(b.height // 3, b.height))])
        km = k.filter((pl.col("ts") >= h) & (pl.col("ts") < h + C.H1)).sort("ts")
        tm.append(bool(km.height and abs(float(km["close"][-1]) - float(b.filter(pl.col("ts") == h)["close"][0])) < 1e-9))
    counts["bn1h_vs_klines"] = {"checked": len(tm), "ok": int(sum(tm))}
    checks["bn1h_close_is_last_kline"] = all(tm)
    return _save("rsf", checks, counts)


# ============================================================================ LQ4F-X
def part_lq4f() -> dict:
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import lq4f as RL
    from ai_trader.research.repl2b import lq4fx as LX

    checks, counts = {}, {}
    counts["window"] = LX.counts()
    # (b) READAUD's published H-REP-LQ4F (its own window, maps, bars, liquidations at LAKE_AS_OF), recomputed with lq4fx.match
    maps = RL.load_maps()
    bars = RL._bars(sorted(maps))
    df = pl.DataFrame(RL.hour_rows(maps, bars))
    cov, _ = RL.covered_hours()
    df = df.filter(pl.col("h").is_in(list(cov)) & (pl.col("exc") >= RL.MIN_EXC))
    lq = RC.lake().read_asof("liquidations", RC.LAKE_AS_OF, symbols=sorted(maps), start=RL.T0, end=RL.T1, filters={"venue": "bybit"},
                             columns=["symbol", "event_ts", "side", "price", "size"])
    m = LX.match(df, lq)
    pub = json.loads((C.ROOT / "data" / "research" / "readaud" / "lq4f.json").read_text(encoding="utf-8"))
    rep = {"matched": m.height, "mean": float(m["d"].mean()), "pub_matched": pub["matched"], "pub_mean": pub["mean"]}
    checks["readaud_lq4f_exact"] = rep["matched"] == rep["pub_matched"] and abs(rep["mean"] - rep["pub_mean"]) < 1e-12
    counts["readaud_repro"] = rep
    # (b') proxy: flow_1m hourly trade OHLC vs lake 1h last bars on the lake-bar map symbols; event-flag agreement
    lb_syms = sorted(set(maps) & set(bars["symbol"].unique().to_list()))
    fh = LX.flow_hours(lb_syms, LX.T0, LX.T1)
    jb = bars.filter(pl.col("event_ts") >= LX.T0).select("symbol", "event_ts", "open", "high", "low").join(fh, on=["symbol", "event_ts"], suffix="_f")
    rel = lambda a, b: (jb[a] / jb[b]).log().abs()  # noqa: E731
    counts["proxy"] = {"symbols": len(lb_syms), "hours_joined": jb.height,
                       "open_within_1bp": float((rel("open", "open_f") < 1e-4).mean()), "high_within_1bp": float((rel("high", "high_f") < 1e-4).mean()),
                       "low_within_1bp": float((rel("low", "low_f") < 1e-4).mean())}
    e_b = pl.DataFrame(RL.hour_rows(maps, bars.filter(pl.col("event_ts") >= LX.T0)))
    e_f = pl.DataFrame(RL.hour_rows(maps, fh))
    je = e_b.join(e_f, on=["symbol", "h", "side"], suffix="_f")
    counts["proxy"]["event_rows_joined"] = je.height
    counts["proxy"]["event_flag_agreement"] = float((je["event"] == je["event_f"]).mean())
    counts["proxy"]["events_bars"] = int(je["event"].sum())
    counts["proxy"]["events_flow"] = int(je["event_f"].sum())
    checks["proxy_computed"] = je.height > 0
    return _save("lq4f", checks, counts)


# ============================================================================ MEC-WICK (+ TRT-MARKGAP units)
def part_wick() -> dict:
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import mark as M
    from ai_trader.research.repl2b import wick as W

    checks, counts = {}, {}
    # (b) READAUD's published MEC-MARK shares from readaud.mark.build at LAKE_AS_OF
    mb = M.build()
    pub = json.loads((C.ROOT / "data" / "research" / "readaud" / "mark.json").read_text(encoding="utf-8"))["crypto"]
    rep = {}
    for p, (lo, hi) in (("A", M.PART_A), ("B", M.PART_B)):
        x = mb.filter((pl.col("cls") == "crypto") & (pl.col("t") >= RC.ms(lo)) & (pl.col("t") < RC.ms(hi)))
        rep[p] = {"units": x.height, "share": float(x["dis"].mean()), "pub_units": pub[p]["units"], "pub_share": pub[p]["share"]}
    checks["readaud_mark_exact"] = all(v["units"] == v["pub_units"] and abs(v["share"] - v["pub_share"]) < 1e-12 for v in rep.values())
    counts["readaud_repro"] = rep
    # units_ext's (fl, fm) = readaud.mark.units on 4 symbols (same bars, AS_OF of this programme)
    df = W.build()
    df.write_parquet(C.out("wick_units.parquet"))
    last = RC.lake_bars("last", None, C.utc(2026, 9, 20), as_of=W.AS_OF)
    mark = RC.lake_bars("mark", None, C.utc(2026, 10, 1), as_of=W.AS_OF)
    eq = []
    for s in ("BTCUSDT", "SOLUSDT", "DOGEUSDT", "SUIUSDT"):
        gl = last.filter(pl.col("symbol") == s).select("event_ts", "close", "high", "low")
        gm = mark.filter(pl.col("symbol") == s).select("event_ts", "close", "high", "low")
        u0 = pl.DataFrame(M.units(s, gl, gm)).select("t", "k", "side", "fl", "fm")
        u1 = df.filter(pl.col("symbol") == s).select("t", "k", "side", "fl", "fm")
        j = u1.join(u0, on=["t", "k", "side"], suffix="_0")
        eq.append(bool(j.height == u1.height and (j["fl"] == j["fl_0"]).all() and (j["fm"] == j["fm_0"]).all()))
    checks["units_equal_mark_units"] = all(eq)
    counts["units"] = W.counts(df)
    counts["by_cls"] = df.group_by("cls").len().sort("cls").to_dicts()
    return _save("wick", checks, counts)


# ============================================================================ PEGF
def _pegf_turn() -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.repl2b import pegf as PF

    files = sorted(CC.C3.glob("2026-*.parquet"))
    t_mine = PF.turnover(files)
    t_ref = pl.read_parquet(M.TURN)
    j = t_ref.join(t_mine, on=["symbol", "day"], suffix="_m")
    pos = j.filter(pl.col("turnover_ok") > 0)                 # ordinal ranks of tied zero-turnover symbols depend on row order
    ok = j.height == t_ref.height == t_mine.height and bool(
        ((pos["rank"] == pos["rank_m"]).all()) and np.allclose(j["turnover"].to_numpy(), j["turnover_m"].to_numpy(), rtol=1e-9, atol=1e-6, equal_nan=True))
    inst = M.instruments()
    li = PF.instruments_lake(CC.AS_OF)
    sp = []
    for s in ("ADAUSDT", "WIFUSDT", "TRUMPUSDT", "BTCUSDT", "SOLUSDT", "MONUSDT", "GRAMUSDT", "XLMUSDT", "RENDERUSDT", "ATOMUSDT", "JUPUSDT", "HYPEUSDT"):
        t = np.array([CC.ms(C.utc(2026, 12, d)) for d in (3, 10, 17, 24)])
        a1, b1 = M.sym_meta(inst, s, t)
        a2, b2 = M.sym_meta(li, s, t)
        sp.append(bool(all(x == y for x, y in zip(a1, a2, strict=True)) and np.allclose(b1, b2)))
    r = {"turnover_equal": bool(ok), "rows": t_ref.height, "zero_turnover_rank_ties": int((j["turnover_ok"] == 0).sum()), "instruments_checked": len(sp), "instruments_ok": int(sum(sp)),
         "c3_day_mb_median": float(np.median([f.stat().st_size for f in files]) / 1e6),
         "c3_symbols_last_day": int(pl.scan_parquet(files[-1]).select(pl.col("symbol").n_unique()).collect().item()),
         "dec_peg4h_coins_n60": int(PF.december_peg4h().group_by("symbol").len().filter(pl.col("len") >= 60).height)}
    C.save("premise_pegf_turn.json", r)
    return r


def _pegf_sym(s: str) -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.repl2b import pegf as PF

    days = [CC.DAY0 + timedelta(days=i) for i in range((CC.END - CC.DAY0).days)]
    days = [d for d in days if d >= C.utc(2026, 11, 30)]                     # December decisions (+ the tier input day)
    files = [CC.C3 / f"{d.date().isoformat()}.parquet" for d in days if (CC.C3 / f"{d.date().isoformat()}.parquet").is_file()]
    t_ref = pl.read_parquet(M.TURN)
    inst = M.instruments()
    P, P4 = PF.peg_symbol(s, files, C.utc(2026, 12, 1), CC.END, inst, t_ref)
    # COSTAUD's rows indexed on its full grid (from DAY0): shift the decision index by the December offset
    off = int((C.utc(2026, 12, 1) - CC.DAY0).total_seconds() * 1000) // CC.S3
    ref = pl.read_parquet(CC.MEAS / "full" / "peg" / f"{s}.parquet").filter(pl.col("i") >= off).with_columns(pl.col("i") - off)
    jj = ref.join(P, on=["i", "side"], suffix="_m")
    r4 = pl.read_parquet(CC.MEAS / "full" / "peg4h" / f"{s}.parquet").filter(pl.col("i") >= off).with_columns(pl.col("i") - off)
    j4 = r4.join(P4, on=["i", "side"], suffix="_m")
    # the last 15 minutes before END need the window past END (COSTAUD's grid ends at END too, so both drop them)
    ok = (jj.height == ref.height == P.height and bool((jj["filled"] == jj["filled_m"]).all())
          and bool(np.allclose(jj["cost"].to_numpy(), jj["cost_m"].to_numpy(), equal_nan=True, rtol=0, atol=1e-9))
          and j4.height == r4.height == P4.height and bool((j4["filled"] == j4["filled_m"]).all()))
    r = {"symbol": s, "rows": P.height, "ref_rows": ref.height, "joined": jj.height, "rows4h": P4.height, "ref4h": r4.height, "ok": bool(ok)}
    C.save(f"premise_pegf_{s}.json", r)
    return r


def part_pegf() -> dict:
    import subprocess

    syms = ("ADAUSDT", "WIFUSDT", "TRUMPUSDT")
    for a in ["pegf_turn", *[f"pegf_sym:{s}" for s in syms]]:
        subprocess.run([sys.executable, "-W", "ignore", "-m", "ai_trader.research.repl2b.premise", a], check=True)
    t = C.load("premise_pegf_turn.json")
    rows = [C.load(f"premise_pegf_{s}.json") for s in syms]
    checks = {"turnover_equal": t["turnover_equal"], "instruments_lake_vs_micro": t["instruments_ok"] == t["instruments_checked"],
              "peg_rows_equal_costaud": all(r["ok"] for r in rows)}
    return _save("pegf", checks, {"turnover": t, "peg_repro": rows})


def part_pegdry() -> dict:
    """The read pipeline (pegf.run_read + tier_tests) on COSTAUD's December 1-20 cache: its tier means and N equal the
    means of COSTAUD's own peg rows (tiered crypto) on the same decision days. December is COSTAUD's published Part B,
    not a REP-PEGF target."""
    from datetime import date

    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import stats as CS
    from ai_trader.research.repl2b import pegf as PF

    days = [date(2026, 12, d) for d in range(1, 21)]
    P, P4 = PF.run_read(days, CC.C3, "dry")
    tt = PF.tier_tests(P)
    T = CS.taker()
    R = CS._load("peg").join(T.select("symbol", "i", "tier", "cls", "t"), on=["symbol", "i"], how="left")
    R = R.filter((pl.col("cls") == "crypto") & pl.col("cost").is_not_nan() & (pl.col("t") >= CC.ms(C.utc(2026, 12, 1, 0, 0)))
                 & (pl.col("t") <= CC.ms(C.utc(2026, 12, 21))))
    R = R.filter(pl.Series([C.iso(int(t))[:10] in {d.isoformat() for d in days} for t in R["t"].to_list()]))
    M_ = P.filter(pl.col("cost").is_not_nan()).select("symbol", "t", "side", "tier", "cost")
    J = M_.join(R.select("symbol", "t", "side", pl.col("tier").alias("tier_ref"), pl.col("cost").alias("cost_ref")), on=["symbol", "t", "side"], how="left")
    missing_in_ref = int(J["cost_ref"].is_null().sum())
    Jm = J.drop_nulls("cost_ref")
    same = bool((Jm["tier"] == Jm["tier_ref"]).all()) and bool(np.allclose(Jm["cost"].to_numpy(), Jm["cost_ref"].to_numpy(), rtol=0, atol=1e-9))
    lost = R.join(M_, on=["symbol", "t", "side"], how="anti")
    last_day_end = CC.ms(C.utc(2026, 12, 21))
    lost_outside_boundary = int(lost.filter(pl.col("t") < last_day_end - 20 * 60_000).height)   # only the last 15 min may lack a window
    ref = {name: {"n": R.filter(pl.col("tier") == code).height, "mean": float(R.filter(pl.col("tier") == code)["cost"].mean())}
           for name, code in (("mid", 1), ("illiquid", 2))}
    mine = {k: {"n": tt["tiers"][k]["n"], "mean": tt["tiers"][k]["mean"]} for k in ("mid", "illiquid")}
    ok = same and missing_in_ref == 0 and lost_outside_boundary == 0
    mine["joined_rows"] = Jm.height
    mine["costaud_rows_not_in_read_at_boundary"] = int(lost.height)
    return _save("pegdry", {"read_pipeline_equals_costaud": ok, "peg4h_rows": P4.height > 0},
                 {"mine": mine, "costaud_rows": ref, "symbols": P["symbol"].n_unique(), "rows": P.height, "rows4h": P4.height})


def part_pegx(day: str = "2026-12-27") -> dict:
    """Extractor reproduction (heavy: one flow_3s day): pegf.build_day into a scratch directory equals COSTAUD's c3 file."""
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.forward_tests import _flow_lake
    from ai_trader.research.repl2b import pegf as PF

    lake = _flow_lake(None, PF.DUCK_MB)
    lake.con.execute("SET threads = 1")
    d = C.datetime.fromisoformat(day).replace(tzinfo=C.UTC)
    tmpdir = C.OUT / "pegx_check"
    for f in tmpdir.glob("*"):
        f.unlink()
    r = PF.build_day(lake, d, CC.AS_OF, out_dir=tmpdir)
    import pyarrow.parquet as pq

    fa, fb = pq.ParquetFile(str(tmpdir / f"{day}.parquet")), pq.ParquetFile(str(CC.C3 / f"{day}.parquet"))
    same = fa.metadata.num_rows == fb.metadata.num_rows and fa.schema_arrow.names == fb.schema_arrow.names
    na, nb = fa.metadata.num_rows, fb.metadata.num_rows
    if same:                                         # compare in aligned batches (memory)
        for ba, bb in zip(fa.iter_batches(batch_size=200_000), fb.iter_batches(batch_size=200_000), strict=True):
            if not pl.from_arrow(ba).equals(pl.from_arrow(bb)):
                same = False
                break
    del fa, fb
    (tmpdir / f"{day}.parquet").unlink()
    return _save("pegx", {"extract_equals_costaud_c3": same}, {"day": day, "build": r, "rows": na, "rows_ref": nb})


# ============================================================================ BASIS-F
def part_basis() -> dict:
    from ai_trader.research.readaud import basis as RB
    from ai_trader.research.repl2b import basisf as BF

    checks, counts = {}, {}
    pub = json.loads((C.ROOT / "data" / "research" / "readaud" / "basis.json").read_text(encoding="utf-8"))["crypto"]
    # READAUD read the snapshots on disk at its run; find the cut (hour of 12-29) at which its published numbers reappear
    from scipy import stats

    from ai_trader.research.readaud import common as RC

    recs = []
    for _s, d in RC.iter_xs(hi=C.utc(2026, 12, 29, 13)):
        a = C.datetime.fromisoformat(d["as_of"])
        for t in d["tokens"]:
            b = (t.get("basis_bp") or {}).get("mark_index")
            if b is not None:
                recs.append((a, t["symbol"], t["asset_class"], float(b)))
    best = None
    for hh in range(0, 13):
        hi = C.utc(2026, 12, 29, hh)
        vals = {"A": {}, "B": {}}
        cls = {}
        for a, sym, ac, b in recs:
            if a >= hi:
                continue
            vals["A" if a < RB.PART_B else "B"].setdefault(sym, []).append(b)
            cls[sym] = ac
        syms = sorted(s for s in cls if cls[s] == "crypto" and len(vals["A"].get(s, [])) >= RB.MIN_OBS and len(vals["B"].get(s, [])) >= RB.MIN_OBS)
        if len(syms) < 5:
            continue
        rho = float(stats.spearmanr([np.mean(vals["A"][s]) for s in syms], [np.mean(vals["B"][s]) for s in syms]).statistic)
        if len(syms) == pub["n"] and abs(rho - pub["rho"]) < 1e-12:
            best = {"cut": hi.isoformat(), "n": len(syms), "rho": rho}
            break
    checks["readaud_basis_exact"] = best is not None
    counts["readaud_repro"] = {"found": best, "pub_n": pub["n"], "pub_rho": pub["rho"]}
    dec, cls = BF.collect(C.utc(2026, 12, 1), C.utc(2026, 12, 29, 9))
    counts["december_so_far"] = {"crypto_tokens_ge100": int(sum(1 for s, v in dec.items() if cls.get(s) == "crypto" and len(v) >= BF.MIN_OBS)),
                                 "snapshots_per_day_recent": 48}
    return _save("basis", checks, counts)


# ============================================================================ PIT (lake) and timing (Binance)
def part_pit(k: int = 12) -> dict:
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.repl2b import lq4fx as LX
    from ai_trader.research.repl2b import wick as W

    lk = RC.lake()
    res, checks = {}, {}
    for pt in ("last", "mark"):
        d = RC.lake_bars(pt, None, C.utc(2026, 10, 2), as_of=W.AS_OF)
        rows = []
        for i in RNG.choice(d.height, k, replace=False):
            row = d.row(int(i), named=True)
            pre = lk.read_asof("bars", row["close_ts"] - timedelta(seconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                               end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "price_type": pt, "freq": "1h"})
            post = lk.read_asof("bars", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                                end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "price_type": pt, "freq": "1h"})
            rows.append(bool(row["known_ts"] >= row["close_ts"] and pre.height == 0 and post.height == 1 and float(post["close"][0]) == row["close"]))
        res[f"bars_{pt}_1h"] = {"checked": len(rows), "ok": int(sum(rows))}
        checks[f"bars_{pt}_1h"] = all(rows)
    # flow_1m (LQ4F-X's price source): a candle is invisible before it is finalised and visible at its known_ts
    syms = ["ADAUSDT", "WIFUSDT", "ARBUSDT", "OPUSDT", "APTUSDT", "SEIUSDT"]
    f = lk.read_asof("flow_1m", LX.AS_OF, symbols=syms, start=C.utc(2026, 12, 20), end=C.utc(2026, 12, 21), filters={"venue": "bybit", "category": "linear"},
                     columns=["symbol", "event_ts", "close", "known_ts"])
    rows = []
    for i in RNG.choice(f.height, k, replace=False):
        row = f.row(int(i), named=True)
        pre = lk.read_asof("flow_1m", row["known_ts"] - timedelta(milliseconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                           end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "category": "linear"})
        post = lk.read_asof("flow_1m", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                            end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "category": "linear"})
        rows.append(bool(row["known_ts"] >= row["event_ts"] + timedelta(minutes=1) and pre.height == 0 and post.height == 1))
    res["flow_1m"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["flow_1m"] = all(rows)
    lq = lk.read_asof("liquidations", LX.AS_OF, start=LX.T0, end=LX.T1, filters={"venue": "bybit"})
    rows = []
    for i in RNG.choice(lq.height, k, replace=False):
        row = lq.row(int(i), named=True)
        pre = lk.read_asof("liquidations", row["event_ts"] - timedelta(milliseconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                           end=row["event_ts"] + timedelta(milliseconds=1), filters={"venue": "bybit"})
        post = lk.read_asof("liquidations", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                            end=row["event_ts"] + timedelta(milliseconds=1), filters={"venue": "bybit"})
        rows.append(bool(row["known_ts"] >= row["event_ts"] and pre.height == 0 and post.height >= 1))
    res["liquidations"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["liquidations"] = all(rows)
    # recorded snapshots used by LQ4F-X / BASIS-F: geometry as_of within 30 min of xs as_of; printed basis present
    rows = []
    dirs = RC.snapshot_dirs(LX.T0, LX.T1)
    for i in RNG.choice(len(dirs), k, replace=False):
        s = dirs[int(i)]
        d = json.loads((s / "xs.json").read_text(encoding="utf-8"))
        g = json.loads((s / "geometry.json").read_text(encoding="utf-8")) if (s / "geometry.json").is_file() else None
        a = C.datetime.fromisoformat(d["as_of"])
        ok = g is not None and abs((C.datetime.fromisoformat(g["as_of"]) - a).total_seconds()) < 1800
        ok &= C.datetime.strptime(f"{s.parent.name} {s.name}", "%Y-%m-%d %H%M").replace(tzinfo=C.UTC) <= a + timedelta(minutes=1)
        rows.append(bool(ok))
    res["snapshots"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["snapshots"] = all(rows)
    return _save("pit", checks, res)


PARTS = {"filler": part_filler, "fread": part_fread, "rsf": part_rsf, "lq4f": part_lq4f, "wick": part_wick, "pegf": part_pegf,
         "pegx": part_pegx, "pegdry": part_pegdry, "basis": part_basis, "pit": part_pit}


def gate(parts=("filler", "fread", "rsf", "lq4f", "wick", "pegf", "pegx", "pegdry", "basis", "pit")) -> None:
    """RB-1: refuse unless every premise part exists with all checks passed."""
    for p in parts:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
            raise SystemExit(f"RB-1: premise part {p} missing or failed")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if p == "pegf_turn":
            print(json.dumps(C.jsonable(_pegf_turn())), flush=True)
            continue
        if p.startswith("pegf_sym:"):
            print(json.dumps(C.jsonable(_pegf_sym(p.split(":", 1)[1]))), flush=True)
            continue
        r = PARTS[p]()
        print(json.dumps(C.jsonable({"part": p, "checks": r["checks"], "all_pass": r["all_pass"]})), flush=True)
    _ = math
