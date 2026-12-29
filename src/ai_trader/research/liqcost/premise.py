"""D-LIQCOST-P: the LIQCOST premise step (charter v3 PS-1; committed before the registration; counts and mechanics only).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name liqcost_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqcost.premise <step> ...

Steps (each writes data/research/liqcost/premise_<step>.json with its checks):
  comparator  the cited live lines and constants (risk.yaml stop_slip_bps, live.rs max_loss, measure.py:207 peg_rows,
              collector.rs price = p)
  liqgate     LIQGATE's coverage / dedupe counts and its cluster minutes, rebuilt (prints from the lake, clusters through
              live.gates.liquidation_flags)
  stoptape    STOPTAPE's crypto sample rebuilt from MSTAPE (stoptape.data.sample) equals events_slim; its p99s per tier-part
  costaud     COSTAUD's peg rows recomputed with costaud.measure.peg_rows on 3 symbol-days; its peg-cost tier means
  lqpx        the print price against the 3 s mid on 3 symbol-days (sign only), and the c3 mid against the lake's flow_3s
              mid on the same symbol-days (proxy check)
  units       unit tables and counts after exclusions for every id (no outcome statistic)
  pilot       SEs of the registered estimators on placebo labels (cluster minutes shifted by +/- 3 days): no true label
  sanity      metric sanity on synthetic extremes
Seen before registering (disclosed): counts, the comparators, STOPTAPE's and COSTAUD's published numbers, the 3 symbol-day
print offsets, placebo SEs. Not seen: any statistic of S, peg cost or print offsets split by the true cluster labels, and
any print offset beyond the 3 symbol-days.
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

PX_DAYS = (("BTCUSDT", "2026-12-01"), ("ETHUSDT", "2026-11-21"), ("SOLUSDT", "2026-12-18"))   # fixed before any read


def _line(path: str, n: int) -> str:
    return (C.ROOT / path).read_text(encoding="utf-8").splitlines()[n - 1]


def comparator() -> dict:
    import yaml

    risk = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    tiers = None
    for v in risk.values():
        if isinstance(v, dict) and "tiers" in v:
            tiers = {t["name"]: t.get("stop_slip_bps") for t in v["tiers"]}
            break
    lines = {"risk.yaml:82": _line("config/risk.yaml", 82), "risk.yaml:83": _line("config/risk.yaml", 83),
             "live.rs:10": _line("crates/at-risk/src/live.rs", 10), "live.rs:608": _line("crates/at-risk/src/live.rs", 608),
             "live.rs:609": _line("crates/at-risk/src/live.rs", 609), "measure.py:207": _line("src/ai_trader/research/costaud/measure.py", 207),
             "collector.rs:97": _line("crates/at-flow/src/collector.rs", 97)}
    checks = {"tiers_mid_25_ill_60": tiers is not None and tiers.get("mid") == 25 and tiers.get("illiquid") == 60,
              "live_rs_max_loss_uses_stop_slip": "stop_slip_bps" in lines["live.rs:10"] and "stop_slip_bps" in lines["live.rs:609"],
              "peg_rows_at_207": lines["measure.py:207"].startswith("def peg_rows"),
              "collector_price_is_p": 'price: num(&x["p"])' in lines["collector.rs:97"]}
    r = {"checks": checks, "tiers_stop_slip_bps": tiers, "lines": lines}
    C.save("premise_comparator.json", r)
    return r


def liqgate() -> dict:
    raw = D.raw_count()
    D.build_liq()
    mine = D.liq_prints()
    theirs = pl.read_parquet(C.LIQGATE / "liq_prints.parquet")
    same = mine.sort("symbol", "ts", "side", "price", "size").drop("k").equals(theirs.sort("symbol", "ts", "side", "price", "size").drop("k"))
    hrs = D.covered_hours(mine)
    allh = np.arange(C.LIQ_START, C.AS_OF, C.H1)
    nop = np.setdiff1d(allh, hrs)
    per = {p: int((C.part_of(nop) == p).sum()) for p in C.PARTS}
    fm = D.flow_minutes_all()
    cov = D.covered_by_symbol(fm, hrs)
    # LIQGATE's coverage_by_symbol: per-symbol covered minutes
    cbs = pl.read_parquet(C.LIQGATE / "coverage_by_symbol.parquet")
    cov_eq = all(len(cov.get(s, [])) == int(n) for s, n in cbs.select("symbol", "covered_minutes").iter_rows())
    any_cov = np.unique(np.concatenate([v for v in cov.values() if len(v)]))
    share = {p: float((C.part_of(any_cov * C.MIN) == p).sum() / ((min(C.AS_OF, C.SPLIT if p == "A" else C.AS_OF) - (C.LIQ_START if p == "A" else C.SPLIT)) / C.MIN))
             for p in C.PARTS}
    D.build_clusters(cov, mine)
    cl = D.clusters()
    th = pl.read_parquet(C.LIQGATE / "clusters.parquet")
    cl_eq = cl.select("symbol", "minute").sort("symbol", "minute").equals(th.select("symbol", "minute").sort("symbol", "minute"))
    checks = {"raw_631508": raw == 631_508, "dedup_483834": mine.height == 483_834, "prints_equal_liqgate": bool(same),
              "no_print_hours_335": len(nop) == 335, "no_print_250_85": per == {"A": 250, "B": 85},
              "covered_minutes_equal_liqgate": bool(cov_eq), "share_covered_495_863": abs(share["A"] - 0.4953) < 0.001 and abs(share["B"] - 0.8629) < 0.001,
              "clusters_equal_liqgate": bool(cl_eq), "clusters_10709": cl.height == 10_709}
    r = {"checks": checks, "raw": raw, "dedup": mine.height, "hours_total": len(allh), "no_print_hours": len(nop), "no_print_by_part": per,
         "share_minutes_covered": share, "cluster_minutes": cl.height, "cluster_symbols": cl["symbol"].n_unique(),
         "cluster_minutes_by_part": {p: int((C.part_of(cl["minute"].to_numpy() * C.MIN) == p).sum()) for p in C.PARTS},
         "flow_symbols": len(cov)}
    C.save("premise_liqgate.json", r)
    return r


def stoptape() -> dict:
    from ai_trader.research.stoptape import data as SD

    cr, _tf, cnt = SD.sample()
    pr = json.loads((C.STOPTAPE / "premise.json").read_text(encoding="utf-8"))
    sl = pl.read_parquet(C.STOPTAPE / "events_slim.parquet")
    k = ["symbol", "i", "side", "k", "j"]
    a = cr.select(*k, "S", "t_trig", "tier").sort(k)
    b = sl.select(*k, "S", "t_trig", "tier").sort(k)
    eq = a.height == b.height and a.select(k).equals(b.select(k)) and bool(np.allclose(a["S"].to_numpy(), b["S"].to_numpy(), equal_nan=True)) \
        and a["t_trig"].equals(b["t_trig"])
    pts = {}
    for t, nm in ((C.MID, "mid"), (C.ILL, "illiquid")):
        for p in C.PARTS:
            x = cr.filter((pl.col("tier") == t) & (pl.col("part") == p))["S"].to_numpy()
            pts[f"{nm}_{p}"] = {"n": len(x), "p99": C.q99(x)}
    rm = json.loads((C.STOPTAPE / "res_mid.json").read_text(encoding="utf-8"))
    ri = json.loads((C.STOPTAPE / "res_il.json").read_text(encoding="utf-8"))
    pub = {**{f"mid_{p}": rm["parts"][p]["point"] for p in C.PARTS}, **{f"illiquid_{p}": ri["parts"][p]["point"] for p in C.PARTS}}
    checks = {"counts_equal_stoptape_premise": cnt == pr["counts"]["exclusions"], "sample_equals_events_slim": bool(eq),
              "p99_equal_published": all(abs(pts[k_]["p99"] - pub[k_]) < 1e-9 for k_ in pub)}
    r = {"checks": checks, "counts": cnt, "p99": pts, "published": pub}
    del cr, _tf, sl, a, b
    gc.collect()
    C.save("premise_stoptape.json", r)
    return r


def costaud() -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M

    picks = (("BTCUSDT", "2026-12-12"), ("WLDUSDT", "2026-12-10"), ("AAVEUSDT", "2026-11-15"))   # days with COSTAUD tiers
    inst = M.instruments()
    per = []
    for sym, day in picks:
        d0 = datetime.fromisoformat(day).replace(tzinfo=UTC)
        d1 = datetime.fromtimestamp(d0.timestamp() + 86400, UTC)
        d2 = datetime.fromtimestamp(d0.timestamp() + 2 * 86400, UTC)
        dm = datetime.fromtimestamp(d0.timestamp() - 86400, UTC)
        files = [C.C3 / f"{dm:%Y-%m-%d}.parquet", C.C3 / f"{day}.parquet", C.C3 / f"{d1:%Y-%m-%d}.parquet"]
        start = datetime.fromtimestamp(d0.timestamp() - 3600, UTC)          # the 00:00 decision's candle is 23:59:57
        dd = M.load_sym(sym, start=start, end=d2, files=[f for f in files if f.exists()])
        a = M.arrays(dd)
        T = pl.read_parquet(C.MEAS / "taker" / f"{sym}.parquet", columns=["i", "t", "tier", "cls", "stype"])
        T = T.filter((pl.col("t") >= int(d0.timestamp() * 1000)) & (pl.col("t") < int(d1.timestamp() * 1000)) & (pl.col("tier") >= 0))
        ms_dec = T["t"].to_numpy() - CC.S3
        dec = np.searchsorted(a["ms"], ms_dec)
        ok = (dec < len(a["ms"])) & (a["ms"][np.minimum(dec, len(a["ms"]) - 1)] == ms_dec)
        dec = dec[ok]
        tiers = T["tier"].to_numpy()[ok]
        caps = np.array([t["cap"] for t in CC.TIERS])
        q = caps[tiers]
        _, tick = M.sym_meta(inst, sym, a["ms"])
        fee_gap = CC.TAKER_BPS["crypto"] - CC.MAKER_BPS["crypto"]
        P = M.peg_rows(a, dec, tick[dec], q, False, fee_gap)
        P = P.with_columns(pl.Series("t", a["ms"][P["i"].to_numpy()] + CC.S3))
        F = pl.read_parquet(C.MEAS / "peg" / f"{sym}.parquet").join(T.select("i", "t"), on="i", how="inner")
        J = P.select("t", "side", "filled", "w", "cost").join(F.select("t", "side", pl.col("filled").alias("f2"), pl.col("w").alias("w2"),
                                                                     pl.col("cost").alias("c2")), on=["t", "side"], how="full", coalesce=True)
        both = J.filter(pl.col("cost").is_not_null() & pl.col("c2").is_not_null())
        diff = np.abs(both["cost"].to_numpy() - both["c2"].to_numpy())
        per.append({"symbol": sym, "day": day, "recomputed": P.height, "stored": F.height, "joined": both.height,
                    "max_abs_cost_diff": float(np.nanmax(diff)) if len(diff) else None,
                    "filled_equal": bool((both["filled"] == both["f2"]).all()) if both.height else False,
                    "w_equal": bool((both["w"] == both["w2"]).all()) if both.height else False})
        del dd, a
        gc.collect()
    st = json.loads((C.ROOT / "scratchpad" / "costaud" / "out" / "stats_results.json").read_text(encoding="utf-8"))["H-AUD-SLIPT-P"]
    U = D._load("peg", ["symbol", "i", "side", "cost"]).join(D._load("taker", ["symbol", "i", "t", "tier", "cls"]).unique(["symbol", "i"]),
                                                            on=["symbol", "i"], how="left")
    U = U.filter((pl.col("cls") == "crypto") & pl.col("cost").is_not_nan() & pl.col("cost").is_not_null())
    U = U.with_columns(pl.Series("part", C.part_of(U["t"].to_numpy())))
    means = {}
    for code, nm in ((1, "mid"), (2, "illiquid")):
        for p in C.PARTS:
            g = U.filter((pl.col("tier") == code) & (pl.col("part") == p))
            means[f"{nm}_{p}"] = {"n": g.height, "mean": float(g["cost"].mean())}
    pub = {f"{nm}_{p}": (st["tests"][nm][p]["mean"], st["tests"][nm][p]["n"]) for nm in ("mid", "illiquid") for p in C.PARTS}
    checks = {"peg_rows_equal_3_symbol_days": all(x["joined"] == x["stored"] == x["recomputed"] and x["max_abs_cost_diff"] is not None
                                                  and x["max_abs_cost_diff"] < 1e-9 and x["filled_equal"] and x["w_equal"] for x in per),
              "tier_means_equal_published": all(abs(means[k]["mean"] - pub[k][0]) < 1e-9 and means[k]["n"] == pub[k][1] for k in pub)}
    r = {"checks": checks, "symbol_days": per, "tier_means": means, "published": pub}
    C.save("premise_costaud.json", r)
    return r


def lqpx() -> dict:
    liq = D.liq_prints()
    rows, prox = [], []
    for sym, day in PX_DAYS:
        g = liq.filter((pl.col("symbol") == sym) & ((pl.col("ts") // C.DAY) == int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000) // C.DAY))
        c3 = D._c3_day(day, [sym])
        J = D.px_join_day(g, c3)
        for side in ("long", "short"):
            h = J.filter(pl.col("side") == side)
            rows.append({"symbol": sym, "day": day, "side": side, "n": h.height, "n_usable": int(h["o"].is_finite().sum()),
                         "median_o_pre": float(h["o_pre"].median()) if h.height else None,
                         "median_o_post": float(h["o_post"].median()) if h.height else None,
                         "median_o": float(h["o"].median()) if h.height else None,
                         "share_in_range": float(h.filter(pl.col("has_trade"))["in_range"].mean()) if h.filter(pl.col("has_trade")).height else None})
        # proxy: c3 mid vs the lake's flow_3s mid (latest known row per candle, known_ts <= c3's AS_OF 2026-12-29 06:30)
        import duckdb

        con = duckdb.connect()
        con.execute("SET threads=1")
        con.execute("SET memory_limit='500MB'")
        gl = (C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear" / f"date={day}" / "*.parquet").as_posix()
        q = f"""SELECT epoch_ms(event_ts)::BIGINT ms, mid FROM (SELECT event_ts, mid, row_number() OVER (PARTITION BY event_ts ORDER BY known_ts DESC) rn
                FROM read_parquet('{gl}', union_by_name=true) WHERE symbol = '{sym}' AND epoch_ms(known_ts) <= {C.ms(2026, 12, 29, 6, 30)}) WHERE rn = 1"""
        lk = pl.from_arrow(con.sql(q).to_arrow_table())
        con.close()
        m = c3.select("ms", pl.col("mid").alias("mid_c3")).join(lk, on="ms", how="inner")
        okm = m.filter(pl.col("mid").is_not_null() & pl.col("mid_c3").is_not_null())
        nbad = int(((okm["mid"] / okm["mid_c3"] - 1).abs() > 1e-9).sum()) if okm.height else None
        prox.append({"symbol": sym, "day": day, "c3_rows": c3.height, "lake_rows": lk.height, "joined": m.height,
                     "max_abs_rel_diff": float((okm["mid"] / okm["mid_c3"] - 1).abs().max()) if okm.height else None,
                     "n_differ": nbad, "share_equal": 1 - nbad / okm.height if okm.height else None})
        del c3, J
        gc.collect()
    sign_long = [r["median_o"] for r in rows if r["side"] == "long" and r["median_o"] is not None]
    sign_short = [r["median_o"] for r in rows if r["side"] == "short" and r["median_o"] is not None]
    # proxy rule (PS-1 b): c3 mid equals the lake's latest-known flow_3s mid on >= 99.9 % of joined candles (a differing
    # candle is a re-ingested revision the c3 build resolved to another known_ts: SOLUSDT 12-18 has 1 of 20,559). Below
    # 99.9 % MEC-LQPX would read flow_3s from the lake per day instead of c3.
    checks = {"proxy_c3_equals_lake_mid_999": all(p["joined"] == p["c3_rows"] and p["share_equal"] is not None and p["share_equal"] >= 0.999 for p in prox),
              "three_symbol_days_have_both_sides": len(sign_long) == 3 and len(sign_short) == 3}
    direction = ("bankruptcy" if all(x < -5 for x in sign_long) and all(x > 5 for x in sign_short)
                 else "fill" if all(abs(x) < 5 for x in sign_long + sign_short) else "mixed")
    r = {"checks": checks, "symbol_days": rows, "proxy": prox, "direction_on_3_symbol_days": direction,
         "decides": "bankruptcy -> register H1 as stated (long below -20, short above +20); fill -> register the other way round; mixed -> register as stated with the 20 bp margin"}
    C.save("premise_lqpx.json", r)
    return r


def _tierpart_counts(U: pl.DataFrame, lab_col: str, labs: tuple, tier_col: str = "tier", day_col: str = "dayi") -> dict:
    out = {}
    for (t, p), g in U.group_by([tier_col, "part"]):
        d = {}
        for lb in labs:
            h = g.filter(pl.col(lab_col) == lb)
            d[lb] = {"n": h.height, "days": int(h[day_col].n_unique()) if h.height else 0, "symbols": int(h["symbol"].n_unique()) if h.height else 0}
        out[f"{C.TIER_NAME.get(int(t), t)}_{p}"] = d
    return dict(sorted(out.items()))


def units() -> dict:
    liq = D.liq_prints()
    hrs = D.covered_hours(liq)
    fm = D.flow_minutes_all()
    cov = D.covered_by_symbol(fm, hrs)
    del fm
    gc.collect()
    cl = D.clusters()
    cld = D.cluster_dict(cl)
    D.stop_units(cov, cld)
    S = pl.read_parquet(C.OUT / D.STOPF, columns=["symbol", "tier", "part", "dayi", "t_trig", "lab", "trig_covered"])
    stop = _tierpart_counts(S, "lab", ("in", "out", "unknown"))
    # dedup sensitivity unit: one per (symbol, trigger second)
    Sd = S.with_columns((pl.col("t_trig") // 1000).alias("sec")).unique(["symbol", "sec", "tier"])
    stop_dedup = _tierpart_counts(Sd, "lab", ("in", "out"))
    no_flow_sym = sorted(set(S["symbol"].unique().to_list()) - set(cov))
    del S, Sd
    gc.collect()
    D.peg_units(cov, cld, cl)
    P = pl.read_parquet(C.OUT / D.PEGF, columns=["symbol", "tier", "part", "day", "lab", "dom", "side"])
    peg = _tierpart_counts(P, "lab", ("post", "other", "unknown"), day_col="day")
    del P
    gc.collect()
    D.px_units(liq)
    X = pl.read_parquet(C.OUT / D.PXF, columns=["symbol", "side", "part", "day", "o", "o_pre", "o_post", "has_trade"])
    px = {}
    for (sd, p), g in X.group_by(["side", "part"]):
        px[f"{sd}_{p}"] = {"prints": g.height, "usable": int(g["o"].is_finite().sum()),
                           "no_pre": int((~g["o_pre"].is_finite()).sum()), "no_post": int((~g["o_post"].is_finite()).sum()),
                           "days": int(g.filter(pl.col("o").is_finite())["day"].n_unique()),
                           "symbols": int(g.filter(pl.col("o").is_finite())["symbol"].n_unique())}
    px = dict(sorted(px.items()))
    del X
    gc.collect()
    gates = {"stop_mid_in_ge_200_both_parts": all(stop.get(f"mid_{p}", {}).get("in", {}).get("n", 0) >= C.MIN_IN_EVENTS for p in C.PARTS),
             "peg_post_ge_200_both_parts": all(sum(v["post"]["n"] for k, v in peg.items() if k.endswith(p)) >= C.MIN_POST_ROWS for p in C.PARTS),
             "px_usable_ge_1000_each_side_part": all(v["usable"] >= C.MIN_PRINTS for v in px.values())}
    checks = {"unit_tables_built": all((C.OUT / f).exists() for f in (D.STOPF, D.PEGF, D.PXF))}
    r = {"checks": checks, "gates_informational": gates, "stop": stop, "stop_dedup_symbol_second": stop_dedup, "stop_symbols_without_flow": no_flow_sym,
         "peg": peg, "px": px, "cluster_minutes": cl.height}
    C.save("premise_units.json", r)
    return r


def pilot() -> dict:
    """SEs of the registered estimators on placebo labels (cluster minutes shifted by +3 / -3 days): ln p99 ratio for STOPSLIP
    (mid and illiquid, per part) and the tier-matched peg difference for PEGCOST (per part). No true label is used."""
    from . import run as R

    S = pl.read_parquet(C.OUT / D.STOPF, columns=["tier", "part", "dayi", "S", "lab_pp", "lab_pm"])
    stop = {}
    for lc in ("lab_pp", "lab_pm"):
        for t, nm in ((C.MID, "mid"), (C.ILL, "illiquid")):
            for p in C.PARTS:
                g = S.filter((pl.col("tier") == t) & (pl.col("part") == p) & pl.col(lc).is_in(["in", "out"]))
                ins = (g[lc] == "in").to_numpy()
                if ins.sum() < 20:
                    stop[f"{lc}_{nm}_{p}"] = {"n_in": int(ins.sum())}
                    continue
                dr = R.boot_ratio(g["S"].to_numpy(), ins, g["dayi"].to_numpy(), B=500)
                lr = np.log(dr[np.isfinite(dr) & (dr > 0)])
                stop[f"{lc}_{nm}_{p}"] = {"n_in": int(ins.sum()), "n_out": int((~ins).sum()), "se_ln_ratio": float(np.std(lr, ddof=1)),
                                          "mde_ratio_80": float(np.exp(2.49 * np.std(lr, ddof=1)))}
    del S
    gc.collect()
    P = pl.read_parquet(C.OUT / D.PEGF, columns=["tier", "part", "day", "cost", "lab_pp", "lab_pm"])
    peg = {}
    for lc in ("lab_pp", "lab_pm"):
        for p in C.PARTS:
            g = P.filter((pl.col("part") == p) & pl.col(lc).is_in(["post", "other"]))
            post = (g[lc] == "post").to_numpy()
            dr = R.boot_diff(g["cost"].to_numpy(), post, g["tier"].to_numpy(), g["day"].to_numpy(), B=500)
            peg[f"{lc}_{p}"] = {"n_post": int(post.sum()), "se_diff": float(np.nanstd(dr, ddof=1)),
                                "mde_80": float(2.49 * np.nanstd(dr, ddof=1))}
    r = {"checks": {"computed": True}, "stop": stop, "peg": peg,
         "note": "placebo labels only: the 3-day-shifted windows carry no cascade; the SDs size the registered tests' power"}
    C.save("premise_pilot.json", r)
    return r


def sanity() -> dict:
    from . import run as R

    lab = C.window_label(np.array([10, 20, 30]), np.array([15, 25, 35]), np.array([12]), np.arange(0, 33))
    r_empty = C.ratio_q99(np.array([1.0, 2.0]), np.array([False, False]))
    r_zero = C.ratio_q99(np.array([1.0, 0.0, 0.0]), np.array([True, False, False]))
    co = C.conservative_offset(np.array([-80.0, 40.0, np.nan]), np.array([-60.0, 70.0, 1.0]), np.array([True, False, True]))
    d_empty = R.tier_matched_diff(np.array([1.0, 2.0]), np.array([False, False]), np.array([1, 1]))
    checks = {"window_label": lab.tolist() == ["in", "out", "unknown"], "ratio_empty_nan": not np.isfinite(r_empty),
              "ratio_zero_denominator_nan": not np.isfinite(r_zero), "conservative_offset": co[0] == -60.0 and co[1] == 40.0 and np.isnan(co[2]),
              "diff_empty_nan": not np.isfinite(d_empty)}
    r = {"checks": checks}
    C.save("premise_sanity.json", r)
    return r


def pit() -> dict:
    liq = D.liq_prints()
    import pyarrow.parquet as pq

    kmax = int(liq["k"].max())
    slim_max = pl.scan_parquet(C.LIQGATE / "flow1m_slim.parquet").select(pl.col("minute").max()).collect().item()
    c3_days = sorted(p.stem for p in C.C3.glob("2026-*.parquet"))
    checks = {"prints_known_le_asof": kmax <= C.AS_OF, "prints_event_lt_asof": int(liq["ts"].max()) < C.AS_OF,
              "flow_minutes_lt_asof": int(slim_max) < C.AS_OF // C.MIN, "c3_last_day_2026_12_28": c3_days[-1] == "2026-12-28"}
    r = {"checks": checks, "max_known": C.iso(kmax), "max_event": C.iso(int(liq["ts"].max())), "c3_days": len(c3_days),
         "c3_rows_last_day": pq.ParquetFile(C.C3 / f"{c3_days[-1]}.parquet").metadata.num_rows}
    C.save("premise_pit.json", r)
    return r


STEPS = {"comparator": comparator, "liqgate": liqgate, "stoptape": stoptape, "costaud": costaud, "lqpx": lqpx, "units": units,
         "pilot": pilot, "sanity": sanity, "pit": pit}


def gate() -> None:
    """RB-1: the statistics refuse to run unless every premise file exists with all checks passed."""
    bad = []
    for s in STEPS:
        f = C.OUT / f"premise_{s}.json"
        if not f.exists():
            bad.append(f"{s}: missing")
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        bad += [f"{s}.{k}" for k, v in r["checks"].items() if not v]
    if bad:
        raise SystemExit(f"RB-1: D-LIQCOST-P has not passed: {bad}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        res = STEPS[s]()
        C.log(s, json.dumps(C.jsonable(res["checks"])))
