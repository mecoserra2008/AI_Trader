"""STRESSCORR premise D-STRESSCORR-P (charter v3 PS-1 / RB-1), before registration. Counts, reproductions, mechanics and
power only: no statistic of an OSA-CORR-STRESS, TRT-STRESSCORR or REP-CORRST-BN target is computed here (no stress-hour
correlation of a coin on the by1h or bn1h panels; no outcome of a STRESSCORR origin).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name stresscorr -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.stresscorr.premise [a b c d e f | all]

a  Panel QA (D-BN1H-QA's items, computed here for STRESSCORR; another agent runs D-BN1H-QA for VOVREP): files, rows, duplicate
   ts, off-grid bars, gaps, zero-volume and filler-run bars, the Binance refresh merge (overlap agreement), first / last bars;
   units at the declared floors per half; by1h BTCUSDT = the lake's Bybit BTCUSDT LAST 1h closes on the overlap.
b  RB-1: (i) the live same-bet rule: every crypto corr_cache.json row with lake bars reproduced with gateaud.corr.corr_at (the
   live arithmetic), and the rows inside by1h's span recomputed on by1h bars (live arithmetic and the grid arithmetic used
   here); (ii) H-AUD-CORR (0.86 / 0.72) rebuilt from scratch with gateaud.corr (load_panel, classify_all, outcomes,
   segment_stat) and compared with res_corr.json and corr_rows.parquet; (iii) stresscorr.data.osa_rows' L (live rule) and Y
   (H-AUD-CORR's outcome) equal gateaud.corr's on the lake panel, and stresscorr's stress clock equals gateaud's.
c  D-STRESS-HRS: BTC stress hours per half (H-AUD-CORR's definition, and the ideation's proxy: pilot 207 / 514 / 100 / 142),
   their overlap; per-coin stress-hour pair counts per half and units at the 60-hour floor (Bybit and Binance); OSA per-origin
   eligibility counts (history, nL >= 300, nS >= 60, nY >= 30 pair counts) and non-btc_beta shares by the live rule.
d  REP-CORRST-BN counts on Binance: classify_all's symbol-origins and non-btc_beta rows per segment; outcome-window
   stress-hour pair counts (>= 30) per segment.
e  Metric sanity on synthetic data (Forbes-Rigobon mechanics and the u transform; OSA's mean test; empty samples; floors).
f  Power: OSA from a placebo outcome (the next 720 h ALL-hour correlation, not the target) per segment; TRT from unit counts;
   REP from counts and the parent's shares shrunk by a third. The cap of OSA-CORR-STRESS follows from its HO power.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.stresscorr import common as C
from ai_trader.research.stresscorr import data as D


def _by_panel() -> tuple[dict, list[str], dict]:
    syms, info = D.by_universe()
    P = D.build_panel("by", syms + [C.BTC], C.ms(2024, 12, 1), C.ms(2026, 12, 18, 21))
    return P, syms, info


def _bn_panel() -> dict:
    return D.build_panel("bn", D.bn_universe(), C.ms(2021, 1, 1), C.BN_DATA_END)


def _qa_summary(P: dict) -> dict:
    q = [x for x in P["qa"] if x.get("in_grid")]
    tot = sum(x["in_grid"] for x in q)
    return {"files": len(P["qa"]), "files_in_grid": len(q), "bars_in_grid": tot, "valid": sum(x["valid"] for x in q),
            "invalid_filler_or_price": sum(x["invalid_filler_or_price"] for x in q), "invalid_share": sum(x["invalid_filler_or_price"] for x in q) / tot if tot else None,
            "off_grid": sum(x["off_grid"] for x in q), "gaps_h": sum(x["gaps_h"] for x in q), "zero_qv_bars": sum(x["zero_qv_bars"] for x in q),
            "last_bar_counts": dict(sorted({k: sum(1 for x in q if x["last"][:10] == k) for k in {x["last"][:10] for x in q}}.items())[-8:]),
            "first_min": min(x["first"] for x in q), "last_max": max(x["last"] for x in q)}


def _dups(folder, syms) -> int:
    n = 0
    for s in syms:
        t = pl.read_parquet(folder / f"{s}.parquet", columns=["ts"])["ts"]
        n += t.len() - t.n_unique()
    return n


def _units_per_half(P: dict, halves: dict, floors: dict, crypto: set[str]) -> dict:
    out = {}
    ts, R = P["ts"], P["R"]
    for seg, hs in halves.items():
        ok = np.ones(R.shape[1], bool)
        for lo, hi in hs:
            a, b = int(np.searchsorted(ts, lo)), int(np.searchsorted(ts, hi))
            ok &= np.isfinite(R[a:b]).sum(0) >= floors[seg]
        out[seg] = int(sum(1 for j, s in enumerate(P["symbols"]) if j > 0 and s in crypto and ok[j]))
    return out


# ============================================================================ a
def part_a() -> dict:
    res: dict = {"part": "a", "checks": {}}
    P, syms, info = _by_panel()
    crypto = set(syms) - {C.BTC}
    res["by1h"] = {"universe": info, "qa": _qa_summary(P), "dup_ts_rows": _dups(C.BY1H, P["symbols"]),
                   "units_at_floors": _units_per_half(P, C.TRT_HALVES, C.TRT_MIN_BARS, crypto)}
    lts, lr = D.lake_btc_returns()
    pos = {int(t): i for i, t in enumerate(lts)}
    from ai_trader.research.gateaud.corr import _bars

    b = _bars([C.BTC], C.LAKE_AS_OF, C.dt(C.ms(2024, 12, 1))).with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).select("ts", pl.col("close").alias("lc"))
    bb = D.read_by1h(C.BTC).select("ts", "close").join(b, on="ts", how="inner")
    eq = int((np.abs(bb["close"].to_numpy() - bb["lc"].to_numpy()) <= 1e-9 * bb["lc"].to_numpy()).sum())
    rb, rl = P["R"][:, 0], np.array([lr[pos[int(t)]] if int(t) in pos else np.nan for t in P["ts"]])
    m = np.isfinite(rb) & np.isfinite(rl)
    res["by1h_btc_vs_lake"] = {"overlap_bars": bb.height, "equal_close": eq, "equal_share": eq / bb.height if bb.height else None,
                               "grid_returns_both": int(m.sum()), "max_abs_return_diff": float(np.max(np.abs(rb[m] - rl[m]))) if m.any() else None,
                               "lake_btc_first": C.iso(int(lts[np.argmax(np.isfinite(lr))])), "lake_btc_missing_hours_2020_09_on": int((~np.isfinite(lr)).sum())}
    res["checks"]["a.by1h_btc_equals_lake"] = bool(bb.height > 10000 and eq / bb.height >= 0.999)
    res["checks"]["a.by1h_filler_small"] = bool(res["by1h"]["qa"]["invalid_share"] is not None and res["by1h"]["qa"]["invalid_share"] < 0.01)
    del P
    Q = _bn_panel()
    res["bn1h"] = {"qa": _qa_summary(Q), "dup_ts_rows": _dups(C.BN1H, Q["symbols"]), "refresh_merge": Q["merge"],
                   "units_at_floors_bybit_halves": _units_per_half(Q, C.TRT_HALVES, C.TRT_MIN_BARS, set(Q["symbols"]) - {C.BTC}),
                   "units_at_floors_binance_is_halves": _units_per_half(Q, {"IS": C.BN_IS_HALVES}, C.TRT_MIN_BARS, set(Q["symbols"]) - {C.BTC}),
                   "grid": [C.iso(int(Q["ts"][0])), C.iso(int(Q["ts"][-1]))]}
    mg = Q["merge"].values()
    res["checks"]["a.bn_refresh_overlap_agrees"] = bool(all(v.get("overlap_bars", 0) == 0 or v["overlap_equal_close"] / v["overlap_bars"] >= 0.99 for v in mg))
    res["checks"]["a.bn1h_filler_small"] = bool(res["bn1h"]["qa"]["invalid_share"] is not None and res["bn1h"]["qa"]["invalid_share"] < 0.02)
    # bn1h coverage of REP's HO outcome windows: files live at 2026-11-23 must reach 2026-12-23
    late = [x for x in Q["qa"] if x.get("in_grid") and x["last"] >= "2026-11-23" and x["last"] < "2026-12-23"]
    res["bn1h"]["files_ending_inside_rep_ho_windows"] = [(x["sym"], x["last"]) for x in late]
    res["checks"]["a.bn_covers_rep_ho"] = bool(len(late) <= 5)
    C.save("premise_a.json", res)
    return res


# ============================================================================ b
def part_b() -> dict:
    from ai_trader.research.gateaud import common as GC
    from ai_trader.research.gateaud import corr as G

    res: dict = {"part": "b", "checks": {}}
    cache = json.loads((C.ROOT / "data" / "live" / "corr_cache.json").read_text(encoding="utf-8"))
    syms, _ = D.by_universe()
    rows = []
    for s, v in sorted(cache.items()):
        if s not in syms and s != C.BTC:
            continue
        t = int(v["ts_ms"])
        c, n = G.corr_at(s, t)
        r = {"symbol": s, "ts": C.iso(t), "cache": v["corr"], "lake": c, "lake_n": n, "diff_lake": None if c is None else abs(c - v["corr"])}
        # by1h: live arithmetic (common bars, consecutive common-bar returns) and grid arithmetic
        if t - C.CORR_W * C.H1 >= C.ms(2024, 12, 1) and t <= C.ms(2026, 12, 18, 21) and (C.BY1H / f"{s}.parquet").exists():
            a = D.read_by1h(s).filter((pl.col("ts") >= t - C.CORR_W * C.H1) & (pl.col("ts") + C.H1 <= t)).select("ts", pl.col("close").alias("ca"))
            bt = D.read_by1h(C.BTC).filter((pl.col("ts") >= t - C.CORR_W * C.H1) & (pl.col("ts") + C.H1 <= t)).select("ts", pl.col("close").alias("cb"))
            j = a.join(bt, on="ts").sort("ts").filter((pl.col("ca") > 0) & (pl.col("cb") > 0))
            ra, rb = np.diff(np.log(j["ca"].to_numpy())), np.diff(np.log(j["cb"].to_numpy()))
            live_by = float(np.corrcoef(ra, rb)[0, 1]) if len(ra) >= C.CORR_MIN_OBS else None
            r |= {"by1h_live_arith": live_by, "by1h_n": len(ra), "diff_by1h_live": None if live_by is None else abs(live_by - v["corr"])}
        rows.append(r)
    res["corr_cache"] = rows
    lk = [r for r in rows if r["lake"] is not None]
    byr = [r for r in rows if r.get("by1h_live_arith") is not None]
    res["checks"]["b.corr_cache_lake_exact"] = bool(len(lk) >= 3 and max(r["diff_lake"] for r in lk) < 1e-10)
    # by1h bars are 15m-aggregated Bybit klines; the live rule closes on mainnet 1h klines: require agreement within 0.02
    res["checks"]["b.corr_cache_by1h_close"] = bool(len(byr) >= 3 and max(r["diff_by1h_live"] for r in byr) < 0.02)
    res["corr_cache_summary"] = {"crypto_rows": len(rows), "lake_rows": len(lk), "max_diff_lake": max((r["diff_lake"] for r in lk), default=None),
                                 "by1h_rows": len(byr), "max_diff_by1h": max((r["diff_by1h_live"] for r in byr), default=None)}
    # (ii) H-AUD-CORR rebuilt from scratch
    C.log("b: gateaud lake panel")
    P = G.load_panel()
    cls = G.classify_all(P, GC.CORR_IS[0], GC.CORR_HO[1])
    df = G.outcomes(P, cls)
    st_is, st_ho = G.segment_stat(df, *GC.CORR_IS), G.segment_stat(df, *GC.CORR_HO)
    old = json.loads((C.GATEAUD_OUT / "res_corr.json").read_text(encoding="utf-8"))
    keys = ("share", "se", "origins", "n", "count", "lb95", "ub95", "co_stop_ratio")
    cmp_ = {seg: {k: {"rebuilt": new[k], "published": old[seg][k], "abs_diff": abs(new[k] - old[seg][k])} for k in keys} for seg, new in (("IS", st_is), ("HO", st_ho))}
    res["h_aud_corr"] = cmp_
    res["checks"]["b.h_aud_corr_exact"] = bool(all(v["abs_diff"] <= 1e-12 for seg in cmp_.values() for v in seg.values()))
    pub = pl.read_parquet(C.GATEAUD_OUT / "corr_rows.parquet")
    j = df.join(pub, on=["origin", "symbol"], how="full", suffix="_p")
    both = j.filter(pl.col("stress_corr").is_not_null() & pl.col("stress_corr_p").is_not_null())
    res["h_aud_corr_rows"] = {"rebuilt": df.height, "published": pub.height, "joined_both_stress": both.height,
                              "max_abs_stress_diff": float((both["stress_corr"] - both["stress_corr_p"]).abs().max()) if both.height else None}
    res["checks"]["b.h_aud_corr_rows_exact"] = bool(df.height == pub.height and both.height > 0 and res["h_aud_corr_rows"]["max_abs_stress_diff"] <= 1e-12)
    # (iii) stresscorr's builders equal gateaud's on the lake panel
    st_g = G.stress_flags(P)
    lts, lr = D.lake_btc_returns()
    st_m = D.stress_from_returns(lr)
    pos = {int(t): i for i, t in enumerate(lts)}
    ix = np.array([pos.get(int(t), -1) for t in P["ts"]])
    okm = ix >= 0
    res["stress_clock"] = {"lake_panel_hours": int(len(P["ts"])), "mapped": int(okm.sum()), "equal": int((st_g[okm] == st_m[ix[okm]]).sum())}
    res["checks"]["b.stress_clock_equal"] = bool(okm.sum() > 0 and res["stress_clock"]["equal"] == okm.sum())
    Pv = {"venue": "lake", "symbols": P["symbols"], "ts": P["ts"], "R": P["R"], "first": P["first"]}
    rows_m = D.osa_rows(Pv, st_g, GC.CORR_IS[0], GC.CORR_HO[1], set(P["symbols"][1:]), with_target=True)
    jj = rows_m.join(df.select("origin", pl.col("symbol").alias("sym"), "corr", "stress_corr"), on=["origin", "sym"], how="inner")
    dL = jj.filter(pl.col("corr").is_not_null())
    dY = jj.filter(pl.col("stress_corr").is_not_null())
    res["builder_equivalence"] = {"rows_stresscorr": rows_m.height, "rows_gateaud": df.height, "joined": jj.height,
                                  "max_abs_L_diff": float((dL["L"] - dL["corr"]).abs().max()) if dL.height else None,
                                  "max_abs_Y_diff": float((dY["Y"] - dY["stress_corr"]).abs().max()) if dY.height else None,
                                  "Y_nan_where_gateaud_has_value": int(dY.filter(pl.col("Y").is_nan()).height)}
    # gateaud rows need an outcome window; stresscorr additionally needs the 2,160 h predictor window
    be = res["builder_equivalence"]
    res["checks"]["b.builders_equal_gateaud"] = bool(jj.height > 1000 and be["max_abs_L_diff"] <= 1e-12 and be["max_abs_Y_diff"] <= 1e-12
                                                     and be["Y_nan_where_gateaud_has_value"] == 0)
    C.save("premise_b.json", res)
    return res


# ============================================================================ c
def _flag_counts(ts: np.ndarray, f: np.ndarray, halves: dict) -> dict:
    out = {}
    for seg, hs in halves.items():
        out[seg] = []
        for lo, hi in hs:
            m = (ts >= lo) & (ts < hi)
            out[seg].append({"from": C.iso(lo), "to": C.iso(hi), "hours": int(m.sum()), "stress": int(f[m].sum())})
    return out


def _coin_pairs(P: dict, st: np.ndarray, halves: dict, crypto: set[str]) -> dict:
    ts, R = P["ts"], P["R"]
    out = {}
    for seg, hs in halves.items():
        cnt = []
        for lo, hi in hs:
            a, b = int(np.searchsorted(ts, lo)), int(np.searchsorted(ts, hi))
            fin = np.isfinite(R[a:b]) & np.isfinite(R[a:b, 0])[:, None] & st[a:b][:, None]
            cnt.append(fin.sum(0))
        js = [j for j, s in enumerate(P["symbols"]) if j > 0 and s in crypto]
        c1, c2 = cnt[0][js], cnt[1][js]
        both = (c1 >= C.TRT_MIN_STRESS) & (c2 >= C.TRT_MIN_STRESS)
        out[seg] = {"coins_with_any": int(((c1 > 0) | (c2 > 0)).sum()), "half1_median": float(np.median(c1[c1 > 0])) if (c1 > 0).any() else None,
                    "half2_median": float(np.median(c2[c2 > 0])) if (c2 > 0).any() else None, "units_60_both_halves": int(both.sum())}
    return out


def part_c() -> dict:
    res: dict = {"part": "c", "checks": {}}
    P, syms, _ = _by_panel()
    crypto = set(syms) - {C.BTC}
    st = D.stress_for(P)
    lts, lr = D.lake_btc_returns()
    lf, lpx = D.stress_from_returns(lr), D.proxy_flags(lr)
    pf_by = D.proxy_flags(P["R"][:, 0])
    res["bybit"] = {"haudcorr_lake_btc": _flag_counts(lts, lf, C.TRT_HALVES), "proxy_lake_btc": _flag_counts(lts, lpx, C.TRT_HALVES),
                    "proxy_by1h_btc (pilot)": _flag_counts(P["ts"], pf_by, C.TRT_HALVES)}
    m = (lts >= C.ms(2024, 12, 1)) & (lts < C.ms(2026, 12, 18, 21))
    a, b = lf[m], lpx[m]
    res["bybit"]["overlap"] = {"haudcorr": int(a.sum()), "proxy": int(b.sum()), "both": int((a & b).sum()), "jaccard": float((a & b).sum() / (a | b).sum()),
                               "proxy_inside_haudcorr_share": float((a & b).sum() / b.sum()) if b.sum() else None}
    pilot = [207, 514, 100, 142]
    got = [x["stress"] for seg in ("IS", "HO") for x in res["bybit"]["proxy_by1h_btc (pilot)"][seg]]
    # informational (the pilot's script is not in the repo; its exact window rule is unknown): not a gating check
    res["bybit"]["pilot_reproduced"] = {"pilot": pilot, "got": got,
                                        "within_5pct": bool(all(abs(g - p) <= max(5, 0.05 * p) for g, p in zip(got, pilot, strict=True)))}
    res["bybit"]["coin_pairs"] = _coin_pairs(P, st, C.TRT_HALVES, crypto)
    # OSA eligibility counts (no outcome value: pair counts and the predictor-side classification only)
    seg_counts = {}
    for seg, (lo, hi) in (("IS", C.OSA_IS), ("HO", C.OSA_HO)):
        r = D.osa_rows(P, st, lo, hi, crypto, with_target=False)
        e = r.filter(pl.col("L").is_not_nan() & pl.col("S").is_not_nan() & (pl.col("nY") >= C.MIN_STRESS_Y))
        per = e.group_by("origin").len()
        seg_counts[seg] = {"origins": int(r["origin"].n_unique()), "coin_origins_history": r.height, "eligible_coin_origins": e.height,
                           "eligible_origins_min_coins": int((per["len"] >= C.MIN_COINS).sum()), "median_coins_per_origin": float(per["len"].median()) if per.height else None,
                           "non_btc_beta_share_eligible (live rule)": float((e["L"] <= C.CORR_THR).mean()) if e.height else None,
                           "unknown_live (n < 300)": int(r.filter(pl.col("L").is_nan()).height), "S_short (< 60 pairs)": int(r.filter(pl.col("S").is_nan()).height),
                           "Y_short (< 30 pairs)": int(r.filter(pl.col("nY") < C.MIN_STRESS_Y).height),
                           "btc_stress_hours_S_median": float(r["btc_stress_S"].median()) if r.height else None,
                           "btc_stress_hours_Y_median": float(r["btc_stress_Y"].median()) if r.height else None}
    res["osa_counts"] = seg_counts
    res["checks"]["c.osa_origins_ok"] = bool(seg_counts["IS"]["eligible_origins_min_coins"] >= 50 and seg_counts["HO"]["eligible_origins_min_coins"] >= 15)
    del P
    Q = _bn_panel()
    sb = D.stress_from_returns(Q["R"][:, 0])
    res["binance"] = {"haudcorr_bn_btc_bybit_halves": _flag_counts(Q["ts"], sb, C.TRT_HALVES),
                      "haudcorr_bn_btc_binance_is_halves": _flag_counts(Q["ts"], sb, {"IS": C.BN_IS_HALVES}),
                      "proxy_bn_btc_bybit_halves": _flag_counts(Q["ts"], D.proxy_flags(Q["R"][:, 0]), C.TRT_HALVES),
                      "coin_pairs_bybit_halves": _coin_pairs(Q, sb, C.TRT_HALVES, set(Q["symbols"]) - {C.BTC}),
                      "coin_pairs_binance_is_halves": _coin_pairs(Q, sb, {"IS": C.BN_IS_HALVES}, set(Q["symbols"]) - {C.BTC})}
    # Bybit vs Binance stress clocks on the common span
    pos = {int(t): i for i, t in enumerate(Q["ts"])}
    mm = [(i, pos[int(t)]) for i, t in enumerate(lts) if int(t) in pos and int(t) >= C.ms(2021, 4, 1)]
    ia, ib = np.array([x[0] for x in mm]), np.array([x[1] for x in mm])
    A, B = lf[ia], sb[ib]
    res["binance"]["clock_vs_bybit"] = {"hours": len(mm), "bybit": int(A.sum()), "binance": int(B.sum()), "jaccard": float((A & B).sum() / (A | B).sum())}
    C.save("premise_c.json", res)
    return res


# ============================================================================ d
def part_d() -> dict:
    from ai_trader.research.gateaud import corr as G

    res: dict = {"part": "d", "checks": {}}
    Q = _bn_panel()
    st = D.stress_from_returns(Q["R"][:, 0])
    P = {"symbols": Q["symbols"], "ts": Q["ts"], "R": Q["R"], "first": Q["first"]}
    out = {}
    for seg, (lo, hi) in (("IS", C.REP_IS), ("HO", C.REP_HO)):
        cls = G.classify_all(P, lo, hi)
        r = D.osa_rows(Q, st, lo, hi, set(Q["symbols"][1:]), with_target=False).select("origin", pl.col("sym").alias("symbol"), "nY")
        j = cls.join(r, on=["origin", "symbol"], how="left")
        nb = j.filter(~pl.col("btc_beta"))
        nbe = nb.filter(pl.col("nY") >= C.MIN_STRESS_Y)
        per = nbe.group_by("origin").len()
        out[seg] = {"origins": int(cls["origin"].n_unique()), "symbol_origins": cls.height, "non_btc_beta": nb.height, "non_btc_beta_outcome_eligible": nbe.height,
                    "origins_with_non_btc_beta": int(per.height), "median_non_btc_beta_per_origin": float(per["len"].median()) if per.height else None,
                    "symbols_non_btc_beta": int(nbe["symbol"].n_unique()), "unknown_counts_as_btc_beta": int(cls["unknown"].sum())}
    res["rep_counts"] = out
    res["checks"]["d.rep_counts_ok"] = bool(out["IS"]["non_btc_beta_outcome_eligible"] >= 300 and out["HO"]["non_btc_beta_outcome_eligible"] >= 100)
    C.save("premise_d.json", res)
    return res


# ============================================================================ e
def _sim_halves(rng, n_coin: int, hours: int, gamma_sd: float) -> dict:
    """Synthetic coins over two halves: r_btc ~ t(3); coin = beta_i r_btc + gamma_i r_btc 1{stress} + sig_i e (t(4)); beta_i,
    sig_i, gamma_i persistent; stress = top-decile |r_btc| (as H-AUD-CORR's q90)."""
    beta = rng.uniform(0.3, 1.5, n_coin)
    sig = np.exp(rng.normal(np.log(0.01), 0.4, n_coin))
    gam = rng.normal(0.0, gamma_sd, n_coin) if gamma_sd > 0 else np.zeros(n_coin)
    out = {}
    for h in (1, 2):
        rb = 0.004 * rng.standard_t(3, hours)
        stv = np.abs(rb) >= np.quantile(np.abs(rb), 0.9)
        e = rng.standard_t(4, (hours, n_coin)) / math.sqrt(2.0)
        X = rb[:, None] * (beta + gam * stv[:, None]) + sig * e
        s = np.array([np.corrcoef(X[stv, i], rb[stv])[0, 1] for i in range(n_coin)])
        a = np.array([np.corrcoef(X[:, i], rb)[0, 1] for i in range(n_coin)])
        out[h] = {"s": s, "a": a, "lsig": np.log(X.std(0))}
    return out


def part_e() -> dict:
    from ai_trader.research.tftrait.common import halves_trait

    res: dict = {"part": "e", "checks": {}}
    rng = np.random.default_rng(C.SEED + 900)
    # 1. pure Forbes-Rigobon mechanics (no stress-specific beta): u-space partial near 0; Fisher-z linear shown for contrast
    z = _sim_halves(rng, 800, 3000, 0.0)

    def tr(z_, fz):
        b1, b2 = fz(z_[1]["s"]), fz(z_[2]["s"])
        X1 = np.column_stack([fz(z_[1]["a"]), z_[1]["lsig"]])
        X2 = np.column_stack([fz(z_[2]["a"]), z_[2]["lsig"]])
        k = np.isfinite(b1) & np.isfinite(b2) & np.isfinite(X1).all(1) & np.isfinite(X2).all(1)
        return halves_trait(b1[k], X1[k], b2[k], X2[k], C.TRT_TARGET, C.TRT_CONTRA, lb_bar=C.TRT_LB, reps=200, n_perm=200, seed=C.SEED + 901)

    t_u = tr(z, C.u_tr)
    t_f = tr(z, np.arctanh)
    t_raw = tr(z, lambda x: np.asarray(x, float))
    res["fr_null"] = {"u_partial": t_u["rho"], "fisher_z_partial": t_f["rho"], "raw_partial": t_raw["rho"], "n": t_u["n"]}
    res["checks"]["e.u_removes_fr_mechanics"] = bool(abs(t_u["rho"]) < 0.10)
    # 2. persistent stress-specific beta: u-space partial clearly positive
    z2 = _sim_halves(rng, 800, 3000, 0.4)
    t_a = tr(z2, C.u_tr)
    res["alt"] = {"u_partial": t_a["rho"]}
    res["checks"]["e.u_detects_stress_beta"] = bool(t_a["rho"] > 0.3)
    # 3. OSA mean test: positive mean detected, zero mean not, empty handled
    d_pos = 0.05 + 0.05 * rng.standard_normal(60)
    d_0 = 0.05 * rng.standard_normal(60)
    mp, m0, me = C.mean_test(d_pos, reps=500), C.mean_test(d_0 - d_0.mean(), reps=500), C.mean_test(np.array([]))
    res["mean_test"] = {"pos": {k: mp[k] for k in ("mean", "decisive_p", "pass_mean", "contra")}, "zero": {k: m0[k] for k in ("mean", "decisive_p", "pass_mean", "contra")},
                        "empty": me}
    res["checks"]["e.mean_test_behaves"] = bool(mp["pass_mean"] and not m0["pass_mean"] and not m0["contra"] and me["mean"] is None)
    # 4. Spearman invariance under the Forbes-Rigobon adjustment with a common k (OSA's per-origin ranking)
    rho = rng.uniform(0.2, 0.95, 200)
    res["fr_rank_invariant"] = C.spearman(rho, C.fr_adjust(rho, 6.8))
    res["checks"]["e.fr_rank_invariant"] = bool(res["fr_rank_invariant"] > 0.999999)
    # 5. floors: u of negative / tiny / nan; pearson below min_n; misclass on empty; ratio bootstrap of a constant share
    res["floors"] = {"u": C.jsonable(C.u_tr(np.array([-0.3, 0.01, np.nan, 0.5]))), "misclass_empty": C.misclass(np.array([]), np.array([])),
                     "ratio_const": float(np.median(C.ratio_block_boot(np.full(40, 3.0), np.full(40, 10.0), reps=50)))}
    X = np.full((50, 2), np.nan)
    X[:20, 0] = rng.standard_normal(20)
    r, n = D.pearson_cols(X, rng.standard_normal(50), 30)
    res["floors"]["pearson_below_min"] = [None if not np.isfinite(v) else float(v) for v in r]
    res["checks"]["e.floors"] = bool(np.isnan(C.u_tr(np.array([-0.3]))[0]) and np.isnan(C.u_tr(np.array([0.01]))[0]) and res["floors"]["misclass_empty"] is None
                                     and abs(res["floors"]["ratio_const"] - 0.3) < 1e-12 and all(v is None for v in res["floors"]["pearson_below_min"]))
    C.save("premise_e.json", res)
    return res


# ============================================================================ f
def part_f() -> dict:
    from scipy.stats import norm, t as tdist

    from ai_trader.research.tftrait.common import power_trait

    res: dict = {"part": "f", "checks": {}}
    P, syms, _ = _by_panel()
    crypto = set(syms) - {C.BTC}
    st = D.stress_for(P)
    osa = {}
    for seg, (lo, hi) in (("IS", C.OSA_IS), ("HO", C.OSA_HO)):
        r = D.osa_rows(P, st, lo, hi, crypto, with_target=False)
        e = r.filter(pl.col("L").is_not_nan() & pl.col("S").is_not_nan() & (pl.col("nY") >= C.MIN_STRESS_Y) & pl.col("Yp").is_not_nan())
        ds = []
        for (_o,), g in sorted(e.group_by("origin"), key=lambda x: x[0][0]):
            if g.height < C.MIN_COINS:
                continue
            ds.append(C.spearman(g["S"].to_numpy(), g["Yp"].to_numpy()) - C.spearman(g["L"].to_numpy(), g["Yp"].to_numpy()))
        ds = np.array(ds)
        n = len(ds)
        L = C.block_len(n)
        se = C.hac_se_mean(ds, L)
        sd = float(ds.std(ddof=1))
        crit = float(tdist.ppf(0.95, n - 1))
        pw = {f"{dl:.2f}": float(norm.sf(crit - dl / se)) for dl in (0.03, C.DELTA_DECLARED, 0.10)}
        osa[seg] = {"origins": n, "placebo_sd_d": sd, "placebo_se_hac": se, "block": L, "placebo_mean_d (not the target)": float(ds.mean()), "power": pw}
    osa["joint_at_declared"] = osa["IS"]["power"][f"{C.DELTA_DECLARED:.2f}"] * osa["HO"]["power"][f"{C.DELTA_DECLARED:.2f}"]
    ho_pw = osa["HO"]["power"][f"{C.DELTA_DECLARED:.2f}"]
    cap = 0.20 if ho_pw >= 0.5 else 0.10
    osa["cap"] = {"kind": "own-history structural vs alternative (META3 charter v3)", "ho_power_at_declared": ho_pw, "cap": cap,
                  "analyst": 0.50, "prior": min(0.50 / 3, cap), "counter_reading_conditioner_cap": 0.02}
    res["OSA-CORR-STRESS"] = osa
    # TRT: units after the floors (bars + >= 60 stress pairs in both halves); power at measured partials 0.20 / 0.25 / 0.30
    from ai_trader.research.stresscorr.data import trt_units

    lm, _src = D.launch_map(sorted(crypto))
    trt = {}
    for seg in ("IS", "HO"):
        u = trt_units(P, st, C.TRT_HALVES[seg], C.TRT_MIN_BARS[seg], crypto, lm, with_target=False)
        ok = u.filter(pl.col("bars_ok") & (pl.col("nst") >= C.TRT_MIN_STRESS) & (pl.col("nst_2") >= C.TRT_MIN_STRESS))
        n = ok.height
        trt[seg] = {"units": n, "power": {f"{r:.2f}": power_trait(r, n, C.TRT_TARGET, C.TRT_LB, z_lb=1.2816, k=4) for r in (0.20, 0.25, 0.30)}}
    trt["joint_at_0.25"] = trt["IS"]["power"]["0.25"] * trt["HO"]["power"]["0.25"]
    res["TRT-STRESSCORR"] = trt
    del P
    # REP: counts from part d; truth = the parent's shares shrunk by a third; SE with the design effect of full within-origin
    # dependence (n_eff = origins x 1) as a floor and binomial on symbol-origins as a ceiling
    d = C.load("premise_d.json")["rep_counts"]
    rep = {}
    for seg, parent in (("IS", 0.859), ("HO", 0.717)):
        s = parent * 2 / 3
        n, o = d[seg]["non_btc_beta_outcome_eligible"], d[seg]["origins_with_non_btc_beta"]
        out = {}
        for lab, ne in (("binomial", n), ("origins_only", o)):
            se = math.sqrt(s * (1 - s) / max(ne, 1))
            cut = max(C.REP_BAR, C.REP_LB + 1.6449 * se)
            out[lab] = float(norm.sf((cut - s) / se))
        rep[seg] = {"true_share_shrunk": s, "n": n, "origins": o, "power": out}
    rep["joint_origins_only"] = rep["IS"]["power"]["origins_only"] * rep["HO"]["power"]["origins_only"]
    res["REP-CORRST-BN"] = rep
    res["checks"]["f.power_computed"] = bool(np.isfinite(ho_pw) and all(np.isfinite(v) for v in trt["HO"]["power"].values()))
    C.save("premise_f.json", res)
    return res


# ============================================================================ assemble
def assemble() -> dict:
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    checks = {}
    for q in "abcdef":
        checks |= parts[q]["checks"]
    pins = frozen_pins()
    pr = {"all_pass": all(checks.values()), "checks": checks, "pins": pins, "built": datetime.now(UTC).isoformat(timespec="seconds"),
          "osa_cap": parts["f"]["OSA-CORR-STRESS"]["cap"], "trt_units": {s: parts["f"]["TRT-STRESSCORR"][s]["units"] for s in ("IS", "HO")},
          "osa_counts": parts["c"]["osa_counts"], "rep_counts": parts["d"]["rep_counts"]}
    C.save("premise.json", pr)
    return pr


def frozen_pins() -> dict:
    """sha256 of the frozen functions and of the input manifests (file name, size) at the premise."""
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.stresscorr import common as CC
    from ai_trader.research.stresscorr import run as R
    from ai_trader.research.tftrait import common as TC

    fns = {"gateaud.corr.classify_all": G.classify_all, "gateaud.corr.outcomes": G.outcomes, "gateaud.corr.segment_stat": G.segment_stat,
           "gateaud.corr.stress_flags": G.stress_flags, "gateaud.corr._pearson_cols": G._pearson_cols, "tftrait.common.halves_trait": TC.halves_trait,
           "stresscorr.data.osa_rows": D.osa_rows, "stresscorr.data.trt_units": D.trt_units, "stresscorr.data.build_panel": D.build_panel,
           "stresscorr.common.mean_test": CC.mean_test, "stresscorr.common.u_tr": CC.u_tr, "stresscorr.common.trait_rule": CC.trait_rule,
           "stresscorr.common.ratio_block_boot": CC.ratio_block_boot, "stresscorr.common.two_part": CC.two_part,
           "stresscorr.data.stress_for": D.stress_for, "stresscorr.data.valid_bars": D.valid_bars, "stresscorr.data.read_bn1h": D.read_bn1h,
           "stresscorr.run.osa_segment": R.osa_segment, "stresscorr.run._per_origin": R._per_origin, "stresscorr.run.trt_segment": R.trt_segment,
           "stresscorr.run._prep": R._prep, "stresscorr.run.rep_segment": R.rep_segment, "stresscorr.run.osa": R.osa, "stresscorr.run.trt": R.trt,
           "stresscorr.run.rep": R.rep}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["constants"] = C.src_sha(CC)
    for name, folder in (("by1h", C.BY1H), ("bn1h", C.BN1H), ("bn1h_refresh", C.BN1H_REF)):
        man = "\n".join(f"{p.name}\t{p.stat().st_size}" for p in sorted(folder.glob("*.parquet")))
        import hashlib

        out[f"manifest.{name}"] = hashlib.sha256(man.encode()).hexdigest()
    return out


def main(argv: list[str]) -> None:
    todo = argv or ["all"]
    if todo == ["all"]:
        todo = list("abcdef") + ["assemble"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f, "assemble": assemble}
    for q in todo:
        C.log("premise", q)
        r = fn[q]()
        C.log(q, json.dumps(C.jsonable(r.get("checks", r)), default=str)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
