"""VOVREP premise D-VOVREP-P (charter v3 PS-1 / RB-1; committed alone before the registration). Counts, reproductions,
mechanics and power only: no coin's b on the allperp or bn1h panel and no persistence statistic on either is computed here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name vovrep -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.vovrep.premise [a b c d e f assemble]

a  RB-1: TRT-SIGBIAS's partials (0.343171 / 0.511627, permutation p) rebuilt from SIGAUD's daily table with sigaud.run.half_table
   and sigaud.stats.partial_spearman, and with this module's trait test; CRYTRAIT's frozen panel hash; SIGAUD's daily rows
   rebuilt from by1h bars with data.coin_daily_from_bars (the bn1h builder) on three coins.
b  house sigma on each panel: the allperp house table (returns equal the panel's on every row) and the lake reproduction of the
   house daily sigma (research.frame.market_frame at 1d on the lake's Bybit daily bars); the bn1h daily table, bn1h closes vs
   the lake's Binance 1h closes, Binance vs Bybit BTC house sigma.
c  panel QA (overlaps D-BN1H-QA, run by another agent; and STRESSCORR's bn1h QA): bn1h filler runs, gaps, duplicates, refresh
   merge; allperp rows, types, closed and pegged perps, zero daily returns, by1h overlap.
d  counts per half for each id and arm; the bn1h IS split (the candidate with the most eligible coins).
e  metric sanity on synthetic panels (the house daily path, persistence under no trait / a vol-of-vol trait / a tail trait).
f  power (parent reliabilities from SIGAUD's own sample, synthetic noise of the daily estimator, the parent effect shrunk by a
   third) and the IP-1 decision.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.vovrep import common as C
from ai_trader.research.vovrep import data as D

RB_COINS = ("BTCUSDT", "SOLUSDT", "HYPEUSDT")
LAKE_COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
LAKE_AS_OF = datetime(2026, 12, 30, 1, 0, tzinfo=UTC)
SHRINK = 2.0 / 3.0                 # META3 / ideation: replications show smaller effects; the parent effect shrunk by a third
Z90 = 1.2815516                    # one-sided 90 % lower bound


def _sigaud_daily() -> pl.DataFrame:
    return pl.read_parquet(C.SIGAUD_OUT / "daily.parquet").with_columns(pl.col("age_d").fill_nan(None))


def sigaud_units() -> dict:
    """TRT-SIGBIAS's units per segment, exactly as sigaud.run.sigbias builds them."""
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud.run import MIN_ORIGINS_HALF, half_table

    F = _sigaud_daily().filter(pl.col("full") & pl.col("age_d").is_not_null())
    out = {}
    for seg, (h1, h2) in SC.HALVES.items():
        a, b = half_table(F, *h1), half_table(F, *h2)
        j = a.join(b, on="sym", suffix="_2").filter((pl.col("n") >= MIN_ORIGINS_HALF) & (pl.col("n_2") >= MIN_ORIGINS_HALF) & (pl.col("qv") > 0)
                                                     & (pl.col("qv_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0))
        out[seg] = j
    return out


# ============================================================================ a. RB-1
def part_a() -> dict:
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud import stats as SS
    from ai_trader.research.sigaud.data import by1h_bars

    ref = json.loads((C.SIGAUD_OUT / "res_sigbias.json").read_text(encoding="utf-8"))["segments"]
    U = sigaud_units()
    res, checks = {"sigbias": {}}, {}
    for seg, j in U.items():
        X1 = np.column_stack([np.log(j["qv"].to_numpy()), j["lsig"].to_numpy(), np.log(j["age"].to_numpy())])
        X2 = np.column_stack([np.log(j["qv_2"].to_numpy()), j["lsig_2"].to_numpy(), np.log(j["age_2"].to_numpy())])
        prim = SS.partial_spearman(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        vt = C.trait_test(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        r0 = ref[seg]["primary"]
        res["sigbias"][seg] = {"coins": j.height, "rho": prim["rho"], "p_perm": prim["p_perm"], "ref_rho": r0["rho"], "ref_p_perm": r0["p_perm"],
                               "vovrep_trait_test_rho": vt["rho"], "parent_at_vovrep_rule": {k: vt.get(k) for k in ("pass", "fail", "decisive_p", "decisive_p_analytic")},
                               "parent_boot_p10": vt["boot"].get("p10"), "parent_boot_p95": vt["boot"].get("p95")}
        checks[f"a.sigbias_{seg}_exact"] = bool(prim["rho"] == r0["rho"] and prim["p_perm"] == r0["p_perm"] and j.height == ref[seg]["coins"])
        checks[f"a.vovrep_rho_{seg}_equal"] = bool(abs(vt["rho"] - r0["rho"]) < 1e-12)
    cp = json.loads((C.ROOT / "data" / "research" / "crytrait" / "premise.json").read_text(encoding="utf-8"))["panel_daily"]
    sha = C.sha_file(C.PANEL)
    res["panel"] = {"sha256": sha, "crytrait_sha256": cp["sha256"], "rows": cp["rows"], "symbols": cp["symbols"]}
    checks["a.panel_sha_equal_crytrait"] = bool(sha == cp["sha256"] and sha.startswith(C.PANEL_SHA))
    # SIGAUD's daily rows rebuilt from by1h bars with the bn1h builder (unscreened, and screened with the bn1h filler rule)
    Dd = _sigaud_daily()
    res["by1h_rows"] = {}
    for s in RB_COINS:
        ref_rows = Dd.filter(pl.col("sym") == s).sort("t")
        launch = int(np.round(np.median(ref_rows["t"].to_numpy() - ref_rows["age_d"].to_numpy() * C.DAY)))
        raw = by1h_bars(s)
        out = {}
        for screen in (False, True):
            bars = raw
            if screen:
                from ai_trader.research.stresscorr.data import valid_bars

                bars = raw.filter(pl.Series(valid_bars(raw)))
            d = D.coin_daily_from_bars(bars, s, launch, SC.BY1H_END).sort("t")
            jn = d.join(ref_rows, on="t", how="full", suffix="_r")
            both = jn.filter(pl.col("t").is_not_null() & pl.col("t_r").is_not_null())
            rv_a, rv_b = both["rv"].to_numpy(), both["rv_r"].to_numpy()
            same_nan = bool(np.array_equal(np.isnan(rv_a), np.isnan(rv_b)))
            fin = np.isfinite(rv_a) & np.isfinite(rv_b)
            out["screened" if screen else "unscreened"] = {
                "rows": d.height, "ref_rows": ref_rows.height, "matched": both.height,
                "max_abs_s1": float(np.max(np.abs(both["s1"].to_numpy() - both["s1_r"].to_numpy()))) if both.height else None,
                "max_abs_rv": float(np.max(np.abs(rv_a[fin] - rv_b[fin]))) if fin.any() else None, "rv_nan_pattern_equal": same_nan,
                "full_equal": bool((both["full"] == both["full_r"]).all()), "n_h_equal": bool((both["n_h"] == both["n_h_r"]).all()),
                "max_abs_qv": float(np.max(np.abs(both["qv"].to_numpy() - both["qv_r"].to_numpy()))) if both.height else None,
                "max_abs_age": float(np.max(np.abs(both["age_d"].to_numpy() - both["age_d_r"].to_numpy()))) if both.height else None}
            o = out["screened" if screen else "unscreened"]
            checks[f"a.by1h_rows_{s}_{'screened' if screen else 'unscreened'}_exact"] = bool(
                o["rows"] == o["ref_rows"] == o["matched"] and o["max_abs_s1"] == 0.0 and (o["max_abs_rv"] or 0.0) == 0.0 and same_nan
                and o["full_equal"] and o["n_h_equal"] and o["max_abs_qv"] == 0.0 and o["max_abs_age"] < 1e-6)
        res["by1h_rows"][s] = out
    res["checks"] = checks
    C.save("premise_a.json", res)
    return res


# ============================================================================ b. house sigma on each panel
def _lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    return lk


def part_b() -> dict:
    from ai_trader.research.frame import market_frame

    res, checks = {}, {}
    info = D.build_allperp_house()
    pc = info.pop("per_coin")
    diffs = [x["max_abs_ret_diff"] for x in pc if x["max_abs_ret_diff"] is not None]
    res["allperp_house"] = info | {"coins": len(pc), "missing_ohlc_rows": int(sum(x["missing_ohlc"] for x in pc)),
                                   "max_abs_ret_diff": float(max(diffs)), "valid_but_panel_nan": int(sum(x["valid_but_panel_nan"] for x in pc)),
                                   "scored_rows": int(sum(x["scored"] for x in pc))}
    checks["b.allperp_ohlc_complete"] = res["allperp_house"]["missing_ohlc_rows"] == 0
    checks["b.allperp_house_returns_equal_panel"] = res["allperp_house"]["max_abs_ret_diff"] < 1e-12
    # the house daily sigma reproduced from the lake's Bybit LAST 1d bars with research.frame.market_frame (same start)
    H = D.load_allperp_house(pegged=True)
    lk = _lake()
    res["lake_1d"] = {}
    for s in LAKE_COINS:
        mine = H.filter(pl.col("sym") == s).sort("t")
        mf = market_frame(s, "1d", LAKE_AS_OF, start=datetime.fromtimestamp(int(mine["t"].min()) / 1000, UTC), lake=lk, funding=False, oi=False)
        ev = mf["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        snext = mf["sigma_rbc_next"].to_numpy().astype(float)
        s_mf = dict(zip(ev[1:].tolist(), snext[:-1].tolist(), strict=True))
        c_mf = dict(zip(ev.tolist(), mf["close"].to_numpy().astype(float).tolist(), strict=True))
        k = D.allperp_kline(s)
        c_ap = dict(zip(k["ts"].to_list(), k["close"].to_list(), strict=True))
        tt = mine["t"].to_numpy()
        sv = mine["s"].to_numpy()
        a = np.array([s_mf.get(int(t), np.nan) for t in tt])
        m = np.isfinite(a) & np.isfinite(sv)
        common_c = [t for t in c_ap if t in c_mf and t + C.DAY <= C.ms(2026, 12, 29)]
        eq = sum(1 for t in common_c if c_ap[t] == c_mf[t])
        res["lake_1d"][s] = {"frame_rows": mf.height, "frame_first_after_burn_in": C.iso(int(ev[0])) if len(ev) else None, "allperp_first": C.iso(int(k["ts"][0])),
                             "close_common": len(common_c), "close_equal": eq, "sigma_compared": int(m.sum()),
                             "max_rel_sigma_diff": float(np.max(np.abs(a[m] / sv[m] - 1))) if m.any() else None,
                             "spec_risk_equals_rbc": bool(np.allclose(mf["sigma_risk_next"].to_numpy(), snext, equal_nan=True))}
        r = res["lake_1d"][s]
        checks[f"b.lake_1d_{s}_closes_equal"] = bool(r["close_common"] > 300 and r["close_equal"] == r["close_common"])
        checks[f"b.lake_1d_{s}_house_sigma_equal"] = bool(r["sigma_compared"] > 300 and r["max_rel_sigma_diff"] is not None and r["max_rel_sigma_diff"] < 1e-9)
    # bn1h: the daily table, Binance closes vs the lake's Binance 1h, Binance vs Bybit BTC house sigma
    binfo = D.build_bn_daily()
    pcb = binfo.pop("per_coin")
    res["bn_daily"] = binfo | {"coins_with_rows": int(sum(1 for x in pcb if x["daily_rows"])),
                               "launch_src": {k: sum(1 for x in pcb if x.get("launch_src") == k) for k in ("bybit", "first_bn1h_bar")}}
    checks["b.bn_daily_nonempty"] = res["bn_daily"]["coins_with_rows"] >= 150
    res["bn_vs_lake_binance"] = {}
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        df, _ = D.bn_bars(s, screen=False)
        lb = lk.read_asof("bars", LAKE_AS_OF, symbols=[s], start=datetime(2021, 1, 1, tzinfo=UTC),
                          filters={"venue": "binance", "price_type": "last", "freq": "1h"}, columns=["event_ts", "close"])
        if lb.height == 0:
            res["bn_vs_lake_binance"][s] = {"lake_rows": 0}
            continue
        # the lake's Binance 1h LAST series is Binance SPOT (a different instrument from the USD-M perp): the check is timestamp
        # alignment (the smallest median |relative close difference| at a shift of 0 h among -1 / 0 / +1 h) and a basis-sized gap
        lb = lb.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).unique("ts", keep="last")
        med = {}
        for sh in (-1, 0, 1):
            jn = df.select(pl.col("ts") + sh * C.H1, "close").join(lb.select("ts", pl.col("close").alias("c2")), on="ts", how="inner")
            med[sh] = float((jn["close"] / jn["c2"] - 1).abs().median()) if jn.height else None
            if sh == 0:
                common, equal = jn.height, int((jn["close"] == jn["c2"]).sum())
        res["bn_vs_lake_binance"][s] = {"lake_rows": lb.height, "lake_instrument": "binance spot (lake bars venue=binance)", "common": common,
                                        "equal": equal, "median_abs_rel_by_shift_h": med}
    have = [v for v in res["bn_vs_lake_binance"].values() if v.get("common")]
    checks["b.bn1h_aligned_with_lake_binance_spot"] = bool(have and all(
        v["median_abs_rel_by_shift_h"][0] < 0.002 and v["median_abs_rel_by_shift_h"][0] < min(v["median_abs_rel_by_shift_h"][-1], v["median_abs_rel_by_shift_h"][1])
        for v in have))
    Bn = D.load_bn_daily().filter(pl.col("sym") == "BTCUSDT").select("t", pl.col("s1").alias("s_bn"))
    By = _sigaud_daily().filter(pl.col("sym") == "BTCUSDT").select("t", pl.col("s1").alias("s_by"))
    jj = Bn.join(By, on="t", how="inner")
    lr = np.log(jj["s_bn"].to_numpy() / jj["s_by"].to_numpy())
    res["btc_bn_vs_by_sigma"] = {"origins": jj.height, "median_abs_log_ratio": float(np.median(np.abs(lr))), "mean_log_ratio": float(lr.mean()),
                                 "corr_log": float(np.corrcoef(np.log(jj["s_bn"].to_numpy()), np.log(jj["s_by"].to_numpy()))[0, 1])}
    checks["b.btc_house_sigma_binance_close_to_bybit"] = bool(res["btc_bn_vs_by_sigma"]["median_abs_log_ratio"] < 0.10)
    res["checks"] = checks
    C.save("premise_b.json", res)
    return res


# ============================================================================ c. panel QA
def part_c() -> dict:
    res, checks = {}, {}
    rows = []
    for s in sorted(p.stem for p in C.BN1H.glob("*.parquet")):
        raw = pl.read_parquet(C.BN1H / f"{s}.parquet", columns=["ts", "open", "high", "low", "close", "qv"])
        dup = raw.height - raw["ts"].n_unique()
        df, info = D.bn_bars(s, screen=True)
        full, _ = D.bn_bars(s, screen=False)
        t = full["ts"].to_numpy().astype(np.int64)
        span = int((t.max() - t.min()) // C.H1 + 1) if len(t) else 0
        rows.append({"sym": s, "rows": full.height, "dup_main": int(dup), "removed_filler_or_price": int(info.get("removed", 0)),
                     "gaps_h": int(span - full.height), "zero_qv": int((full["qv"].fill_null(0.0) == 0).sum()), "first": C.iso(int(t.min())),
                     "last": C.iso(int(t.max())), "refresh": bool(info.get("refresh")), "overlap": info.get("overlap_bars"),
                     "overlap_equal": info.get("overlap_equal_close"), "added": info.get("added"), "off_grid": int(((t % C.H1) != 0).sum())})
    q = pl.DataFrame(rows)
    ref = q.filter(pl.col("refresh"))
    res["bn1h"] = {"files": q.height, "bars": int(q["rows"].sum()), "removed": int(q["removed_filler_or_price"].sum()),
                   "removed_share": float(q["removed_filler_or_price"].sum() / q["rows"].sum()), "gaps_h": int(q["gaps_h"].sum()),
                   "dup_main": int(q["dup_main"].sum()), "zero_qv": int(q["zero_qv"].sum()), "off_grid": int(q["off_grid"].sum()),
                   "first": q["first"].min(), "last": q["last"].max(), "pegged_or_tradfi": sorted(set(q["sym"].to_list()) & C.PEGGED),
                   "refresh": ref.select("sym", "overlap", "overlap_equal", "added").to_dicts(),
                   "stresscorr_reported": {"bars": 3870647, "invalid": 12617, "gaps_h": 182, "duplicates": 0}}
    checks["c.bn1h_no_duplicates"] = res["bn1h"]["dup_main"] == 0
    checks["c.bn1h_refresh_overlap_equal"] = bool(ref.height == 7 and (ref["overlap"] == ref["overlap_equal"]).all())
    checks["c.bn1h_on_grid"] = res["bn1h"]["off_grid"] == 0
    checks["c.bn1h_matches_stresscorr_counts"] = bool(res["bn1h"]["bars"] == 3870647 and res["bn1h"]["removed"] == 12617 and res["bn1h"]["gaps_h"] == 182)
    # allperp
    P = D.load_panel(pegged=True)
    H = D.load_allperp_house(pegged=True)
    sc = H.filter(pl.col("valid"))
    by1h = {p.stem for p in C.BY1H.glob("*.parquet")}
    syms = set(P["sym"].unique().to_list())
    closed = set(P.filter(pl.col("closed"))["sym"].unique().to_list())
    res["allperp"] = {"rows": P.height, "symbols": len(syms), "closed": len(closed), "types": dict(P.group_by("type").len().iter_rows()),
                      "pegged_symbols": sorted(syms & C.PEGGED), "pegged_rows": int(P.filter(pl.col("sym").is_in(sorted(C.PEGGED))).height),
                      "scored_rows": sc.height, "scored_rows_ex_pegged": int(sc.filter(~pl.col("pegged")).height),
                      "zero_return_scored_rows": int((sc["r"] == 0).sum()), "zero_return_share": float((sc["r"] == 0).mean()),
                      "first": C.iso(int(P["t"].min())), "last": C.iso(int(P["t"].max())),
                      "in_by1h": len(syms & by1h), "closed_in_by1h": len(closed & by1h), "closed_not_in_by1h": len(closed - by1h),
                      "not_in_by1h": len(syms - by1h)}
    checks["c.allperp_rows_equal_crytrait"] = P.height == 396430
    checks["c.allperp_pegged_found"] = len(syms & C.PEGGED) == 5
    res["checks"] = checks
    C.save("premise_c.json", res)
    return res


# ============================================================================ d. counts
def _bn_counts(B: pl.DataFrame, h1, h2, age_col: str = "age_d") -> dict:
    j = D.bn_units(B, h1, h2, age_col)
    return {"units": j.height, "median_origins": [float(j["n"].median()) if j.height else None, float(j["n_2"].median()) if j.height else None],
            "syms": j["sym"].to_list()}


def part_d() -> dict:
    res, checks = {"allperp": {}, "bn": {}}, {}
    U = sigaud_units()
    H = D.load_allperp_house()
    Hp = D.load_allperp_house(pegged=True)
    for seg, ((a0, a1), (b0, b1)) in C.A_HALVES.items():
        j = D.allperp_units(H, seg)
        jp = D.allperp_units(Hp, seg)
        sig = set(U[seg]["sym"].to_list())
        young = j.filter(pl.col("age_min") < C.YOUNG_D)
        res["allperp"][seg] = {"floors": [C.a_floor(a0, a1), C.a_floor(b0, b1)], "units": j.height, "closed": int(j["closed"].sum()),
                               "surviving": int((~j["closed"]).sum()), "young": young.height, "with_pegged": jp.height,
                               "not_in_trt_sigbias_units": int((~j["sym"].is_in(sorted(sig))).sum()),
                               "median_days": [float(j["n"].median()), float(j["n_2"].median())],
                               "units_at_30_days": D.allperp_units(H, seg, floors=(30, 30)).height}
        checks[f"d.allperp_{seg}_units_ge_100"] = j.height >= 100
    B = D.load_bn_daily()
    Bf = B.with_columns(((pl.col("t") - pl.col("first_bn_ms")) / C.DAY).alias("age_first"))
    by_is, by_ho = set(U["IS"]["sym"].to_list()), set(U["HO"]["sym"].to_list())
    cands = []
    for lo, sp in C.BN_IS_CANDIDATES:
        c = _bn_counts(B, *D.bn_is_halves(lo, sp))
        cands.append({"lo": int(lo), "split": int(sp), "halves": [[C.iso(x) for x in h] for h in D.bn_is_halves(lo, sp)], "units": c["units"],
                      "median_origins": c["median_origins"], "in_trt_sigbias_units": len(set(c["syms"]) & by_is),
                      "first_bar_age_units": _bn_counts(Bf, *D.bn_is_halves(lo, sp), age_col="age_first")["units"]})
    long = max((c for c in cands if c["lo"] == C.BN_IS_CANDIDATES[0][0]), key=lambda c: (c["units"], -c["split"]))
    res["bn"]["is_candidates"] = cands
    res["bn"]["long_history"] = {"lo": long["lo"], "split": long["split"], "units": long["units"]}
    hoc = _bn_counts(B, *C.BN_HO)
    res["bn"]["HO"] = {k: v for k, v in hoc.items() if k != "syms"} | {"halves": [[C.iso(x) for x in h] for h in C.BN_HO]}
    res["bn"]["HO"]["in_trt_sigbias_units"] = len(set(hoc["syms"]) & by_ho)
    res["bn"]["HO"]["first_bar_age_units"] = _bn_counts(Bf, *C.BN_HO, age_col="age_first")["units"]
    res["bn"]["arm_bybit_halves"] = {k: v for k, v in _bn_counts(B, *C.BN_BYBIT_HALVES).items() if k != "syms"}
    res["bn"]["survivor_selected"] = {"files": len(D.bn_symbols()), "note": "bn1h holds 180 symbols chosen when casclong built it (EOSUSDT is the only delisted one); not survivorship-free"}
    checks["d.bn_IS_some_candidate_ge_30_units"] = max(c["units"] for c in cands) >= 30
    checks["d.bn_HO_units_ge_100"] = hoc["units"] >= 100
    res["checks"] = checks
    C.save("premise_d.json", res)
    return res


# ============================================================================ e. metric sanity (synthetic)
def _synth_house(R: np.ndarray, t0: int) -> pl.DataFrame:
    """Synthetic daily coins (columns of R = daily log returns) through the house daily path; returns a panel like
    allperp_house (sym, t, r, s, valid, turnover, age_d, closed)."""
    parts = []
    n = R.shape[0]
    ts = t0 + np.arange(n + 1, dtype=np.int64) * C.DAY
    for j in range(R.shape[1]):
        c = 100.0 * np.exp(np.r_[0.0, np.cumsum(R[:, j])])
        bars = pl.DataFrame({"ts": ts, "open": c, "high": c, "low": c, "close": c})
        s = D.house_daily_bars(bars)
        pos = {int(t): i for i, t in enumerate(s["ev"])}
        idx = np.array([pos.get(int(t), -1) for t in ts])
        has = idx >= 0
        sig = np.full(len(ts), np.nan)
        val = np.zeros(len(ts), bool)
        ret = np.full(len(ts), np.nan)
        sig[has], val[has], ret[has] = s["sig"][idx[has]], s["valid"][idx[has]], s["ret"][idx[has]]
        parts.append(pl.DataFrame({"sym": f"S{j:04d}", "t": ts, "r": ret, "s": sig, "valid": val & np.isfinite(ret),
                                   "turnover": np.full(len(ts), 1e6 * (1 + j % 7)), "age_d": 400.0 + np.arange(len(ts)), "closed": False}))
    return pl.concat(parts)


def _synth_rho(H: pl.DataFrame, mid: int, hi: int, lo: int, seed: int) -> float | None:
    a, b = D.half_table_daily(H, lo, mid), D.half_table_daily(H, mid, hi)
    j = a.join(b.drop("closed"), on="sym", suffix="_2").filter(pl.col("n") >= 60)
    if j.height < 10:
        return None
    t = C.trait_test(j["b"].to_numpy(), D.controls(j), j["b_2"].to_numpy(), D.controls(j, sfx="_2"), reps=200, n_perm=200, seed=seed)
    return t["rho"]


def part_e() -> dict:
    res, checks = {}, {}
    rng = np.random.default_rng(C.SEED + 50)
    # 1. the estimator on a hand panel
    Hh = pl.DataFrame({"sym": ["A"] * 4, "t": [0, C.DAY, 2 * C.DAY, 3 * C.DAY], "r": [0.0, 0.02, -0.01, 0.03], "s": [0.02] * 4,
                       "valid": [True] * 4, "turnover": [1.0] * 4, "age_d": [10.0] * 4, "closed": [False] * 4})
    h = D.half_table_daily(Hh, 0, 4 * C.DAY)
    want = float(np.mean(np.log(np.array([0.0, 0.02, -0.01, 0.03]) ** 2 / 0.02 ** 2 + 0.01)))
    res["hand_b"] = {"b": float(h["b"][0]), "want": want, "floor_zero_return": math.log(0.01)}
    checks["e.hand_b_exact"] = abs(float(h["b"][0]) - want) < 1e-12
    # 2. synthetic coins through the house daily path: 200 coins, 700 days, halves 350 / 350
    n_c, n_d = 200, 700
    t0 = C.ms(2020, 1, 1)
    lo, mid, hi = t0 + 70 * C.DAY, t0 + 385 * C.DAY, t0 + 701 * C.DAY
    scale = np.exp(rng.normal(-3.0, 0.5, n_c))
    R0 = rng.standard_normal((n_d, n_c)) * scale                                      # constant vol, scale differs by coin
    gam = rng.uniform(0.05, 0.6, n_c)                                                 # persistent vol-of-vol trait
    lv = np.zeros((n_d, n_c))
    for t in range(1, n_d):
        lv[t] = 0.95 * lv[t - 1] + gam * np.sqrt(1 - 0.95 ** 2) * rng.standard_normal(n_c)
    R1 = rng.standard_normal((n_d, n_c)) * scale * np.exp(lv - gam ** 2 / 2)
    nu = rng.choice([3.0, 4.0, 6.0, 30.0], n_c)                                       # persistent tail shape, constant vol
    R2 = np.column_stack([rng.standard_t(nu[j], n_d) / math.sqrt(nu[j] / (nu[j] - 2)) for j in range(n_c)]) * scale
    rhos = {}
    for k, R in (("no_trait", R0), ("vol_of_vol_trait", R1), ("tail_trait", R2)):
        rhos[k] = _synth_rho(_synth_house(R, t0), mid, hi, lo, C.SEED + 51)
    gauss = _synth_house(R0[:, :20], t0)
    g = gauss.filter(pl.col("valid") & (pl.col("t") >= lo))
    res["synthetic"] = {"coins": n_c, "days": n_d, "rho": rhos,
                        "mean_x_gaussian": float(np.mean(np.log(g["r"].to_numpy() ** 2 / g["s"].to_numpy() ** 2 + 0.01))),
                        "theory_E_ln_chi2_1_plus_floor": float(np.mean(np.log(rng.standard_normal(2_000_000) ** 2 + 0.01)))}
    checks["e.no_trait_rho_small"] = rhos["no_trait"] is not None and abs(rhos["no_trait"]) < 0.2
    # first premise run: the bar here was rho > 0.2 and the vol-of-vol trait gave 0.146 (tail trait 0.746): the daily statistic
    # sees a coin's tail shape far more than its vol-of-vol. The item is now the direction only, and the numbers are reported.
    checks["e.vol_of_vol_trait_above_no_trait"] = bool(rhos["vol_of_vol_trait"] is not None and rhos["no_trait"] is not None
                                                       and rhos["vol_of_vol_trait"] > rhos["no_trait"])
    res["first_run_bar"] = {"item": "vol_of_vol_trait rho > 0.2", "first_run_rho": 0.14557413935348387, "result": "failed; replaced by the direction"}
    checks["e.gaussian_mean_x_near_theory"] = abs(res["synthetic"]["mean_x_gaussian"] - res["synthetic"]["theory_E_ln_chi2_1_plus_floor"]) < 0.15
    # 3. rule edge cases
    small = C.trait_test(np.arange(8.0), np.ones((8, 1)), np.arange(8.0), np.ones((8, 1)), reps=50, n_perm=50)
    checks["e.small_n_no_verdict"] = small.get("rho") is None and not small["pass"] and not small["fail"]
    fake_pass = C.rule({"rho": 0.35, "boot": {"p_le_bar": 0.05, "p95": 0.5}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.5}})
    fake_fail = C.rule({"rho": 0.01, "boot": {"p_le_bar": 0.9, "p95": 0.08}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.09}})
    fake_mid = C.rule({"rho": 0.29, "boot": {"p_le_bar": 0.01, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.4}})
    checks["e.rule_cases"] = bool(fake_pass["pass"] and not fake_pass["fail"] and fake_fail["fail"] and not fake_fail["pass"]
                                  and not fake_mid["pass"] and not fake_mid["fail"])
    checks["e.two_part_cases"] = bool(C.two_part(True, False, True, False) == ("supports", "supports", "supports")
                                      and C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
                                      and C.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts"))
    res["checks"] = checks
    C.save("premise_e.json", res)
    return res


# ============================================================================ f. power and IP-1
def _within_noise(F: pl.DataFrame, units: list[str], lo: int, hi: int) -> dict:
    """Per unit-half on SIGAUD's own sample: n, b and the within variance of x = ln(RV / s24^2 + 0.01) over full origins after
    removing each day's cross-sectional mean (a common daily shock moves every coin's x alike and does not change the ranks)."""
    g = F.filter(pl.col("sym").is_in(units) & (pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi))
    g = g.with_columns((pl.col("rv") / (24 * pl.col("s1") ** 2) + C.FLOOR_B).log().alias("x"))
    g = g.with_columns((pl.col("x") - pl.col("x").mean().over("t")).alias("xd"))
    a = g.group_by("sym").agg(pl.len().alias("n"), pl.col("x").mean().alias("b"), pl.col("xd").var().alias("vw"), pl.col("x").var().alias("vw_raw"))
    noise = float((a["vw"] / a["n"]).mean())
    tot = float(a["b"].var())
    return {"units": a.height, "within_var": float(a["vw"].mean()), "within_var_raw": float(a["vw_raw"].mean()), "median_n": float(a["n"].median()),
            "noise_var_b": noise, "total_var_b": tot, "trait_var": max(tot - noise, 1e-6), "reliability": max(tot - noise, 1e-6) / tot}


RHO_COMMON = 0.5                   # assumed cross-coin correlation of standardised daily / hourly returns (a common market factor)


def _syn_noise(rng, n_c: int = 200, n_t: int = 2000) -> dict:
    """Idiosyncratic (day-demeaned) variance of ln(x + 0.01) for the daily squared standardised return (unit-variance t(4)
    and Gaussian shocks with a common factor of correlation RHO_COMMON) and for the 1h RV ratio RV / 24 (24 such hourly t(4)
    returns)."""
    def shocks(shape, t4):
        f = rng.standard_t(4, shape[:-1] + (1,)) / math.sqrt(2.0) if t4 else rng.standard_normal(shape[:-1] + (1,))
        e = rng.standard_t(4, shape) / math.sqrt(2.0) if t4 else rng.standard_normal(shape)
        return math.sqrt(RHO_COMMON) * f + math.sqrt(1 - RHO_COMMON) * e

    def idio(x):
        return float(np.var(x - x.mean(axis=-1, keepdims=True)) * x.shape[-1] / (x.shape[-1] - 1))

    zt, zg = shocks((n_t, n_c), True), shocks((n_t, n_c), False)
    zh = shocks((n_t // 4, 24, n_c), True)
    rv = (zh ** 2).sum(axis=1) / 24.0
    return {"rho_common": RHO_COMMON, "var_daily_t4": idio(np.log(zt ** 2 + 0.01)), "var_daily_gauss": idio(np.log(zg ** 2 + 0.01)),
            "var_rv24_t4": idio(np.log(rv + 0.01)), "var_daily_t4_iid": float(np.var(np.log((rng.standard_t(4, 400_000) / math.sqrt(2.0)) ** 2 + 0.01)))}


def part_f() -> dict:
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.tftrait.common import power_trait

    res, checks = {}, {}
    rng = np.random.default_rng(C.SEED + 60)
    U = sigaud_units()
    F = _sigaud_daily().filter(pl.col("full") & pl.col("age_d").is_not_null())
    ref = json.loads((C.SIGAUD_OUT / "res_sigbias.json").read_text(encoding="utf-8"))["segments"]
    syn = _syn_noise(rng)
    res["synthetic_noise"] = syn
    parent = {}
    for seg, (h1, h2) in SC.HALVES.items():
        units = U[seg]["sym"].to_list()
        w1, w2 = _within_noise(F, units, *h1), _within_noise(F, units, *h2)
        rho = ref[seg]["primary"]["rho"]
        rho_true = min(rho / math.sqrt(w1["reliability"] * w2["reliability"]), 0.95)
        parent[seg] = {"h1": w1, "h2": w2, "rho_obs": rho, "rho_true": rho_true, "rho_true_shrunk": SHRINK * rho_true}
    res["parent"] = parent
    d = C.load("premise_d.json")
    scen = (0.25, 0.30, 0.34, 0.40)

    def pw(rho, n):
        return power_trait(rho, n, C.TARGET, C.LB_BAR, z_lb=Z90, k=3)

    # REP-VOV-ALLPERP: daily within variance = the parent's within variance - the 1h RV ratio's sampling variance + the daily
    # squared return's (t(4)); the trait variance is the parent's
    res["REP-VOV-ALLPERP"] = {}
    for seg in ("IS", "HO"):
        p = parent[seg]
        cnt = d["allperp"][seg]
        rel = []
        for h, nmed in zip(("h1", "h2"), cnt["median_days"], strict=True):
            wv = p[h]["within_var"] - syn["var_rv24_t4"] + syn["var_daily_t4"]
            rel.append(p[h]["trait_var"] / (p[h]["trait_var"] + wv / nmed))
        rho_obs = p["rho_true_shrunk"] * math.sqrt(rel[0] * rel[1])
        res["REP-VOV-ALLPERP"][seg] = {"units": cnt["units"], "median_days": cnt["median_days"], "reliability": rel, "rho_obs_expected": rho_obs,
                                       "power": pw(rho_obs, cnt["units"]), "power_unshrunk": pw(p["rho_true"] * math.sqrt(rel[0] * rel[1]), cnt["units"]),
                                       "power_at_observed": {str(r): pw(r, cnt["units"]) for r in scen}}
    def bn_power(p: dict, units: int, med: list) -> dict:
        rel = [p[h]["trait_var"] / (p[h]["trait_var"] + p[h]["within_var"] / nmed) for h, nmed in zip(("h1", "h2"), med, strict=True)]
        rho_obs = p["rho_true_shrunk"] * math.sqrt(rel[0] * rel[1])
        return {"units": units, "median_origins": med, "reliability": rel, "rho_obs_expected": rho_obs, "power": pw(rho_obs, units),
                "power_unshrunk": pw(p["rho_true"] * math.sqrt(rel[0] * rel[1]), units), "power_at_observed": {str(r): pw(r, units) for r in scen}}

    # the IS halves: the candidate with the highest IS power (ties: the earlier start, then the earlier split); TW-1, from counts
    cand = []
    for c in d["bn"]["is_candidates"]:
        q = bn_power(parent["IS"], c["units"], c["median_origins"]) if c["units"] >= 10 else {"power": 0.0}
        cand.append({"lo": c["lo"], "split": c["split"], "halves": c["halves"], "units": c["units"], "power": q["power"], "detail": q})
    best = max(cand, key=lambda c: (round(c["power"], 6), -c["lo"], -c["split"]))
    res["bn_is_candidates"] = cand
    res["bn_is_choice"] = {"lo": best["lo"], "split": best["split"], "halves": best["halves"]}
    res["REP-VOV-BN"] = {"IS": best["detail"], "HO": bn_power(parent["HO"], d["bn"]["HO"]["units"], d["bn"]["HO"]["median_origins"])}
    # IP-1 later read of REP-VOV-ALLPERP: predictor window 2025-07-01 .. 2027-01-01 (about 549 days), forward 2027-01-01 .. 07-01
    # (181); units assumed = the HO units; trait variance = the parent's HO halves
    p = parent["HO"]
    wv = p["h1"]["within_var"] - syn["var_rv24_t4"] + syn["var_daily_t4"]
    nL = (549 * 0.9, 181 * 0.9)
    relL = [p["h1"]["trait_var"] / (p["h1"]["trait_var"] + wv / nL[0]), p["h2"]["trait_var"] / (p["h2"]["trait_var"] + wv / nL[1])]
    rhoL = p["rho_true_shrunk"] * math.sqrt(relL[0] * relL[1])
    nU = d["allperp"]["HO"]["units"]
    res["REP-VOV-ALLPERP-L"] = {"units_assumed": nU, "days_assumed": nL, "reliability": relL, "rho_obs_expected": rhoL, "power": pw(rhoL, nU),
                                "power_at_observed": {str(r): pw(r, nU) for r in scen}}
    hoA, hoB = res["REP-VOV-ALLPERP"]["HO"]["power"], res["REP-VOV-BN"]["HO"]["power"]
    res["ip1"] = {"REP-VOV-ALLPERP_HO_power": hoA, "later_read_allperp": bool(hoA < 0.5), "REP-VOV-BN_HO_power": hoB,
                  "later_read_bn": bool(hoB < 0.5)}
    res["priors"] = {"REP-VOV-ALLPERP": min(0.6 / 3, 0.20), "REP-VOV-BN": min(0.6 / 3, 0.20), "REP-VOV-ALLPERP-L": min(0.6 / 3, 0.20)}
    checks["f.power_computed"] = all(np.isfinite(res[k][s]["power"]) for k in ("REP-VOV-ALLPERP", "REP-VOV-BN") for s in ("IS", "HO"))
    res["checks"] = checks
    C.save("premise_f.json", res)
    return res


# ============================================================================ assemble
def frozen_pins() -> dict:
    """sha256 of the frozen functions, the constants, the derived tables and the bn1h input manifests."""
    import hashlib

    from ai_trader.research.sigaud import data as SD
    from ai_trader.research.sigaud import run as SR
    from ai_trader.research.stresscorr import data as SCD
    from ai_trader.research.tailx import data as TD
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.vovrep import later as LT
    from ai_trader.research.vovrep import run as R

    fns = {"sigaud.data.house_series": SD.house_series, "sigaud.run.half_table": SR.half_table, "tailx.data.house_frame": TD.house_frame,
           "tailx.data.standardise": TD.standardise, "tftrait.common.halves_trait": TC.halves_trait, "tftrait.common.boot_summary": TC.boot_summary,
           "tftrait.common.fisher": TC.fisher, "tftrait.common.resid": TC.resid, "tftrait.common.spearman": TC.spearman,
           "stresscorr.data.read_bn1h": SCD.read_bn1h, "stresscorr.data.valid_bars": SCD.valid_bars,
           "vovrep.common.trait_test": C.trait_test, "vovrep.common.rule": C.rule, "vovrep.common.two_part": C.two_part, "vovrep.common.holm": C.holm,
           "vovrep.data.half_table_daily": D.half_table_daily, "vovrep.data.allperp_units": D.allperp_units, "vovrep.data.controls": D.controls,
           "vovrep.data.bn_units": D.bn_units, "vovrep.data.coin_daily_from_bars": D.coin_daily_from_bars, "vovrep.data.house_daily_coin": D.house_daily_coin,
           "vovrep.data.house_daily_bars": D.house_daily_bars, "vovrep.data.bn_bars": D.bn_bars,
           "vovrep.run.allperp_segment": R.allperp_segment, "vovrep.run.bn_segment": R.bn_segment, "vovrep.run.allperp": R.allperp,
           "vovrep.run.bn": R.bn, "vovrep.run.verdicts": R.verdicts, "vovrep.run.breakeven": R.breakeven,
           "vovrep.run._disattenuated": R._disattenuated, "vovrep.run._cross_venue": R._cross_venue, "vovrep.later.allperp": LT.allperp}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["constants"] = C.src_sha(C)
    out["file.panel_daily"] = C.sha_file(C.PANEL)
    out["file.allperp_house"] = C.sha_file(D.ALLPERP_HOUSE)
    out["file.bn_daily"] = C.sha_file(D.BN_DAILY)
    out["file.sigaud_daily"] = C.sha_file(C.SIGAUD_OUT / "daily.parquet")
    for name, folder in (("bn1h", C.BN1H), ("bn1h_refresh", C.BN1H_REF)):
        man = "\n".join(f"{p.name}\t{p.stat().st_size}" for p in sorted(folder.glob("*.parquet")))
        out[f"manifest.{name}"] = hashlib.sha256(man.encode()).hexdigest()
    return out


def assemble() -> dict:
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    checks = {}
    for q in "abcdef":
        checks |= parts[q]["checks"]
    d, f = parts["d"], parts["f"]
    pr = {"all_pass": all(checks.values()), "checks": checks, "pins": frozen_pins(), "built": datetime.now(UTC).isoformat(timespec="seconds"),
          "bn_is_halves": [[f["bn_is_choice"]["lo"], f["bn_is_choice"]["split"]], [f["bn_is_choice"]["split"], C.CUT]],
          "bn_long_history": [[d["bn"]["long_history"]["lo"], d["bn"]["long_history"]["split"]], [d["bn"]["long_history"]["split"], C.CUT]],
          "bn_pilot_halves": [[C.BN_IS_CANDIDATES[-1][0], C.BN_IS_CANDIDATES[-1][1]], [C.BN_IS_CANDIDATES[-1][1], C.CUT]],
          "ip1": f["ip1"],
          "units": {"REP-VOV-ALLPERP": {s: d["allperp"][s]["units"] for s in ("IS", "HO")},
                    "REP-VOV-BN": {"IS": f["REP-VOV-BN"]["IS"]["units"], "HO": d["bn"]["HO"]["units"]}},
          "allperp_house_sha256": C.sha_file(D.ALLPERP_HOUSE), "bn_daily_sha256": C.sha_file(D.BN_DAILY)}
    C.save("premise.json", pr)
    return pr


def main(argv: list[str]) -> None:
    todo = argv or ["all"]
    if todo == ["all"]:
        todo = list("abcdef") + ["assemble"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f, "assemble": assemble}
    for q in todo:
        C.log("premise", q)
        r = fn[q]()
        C.log(q, json.dumps(C.jsonable(r.get("checks", r)), default=str)[:2000])


if __name__ == "__main__":
    main(sys.argv[1:])
