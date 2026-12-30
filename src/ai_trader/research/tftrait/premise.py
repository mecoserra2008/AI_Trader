"""TFTRAIT premise D-TFTRAIT-P (charter v3 PS-1 / RB-1, before registration): reproductions, panel QA, counts, metric sanity
and power. No statistic on any TFTRAIT target (no TradFi log score, no TradFi trait correlation, no TradFi sweep share).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tftrait -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tftrait.premise [a b c d e f g h | all]

Parts (each writes premise_<part>.json; 'summary' merges them into premise.json with all_pass):
  a  RB-1 H-TAILX-1: tailx.model.walk_nb on TAILX's stored P1 table rebuilds +0.0571 / HLN t 3.82 (IS) and +0.0770 / 4.51
     (HO) exactly; TAILX's 180-day own counts rebuilt from z_P1.npz with this module's window code; D-TAILX-W60 (computed
     here, overlapping IDEATION-13's exact check of the same name): the 60-day own window with TAILX's 30-day target and with
     a 7-day target on the same P1 origins (parent sample, disclosed as seen).
  b  RB-1 TRT-SIGBIAS: sigaud.data.coin_daily rebuilds SIGAUD's stored daily rows for 3 BY1H coins; this module's pipeline
     (tfrisk house_sigma_series + daily_rows) gives the same s1 / full / rv on them; TRT-SIGBIAS's partial rho (0.343 IS /
     0.512 HO) and permutation p rebuilt from SIGAUD's daily table with sigaud.run.half_table and sigaud.stats.
  c  Comparator: tfrisk.dchecks.house_sigma_series equals the house path (tailx.data.house_frame = research.frame) on 3
     TradFi symbols, at every bar and at 3 symbol-days each; the klines equal the lake's LAST 1h bars where both exist.
  d  RB-1 TRT-SWEEP-SHARE: rho 0.8747 and partial 0.8064 (62 crypto symbols) rebuilt from SWEEP's frame; TradFi stock / ETF
     fill counts per part and the eligible symbol count (>= 30 fills per part); the fallback split if < 20.
  e  D-TF-1H-QA (computed here; overlaps IDEATION-13's exact check of the same name): symbol-hours, gaps by session, filler
     bars and runs, zero-turnover bars, duplicates, symbol types, listing dates, the screen's removed share, dead symbols,
     the lake's TradFi 1h coverage (the later read's universe).
  f  Counts: REP-TAILX-TF scored origins / symbol-origins (IS and HO), the Part A / B split halving the scored symbol-origins;
     REP-VOV-TF eligible symbols per candidate split (the split maximising it is taken) and in the IS; TRT-TFGAP eligible
     symbols on that split; arms' counts.
  g  Metric sanity on synthetic extremes (PS-1 d).
  h  Power (PS-1 e) from pilots: the trait ids from the eligible counts (Fisher SE); REP-TAILX-TF from the P1 60-day / 7-day
     pilot's origin sd scaled to the TradFi symbol counts; IP-1 decisions.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.tftrait import common as C
from ai_trader.research.tftrait import data as D
from ai_trader.research.tftrait import model as M


def _close(a, b, tol: float = 1e-9) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb):
        return False
    return bool(np.all(np.abs(a[fa] - b[fb]) <= tol * np.maximum(1.0, np.abs(b[fb]))))


# ============================================================================ a: TAILX
def _p1_counts(tab: pl.DataFrame, zd: dict, own_d: int, tgt_d: int) -> pl.DataFrame:
    """Own / target valid and |z| > 4 counts on TAILX's P1 origin rows from z_P1.npz (z NaN = invalid)."""
    out = []
    for (sym,), g in tab.group_by("sym", maintain_order=True):
        ev, z = zd[sym]
        v = np.isfinite(z)
        az = np.abs(np.nan_to_num(z))
        cv = np.r_[0, np.cumsum(v.astype(np.int64))]
        c4 = np.r_[0, np.cumsum((v & (az > C.K)).astype(np.int64))]
        t = g["t"].to_numpy()
        a = np.searchsorted(ev, t - own_d * C.DAY, "left")
        b = np.searchsorted(ev, t, "left")
        c = np.searchsorted(ev, t + tgt_d * C.DAY, "left")
        out.append(g.with_columns(pl.Series("n_own_x", cv[b] - cv[a]), pl.Series("O_x", c4[b] - c4[a]), pl.Series("n_tgt_x", cv[c] - cv[b]),
                                  pl.Series("N_x", c4[c] - c4[b])))
    return pl.concat(out)


def part_a() -> dict:
    from ai_trader.research.tailx import common as TC
    from ai_trader.research.tailx.model import load_panel, load_zd, walk_nb

    stored = C.read_json_tailx("model.json")["primary"]["seg"]
    tab, zev, zz = load_panel("P1")
    r180 = walk_nb(tab, zev, zz, TC.LAKE_END)
    seg = r180["seg"]
    rep = {s: {k: (seg[s][k], stored[s][k]) for k in ("mean_d", "t_hln", "p_gt", "n_origins", "coin_origins")} for s in seg}
    exact = all(_close([seg[s][k]], [stored[s][k]]) for s in seg for k in ("mean_d", "t_hln", "p_gt", "n_origins"))
    zd = load_zd()
    t180 = _p1_counts(tab, zd, 180, 30)
    counts_ok = bool((t180["O_x"] == t180["O"]).all() and (t180["n_own_x"] == t180["n_own"]).all() and (t180["N_x"] == t180["N"]).all()
                     and (t180["n_tgt_x"] == t180["n_tgt"]).all())
    # D-TAILX-W60: 60-day own window, TAILX's 30-day target, same origins
    t60 = _p1_counts(tab, zd, 60, 30).with_columns(pl.col("O_x").alias("O60"), pl.col("n_own_x").alias("n_own60"))
    r60 = walk_nb(t60.drop("n_own_x", "O_x", "n_tgt_x", "N_x"), zev, zz, TC.LAKE_END, own="O60", nown="n_own60")
    t67 = _p1_counts(tab, zd, 60, 7).with_columns(pl.col("O_x").alias("O60"), pl.col("n_own_x").alias("n_own60"), pl.col("N_x").alias("N7"),
                                                  pl.col("n_tgt_x").alias("n_tgt"))
    t67 = t67.filter(pl.col("n_tgt") >= 140)    # 7-day target: P1's tgt_min 600 / 720 scaled to 168 hours
    r67 = walk_nb(t67.drop("n_own_x", "O_x", "n_tgt_x", "N_x"), zev, zz, TC.LAKE_END, own="O60", nown="n_own60", tgt="N7")

    def g(r):
        return {s: {k: r["seg"][s].get(k) for k in ("mean_d", "sd_d", "t_hln", "p_gt", "n_origins", "coin_origins", "obs", "exp_base")} for s in r["seg"]}

    w = {"own180_tgt30": g(r180), "own60_tgt30": g(r60), "own60_tgt7": g(r67)}
    gain180 = w["own180_tgt30"]["llm_in_sample"]["mean_d"]
    ratio60 = w["own60_tgt30"]["llm_in_sample"]["mean_d"] / gain180
    ratio67 = w["own60_tgt7"]["llm_in_sample"]["mean_d"] / gain180
    # the 7-day pilot's per-origin series for the power statement (origin sd with 23 coins)
    d67 = np.asarray(r67["d_series"]["d"], float)
    t67s = np.asarray(r67["d_series"]["t"], np.int64)
    is_m = (t67s >= TC.IS0) & (t67s <= TC.IS1)
    res = {"reproduction": rep, "walk_nb_exact": exact, "own_counts_exact": counts_ok, "W60": w,
           "w60_gain_ratio_tgt30": ratio60, "w60_gain_ratio_tgt7_vs_180_30": ratio67,
           "w60_rule": "if the 60-day gain (TAILX's 30-day target) is under half the 180-day gain, the power statement is revised before registration",
           "w60_half_rule_met": bool(ratio60 >= 0.5),
           "pilot_tgt7": {"mean_d_IS": float(d67[is_m].mean()), "sd_origin_IS": float(d67[is_m].std(ddof=1)), "coins": 23,
                          "coin_origins_per_origin_IS": float(w["own60_tgt7"]["llm_in_sample"]["coin_origins"] / max(w["own60_tgt7"]["llm_in_sample"]["n_origins"], 1))},
           "overlap_note": "D-TAILX-W60 is also an IDEATION-13 exact check run by another agent; computed here inside D-TFTRAIT-P and not registered",
           "checks": {"tailx_walk_nb_exact": exact, "tailx_own_counts_exact": counts_ok}}
    C.save("premise_a.json", res)
    return res


# ============================================================================ b: SIGAUD
def part_b() -> dict:
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud import data as SD
    from ai_trader.research.sigaud import run as SR
    from ai_trader.research.sigaud import stats as SS

    Dd = SD.daily()
    syms = sorted(Dd.filter(pl.col("full") & pl.col("age_d").is_not_null())["sym"].unique().to_list())
    pick = [syms[0], syms[len(syms) // 2], syms[-1]]
    rb = {}
    ok_all = True
    for s in pick:
        st = Dd.filter(pl.col("sym") == s).sort("t")
        r0 = st.row(0, named=True)
        launch = int(round(r0["t"] - r0["age_d"] * C.DAY)) if r0["age_d"] is not None else None
        df, _ = SD.coin_daily(s, launch)
        df = df.sort("t")
        j = st.join(df, on="t", suffix="_r")
        e1 = j.height == st.height == df.height and _close(j["s1"], j["s1_r"]) and _close(j["rv"], j["rv_r"]) and (j["full"] == j["full_r"]).all() \
            and _close(j["qv"], j["qv_r"])
        # this module's pipeline on the same BY1H bars
        raw = SD.by1h_bars(s).rename({"ts": "t", "open": "o", "high": "h", "low": "l", "close": "c", "qv": "turnover"}).with_columns(pl.lit(0.0).alias("v"))
        sr = D.series(raw)
        mine = D.daily_rows(s, sr, raw, launch, np.zeros(len(sr["ev"]), np.int8), np.ones(4))
        jm = st.join(mine, on="t", suffix="_m")
        e2 = jm.height == mine.height and _close(jm["s1"], jm["s1_m"]) and (jm["full"] == jm["full_m"]).all() and _close(jm["rv"], jm["rv_m"])
        rb[s] = {"stored_rows": st.height, "rebuilt_rows": df.height, "sigaud_exact": bool(e1), "tftrait_rows_compared": jm.height,
                 "tftrait_pipeline_exact": bool(e2)}
        ok_all = ok_all and bool(e1) and bool(e2)
    # TRT-SIGBIAS's primary statistic from the stored daily table
    stored = C.read_json(SC.OUT / "res_sigbias.json")["segments"]
    F = Dd.filter(pl.col("full") & pl.col("age_d").is_not_null())
    rep = {}
    for seg, (h1, h2) in SC.HALVES.items():
        a, b = SR.half_table(F, *h1), SR.half_table(F, *h2)
        j = a.join(b, on="sym", suffix="_2").filter((pl.col("n") >= SR.MIN_ORIGINS_HALF) & (pl.col("n_2") >= SR.MIN_ORIGINS_HALF)
                                                     & (pl.col("qv") > 0) & (pl.col("qv_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0))
        X1 = np.column_stack([np.log(j["qv"].to_numpy()), j["lsig"].to_numpy(), np.log(j["age"].to_numpy())])
        X2 = np.column_stack([np.log(j["qv_2"].to_numpy()), j["lsig_2"].to_numpy(), np.log(j["age_2"].to_numpy())])
        p = SS.partial_spearman(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        # this module's estimator on the same inputs (partial_halves + perm_p)
        mine = C.partial_halves(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        rep[seg] = {"coins": j.height, "rho": p["rho"], "stored_rho": stored[seg]["primary"]["rho"], "p_perm": p["p_perm"],
                    "stored_p_perm": stored[seg]["primary"]["p_perm"], "tftrait_partial_halves": mine,
                    "exact": bool(_close([p["rho"]], [stored[seg]["primary"]["rho"]]) and _close([p["p_perm"]], [stored[seg]["primary"]["p_perm"]])
                                  and j.height == stored[seg]["coins"] and _close([mine], [p["rho"]]))}
    res = {"coins_rebuilt": rb, "sigbias": rep,
           "checks": {"sigaud_daily_rebuilt": ok_all, "sigbias_statistic_exact": all(v["exact"] for v in rep.values())}}
    C.save("premise_b.json", res)
    return res


# ============================================================================ c: house sigma comparator, klines vs lake
def part_c() -> dict:
    from datetime import datetime, timezone

    from ai_trader.research.tailx.data import house_frame, standardise
    from ai_trader.storage.lake import Lake

    out, ok = {}, True
    for s in ("AAPLUSDT", "TSLAUSDT", "QQQUSDT"):
        d0 = D.raw(s)
        mine = D.series(d0)
        bars = d0.select(pl.from_epoch("t", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                         pl.from_epoch(pl.col("t") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                         pl.col("o").alias("open"), pl.col("h").alias("high"), pl.col("l").alias("low"), pl.col("c").alias("close"))
        hs = standardise(house_frame(bars))
        common_ev, ia, ib = np.intersect1d(mine["ev"], hs["ev"], return_indices=True)
        sa, sb = mine["sig"][ia], hs["sig"][ib]
        ex = _close(sa, sb, 1e-9)
        # 3 symbol-days: the house sigma of the 14:00 UTC bar on three dates spread over the series
        days = []
        for q in (0.25, 0.5, 0.75):
            t = int(common_ev[int(q * (len(common_ev) - 1))]) // C.DAY * C.DAY + 14 * C.H1
            k = np.searchsorted(common_ev, t)
            if k < len(common_ev) and common_ev[k] == t:
                days.append({"bar": C.iso(t), "tfrisk": float(sa[k]), "house_frame": float(sb[k])})
        out[s] = {"bars_compared": int(len(common_ev)), "rows_tfrisk": int(len(mine["ev"])), "rows_house": int(len(hs["ev"])), "exact": bool(ex and len(common_ev) == len(mine["ev"])),
                  "symbol_days": days}
        ok = ok and out[s]["exact"] and len(days) == 3
    # klines vs lake LAST 1h
    U = D.universe()["symbol"].to_list()
    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    L = lk.read_asof("bars", datetime(2026, 12, 30, tzinfo=timezone.utc), symbols=U, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                     columns=["symbol", "event_ts", "open", "high", "low", "close", "volume"])
    L = L.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t"))
    cov = L.group_by("symbol").agg(pl.len().alias("n"), pl.col("t").min().alias("t0"), pl.col("t").max().alias("t1")).sort("symbol")
    cmp_rows = []
    n_eq = n_all = n_fill_lake = 0
    for s in cov["symbol"].to_list():
        e = D.raw(s)
        j = e.join(L.filter(pl.col("symbol") == s).select("t", "open", "high", "low", "close", "volume"), on="t")
        if j.height == 0:
            continue
        rel = (pl.col("c") - pl.col("close")).abs() / pl.col("close")
        eq = j.filter((rel <= 1e-6) & ((pl.col("o") - pl.col("open")).abs() / pl.col("open") <= 1e-6)
                      & ((pl.col("h") - pl.col("high")).abs() / pl.col("high") <= 1e-6) & ((pl.col("l") - pl.col("low")).abs() / pl.col("low") <= 1e-6)).height
        fl = C.filler_flags(j["o"], j["h"], j["l"], j["c"], j["v"])
        fl_lake = int(((j["volume"].to_numpy() == 0) & fl).sum())
        n_eq += eq
        n_all += j.height
        n_fill_lake += fl_lake
        cmp_rows.append({"sym": s, "overlap": j.height, "equal_ohlc": eq, "filler_in_both": fl_lake, "filler_klines": int(fl.sum())})
    later_universe = cov["symbol"].to_list()            # every TradFi stock / ETF perp the lake carries at 1h (frozen here)
    mature_first = cov.filter(pl.col("t0") <= C.LATER_FIRST - (C.OWN_D + 30) * C.DAY)["symbol"].to_list()
    res = {"house_sigma": out, "klines_vs_lake": {"symbols": len(cmp_rows), "overlap_bars": n_all, "equal_ohlc_share": n_eq / max(n_all, 1),
                                                  "filler_bars_also_in_lake": n_fill_lake, "per_symbol": cmp_rows},
           "lake_tradfi_1h": {"symbols": cov.height, "first_bar_min": C.iso(int(cov["t0"].min())) if cov.height else None,
                              "symbols_with_first_bar_by_2026-10-06": len(mature_first), "eligible_at_first_later_origin": mature_first, "later_universe": later_universe,
                              "coverage": [{"sym": a, "n": int(b), "t0": C.iso(c), "t1": C.iso(d)} for a, b, c, d in cov.iter_rows()]},
           "checks": {"house_sigma_equals_house_frame": ok, "klines_equal_lake_ge_99pct": bool(n_eq / max(n_all, 1) >= 0.99)}}
    C.save("premise_c.json", res)
    return res


# ============================================================================ d: SWEEP
def part_d() -> dict:
    from ai_trader.research.sweep import common as WC
    from ai_trader.research.sweep import data as WD

    F = WD.base_frame()
    cr = WD.crypto(F)
    fl = cr.filter(pl.col("filled"))
    per = fl.group_by("symbol", "part").agg(pl.len().alias("n"), pl.col("sw").sum().alias("s"))
    wide = per.pivot(on="part", index="symbol", values=["n", "s"]).fill_null(0)
    units = sorted(wide.filter((pl.col("n_A") >= WC.MIN_FILLS) & (pl.col("n_B") >= WC.MIN_FILLS))["symbol"].to_list())
    W = wide.filter(pl.col("symbol").is_in(units)).sort("symbol")
    shA, shB = (W["s_A"] / W["n_A"]).to_numpy(), (W["s_B"] / W["n_B"]).to_numpy()
    ca = (cr.filter((pl.col("part") == "A") & pl.col("cost").is_finite() & pl.col("symbol").is_in(units))
          .group_by("symbol").agg(pl.col("cost").mean().alias("c"), pl.col("tier").mode().sort().first().alias("tier")).sort("symbol"))
    rho, par = WC.spearman(shA, shB), WC.partial_spearman(shA, shB, ca["c"].to_numpy(), ca["tier"].to_numpy())
    st = C.read_json(WC.OUT / "res_trt.json")["primary"]
    exact = _close([rho, par, len(units)], [st["rho"], st["partial"], st["n"]])
    # TradFi counts (no share computed)
    T = D.peg_frame()
    tf = T.filter(pl.col("filled"))
    pt = tf.group_by("symbol", "part").agg(pl.len().alias("n")).pivot(on="part", index="symbol", values="n").fill_null(0)
    elig = sorted(pt.filter((pl.col("A") >= C.MIN_FILLS) & (pl.col("B") >= C.MIN_FILLS))["symbol"].to_list())
    days = tf.group_by("day").agg(pl.len().alias("n")).sort("day")
    cs = np.cumsum(days["n"].to_numpy())
    half_day = days["day"].to_list()[int(np.searchsorted(cs, cs[-1] / 2))]
    fb = None
    if len(elig) < C.MIN_UNITS_SWEEP:
        tf2 = tf.with_columns(pl.when(pl.col("day") < half_day).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part2"))
        p2 = tf2.group_by("symbol", "part2").agg(pl.len().alias("n")).pivot(on="part2", index="symbol", values="n").fill_null(0)
        fb = {"split_day": str(half_day), "eligible": int(p2.filter((pl.col("A") >= C.MIN_FILLS) & (pl.col("B") >= C.MIN_FILLS)).height)}
    cash = tf.group_by("part").agg(pl.len().alias("fills"), pl.col("cash").mean().alias("cash_share"))
    res = {"crypto_reproduction": {"rho": rho, "partial": par, "n": len(units), "stored": {k: st[k] for k in ("rho", "partial", "n")}, "exact": exact},
           "tradfi": {"rows": T.height, "filled": tf.height, "symbols_filled": int(tf["symbol"].n_unique()),
                      "fills_by_part": {r["part"]: {"fills": r["fills"], "cash_share": r["cash_share"]} for r in cash.iter_rows(named=True)},
                      "eligible_symbols": elig, "n_eligible": len(elig), "by_type": tf.filter(pl.col("symbol").is_in(elig)).group_by("stype").agg(pl.col("symbol").n_unique()).to_dicts(),
                      "fallback_split": fb, "split_used": "2026-12-03 (H-AS1)" if fb is None else fb["split_day"],
                      "days": {"first": str(days["day"].min()), "last": str(days["day"].max()), "n": days.height}},
           "checks": {"trt_sweep_share_exact": exact, "tradfi_units_ge_20": bool(len(elig) >= C.MIN_UNITS_SWEEP or (fb and fb["eligible"] >= C.MIN_UNITS_SWEEP))}}
    C.save("premise_d.json", res)
    return res


# ============================================================================ e: D-TF-1H-QA
def part_e() -> dict:
    from ai_trader.research.janrep.common import session_of

    U = D.universe()
    allfiles = sorted(p.stem for p in C.KL.glob("*.parquet"))
    info = pl.read_csv(C.INFO, columns=["symbol", "symbolType"], infer_schema_length=10000)
    types = {r[0]: r[1] for r in info.iter_rows()}
    per = []
    miss_by_sess = {s: 0 for s in D.SESS}
    hours_by_sess = {s: 0 for s in D.SESS}
    run_lengths = []
    for sym in U["symbol"].to_list():
        d = D.raw(sym)
        t = d["t"].to_numpy()
        span = np.arange(t[0], t[-1] + C.H1, C.H1, dtype=np.int64)
        missing = np.setdiff1d(span, t)
        sm = session_of(missing) if len(missing) else np.array([], dtype=object)
        for s in D.SESS:
            miss_by_sess[s] += int((sm == s).sum())
        fl = C.filler_flags(d["o"], d["h"], d["l"], d["c"], d["v"])
        rem = C.run_removal(t, fl)
        # run lengths
        i = 0
        while i < len(t):
            if fl[i]:
                j = i
                while j + 1 < len(t) and fl[j + 1] and t[j + 1] - t[j] == C.H1:
                    j += 1
                run_lengths.append(j - i + 1)
                i = j + 1
            else:
                i += 1
        ss = session_of(t[::7])            # session mix (every 7th bar, for the shares only)
        for s in D.SESS:
            hours_by_sess[s] += int((ss == s).sum()) * 7
        nontrade_last = t[np.where(~fl)[0][-1]] if (~fl).any() else None
        per.append({"sym": sym, "type": types.get(sym), "bars": d.height, "t0": int(t[0]), "t1": int(t[-1]), "span_h": len(span), "missing_h": len(missing),
                    "dup": d.height - len(np.unique(t)), "filler": int(fl.sum()), "removed": int(rem.sum()), "turnover0": int((d["turnover"] == 0).sum()),
                    "after_end": int((t >= C.DATA_END).sum()), "last_traded": int(nontrade_last) if nontrade_last is not None else None})
    P = pl.DataFrame(per).with_columns((pl.col("removed") / pl.col("bars")).alias("removed_share"), (pl.col("filler") / pl.col("bars")).alias("filler_share"))
    rl = np.asarray(run_lengths)
    starts = {m: int((P["t0"] < C.ms(2026, m, 1)).sum()) for m in range(5, 13)}
    dead_all = P.filter(pl.col("removed_share") > C.DEAD_SHARE)["sym"].to_list()
    stale = P.filter(pl.col("last_traded") < C.DATA_END - 7 * C.DAY)["sym"].to_list()
    res = {"files": len(allfiles), "excluded_files": sorted(set(allfiles) - set(U["symbol"].to_list())), "spy_present": "SPYUSDT" in allfiles,
           "universe": U.height, "types": U.group_by("symbolType").len().to_dicts(), "commodity_or_forex": 0,
           "bars": int(P["bars"].sum()), "symbol_hours_span": int(P["span_h"].sum()), "missing_hours": int(P["missing_h"].sum()),
           "missing_by_session": miss_by_sess, "session_mix_hours_approx": hours_by_sess,
           "duplicates": int(P["dup"].sum()), "bars_after_data_end": int(P["after_end"].sum()),
           "filler_bars": int(P["filler"].sum()), "filler_share": float(P["filler"].sum() / P["bars"].sum()),
           "filler_runs": {"n": int(len(rl)), "ge3": int((rl >= 3).sum()), "bars_in_ge3": int(rl[rl >= 3].sum()) if len(rl) else 0,
                           "max": int(rl.max()) if len(rl) else 0, "quantiles_len": np.percentile(rl, [50, 90, 99]).tolist() if len(rl) else None},
           "removed_bars": int(P["removed"].sum()), "removed_share_quantiles": P["removed_share"].quantile(0.5), "removed_share_p90": P["removed_share"].quantile(0.9),
           "dead_whole_sample_gt20pct": dead_all, "n_dead_whole_sample": len(dead_all), "zero_turnover_bars": int(P["turnover0"].sum()),
           "stale_last_trade_gt7d": stale,
           "listing_counts_first_bar_before_month": {f"2026-{m:02d}-01": v for m, v in starts.items()},
           "overlap_note": "D-TF-1H-QA is also an IDEATION-13 exact check run by another agent; computed here inside D-TFTRAIT-P and not registered",
           "checks": {"no_duplicates": int(P["dup"].sum()) == 0, "no_bars_after_end": int(P["after_end"].sum()) == 0, "spy_excluded": "SPYUSDT" not in U["symbol"].to_list()}}
    P.write_parquet(C.guard(C.OUT / "qa_symbols.parquet"))
    C.save("premise_e.json", res)
    return res


# ============================================================================ f: counts
def _dead_parts(days: pl.DataFrame, lo: int, hi: int) -> set[str]:
    g = days.filter((pl.col("day") >= lo) & (pl.col("day") < hi)).group_by("sym").agg(pl.col("hours").sum(), pl.col("removed").sum())
    return set(g.filter(pl.col("removed") / pl.col("hours") > C.DEAD_SHARE)["sym"].to_list())


def tailx_scored(tab: pl.DataFrame) -> pl.DataFrame:
    """Rows of origins that would be scored (>= MIN_TRAIN training rows with t' + 7 d <= t), after the dead screen
    (removed_own / own-window hours > DEAD_SHARE drops the row)."""
    tab = tab.filter(pl.col("removed_own") <= C.DEAD_SHARE * C.OWN_D * 24)
    t = tab["t"].to_numpy()
    ok = []
    for r0 in np.unique(t):
        if int(((t + C.TGT_D * C.DAY) <= r0).sum()) >= C.MIN_TRAIN:
            ok.append(r0)
    return tab.filter(pl.col("t").is_in(ok))


def vov_units(Dd: pl.DataFrame, B: pl.DataFrame, days: pl.DataFrame, h1: tuple[int, int], h2: tuple[int, int]) -> pl.DataFrame:
    """REP-VOV-TF eligible symbols for halves h1 / h2: >= 30 full origins each half, positive turnover and age, L_cash
    defined (>= MIN_CASH_BARS cash bars) in each half, not dead in either half. Returns the joined half tables."""
    from ai_trader.research.tftrait.run import cash_table, vov_half

    a, b = vov_half(Dd, *h1), vov_half(Dd, *h2)
    la, lb = cash_table(B, *h1), cash_table(B, *h2)
    j = (a.join(b, on="sym", suffix="_2").join(la, on="sym").join(lb, on="sym", suffix="_2")
         .filter((pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("n_2") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0) & (pl.col("qv_2") > 0)
                 & (pl.col("age") > 0) & (pl.col("age_2") > 0) & (pl.col("n_cash") >= C.MIN_CASH_BARS) & (pl.col("n_cash_2") >= C.MIN_CASH_BARS)))
    dead = _dead_parts(days, *h1) | _dead_parts(days, *h2)
    return j.filter(~pl.col("sym").is_in(sorted(dead)))


def gap_units(B: pl.DataFrame, days: pl.DataFrame, h1: tuple[int, int], h2: tuple[int, int]) -> pl.DataFrame:
    from ai_trader.research.tftrait.run import gap_half

    a, b = gap_half(B, *h1), gap_half(B, *h2)
    j = a.join(b, on="sym", suffix="_2").filter((pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_open_2") >= C.MIN_OPENS)
                                                 & (pl.col("n_cash") >= C.MIN_CASH_BARS) & (pl.col("n_cash_2") >= C.MIN_CASH_BARS))
    dead = _dead_parts(days, *h1) | _dead_parts(days, *h2)
    return j.filter(~pl.col("sym").is_in(sorted(dead)))


def part_f() -> dict:
    res = {"tailx": {}}
    for v in ("screen", "kept", "4h"):
        tab = pl.read_parquet(C.OUT / f"tab_{v}.parquet")
        sc = tailx_scored(tab) if v != "kept" else tailx_scored(tab.with_columns(pl.lit(0).alias("removed_own")))
        per = sc.group_by("t").len().sort("t")
        info = {"rows_all": tab.height, "rows_scored": sc.height, "origins_scored": per.height, "symbols_scored": int(sc["sym"].n_unique()),
                "IS_rows": int((sc["t"] < C.CUT).sum()), "first_scored": C.iso(int(per["t"].min())) if per.height else None,
                "last_scored": C.iso(int(per["t"].max())) if per.height else None,
                "per_origin": [{"t": C.iso(a), "rows": int(b)} for a, b in per.iter_rows()]}
        res["tailx"][v] = info
    sc = tailx_scored(pl.read_parquet(C.OUT / "tab_screen.parquet"))
    per = sc.group_by("t").len().sort("t")
    cs = np.cumsum(per["len"].to_numpy())
    k = int(np.searchsorted(cs, cs[-1] / 2))         # (i) Part B starts where the cumulative scored rows pass half
    split_rows = int(per["t"][k + 1]) if cs[k] <= cs[-1] / 2 and k + 1 < per.height else int(per["t"][k])
    split_orig = int(per["t"][per.height // 2])     # (ii) Part A = the first floor(n / 2) scored origins

    def desc(split):
        a_m = sc["t"] < split
        return {"split": C.iso(split), "split_ms": split, "A_rows": int(a_m.sum()), "B_rows": int((~a_m).sum()),
                "A_origins": int(per.filter(pl.col("t") < split).height), "B_origins": int(per.filter(pl.col("t") >= split).height),
                "A_symbols": int(sc.filter(a_m)["sym"].n_unique()), "B_symbols": int(sc.filter(~a_m)["sym"].n_unique())}

    res["tailx_split_candidates"] = {"halve_rows": desc(split_rows), "halve_origins": desc(split_orig),
                                     "rule": "part h takes the candidate with the higher joint pilot power (counts and the P1 pilot only)"}
    res["tailx_split"] = desc(split_rows)
    res["tailx_types"] = sc.group_by("stype").agg(pl.len().alias("rows"), pl.col("sym").n_unique().alias("symbols")).to_dicts()
    # VOV / TFGAP
    Dd = pl.read_parquet(C.OUT / "daily_screen.parquet")
    B = pl.read_parquet(C.OUT / "bars_screen.parquet")
    days = pl.read_parquet(C.OUT / "days_screen.parquet")
    cand = {}
    for sp in C.SPLITS:
        cand[C.iso(sp)] = {"vov": vov_units(Dd, B, days, (C.HO_LO, sp), (sp, C.HO_HI)).height, "gap": gap_units(B, days, (C.HO_LO, sp), (sp, C.HO_HI)).height}
    best = max(C.SPLITS, key=lambda sp: (cand[C.iso(sp)]["vov"], -sp))
    is_mid = C.ms(2026, 5, 16)
    res["vov_gap_split"] = {"candidates": cand, "rule": "the split maximising REP-VOV-TF's eligible symbols (ties: earliest); TRT-TFGAP uses the same halves",
                            "split": C.iso(best), "split_ms": best,
                            "IS_halves_eligible": {"vov": vov_units(Dd, B, days, (C.ms(2026, 4, 1), is_mid), (is_mid, C.CUT)).height,
                                                   "gap": gap_units(B, days, (C.ms(2026, 4, 1), is_mid), (is_mid, C.CUT)).height},
                            "vov_n": cand[C.iso(best)]["vov"], "gap_n": cand[C.iso(best)]["gap"]}
    vu = vov_units(Dd, B, days, (C.HO_LO, best), (best, C.HO_HI))
    gu = gap_units(B, days, (C.HO_LO, best), (best, C.HO_HI))
    info = pl.read_csv(C.INFO, columns=["symbol", "symbolType"], infer_schema_length=10000).rename({"symbol": "sym"})
    res["vov_gap_types"] = {"vov": vu.join(info, on="sym").group_by("symbolType").len().to_dicts(), "gap": gu.join(info, on="sym").group_by("symbolType").len().to_dicts()}
    res["vov_symbols"] = sorted(vu["sym"].to_list())
    res["gap_symbols"] = sorted(gu["sym"].to_list())
    res["checks"] = {"tailx_has_two_parts": res["tailx_split"]["A_origins"] >= 3 and res["tailx_split"]["B_origins"] >= 3,
                     "vov_units_ge_20": res["vov_gap_split"]["vov_n"] >= 20, "gap_units_ge_20": res["vov_gap_split"]["gap_n"] >= 20}
    C.save("premise_f.json", res)
    return res


# ============================================================================ g: metric sanity
def part_g() -> dict:
    from ai_trader.research.tailx.model import fit_nb, nb_score

    out = {}
    y = np.zeros(50)
    off = np.log(np.full(50, 168 * 1e-4))
    fb = fit_nb(y, off, None)
    ls, _ = nb_score(fb, y, off, None)
    out["nb_all_zero_counts_finite"] = bool(np.isfinite(ls).all())
    x = np.log((0 + 1.0) / (np.full(50, 1440) * 1e-4 + 1.0))
    ff = fit_nb(y, off, x[:, None])
    out["nb_constant_x_finite"] = bool(np.isfinite(nb_score(ff, y, off, x[:, None])[0]).all())
    rng = np.random.default_rng(1)
    b1, b2 = rng.normal(size=40), rng.normal(size=40)
    X = np.column_stack([np.ones(40), rng.normal(size=40)])   # a constant control column (collinear with the intercept)
    out["partial_collinear_control_finite"] = bool(np.isfinite(C.partial_halves(b1, X, b2, X)))
    out["partial_too_few_nan"] = bool(not np.isfinite(C.partial_halves(b1[:5], X[:5], b2[:5], X[:5])))
    flat = pl.DataFrame({"t": np.arange(200, dtype=np.int64) * C.H1 + C.ms(2026, 1, 1), "o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0})
    s = D.series(flat)
    out["flat_series_no_valid_z"] = bool(len(s["valid"]) == 0 or not s["valid"].any())
    t = np.arange(10, dtype=np.int64) * C.H1
    fl = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1], bool)
    out["run_removal_synthetic"] = C.run_removal(t, fl).tolist() == [False, False, False, True, True, True, False, True, True, True]
    res = {"sanity": out, "checks": {k: bool(v) for k, v in out.items()}}
    C.save("premise_g.json", res)
    return res


# ============================================================================ h: power
def part_h() -> dict:
    a, f, d = C.load("premise_a.json"), C.load("premise_f.json"), C.load("premise_d.json")
    pil = a["pilot_tgt7"]
    per = {r["t"]: r["rows"] for r in f["tailx"]["screen"]["per_origin"]}
    pw_all = {}
    for cand, cd in f["tailx_split_candidates"].items():
        if not isinstance(cd, dict):
            continue
        split = cd["split"]
        nA = [v for k, v in per.items() if k < split]
        nB = [v for k, v in per.items() if k >= split]
        pw = {}
        for eff_name, eff in (("p1_60d_7d_gain", pil["mean_d_IS"]), ("half_of_it", pil["mean_d_IS"] / 2)):
            out = {}
            for nm, ns in (("A", nA), ("B", nB)):
                # origin-mean sd scaled from 23 coins to the part's mean symbols per origin (independence across symbols
                # assumed: optimistic for TradFi's common shocks, disclosed); DM on origin means, t(n - 1), lag 0
                nbar = float(np.mean(ns)) if ns else 0.0
                sd = pil["sd_origin_IS"] * np.sqrt(pil["coin_origins_per_origin_IS"] / max(nbar, 1.0))
                out[nm] = {"origins": len(ns), "mean_symbols": nbar, "sd_origin": float(sd), "power": M.joint_power(eff, float(sd), len(ns))}
            out["joint"] = float(out["A"]["power"] * out["B"]["power"])
            pw[eff_name] = out
        pw_all[cand] = pw
    best = max(pw_all, key=lambda c: pw_all[c]["p1_60d_7d_gain"]["joint"])
    pw = pw_all[best]
    # the pooled clean_holdout test (the registered decisive test; parts carry a sign condition only)
    ns = list(per.values())
    nbar = float(np.mean(ns))
    sd = pil["sd_origin_IS"] * np.sqrt(pil["coin_origins_per_origin_IS"] / nbar)
    pooled = {eff_name: {"origins": len(ns), "mean_symbols": nbar, "sd_origin": float(sd), "power": M.joint_power(eff, float(sd), len(ns))}
              for eff_name, eff in (("p1_60d_7d_gain", pil["mean_d_IS"]), ("twice_it", 2 * pil["mean_d_IS"]), ("half_of_it", pil["mean_d_IS"] / 2))}
    # the later read: one part, 26 origins, the lake subset (30 symbols; about 20 mature on average, assumed)
    sdl = pil["sd_origin_IS"] * np.sqrt(pil["coin_origins_per_origin_IS"] / 20.0)
    later = {eff_name: M.joint_power(eff, float(sdl), 26) for eff_name, eff in (("p1_60d_7d_gain", pil["mean_d_IS"]), ("twice_it", 2 * pil["mean_d_IS"]))}
    vn, gn = f["vov_gap_split"]["vov_n"], f["vov_gap_split"]["gap_n"]
    sn = d["tradfi"]["n_eligible"] if d["tradfi"]["fallback_split"] is None else d["tradfi"]["fallback_split"]["eligible"]
    trait = {"REP-VOV-TF": {"n": vn, "k": 4, "power_at_0.45": C.power_trait(0.45, vn, C.VOV_TARGET, 0.0, 1.6449, 4),
                            "power_at_0.4": C.power_trait(0.40, vn, C.VOV_TARGET, 0.0, 1.6449, 4)},
             "TRT-TFGAP": {"n": gn, "k": 2, "power_at_0.45": C.power_trait(0.45, gn, C.GAP_TARGET, C.GAP_LB, 1.2816, 2),
                           "power_at_0.4": C.power_trait(0.40, gn, C.GAP_TARGET, C.GAP_LB, 1.2816, 2)},
             "REP-SWEEP-TF": {"n": sn, "power_rho_0.8_partial_0.6": C.power_trait(0.8, sn, C.RHO_BAR, C.LOW_BAR, 1.2816) * C.power_trait(0.6, sn, C.PARTIAL_BAR, 0.0, 1.2816, 2),
                              "power_rho_0.7_partial_0.5": C.power_trait(0.7, sn, C.RHO_BAR, C.LOW_BAR, 1.2816) * C.power_trait(0.5, sn, C.PARTIAL_BAR, 0.0, 1.2816, 2)}}
    ip1 = {"REP-TAILX-TF": pooled["p1_60d_7d_gain"]["power"] < 0.5,
           "REP-VOV-TF": trait["REP-VOV-TF"]["power_at_0.45"] < 0.5, "TRT-TFGAP": trait["TRT-TFGAP"]["power_at_0.45"] < 0.5,
           "REP-SWEEP-TF": trait["REP-SWEEP-TF"]["power_rho_0.8_partial_0.6"] < 0.5}
    res = {"tailx_power_pooled": pooled, "later_read_power": later, "tailx_power": pw, "tailx_power_by_split": pw_all, "tailx_split_chosen": best, "tailx_split_ms": f["tailx_split_candidates"][best]["split_ms"],
           "trait_power": trait, "ip1_later_read_needed": ip1,
           "note": "REP-TAILX-TF-L is registered with the block regardless (ideation IP-1); other later reads only where flagged here",
           "checks": {"power_computed": True}}
    C.save("premise_h.json", res)
    return res


def summary() -> dict:
    parts = {p: C.load(f"premise_{p}.json") for p in "abcdefgh"}
    checks = {f"{p}.{k}": bool(v) for p, r in parts.items() for k, v in r["checks"].items()}
    f = parts["f"]
    res = {"all_pass": all(checks.values()), "checks": checks,
           "tailx_split_ms": parts["h"]["tailx_split_ms"], "tailx_split_rule": parts["h"]["tailx_split_chosen"], "vov_gap_split_ms": f["vov_gap_split"]["split_ms"],
           "vov_symbols": f["vov_symbols"], "gap_symbols": f["gap_symbols"],
           "sweep_split": parts["d"]["tradfi"]["split_used"], "sweep_symbols": parts["d"]["tradfi"]["eligible_symbols"],
           "later_universe": parts["c"]["lake_tradfi_1h"]["later_universe"],
           "sha256": {p.name: C.sha256_file(p) for p in sorted(C.OUT.glob("*.parquet")) if p.name in ("tab_screen.parquet", "tab_kept.parquet", "tab_4h.parquet", "daily_screen.parquet", "bars_screen.parquet", "days_screen.parquet")}}
    C.save("premise.json", res)
    return res


PARTS = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f, "g": part_g, "h": part_h, "summary": summary}

if __name__ == "__main__":
    for p in (sys.argv[1:] or ["all"]):
        for q in (list(PARTS) if p == "all" else [p]):
            C.log("premise", q)
            r = PARTS[q]()
            C.log(q, r.get("checks", {k: r.get(k) for k in ("all_pass",)}))
