"""D-PERSIST-P (ROBTIME premise; descriptive; committed alone before registration and before any outcome: the real statistic R of
TRT-FUT-TRENDPERSIST, any real rho, any real within-class or arm rho, and any stream, Sharpe or tau multiplier of the real
persistence-filtered book are NOT computed here).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name robtime --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.robtime.premise build tnulls fnulls assemble

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.5663 and sha16 1392e4c88ee00ff1; V11 2010-26H1 Sharpe 0.379 / vol 12.55 %; the V11SIG
  panel file sha bbba91f754cd5876; FUTHZ's stored XS 12-1 IS +0.017 from its frozen construction (code check); the weekly sleeve
  file's sha a5b395f81075b5e5 and its exact rebuild from the frozen engine; v11u/streams.parquet's sha and its OFFICIAL column vs
  the rebuilt stream), week counts and date units, live weeks per market per block, markets per transition (3-, 2-, 5-year designs,
  stub, HO), the LOO-class streams' spans, the filter's yearly drop / judged / kept counts (counts only; no Sharpe printed) and the
  re-fit target.
tnulls: the trait's null families on the real block-Sharpe matrix with its structure destroyed (PERM, AR0), week-level PERM worlds
  for the bootstrap's expected size, PS-1(d) false rates (in family, held out, naive rules) and planted-persistence power.
fnulls: the filter's placebo families (RX, RXC; each a full engine run on its own reduced universe with its own tau re-fit) and
  the paired bootstrap's expected size on placebo pairs.
assemble: lines, PS-1(d) false rates, power (x 0.5), IP-1, the later reads' feed.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_TW = 2000                  # trait worlds per family (Sharpe level)
N_TWW = 40                   # week-level PERM worlds for the bootstrap's expected size
B_TWW = 200
N_POW = 200
TAUS = (0.1, 0.2, 0.3, 0.5)
N_FW = 150                   # filter placebo worlds per family
N_FBOOT = 20
B_FPAIR = 500
EFFECTS = (0.05, 0.10, 0.15, 0.20)


def setup():
    pre, M, SIG = C.base()
    W0 = pd.read_parquet(C.SLEEVE)
    off, Wk, Lv = C.official_weekly(pre, M, SIG, pd.DatetimeIndex(W0.index))
    return pre, M, SIG, W0, off, Wk, Lv


def designs(mondays: pd.DatetimeIndex) -> dict:
    """name -> (masks, min_live, pairs); HO / stub are two-row designs [2023-25, window]."""
    b3 = C.block_masks(mondays, C.BLOCKS3)
    stub = C.week_rows(mondays, *C.STUB)
    ho = C.week_rows(mondays, *C.HO_W)
    return {"B3": (b3, C.MIN_LIVE3), "B2": (C.block_masks(mondays, C.BLOCKS2), 67), "B5": (C.block_masks(mondays, C.BLOCKS5), 167),
            "STUB": ([b3[-1], stub], None), "HO": ([b3[-1], ho], None)}


def sharpes_of(W, L, masks, min_live):
    if min_live is None:                          # two-row designs: 100 live weeks in 2023-25, 20 in the window
        a = C.block_sharpes(W, L, masks[:1], C.MIN_LIVE3)
        b = C.block_sharpes(W, L, masks[1:], C.MIN_LIVE_STUB)
        return np.vstack([a, b])
    return C.block_sharpes(W, L, masks, min_live)


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    from ai_trader.research.v11u import common as VC

    pre, M, SIG, W0, off, Wk, Lv = setup()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    st = VC.stats(off)
    x10 = off.loc[pd.Timestamp("2010-01-01"):C.IS1]
    rb = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_sha16": C.sha16_series(off),
          "v11_IS2010_sharpe": C.sharpe(x10), "v11_IS2010_vol": float(x10.std(ddof=1) * C.SQ), "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_0.5663"] = abs(rb["official_IS_sharpe_2005"] - C.RB1_IS_SHARPE) < 5e-6
    ck["rb1_sha16"] = rb["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(rb["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.55"] = abs(rb["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    rb["v11sig_panel_sha16"] = C.sha16_file(C.ROOT / "data" / "research" / "v11sig" / "panel.npz")
    ck["rb1_v11sig_panel_sha"] = rb["v11sig_panel_sha16"] == C.RB1_PANEL_SHA16
    rb["sleeve_sha16"] = C.sha16_file(C.SLEEVE)
    ck["rb1_sleeve_file_sha"] = rb["sleeve_sha16"] == C.SLEEVE_SHA16
    cols_equal = list(W0.columns) == list(Wk.columns)
    rb["sleeve_rebuild_max_abs_diff"] = float(np.abs(W0.to_numpy(float) - Wk[W0.columns].to_numpy(float)).max())
    ck["rb1_sleeve_rebuilt_exactly"] = cols_equal and rb["sleeve_rebuild_max_abs_diff"] < 1e-12
    rb["v11u_streams_sha16"] = C.sha16_file(C.V11U_STREAMS)
    ck["rb1_v11u_streams_sha"] = rb["v11u_streams_sha16"] == C.V11U_STREAMS_SHA16
    vs = pd.read_parquet(C.V11U_STREAMS)
    res["v11u_streams_shape"] = {"rows": int(len(vs)), "columns": [str(c) for c in vs.columns][:40], "index": str(vs.index.dtype)}
    # FUTHZ's stored XS 12-1 (code check, as XSFUT's premise)
    from ai_trader.research.futhz import common as FH
    from ai_trader.research.xsfut import premise as XP

    Pf = FH.weekly_panel(pre)
    Yf = FH.target(Pf["Z"])
    tdf = FH.target_dates(Pf["dates"])
    cr = {c: FH.in_cell(tdf, c) for c in ("IS", "P1", "P2", "P3")}
    X121 = FH.skip_regressor(Pf["Z"], 52, 4, "level")
    stored = FH.load("res_tsm.json")["arms"]["xs_week_fe"]["52skip4"]
    rep = {c: XP.futhz_xs_b(X121, Yf, cr[c]) for c in cr}
    rb["futhz_xs121"] = {"reproduced": rep, "stored": {c: stored[c] for c in cr}, "max_abs_diff": max(abs(rep[c] - stored[c]) for c in cr)}
    ck["rb1_futhz_xs121_IS_+0.017"] = rb["futhz_xs121"]["max_abs_diff"] < 1e-12 and abs(rep["IS"] - 0.0173) < 0.0001
    del Pf, Yf, X121
    res["rb1"] = rb
    # ---------------------------------------------------------------- weeks, date units
    mondays = pd.DatetimeIndex(W0.index)
    res["weeks"] = {"n": int(len(mondays)), "first": str(mondays[0].date()), "last": str(mondays[-1].date()), "dtype": str(mondays.dtype),
                    "all_mondays": bool((mondays.day_of_week == 0).all()), "unique": bool(mondays.is_unique)}
    ck["date_units_ok"] = (len(mondays) == 1144 and mondays[0] == pd.Timestamp("2005-01-10") and mondays[-1] == pd.Timestamp("2026-12-14")
                           and res["weeks"]["all_mondays"] and res["weeks"]["unique"] and str(mondays.dtype).startswith("datetime64"))
    # the live flag vs the sleeve: a market with a non-zero contribution in a week must be live that week
    Wv, Lvv = W0.to_numpy(float), Lv.to_numpy(bool)
    res["live_check"] = {"nonzero_not_live": int(((Wv != 0) & ~Lvv).sum()), "live_zero": int(((Wv == 0) & Lvv).sum()),
                         "live_market_weeks": int(Lvv.sum())}
    ck["nonzero_implies_live"] = res["live_check"]["nonzero_not_live"] == 0
    cls = np.array([pre.cls[pre.names.index(n)] for n in W0.columns])
    res["classes"] = pd.Series(cls).value_counts().to_dict()
    D = designs(mondays)
    cnt = {}
    for name, (masks, ml) in D.items():
        S_ok = np.isfinite(sharpes_of(Wv, Lvv, masks, ml))   # eligibility only (finite flags); no Sharpe value is kept
        lw = [Lvv[m].sum(axis=0) for m in masks]
        cnt[name] = {"weeks_per_block": [int(m.sum()) for m in masks],
                     "markets_eligible_per_block": [int(x) for x in S_ok.sum(axis=1)],
                     "markets_per_transition": [int((S_ok[b] & S_ok[b + 1]).sum()) for b in range(len(masks) - 1)],
                     "per_transition_by_class": [{c: int((S_ok[b] & S_ok[b + 1] & (cls == c)).sum()) for c in sorted(set(cls))}
                                                 for b in range(len(masks) - 1)],
                     "live_weeks_median_per_block": [float(np.median(x[x > 0])) if (x > 0).any() else 0.0 for x in lw]}
    res["counts"] = cnt
    ck["b3_seven_blocks_156ish_weeks"] = len(cnt["B3"]["weeks_per_block"]) == 7 and all(150 <= w <= 158 for w in cnt["B3"]["weeks_per_block"])
    ck["b3_transitions_ge_25_markets"] = min(cnt["B3"]["markets_per_transition"]) >= 25
    ck["ho_weeks_23_26"] = 23 <= cnt["HO"]["weeks_per_block"][1] <= 26
    # per-market live weeks per block (3-year design), as a table of counts
    res["live_weeks_per_market_B3"] = {n: [int(Lvv[m, k].sum()) for m in D["B3"][0]] for k, n in enumerate(W0.columns)}
    # LOO-class streams' spans (v11u/streams.parquet)
    spans = {}
    for c in vs.columns:
        s = vs[c].dropna()
        spans[str(c)] = {"n": int(len(s)), "first": str(s.index.min())[:10] if len(s) else None, "last": str(s.index.max())[:10] if len(s) else None}
    res["v11u_stream_spans"] = spans
    if "OFFICIAL" in vs.columns:
        j = pd.concat([off, vs["OFFICIAL"]], axis=1, join="inner").dropna()
        rb["v11u_official_col_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
        ck["rb1_v11u_official_column_equal"] = rb["v11u_official_col_max_abs_diff"] < 1e-12
    # ---------------------------------------------------------------- the filter's footprint (counts only)
    names46 = list(W0.columns)
    kk = [pre.names.index(n) for n in names46]
    uni = C.universe(pre, M, SIG)
    sch = C.filter_schedule(W0, Lv, pre.dates, uni[:, kk])
    fp = {}
    for Y, d in sch.items():
        fp[Y] = {"n_live": d["n_live"], "n_judged": int(d["judged"].sum()), "n_dropped": int(d["drop"].sum()), "n_kept_live": d["n_kept_live"],
                 "floor_binds": bool(d["n_kept_live"] == C.F_FLOOR and (d["judged"] & (d["sharpe"] <= 0)).sum() > d["drop"].sum()),
                 "dropped_by_class": {c: int((d["drop"] & (cls == c)).sum()) for c in sorted(set(cls))}}
    res["filter_footprint"] = fp
    res["filter_totals"] = {"market_years_dropped": int(sum(v["n_dropped"] for v in fp.values())),
                            "by_class": {c: int(sum(v["dropped_by_class"][c] for v in fp.values())) for c in sorted(set(cls))},
                            "years_floor_binds": [Y for Y, v in fp.items() if v["floor_binds"]]}
    ck["filter_16_years"] = len(fp) == 16
    ck["filter_keeps_ge_30"] = all(v["n_kept_live"] >= min(C.F_FLOOR, v["n_live"]) for v in fp.values())
    res["target_p1_vol"] = C.p1_vol(off)
    # engine timing on a placebo (RX) schedule: never the real filter
    rng = np.random.default_rng(C.SEED + 7)
    drops = {Y: expand(C.draw_rx(sch[Y]["judged"], int(sch[Y]["drop"].sum()), rng), kk, len(pre.names)) for Y in sch}
    t1 = time.time()
    s, m = C.filtered_stream(pre, M, drops, res["target_p1_vol"])
    res["timing_one_world_s"] = round(time.time() - t1, 1)
    res["timing_world_p1_ratio"] = C.p1_vol(s) / res["target_p1_vol"]
    # the engine copy with no drops equals fastv11.simulate
    from ai_trader.research.v11cap import common as VK

    rb["copy_max_abs_diff"] = float((VK.simulate_c(pre, M, SIG) - off).abs().max())
    ck["engine_copy_equal"] = rb["copy_max_abs_diff"] < 1e-12
    Mf0 = C.mask_of(pre.dates, M, {Y: np.zeros(len(pre.names), bool) for Y in sch})
    ck["mask_no_drop_identity"] = bool((Mf0 == M).all())
    res["elapsed_s"] = round(time.time() - t0)
    C.save("premise_build.json", res)
    C.log("build", ck, res["elapsed_s"], res["timing_one_world_s"], res["timing_world_p1_ratio"])
    C.log("rb1", rb)
    C.log("counts", {k: (v["weeks_per_block"], v["markets_per_transition"]) for k, v in cnt.items()})
    C.log("filter", res["filter_totals"], {Y: (v["n_live"], v["n_judged"], v["n_dropped"]) for Y, v in fp.items()})
    return res


def expand(d46: np.ndarray, kk: list[int], K: int) -> np.ndarray:
    d = np.zeros(K, bool)
    d[np.asarray(kk)[np.asarray(d46, bool)]] = True
    return d


# ============================================================================ trait nulls
def ar0_of(S: np.ndarray, cls: np.ndarray, rng, two_row: bool = False) -> np.ndarray:
    """AR0 worlds; in the two-row designs (2023-25 vs the stub / HO window) each row draws from its own row's class pool, because
    the window's Sharpes (20-26 weeks) are far noisier than 3-year ones."""
    if not two_row:
        return C.ar0_world(S, cls, rng)
    return np.vstack([C.ar0_world(S[r:r + 1], cls, rng) for r in range(S.shape[0])])


def class_rho(S: np.ndarray, cls: np.ndarray, c: str) -> float:
    j = cls == c
    r = [C.spearman(S[b, j], S[b + 1, j], min_n=4) for b in range(S.shape[0] - 1)]
    r = np.array(r)
    return float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")


def tnulls() -> dict:
    t0 = time.time()
    W0 = pd.read_parquet(C.SLEEVE)
    b = C.load("premise_build.json")
    pre, M, SIG = C.base()
    names46 = list(W0.columns)
    kk = [pre.names.index(n) for n in names46]
    cls = np.array([pre.cls[k] for k in kk])
    uni = C.universe(pre, M, SIG)
    mondays = pd.DatetimeIndex(W0.index)
    Lv = C.weekly_live(pre.dates, uni[:, kk], names46, mondays)
    del pre, M, SIG, uni
    Wv, Lvv = W0.to_numpy(float), Lv.to_numpy(bool)
    D = designs(mondays)
    rng = np.random.default_rng(C.SEED)
    out = {}
    classes = [c for c in sorted(set(cls)) if (cls == c).sum() >= 4]
    for name, (masks, ml) in D.items():
        S = sharpes_of(Wv, Lvv, masks, ml)
        o = {"perm": np.empty(N_TW), "ar0": np.empty(N_TW), "perm_rhos": np.empty((N_TW, S.shape[0] - 1)),
             "ar0_rhos": np.empty((N_TW, S.shape[0] - 1))}
        if name == "B3":
            o.update({"perm_w": np.empty(N_TW), "ar0_w": np.empty(N_TW),
                      **{f"perm_c_{c}": np.empty(N_TW) for c in classes}, **{f"ar0_c_{c}": np.empty(N_TW) for c in classes}})
        for i in range(N_TW):
            for fam in ("perm", "ar0"):
                X = ar0_of(S, cls, rng, two_row=ml is None) if fam == "ar0" else C.perm_world(S, cls, rng)
                r = C.rhos(X)
                o[f"{fam}_rhos"][i] = r
                o[fam][i] = float(np.nanmean(r))
                if name == "B3":
                    o[f"{fam}_w"][i] = C.stat(C.demean_class(X, cls))
                    for c in classes:
                        o[f"{fam}_c_{c}"][i] = class_rho(X, cls, c)
        out[name] = o
        C.log("tnulls", name, round(time.time() - t0), {k: (round(C.q(v, 0.05), 3), round(C.q(v, 0.5), 3), round(C.q(v, 0.95), 3))
                                                         for k, v in o.items() if v.ndim == 1 and k in ("perm", "ar0", "perm_w", "ar0_w")})
    # week-level PERM worlds: the bootstrap's expected size (B3 all-market, B3 within-class, HO)
    bq = {k: {"q05": [], "q95": [], "stat": []} for k in ("B3", "B3w", "HO")}
    for i in range(N_TWW):
        X, L = C.perm_weekly(Wv, Lvv, D["B3"][0] + [D["HO"][0][1]], cls, rng)
        for k, (masks, ml, wc) in {"B3": (D["B3"][0], C.MIN_LIVE3, None), "B3w": (D["B3"][0], C.MIN_LIVE3, cls),
                                    "HO": (D["HO"][0], None, None)}.items():
            if ml is None:
                S = sharpes_of(X, L, masks, None)
                s0 = C.stat(S)
                elig = np.isfinite(S)
                bs = np.empty(B_TWW)
                for j in range(B_TWW):
                    idx = [C.sb_index(int(m.sum()), C.BOOT_BLOCK_W, rng) for m in masks]
                    bs[j] = C.stat(C.block_sharpes(X, L, masks, 0, elig=elig, idx=idx))
            else:
                S = C.block_sharpes(X, L, masks, ml)
                s0 = C.stat(C.demean_class(S, wc) if wc is not None else S)
                bs = C.boot_stats(X, L, masks, ml, B_TWW, rng, within_cls=wc)
            c_ = bs - np.median(bs)
            bq[k]["q05"].append(C.q(c_, 0.05))
            bq[k]["q95"].append(C.q(c_, 0.95))
            bq[k]["stat"].append(s0)
        if i % 10 == 0:
            C.log("tboot", i, round(time.time() - t0), {k: (round(v["q05"][-1], 3), round(v["q95"][-1], 3)) for k, v in bq.items()})
    # planted persistence (power): week-level PERM world + a persistent true Sharpe s_m ~ N(0, tau^2)
    pw = {str(t): {"B3": [], "B3w": [], "HO": []} for t in TAUS}
    allm = D["B3"][0] + [D["HO"][0][1]]
    for t in TAUS:
        for i in range(N_POW):
            X, L = C.perm_weekly(Wv, Lvv, allm, cls, rng)
            X = C.plant_weekly(X, L, allm, t, rng)
            S3 = C.block_sharpes(X, L, D["B3"][0], C.MIN_LIVE3)
            pw[str(t)]["B3"].append(C.stat(S3))
            pw[str(t)]["B3w"].append(C.stat(C.demean_class(S3, cls)))
            pw[str(t)]["HO"].append(C.stat(sharpes_of(X, L, D["HO"][0], None)))
        C.log("plant", t, round(time.time() - t0), {k: round(float(np.nanmedian(v)), 3) for k, v in pw[str(t)].items()})
    arr = {}
    for name, o in out.items():
        for k, v in o.items():
            arr[f"{name}__{k}"] = v
    for k, v in bq.items():
        for kk_, vv in v.items():
            arr[f"boot_{k}__{kk_}"] = np.array(vv)
    for t, v in pw.items():
        for k, vv in v.items():
            arr[f"plant_{t}__{k}"] = np.array(vv)
    np.savez_compressed(C.guard(C.OUT / "premise_tworlds.npz"), **arr)
    C.log("tnulls done", round(time.time() - t0), b["version"])
    return {}


# ============================================================================ filter nulls
def fnulls(n_w: int = N_FW) -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    W0 = pd.read_parquet(C.SLEEVE)
    names46 = list(W0.columns)
    kk = [pre.names.index(n) for n in names46]
    cls = np.array([pre.cls[k] for k in kk])
    uni = C.universe(pre, M, SIG)
    Lv = C.weekly_live(pre.dates, uni[:, kk], names46, pd.DatetimeIndex(W0.index))
    sch = C.filter_schedule(W0, Lv, pre.dates, uni[:, kk])
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    target = C.load("premise_build.json")["target_p1_vol"]
    K = len(pre.names)
    counts = {Y: int(d["drop"].sum()) for Y, d in sch.items()}
    ccounts = {Y: {c: int((d["drop"] & (cls == c)).sum()) for c in sorted(set(cls))} for Y, d in sch.items()}
    rng = np.random.default_rng(C.SEED + 1)
    out = {k: {"D": [], "m": [], "p1ratio": [], "corr_IS": [], "n_drop": []} for k in ("rx", "rxc")}
    bq = {k: {c: {"q05": [], "q95": []} for c in C.CELLS} for k in out}
    for w in range(n_w):
        for fam in ("rx", "rxc"):
            d46 = {Y: (C.draw_rx(sch[Y]["judged"], counts[Y], rng) if fam == "rx" else C.draw_rxc(sch[Y]["judged"], cls, ccounts[Y], rng))
                   for Y in sch}
            drops = {Y: expand(v, kk, K) for Y, v in d46.items()}
            s, m = C.filtered_stream(pre, M, drops, target)
            dc = C.d_cells(s, off)
            o = out[fam]
            o["D"].append([dc[c]["D"] for c in C.CELLS])
            o["m"].append(m)
            o["p1ratio"].append(C.p1_vol(s) / target)
            o["n_drop"].append(int(sum(v.sum() for v in d46.values())))
            jj = pd.concat([s, off], axis=1, join="inner").dropna().loc[C.IS0:C.IS1]
            o["corr_IS"].append(float(np.corrcoef(jj.iloc[:, 0], jj.iloc[:, 1])[0, 1]))
            if w < N_FBOOT:
                bf = C.boot_family(s, off, B=B_FPAIR, seed=C.SEED + 1000 * (fam == "rxc") + w)
                for c in C.CELLS:
                    v = np.r_[bf[c]["plus"], bf[c]["minus"]]
                    bq[fam][c]["q05"].append(C.q(v, 0.05))
                    bq[fam][c]["q95"].append(C.q(v, 0.95))
        if w % 10 == 0 or w == n_w - 1:
            C.log("fnulls", w, round(time.time() - t0), {k: [round(x, 3) for x in v["D"][-1]] for k, v in out.items()},
                  {k: round(v["m"][-1], 4) for k, v in out.items()})
    arr = {}
    for k, v in out.items():
        for kk_, vv in v.items():
            arr[f"{k}_{kk_}"] = np.array(vv)
        for c in C.CELLS:
            arr[f"{k}_boot_q05_{c}"] = np.array(bq[k][c]["q05"])
            arr[f"{k}_boot_q95_{c}"] = np.array(bq[k][c]["q95"])
    np.savez_compressed(C.guard(C.OUT / "premise_fworlds.npz"), **arr)
    C.log("fnulls done", round(time.time() - t0))
    return {}


def feed() -> dict:
    """The later reads' feed: the trendsr.forward producer's merged cache builds the 46 markets (counts only, no outcome)."""
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    out = {"n_markets": len(pre.names), "panel_end": str(pre.dates[-1].date()), "first": str(pre.dates[0].date()),
           "ok": len(pre.names) == 46 and pre.dates[-1] >= pd.Timestamp("2026-12-28")}
    C.save("premise_feed.json", out)
    C.log("feed", out)
    return out


# ============================================================================ assemble
def t_calib(A: dict, bexp: dict, key: str, ix_rows=None) -> dict:
    """Registered trait rule: supports iff R > 0 and R > hi; lines = widest of PERM, AR0 (raw) and the centred bootstrap."""
    perm, ar0 = A[f"{key}__perm"], A[f"{key}__ar0"]
    lines = C.trait_lines({"perm": perm, "ar0": ar0, "boot_lo": np.array([bexp["q05"]] * 2), "boot_hi": np.array([bexp["q95"]] * 2)})
    lines["lo"] = min(C.q(perm, 0.05), C.q(ar0, 0.05), bexp["q05"])
    lines["hi"] = max(C.q(perm, 0.95), C.q(ar0, 0.95), bexp["q95"])
    half = len(perm) // 2

    def fam_lines(a, b):
        return {"lo": min(C.q(a, 0.05), C.q(b, 0.05), bexp["q05"]), "hi": max(C.q(a, 0.95), C.q(b, 0.95), bexp["q95"])}

    ps = {}
    for k, X, O in (("perm", perm, ar0), ("ar0", ar0, perm)):
        Lh = fam_lines(X[:half], O)
        Xh = X[half:]
        ps[k] = {"registered_in_family": float(np.mean((X > 0) & (X > lines["hi"]))),
                 "registered_heldout": float(np.mean((Xh > 0) & (Xh > Lh["hi"]))),
                 "registered_heldout_contradicts": float(np.mean(Xh < Lh["lo"])),
                 "other_family_alone": float(np.mean((X > 0) & (X > C.q(O, 0.95)))),
                 "bootstrap_line_alone": float(np.mean(X > bexp["q95"])),
                 "bare_R_gt_0": float(np.mean(X > 0))}
        rh = A.get(f"{key}__{k}_rhos")
        if rh is not None and rh.ndim == 2 and rh.shape[1] > 1:
            mu, sd = np.nanmean(rh, axis=1), np.nanstd(rh, axis=1, ddof=1)
            tt = mu / (sd / np.sqrt(np.isfinite(rh).sum(axis=1)))
            ps[k]["naive_t_over_transitions_gt_2.015"] = float(np.mean(tt > 2.015))
    return {"lines": lines, "ps1d": ps}


def assemble() -> dict:
    b = C.load("premise_build.json")
    tf = np.load(C.OUT / "premise_tworlds.npz")
    A = {k: tf[k] for k in tf.files}
    bexp = {k: {"q05": float(np.median(A[f"boot_{k}__q05"])), "q95": float(np.median(A[f"boot_{k}__q95"])),
                "q95_max": float(np.max(A[f"boot_{k}__q95"])), "world_stat_q95": C.q(A[f"boot_{k}__stat"], 0.95)} for k in ("B3", "B3w", "HO")}
    T = {"B3": t_calib(A, bexp["B3"], "B3"), "HO": t_calib(A, bexp["HO"], "HO")}
    # within-class arm lines
    Aw = {"B3w__perm": A["B3__perm_w"], "B3w__ar0": A["B3__ar0_w"]}
    T["B3w"] = t_calib(Aw, bexp["B3w"], "B3w")
    for k in ("B2", "B5", "STUB"):
        T[k] = {"lines": {"lo": min(C.q(A[f"{k}__perm"], 0.05), C.q(A[f"{k}__ar0"], 0.05)),
                          "hi": max(C.q(A[f"{k}__perm"], 0.95), C.q(A[f"{k}__ar0"], 0.95)),
                          "per_family": {f: {"q05": C.q(A[f"{k}__{f}"], 0.05), "q50": C.q(A[f"{k}__{f}"], 0.5), "q95": C.q(A[f"{k}__{f}"], 0.95)}
                                         for f in ("perm", "ar0")}}, "note": "arm (no bootstrap; PERM / AR0 only)"}
    cl = sorted({k.split("__perm_c_")[1] for k in A if "__perm_c_" in k})
    T["per_class"] = {c: {"lo": min(C.q(A[f"B3__perm_c_{c}"], 0.05), C.q(A[f"B3__ar0_c_{c}"], 0.05)),
                          "hi": max(C.q(A[f"B3__perm_c_{c}"], 0.95), C.q(A[f"B3__ar0_c_{c}"], 0.95))} for c in cl}
    # the week-level PERM worlds (keep vol, cross-market correlation and class structure) judged against the registered lines
    T["weekperm_worlds_false_support"] = {k: float(np.mean((A[f"boot_{k}__stat"] > 0) & (A[f"boot_{k}__stat"] > T[k]["lines"]["hi"])))
                                          for k in ("B3", "B3w", "HO")}
    T["weekperm_worlds_bare_gt_0"] = {k: float(np.mean(A[f"boot_{k}__stat"] > 0)) for k in ("B3", "B3w", "HO")}
    pw = {}
    for t in TAUS:
        pw[str(t)] = {}
        for k in ("B3", "B3w", "HO"):
            v = A[f"plant_{t}__{k}"]
            p = float(np.mean((v > 0) & (v > T[k]["lines"]["hi"])))
            pw[str(t)][k] = {"power": p, "haircut": C.HAIRCUT * p, "median_R": float(np.nanmedian(v))}
    T["power"] = pw
    T["boot_expected"] = bexp
    # ---------------------------------------------------------------- filter
    ff = np.load(C.OUT / "premise_fworlds.npz")
    FA = {k: ff[f"{k}_D"] for k in ("rx", "rxc")}
    med = {k: np.median(v, axis=0) for k, v in FA.items()}
    ix = {c: i for i, c in enumerate(C.CELLS)}

    def fams_of(c, which=("rx", "rxc"), rows=None):
        o = {}
        for k in which:
            a = FA[k] if rows is None else FA[k][rows[k]]
            mk = np.median(a, axis=0)
            o[f"{k}_raw"] = a[:, ix[c]]
            o[f"{k}_c"] = a[:, ix[c]] - mk[ix[c]]
        return o

    placebo = {c: C.trait_lines(fams_of(c)) for c in C.CELLS}
    bsz = {}
    for c in C.CELLS:
        q05 = np.r_[ff[f"rx_boot_q05_{c}"], ff[f"rxc_boot_q05_{c}"]]
        q95 = np.r_[ff[f"rx_boot_q95_{c}"], ff[f"rxc_boot_q95_{c}"]]
        bsz[c] = {"q05_median": float(np.median(q05)), "q95_median": float(np.median(q95))}
    exp_l = {c: {"lo": min(placebo[c]["lo"], bsz[c]["q05_median"]), "hi": max(placebo[c]["hi"], bsz[c]["q95_median"])} for c in C.CELLS}

    def fires(X, L):
        return np.array([(x[ix["IS"]] > 0) and (x[ix["IS"]] > L["IS"]["hi"]) and all(x[ix[p]] >= L[p]["lo"] for p in C.PERIODS) for x in X])

    fps = {}
    for k in FA:
        o = "rxc" if k == "rx" else "rx"
        X = FA[k] - med[k]
        half = len(X) // 2
        rows = {k: np.arange(half), o: np.arange(len(FA[o]))}
        Lho = {}
        for c in C.CELLS:
            pl = C.trait_lines(fams_of(c, (k, o), rows))
            Lho[c] = {"lo": min(pl["lo"], bsz[c]["q05_median"]), "hi": max(pl["hi"], bsz[c]["q95_median"])}
        Xh = X[half:]
        fps[k] = {"registered_in_family_centred": float(fires(X, exp_l).mean()),
                  "registered_in_family_raw": float(fires(FA[k], exp_l).mean()),
                  "registered_heldout": float(fires(Xh, Lho).mean()),
                  "registered_heldout_contradicts": float(np.mean(Xh[:, ix["IS"]] < Lho["IS"]["lo"])),
                  "bootstrap_line_alone_centred": float(np.mean(X[:, ix["IS"]] > bsz["IS"]["q95_median"])),
                  "raw_D_above_boot_line": float(np.mean(FA[k][:, ix["IS"]] > bsz["IS"]["q95_median"])),
                  "raw_positive_D": float(np.mean(FA[k][:, ix["IS"]] > 0))}
    Xall = np.vstack([FA[k] - med[k] for k in FA])
    z = np.random.default_rng(C.SEED + 3).standard_normal(20000)
    fpw = {}
    for d in EFFECTS:
        ok_is = d + Xall[:, ix["IS"]] > exp_l["IS"]["hi"]
        ok_p = np.all([d + Xall[:, ix[p]] >= exp_l[p]["lo"] for p in C.PERIODS], axis=0)
        se_is = max(bsz["IS"]["q95_median"], -bsz["IS"]["q05_median"]) / 1.645
        se_ho = max(bsz["HO"]["q95_median"], -bsz["HO"]["q05_median"]) / 1.645
        p_pl = float(np.mean(ok_is & ok_p))
        p_bt = float(np.mean(d + z * se_is > exp_l["IS"]["hi"]))
        ho_pl = float(np.mean(d + Xall[:, ix["HO"]] > exp_l["HO"]["hi"]))
        ho_bt = float(np.mean(d + z * se_ho > exp_l["HO"]["hi"]))
        fpw[str(d)] = {"IS_placebo_joint": p_pl, "IS_boot_normal": p_bt, "IS": min(p_pl, p_bt), "IS_haircut": C.HAIRCUT * min(p_pl, p_bt),
                       "HO_placebo": ho_pl, "HO_boot_normal": ho_bt, "HO": min(ho_pl, ho_bt)}
    Fres = {"n": {k: int(len(v)) for k, v in FA.items()}, "placebo_raw_median": {k: dict(zip(C.CELLS, v.tolist())) for k, v in med.items()},
            "placebo_lines": placebo, "boot_size": bsz, "expected_lines": exp_l, "ps1d": fps, "power": fpw,
            "tau_mult": {k: {"q05": C.q(ff[f"{k}_m"], 0.05), "q50": C.q(ff[f"{k}_m"], 0.5), "q95": C.q(ff[f"{k}_m"], 0.95)} for k in FA},
            "p1_vol_ratio": {k: {"min": float(ff[f"{k}_p1ratio"].min()), "max": float(ff[f"{k}_p1ratio"].max())} for k in FA},
            "pair_corr_IS": {k: {"median": float(np.median(ff[f"{k}_corr_IS"])), "min": float(np.min(ff[f"{k}_corr_IS"]))} for k in FA},
            "n_drop": {k: int(np.median(ff[f"{k}_n_drop"])) for k in FA}}
    checks = dict(b["checks"])
    checks["trait_registered_false_support_le_5pct"] = all(v["registered_in_family"] <= 0.05 and v["registered_heldout"] <= 0.05
                                                           for k in ("B3", "HO") for v in T[k]["ps1d"].values())
    checks["trait_weekperm_false_support_le_5pct"] = all(v <= 0.05 for v in T["weekperm_worlds_false_support"].values())
    checks["trait_lines_straddle_zero"] = T["B3"]["lines"]["lo"] < 0 < T["B3"]["lines"]["hi"] and T["HO"]["lines"]["lo"] < 0 < T["HO"]["lines"]["hi"]
    checks["filter_registered_false_support_le_5pct"] = all(v["registered_in_family_centred"] <= 0.05 and v["registered_heldout"] <= 0.05
                                                            for v in fps.values())
    checks["filter_tau_refit_converged"] = all(abs(Fres["p1_vol_ratio"][k]["min"] - 1) < 0.01 and abs(Fres["p1_vol_ratio"][k]["max"] - 1) < 0.01
                                               for k in FA)
    checks["filter_lines_straddle_zero"] = all(exp_l[c]["lo"] < 0 < exp_l[c]["hi"] for c in C.CELLS)
    fc = C.load("premise_feed.json") if (C.OUT / "premise_feed.json").is_file() else {"ok": False}
    checks["later_feed_builds"] = bool(fc["ok"])
    ip1 = {"trait_HO_power_tau0.3": pw["0.3"]["HO"]["power"], "trait_HO_power_tau0.5": pw["0.5"]["HO"]["power"],
           "trait_later_read": pw["0.5"]["HO"]["power"] < 0.5,
           "filter_HO_power_0.20": fpw["0.2"]["HO"], "filter_later_read": fpw["0.2"]["HO"] < 0.5}
    out = {"version": C.VERSION, "checks": checks, "n_checks": len(checks), "n_pass": int(sum(bool(v) for v in checks.values())),
           "all_pass": all(bool(v) for v in checks.values()), "build": b, "trait": T, "filter": Fres, "feed": fc, "ip1": ip1,
           "registered": {"official_sha16": b["rb1"]["official_sha16"], "sleeve_sha16": b["rb1"]["sleeve_sha16"],
                          "target_p1_vol": b["target_p1_vol"], "trait_lines_PERM_AR0": {k: {"perm_q05": C.q(A[f"{k}__perm"], 0.05),
                                                                                              "perm_q95": C.q(A[f"{k}__perm"], 0.95),
                                                                                              "ar0_q05": C.q(A[f"{k}__ar0"], 0.05),
                                                                                              "ar0_q95": C.q(A[f"{k}__ar0"], 0.95)}
                                                                                          for k in ("B3", "HO")},
                          "filter_placebo_lines": {c: {"lo": placebo[c]["lo"], "hi": placebo[c]["hi"]} for c in C.CELLS}}}
    C.save("premise.json", out)
    C.log("trait lines", {k: (round(T[k]["lines"]["lo"], 3), round(T[k]["lines"]["hi"], 3)) for k in ("B3", "B3w", "HO", "B2", "B5", "STUB")})
    C.log("trait ps1d", {k: T[k]["ps1d"] for k in ("B3", "HO", "B3w")}, T["weekperm_worlds_false_support"], T["weekperm_worlds_bare_gt_0"])
    C.log("trait power", pw, bexp)
    C.log("filter lines", {c: (round(exp_l[c]["lo"], 3), round(exp_l[c]["hi"], 3)) for c in C.CELLS}, Fres["placebo_raw_median"])
    C.log("filter ps1d", fps)
    C.log("filter power", fpw)
    C.log("misc", Fres["tau_mult"], Fres["p1_vol_ratio"], Fres["pair_corr_IS"], Fres["n_drop"])
    C.log("checks", {k: v for k, v in checks.items() if not v}, out["n_pass"], out["n_checks"], out["all_pass"])
    return out


STEPS = {"build": build, "tnulls": tnulls, "fnulls": fnulls, "feed": feed, "assemble": assemble}

if __name__ == "__main__":
    for step in sys.argv[1:]:
        C.log("step", step)
        if step.startswith("fnulls:"):
            fnulls(int(step.split(":")[1]))
        else:
            STEPS[step]()
