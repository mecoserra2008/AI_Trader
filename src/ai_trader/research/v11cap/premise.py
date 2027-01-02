"""D-V11CAP-P (V11CAP premise; descriptive; committed alone before registration and before any outcome of OVL-V11-EQCAP: no
stream of the real equity-capped book, no Sharpe of it, no tau multiplier of it is computed here).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name v11cap --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11cap.premise build feed nulls assemble

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.566; the official stream's sha16 as V11HRP registered; V11 net Sharpe 0.379 and realised
  vol 12.55 % on 2010-26H1; V11HRP's stored V11 stream; this module's engine copy equals fastv11.simulate with 1/n budgets and the
  engine's IDM; with V11HRP's HRP budgets it equals v11hrp.run.hrp_stream and V11HRP's stored HRP stream, whose IS vol 15.0 %, max DD
  38.5 % vs 25.9 % and class budgets Ags 0.35 vs 0.23, Equity 0.12 vs 0.21 are reproduced; V11VT's book VR5 0.966, equity sleeve
  VR5 1.128 and the non-NA on lagged NA slope 0.020 / NW t 3.8), session and week counts per cell (date-unit check: 861 IS and 26
  HO weeks), the equity class's 1/n share per cell and where the 0.15 cap binds, the capped budgets' IDM on weekly and daily
  correlations (distributions only, no returns), the placebo pool and V11's P1 realised vol (the re-fit target).
feed: the later read's feed (the trendsr.forward producer's merged cache builds 46 markets to >= 2026-12-28 with the equity class).
nulls: PS-1(d) placebo families (same cap, same size, no equity information), each world a full engine run with its own budgets,
  its own weekly-correlation IDM and its own tau re-fit: RCAP (10 random markets of the non-equity pool) and RCLUS (a random
  correlated cluster: a random pool seed plus 9 of its 15 most correlated pool markets, pre-IS daily correlations); D per cell
  against V11; the centred stationary week bootstrap's size on placebo pairs.
assemble: lines (widest q05 / q95 over both families, raw and centred, and the bootstrap's expected size), PS-1(d) false rates of
  the registered rule (in family and held out) and of bare rules, power at planted Sharpe gaps (DCHK22 x 0.5), IP-1.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_W = 200                                      # worlds per placebo family
N_BOOT_PAIRS = 30                              # placebo pairs per family for the bootstrap's expected size
B_PAIR = 500
EFFECTS = (0.05, 0.10, 0.15, 0.20)
SIZE = 10                                      # the equity class's size (official 46)


def max_dd(x: pd.Series) -> float:
    eq = np.cumprod(1 + x.dropna().to_numpy())
    return float((1 - eq / np.maximum.accumulate(eq)).max())


def weeks(x: pd.Series) -> int:
    return int(x.groupby(x.index.to_period("W-FRI")).ngroups)


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    uni = C.universe(pre, M, SIG)
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    o = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    off, inst = o["net"], o["inst"]
    from ai_trader.research.v11u import common as VC

    st = VC.stats(off)
    x10 = off.loc[C.IS0:C.IS1]
    rb = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "stored": C.RB1_IS_SHARPE, "official_sha16": C.sha16(off),
          "v11_IS2010_sharpe": float(x10.mean() / x10.std(ddof=1) * C.SQ), "v11_IS2010_vol": C.ann_vol(x10),
          "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_is_0.566"] = abs(rb["official_IS_sharpe_2005"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16_as_v11hrp"] = rb["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(rb["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.55"] = abs(rb["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    hp = C.ROOT / "data" / "research" / "v11hrp" / "streams.parquet"
    ref = pd.read_parquet(hp)
    j = pd.concat([off, ref["v11"]], axis=1, join="inner")
    rb["v11hrp_v11_stream_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
    ck["rb1_v11hrp_v11_stream_equal"] = rb["v11hrp_v11_stream_max_abs_diff"] < 1e-12 and len(j) == len(ref)
    s0 = C.simulate_c(pre, M, SIG)
    rb["copy_max_abs_diff"] = float((s0 - off).abs().max())
    n = uni.sum(axis=1)
    W1 = np.where(uni, 1.0 / np.maximum(n, 1)[:, None], 0.0)
    s1 = C.simulate_c(pre, M, SIG, W=W1, idm=C.idm_of(pre, M, uni, W1))
    rb["copy_explicit_W_idm_max_abs_diff"] = float((s1 - off).abs().max())
    ck["engine_copy_equal"] = rb["copy_max_abs_diff"] < 1e-12 and rb["copy_explicit_W_idm_max_abs_diff"] < 1e-12 and len(s0) == len(off)
    ck["idm_formula_equal"] = bool(np.allclose(C.idm_of(pre, M, uni, W1), F.simulate(pre, M, SIGNAL=SIG)["idm"]))
    # ---------------------------------------------------------------- V11HRP's HRP stream and numbers
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11hrp import run as HR

    s_h, W_h = HR.hrp_stream(pre, M, SIG, uni, H.CORR_KIND, "single")
    s_hc = C.simulate_c(pre, M, SIG, W=W_h)
    jh = pd.concat([s_h, ref["hrp"]], axis=1, join="inner")
    rows = np.asarray((pre.dates >= C.IS0) & (pre.dates <= C.IS1))
    xh = s_h.loc[C.IS0:C.IS1]
    hrp = {"copy_vs_hrp_stream_max_abs_diff": float((s_hc - s_h).abs().max()),
           "stored_hrp_stream_max_abs_diff": float((jh.iloc[:, 0] - jh.iloc[:, 1]).abs().max()),
           "hrp_IS_vol": C.ann_vol(xh), "hrp_IS_max_dd": max_dd(xh), "v11_IS_max_dd": max_dd(x10),
           "class_budget_IS": {c: {"hrp": float(W_h[rows][:, pre.cls == c].sum(axis=1).mean()),
                                   "v11": float(W1[rows][:, pre.cls == c].sum(axis=1).mean())} for c in sorted(set(pre.cls))}}
    res["rb1_hrp"] = hrp
    cb = hrp["class_budget_IS"]
    ck["rb1_hrp_stream_equal"] = hrp["copy_vs_hrp_stream_max_abs_diff"] < 1e-12 and hrp["stored_hrp_stream_max_abs_diff"] < 1e-12
    ck["rb1_hrp_numbers"] = (abs(hrp["hrp_IS_vol"] - C.RB1_HRP["vol"]) < 0.0005 and abs(hrp["hrp_IS_max_dd"] - C.RB1_HRP["max_dd"]) < 0.0005
                             and abs(hrp["v11_IS_max_dd"] - C.RB1_HRP["v11_max_dd"]) < 0.0005
                             and all(abs(round(cb[c]["hrp"], 2) - C.RB1_HRP[c][0]) < 1e-9 and abs(round(cb[c]["v11"], 2) - C.RB1_HRP[c][1]) < 1e-9
                                     for c in ("Ags", "Equity")))
    del s_h, W_h, s_hc
    # ---------------------------------------------------------------- V11VT's published numbers
    from ai_trader.research.v11vt import common as VT

    eqc = [c for c in inst.columns if pre.cls[pre.names.index(c)] == C.EQ_CLASS]
    eq_s = inst[eqc].sum(axis=1)
    nn = [c for c in inst.columns if c in C.NONNA]
    na = [c for c in inst.columns if c not in C.NONNA]
    qq_, uu_ = inst[nn].sum(axis=1), inst[na].sum(axis=1)
    m = VT.cell_mask(qq_.index, "IS")
    qq, uu = qq_[m].to_numpy(), uu_[m].to_numpy()
    X = np.column_stack([np.ones(len(uu) - 1), uu[:-1]])
    beta = np.linalg.lstsq(X, qq[1:], rcond=None)[0]
    e = qq[1:] - X @ beta
    xe = (uu[:-1] - uu[:-1].mean()) * e
    sv = xe @ xe
    for L in range(1, 6):
        sv += 2 * (1 - L / 6) * (xe[L:] @ xe[:-L])
    se = np.sqrt(sv) / ((uu[:-1] - uu[:-1].mean()) @ (uu[:-1] - uu[:-1].mean()))
    vt = {"VR5_IS": VT.vr_series(off[VT.cell_mask(off.index, "IS")]), "VR5_equity_IS": VT.vr_series(eq_s[VT.cell_mask(eq_s.index, "IS")]),
          "leadlag_b": float(beta[1]), "leadlag_t": float(beta[1] / se)}
    res["rb1_v11vt"] = vt
    ck["rb1_v11vt_numbers"] = (abs(vt["VR5_IS"] - C.RB1_V11VT["VR5_IS"]) < 0.0005 and abs(vt["VR5_equity_IS"] - C.RB1_V11VT["VR5_equity_IS"]) < 0.0005
                               and abs(vt["leadlag_b"] - C.RB1_V11VT["leadlag_b"]) < 0.0005 and abs(vt["leadlag_t"] - C.RB1_V11VT["leadlag_t"]) < 0.05)
    res["rb1"] = rb
    # ---------------------------------------------------------------- counts (date-unit check)
    cnt = {}
    for c in C.CELLS:
        x = off[C.cell_mask(off.index, c)]
        cnt[c] = {"sessions": int(len(x)), "weeks": weeks(x), "first": str(x.index[0].date()), "last": str(x.index[-1].date())}
    res["counts"] = cnt
    ck["week_counts_861_26"] = cnt["IS"]["weeks"] == C.N_IS_WEEKS and cnt["HO"]["weeks"] == C.N_HO_WEEKS
    dc0 = H.d_cells(off, off)
    ck["pair_cells_use_segment_days"] = all(dc0[c]["n"] == cnt[c]["sessions"] for c in C.CELLS)
    # ---------------------------------------------------------------- the cap's footprint (budgets only)
    mem = C.eq_members(pre)
    res["equity_members"] = [pre.names[i] for i in np.flatnonzero(mem)]
    res["fix_ym"] = ("first build counted U47's YM (class Equity, never in the official mask) as a member (11 names); eq_members "
                     "is restricted to the official names before any null world was run (YM carried no budget either way)")
    ck["equity_class_is_10_official"] = len(res["equity_members"]) == SIZE
    Wc = C.cap_weights(uni, mem, C.CAP)
    sh1 = (W1 * mem).sum(axis=1)
    shc = (Wc * mem).sum(axis=1)
    bind = sh1 > C.CAP
    fp = {}
    for c in ("PRE2005", *C.CELLS):
        r = (np.asarray((pre.dates >= pd.Timestamp("2005-01-01")) & (pre.dates < C.IS0)) if c == "PRE2005" else C.cell_mask(pre.dates, c))
        r = r & (n > 0)
        fp[c] = {"eq_share_1n_mean": float(sh1[r].mean()), "eq_share_1n_min": float(sh1[r].min()), "eq_share_1n_max": float(sh1[r].max()),
                 "eq_share_capped_mean": float(shc[r].mean()), "binding_share": float(bind[r].mean()),
                 "eq_live_median": float(np.median((uni & mem[None, :])[r].sum(axis=1))), "live_median": float(np.median(n[r])),
                 "other_multiplier_median": float(np.median(((1 - C.CAP) / (1 - sh1[r]))[bind[r]])) if bind[r].any() else 1.0}
    res["footprint"] = fp
    ck["cap_weights_sum_to_1"] = bool(np.allclose(Wc.sum(axis=1)[n > 0], 1.0))
    ck["cap_binds_on_IS"] = fp["IS"]["binding_share"] > 0.95
    cls_c = {c: float(Wc[rows][:, pre.cls == c].sum(axis=1).mean()) for c in sorted(set(pre.cls))}
    res["class_budget_IS_capped"] = cls_c
    # ---------------------------------------------------------------- IDMs (no returns)
    wp = C.weekly_pairs(pre, uni)
    idm_d1 = C.idm_of(pre, M, uni, W1)
    idm_w1 = C.idm_of(pre, M, uni, W1, wp)
    idm_dc = C.idm_of(pre, M, uni, Wc)
    idm_wc = C.idm_of(pre, M, uni, Wc, wp)
    isr = C.cell_mask(pre.dates, "IS")
    f3 = lambda a: {"q10": C.q(a[isr], 0.1), "q50": C.q(a[isr], 0.5), "q90": C.q(a[isr], 0.9)}  # noqa: E731
    res["idm"] = {"v11_daily": f3(idm_d1), "v11_weekly(V11VT)": f3(idm_w1), "capped_daily": f3(idm_dc), "capped_weekly": f3(idm_wc),
                  "capped_weekly_over_v11_daily": f3(idm_wc / idm_d1), "capped_daily_over_v11_daily": f3(idm_dc / idm_d1),
                  "cap_hits_capped_weekly_IS": int((idm_wc[isr] >= F.E.IDM_CAP - 1e-12).sum()),
                  "per_period_ratio_median": {p: C.q((idm_wc / idm_d1)[C.cell_mask(pre.dates, p)], 0.5) for p in C.PERIODS}}
    f = np.load(C.ROOT / "data" / "research" / "v11vt" / "premise_idm.npz")
    ck["weekly_pairs_equal_v11vt_idm"] = bool(np.allclose(idm_w1, f["idm_w"]) and np.allclose(idm_d1, f["idm_d"]))
    # effective budget x IDM per class (the book's sizing scalar per market, IS median): the cap's real size after the IDM
    res["budget_x_idm_IS_median"] = {c: {"v11": C.q((W1 * idm_d1[:, None])[isr][:, pre.cls == c].sum(axis=1), 0.5),
                                         "capped": C.q((Wc * idm_wc[:, None])[isr][:, pre.cls == c].sum(axis=1), 0.5)} for c in sorted(set(pre.cls))}
    # ---------------------------------------------------------------- placebo pool, re-fit target
    pool = C.placebo_pool(pre, uni)
    res["placebo_pool"] = [pre.names[i] for i in pool]
    res["placebo_pool_classes"] = pd.Series([pre.cls[i] for i in pool]).value_counts().to_dict()
    ck["placebo_pool_ge_20"] = len(pool) >= 20
    res["target_p1_vol"] = C.p1_vol(off)
    res["elapsed_s"] = round(time.time() - t0)
    C.save("premise_build.json", res)
    C.log("build", ck, res["elapsed_s"])
    C.log("rb1", rb, hrp, vt)
    C.log("footprint", fp["IS"], cls_c, res["idm"])
    return res


def feed() -> dict:
    """The later read's feed: the trendsr.forward producer's merged cache builds 46 markets with the equity class (counts only)."""
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    eq = [pre.names[i] for i in np.flatnonzero(np.asarray(pre.cls) == C.EQ_CLASS)]
    out = {"n_markets": len(pre.names), "panel_end": str(pre.dates[-1].date()), "equity": eq,
           "ok": len(pre.names) == 46 and pre.dates[-1] >= pd.Timestamp("2026-12-28") and len(eq) == SIZE}
    C.save("premise_feed.json", out)
    C.log("feed", out)
    return out


# ============================================================================ nulls
def nulls(n_w: int = N_W) -> dict:
    from ai_trader.research.v11hrp import common as H

    t0 = time.time()
    pre, M, SIG = C.base()
    uni = C.universe(pre, M, SIG)
    b = C.load("premise_build.json")
    target = b["target_p1_vol"]
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    wp = C.weekly_pairs(pre, uni)
    K = len(pre.names)
    pool = C.placebo_pool(pre, uni)
    Rp = C.pre_is_corr(pre, pool)
    rng = np.random.default_rng(C.SEED)
    out = {k: {"D": [], "m": [], "p1ratio": [], "members": [], "corr_IS": []} for k in ("rcap", "rclus")}
    bq = {k: {c: {"q05": [], "q95": []} for c in C.CELLS} for k in out}
    ck = C.SCR / "nulls_ckpt.npz"
    for w in range(n_w):
        for fam in ("rcap", "rclus"):
            mem = C.draw_rcap(pool, SIZE, K, rng) if fam == "rcap" else C.draw_rclus(pool, Rp, SIZE, K, rng)
            s, m, _, _ = C.capped_stream(pre, M, SIG, uni, mem, C.CAP, wp, target)
            dc = H.d_cells(s, off)
            o = out[fam]
            o["D"].append([dc[c]["D"] for c in C.CELLS])
            o["m"].append(m)
            o["p1ratio"].append(C.p1_vol(s) / target)
            o["members"].append(np.flatnonzero(mem))
            jj = H.pair_frame(s, off).loc[C.IS0:C.IS1]
            o["corr_IS"].append(float(np.corrcoef(jj.a, jj.b)[0, 1]))
            if w < N_BOOT_PAIRS:
                bf = H.boot_family(s, off, B=B_PAIR, seed=C.SEED + 1000 * (fam == "rclus") + w)
                for c in C.CELLS:
                    v = np.r_[bf[c]["plus"], bf[c]["minus"]]
                    bq[fam][c]["q05"].append(C.q(v, 0.05))
                    bq[fam][c]["q95"].append(C.q(v, 0.95))
        if w % 10 == 0 or w == n_w - 1:
            C.log("nulls", w, round(time.time() - t0), {k: [round(x, 3) for x in v["D"][-1]] for k, v in out.items()},
                  {k: round(v["m"][-1], 3) for k, v in out.items()})
            C.guard(ck)
            np.savez_compressed(ck, **{f"{k}_D": np.array(v["D"]) for k, v in out.items()})
    arr = {}
    for k, v in out.items():
        arr[f"{k}_D"] = np.array(v["D"])
        arr[f"{k}_m"] = np.array(v["m"])
        arr[f"{k}_p1ratio"] = np.array(v["p1ratio"])
        arr[f"{k}_members"] = np.array(v["members"])
        arr[f"{k}_corr_IS"] = np.array(v["corr_IS"])
        for c in C.CELLS:
            arr[f"{k}_boot_q05_{c}"] = np.array(bq[k][c]["q05"])
            arr[f"{k}_boot_q95_{c}"] = np.array(bq[k][c]["q95"])
    np.savez_compressed(C.guard(C.OUT / "premise_worlds.npz"), **arr)
    C.log("nulls done", round(time.time() - t0))
    return {}


# ============================================================================ assemble
def assemble() -> dict:
    from ai_trader.research.v11hrp import common as H

    b = C.load("premise_build.json")
    f = np.load(C.OUT / "premise_worlds.npz")
    A = {k: f[f"{k}_D"] for k in ("rcap", "rclus")}
    med = {k: np.median(v, axis=0) for k, v in A.items()}
    ix = {c: i for i, c in enumerate(C.CELLS)}

    def fams_of(c, which=("rcap", "rclus"), rows=None):
        out = {}
        for k in which:
            a = A[k] if rows is None else A[k][rows[k]]
            mk = np.median(a, axis=0)
            out[f"{k}_raw"] = a[:, ix[c]]
            out[f"{k}_c"] = a[:, ix[c]] - mk[ix[c]]
        return out

    placebo = {c: H.lines_of(fams_of(c)) for c in C.CELLS}
    bsz = {}
    for c in C.CELLS:
        q05 = np.r_[f[f"rcap_boot_q05_{c}"], f[f"rclus_boot_q05_{c}"]]
        q95 = np.r_[f[f"rcap_boot_q95_{c}"], f[f"rclus_boot_q95_{c}"]]
        bsz[c] = {"q05_median": float(np.median(q05)), "q95_median": float(np.median(q95)), "q95_max": float(q95.max()), "q05_min": float(q05.min())}
    exp_l = {c: {"lo": min(placebo[c]["lo"], bsz[c]["q05_median"]), "hi": max(placebo[c]["hi"], bsz[c]["q95_median"])} for c in C.CELLS}

    def fires(X, L):
        return np.array([(x[ix["IS"]] > 0) and (x[ix["IS"]] > L["IS"]["hi"]) and all(x[ix[p]] >= L[p]["lo"] for p in C.PERIODS) for x in X])

    def fires_lo(X, L):
        return X[:, ix["IS"]] < L["IS"]["lo"]

    ps = {}
    for k in A:
        o = "rclus" if k == "rcap" else "rcap"
        X = A[k] - med[k]
        half = len(X) // 2
        # held out: this family's lines from its first half, the other family and the bootstrap size -> judged on its second half
        rows = {k: np.arange(half), o: np.arange(len(A[o]))}
        Lho = {}
        for c in C.CELLS:
            pl = H.lines_of(fams_of(c, (k, o), rows))
            Lho[c] = {"lo": min(pl["lo"], bsz[c]["q05_median"]), "hi": max(pl["hi"], bsz[c]["q95_median"])}
        Lother = {}
        for c in C.CELLS:
            pl = H.lines_of(fams_of(c, (o,)))
            Lother[c] = {"lo": min(pl["lo"], bsz[c]["q05_median"]), "hi": max(pl["hi"], bsz[c]["q95_median"])}
        Lo_nb = {c: H.lines_of(fams_of(c, (o,))) for c in C.CELLS}
        se = max(bsz["IS"]["q95_median"], -bsz["IS"]["q05_median"]) / 1.645
        Xh = X[half:]
        ps[k] = {"registered_in_family": float(fires(X, exp_l).mean()),
                 "registered_heldout": float(fires(Xh, Lho).mean()),
                 "registered_heldout_contradicts": float(fires_lo(Xh, Lho).mean()),
                 "other_family_plus_boot": float(fires(X, Lother).mean()),
                 "other_family_alone": float(fires(X, Lo_nb).mean()),
                 "bootstrap_line_alone": float(np.mean(X[:, ix["IS"]] > bsz["IS"]["q95_median"])),
                 "bare_z_at_boot_se": float(np.mean(X[:, ix["IS"]] / se > 1.645)),
                 "raw_positive_D": float(np.mean(A[k][:, ix["IS"]] > 0)),
                 "raw_D_above_boot_line": float(np.mean(A[k][:, ix["IS"]] > bsz["IS"]["q95_median"]))}
    Xall = np.vstack([A[k] - med[k] for k in A])
    z = np.random.default_rng(C.SEED + 1).standard_normal(20000)
    pw = {}
    for d in EFFECTS:
        ok_is = d + Xall[:, ix["IS"]] > exp_l["IS"]["hi"]
        ok_p = np.all([d + Xall[:, ix[p]] >= exp_l[p]["lo"] for p in C.PERIODS], axis=0)
        se_is = max(bsz["IS"]["q95_median"], -bsz["IS"]["q05_median"]) / 1.645
        se_ho = max(bsz["HO"]["q95_median"], -bsz["HO"]["q05_median"]) / 1.645
        p_pl = float(np.mean(ok_is & ok_p))
        p_bt = float(np.mean(d + z * se_is > exp_l["IS"]["hi"]))
        ho_pl = float(np.mean(d + Xall[:, ix["HO"]] > exp_l["HO"]["hi"]))
        ho_bt = float(np.mean(d + z * se_ho > exp_l["HO"]["hi"]))
        pw[str(d)] = {"IS_placebo_joint": p_pl, "IS_boot_normal": p_bt, "IS": min(p_pl, p_bt), "IS_haircut": C.HAIRCUT * min(p_pl, p_bt),
                      "HO_placebo": ho_pl, "HO_boot_normal": ho_bt, "HO": min(ho_pl, ho_bt)}
    nres = {"n": {k: int(len(v)) for k, v in A.items()}, "n_boot_pairs": int(len(f["rcap_boot_q95_IS"]) + len(f["rclus_boot_q95_IS"])),
            "placebo_raw_median": {k: dict(zip(C.CELLS, v.tolist())) for k, v in med.items()},
            "placebo_lines": placebo, "boot_size": bsz, "expected_lines": exp_l, "ps1d": ps, "power": pw,
            "tau_mult": {k: {"q05": C.q(f[f"{k}_m"], 0.05), "q50": C.q(f[f"{k}_m"], 0.5), "q95": C.q(f[f"{k}_m"], 0.95)} for k in A},
            "p1_vol_ratio": {k: {"min": float(f[f"{k}_p1ratio"].min()), "max": float(f[f"{k}_p1ratio"].max())} for k in A},
            "pair_corr_IS": {k: {"median": float(np.median(f[f"{k}_corr_IS"])), "min": float(np.min(f[f"{k}_corr_IS"]))} for k in A},
            "distinct_sets": {k: int(len({tuple(sorted(r)) for r in f[f"{k}_members"].tolist()})) for k in A}}
    nres["ip1"] = {"HO_power_at_0.10": pw["0.1"]["HO"], "HO_power_at_0.20": pw["0.2"]["HO"], "later_read": pw["0.2"]["HO"] < 0.5}
    checks = dict(b["checks"])
    checks["null_families_sized"] = bool(all(np.isfinite(A[k]).all() and len(A[k]) >= N_W for k in A))
    checks["tau_refit_converged"] = all(abs(nres["p1_vol_ratio"][k]["min"] - 1) < 0.01 and abs(nres["p1_vol_ratio"][k]["max"] - 1) < 0.01 for k in A)
    checks["placebo_lines_straddle_zero"] = all(exp_l[c]["lo"] < 0 < exp_l[c]["hi"] for c in C.CELLS)
    checks["registered_rule_false_rate_le_5pct"] = all(ps[k]["registered_in_family"] <= 0.05 and ps[k]["registered_heldout"] <= 0.05 for k in ps)
    fc = C.load("premise_feed.json") if (C.OUT / "premise_feed.json").is_file() else {"ok": False}
    checks["later_feed_builds"] = bool(fc["ok"])
    out = {"version": C.VERSION, "checks": checks, "n_checks": len(checks), "n_pass": int(sum(bool(v) for v in checks.values())),
           "all_pass": all(bool(v) for v in checks.values()), "build": b, "nulls": nres, "feed": fc,
           "registered": {"official_sha16": b["rb1"]["official_sha16"], "cap": C.CAP, "target_p1_vol": b["target_p1_vol"],
                          "equity_members": b["equity_members"],
                          "placebo_lines": {c: {"lo": placebo[c]["lo"], "hi": placebo[c]["hi"]} for c in C.CELLS}}}
    C.save("premise.json", out)
    C.log("placebo lines", {c: (round(placebo[c]["lo"], 3), round(placebo[c]["hi"], 3)) for c in C.CELLS})
    C.log("expected lines", {c: (round(exp_l[c]["lo"], 3), round(exp_l[c]["hi"], 3)) for c in C.CELLS})
    C.log("ps1d", ps)
    C.log("power", pw)
    C.log("misc", nres["tau_mult"], nres["p1_vol_ratio"], nres["pair_corr_IS"], nres["distinct_sets"], nres["placebo_raw_median"])
    C.log("checks", checks, out["all_pass"])
    return out


STEPS = {"build": build, "feed": feed, "nulls": nulls, "assemble": assemble}

if __name__ == "__main__":
    for step in sys.argv[1:]:
        C.log("step", step)
        if step.startswith("nulls:"):
            nulls(int(step.split(":")[1]))
        else:
            STEPS[step]()
