"""D-XSFUT-P (the XSFUT premise; run before registration; no outcome of the three ids is computed).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xsfut.premise [step ...]

steps: build (RB-1: V11U's official stream, V11 2010-26H1, the V11SIG panel file, FUTHZ's stored XS terms from its frozen
construction; grids, date units, counts, class sizes, rank ties, XSN vs the rebuilt 12-1, the grep for printed 2005-09 XS numbers,
ledger families, the tilt's 0.50 reproduction, the sleeve machinery's WKREV reproduction), nulls (the XS term's fixed families),
calib (held-out false rates of the registered rule and of naive rules), power (IP-1, x 0.5), sleeve (the sleeve's fixed families,
costs, calibration, power), tilt (random-reweight worlds, calibration, power), assemble.

Not computed here: the real within-class (or any) XS coefficient in any cell, the real sleeve's return or Sharpe, the real tilt's
stream or D. Null families use the real target with destroyed regressors (shift, sign-flip, within-class permutation) or planted
targets; the real data's centred bootstraps are computed by xsfut.run.
"""

from __future__ import annotations

import re
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_SHIFT = 500
N_FLIP = 500
N_PERM = 500
N_PLANT = 300
N_HELD = 150
B_HELD = 200
N_POW = 100
N_SW = 200                  # sleeve worlds per family
N_RW = 100                  # tilt random-reweight worlds
B_TILT_HELD = 500
DECISIVE = ("PRE", "IS")
LEVEL_EFFECTS = (0.010, 0.0113, 0.0133, 0.017, 0.020)   # level-equivalent XS slopes (FUTHZ IS +0.017; x 2/3 = 0.0113)


def setup():
    pre, M, SIG = C.base()
    P = C.panel(pre)
    grp = P["cls"]
    X = C.ranks(P["L121"], P["live"], grp)
    return pre, M, SIG, P, grp, X


# ============================================================================ build
def futhz_xs_b(X, Yy, rows):
    """futhz.run.tsm's nested xs_b, verbatim (week fixed effects, level regressor)."""
    m = np.isfinite(X) & np.isfinite(Yy) & rows[:, None]
    cnt = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = np.where(cnt > 0, np.where(m, X, 0).sum(1) / np.maximum(cnt, 1), 0)
        ym = np.where(cnt > 0, np.where(m, Yy, 0).sum(1) / np.maximum(cnt, 1), 0)
    xt = np.where(m, X - xm[:, None], 0.0)
    yt = np.where(m, Yy - ym[:, None], 0.0)
    return float((xt * yt).sum() / (xt * xt).sum())


def build() -> dict:
    t0 = time.time()
    from ai_trader.research.v11u import common as VC

    pre, M, SIG, P, grp, X = setup()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    st = VC.stats(off)
    x10 = off.loc[C.IS0:C.IS1]
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_sha16": C.sha16_series(off),
                  "v11_IS2010_sharpe": C.sharpe_d(x10), "v11_IS2010_vol": float(x10.std(ddof=1) * C.SQ),
                  "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_0.5663"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 5e-6
    ck["rb1_sha16"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.55"] = abs(res["rb1"]["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    vp = C.ROOT / "data" / "research" / "v11sig" / "panel.npz"
    res["rb1"]["v11sig_panel_sha16"] = C.sha16_file(vp)
    ck["rb1_v11sig_panel_sha"] = res["rb1"]["v11sig_panel_sha16"] == C.RB1_PANEL_SHA16
    # FUTHZ's stored XS terms (res_tsm.json arms.xs_week_fe) from its frozen construction
    Pf = FH.weekly_panel(pre)
    Yf = FH.target(Pf["Z"])
    tdf = FH.target_dates(Pf["dates"])
    cr4 = {c: FH.in_cell(tdf, c) for c in ("IS", "P1", "P2", "P3")}
    X121f = FH.skip_regressor(Pf["Z"], 52, 4, "level")
    X52f = FH.regressor(Pf["Z"], 52, "level")
    stored = FH.load("res_tsm.json")["arms"]["xs_week_fe"]
    rep = {"52skip4": {c: futhz_xs_b(X121f, Yf, cr4[c]) for c in cr4}, "52": {c: futhz_xs_b(X52f, Yf, cr4[c]) for c in cr4}}
    diffs = {k: max(abs(rep[k][c] - stored[k][c]) for c in cr4) for k in rep}
    res["rb1"]["futhz_xs"] = {"reproduced": rep, "stored": {k: stored[k] for k in rep}, "max_abs_diff": diffs,
                              "stored_has_2005_09": any("PRE" in str(kk) for kk in stored.get("52skip4", {}))}
    ck["rb1_futhz_xs121_IS_+0.017"] = diffs["52skip4"] < 1e-12 and abs(rep["52skip4"]["IS"] - 0.0173) < 0.0001
    ck["rb1_futhz_xs52"] = diffs["52"] < 1e-12
    # the rebuilt 12-1 vs FUTHZ's skip_regressor (same weeks; FUTHZ's version keeps the last 4 weeks when one of them is missing)
    a, b = P["L121"][:, [P["names"].index(nm) for nm in Pf["names"]]], X121f
    fin = np.isfinite(a) & np.isfinite(b)
    res["panel_check"] = {"L121_vs_futhz_corr": float(np.corrcoef(a[fin], b[fin])[0, 1]), "n": int(fin.sum()),
                          "L121_vs_futhz_max_abs_diff_median": float(np.median(np.abs(a[fin] - b[fin])))}
    ck["L121_matches_futhz_12_1"] = res["panel_check"]["L121_vs_futhz_corr"] > 0.99
    # grids, date units, week counts
    d = P["d"]
    cells = P["cells"]
    res["weeks"] = {"n": int(len(d)), "first": str(d[0].date()), "last": str(d[-1].date()), "dtype": str(d.dtype),
                    "per_cell": {c: int(v.sum()) for c, v in cells.items()}}
    ck["date_units_ok"] = d[0] == pd.Timestamp("2000-01-07") and d[-1] == pd.Timestamp("2026-12-22") and len(d) == 1408
    # week counts against V11SIG's stored cell counts (its premise_build.json: the same week_cells on the same panel). The first
    # version of this check expected 860-861 IS weeks (FUTHZ's target-date cells); V11SIG's forecast-date cells with the target
    # inside the segment give 859 / 25 / 260 (fixed before any statistic; disclosed)
    vs_cells = __import__("json").loads((C.ROOT / "data" / "research" / "v11sig" / "premise_build.json").read_text(encoding="utf-8"))
    vs_cells = vs_cells["panel"]["weeks_per_cell"]
    res["weeks"]["v11sig_stored_per_cell"] = vs_cells
    ck["week_counts_equal_v11sig"] = all(res["weeks"]["per_cell"][c] == vs_cells[c] for c in vs_cells)
    # counts
    Y = P["Y"]
    used = np.isfinite(X) & np.isfinite(Y)
    live = P["live"]
    cnt = {}
    for c, rows in cells.items():
        lv = live & rows[:, None]
        uz = used & rows[:, None]
        cnt[c] = {"live_market_weeks": int(lv.sum()), "live_with_target": int((lv & np.isfinite(Y)).sum()),
                  "used_market_weeks": int(uz.sum()), "median_live": float(np.median(lv[rows].sum(1))) if rows.any() else 0.0,
                  "median_used": float(np.median(uz[rows].sum(1))) if rows.any() else 0.0,
                  "used_by_class": {k: int(uz[:, grp == k].sum()) for k in sorted(set(grp))},
                  "live_by_class": {k: int(lv[:, grp == k].sum()) for k in sorted(set(grp))}}
    res["counts"] = cnt
    # the ideation's 8,674 counts S-live market-weeks by forecast date in 2005-09 (no target-end filter); the PRE cell drops the
    # final 2009 week, whose target ends in 2010
    d_pre = np.asarray((d >= C.PRE0) & (d <= C.PRE1))
    res["pre_live_by_forecast_date"] = int((live & d_pre[:, None]).sum())
    ck["pre_live_8674"] = res["pre_live_by_forecast_date"] == 8674
    # class sizes per week (ranked set), dropped classes, ties
    A = np.where(live & np.isfinite(P["L121"]), P["L121"], np.nan)
    cs = {}
    for k in sorted(set(grp)):
        nk = np.isfinite(A[:, grp == k]).sum(1)
        cs[k] = {c: {"median": float(np.median(nk[cells[c]])), "min": int(nk[cells[c]].min()), "max": int(nk[cells[c]].max()),
                     "weeks_below_min": int(((nk > 0) & (nk < C.MIN_CLASS))[cells[c]].sum())} for c in ("PRE", "IS", "HO")}
    res["class_sizes"] = cs
    ties = 0
    for k in sorted(set(grp)):
        sub = A[:, grp == k]
        for w in range(sub.shape[0]):
            v = sub[w][np.isfinite(sub[w])]
            ties += len(v) - len(np.unique(v))
    res["rank_ties"] = int(ties)
    res["ym_live_weeks"] = int(live[:, P["names"].index("YM")].sum()) if "YM" in P["names"] else None
    ck["ym_not_live"] = res["ym_live_weeks"] in (0, None)
    res["n_clip_target"] = P["n_clip_y"]
    # XSN vs the rebuilt 12-1 (pooled IS rows, live), Pearson and per-week Spearman
    xsn = P["XSN"]
    rel = {}
    for nm, arr in (("L121", P["L121"]), ("L52", P["L52"]), ("rank_within_class", X)):
        m = live & np.isfinite(xsn) & np.isfinite(arr) & cells["IS"][:, None]
        sp = []
        for w in np.flatnonzero(cells["IS"]):
            mm = m[w]
            if mm.sum() >= 5:
                sp.append(pd.Series(xsn[w, mm]).corr(pd.Series(arr[w, mm]), method="spearman"))
        rel[nm] = {"pearson_pooled": float(np.corrcoef(xsn[m], arr[m])[0, 1]), "spearman_weekly_median": float(np.nanmedian(sp))}
    res["xsn_vs_rebuilt"] = rel
    ck["xsn_tracks_12m"] = rel["L52"]["spearman_weekly_median"] > 0.6
    # conversion: within-(week, class) slope of L121 on the rank (regressor only), PRE and IS used rows
    Lc = C.class_demeaned_level(P["L121"], live, grp)
    res["level_per_rank"] = {}
    for c in ("PRE", "IS", "HO"):
        num, den = C.fe_weekly(X, np.where(np.isfinite(Y), Lc, np.nan), cells[c], grp)
        res["level_per_rank"][c] = float(num.sum() / den.sum())
    res["rank_sd_IS"] = float(np.nanstd(np.where(used & cells["IS"][:, None], X, np.nan)))
    # grep: was any 2005-09 cross-sectional number printed?
    hits = []
    for f in ("futhz_2027-01-02.md", "futhz_premise_2027-01-02.md", "futpc_2027-01-02.md", "futpc_premise_2027-01-02.md",
              "v11sig_2027-01-02.md", "v11sig_premise_2027-01-02.md", "v11cap_2027-01-02.md", "v11cap_premise_2027-01-02.md"):
        p = C.ROOT / "research" / "reports" / f
        if not p.is_file():
            continue
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if re.search(r"2005", ln) and re.search(r"cross-section|\bXS\b|12-1|52skip4|week fixed", ln, re.I):
                hits.append(f"{f}:{i + 1}: {ln[:200]}")
    res["grep_2005_xs"] = hits
    js_hits = []
    for prog in ("futhz", "futpc", "v11sig", "v11cap"):
        for p in (C.ROOT / "data" / "research" / prog).glob("*.json"):
            t = p.read_text(encoding="utf-8")
            if re.search(r'"(xs|XS)[^"]*"\s*:\s*\{[^{}]*"PRE"', t):
                js_hits.append(p.name)
    res["grep_json_xs_pre"] = js_hits
    # the stored XS terms have no 2005-09 cell and no programme JSON holds an XS block with a PRE cell; the report lines that
    # mention 2005 next to an XS word are listed for a human read in the premise report (grep_2005_xs)
    ck["no_printed_2005_09_xs"] = (not res["rb1"]["futhz_xs"]["stored_has_2005_09"]) and not js_hits
    # families and trial counts
    res["families"] = {"V11U": C.ledger_family("V11U"), "DESKAUD": C.ledger_family("DESKAUD")}
    res["n_trials"] = {"TREND": C.n_trials("TREND"), "PROGRAM": C.n_trials("PROGRAM")}
    ck["family_v11u_trend"] = res["families"]["V11U"] == "TREND"
    # the tilt's 0.50 reproduction
    S50 = C.signals_w(pre, M, 0.5)
    fs = np.isfinite(S50) | np.isfinite(SIG)
    res["rb1"]["tilt_050_signal_max_abs_diff"] = float(np.nanmax(np.abs(np.where(fs, np.nan_to_num(S50) - np.nan_to_num(SIG), 0.0))))
    o50 = F.simulate(pre, M, SIGNAL=S50)["net"]
    res["rb1"]["tilt_050_stream_max_abs_diff"] = float((o50 - off).abs().max())
    ck["tilt_050_reproduces_v11"] = res["rb1"]["tilt_050_signal_max_abs_diff"] == 0.0 and res["rb1"]["tilt_050_stream_max_abs_diff"] < 1e-15
    # the sleeve machinery: xs_book with Wt = sig / sqrt(n) reproduces FUTHZ's WKREV book exactly
    from ai_trader.research.futhz import premise as FP

    sig = FP.wk_signal(Pf)
    ann = Pf["SD"] * 16.0
    okk = np.isfinite(sig) & (sig != 0) & np.isfinite(ann) & (ann > 0)
    n = okk.sum(1)
    Wt = np.where(okk, sig / np.sqrt(np.maximum(n, 1))[:, None], 0.0)
    a1 = C.xs_book(Pf, Wt)["net"]
    a2 = FH.wkrev_book(Pf, sig)["net"]
    res["rb1"]["sleeve_machinery_vs_wkrev_max_abs_diff"] = float((a1 - a2).abs().max())
    ck["sleeve_machinery_reproduces_wkrev"] = res["rb1"]["sleeve_machinery_vs_wkrev_max_abs_diff"] < 1e-12
    st_ = pd.read_parquet(C.ROOT / "data" / "research" / "futhz" / "wkrev_stream.parquet")["net"]
    jj = pd.concat([a2, st_], axis=1, join="inner").dropna()
    res["rb1"]["wkrev_vs_stored_max_abs_diff"] = float((jj.iloc[:, 0] - jj.iloc[:, 1]).abs().max())
    ck["wkrev_stored_equal"] = res["rb1"]["wkrev_vs_stored_max_abs_diff"] < 1e-12
    res["secs"] = round(time.time() - t0, 1)
    C.save("premise_build.json", res)
    C.log("build", res["checks"])
    return res


# ============================================================================ fixed null families (MEC-FUT-XS121-CLS)
def nulls() -> dict:
    t0 = time.time()
    pre, M, SIG, P, grp, X = setup()
    Y = P["Y"]
    cells = P["cells"]
    W = len(P["d"])
    k_is = C.load("premise_build.json")["level_per_rank"]["IS"]
    beta = k_is * 0.0113
    rng = np.random.default_rng(C.SEED)
    arr = {f"{f}|{c}": [] for f in ("shift", "flip", "perm", "planted") for c in C.XCELLS}
    for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_SHIFT):
        Xs = C.shifted_ranks(P["L121"], P["live"], grp, int(s))
        for c in C.XCELLS:
            arr[f"shift|{c}"].append(C.fe_b(Xs, Y, cells[c], grp))
    Sg = C.block_signs(W, N_FLIP, rng)
    for j in range(N_FLIP):
        Xf = X * Sg[j][:, None]
        for c in C.XCELLS:
            arr[f"flip|{c}"].append(C.fe_b(Xf, Y, cells[c], grp))
    for _ in range(N_PERM):
        Xp = C.perm_within(X, grp, rng)
        for c in C.XCELLS:
            arr[f"perm|{c}"].append(C.fe_b(Xp, Y, cells[c], grp))
    nl = W - C.live_start(Y)
    for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, N_PLANT):
        Yp = C.planted_Y(X, Y, int(s), beta)
        for c in C.XCELLS:
            arr[f"planted|{c}"].append(C.fe_b(X, Yp, cells[c], grp))
    arr = {k: np.asarray(v, float) for k, v in arr.items()}
    np.savez_compressed(C.guard(C.OUT / "nulls.npz"), **arr)
    summ = {k: {"q05": C.q(v - (np.nanmedian(v) if k.startswith("planted") else 0), 0.05),
                "q95": C.q(v - (np.nanmedian(v) if k.startswith("planted") else 0), 0.95), "median": float(np.nanmedian(v))}
            for k, v in arr.items()}
    out = {"n": {"shift": N_SHIFT, "flip": N_FLIP, "perm": N_PERM, "planted": N_PLANT}, "planted_beta_rank": beta,
           "summary": summ, "secs": round(time.time() - t0, 1)}
    C.save("premise_nulls.json", out)
    C.log("nulls", out["secs"])
    return out


CEN = {"planted", "wboot", "mboot"}


def fixed(arr: dict, c: str, exclude: tuple = ()) -> dict:
    return {f: arr[f"{f}|{c}"] for f in ("shift", "flip", "perm", "planted") if f not in exclude}


def cell_lines(Xw, Yw, c, cells, grp, arr, rng, B, exclude=()) -> tuple:
    b = C.fe_b(Xw, Yw, cells[c], grp)
    fams = fixed(arr, c, exclude) | {"wboot": C.week_boot(Xw, Yw, cells[c], grp, B, rng),
                                     "mboot": C.market_boot(Xw, Yw, cells[c], grp, B, rng)}
    lo, hi, per = C.lines_from(fams, CEN)
    return b, (lo, hi), per, fams


def world(Xw, Yw, cells, grp, arr, rng, B, exclude=(), ho=False) -> dict:
    out = {}
    for c in DECISIVE + (("HO",) if ho else ()):
        b, L, _, _ = cell_lines(Xw, Yw, c, cells, grp, arr, rng, B, exclude)
        out[c] = (b, L)
    out["v"] = C.xs_rule(out["PRE"][0], out["IS"][0], out["PRE"][1], out["IS"][1])
    # naive diagnostics (no lines): OLS t > 1.645 and DK t > 1.645 in both decisive cells
    dg = {c: C.fe_diag(Xw, Yw, cells[c], grp) for c in DECISIVE}
    out["naive_ols"] = all(dg[c]["t_ols"] > 1.645 for c in DECISIVE)
    out["naive_dk"] = all(dg[c]["t_dk"] > 1.645 for c in DECISIVE)
    out["naive_ols_pre"] = dg["PRE"]["t_ols"] > 1.645
    out["cond_pre"] = out["PRE"][0] > out["PRE"][1][1]
    out["cond_is"] = out["IS"][0] > out["IS"][1][1]
    out["cond_pre_lo"] = out["PRE"][0] < out["PRE"][1][0]
    return out


def rates(ws: list[dict]) -> dict:
    n = len(ws)
    f = lambda k: float(np.mean([bool(w[k]) for w in ws]))
    return {"n": n, "false_support": float(np.mean([w["v"] == "supports" for w in ws])),
            "false_contradict": float(np.mean([w["v"] == "contradicts" for w in ws])),
            "cond_pre_hi": f("cond_pre"), "cond_is_hi": f("cond_is"), "cond_pre_lo": f("cond_pre_lo"),
            "naive_ols_both": f("naive_ols"), "naive_dk_both": f("naive_dk"), "naive_ols_pre": f("naive_ols_pre")}


def calib() -> dict:
    t0 = time.time()
    pre, M, SIG, P, grp, X = setup()
    Y = P["Y"]
    cells = P["cells"]
    W = len(P["d"])
    arr = dict(np.load(C.OUT / "nulls.npz"))
    rng = np.random.default_rng(C.SEED + 11)
    out = {}
    ws = [world(C.shifted_ranks(P["L121"], P["live"], grp, int(s)), Y, cells, grp, arr, rng, B_HELD, ("shift",))
          for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_HELD)]
    out["shift_worlds"] = rates(ws)
    C.log("calib shift", out["shift_worlds"], round(time.time() - t0))
    Sg = C.block_signs(W, N_HELD, rng)
    ws = [world(X * Sg[j][:, None], Y, cells, grp, arr, rng, B_HELD, ("flip",)) for j in range(N_HELD)]
    out["flip_worlds"] = rates(ws)
    C.log("calib flip", out["flip_worlds"], round(time.time() - t0))
    ws = [world(C.perm_within(X, grp, rng), Y, cells, grp, arr, rng, B_HELD, ("perm",)) for _ in range(N_HELD)]
    out["perm_worlds"] = rates(ws)
    C.log("calib perm", out["perm_worlds"], round(time.time() - t0))
    out["max_false_support"] = max(out[k]["false_support"] for k in ("shift_worlds", "flip_worlds", "perm_worlds"))
    out["max_false_contradict"] = max(out[k]["false_contradict"] for k in ("shift_worlds", "flip_worlds", "perm_worlds"))
    out["max_single_condition"] = max(max(out[k]["cond_pre_hi"], out[k]["cond_is_hi"]) for k in ("shift_worlds", "flip_worlds", "perm_worlds"))
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_calib.json", out)
    return out


def power() -> dict:
    t0 = time.time()
    pre, M, SIG, P, grp, X = setup()
    Y = P["Y"]
    cells = P["cells"]
    W = len(P["d"])
    arr = dict(np.load(C.OUT / "nulls.npz"))
    k_is = C.load("premise_build.json")["level_per_rank"]["IS"]
    rng = np.random.default_rng(C.SEED + 22)
    out = {"k_level_per_rank_IS": k_is}
    for e in LEVEL_EFFECTS:
        beta = k_is * e
        ws = []
        for s in rng.integers(C.MIN_SHIFT_W, W - C.live_start(Y) - C.MIN_SHIFT_W, N_POW):
            ws.append(world(X, C.planted_Y(X, Y, int(s), beta), cells, grp, arr, rng, B_HELD, ho=True))
        sup = float(np.mean([w["v"] == "supports" for w in ws]))
        out[f"level{e}"] = {"beta_rank": beta, "rule_support": sup, "rule_support_haircut": C.HAIRCUT * sup,
                            "cond_pre": float(np.mean([w["cond_pre"] for w in ws])), "cond_is": float(np.mean([w["cond_is"] for w in ws])),
                            "ho_support": float(np.mean([w["HO"][0] > w["HO"][1][1] for w in ws])),
                            "ho_support_haircut": C.HAIRCUT * float(np.mean([w["HO"][0] > w["HO"][1][1] for w in ws])),
                            "median_lines": {c: [float(np.median([w[c][1][0] for w in ws])), float(np.median([w[c][1][1] for w in ws]))]
                                             for c in ("PRE", "IS", "HO")}}
        C.log("power", e, out[f"level{e}"]["rule_support"], out[f"level{e}"]["ho_support"], round(time.time() - t0))
    out["note"] = ("planted y* = beta x_rank + the real target panel circularly shifted (common s >= 52 weeks); beta = k x the "
                   "level-equivalent slope, k = the within-(week, class) slope of the 12-1 level on its rank (IS); the registered "
                   "rule with the fixed families and the world's own week / market bootstraps (200); x DCHK22 0.5")
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_power.json", out)
    return out


# ============================================================================ DIR-FUT-XSSLV
def sleeve_world(P, Lv, grp, cost_mult=1.0, every=1) -> dict:
    Wt = C.sleeve_weights(Lv, P["live"], grp, P["SD"] * 16.0)
    bk = C.xs_book(P, Wt, cost_mult=cost_mult, every=every)
    return bk


SLEEVE_Q = (0.05, 0.95)


def sleeve_fams(S_fams: dict, boot: dict, c: str) -> tuple[dict, set]:
    """PREMISE FIX (disclosed): each fixed sleeve family enters raw AND centred on its own median (no-signal books pay costs, so
    the raw families sit below zero and a raw-only line was miscalibrated: 6 % false support in held-out shift worlds, 19 % false
    contradiction in held-out block-permutation worlds); the real book's week-block bootstrap is centred."""
    fams = {}
    for f, v in S_fams.items():
        a = np.asarray(v[c], float)
        fams[f] = a
        fams[f + "_c"] = a
    fams["boot"] = boot[c]
    return fams, {"boot"} | {f + "_c" for f in S_fams}


def lines_q(fams: dict, centred: set, qs=SLEEVE_Q) -> tuple[float, float]:
    lo, hi = np.inf, -np.inf
    for k, v in fams.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        if k in centred:
            v = v - np.median(v)
        lo, hi = min(lo, float(np.quantile(v, qs[0]))), max(hi, float(np.quantile(v, qs[1])))
    return lo, hi


def sleeve_lines(S_fams: dict, boot: dict, cells=C.SCELLS, qs=SLEEVE_Q) -> dict:
    L = {}
    for c in cells:
        fams, cen = sleeve_fams(S_fams, boot, c)
        L[c] = lines_q(fams, cen, qs)
    return L


def boot_cells(net: pd.Series, rng, B: int) -> dict:
    x = net.dropna()
    return {c: C.boot_sharpe_centred(x[C.s_cell(x.index, c)].to_numpy(), B, rng) for c in C.SCELLS}


def sleeve() -> dict:
    t0 = time.time()
    pre, M, SIG, P, grp, X = setup()
    W = len(P["d"])
    rng = np.random.default_rng(C.SEED + 33)
    fam = {"shift": {c: [] for c in C.SCELLS}, "bperm": {c: [] for c in C.SCELLS}}
    nets = {"shift": [], "bperm": []}
    turn = {"shift": [], "bperm": []}
    for f in fam:
        for j in range(N_SW):
            Lv = (np.roll(P["L121"], int(rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W)), axis=0) if f == "shift"
                  else C.block_perm_level(P["L121"], grp, rng))
            bk = sleeve_world(P, Lv, grp)
            S = C.sleeve_sharpes(bk["net"])
            for c in C.SCELLS:
                fam[f][c].append(S[c])
            nets[f].append(bk["net"])
            turn[f].append(float(bk["turnover"][C.s_cell(bk["turnover"].index, "ISS")].mean()))
        C.log("sleeve fam", f, round(time.time() - t0))
    np.savez_compressed(C.guard(C.OUT / "sleeve_nulls.npz"), **{f"{f}|{c}": np.asarray(fam[f][c], float) for f in fam for c in C.SCELLS})
    # the real sleeve's costs and turnover (positions only; no return statistic is computed or saved)
    bk = sleeve_world(P, P["L121"], grp)
    isw = C.s_cell(bk["cost"].index, "ISS")
    cost_y = float(np.nanmean(bk["cost"].to_numpy()[isw]) * 52)
    turn_real = float(bk["turnover"][isw].mean())
    nact = bk["n"][isw]
    out = {"n": N_SW, "cost_per_year_ISS": cost_y, "turnover_weekly_mean_ISS": turn_real,
           "turnover_worlds_median": {f: float(np.median(v)) for f, v in turn.items()},
           "markets_held_median_ISS": float(np.median(nact)),
           "summary": {f: {c: [C.q(fam[f][c], 0.05), C.q(fam[f][c], 0.5), C.q(fam[f][c], 0.95)] for c in C.SCELLS} for f in fam}}
    # calibration: held-out worlds of each family vs the other family + their own centred bootstrap. Variants: the first
    # version (raw families only, q05 / q95) and the fix (raw + centred families) at q05 / q95, then q02.5 / q97.5; the registered
    # variant is the first fix variant whose false support and contradiction are both <= 5 % in both held-out families.
    boots = {f: [boot_cells(nets[f][j], rng, B_HELD) for j in range(min(100, N_SW))] for f in fam}
    variants = {"raw_q05": None, "rawcen_q05": (0.05, 0.95), "rawcen_q025": (0.025, 0.975)}
    held = {}
    for vn, qs in variants.items():
        held[vn] = {}
        for f, other in (("shift", "bperm"), ("bperm", "shift")):
            vs = []
            for j in range(min(100, N_SW)):
                S = {c: fam[f][c][j] for c in C.SCELLS}
                if qs is None:
                    L = {c: C.lines_from({other: np.asarray(fam[other][c]), "boot": boots[f][j][c]}, {"boot"})[:2] for c in C.SCELLS}
                else:
                    L = sleeve_lines({other: fam[other]}, boots[f][j], qs=qs)
                vs.append(C.sleeve_rule(S, L))
            held[vn][f] = {"false_support": float(np.mean([v == "supports" for v in vs])),
                           "false_contradict": float(np.mean([v == "contradicts" for v in vs]))}
    # leave-one-world-out (the registered line's own construction: both families present, the held-out world removed from its
    # own family; its own bootstrap). PREMISE FIX 2 (disclosed): leave-family-out contradiction stays at 12 % even at q02.5 /
    # q97.5 because block-permutation worlds pay about 16 % more turnover than shift worlds (2.34 vs 2.01 x NAV a week), so a
    # held-out bperm world sits below the shift family's lower line; the contradiction criterion is therefore calibrated
    # leave-one-world-out, the support criterion on both designs.
    loo = {}
    for vn, qs in variants.items():
        if qs is None:
            continue
        loo[vn] = {}
        for f in fam:
            vs = []
            for j in range(min(100, N_SW)):
                S = {c: fam[f][c][j] for c in C.SCELLS}
                fams_j = {g: ({c: np.delete(np.asarray(fam[g][c]), j) for c in C.SCELLS} if g == f else fam[g]) for g in fam}
                vs.append(C.sleeve_rule(S, sleeve_lines(fams_j, boots[f][j], qs=qs)))
            loo[vn][f] = {"false_support": float(np.mean([v == "supports" for v in vs])),
                          "false_contradict": float(np.mean([v == "contradicts" for v in vs]))}
    out["calib_loo"] = loo
    ok = lambda vn: (all(r["false_support"] <= 0.05 for r in held[vn].values())
                     and all(max(r["false_support"], r["false_contradict"]) <= 0.05 for r in loo[vn].values()))
    chosen = next((vn for vn in ("rawcen_q05", "rawcen_q025") if ok(vn)), None)
    out["calib_variants"] = held
    out["registered_variant"] = chosen
    out["registered_q"] = list(variants[chosen]) if chosen else None
    out["calib"] = held[chosen] if chosen else held["rawcen_q025"]
    qs_reg = tuple(variants[chosen]) if chosen else (0.025, 0.975)
    # naive rule: S_ISS > 0 and iid t (S x sqrt(years)) > 1.645
    yrs = float(C.s_cell(P["dates"], "ISS").sum()) / 52.0
    out["naive_false_support"] = {f: float(np.mean([s * np.sqrt(yrs) > 1.645 for s in fam[f]["ISS"]])) for f in fam}
    # power: a block-permutation (no-signal, turnover-matched, cost-paying) world's net stream plus a constant weekly drift of
    # delta x its ISS weekly sd / sqrt(52): a population Sharpe delta above the no-signal book (its own sampling noise kept)
    pw = {}
    for dlt in (0.2, 0.3, 0.4, 0.5):
        vs, vho = [], []
        for j in range(min(100, N_SW)):
            x = nets["bperm"][j].copy()
            xi = x[C.s_cell(x.index, "ISS")].dropna()
            sd = xi.std(ddof=1)
            x = x + dlt / np.sqrt(52.0) * sd
            S = C.sleeve_sharpes(x)
            others = {"shift": fam["shift"], "bperm": {c: np.delete(np.asarray(fam["bperm"][c]), j) for c in C.SCELLS}}
            L = sleeve_lines(others, boot_cells(x, rng, B_HELD), qs=qs_reg)
            vs.append(C.sleeve_rule(S, L) == "supports")
            vho.append(S["HO"] > 0 and S["HO"] > L["HO"][1])
        pw[str(dlt)] = {"rule_support": float(np.mean(vs)), "ho_support": float(np.mean(vho))}
    out["power"] = pw
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_sleeve.json", out)
    C.log("sleeve", {k: out[k] for k in ("cost_per_year_ISS", "calib", "power")})
    return out


# ============================================================================ OVL-V11-XSTILT
def tilt_lines(c: str, rw: np.ndarray, rw75: np.ndarray, rcap: np.ndarray, bs: np.ndarray) -> tuple[float, float]:
    """The tilt's line: widest q05 / q95 over the random-reweight worlds centred on V11's blend (raw), the turnover-matched
    random-reweight worlds (XS share 0.75 on average; centred on their own median), V11CAP's random caps (raw) and the pair's
    centred bootstrap."""
    lo, hi, _ = C.lines_from({"rw": rw, "rw75_c": rw75, "rcap": rcap, "boot": bs}, {"rw75_c", "boot"})
    return lo, hi


def tilt() -> dict:
    """PREMISE FIX (disclosed): the first version's only random family (w_k = 0.50 +- 0.25 per market) was NOT matched in
    turnover (signal turnover 0.437 vs the tilt's 0.533 and V11's 0.440); a second family w_k = 0.75 +- 0.25 per market (mean XS
    share 0.75, turnover-matched; checked here) enters centred on its median."""
    t0 = time.time()
    pre, M, SIG = C.base()
    K = len(pre.names)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    rng = np.random.default_rng(C.SEED + 44)
    cells = ("IS", "P1", "P2", "P3", "HO")
    S_t = C.signals_w(pre, M, C.XS_TILT)
    dS_t = float(np.nanmean(np.abs(np.diff(S_t, axis=0))))
    D, streams, dsig = {}, {}, {}
    for fam, centre in (("rw", 0.5), ("rw75", 0.75)):
        D[fam] = {c: [] for c in cells}
        streams[fam], dsig[fam] = [], []
        for j in range(N_RW):
            w = centre + C.RW_DELTA * rng.choice([-1.0, 1.0], size=K)
            Sw = C.signals_w(pre, M, w)
            x = F.simulate(pre, M, SIGNAL=Sw)["net"]
            dc = C.d_cells(x, off, cells)
            for c in cells:
                D[fam][c].append(dc[c])
            streams[fam].append(x)
            dsig[fam].append(float(np.nanmean(np.abs(np.diff(Sw, axis=0)))))
        D[fam] = {c: np.asarray(v, float) for c, v in D[fam].items()}
        C.log("tilt", fam, round(time.time() - t0))
    np.savez_compressed(C.guard(C.OUT / "tilt_nulls.npz"), **{f"{fam}|{c}": D[fam][c] for fam in D for c in cells})
    rc = np.load(C.ROOT / "data" / "research" / "v11cap" / "premise_worlds.npz")
    rcap = {c: rc["rcap_D"][:, i] for i, c in enumerate(cells)}
    out = {"n_rw": N_RW,
           "signal_turnover": {"tilt": dS_t, "v11": float(np.nanmean(np.abs(np.diff(SIG, axis=0)))),
                               **{f"{fam}_median": float(np.median(dsig[fam])) for fam in dsig},
                               **{f"{fam}_q05_q95": [C.q(dsig[fam], 0.05), C.q(dsig[fam], 0.95)] for fam in dsig}},
           "summary": {fam: {c: [C.q(D[fam][c], 0.05), C.q(D[fam][c], 0.5), C.q(D[fam][c], 0.95)] for c in cells} for fam in D},
           "rcap_summary": {c: [C.q(rcap[c], 0.05), C.q(rcap[c], 0.5), C.q(rcap[c], 0.95)] for c in cells}}
    out["turnover_matched"] = abs(out["signal_turnover"]["rw75_median"] / dS_t - 1.0) < 0.05
    # each world's centred pair bootstrap (IS, HO), reused by calibration and power
    bsd = {fam: [{c: C.pair_boot(streams[fam][j], off, c, 300, rng) for c in ("IS", "HO")} for j in range(N_RW)] for fam in D}
    C.log("tilt boots", round(time.time() - t0))
    # calibration (leave-one-out): a held-out rw world's raw D; a held-out rw75 world's D centred on the rw75 median (the
    # turnover-matched no-value location 0)
    cal = {}
    for fam in D:
        vs, vho = [], []
        for j in range(N_RW):
            r = {}
            for c in ("IS", "HO"):
                rw = np.delete(D["rw"][c], j) if fam == "rw" else D["rw"][c]
                r75 = np.delete(D["rw75"][c], j) if fam == "rw75" else D["rw75"][c]
                val = D[fam][c][j] - (np.median(D["rw75"][c]) if fam == "rw75" else 0.0)
                lo, hi = tilt_lines(c, rw, r75, rcap[c], bsd[fam][j][c])
                r[c] = (val, lo, hi)
            vs.append("supports" if r["IS"][0] > r["IS"][2] else ("contradicts" if r["IS"][0] < r["IS"][1] else "inconclusive"))
            vho.append(r["HO"][0] > r["HO"][2])
        cal[fam] = {"false_support": float(np.mean([v == "supports" for v in vs])),
                    "false_contradict": float(np.mean([v == "contradicts" for v in vs])), "ho_false_support": float(np.mean(vho))}
    cal["false_support"] = max(cal[f]["false_support"] for f in D)
    cal["false_contradict"] = max(cal[f]["false_contradict"] for f in D)
    cal["naive_D_gt_0_rw"] = float(np.mean(D["rw"]["IS"] > 0))
    cal["naive_D_gt_0_rw75"] = float(np.mean(D["rw75"]["IS"] > 0))
    out["calib"] = cal
    # power: a turnover-matched world's centred D plus delta against its leave-one-out lines
    pw = {}
    for dlt in (0.02, 0.05, 0.10):
        hit, hho = [], []
        for j in range(N_RW):
            for c, acc in (("IS", hit), ("HO", hho)):
                val = D["rw75"][c][j] - np.median(D["rw75"][c]) + dlt
                lo, hi = tilt_lines(c, D["rw"][c], np.delete(D["rw75"][c], j), rcap[c], bsd["rw75"][j][c])
                acc.append(val > hi)
        pw[str(dlt)] = {"is_support": float(np.mean(hit)), "ho_support": float(np.mean(hho))}
    out["power"] = pw
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_tilt.json", out)
    C.log("tilt", {k: out[k] for k in ("calib", "power", "signal_turnover", "turnover_matched")})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    b = C.load("premise_build.json")
    cal = C.load("premise_calib.json")
    pw = C.load("premise_power.json")
    sl = C.load("premise_sleeve.json")
    tl = C.load("premise_tilt.json")
    checks = dict(b["checks"])
    checks["xs_rule_false_support_le_5pct"] = cal["max_false_support"] <= 0.05
    checks["xs_rule_false_contradict_le_5pct"] = cal["max_false_contradict"] <= 0.05
    checks["sleeve_rule_calibrated_le_5pct"] = sl["registered_variant"] is not None
    checks["tilt_rule_false_support_le_5pct"] = tl["calib"]["false_support"] <= 0.05
    checks["tilt_rule_false_contradict_le_5pct"] = tl["calib"]["false_contradict"] <= 0.05
    checks["tilt_family_turnover_matched"] = bool(tl["turnover_matched"])
    out = {"version": C.VERSION, "checks": checks, "n_checks": len(checks), "n_pass": int(sum(bool(v) for v in checks.values())),
           "all_pass": all(bool(v) for v in checks.values()), "build": b, "calib": cal, "power": pw, "sleeve": sl, "tilt": tl}
    C.save("premise.json", out)
    C.log("assemble", out["n_pass"], "/", out["n_checks"], [k for k, v in checks.items() if not v])
    return out


STEPS = {"build": build, "nulls": nulls, "calib": calib, "power": power, "sleeve": sleeve, "tilt": tilt, "assemble": assemble}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STEPS)):
        STEPS[s]()
