"""FUTHZ run (frozen at the premise commit): MEC-FUT-TSMTERM, OVL-V11-SPEEDTILT, DIR-FUT-WKREV with their registered rules.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futhz.run [tsm|tilt|wkrev|multi ...]

Gate: premise.json all_pass. Lines: the premise's fixed families (data/research/futhz/nulls.npz, wkrev_nulls.npz, tilt_placebo.npz)
plus the real data's centred bootstraps computed here (week-block and market-block for the lag regression; the weekly book's
week-block bootstrap; the tilt pair's stationary bootstrap of daily pairs, mean block 65 sessions).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

B = C.N_BOOT
CEN = {"planted", "wboot", "mboot"}
ALLC = ("IS", "P1", "P2", "P3", "HO", "PRE")


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"FUTHZ: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    return pr


def _seg_verdict(v: str) -> str:
    return v


# ============================================================================ MEC-FUT-TSMTERM
def tsm() -> dict:
    t0 = time.time()
    gate()
    pre, M, SIG = C.base()
    P = C.weekly_panel(pre)
    Y = C.target(P["Z"])
    td = C.target_dates(P["dates"])
    W = len(P["dates"])
    cellrows = {c: C.in_cell(td, c) for c in ALLC}
    Xs = {L: C.regressor(P["Z"], L, "sign") for L in C.LAGS}
    arr = dict(np.load(C.OUT / "nulls.npz"))
    rng = np.random.default_rng(C.SEED + 100)
    b = {L: {c: C.fe_b(Xs[L], Y, cellrows[c]) for c in ALLC} for L in C.LAGS}
    boots = {L: {c: {"wboot": C.week_boot(Xs[L], Y, cellrows[c], B, rng), "mboot": C.market_boot(Xs[L], Y, cellrows[c], B, rng)}
                 for c in ALLC} for L in C.LAGS}
    lines, pv, perfam = {}, {}, {}
    for L in C.LAGS:
        lines[L], pv[L], perfam[L] = {}, {}, {}
        for c in ALLC:
            fams = {nm: arr[f"{nm}|{L}|{c}"] for nm in ("shift", "flip", "planted")} | boots[L][c]
            lo, hi, per = C.lines_from(fams, CEN)
            lines[L][c] = (lo, hi)
            perfam[L][c] = per
            pv[L][c] = {"pos": C.tail_p(b[L][c], fams, CEN, "pos"), "neg": C.tail_p(b[L][c], fams, CEN, "neg")}
    v = C.tsm_verdict(b, lines, pv)
    # HO (descriptive; 26 weeks): the same conditions in the single HO cell
    ho_cond = {L: bool((b[L]["HO"] > lines[L]["HO"][1]) if L in C.SLOW else (b[L]["HO"] < lines[L]["HO"][0])) for L in C.TEST_LAGS}
    ho_fast_up = bool(b[1]["HO"] > lines[1]["HO"][1] and b[4]["HO"] > lines[4]["HO"][1])
    ho_v = "supports" if all(ho_cond.values()) else ("contradicts" if ho_fast_up else "inconclusive")
    diag = {L: {c: C.fe_diag(Xs[L], Y, cellrows[c]) for c in ALLC} for L in C.LAGS}
    # horizon aggregates (pre-registered descriptive): slow = (b26 + b52) / 2, fast = (b1 + b4) / 2, with the shift / flip families
    # aggregated draw by draw (same draws across lags)
    agg = {}
    for nm, ls in (("slow", C.SLOW), ("fast", C.FAST)):
        agg[nm] = {}
        for c in ALLC:
            val = float(np.mean([b[L][c] for L in ls]))
            fam = {f: np.mean([arr[f"{f}|{L}|{c}"] for L in ls], axis=0) for f in ("shift", "flip")}
            lo, hi, _ = C.lines_from(fam, set())
            agg[nm][c] = {"value": val, "lo": lo, "hi": hi}
    # arms
    arms = {}
    shifts = rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200)
    cr4 = {c: cellrows[c] for c in ("IS", "P1", "P2", "P3")}
    Xl = {L: C.regressor(P["Z"], L, "level") for L in C.LAGS}
    shl = C.shift_family(Xl, Y, cr4, shifts)
    arms["level"] = {str(L): {c: {"b": C.fe_b(Xl[L], Y, cr4[c]), "lo": C.q(shl[L][c], 0.05), "hi": C.q(shl[L][c], 0.95)} for c in cr4}
                     for L in C.LAGS}
    arms["per_class_IS"] = {}
    for k in sorted(set(P["cls"])):
        cm = P["cls"] == k
        Yk = np.where(cm[None, :], Y, np.nan)
        shk = C.shift_family(Xs, Yk, {"IS": cellrows["IS"]}, shifts[:100])
        arms["per_class_IS"][k] = {str(L): {"b": C.fe_b(Xs[L], Yk, cellrows["IS"]), "lo": C.q(shk[L]["IS"], 0.05),
                                            "hi": C.q(shk[L]["IS"], 0.95)} for L in C.LAGS}
    # raw log-return slopes (units arm): raw weekly log return on the raw cumulative log return (level), FE; diagnostic DK t
    R = P["R"]
    Yr = C.target(R)
    fin = np.isfinite(R)
    cz = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(np.where(fin, R, 0.0), axis=0)])
    arms["raw_log_slopes"] = {}
    for L in C.LAGS:
        Xr = np.full(R.shape, np.nan)
        Xr[L - 1:] = cz[L:] - cz[:-L]
        Xr = np.where(np.isfinite(C.regressor(P["Z"], L, "sign")), Xr, np.nan)
        arms["raw_log_slopes"][str(L)] = {c: C.fe_diag(Xr, Yr, cr4[c]) for c in cr4}
    # cross-sectional (week fixed effects) term structure, level regressors + 12-1 (52 skip 4)
    def xs_b(X, Yy, rows):
        m = np.isfinite(X) & np.isfinite(Yy) & rows[:, None]
        cnt = m.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            xm = np.where(cnt > 0, np.where(m, X, 0).sum(1) / np.maximum(cnt, 1), 0)
            ym = np.where(cnt > 0, np.where(m, Yy, 0).sum(1) / np.maximum(cnt, 1), 0)
        xt = np.where(m, X - xm[:, None], 0.0)
        yt = np.where(m, Yy - ym[:, None], 0.0)
        return float((xt * yt).sum() / (xt * xt).sum())
    X121 = C.skip_regressor(P["Z"], 52, 4, "level")
    arms["xs_week_fe"] = {**{str(L): {c: xs_b(Xl[L], Y, cr4[c]) for c in cr4} for L in C.LAGS},
                          "52skip4": {c: xs_b(X121, Y, cr4[c]) for c in cr4}}
    shx = {c: [xs_b(np.roll(X121, int(s), axis=0), Y, cr4[c]) for s in shifts[:100]] for c in cr4}
    arms["xs_week_fe"]["52skip4_shift_lines"] = {c: [C.q(v_, 0.05), C.q(v_, 0.95)] for c, v_ in shx.items()}
    X121s = C.skip_regressor(P["Z"], 52, 4, "sign")
    arms["ts_52skip4_sign"] = {c: C.fe_b(X121s, Y, cr4[c]) for c in cr4}
    # 2005-09 (PRE) with the fixed families + its bootstraps
    arms["pre_2005_09"] = {str(L): {"b": b[L]["PRE"], "lo": lines[L]["PRE"][0], "hi": lines[L]["PRE"][1]} for L in C.LAGS}
    # long arm: cotx 29 tickers 1988-2009 (own EWM vol, span 60, known at the week's start)
    arms["long_cotx_1988_2009"] = long_arm(rng)
    res = {"b": {str(L): b[L] for L in C.LAGS}, "lines": {str(L): {c: list(lines[L][c]) for c in ALLC} for L in C.LAGS},
           "per_family": {str(L): {c: {k: list(v_) for k, v_ in perfam[L][c].items()} for c in ALLC} for L in C.LAGS},
           "p": {str(L): pv[L] for L in C.LAGS},
           "rule": {"verdict": v["verdict"], "conditions": {c: {str(L): bool(x) for L, x in d.items()} for c, d in v["conditions"].items()},
                    "per_lag_p": {str(L): x for L, x in v["per_lag_p"].items()}, "holm": {str(L): x for L, x in v["holm"].items()},
                    "all_line_conditions": v["all_line_conditions"], "holm_ok": v["holm_ok"], "fast_up_periods": v["fast_up_periods"]},
           "ho": {"verdict": ho_v, "conditions": {str(L): x for L, x in ho_cond.items()}},
           "diag": {str(L): diag[L] for L in C.LAGS}, "aggregates": agg, "arms": arms,
           "verdicts": {"llm_in_sample": v["verdict"], "clean_holdout": ho_v}, "secs": round(time.time() - t0, 1)}
    C.save("res_tsm.json", res)
    C.log("tsm", res["verdicts"], {L: {c: round(b[L][c], 4) for c in ("IS", "P1", "P2", "P3", "HO")} for L in C.LAGS})
    return res


def long_arm(rng) -> dict:
    r = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "daily_r.parquet")
    r.index = pd.to_datetime(r.index)
    r = r[(r.index >= pd.Timestamp("1986-01-01")) & (r.index <= pd.Timestamp("2010-01-31"))]
    with np.errstate(invalid="ignore"):
        lr = np.log1p(r.where(r > -1))
    sd = r.ewm(span=60, min_periods=40, ignore_na=True).std().ffill()
    wk = r.index.to_period("W-FRI")
    Rw = lr.groupby(wk).sum(min_count=C.MIN_BARS_W)
    nb = lr.notna().groupby(wk).sum()
    Rw = Rw.where(nb >= C.MIN_BARS_W)
    sdw = sd.groupby(wk).last().shift(1)
    Z = (Rw / (sdw * np.sqrt(5.0))).clip(-C.ZCAP, C.ZCAP).to_numpy()
    dates = pd.DatetimeIndex([p.end_time.normalize() for p in Rw.index])
    Y = C.target(Z)
    td = C.target_dates(dates)
    rows = C.in_cell(td, "LONG")
    Xs = {L: C.regressor(Z, L, "sign") for L in C.LAGS}
    W = len(dates)
    shifts = rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200)
    sh = C.shift_family(Xs, Y, {"LONG": rows}, shifts)
    out = {"tickers_live_median": float(np.median((np.isfinite(Y) & rows[:, None])[rows].sum(1))),
           "market_weeks": int((np.isfinite(Y) & rows[:, None]).sum()), "weeks": int(rows.sum())}
    for L in C.LAGS:
        wb = C.week_boot(Xs[L], Y, rows, 1000, rng)
        lo = min(C.q(sh[L]["LONG"], 0.05), C.q(wb, 0.05))
        hi = max(C.q(sh[L]["LONG"], 0.95), C.q(wb, 0.95))
        out[str(L)] = {"b": C.fe_b(Xs[L], Y, rows), "lo": lo, "hi": hi, "dk_t": C.fe_diag(Xs[L], Y, rows)["t_dk"]}
    return out


# ============================================================================ OVL-V11-SPEEDTILT
def tilt() -> dict:
    t0 = time.time()
    gate()
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11u import common as VC

    pre, M, SIG = C.base()
    P = C.weekly_panel(pre)
    fr, _meta, _cls = VC.panel_frames()
    raws = C.speed_raw(fr, VC.official_names(pre.names))
    yw, coefs = {}, {}
    for y in range(2010, 2027):
        cf = C.expanding_coefs(P, y)
        coefs[y] = cf
        yw[y] = C.tilt_weights(cf)
    pe = C.tilted_pre(pre, raws, yw)
    SIGt = F.signals(pe, M)
    tl = F.simulate(pe, M, SIGNAL=SIGt)["net"]
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    tl2 = H.simulate_w(pe, M, SIGt, cost_mult=2.0)
    off2 = H.simulate_w(pre, M, SIG, cost_mult=2.0)
    j = pd.concat({"t": tl, "v": off}, axis=1).dropna()
    D, lines, perf = {}, {}, {}
    plc = dict(np.load(C.OUT / "tilt_placebo.npz"))
    rng = np.random.default_rng(C.SEED + 200)
    pvals = {}
    for c in C.CELLS:
        x = j[C.in_cell(j.index, c)]
        D[c] = C.sharpe_d(x["t"]) - C.sharpe_d(x["v"])
        a = x.to_numpy()
        idx = C.sb_index(len(a), B, 65.0, rng)
        bs = np.empty(B)
        for i in range(B):
            s_ = a[idx[i]]
            bs[i] = C.sharpe_d(s_[:, 0]) - C.sharpe_d(s_[:, 1])
        bs = bs - D[c]
        fams = {"placebo": plc[c], "boot": bs}
        lo, hi, per = C.lines_from(fams | {"placebo_c": plc[c]}, {"placebo_c", "boot"})
        lines[c] = {"lo": lo, "hi": hi, "per_family": {k: list(v) for k, v in per.items()}}
        pvals[c] = {"pos": C.tail_p(D[c], fams | {"placebo_c": plc[c]}, {"placebo_c", "boot"}, "pos"),
                    "neg": C.tail_p(D[c], fams | {"placebo_c": plc[c]}, {"placebo_c", "boot"}, "neg")}
        perf[c] = {"tilt": C.sharpe_d(x["t"]), "v11": C.sharpe_d(x["v"]), "corr": float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]),
                   "vol_tilt": float(x["t"].std(ddof=1) * C.SQ), "vol_v11": float(x["v"].std(ddof=1) * C.SQ)}
    x2 = pd.concat({"t": tl2, "v": off2}, axis=1).dropna()
    x2 = x2[C.in_cell(x2.index, "IS")]
    D2 = C.sharpe_d(x2["t"]) - C.sharpe_d(x2["v"])
    vIS = "supports" if D["IS"] > lines["IS"]["hi"] else ("contradicts" if D["IS"] < lines["IS"]["lo"] else "inconclusive")
    vHO = "supports" if D["HO"] > lines["HO"]["hi"] else ("contradicts" if D["HO"] < lines["HO"]["lo"] else "inconclusive")
    res = {"D": D, "lines": lines, "p": pvals, "perf": perf, "D_cost2x_IS": D2,
           "weights": {str(y): list(w) for y, w in yw.items()}, "coefs": {str(y): {str(L): v for L, v in cf.items()} for y, cf in coefs.items()},
           "cost_frac_tilt": tl.attrs.get("cost_frac"), "verdicts": {"llm_in_sample": vIS, "clean_holdout": vHO},
           "secs": round(time.time() - t0, 1)}
    C.save("res_tilt.json", res)
    pd.DataFrame({"tilt": tl, "v11": off}).to_parquet(C.guard(C.OUT / "tilt_streams.parquet"))
    C.log("tilt", res["verdicts"], {c: round(D[c], 3) for c in C.CELLS}, lines["IS"])
    return res


# ============================================================================ DIR-FUT-WKREV
def wkrev() -> dict:
    t0 = time.time()
    gate()
    from . import premise as PR

    pre, M, SIG = C.base()
    P = C.weekly_panel(pre)
    sig = PR.wk_signal(P)
    bk = C.wkrev_book(P, sig)
    bk2 = C.wkrev_book(P, sig, cost_mult=2.0)
    nul = dict(np.load(C.OUT / "wkrev_nulls.npz"))
    rng = np.random.default_rng(C.SEED + 300)
    S = C.cell_sharpes(bk["net"])
    S2 = C.cell_sharpes(bk2["net"])
    Sg = C.cell_sharpes(bk["gross"])
    lines, pvals = {}, {}
    for c in C.CELLS:
        x = bk["net"].dropna()
        x = x[C.in_cell(x.index, c)].to_numpy()
        bt = C.boot_sharpe_centred(x, B, rng)
        fams = {"shift": nul[f"shift|{c}"], "flip": nul[f"flip|{c}"], "boot": bt}
        lo, hi, per = C.lines_from(fams, {"boot"})
        lines[c] = {"lo": lo, "hi": hi, "per_family": {k: list(v) for k, v in per.items()}}
        pvals[c] = {"pos": C.tail_p(S[c], fams, {"boot"}, "pos"), "neg": C.tail_p(S[c], fams, {"boot"}, "neg")}
    vIS = ("supports" if (S["IS"] > 0 and S["IS"] > lines["IS"]["hi"] and all(S[c] >= lines[c]["lo"] for c in C.PER))
           else ("contradicts" if S["IS"] < lines["IS"]["lo"] else "inconclusive"))
    vHO = "supports" if (S["HO"] > 0 and S["HO"] > lines["HO"]["hi"]) else ("contradicts" if S["HO"] < lines["HO"]["lo"] else "inconclusive")
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    ow = off.groupby(off.index.to_period("W-FRI")).sum()
    nw = bk["net"].dropna()
    nw.index = nw.index.to_period("W-FRI")
    jj = pd.concat([nw, ow], axis=1, join="inner").dropna()
    jj = jj[(jj.index.start_time >= C.IS0) & (jj.index.start_time <= C.IS1)]
    isw = C.in_cell(bk["net"].index, "IS")
    res = {"sharpe": S, "sharpe_cost2x": S2, "sharpe_gross": Sg, "lines": lines, "p": pvals,
           "corr_v11_weekly_IS": float(np.corrcoef(jj.iloc[:, 0], jj.iloc[:, 1])[0, 1]) if len(jj) > 10 else None,
           "ann_vol_IS": float(np.nanstd(bk["net"].to_numpy()[isw], ddof=1) * np.sqrt(52)),
           "cost_per_year_IS": float(np.nanmean(bk["cost"].to_numpy()[isw]) * 52),
           "verdicts": {"llm_in_sample": vIS, "clean_holdout": vHO}, "secs": round(time.time() - t0, 1)}
    C.save("res_wkrev.json", res)
    pd.DataFrame({"net": bk["net"], "gross": bk["gross"], "cost": bk["cost"]}).to_parquet(C.guard(C.OUT / "wkrev_stream.parquet"))
    C.log("wkrev", res["verdicts"], {c: round(S[c], 3) for c in C.CELLS}, lines["IS"])
    return res


# ============================================================================ multiplicity
def multi() -> dict:
    t = C.load("res_tsm.json")
    tl = C.load("res_tilt.json")
    w = C.load("res_wkrev.json")
    p = {"MEC-FUT-TSMTERM": max(t["rule"]["holm"].values()), "OVL-V11-SPEEDTILT": tl["p"]["IS"]["pos"], "DIR-FUT-WKREV": w["p"]["IS"]["pos"]}
    hm = C.holm(p)
    nT, nP = C.n_trials("TREND"), C.n_trials("PROGRAM")
    sid = {h: {"TREND": 1 - (1 - min(max(v, 0), 1)) ** nT, "PROGRAM": 1 - (1 - min(max(v, 0), 1)) ** nP} for h, v in p.items()}
    out = {"decisive_p": p, "holm": hm, "n_trials": {"TREND": nT, "PROGRAM": nP}, "sidak": sid}
    C.save("res_multi.json", out)
    C.log("multi", out)
    return out


STEPS = {"tsm": tsm, "tilt": tilt, "wkrev": wkrev, "multi": multi}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STEPS)):
        STEPS[s]()
