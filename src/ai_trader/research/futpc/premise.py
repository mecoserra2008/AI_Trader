"""D-FUTPC-P (the FUTPC premise; run before registration; no outcome of the two ids is computed).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpc.premise [step ...]

steps: build (RB-1 V11U / V11HRP, panel counts, D-FUTPC-P stability, families, the book's linearity check and positions-only
turnover / costs), nulls (the fixed own-series shift and sign-flip families of D), calib (held-out false rates of the registered
rule and of the ideation's single-family rule on no-trend worlds and on planted market-level-trend worlds; power on planted
factor-trend worlds), books (the random-rotation and variance-weighted families of the factor-trend book, their held-out false
rates and power), assemble.

Not computed here: the real PC-average or market-average coefficient in any IS / HO cell, D, any random-frame coefficient on the real
target, the real factor book's mean or Sharpe. Calibration worlds replace the target panel by the real one circularly shifted by a
common s >= 52 weeks (the cross-section and vol path kept, no own predictability), optionally with a planted effect.
"""

from __future__ import annotations

import hashlib
import math
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_SHIFT = 500
N_FLIP = 500
N_CAL = 100
B_CAL_FR = 100
B_CAL_BOOT = 200
N_POW = 60
PLANT_MKT = 0.025
PLANT_PC = (0.02, 0.03, 0.05)
N_BOOKS = 300
N_BOOK_HELD = 100
FIX_CELLS = C.CELLS
RULE_CELLS = ("IS", "P1", "P2", "P3", "HO")


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def setup():
    pre, M, SIG = FH.base()
    P = FH.weekly_panel(pre)
    Z = P["Z"]
    T = FH.target(Z)
    td = FH.target_dates(P["dates"])
    sched = C.pc_schedule(Z, P["dates"])
    cellrows = {c: C.in_cell(td, c) for c in FIX_CELLS}
    return pre, M, SIG, P, Z, T, td, sched, cellrows


def incl_sets(Xm, Z, cellrows) -> dict:
    """Markets with >= MIN_N paired weeks per cell (counts only; a property of the regressor / data coverage, not of outcomes)."""
    Tn = FH.target(Z)
    out = {}
    for c, rows in cellrows.items():
        n = (np.isfinite(Xm) & np.isfinite(Tn) & rows[:, None]).sum(0)
        out[c] = n >= C.min_n(c)
    return out


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    pre, M, SIG, P, Z, T, td, sched, cellrows = setup()
    from ai_trader.research.v11u import common as VC

    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    st = VC.stats(off)
    x10 = off.loc[C.IS0:C.IS1]
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "stored": C.RB1_IS_SHARPE, "official_sha16": sha16(off),
                  "v11_IS2010_sharpe": C.sharpe_d(x10), "v11_IS2010_vol": float(x10.std(ddof=1) * math.sqrt(252)),
                  "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.6"] = abs(res["rb1"]["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    hp = C.ROOT / "data" / "research" / "v11hrp" / "streams.parquet"
    if hp.is_file():
        ref = pd.read_parquet(hp)["v11"]
        j = pd.concat([off, ref], axis=1, join="inner")
        res["rb1"]["v11hrp_stream_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
        ck["rb1_v11hrp_stream_equal"] = res["rb1"]["v11hrp_stream_max_abs_diff"] < 1e-12 and len(j) == len(ref)
    fz = C.ROOT / "data" / "research" / "futhz" / "premise_build.json"
    if fz.is_file():
        import json

        b = json.loads(fz.read_text(encoding="utf-8"))["panel"]
        res["rb1"]["futhz_panel_weeks"] = b["weeks"]
        ck["panel_as_futhz"] = b["weeks"] == len(P["dates"]) and b["n_clip_abs_z_gt_10"] == P["n_clip"]
    # panel and schedule counts
    Xm, _ = C.market_xy(Z)
    inc = incl_sets(Xm, Z, cellrows)
    res["panel"] = {"weeks": int(len(P["dates"])), "markets": len(P["names"]),
                    "target_weeks": {c: int(v.sum()) for c, v in cellrows.items()},
                    "markets_included": {c: int(v.sum()) for c, v in inc.items()}}
    ck["panel_46"] = len(P["names"]) == 46
    ck["is_target_weeks_860"] = abs(int(cellrows["IS"].sum()) - 860) <= 1
    rw = [r["w"] for r in sched]
    rdates = P["dates"][rw]
    isr = np.asarray((rdates >= C.IS0) & (rdates <= C.IS1))
    res["schedule"] = {"refits": len(sched), "first": str(rdates[0].date()), "last": str(rdates[-1].date()), "refits_IS": int(isr.sum()),
                       "live_median_IS": float(np.median([len(r["live"]) for r, i in zip(sched, isr) if i])),
                       "live_min_all": int(min(len(r["live"]) for r in sched))}
    # D-FUTPC-P: stability
    res["stability"] = stability(sched, rdates, Z)
    # families
    res["families"] = {"V11U": C.ledger_family("V11U"), "COMPA": C.ledger_family("COMPA"), "DESKAUD": C.ledger_family("DESKAUD")}
    res["n_trials"] = {"TREND": C.n_trials("TREND"), "PROGRAM": C.n_trials("PROGRAM")}
    ck["family_v11u_trend"] = res["families"]["V11U"] == "TREND"
    # sign invariance of the current-loadings statistic (code check on a target shifted by 300 weeks: no outcome)
    Tsh = np.roll(T, 300, axis=0)
    X1, Y1, _ = C.factor_xy(Z, Tsh, sched)
    fl = [r["V"] * np.array([1, -1, 1, -1, -1])[None, :] for r in sched]
    X2, Y2, _ = C.factor_xy(Z, Tsh, sched, fl)
    dd = np.abs(X1 * Y1 - X2 * Y2)
    res["checks_detail"] = {"sign_flip_xy_max_abs_diff": float(np.nanmax(dd))}
    # book: linearity of the EWMAC backcast (one refit, PC1) and positions-only turnover / costs
    A = C.daily_arrays(pre)
    Dm = C.ewmac_markets(A["zd"])
    from ai_trader.research.trendsr import engine as E

    r = sched[len(sched) // 2]
    v = r["V"][:, 0]
    Pp = np.cumsum(A["zd"] @ v)
    direct = sum(E.ewm_mean_noadjust(Pp, 2.0 / (a + 1)) - E.ewm_mean_noadjust(Pp, 2.0 / (b + 1)) for a, b in C.SPEEDS) / 3.0
    res["checks_detail"]["ewmac_linearity_max_abs_diff"] = float(np.max(np.abs(direct - Dm @ v)))
    ck["ewmac_linearity"] = res["checks_detail"]["ewmac_linearity_max_abs_diff"] < 1e-8
    ck["statistic_sign_invariant"] = res["checks_detail"]["sign_flip_xy_max_abs_diff"] < 1e-12
    n = C.book_positions(A, Dm, sched, P["ends"])
    br = C.book_returns(A, n)
    isd = C.in_cell(A["dates"], "IS")
    gv = float(np.nanstd(br["gross"][0][isd], ddof=1) * math.sqrt(252))
    cost_y = float(np.nanmean(br["cost"][0][isd]) * 252)
    cost_y2 = 2 * cost_y
    res["book"] = {"gross_vol_IS": gv, "cost_per_year_IS": cost_y, "sharpe_drag_base": cost_y / gv, "sharpe_drag_2x": cost_y2 / gv,
                   "turnover_per_year_IS_x_nav": float(np.mean(br["turn"][0][isd]) * 252),
                   "median_k_IS": float(np.median(br["k"][0][isd])),
                   "first_session": str(A["dates"][int(np.argmax(np.isfinite(br["net"][0])))].date())}
    # V11's turnover for reference (positions; the engine's cost drag on its own stream is in TRENDSR)
    res["secs"] = round(time.time() - t0, 1)
    C.save("premise_build.json", res)
    C.log("build", {k: res[k] for k in ("rb1", "checks", "schedule", "book")})
    return res


def stability(sched: list[dict], rdates: pd.DatetimeIndex, Z: np.ndarray) -> dict:
    """Month-to-month |cos| of matched PC1-5, variance shares, order swaps, sign flips under the largest-loading convention,
    PC turnover; the chained literal series' regressor agreement with the current-loadings regressor (regressors only)."""
    k = C.K
    cos = np.array([r["cos_prev"] for r in sched[1:]])
    share = np.array([r["lamk"] / len(r["live"]) for r in sched])
    Vs = [r["V"] for r in sched]
    flips = np.array([np.sign(np.sum(Vs[m] * Vs[m - 1], axis=0)) < 0 for m in range(1, len(Vs))])
    swaps, swap_ev = [], []
    for m in range(1, len(sched)):
        lam_order = np.argsort(-sched[m]["lamk"])
        swaps.append(not np.array_equal(lam_order, np.arange(k)))                # slot order differs from eigen rank (persistent)
        swap_ev.append(not np.array_equal(lam_order, np.argsort(-sched[m - 1]["lamk"])))   # the rank order changed at this refit
    turn_aligned, turn_raw = [], []
    for m in range(1, len(Vs)):
        s = np.sign(np.sum(Vs[m] * Vs[m - 1], axis=0))
        s[s == 0] = 1
        turn_aligned.append(np.abs(Vs[m] * s - Vs[m - 1]).sum(0))
        turn_raw.append(np.abs(Vs[m] - Vs[m - 1]).sum(0))
    turn_aligned, turn_raw = np.array(turn_aligned), np.array(turn_raw)
    isr = np.asarray((rdates >= C.IS0) & (rdates <= C.IS1))[1:]
    # windows of 12 refits containing a flip (the chained series' 52-week regressor mixes signs there)
    fl_any = flips.any(axis=1)
    win12 = np.array([flips[max(0, m - 11):m + 1].any(axis=0) for m in range(len(flips))])
    # chained literal series (loadings held for the month, largest-loading signs, matched order) vs current loadings
    W, N = Z.shape
    z0 = C.zero(Z)
    chain = np.full((W, k), np.nan)
    chain_al = np.full((W, k), np.nan)
    sgn_w = np.full((W, k), np.nan)
    sgn_acc = np.ones(k)
    for m, r in enumerate(sched):
        if m > 0:
            s = np.sign(np.sum(Vs[m] * Vs[m - 1], axis=0))
            s[s == 0] = 1
            sgn_acc = sgn_acc * s
        h = r["hold"]
        sgn_w[h] = sgn_acc[None, :]
        tgt = h + 1
        tgt = tgt[tgt < W]
        chain[tgt] = z0[tgt] @ r["V"]
        chain_al[tgt] = z0[tgt] @ (r["V"] * sgn_acc[None, :])
    # the chained series' regressor at week w' uses the returns of weeks w'-51 .. w' (chain row t = the return of week t)
    Xc = FH.regressor(chain, C.LAG, "sign")
    Xa = FH.regressor(chain_al, C.LAG, "sign")
    Xcur, _, _ = C.factor_xy(Z, np.full_like(Z, np.nan), sched)
    Xcur = Xcur[0]
    ok = np.isfinite(Xc) & np.isfinite(Xcur)
    agree_lit = float(np.mean((Xc == Xcur)[ok]))
    oka = np.isfinite(Xa) & np.isfinite(Xcur) & np.isfinite(sgn_w)
    agree_al = float(np.mean((Xa == Xcur * sgn_w)[oka]))
    return {"abs_cos_median_by_pc": np.nanmedian(cos[isr], axis=0), "abs_cos_q10_by_pc": np.nanquantile(cos[isr], 0.1, axis=0),
            "var_share_median_by_pc_IS": np.median(share[1:][isr], axis=0),
            "var_share_sum5_median_IS": float(np.median(share[1:][isr].sum(1))),
            "slot_not_eigen_rank_share_IS": float(np.mean(np.array(swaps)[isr])),
            "rank_change_event_share_IS": float(np.mean(np.array(swap_ev)[isr])),
            "sign_flip_share_by_pc_IS_largest_loading": flips[isr].mean(0), "refits_with_any_flip_IS": float(fl_any[isr].mean()),
            "share_52w_windows_with_flip_by_pc_IS": win12[isr].mean(0),
            "turnover_sum_abs_dv_median_by_pc_IS_aligned": np.median(turn_aligned[isr], axis=0),
            "turnover_sum_abs_dv_median_by_pc_IS_raw": np.median(turn_raw[isr], axis=0),
            "chained_literal_vs_current_regressor_agreement": agree_lit,
            "chained_aligned_vs_current_regressor_agreement": agree_al}


# ============================================================================ fixed null families of D
def nulls() -> dict:
    t0 = time.time()
    pre, M, SIG, P, Z, T, td, sched, cellrows = setup()
    Xp, Yp, _ = C.factor_xy(Z, T, sched)
    Xm, Ym = C.market_xy(Z)
    inc = incl_sets(Xm, Z, cellrows)
    W = Z.shape[0]
    rng = np.random.default_rng(C.SEED)
    sh = C.shift_family(Xp, Yp, Xm, Ym, cellrows, rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_SHIFT), inc)
    fl = C.flip_family(Xp, Yp, Xm, Ym, cellrows, C.sign_signs(W, N_FLIP, rng), inc)
    arr = {f"shift|{c}": sh[c] for c in cellrows} | {f"flip|{c}": fl[c] for c in cellrows}
    np.savez_compressed(C.guard(C.OUT / "nulls.npz"), **arr)
    summ = {nm: {c: {"q05": C.q(arr[f"{nm}|{c}"], 0.05), "q50": C.q(arr[f"{nm}|{c}"], 0.5), "q95": C.q(arr[f"{nm}|{c}"], 0.95)}
                 for c in cellrows} for nm in ("shift", "flip")}
    out = {"n": {"shift": N_SHIFT, "flip": N_FLIP}, "summary": summ, "secs": round(time.time() - t0, 1)}
    C.save("premise_nulls.json", out)
    C.log("nulls", summ["shift"]["IS"], summ["flip"]["IS"], out["secs"])
    return out


# ============================================================================ calibration worlds
class Cal:
    def __init__(self):
        self.pre, self.M, self.SIG, self.P, self.Z, self.T, self.td, self.sched, self.cellrows = setup()
        Z = self.Z
        self.Tn = np.full_like(Z, np.nan)
        self.Xp, _, self.scp = C.factor_xy(Z, self.Tn, self.sched)
        self.Xm, _ = C.market_xy(Z)
        self.inc = incl_sets(self.Xm, Z, self.cellrows)
        rng = np.random.default_rng(C.SEED + 7)
        N = Z.shape[1]
        self.frR = C.haar_frames(self.sched, N, B_CAL_FR, rng)
        self.frS = C.spec_frames(self.sched, N, B_CAL_FR, rng)
        self.XR, _, self.scR = C.factor_xy(Z, self.Tn, self.sched, self.frR)
        self.XS, _, self.scS = C.factor_xy(Z, self.Tn, self.sched, self.frS)
        self.arr = dict(np.load(C.OUT / "nulls.npz"))

    def world(self, Tw: np.ndarray, rng, exclude=()) -> dict:
        Yp = C.factor_y(Tw, self.sched, None, self.scp)
        YR = C.factor_y(Tw, self.sched, self.frR, self.scR)
        YS = C.factor_y(Tw, self.sched, self.frS, self.scS)
        D, lines, naive = {}, {}, {}
        for c in RULE_CELLS:
            rows = self.cellrows[c]
            ma = C.mkt_avg(self.Xm, Tw, rows, c, self.inc[c])[0]
            D[c] = float(C.pc_avg(self.Xp, Yp, rows)[0]) - ma
            fams = {"rot": C.pc_avg(self.XR, YR, rows) - ma, "spec": C.pc_avg(self.XS, YS, rows) - ma,
                    "wboot": C.week_boot(self.Xp, Yp, self.Xm, Tw, rows, self.inc[c], B_CAL_BOOT, rng)}
            for nm in ("shift", "flip"):
                if nm not in exclude:
                    fams[nm] = self.arr[f"{nm}|{c}"]
            lo, hi, _ = C.lines_from(fams, {"wboot"})
            lines[c] = (lo, hi)
            naive[c] = (C.q(fams["rot"], 0.05), C.q(fams["rot"], 0.95))
        return {"D": D, "v": C.pctsm_verdict(D, lines)["verdict"], "naive": C.pctsm_verdict(D, naive)["verdict"],
                "ho_up": bool(D["HO"] > lines["HO"][1]), "ho_dn": bool(D["HO"] < lines["HO"][0]),
                "is_up_only": bool(D["IS"] > lines["IS"][1])}

    def shifted(self, s: int) -> np.ndarray:
        return np.roll(self.T, int(s), axis=0)


def _rates(ws: list[dict]) -> dict:
    n = len(ws)
    return {"n": n, "support": sum(w["v"] == "supports" for w in ws) / n, "contradict": sum(w["v"] == "contradicts" for w in ws) / n,
            "naive_support": sum(w["naive"] == "supports" for w in ws) / n,
            "naive_contradict": sum(w["naive"] == "contradicts" for w in ws) / n,
            "is_above_only": sum(w["is_up_only"] for w in ws) / n, "ho_above": sum(w["ho_up"] for w in ws) / n}


def calib() -> dict:
    t0 = time.time()
    cal = Cal()
    W = cal.Z.shape[0]
    rng = np.random.default_rng(C.SEED + 11)
    out = {}
    ws = [cal.world(cal.shifted(s), rng, exclude=("shift",)) for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_CAL)]
    out["null_worlds"] = _rates(ws)
    C.log("calib null", out["null_worlds"], round(time.time() - t0))
    # planted market-level trend (each market's own 52-week sign, no factor structure): the rule must not call factor trend
    ws = []
    for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_CAL):
        Tw = cal.shifted(s) + PLANT_MKT * np.nan_to_num(cal.Xm)
        Tw = np.where(np.isfinite(cal.shifted(s)), Tw, np.nan)
        ws.append(cal.world(Tw, rng))
    out["planted_market_worlds"] = _rates(ws)
    out["planted_market_worlds"]["D_IS_median"] = float(np.median([w["D"]["IS"] for w in ws]))
    C.log("calib planted market", out["planted_market_worlds"], round(time.time() - t0))
    # power: planted factor trend in the PC directions (each PC's target gains c x its own regressor)
    Xp0 = np.nan_to_num(cal.Xp[0])
    plant = np.zeros_like(cal.T)
    for m, r in enumerate(cal.sched):
        h = r["hold"]
        plant[h] = (Xp0[h] * cal.scp[m][0][None, :]) @ r["V"].T
    pw = {}
    for cc in PLANT_PC:
        ws = []
        for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_POW):
            Tw = cal.shifted(s)
            Tw = np.where(np.isfinite(Tw), Tw + cc * plant, np.nan)
            ws.append(cal.world(Tw, rng))
        r_ = _rates(ws)
        pw[str(cc)] = {"power_rule": r_["support"], "power_rule_haircut": C.HAIRCUT * r_["support"], "is_above": r_["is_above_only"],
                       "ho_power": r_["ho_above"], "D_IS_median": float(np.median([w["D"]["IS"] for w in ws]))}
        C.log("power", cc, pw[str(cc)], round(time.time() - t0))
    out["power"] = pw
    out["note"] = ("worlds: the target panel circularly shifted by a common s >= 52 weeks (no own predictability; cross-section and vol "
                   "path kept); lines per world = widest of the in-world random-rotation (100) and variance-weighted (100) families "
                   "(raw), the fixed shift / flip families (the shift family excluded in the null worlds, which are its own kind) and "
                   "the in-world week-block bootstrap (200, centred); 'naive' = the ideation's single random-rotation q95 line")
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_calib.json", out)
    return out


# ============================================================================ the factor-trend book's families
def book_family(A, Dm, sched, ends, frames_fn, B: int, rng, chunk: int = 20) -> dict:
    N = A["zd"].shape[1]
    out = {c: [] for c in RULE_CELLS}
    nets = []
    done = 0
    while done < B:
        b = min(chunk, B - done)
        fr = frames_fn(sched, N, b, rng)
        n = C.book_positions(A, Dm, sched, ends, fr)
        br = C.book_returns(A, n)
        del n
        for i in range(b):
            sc = C.cell_sharpe(br["net"][i], A["dates"], RULE_CELLS)
            for c in RULE_CELLS:
                out[c].append(sc[c])
        nets.append(br["net"].astype(np.float32))
        done += b
    return {c: np.asarray(v) for c, v in out.items()}, np.concatenate(nets)


def books() -> dict:
    t0 = time.time()
    pre, M, SIG, P, Z, T, td, sched, cellrows = setup()
    A = C.daily_arrays(pre)
    Dm = C.ewmac_markets(A["zd"])
    rng = np.random.default_rng(C.SEED + 33)
    rot, rot_net = book_family(A, Dm, sched, P["ends"], C.haar_frames, N_BOOKS, rng)
    C.log("rot books", round(time.time() - t0))
    spec, spec_net = book_family(A, Dm, sched, P["ends"], C.spec_frames, N_BOOKS, rng)
    C.log("spec books", round(time.time() - t0))
    np.savez_compressed(C.guard(C.OUT / "book_nulls.npz"), **{f"rot|{c}": rot[c] for c in RULE_CELLS},
                        **{f"spec|{c}": spec[c] for c in RULE_CELLS})
    # spreads only (locations stored for the run; not printed here)
    spread = {nm: {c: {"q05_c": C.q(f[c] - np.median(f[c]), 0.05), "q95_c": C.q(f[c] - np.median(f[c]), 0.95)} for c in RULE_CELLS}
              for nm, f in (("rot", rot), ("spec", spec))}
    # held-out false support: a random-frame book against the other draws of both families + its own centred bootstrap
    hits = {"rot": [0, 0], "spec": [0, 0]}
    isd = C.in_cell(A["dates"], "IS")
    se_is = []
    for nm, fam, nets in (("rot", rot, rot_net), ("spec", spec, spec_net)):
        for i in range(N_BOOK_HELD):
            S = {c: fam[c][i] for c in RULE_CELLS}
            lines = {}
            for c in RULE_CELLS:
                others = {"rot": np.delete(rot[c], i) if nm == "rot" else rot[c], "spec": np.delete(spec[c], i) if nm == "spec" else spec[c]}
                x = nets[i][C.in_cell(A["dates"], c)].astype(float)
                others["boot"] = C.boot_sharpe_centred(x, 300, rng)
                lo, hi, _ = C.lines_from(others, {"boot"})
                lines[c] = (lo, hi)
            v = C.pctrend_verdict(S, lines)["verdict"]
            hits[nm][0] += v == "supports"
            hits[nm][1] += v == "contradicts"
            if nm == "rot" and i < 10:
                se_is.append(float(np.std(C.boot_sharpe_centred(nets[i][isd].astype(float), 500, rng))))
    held = {nm: {"false_support": h[0] / N_BOOK_HELD, "false_contradict": h[1] / N_BOOK_HELD} for nm, h in hits.items()}
    # power (normal approximation): the real book's Sharpe = the wider random-family q95 location + delta... reported relative to
    # the families' median: P(median + delta + e > hi), e ~ N(0, se); hi = max(fam q95, 1.645 se) measured from the median
    se = float(np.median(se_is))
    hi_rel = max(max(C.q(f["IS"] - np.median(f["IS"]), 0.95) for f in (rot, spec)), 1.645 * se)
    from scipy.stats import norm

    pw = {str(d): float(1 - norm.cdf((hi_rel - d) / se)) for d in (0.2, 0.3, 0.5)}
    se_ho = se * math.sqrt(isd.sum() / max(1, C.in_cell(A["dates"], "HO").sum()))
    ho_hi = max(max(C.q(f["HO"] - np.median(f["HO"]), 0.95) for f in (rot, spec)), 1.645 * se_ho)
    pw_ho = {str(d): float(1 - norm.cdf((ho_hi - d) / se_ho)) for d in (0.2, 0.3, 0.5)}
    out = {"n": N_BOOKS, "spread": spread, "held_out": held, "se_sharpe_IS_boot": se, "hi_rel_IS": hi_rel, "power_vs_family_median": pw,
           "ho_se": se_ho, "ho_power_vs_family_median": pw_ho,
           "note": "random 5-frame books (Haar and variance-weighted) through the same construction and costs; lines at the run = widest "
                   "of both families (raw) and the real book's centred stationary bootstrap (mean block 20 sessions); power is a normal "
                   "approximation for a true Sharpe delta above the random families' median",
           "secs": round(time.time() - t0, 1)}
    C.save("premise_books.json", out)
    C.log("books", held, pw, pw_ho, out["secs"])
    return out


# ============================================================================ assemble
def assemble() -> dict:
    out = {}
    for nm in ("build", "nulls", "calib", "books"):
        p = C.OUT / f"premise_{nm}.json"
        out[nm] = C.load(p.name) if p.is_file() else None
    ck = dict(out["build"]["checks"]) if out["build"] else {}
    if out["calib"]:
        ck["calib_null_false_support_le_5pct"] = out["calib"]["null_worlds"]["support"] <= 0.05
        ck["calib_planted_market_no_factor_call_le_5pct"] = out["calib"]["planted_market_worlds"]["support"] <= 0.05
    if out["books"]:
        for nm in ("rot", "spec"):
            ck[f"books_{nm}_held_false_support_le_5pct"] = out["books"]["held_out"][nm]["false_support"] <= 0.05
    out["checks"] = ck
    out["all_pass"] = all(ck.values())
    C.save("premise.json", out)
    C.log("assemble", {"n_checks": len(ck), "all_pass": out["all_pass"], "failed": [k for k, v in ck.items() if not v]})
    return out


STEPS = {"build": build, "nulls": nulls, "calib": calib, "books": books, "assemble": assemble}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STEPS)):
        STEPS[s]()
