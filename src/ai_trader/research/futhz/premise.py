"""D-FUTHZ-P and D-V11-SPEEDS (the FUTHZ premise; run before registration; no outcome of the three ids is computed).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futhz.premise [step ...]

steps: build (RB-1 V11U / V11HRP, H-COMPA-22 code check, weekly panel counts, lag coverage, families), nulls (the fixed null families
of MEC-FUT-TSMTERM: own-series shifts, sign-flip placebos, planted 12-month worlds), calib (held-out false rates of the registered
rule and of the bare diagnostics), power (IP-1), wkrev (the reversal sleeve's fixed families, costs, power), speeds (D-V11-SPEEDS,
the tilt's equal-weight reproduction and its random-weight placebo family), xcal (held-out false rates of the
reversal sleeve's fixed lines), assemble.

Not computed here: the real pooled lag coefficients in any IS / HO cell (or any expanding-window coefficient), the real reversal
book's Sharpe, the real speed tilt. Null families use the real target with destroyed regressors (shift, sign-flip) or planted
targets; the centred bootstraps of the real data are computed by futhz.run.
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_SHIFT = 500
N_FLIP = 500
N_PLANT = 300
N_HELD = 150
B_HELD = 200
N_POW = 100
N_WK = 300
N_PLACEBO = 40
FIX_CELLS = ("IS", "P1", "P2", "P3", "HO", "PRE")


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def panel_and_X(pre):
    P = C.weekly_panel(pre)
    Y = C.target(P["Z"])
    td = C.target_dates(P["dates"])
    Xs = {L: C.regressor(P["Z"], L, "sign") for L in C.LAGS}
    cellrows = {c: C.in_cell(td, c) for c in FIX_CELLS}
    return P, Y, td, Xs, cellrows


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    from ai_trader.research.v11u import common as VC

    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    st = VC.stats(off)
    x10 = off.loc[C.IS0:C.IS1]
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "stored": C.RB1_IS_SHARPE, "official_sha16": sha16(off),
                  "v11_IS2010_sharpe": C.sharpe_d(x10), "v11_IS2010_vol": float(x10.std(ddof=1) * C.SQ),
                  "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16_as_v11hrp"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.6"] = abs(res["rb1"]["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    hp = C.ROOT / "data" / "research" / "v11hrp" / "streams.parquet"
    if hp.is_file():
        ref = pd.read_parquet(hp)["v11"]
        j = pd.concat([off, ref], axis=1, join="inner")
        res["rb1"]["v11hrp_stream_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
        ck["rb1_v11hrp_stream_equal"] = res["rb1"]["v11hrp_stream_max_abs_diff"] < 1e-12 and len(j) == len(ref)
    # H-COMPA-22 code check (COMPA panel, frozen compa.strategies.dynt_run)
    from ai_trader.research.compa import core as CC
    from ai_trader.research.compa import strategies as CS

    Pc = CC.panel()
    Rm, me = CS.monthly_returns(Pc)
    r = CS.dynt_run(Pc, Rm, me)
    dyn, sta = CC.trim(r["dyn"]["net"]), r["sta"]["net"]
    sta = sta.reindex(dyn.index).fillna(0.0)
    di, si = dyn[dyn.index < CC.CUT], sta[sta.index < CC.CUT]
    res["rb1"]["compa"] = {"dynt_IS_sharpe": C.sharpe_d(di), "static_IS_sharpe": C.sharpe_d(si), "first": str(di.index[0].date()),
                           "n": int(len(di)), "stored_dynt": C.RB1_DYNT, "stored_static": C.RB1_STATIC,
                           "note": "the ideation calls 0.47 'static 12-month'; the stored 0.472 is H-COMPA-22's DYNT (dynamic) stream, "
                                   "the static 12-month stream is 0.396 (H-COMPA-22 metrics 'static'); both reproduced"}
    sp = C.ROOT / "data" / "research" / "compa" / "res" / "streams_dynt.parquet"
    if sp.is_file():
        s = pd.read_parquet(sp)
        for nm, x in (("DYNT", r["dyn"]["net"]), ("DYNT_static", r["sta"]["net"])):
            if nm in s:
                jj = pd.concat([x, s[nm]], axis=1, join="inner").dropna()
                res["rb1"]["compa"][f"{nm}_stored_max_abs_diff"] = float((jj.iloc[:, 0] - jj.iloc[:, 1]).abs().max())
    ck["rb1_compa_dynt_0.472"] = abs(res["rb1"]["compa"]["dynt_IS_sharpe"] - C.RB1_DYNT) < 0.0005
    ck["rb1_compa_static_0.396"] = abs(res["rb1"]["compa"]["static_IS_sharpe"] - C.RB1_STATIC) < 0.0005
    # weekly panel
    P, Y, td, Xs, cellrows = panel_and_X(pre)
    Z = P["Z"]
    res["panel"] = {"weeks": int(len(P["dates"])), "first_week": str(P["dates"][0].date()), "last_week": str(P["dates"][-1].date()),
                    "markets": len(P["names"]), "n_clip_abs_z_gt_10": P["n_clip"],
                    "z_finite": int(np.isfinite(Z).sum()),
                    "weeks_per_cell": {c: int(v.sum()) for c, v in cellrows.items()}}
    mw = {}
    for c, rows in cellrows.items():
        m = np.isfinite(Y) & rows[:, None]
        mw[c] = {"market_weeks_target": int(m.sum()),
                 "by_class": {k: int(m[:, P["cls"] == k].sum()) for k in sorted(set(P["cls"]))},
                 "live_markets_median": float(np.median(m[rows].sum(1))) if rows.any() else 0.0,
                 "lag_obs": {str(L): int((m & np.isfinite(Xs[L])).sum()) for L in C.LAGS},
                 "sign_balance_52": float(np.nanmean(np.where(m, Xs[52], np.nan))) if m.any() else None}
    res["panel"]["cells"] = mw
    # z calibration of the vol model (IS distribution of z: a property of the denominator, not of the lag structure)
    zi = Z[C.in_cell(P["dates"], "IS")]
    zi = zi[np.isfinite(zi)]
    res["panel"]["z_IS"] = {"sd": float(zi.std()), "q01": C.q(zi, 0.01), "q99": C.q(zi, 0.99), "n": int(len(zi))}
    ck["panel_46"] = len(P["names"]) == 46
    ck["is_weeks_861"] = abs(int(C.in_cell(P["dates"], "IS").sum()) - 861) <= 1
    ck["z_sd_near_1"] = 0.7 < res["panel"]["z_IS"]["sd"] < 1.4
    # families
    res["families"] = {"V11U": C.ledger_family("V11U"), "COMPA": C.ledger_family("COMPA"), "DESKAUD": C.ledger_family("DESKAUD")}
    res["n_trials"] = {"TREND": C.n_trials("TREND"), "PROGRAM": C.n_trials("PROGRAM")}
    ck["family_v11u_trend"] = res["families"]["V11U"] == "TREND"
    res["families"]["note"] = ("H-COMPA-22's label COMPA maps to EXTERNAL, not TREND, so every FUTHZ id takes V11U's label "
                               "(ideation section 6: 'H-COMPA-22's label for the FUTHZ measurements if the ledger maps it to TREND')")
    # tilt reproduction: equal speed weights reproduce V11's tsn exactly
    fr, _meta, _cls = VC.panel_frames()
    names = VC.official_names(pre.names)
    raws = C.speed_raw(fr, names)
    mx = 0.0
    for k, nm in enumerate(pre.names):
        if nm in raws:
            a = C.tsn_for(raws[nm], np.full(3, 1.0 / 3.0))
            b = pre.tsn[k]
            ok = np.isfinite(a) | np.isfinite(b)
            mx = max(mx, float(np.nanmax(np.abs(np.where(ok, np.nan_to_num(a) - np.nan_to_num(b), 0.0)))))
    res["rb1"]["tilt_equal_tsn_max_abs_diff"] = mx
    ck["tilt_equal_reproduces_tsn"] = mx < 1e-9
    pe = C.tilted_pre(pre, raws, {y: np.full(3, 1.0 / 3.0) for y in range(2010, 2027)})
    o2 = F.simulate(pe, M, SIGNAL=F.signals(pe, M))["net"]
    res["rb1"]["tilt_equal_stream_max_abs_diff"] = float((o2 - off).abs().max())
    ck["tilt_equal_reproduces_v11"] = res["rb1"]["tilt_equal_stream_max_abs_diff"] < 1e-12
    res["speed_map"] = {str(L): list(C.SPEEDS[C.lag_to_speed(L)]) for L in C.LAGS}
    res["speed_centroids_sessions"] = list(C.SPEED_CENTROID)
    res["secs"] = round(time.time() - t0, 1)
    C.save("premise_build.json", res)
    C.log("build", {k: v for k, v in res.items() if k in ("rb1", "checks")})
    return res


# ============================================================================ fixed null families (MEC-FUT-TSMTERM)
def nulls() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    P, Y, td, Xs, cellrows = panel_and_X(pre)
    W = len(P["dates"])
    rng = np.random.default_rng(C.SEED)
    shifts = rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_SHIFT)
    sh = C.shift_family(Xs, Y, cellrows, shifts)
    S = C.sign_signs(W, N_FLIP, rng)
    fl = C.signflip_family(Xs, Y, cellrows, S)
    psh = rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_PLANT)
    pl = C.planted_family(Xs, Y, cellrows, psh, {52: C.PLANT_B52})
    arr = {}
    for nm, fam in (("shift", sh), ("flip", fl), ("planted", pl)):
        for L in C.LAGS:
            for c in FIX_CELLS:
                arr[f"{nm}|{L}|{c}"] = np.asarray(fam[L][c], float)
    np.savez_compressed(C.guard(C.OUT / "nulls.npz"), **arr)
    summ = {nm: {str(L): {c: {"q05": C.q(arr[f"{nm}|{L}|{c}"] - (np.nanmedian(arr[f"{nm}|{L}|{c}"]) if nm == "planted" else 0), 0.05),
                              "q95": C.q(arr[f"{nm}|{L}|{c}"] - (np.nanmedian(arr[f"{nm}|{L}|{c}"]) if nm == "planted" else 0), 0.95),
                              **({"median": float(np.nanmedian(arr[f"{nm}|{L}|{c}"]))} if nm == "planted" else {})}
                          for c in FIX_CELLS} for L in C.LAGS} for nm in ("shift", "flip", "planted")}
    out = {"n": {"shift": N_SHIFT, "flip": N_FLIP, "planted": N_PLANT}, "summary": summ, "secs": round(time.time() - t0, 1)}
    C.save("premise_nulls.json", out)
    C.log("nulls done", out["secs"])
    return out


def fixed_fams(arr: dict, L: int, c: str, exclude: tuple = ()) -> dict:
    return {nm: arr[f"{nm}|{L}|{c}"] for nm in ("shift", "flip", "planted") if nm not in exclude}


def rule_on(b: dict, fams_fn, boots: dict) -> dict:
    """Apply the registered rule: fams_fn(L, c) -> fixed families; boots[L][c] -> {'wboot': arr, 'mboot': arr} centred."""
    lines, pv = {}, {}
    cen = {"planted", "wboot", "mboot"}
    for L in C.TEST_LAGS:
        lines[L], pv[L] = {}, {}
        for c in C.PER:
            fams = {**fams_fn(L, c), **boots[L][c]}
            lo, hi, _ = C.lines_from(fams, cen)
            lines[L][c] = (lo, hi)
            pv[L][c] = {"pos": C.tail_p(b[L][c], fams, cen, "pos"), "neg": C.tail_p(b[L][c], fams, cen, "neg")}
    return C.tsm_verdict(b, lines, pv) | {"lines": lines}


def world_eval(Xw: dict, Yw: np.ndarray, cellrows: dict, fams_fn, rng, B: int) -> dict:
    b = {L: {c: C.fe_b(Xw[L], Yw, cellrows[c]) for c in C.PER} for L in C.TEST_LAGS}
    boots = {L: {c: {"wboot": C.week_boot(Xw[L], Yw, cellrows[c], B, rng), "mboot": C.market_boot(Xw[L], Yw, cellrows[c], B, rng)}
                 for c in C.PER} for L in C.TEST_LAGS}
    v = rule_on(b, fams_fn, boots)
    # single-family (bootstrap-only) rule and bare diagnostics per condition
    cond_boot = {}
    diag = {}
    for c in C.PER:
        for L in C.TEST_LAGS:
            wb = boots[L][c]["wboot"]
            lo, hi = C.q(wb, 0.05), C.q(wb, 0.95)
            cond_boot[(L, c)] = (b[L][c] > hi) if L in C.SLOW else (b[L][c] < lo)
            d = C.fe_diag(Xw[L], Yw, cellrows[c])
            sgn = 1 if L in C.SLOW else -1
            diag[(L, c)] = {k: (sgn * d[k] > 1.645) for k in ("t_ols", "t_mkt", "t_dk")}
    return {"b": b, "v": v, "cond_boot": cond_boot, "diag": diag}


def _rates(worlds: list[dict]) -> dict:
    n = len(worlds)
    out = {"n": n,
           "false_support": sum(w["v"]["verdict"] == "supports" for w in worlds) / n,
           "false_contradict": sum(w["v"]["verdict"] == "contradicts" for w in worlds) / n,
           "per_condition_registered": {}, "per_condition_boot_only": {}, "per_condition_diag": {}}
    for c in C.PER:
        for L in C.TEST_LAGS:
            key = f"{L}|{c}"
            out["per_condition_registered"][key] = sum(bool(w["v"]["conditions"][c][L]) for w in worlds) / n
            out["per_condition_boot_only"][key] = sum(bool(w["cond_boot"][(L, c)]) for w in worlds) / n
            out["per_condition_diag"][key] = {k: sum(bool(w["diag"][(L, c)][k]) for w in worlds) / n for k in ("t_ols", "t_mkt", "t_dk")}
    rev = [all(w["v"]["conditions"][c][1] and w["v"]["conditions"][c][4] for c in C.PER) for w in worlds]
    out["false_reversal_all_periods"] = sum(rev) / n
    out["reversal_any_period"] = sum(any(w["v"]["conditions"][c][1] and w["v"]["conditions"][c][4] for c in C.PER) for w in worlds) / n
    out["per_lag_holm_le_05"] = {str(L): sum(w["v"]["holm"][L] <= 0.05 for w in worlds) / n for L in C.TEST_LAGS}
    return out


def calib() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    P, Y, td, Xs, cellrows = panel_and_X(pre)
    W = len(P["dates"])
    arr = dict(np.load(C.OUT / "nulls.npz"))
    rng = np.random.default_rng(C.SEED + 11)
    out = {}
    # (a) held-out shift worlds against the other fixed families + their own bootstraps
    ws = []
    for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_HELD):
        Xw = {L: np.roll(Xs[L], int(s), axis=0) for L in C.TEST_LAGS}
        ws.append(world_eval(Xw, Y, cellrows, lambda L, c: fixed_fams(arr, L, c, ("shift",)), rng, B_HELD))
    out["shift_worlds"] = _rates(ws)
    C.log("calib shift", out["shift_worlds"]["false_support"], round(time.time() - t0))
    # (b) held-out sign-flip worlds
    ws = []
    S = C.sign_signs(W, N_HELD, rng)
    for j in range(N_HELD):
        Xw = {L: Xs[L] * S[j][:, None] for L in C.TEST_LAGS}
        ws.append(world_eval(Xw, Y, cellrows, lambda L, c: fixed_fams(arr, L, c, ("flip",)), rng, B_HELD))
    out["flip_worlds"] = _rates(ws)
    C.log("calib flip", out["flip_worlds"]["false_support"], round(time.time() - t0))
    # (c) planted 12-month worlds, no short-horizon effect: the rule must not call reversal
    ws = []
    for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_HELD):
        Yp = C.planted_Y(Xs, Y, int(s), {52: C.PLANT_B52})
        ws.append(world_eval(Xs, Yp, cellrows, lambda L, c: fixed_fams(arr, L, c, ("planted",)), rng, B_HELD))
    out["planted_worlds"] = _rates(ws)
    out["planted_worlds"]["slow_power_52"] = {c: sum(bool(w["v"]["conditions"][c][52]) for w in ws) / len(ws) for c in C.PER}
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_calib.json", out)
    C.log("calib done", out["secs"])
    return out


def power() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    P, Y, td, Xs, cellrows = panel_and_X(pre)
    W = len(P["dates"])
    arr = dict(np.load(C.OUT / "nulls.npz"))
    rng = np.random.default_rng(C.SEED + 22)
    out = {}
    hoarr = {L: {"HO": {nm: arr[f"{nm}|{L}|HO"] for nm in ("shift", "flip", "planted")}} for L in C.TEST_LAGS}
    for a_s, c_f in ((0.02, -0.01), (0.03, -0.01), (0.02, -0.02), (0.03, -0.02)):
        plant = {26: a_s / 2, 52: a_s / 2, 1: c_f / 2, 4: c_f / 2}
        ws, ho = [], []
        for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_POW):
            Yp = C.planted_Y(Xs, Y, int(s), plant)
            ws.append(world_eval(Xs, Yp, cellrows, lambda L, c: fixed_fams(arr, L, c), rng, B_HELD))
            # HO: per condition against the fixed HO families (descriptive power; IP-1)
            hc = {}
            for L in C.TEST_LAGS:
                bh = C.fe_b(Xs[L], Yp, cellrows["HO"])
                lo, hi, _ = C.lines_from(hoarr[L]["HO"], {"planted"})
                hc[L] = (bh > hi) if L in C.SLOW else (bh < lo)
            ho.append(all(hc.values()))
        key = f"slow{a_s}_fast{c_f}"
        r = _rates(ws)
        out[key] = {"power_rule": r["false_support"], "power_rule_haircut": 0.5 * r["false_support"],
                    "per_condition": r["per_condition_registered"], "per_lag_holm_le_05": r["per_lag_holm_le_05"],
                    "contradict_rate": r["false_contradict"], "ho_all_conditions": float(np.mean(ho))}
        C.log("power", key, out[key]["power_rule"], round(time.time() - t0))
    out["note"] = ("planted y* = a/2 (x26 + x52) + c/2 (x1 + x4) + the real target panel circularly shifted (common s >= 52 weeks); "
                   "'power_rule' is the registered rule's support rate (all 12 line conditions + Holm); x DCHK22 0.5")
    out["secs"] = round(time.time() - t0, 1)
    C.save("premise_power.json", out)
    return out


# ============================================================================ DIR-FUT-WKREV
def wk_signal(P: dict) -> np.ndarray:
    return -C.regressor(P["Z"], 4, "sign")


def wkrev() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    P = C.weekly_panel(pre)
    W = len(P["dates"])
    sig = wk_signal(P)
    rng = np.random.default_rng(C.SEED + 33)
    cells = ("IS", "P1", "P2", "P3", "HO")
    fam = {"shift": {c: [] for c in cells}, "flip": {c: [] for c in cells}}
    for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_WK):
        b = C.wkrev_book(P, np.roll(sig, int(s), axis=0))
        sc = C.cell_sharpes(b["net"], cells)
        for c in cells:
            fam["shift"][c].append(sc[c])
    S = C.sign_signs(W, N_WK, rng)
    for j in range(N_WK):
        b = C.wkrev_book(P, sig * S[j][:, None])
        sc = C.cell_sharpes(b["net"], cells)
        for c in cells:
            fam["flip"][c].append(sc[c])
    np.savez_compressed(C.guard(C.OUT / "wkrev_nulls.npz"), **{f"{k}|{c}": np.asarray(v[c]) for k, v in fam.items() for c in cells})
    summ = {k: {c: {"q05": C.q(v[c], 0.05), "q95": C.q(v[c], 0.95), "median": C.q(v[c], 0.5)} for c in cells} for k, v in fam.items()}
    # costs (turnover and cost drag; no mean return of the real book is printed)
    b1 = C.wkrev_book(P, sig)
    b2 = C.wkrev_book(P, sig, cost_mult=2.0)
    isw = C.in_cell(b1["net"].index, "IS")
    cost_ann = float(np.nanmean(b1["cost"].to_numpy()[isw]) * 52)
    gvol = float(np.nanstd(b1["gross"].to_numpy()[isw], ddof=1) * np.sqrt(52))
    turn = float(np.nanmean(np.abs(np.diff(np.sign(sig), axis=0)) > 0))
    costs = {"cost_per_year_base": cost_ann, "cost_per_year_2x": float(np.nanmean(b2["cost"].to_numpy()[isw]) * 52),
             "gross_vol_IS": gvol, "sharpe_drag_base": cost_ann / gvol if gvol > 0 else None,
             "sharpe_drag_2x": 2 * cost_ann / gvol if gvol > 0 else None, "sign_change_rate_per_week": turn,
             "median_leverage_k": float(np.median(b1["k"][isw])), "weeks_IS": int(isw.sum())}
    # power: planted reversal worlds (returns = real returns circularly shifted + c x reversal sign x weekly vol)
    pw = {}
    hiIS = max(summ["shift"]["IS"]["q95"], summ["flip"]["IS"]["q95"])
    for cc in (0.01, 0.02, 0.03):
        hits, ho_hits = 0, 0
        for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, N_POW):
            P2 = dict(P)
            sh = int(s)
            Rn = np.roll(P["R"], sh, axis=0)
            # rescale the shifted returns to the destination week's vol, then plant the reversal
            ratio = P["SD"] / np.roll(P["SD"], sh, axis=0)
            Rn = Rn * np.where(np.isfinite(ratio), ratio, np.nan)
            sgn = np.vstack([np.full((1, sig.shape[1]), np.nan), sig[:-1]])
            prevsd = P["prev_sd"]
            Rp = Rn + cc * np.nan_to_num(sgn) * prevsd * np.sqrt(5.0)
            P2["R"] = Rp
            bk = C.wkrev_book(P2, sig)
            sc = C.cell_sharpes(bk["net"], cells)
            bt = C.boot_sharpe_centred(bk["net"][C.in_cell(bk["net"].index, "IS")].to_numpy(), 300, rng)
            hi = max(hiIS, C.q(bt, 0.95))
            lo_ok = all(sc[c] >= min(summ["shift"][c]["q05"], summ["flip"][c]["q05"]) for c in C.PER)
            hits += int(sc["IS"] > 0 and sc["IS"] > hi and lo_ok)
            ho_hits += int(sc["HO"] > max(summ["shift"]["HO"]["q95"], summ["flip"]["HO"]["q95"]))
        pw[str(cc)] = {"power": hits / N_POW, "ho_power": ho_hits / N_POW}
        C.log("wkrev power", cc, pw[str(cc)])
    out = {"n": N_WK, "summary": summ, "costs": costs, "power": pw, "secs": round(time.time() - t0, 1)}
    C.save("premise_wkrev.json", out)
    return out


# ============================================================================ D-V11-SPEEDS and the tilt's placebo family
def speeds() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.v11u import common as VC

    fr, _meta, _cls = VC.panel_frames()
    names = VC.official_names(pre.names)
    raws = C.speed_raw(fr, names)
    # XS part exactly as fastv11.signals
    Mx = pre.M
    fin = np.isfinite(Mx)
    w = np.where(fin, M, 0).astype(np.float64)
    n = w.sum(axis=1)
    Mz = np.where(fin, Mx, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (w * Mz).sum(axis=1) / n
        var = (w * (Mz - mean[:, None]) ** 2).sum(axis=1) / (n - 1)
        std = np.sqrt(var)
        good = (n >= max(E.XS_MIN_INSTS, 2)) & np.isfinite(std) & (std != 0)
        Zx = np.where(good[:, None], (Mx - mean[:, None]) / std[:, None], np.nan)
    shares, turns = {}, {}
    isd = C.in_cell(pre.dates, "IS")
    for k, nm in enumerate(pre.names):
        if nm not in raws:
            continue
        rows = pre.rows[k]
        r = raws[nm]
        comb = r.mean(0)
        tsn = E.normalise_signal(comb, cap=None)
        with np.errstate(invalid="ignore", divide="ignore"):
            c_t = np.where(np.abs(comb) > 0, tsn / comb, np.nan)
        comps = [0.5 * c_t * r[p] / 3.0 for p in range(3)] + [0.5 * E.normalise_signal(Zx[rows, k], cap=None)]
        tot = sum(np.nan_to_num(x) for x in comps)
        sel = isd[rows] & np.all([np.isfinite(x) for x in comps], axis=0)
        if sel.sum() < 100:
            continue
        vt = tot[sel].var()
        shares[nm] = [float(np.cov(x[sel], tot[sel])[0, 1] / vt) for x in comps]
        turns[nm] = [float(np.mean(np.abs(np.diff(x[sel]))) * 256 / max(np.mean(np.abs(x[sel])), 1e-12)) for x in comps]
    labels = ["ewmac16_64", "ewmac32_128", "ewmac64_256", "xs_r256"]
    cls = {nm: pre.cls[pre.names.index(nm)] for nm in shares}
    by_cls = {c: {labels[j]: float(np.mean([shares[nm][j] for nm in shares if cls[nm] == c])) for j in range(4)}
              for c in sorted(set(cls.values()))}
    allm = {labels[j]: float(np.mean([shares[nm][j] for nm in shares])) for j in range(4)}
    turn = {labels[j]: float(np.median([turns[nm][j] for nm in turns])) for j in range(4)}
    res = {"share_of_pre_cap_forecast_variance_IS": {"all": allm, "by_class": by_cls}, "turnover_per_year_median": turn,
           "n_markets": len(shares),
           "note": "positions only (forecast components), no P&L; the combined TS forecast is V11's normalised mean of the three raw "
                   "EWMAC price differences, so each speed's share is cov(component, 0.5 TS + 0.5 XS) / var(total) over IS sessions"}
    # placebo family of the tilt: random yearly speed weights (Dirichlet(1, 1, 1)), full engine runs; D = Sharpe - V11's
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    s_off = {c: C.sharpe_d(off[C.in_cell(off.index, c)].to_numpy()) for c in C.CELLS}
    rng = np.random.default_rng(C.SEED + 44)
    D = {c: [] for c in C.CELLS}
    ta = time.time()
    for j in range(N_PLACEBO):
        yw = {y: rng.dirichlet(np.ones(3)) for y in range(2010, 2027)}
        pe = C.tilted_pre(pre, raws, yw)
        x = F.simulate(pe, M, SIGNAL=F.signals(pe, M))["net"]
        for c in C.CELLS:
            D[c].append(C.sharpe_d(x[C.in_cell(x.index, c)].to_numpy()) - s_off[c])
        if j == 0:
            C.log("placebo world secs", round(time.time() - ta, 1))
    np.savez_compressed(C.guard(C.OUT / "tilt_placebo.npz"), **{c: np.asarray(v) for c, v in D.items()})
    summ = {c: {"q05": C.q(v, 0.05), "q95": C.q(v, 0.95), "median": C.q(v, 0.5),
                "q05_c": C.q(np.asarray(v) - np.median(v), 0.05), "q95_c": C.q(np.asarray(v) - np.median(v), 0.95)} for c, v in D.items()}
    lo = min(summ["IS"]["q05"], summ["IS"]["q05_c"])
    hi = max(summ["IS"]["q95"], summ["IS"]["q95_c"])
    cen = np.asarray(D["IS"]) - np.median(D["IS"])
    hoc = np.asarray(D["HO"]) - np.median(D["HO"])
    hih = max(summ["HO"]["q95"], summ["HO"]["q95_c"])
    pw = {str(d): {"power": float(np.mean(cen + d > hi)), "ho_power": float(np.mean(hoc + d > hih))} for d in (0.05, 0.10, 0.20)}
    res["placebo"] = {"n": N_PLACEBO, "summary": summ, "lines_IS_fixed": [lo, hi], "power": pw,
                      "note": "D of random-weight tilts vs V11 per cell (their Sharpe spread, not the real tilt); the run adds the real "
                              "pair's centred stationary bootstrap (mean block 65 sessions)"}
    res["secs"] = round(time.time() - t0, 1)
    C.save("premise_speeds.json", res)
    C.log("speeds done", res["secs"])
    return res


def xcal() -> dict:
    """Held-out false rates of the reversal sleeve's fixed lines: shift worlds against the flip family's lines and vice versa
    (pooled IS support: S > 0 and S > q95; no-period clause with the other family's q05)."""
    a = dict(np.load(C.OUT / "wkrev_nulls.npz"))
    out = {}
    for w, o in (("shift", "flip"), ("flip", "shift")):
        hi = C.q(a[f"{o}|IS"], 0.95)
        los = {c: C.q(a[f"{o}|{c}"], 0.05) for c in C.PER}
        sup = (a[f"{w}|IS"] > 0) & (a[f"{w}|IS"] > hi) & np.all([a[f"{w}|{c}"] >= los[c] for c in C.PER], axis=0)
        con = a[f"{w}|IS"] < C.q(a[f"{o}|IS"], 0.05)
        out[f"{w}_vs_{o}"] = {"false_support": float(sup.mean()), "false_contradict": float(con.mean())}
    C.save("premise_xcal.json", out)
    C.log("xcal", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    out = {}
    for nm in ("build", "nulls", "calib", "power", "wkrev", "speeds", "xcal"):
        p = C.OUT / f"premise_{nm}.json"
        out[nm] = C.load(p.name) if p.is_file() else None
    ck = dict(out["build"]["checks"]) if out["build"] else {}
    if out["calib"]:
        for k in ("shift_worlds", "flip_worlds", "planted_worlds"):
            ck[f"calib_{k}_false_support_le_5pct"] = out["calib"][k]["false_support"] <= 0.05
        ck["calib_planted_no_reversal_le_5pct"] = out["calib"]["planted_worlds"]["false_reversal_all_periods"] <= 0.05
    out["checks"] = ck
    out["all_pass"] = all(ck.values())
    C.save("premise.json", out)
    C.log("assemble", {"n_checks": len(ck), "all_pass": out["all_pass"], "failed": [k for k, v in ck.items() if not v]})
    return out


STEPS = {"build": build, "nulls": nulls, "calib": calib, "power": power, "wkrev": wkrev, "speeds": speeds, "xcal": xcal,
         "assemble": assemble}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STEPS)):
        STEPS[s]()
