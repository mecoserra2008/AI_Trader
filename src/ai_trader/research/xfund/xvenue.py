"""XFUND D-XFUND-1 / 2: the Bybit-vs-Binance perp funding spread collected by a delta-neutral cross-venue pair.

Per coin-day d (block XFUND):
  s_d     = F_BY,d - F_BN,d (sums of rates settled in (01:00 d, 01:00 d+1])
  sign_d  = sign(mean s over d-7 .. d-1, >= 5 valid days) (point in time; 0 = flat). XF-DN-30: 30 days, >= 21 valid.
            XF-ORACLE: sign(s_d) (same day; not collectable, the upper bound of the gross).
  gross   = sign_d x (s_d + r_BN,d - r_BY,d), r = P_d+1 / P_d - 1 at the 01:00 closes (dollar P&L, simple returns)
  cost    = |sign_d - sign_d-1| x (c_BY + c_BN) + |r_BY - r_BN| / 2 x (c_BY + c_BN)
            c_BY = 5.5 bp + tier, c_BN = 5.0 bp + tier, tier by the trailing 30-day median Bybit daily turnover
            (2 / 6 / 16 bp at >= 100 M / >= 20 M / else); maker legs 3.3 bp each (information)
  capital = 1.0 per unit notional (L = 2 on each venue); cash = TB3MS x capital / 365
Coin-days are valid when both 01:00 closes exist on d and d+1, |ln(P_BY / P_BN)| <= 5 % on both, and each venue settled
at least once in the window. Daily equal-weight cross-section over valid coins with sign != 0 (>= 3 names).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C
from ai_trader.research.xfund import data as XD

BY_TAKER, BN_TAKER, MAKER_LEG = 5.5e-4, 5.0e-4, 3.3e-4
TIERS = ((100e6, 2e-4), (20e6, 6e-4), (0.0, 16e-4))
GUARD = 0.05
CAP = 1.0
CAP_SENS = {"L1": 2.0, "L3": 2.0 / 3.0}
H_SENS = (30.0, 90.0, 180.0)


def tier_of(med: np.ndarray) -> np.ndarray:
    out = np.full(med.shape, TIERS[-1][1])
    for lo, c in reversed(TIERS):
        out = np.where(np.nan_to_num(med, nan=0.0) >= lo, c, out)
    return out


def med30(T: np.ndarray) -> np.ndarray:
    """Median daily turnover over the 30 days strictly before d (days with turnover > 0)."""
    out = np.full(T.shape, np.nan)
    for t in range(1, T.shape[0]):
        w = T[max(0, t - 30): t]
        w = np.where(w > 0, w, np.nan)
        with np.errstate(all="ignore"):
            ok = np.isfinite(w).any(0)
            if ok.any():
                out[t, ok] = np.nanmedian(w[:, ok], 0)
    return out


def trailing_sign(s: np.ndarray, win: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """sign and value of the mean of s over rows d-win .. d-1 (>= min_n finite), 0 / NaN otherwise."""
    D, K = s.shape
    fin = np.isfinite(s)
    cs = np.vstack([np.zeros((1, K)), np.cumsum(np.where(fin, s, 0.0), 0)])
    cn = np.vstack([np.zeros((1, K)), np.cumsum(fin, 0)])
    idx = np.arange(D)
    lo = np.maximum(idx - win, 0)
    tot = cs[idx] - cs[lo]
    cnt = cn[idx] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(cnt >= min_n, tot / np.maximum(cnt, 1), np.nan)
    return np.where(np.isfinite(m), np.sign(m), 0.0), m


def core(P: dict, mode: str = "trail7", legs: str = "taker", amort: float | None = None) -> dict:
    """Per coin-day arrays (rows = days[:-1]) for one variant. Pure function of the panel."""
    PBY, PBN = P["PBY"], P["PBN"]
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.log(PBY / PBN)
    pok = np.isfinite(b) & (np.abs(b) <= GUARD)
    s = np.where((P["nBY"] > 0) & (P["nBN"] > 0), P["FBY"] - P["FBN"], np.nan)
    if mode == "oracle":
        sign = np.where(np.isfinite(s), np.sign(s), 0.0)
        tm = s
    else:
        win, mn = {"trail7": (7, 5), "trail30": (30, 21)}[mode]
        sign, tm = trailing_sign(s, win, mn)
    with np.errstate(invalid="ignore", divide="ignore"):
        rBY = PBY[1:] / PBY[:-1] - 1
        rBN = PBN[1:] / PBN[:-1] - 1
    vok = pok[:-1] & pok[1:] & np.isfinite(rBY) & np.isfinite(rBN)
    sg, ss = sign[:-1], s[:-1]
    ok = vok & (sg != 0) & np.isfinite(ss)
    if legs == "maker":
        cBY = np.full(sg.shape, MAKER_LEG)
        cBN = np.full(sg.shape, MAKER_LEG)
    else:
        tr = tier_of(med30(P["TURN"]))[:-1]
        cBY, cBN = BY_TAKER + tr, BN_TAKER + tr
    csum = cBY + cBN
    prev = np.vstack([np.zeros((1, sg.shape[1])), sg[:-1]])
    trade = np.abs(sg - prev) * csum
    rebal = np.abs(np.nan_to_num(rBY) - np.nan_to_num(rBN)) / 2 * csum
    cost = (2 * csum / amort if amort else trade) + rebal
    fcomp = sg * ss
    bcomp = sg * (rBN - rBY)
    gross = fcomp + bcomp
    return {"ok": ok, "sign": sg, "s": ss, "tm": tm[:-1], "gross": np.where(ok, gross, np.nan), "fund": np.where(ok, fcomp, np.nan),
            "basis": np.where(ok, bcomp, np.nan), "cost": np.where(ok, cost, np.nan), "crt": np.where(ok, 2 * csum, np.nan),
            "b": b[:-1], "pok": pok[:-1]}


def xs(x: np.ndarray, ok: np.ndarray, min_n: int = 3) -> tuple[np.ndarray, np.ndarray]:
    cnt = ok.sum(1)
    with np.errstate(invalid="ignore"):
        m = np.where(cnt >= min_n, np.nansum(np.where(ok, x, 0.0), 1) / np.maximum(cnt, 1), np.nan)
    return m, cnt


def _frame(P: dict, R: dict, reg: dict, cap: float = CAP) -> pl.DataFrame:
    d = P["days"][:-1]
    g, cnt = xs(R["gross"], R["ok"])
    c, _ = xs(R["cost"], R["ok"])
    f, _ = xs(R["fund"], R["ok"])
    bb, _ = xs(R["basis"], R["ok"])
    crt, _ = xs(R["crt"], R["ok"])
    rate, _ = xs(R["fund"], R["ok"])
    keep = np.isfinite(g)
    ms = d.astype(np.int64) * C.DAY + C.H
    vol, fund, v0 = C.regime_at(reg, ms)
    tb = C.tbill_day(d)
    return pl.DataFrame({"day": d[keep], "vol": vol[keep], "fund": fund[keep], "v0": v0[keep], "gross": g[keep], "cost": c[keep],
                         "margin": g[keep] - c[keep], "cash": tb[keep] * cap / 365, "funding": f[keep], "basis": bb[keep],
                         "crt": crt[keep], "rate": rate[keep], "names": cnt[keep]})


def _seg(o: pl.DataFrame, sg: str) -> pl.DataFrame:
    return o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))


def pooled_ar1_within(x: np.ndarray) -> dict:
    """AR(1) with coin fixed effects (coin-demeaned, pooled pairs) and the raw pooled AR(1) (one intercept)."""
    a_l, b_l, ra, rb = [], [], [], []
    for k in range(x.shape[1]):
        v = x[:, k]
        p, q = v[:-1], v[1:]
        m = np.isfinite(p) & np.isfinite(q)
        if m.sum() < 30:
            continue
        mu = np.nanmean(v)
        a_l.append(p[m] - mu)
        b_l.append(q[m] - mu)
        ra.append(p[m])
        rb.append(q[m])
    if not a_l:
        return {}
    a, b = np.concatenate(a_l), np.concatenate(b_l)
    phi = float(a @ b / (a @ a))
    A, B = np.concatenate(ra), np.concatenate(rb)
    phr = float(np.cov(A, B, bias=True)[0, 1] / np.var(A))
    return {"phi_within": phi, "half_life_within_steps": C.half_life(phi), "phi_raw": phr, "half_life_raw_steps": C.half_life(phr),
            "pairs": int(len(a))}


def sign_runs(sign: np.ndarray) -> dict:
    runs = []
    for k in range(sign.shape[1]):
        v = sign[:, k]
        nz = np.flatnonzero(v != 0)
        if len(nz) < 2:
            continue
        v = v[nz[0]: nz[-1] + 1]
        ch = np.flatnonzero(np.diff(v) != 0)
        edges = np.r_[0, ch + 1, len(v)]
        runs += [e - s for s, e in zip(edges[:-1], edges[1:], strict=True) if v[s] != 0]
    return {"mean_run_days": float(np.mean(runs)) if runs else float("nan"), "median_run_days": float(np.median(runs)) if runs else float("nan"),
            "runs": len(runs)}


def per_coin(P: dict, R: dict) -> dict:
    d = P["days"][:-1]
    tb = C.tbill_day(d) * CAP / 365
    res = {}
    for k, s in enumerate(P["syms"].tolist()):
        ok = R["ok"][:, k]
        if ok.sum() < 30:
            continue
        x = (R["gross"][:, k] - R["cost"][:, k] - tb)
        ent = {}
        for sg, msk in (("IS", d < C.CUT_D), ("HO", d >= C.CUT_D)):
            m = ok & msk
            xx = x[m]
            if len(xx) < 10:
                ent[sg] = {"n": int(len(xx))}
                continue
            lag = C.lag_for(C.ar1(xx)["half_life"], 7)
            iv = C.interval(xx, lag)
            ent[sg] = {"n": int(len(xx)), "mean_after_cash": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                       "ann_pct": iv["mean"] * 36500, "gross_ann_pct": float(np.nanmean(R["gross"][m, k]) * 36500),
                       "funding_ann_pct": float(np.nanmean(R["fund"][m, k]) * 36500), "basis_ann_pct": float(np.nanmean(R["basis"][m, k]) * 36500),
                       "cost_ann_pct": float(np.nanmean(R["cost"][m, k]) * 36500)}
        sv = R["s"][:, k]
        ent["mean_s_ann_pct"] = float(np.nanmean(sv) * 36500)
        ent["mean_abs_s_ann_pct"] = float(np.nanmean(np.abs(sv)) * 36500)
        held = R["sign"][:, k][R["sign"][:, k] != 0]
        ent["share_bybit_higher"] = float((held > 0).mean()) if len(held) else float("nan")
        res[s] = ent
    cnt = {"coins": len(res)}
    for sg in ("IS", "HO"):
        cnt[f"{sg}_positive"] = sum(1 for v in res.values() if v[sg].get("mean_after_cash", -1) > 0)
        cnt[f"{sg}_lo_positive"] = sum(1 for v in res.values() if v[sg].get("lo", -1) > 0)
    hoq = {k: v for k, v in res.items() if v["HO"].get("n", 0) >= 60 and "mean_after_cash" in v["IS"]}
    cnt["with_HO_ge60"] = len(hoq)
    cnt["both_positive"] = sorted(k for k, v in hoq.items() if v["IS"]["mean_after_cash"] > 0 and v["HO"]["mean_after_cash"] > 0)
    cnt["both_negative"] = len([k for k, v in hoq.items() if v["IS"]["mean_after_cash"] < 0 and v["HO"]["mean_after_cash"] < 0])
    cnt["IS_lo_pos_and_HO_pos"] = sorted(k for k, v in hoq.items() if v["IS"].get("lo", -1) > 0 and v["HO"]["mean_after_cash"] > 0)
    return {"coins": res, "counts": cnt}


def basis_stats(P: dict) -> dict:
    """Hourly cross-venue price basis per coin (L40): mean, mean |b|, sd (bp), within-coin AR(1) in hours, share above cost."""
    hr = XD.load_hourly()
    d = P["days"]
    tr = tier_of(med30(P["TURN"]))
    csum_day = BY_TAKER + BN_TAKER + 2 * tr
    res, pool_a, pool_b = {}, [], []
    for k, s in enumerate(P["syms"].tolist()):
        if s not in hr:
            continue
        t, b = hr[s]
        good = np.isfinite(b) & (np.abs(b) <= GUARD)
        di = (t - 1) // C.DAY
        j = np.clip(di - d[0], 0, len(d) - 1)
        cs = csum_day[j, k]
        ent = {}
        for sg, msk in (("IS", di < C.CUT_D), ("HO", di >= C.CUT_D)):
            m = good & msk
            if m.sum() < 100:
                continue
            bb = b[m]
            ent[sg] = {"hours": int(m.sum()), "mean_bp": float(bb.mean() * 1e4), "mean_abs_bp": float(np.abs(bb).mean() * 1e4),
                       "sd_bp": float(bb.std() * 1e4), "share_abs_gt_cost": float((np.abs(bb) > cs[m]).mean()),
                       "excluded_guard": int((np.isfinite(b) & ~good & msk).sum())}
        cons = np.r_[False, (np.diff(t) == C.H)] & good & np.r_[False, good[:-1]]
        if cons.sum() > 100:
            mu = b[good].mean()
            pool_a.append(b[np.flatnonzero(cons) - 1] - mu)
            pool_b.append(b[cons] - mu)
        res[s] = ent
    out = {"coins": res}
    if pool_a:
        a, bq = np.concatenate(pool_a), np.concatenate(pool_b)
        phi = float(a @ bq / (a @ a))
        out["pooled_within_phi_hourly"] = phi
        out["pooled_half_life_hours"] = C.half_life(phi)
    for sg in ("IS", "HO"):
        v = [e[sg] for e in res.values() if sg in e]
        if v:
            out[f"{sg}_median_coin"] = {k: float(np.median([x[k] for x in v])) for k in ("mean_bp", "mean_abs_bp", "sd_bp", "share_abs_gt_cost")}
    return out


def buckets(P: dict, R: dict) -> dict:
    """Margin (after cash) by the day's cross-sectional tercile of |trailing mean spread| among held coins (point in time)."""
    d = P["days"][:-1]
    tb = C.tbill_day(d) * CAP / 365
    a = np.abs(R["tm"])
    res = {"IS": {}, "HO": {}}
    lab = np.full(a.shape, -1)
    for t in range(a.shape[0]):
        m = R["ok"][t] & np.isfinite(a[t])
        if m.sum() < 6:
            continue
        q1, q2 = np.quantile(a[t, m], [1 / 3, 2 / 3])
        lab[t, m] = np.where(a[t, m] < q1, 0, np.where(a[t, m] > q2, 2, 1))
    for sg, msk in (("IS", d < C.CUT_D), ("HO", d >= C.CUT_D)):
        for q, nm in enumerate(("small", "mid", "large")):
            sel = (lab == q) & msk[:, None]
            x = np.where(sel, R["gross"] - R["cost"], np.nan)
            row = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in x]) - tb
            row = row[np.isfinite(row)]
            if len(row) < 10:
                continue
            iv = C.interval(row, C.lag_for(C.ar1(row)["half_life"], 7))
            res[sg][nm] = {"days": int(len(row)), "after_cash_ann_pct": iv["mean"] * 36500, "lo_ann_pct": iv["lo"] * 36500,
                           "gross_ann_pct": float(np.nanmean(np.where(sel, R["gross"], np.nan)) * 36500),
                           "abs_trailing_spread_ann_pct": float(np.nanmean(np.where(sel, a, np.nan)) * 36500)}
    return res


def _sens(P: dict, reg: dict) -> dict:
    out = {}
    for h in H_SENS:
        o = _frame(P, core(P, "trail7", "taker", amort=h), reg)
        out[f"amortised_H{int(h)}"] = {sg: float((_seg(o, sg)["margin"] - _seg(o, sg)["cash"]).mean() * 36500) for sg in ("IS", "HO")}
    o = _frame(P, core(P, "trail7", "maker"), reg)
    out["maker_legs"] = {sg: float((_seg(o, sg)["margin"] - _seg(o, sg)["cash"]).mean() * 36500) for sg in ("IS", "HO")}
    for nm, cap in CAP_SENS.items():
        o = _frame(P, core(P, "trail7"), reg, cap)
        out[f"capital_{nm}"] = {sg: float((_seg(o, sg)["margin"] - _seg(o, sg)["cash"]).mean() * 36500) for sg in ("IS", "HO")}
    return out


def _row(rid: str, label: str, o: pl.DataFrame, screened: bool, extra: dict) -> C.Row:
    return C.Row(rid, label, "C-cash", "per day per unit notional of one leg (fraction)", "day", 365, 365, CAP, 7, o,
                 o["rate"].to_numpy(), "day", screened=screened, rt_cost=float(_seg(o, "IS")["crt"].mean()) if _seg(o, "IS").height else float("nan"),
                 hold_days=float("nan"), extra=extra)


def components(o: pl.DataFrame) -> dict:
    res = {}
    for sg in ("IS", "HO"):
        s = _seg(o, sg)
        if s.height:
            res[sg] = {"funding_ann_pct": float(s["funding"].mean() * 36500), "basis_ann_pct": float(s["basis"].mean() * 36500),
                       "cost_ann_pct": float(s["cost"].mean() * 36500), "cash_ann_pct": float(s["cash"].mean() * 36500),
                       "mean_names": float(s["names"].mean()), "mean_crt_bp": float(s["crt"].mean() * 1e4)}
    return res


def rows() -> tuple[list[C.Row], dict]:
    reg = C.load_regimes()
    P = XD.load("L40")
    R = core(P, "trail7")
    o = _frame(P, R, reg)
    s_full = np.where((P["nBY"] > 0) & (P["nBN"] > 0), P["FBY"] - P["FBN"], np.nan)
    pers = {"s": pooled_ar1_within(s_full), "abs_s": pooled_ar1_within(np.abs(s_full)), "sign_runs": sign_runs(R["sign"]),
            "excluded_guard_coin_days": int((np.isfinite(R["b"]) & ~R["pok"]).sum())}
    ex = {"components": components(o), "persistence_info": pers, "sensitivities_after_cash_ann_pct": _sens(P, reg)}
    out = [_row("XF-DN", "cross-venue funding pair (Bybit vs Binance), trailing 7-day sign, L40", o, True, ex)]
    desc = {"XF-PER-COIN": per_coin(P, R), "XF-BASIS-HOURLY": basis_stats(P), "XF-BUCKETS": buckets(P, R)}
    for mode, rid, lab in (("trail30", "XF-DN-30", "trailing 30-day sign, L40 (information)"),
                           ("oracle", "XF-ORACLE", "same-day sign, L40: not collectable, upper bound of the gross (information)")):
        oo = _frame(P, core(P, mode), reg)
        out.append(_row(rid, lab, oo, False, {"components": components(oo)}))
    try:
        PW = XD.load("W180")
        RW = core(PW, "trail7")
        ow = _frame(PW, RW, reg)
        out.append(_row("XF-DN-W", "same rule on W180 (altwk raw Bybit + relx Binance, 2024-12 ..; information)", ow, False,
                        {"components": components(ow), "universe": int(len(PW["syms"]))}))
        desc["XF-W-PER-COIN"] = {"counts": per_coin(PW, RW)["counts"]}
    except FileNotFoundError as e:                    # pragma: no cover
        desc["XF-W-PER-COIN"] = {"missing": str(e)}
    return out, desc


def dsr_info(o: pl.DataFrame, n_trials: int) -> dict:
    from scipy.stats import kurtosis, skew

    from ai_trader.research.carryx.xs import dsr

    x = (_seg(o, "IS")["margin"] - _seg(o, "IS")["cash"]).to_numpy()
    x = x[np.isfinite(x)]
    if len(x) < 30 or x.std() == 0:
        return {}
    sr = float(x.mean() / x.std(ddof=1))
    return {"sr_ann": sr * math.sqrt(365), "n": int(len(x)), "N": n_trials,
            "dsr": dsr(sr, len(x), n_trials, 1.0 / (len(x) - 1), float(skew(x)), float(kurtosis(x, fisher=False)))}
