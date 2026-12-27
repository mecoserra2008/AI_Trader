"""PAYSCAN D-PAY-1 FUND-DN (delta-neutral funding: long Bybit spot, short linear perp) and D-PAY-2 FUND-N (naked short perp).

Universe: the 23 CARRY-F names with Bybit spot. Both legs priced at the 01:00 UTC close of day d (perp: CARRYX L panel
xs_daily_L; spot: CARRY-F raw + forward 1h caches via carryx.basis.load_spot). Per coin-day:
  funding  F_d = rates settled in (01:00 d, 01:00 d+1], received by the short
  basis    (S_d+1 / S_d - 1) - (P_d+1 / P_d - 1)       (FUND-DN only; the spot-perp basis component; simple returns
                                                        because this is dollar P&L of a daily-rebalanced position)
  short    -(P_d+1 / P_d - 1)                          (FUND-N price component)
Costs: FUND-DN round trip 2 x (spot 10 bp + tier by 30-day median spot turnover + perp 7.5 bp); FUND-N 2 x 7.5 bp; both
amortised over H = 90 days (30 / 180 as sensitivities). Cash (FUND-DN, C-cash): TB3MS x 1.5 per unit notional.
Daily equal-weight cross-section over names with both legs fresh.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C

H_REF = 90.0
H_SENS = (30.0, 180.0)
CAP_DN = 1.5


def _tier(v: float) -> float:
    for lo, c in C.SPOT_TIERS:
        if v >= lo:
            return c
    return C.SPOT_TIERS[-1][1]


def panel() -> dict:
    from ai_trader.research.carryx import basis as B
    from ai_trader.research.carryx import xs as X

    dl = X.panel("L")
    names = [s for s in dl.syms if (B.SPOT[0] / f"{s}.parquet").is_file()]
    D = len(dl.days)
    S = np.full((D, len(names)), np.nan)
    ST = np.zeros((D, len(names)))
    P = np.full((D, len(names)), np.nan)
    Fd = np.full((D, len(names)), np.nan)
    for j, s in enumerate(names):
        k = dl.syms.index(s)
        sp = B.load_spot(s[:-4])
        t01 = dl.days.astype(np.int64) * C.DAY                       # bar opening 00:00 closes at 01:00
        i = np.searchsorted(sp["ts"], t01)
        ok = (i < len(sp["ts"])) & (sp["ts"][np.minimum(i, len(sp["ts"]) - 1)] == t01)
        S[ok, j] = sp["close"][i[ok]]
        dd = (sp["ts"] // C.DAY - dl.days[0]).astype(np.int64)
        m = (dd >= 0) & (dd < D)
        np.add.at(ST[:, j], dd[m], sp["turn"][m])
        P[:, j] = np.where(dl.fresh[:, k], dl.C[:, k], np.nan)
        first_f = dl.fund[s][0][0] if s in dl.fund and len(dl.fund[s][0]) else None
        if first_f is not None:
            live = (dl.days.astype(np.int64) * C.DAY + C.H) >= first_f
            Fd[live, j] = dl.F[live, k]
    return {"days": dl.days, "names": names, "S": S, "ST": ST, "P": P, "F": Fd}


def _med30(ST: np.ndarray) -> np.ndarray:
    out = np.full(ST.shape, np.nan)
    for t in range(30, ST.shape[0]):
        w = ST[t - 30: t]
        w = np.where(w > 0, w, np.nan)
        out[t] = np.nanmedian(w, 0)
    return out


def rows() -> list[C.Row]:
    pn = panel()
    days, S, P, F, ST = pn["days"], pn["S"], pn["P"], pn["F"], pn["ST"]
    reg = C.load_regimes()
    n = len(days) - 1
    rS = np.log(S[1:] / S[:-1])
    rP = np.log(P[1:] / P[:-1])
    f = F[:-1]
    okdn = np.isfinite(rS) & np.isfinite(rP) & np.isfinite(f)
    med = _med30(ST)[:-1]
    crt_dn = 2 * (C.SPOT_FEE + np.vectorize(_tier)(np.nan_to_num(med, nan=0.0)) + C.PERP_TAKER)
    crt_n = 2 * C.PERP_TAKER

    def xs_mean(x, ok):
        x = np.where(ok, x, np.nan)
        cnt = ok.sum(1)
        with np.errstate(invalid="ignore"):
            return np.where(cnt >= 3, np.nansum(x, 1) / np.maximum(cnt, 1), np.nan), cnt

    fund_dn, cnt_dn = xs_mean(f, okdn)
    basis_dn, _ = xs_mean(np.expm1(rS) - np.expm1(rP), okdn)      # dollar P&L: simple returns
    crt_dn_m, _ = xs_mean(np.broadcast_to(crt_dn, f.shape) if np.ndim(crt_dn) else np.full(f.shape, crt_dn), okdn)
    fund_n, cnt_n = xs_mean(f, okdn)       # registered: same names and days as FUND-DN
    short_n, _ = xs_mean(-np.expm1(rP), okdn)
    sd_short = np.array([np.nanstd(np.where(okdn[t], -np.expm1(rP[t]), np.nan)) if okdn[t].sum() >= 3 else np.nan for t in range(n)])
    d = days[:-1]
    ms = d.astype(np.int64) * C.DAY + C.H
    vol, fund, v0 = C.regime_at(reg, ms)
    tb = C.tbill_day(d)
    out = []

    # FUND-DN
    g = fund_dn + basis_dn
    keep = np.isfinite(g)
    base = {"day": d[keep], "vol": vol[keep], "fund": fund[keep], "v0": v0[keep]}
    cost = crt_dn_m[keep] / H_REF
    o = pl.DataFrame({**base, "gross": g[keep], "cost": cost, "margin": g[keep] - cost, "cash": tb[keep] * CAP_DN / 365,
                      "funding": fund_dn[keep], "basis": basis_dn[keep], "names": cnt_dn[keep]})
    sens = {f"H{int(h)}": {sg: float(np.nanmean((o["gross"] - o["cost"] * H_REF / h - o["cash"]).filter(o["day"] < C.CUT_D if sg == "IS" else o["day"] >= C.CUT_D)))
                           for sg in ("IS", "HO")} for h in H_SENS}
    comp = {sg: {"funding_ann_pct": float(o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))["funding"].mean() * 36500),
                 "basis_ann_pct": float(o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))["basis"].mean() * 36500),
                 "cash_ann_pct_notional": float(o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))["cash"].mean() * 36500 / CAP_DN),
                 "mean_names": float(o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))["names"].mean())} for sg in ("IS", "HO")}
    # pooled per-coin AR(1) of daily funding (information)
    pooled = []
    for j in range(F.shape[1]):
        x = F[:, j]
        x = x - np.nanmean(x)
        pooled.append(np.c_[x[:-1], x[1:]])
    pp = np.vstack(pooled)
    pp = pp[np.isfinite(pp).all(1)]
    phi_pool = float((pp[:, 0] @ pp[:, 1]) / (pp[:, 0] @ pp[:, 0]))
    out.append(C.Row("FUND-DN", "delta-neutral funding, long spot / short perp, L23 equal weight", "C-cash",
                     "per day per unit notional (fraction)", "day", 365, 365, CAP_DN, 7, o, fund_dn[keep], "day",
                     rt_cost=float(np.nanmean(crt_dn_m[keep])), hold_days=H_REF,
                     extra={"components": comp, "hold_sensitivity_screen_mean_per_day": sens, "pooled_per_coin_phi_demeaned": phi_pool,
                            "pooled_half_life_days": C.half_life(phi_pool), "names": pn["names"]}))

    # FUND-N
    tot = fund_n + short_n
    keep = np.isfinite(tot)
    cost = np.full(keep.sum(), crt_n / H_REF)
    o2 = pl.DataFrame({"day": d[keep], "vol": vol[keep], "fund": fund[keep], "v0": v0[keep], "gross": fund_n[keep], "cost": cost,
                       "margin": tot[keep] - cost, "cash": np.zeros(keep.sum()), "funding": fund_n[keep], "price": short_n[keep],
                       "sd_short": sd_short[keep]})
    fpr = {}
    for sg in ("IS", "HO"):
        s = o2.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        fpr[sg] = {"funding_ann_pct": float(s["funding"].mean() * 36500), "price_ann_pct": float(s["price"].mean() * 36500),
                   "funding_per_unit_price_risk_ann": float(s["funding"].mean() / s["price"].std() * np.sqrt(365)),
                   "funding_per_unit_single_coin_risk_ann": float(s["funding"].mean() / np.sqrt(np.nanmean(s["sd_short"].to_numpy() ** 2)) * np.sqrt(365))}
    out.append(C.Row("FUND-N", "naked short perp: funding received + the short's price P&L, L23 equal weight", "C",
                     "per day per unit notional (fraction)", "day", 365, 365, 1.0, 7, o2, fund_n[keep], "day",
                     rt_cost=crt_n, hold_days=H_REF, extra={"decomposition": fpr}))
    return out
