"""PAYSCAN D-PAY-3 BASIS-Q: inverse quarterly cash-and-carry basis, BTC and ETH (class L).

Daily at 01:00 UTC (spot close and future close of the bar opening 00:00): the listed quarterly with 14 <= tau <= 200 days
nearest 90 days to expiry and a fresh bar with volume (D-CARRYX-2 rule). Payment = ln(F / S) x 365 / tau (locked to expiry;
coins are the collateral). Cost = c_rt x 365 / tau, c_rt = 2 x (spot 10 bp + tier) + future 5.5 bp + tier + delivery 5 bp
(carryx.basis tiers). Cash = TB3MS (capital = notional). Per unit risk: annualised margin / annualised sd of the daily
mark-to-market return d ln(S / F) on the same contract. Loaders and tiers are carryx.basis's.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C


def series(coin: str) -> pl.DataFrame:
    from ai_trader.research.carryx import basis as B

    sp, futs = B.load_spot(coin), B.load_futures(coin)
    rows = []
    for di in range((B.FIRST_DAY - B.EPOCH).days, (B.LAST_DAY - B.EPOCH).days + 1):
        t = di * C.DAY
        s = B._at(sp["ts"], sp["close"], t)
        if not np.isfinite(s):
            continue
        cands = []
        for k, F in enumerate(futs):
            tau = (F["exp"] - (t + C.H)) / C.DAY
            if not (B.TAU_MIN <= tau <= B.TAU_MAX):
                continue
            j = np.searchsorted(F["ts"], t)
            if j >= len(F["ts"]) or F["ts"][j] != t or F["vol"][j] <= 0:
                continue
            cands.append((abs(tau - 90), k, tau, float(F["close"][j])))
        if not cands:
            continue
        _, k, tau, f = min(cands)
        c_spot = B.SPOT_FEE + B._tier(B._med30(sp["ts"], sp["turn"], t), B.SPOT_TIERS)
        mv = B._med30(futs[k]["ts"], futs[k]["vol"], t)
        c_fut = B.FUT_TAKER + B._tier(mv if np.isfinite(mv) else 0.0, B.FUT_TIERS)
        c_rt = 2 * c_spot + c_fut + B.DELIVERY
        rows.append({"day": di, "k": k, "tau": tau, "S": s, "F": f, "basis_ann": math.log(f / s) * 365 / tau, "c_rt": c_rt,
                     "cost_ann": c_rt * 365 / tau})
    d = pl.DataFrame(rows).sort("day")
    # mark-to-market of the hedged position on the same contract, day d -> d+1
    mtm = np.full(d.height, np.nan)
    S, F, K, D = d["S"].to_numpy(), d["F"].to_numpy(), d["k"].to_numpy(), d["day"].to_numpy()
    for i in range(d.height - 1):
        if K[i + 1] == K[i] and D[i + 1] == D[i] + 1:
            mtm[i] = math.log(S[i + 1] / F[i + 1]) - math.log(S[i] / F[i])
        elif D[i + 1] == D[i] + 1:                                 # roll: price the old contract on day d+1
            fk = futs[K[i]]
            j = np.searchsorted(fk["ts"], int(D[i + 1]) * C.DAY)
            if j < len(fk["ts"]) and fk["ts"][j] == int(D[i + 1]) * C.DAY:
                mtm[i] = math.log(S[i + 1] / float(fk["close"][j])) - math.log(S[i] / F[i])
    return d.with_columns(pl.Series("mtm", mtm))


def rows() -> list[C.Row]:
    reg = C.load_regimes()
    out = []
    for coin in ("BTC", "ETH"):
        d = series(coin)
        di = d["day"].to_numpy()
        vol, fund, v0 = C.regime_at(reg, di.astype(np.int64) * C.DAY + C.H)
        tb = C.tbill_day(di)
        o = pl.DataFrame({"day": di, "vol": vol, "fund": fund, "v0": v0, "gross": d["basis_ann"], "cost": d["cost_ann"],
                          "margin": d["basis_ann"] - d["cost_ann"], "cash": tb, "tau": d["tau"], "mtm": d["mtm"]})
        risk = {}
        extra = {"mean_tau": float(d["tau"].mean()), "mean_c_rt_bp": float(d["c_rt"].mean() * 1e4)}
        for sg in ("IS", "HO"):
            s = o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
            if s.height:
                sd = float(np.nanstd(s["mtm"].to_numpy(), ddof=1) * math.sqrt(365))
                risk[sg] = float((s["margin"] - s["cash"]).mean() / sd) if sd > 0 else float("nan")
                extra[f"mtm_vol_ann_pct_{sg}"] = sd * 100
                extra[f"share_basis_gt_cost_plus_cash_{sg}"] = float((s["gross"] > s["cost"] + s["cash"]).mean())
        out.append(C.Row(f"BASIS-Q-{coin}", f"{coin} inverse quarterly cash-and-carry (nearest-90-day contract)", "L",
                         "annualised rate per day of observation (fraction per year)", "day", 365, 1.0, 1.0, 7, o,
                         d["basis_ann"].to_numpy(), "day", rt_cost=float(d["c_rt"].mean()), hold_days=float(d["tau"].mean()),
                         extra=extra, risk_override=risk))
    return out
