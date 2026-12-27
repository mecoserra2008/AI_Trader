"""PAYSCAN D-PAY-5: Coinbase premium convergence (CBP-Z2-7D, class E) and the kimchi premium (descriptive, not screened).

c_t = (Coinbase BTC-USD - Binance BTCUSDT) / Binance at the daily close (compb.prem.cbp_inputs; USDT taken as USD). On days
with |z_t| > 2 (z vs the trailing-365-day mean / sd including day t, >= 180 days, as COMPB) the collector sells the rich
venue and buys the cheap one from pre-positioned inventory and unwinds 7 days later:
  payment = sign(c_t - mu_t) x (c_t - c_t+7);  cost = 2 x (Coinbase taker 40 bp + Binance taker 10 bp) = 100 bp
  (optimistic maker case 2 x (15 + 7.5) = 45 bp as information); capital = 2 x notional.
Kimchi: compb.prem.kimp_premium (Upbit KRW / previous-day USD-KRW vs Binance), log premium; mean, AR(1), half-life only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.payscan import common as C

COST_REAL = 2 * (40e-4 + 10e-4)
COST_OPT = 2 * (15e-4 + 7.5e-4)
HOLD = 7


def rows() -> tuple[list[C.Row], dict]:
    from ai_trader.research.compb import prem as P

    reg = C.load_regimes()
    c, _ = P.cbp_inputs()
    c = c.sort_index()
    c = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq="D"))
    mu = c.rolling(365, min_periods=180).mean()
    sd = c.rolling(365, min_periods=180).std()
    z = (c - mu) / sd
    fut = c.shift(-HOLD)
    ev = (z.abs() > 2) & fut.notna()
    t = c.index[ev.to_numpy()]
    sgn = np.sign((c - mu)[ev]).to_numpy()
    pay = sgn * (c[ev] - fut[ev]).to_numpy()
    di = np.array([C.day_of(x.date()) for x in t]) + 1          # known at the day's close (24:00) -> state of day d+1
    vol, fund, v0 = C.regime_at(reg, di.astype(np.int64) * C.DAY + C.H)
    o = pl.DataFrame({"day": di, "vol": vol, "fund": fund, "v0": v0, "gross": pay, "cost": np.full(len(pay), COST_REAL),
                      "margin": pay - COST_REAL, "cash": np.zeros(len(pay)), "abs_c": np.abs(c[ev].to_numpy())})
    cc = c.dropna()
    cd = np.array([C.day_of(x.date()) for x in cc.index])
    desc = {}
    for sg in ("IS", "HO"):
        m = (cd < C.CUT_D) == (sg == "IS")
        x = cc.to_numpy()[m]
        a = C.ar1(x)
        desc[sg] = {"days": int(m.sum()), "mean_bp": float(x.mean() * 1e4), "mean_abs_bp": float(np.abs(x).mean() * 1e4),
                    "p90_abs_bp": float(np.quantile(np.abs(x), 0.9) * 1e4), "phi": a["phi"], "half_life_days": a["half_life"]}
        oo = o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        desc[sg]["events"] = oo.height
        desc[sg]["margin_optimistic_cost_mean"] = float((oo["gross"] - COST_OPT).mean()) if oo.height else None
        desc[sg]["event_abs_c_bp"] = float(oo["abs_c"].mean() * 1e4) if oo.height else None
    row = C.Row("CBP-Z2-7D", "Coinbase premium |z| > 2, 7-day convergence (pre-positioned two-venue spot)", "E",
                "per event, fraction of one leg's notional", "event", 52, None, 2.0, 7, o, cc.to_numpy(), "day",
                extra={"premium": desc, "cost_real": COST_REAL, "cost_optimistic": COST_OPT, "first_day": str(cc.index.min().date())})
    k = P.kimp_premium("BTC").sort_index()
    kd = np.array([C.day_of(x.date()) for x in k.index])
    kim = {}
    for sg in ("IS", "HO"):
        m = (kd < C.CUT_D) == (sg == "IS")
        x = k.to_numpy()[m]
        a = C.ar1(x)
        kim[sg] = {"days": int(m.sum()), "mean_bp": float(x.mean() * 1e4), "mean_abs_bp": float(np.abs(x).mean() * 1e4), "phi": a["phi"],
                   "half_life_days": a["half_life"]}
    yrs = pd.Series(k.to_numpy(), index=k.index).groupby(k.index.year).mean() * 1e4
    kim["by_year_mean_bp"] = {str(y): float(v) for y, v in yrs.items()}
    return [row], {"KIMCHI-BTC": kim}
