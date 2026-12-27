"""PAYSCAN D-PAY-4 VRP: the option variance risk premium by tenor and moneyness, short side, delta-hedged, after real costs
(class E). Reads OPTW1 / TCAL outputs only (data/research/optw1/o12.parquet, data/research/tcal/{b1,b7,e7}_cal.parquet,
data/research/tcal/fom.parquet); the irreplaceable option files are not opened.

One row per trade, in fractions of the trade's notional q x S0 (~ USD 250k):
  gross   = dec_prem + half_usd + dec_pay + dec_hedge_pnl      (short at mid, D24 taker perp hedge P&L, held to expiry)
  proxy   = gross - short_D24_TAKER_b                            (VOLX half-spread model, fees, hedge cost, funding)
  quoted  = gross - short_D24_TAKER_b of the TCAL calibrated rebuild (same cell, same entry)
  cost    = (proxy + quoted) / 2   (realistic; for B7s / E7s quoted = proxy x the coin's ATM-cell IS mean quoted/proxy ratio)
28-day rows (TCAL first-of-month): payment = ST_mid / SG_mid (net of option fees and hedge at mid: a lower bound on the
gross), cost = mid - bid (quoted spread), margin = the bid-side net.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C

O12 = C.ROOT / "data" / "research" / "optw1" / "o12.parquet"
TCAL = C.ROOT / "data" / "research" / "tcal"
CAP = 250_000.0
CELLS = {"B1": ("VRP-1D-ATM-BTC", "BTC 1-day ATM straddle (prints)", 365, "B1", 5),
         "B7": ("VRP-7D-ATM-BTC", "BTC 7-day ATM straddle (prints)", 52, "B7", 4),
         "B7s": ("VRP-7D-25D-BTC", "BTC 7-day 25-delta strangle, vega-matched", 52, "B7", 4),
         "E7": ("VRP-7D-ATM-ETH", "ETH 7-day ATM straddle (SVI-priced: model risk)", 52, "E7", 4),
         "E7s": ("VRP-7D-25D-ETH", "ETH 7-day 25-delta strangle (SVI-priced: model risk)", 52, "E7", 4)}
CAL_FILE = {"B1": "b1_cal", "B7": "b7_cal", "E7": "e7_cal"}


def _cal(cell: str) -> pl.DataFrame:
    return pl.read_parquet(TCAL / f"{CAL_FILE[cell]}.parquet").filter(pl.col("cell") == cell).select(
        "entry", pl.col("short_D24_TAKER_b").alias("net_cal")).unique("entry", keep="first")


def rows() -> list[C.Row]:
    reg = C.load_regimes()
    o12 = pl.read_parquet(O12)
    out = []
    ratios = {}
    frames = {}
    for cell in ("B1", "B7", "E7", "B7s", "E7s"):
        d = o12.filter(pl.col("cell") == cell).sort("entry")
        days = 1 if cell == "B1" else 7
        notional = d["q"] * d["S0"]
        gross = (d["dec_prem"] + d["half_usd"] + d["dec_pay"] + d["dec_hedge_pnl"]) / notional
        net = d["short_D24_TAKER_b"] / notional
        proxy = gross - net
        f = pl.DataFrame({"entry": d["entry"], "gross": gross, "proxy": proxy, "net_proxy": net, "notional": notional,
                          # RV_real = realised variance summed over the trade's life (OPTW1 fc_tenor); annualise to vol points
                          "vrp_volpts": (d["iv_sig"] - (d["RV_real"] * 365 / days).sqrt()) * 100, "iv": d["iv_sig"] * 100,
                          "rv": (d["RV_real"] * 365 / days).sqrt() * 100})
        if cell in CAL_FILE:
            f = f.join(_cal(cell), on="entry", how="left").with_columns((pl.col("gross") - pl.col("net_cal") / pl.col("notional")).alias("quoted"))
            fi = f.filter((pl.col("entry") < C.CUT) & pl.col("quoted").is_not_null())
            ratios[cell] = float(fi["quoted"].mean() / fi["proxy"].mean())
        else:
            r = ratios[CELLS[cell][3]]
            f = f.with_columns((pl.col("proxy") * r).alias("quoted"))
        f = f.with_columns(pl.coalesce("quoted", pl.col("proxy") * ratios.get(CELLS[cell][3], 1.0)).alias("quoted"))
        frames[cell] = f
    for cell, f in frames.items():
        rid, lab, ppy, _, lag = CELLS[cell]
        di = np.array([C.day_of(x) for x in f["entry"].to_list()])
        ms = di.astype(np.int64) * C.DAY + 8 * C.H
        vol, fund, v0 = C.regime_at(reg, ms)
        cost = (f["proxy"] + f["quoted"]) / 2
        o = pl.DataFrame({"day": di, "vol": vol, "fund": fund, "v0": v0, "gross": f["gross"], "cost": cost, "margin": f["gross"] - cost,
                          "cash": np.zeros(len(di)), "proxy": f["proxy"], "quoted": f["quoted"], "vrp_volpts": f["vrp_volpts"]})
        extra = {"quoted_over_proxy_ratio_used": ratios.get(cell, ratios.get(CELLS[cell][3])), "quoted_imputed": cell not in CAL_FILE}
        for sg in ("IS", "HO"):
            s = o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
            if s.height:
                extra[sg] = {"cost_proxy": float(s["proxy"].mean()), "cost_quoted": float(s["quoted"].mean()),
                             "margin_at_proxy": float((s["gross"] - s["proxy"]).mean()), "margin_at_quoted": float((s["gross"] - s["quoted"]).mean()),
                             "vrp_volpts_mean": float(s["vrp_volpts"].drop_nans().mean()), "vrp_volpts_median": float(s["vrp_volpts"].drop_nans().median()),
                             "share_iv_gt_rv": float((s["vrp_volpts"].drop_nans() > 0).mean())}
        out.append(C.Row(rid, lab, "E", "per trade, fraction of notional (q x S0)", "trade", ppy, ppy, 1.0, lag, o,
                         f["gross"].to_numpy(), "trade", extra=extra))
    fom = pl.read_parquet(TCAL / "fom.parquet").sort("coin", "entry")
    for coin in ("BTC", "ETH"):
        for nm, lab in (("ST", "ATM straddle"), ("SG", "25-delta strangle")):
            d = fom.filter((pl.col("coin") == coin) & pl.col(f"{nm}_mid").is_not_null())
            di = np.array([C.day_of(x) for x in d["entry"].to_list()])
            vol, fund, v0 = C.regime_at(reg, di.astype(np.int64) * C.DAY + 8 * C.H)
            g = d[f"{nm}_mid"] / CAP
            m = d[f"{nm}_bid"] / CAP
            o = pl.DataFrame({"day": di, "vol": vol, "fund": fund, "v0": v0, "gross": g, "cost": g - m, "margin": m, "cash": np.zeros(len(di))})
            out.append(C.Row(f"VRP-28D-{'ATM' if nm == 'ST' else '25D'}-{coin}", f"{coin} 28-day {lab}, first of month, Tardis quotes",
                             "E", "per trade, fraction of CAP (payment net of fees and hedge at mid: lower bound)", "trade", 12, 12, 1.0, 2,
                             o, g.to_numpy(), "trade", extra={"iv_atm_mean_IS": float(d.filter(pl.col("entry") < C.CUT)["iv_atm"].mean())}))
    return out
