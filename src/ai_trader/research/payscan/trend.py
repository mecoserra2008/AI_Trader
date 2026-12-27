"""PAYSCAN D-PAY-9 TREND: the trend premium as the benchmark row (class E).

Trade level (TREND-L20): FUNDR trades_A0 (spec A L20, the walk behind the v1c coin streams); r = net R (fees and funding
included), fund_r = funding R (negative = paid). Cost R = (c_in + c_out) / (d + c_in + c_out), c_in = 3.3 bp, c_out = 7.5 bp,
d = 1 - exp(-4 sigma4) (long) or exp(4 sigma4) - 1 (short), sigma4 from the FUNDR frame at the entry close. Gross price
payment = r - fund_r + cost R; cost = cost R - fund_r; margin = r. Interval cluster-robust by entry ISO week.
Book level (TREND-V1C, information): Book v1c daily net returns; payment per unit risk = Sharpe.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C

FR = C.ROOT / "data" / "research" / "fundr"
C_IN, C_OUT = 3.3e-4, 7.5e-4


def rows() -> list[C.Row]:
    reg = C.load_regimes()
    t = pl.read_parquet(FR / "trades_A0.parquet").filter(pl.col("closed"))
    sig = np.full(t.height, np.nan)
    for s in t["sym"].unique().to_list():
        fr = pl.read_parquet(FR / "frames" / f"{s}.parquet").sort("close_ms")
        idx = np.where((t["sym"] == s).to_numpy())[0]
        em = t["entry_ms"].to_numpy()[idx]
        j = np.searchsorted(fr["close_ms"].to_numpy(), em)
        ok = (j < fr.height) & (fr["close_ms"].to_numpy()[np.minimum(j, fr.height - 1)] == em)
        sig[idx[ok]] = fr["sigma4"].to_numpy()[j[ok]]
    side = t["side"].to_numpy()
    d = np.where(side > 0, 1 - np.exp(-4 * sig), np.exp(4 * sig) - 1)
    cost_r = (C_IN + C_OUT) / (d + C_IN + C_OUT)
    r, fr_ = t["r"].to_numpy(), t["fund_r"].to_numpy()
    em = t["entry_ms"].to_numpy()
    di = (em - C.H) // C.DAY
    vol, fund, v0 = C.regime_at(reg, em)
    wk = np.array([f"{C.date_of(x).isocalendar()[0]}-{C.date_of(x).isocalendar()[1]:02d}" for x in di])
    keep = np.isfinite(cost_r)
    o = pl.DataFrame({"day": di[keep], "vol": vol[keep], "fund": fund[keep], "v0": v0[keep], "gross": (r - fr_ + cost_r)[keep],
                      "cost": (cost_r - fr_)[keep], "margin": r[keep], "cash": np.zeros(keep.sum()), "week": wk[keep],
                      "fee_r": cost_r[keep], "fund_r": fr_[keep]})
    years = (o["day"].max() - o["day"].min()) / 365.25
    extra = {"trades_without_sigma": int((~keep).sum())}
    for sg in ("IS", "HO"):
        s = o.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        if s.height:
            extra[sg] = {"trades": s.height, "fee_R": float(s["fee_r"].mean()), "funding_R": float(-s["fund_r"].mean()),
                         "cost_share_of_gross": float(s["cost"].mean() / s["gross"].mean()) if s["gross"].mean() != 0 else None,
                         "win_rate": float((s["margin"] > 0).mean()), "mean_R_per_trade": float(s["margin"].mean())}
    out = [C.Row("TREND-L20", "spec A L20 trend trades (A0 walk), R per trade", "E", "per trade, R (risk units)", "trade",
                 o.height / years, None, 1.0, 4, o, o["gross"].to_numpy(), "trade", extra=extra, group_col="week")]
    b = pl.read_parquet(C.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    dd = np.array([C.day_of(x.date()) for x in b["__index_level_0__"].to_list()])
    v = b["v1c"].to_numpy()
    vol, fund, v0 = C.regime_at(reg, dd.astype(np.int64) * C.DAY + C.H)
    ob = pl.DataFrame({"day": dd, "vol": vol, "fund": fund, "v0": v0, "gross": v, "cost": np.zeros(len(v)), "margin": v, "cash": np.zeros(len(v))})
    ext = {}
    for sg in ("IS", "HO"):
        s = ob.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        ext[sg] = {"ann_return_pct": float(s["margin"].mean() * 365 * 100), "ann_vol_pct": float(s["margin"].std() * math.sqrt(365) * 100)}
    out.append(C.Row("TREND-V1C", "Book v1c daily net (information; costs inside the streams)", "E", "per day, fraction of book capital",
                     "day", 365, 365, 1.0, 7, ob, v, "day", screened=False, extra=ext))
    return out
