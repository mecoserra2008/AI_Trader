"""XFUND D-XFUND-3..5: CME BTC / ETH front-month basis vs Bybit spot (rolling cash-and-carry, class L), the comparison with
the Bybit inverse quarterly (BASIS-Q) and the perp, the CME-PERP pair (information) and the lead-lag with perp funding.

Observation t = 15:00 America/Chicago on each CME trade date (the yfinance daily close taken as the daily settlement;
sensitivity 16:00 CT). Front expiry E = the first CME last trading day strictly after the trade date, final settlement
16:00 Europe/London; tau = (E - t) in days. Excluded: tau < 7, trade dates that are a last trading day, volume <= 0, missing
spot bar, |ln(F / S)| > 10 %.
  payment  ln(F / S) x 365 / tau                                   (annualised, locked to expiry)
  cost     12.17 x c_roll + c_spot_rt x 365 / H                    (c_roll 3 + 1 bp BTC, 4 + 1 bp ETH; H = 90)
  cash     TB3MS x 1.0 (the CME margin is posted in T-bills)       capital required 1.4 (for % per unit capital)
"""

from __future__ import annotations

import math
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C
from ai_trader.research.strange1.common import cme_last_trading_day
from ai_trader.research.xfund import data as XD

CT, LON, UTCZ = ZoneInfo("America/Chicago"), ZoneInfo("Europe/London"), ZoneInfo("UTC")
SRC = {"BTC": [XD.ROOT / "data/research/cotx/raw/BTC_F.parquet"],
       "ETH": [XD.ROOT / "data/research/trendsr/forward/raw/ETH_F.parquet", XD.ROOT / "data/research/trendsr/raw/ETH_F.parquet"]}
C_ROLL = {"BTC": 3e-4 + 1e-4, "ETH": 4e-4 + 1e-4}
C_ROLL_OPT = 1.5e-4
SPOT_OPT = 2e-4
ROLLS = 12.17
H_REF, H_SENS = 90.0, (30.0, 180.0)
CAP_TIED, CAP_REQ = 1.0, 1.4
TAU_MIN = 7.0
BAD = 0.10
PERP_RT = 2 * 7.5e-4


def ms(dt: datetime) -> int:
    return int(dt.astimezone(UTCZ).timestamp() * 1000)


def front_expiry(d: date) -> date:
    y, m = d.year, d.month
    for _ in range(3):
        e = cme_last_trading_day(y, m)
        if e > d:
            return e
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    raise ValueError(d)


def load_cme(coin: str) -> pl.DataFrame:
    for p in SRC[coin]:
        if p.is_file():
            d = pl.read_parquet(p, columns=["date", "close", "volume"])
            return d.with_columns(pl.col("date").dt.date()).unique("date", keep="last").sort("date")
    raise FileNotFoundError(SRC[coin])


def bybit_perp_1h(sym: str) -> tuple[np.ndarray, np.ndarray, tuple]:
    bars, fund = XD.lake_bybit([sym])
    return bars[sym][0], bars[sym][1], fund[sym]


def observations(coin: str, hour_ct: int = 15) -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.carryx import basis as B

    cme = load_cme(coin)
    sp = B.load_spot(coin)
    sp_ce = sp["ts"].astype(np.int64) + C.H
    pce, ppx, (ft, fr) = bybit_perp_1h(f"{coin}USDT")
    expiries = {cme_last_trading_day(y, m) for y in range(2017, 2028) for m in range(1, 13)}
    rows, excl = [], {"tau_lt_7": 0, "expiry_day": 0, "volume": 0, "no_spot": 0, "bad_print": 0, "no_perp": 0}
    for d, F, v in cme.iter_rows():
        t = ms(datetime.combine(d, time(hour_ct), CT))
        E = front_expiry(d)
        te = ms(datetime.combine(E, time(16), LON))
        tau = (te - t) / C.DAY
        S = XD.at_times(sp_ce, sp["close"], np.array([t]))[0]
        P = XD.at_times(pce, ppx, np.array([t]))[0]
        if d in expiries:
            excl["expiry_day"] += 1
            continue
        if tau < TAU_MIN:
            excl["tau_lt_7"] += 1
            continue
        if v is None or v <= 0 or F is None or not np.isfinite(F):
            excl["volume"] += 1
            continue
        if not np.isfinite(P):
            excl["no_perp"] += 1
        if np.isfinite(P) and abs(math.log(F / P)) > BAD:
            excl["bad_print"] += 1
            continue
        if not np.isfinite(S):
            excl["no_spot"] += 1
        elif abs(math.log(F / S)) > BAD:
            excl["bad_print"] += 1
            continue
        lo = np.searchsorted(sp["ts"], t - 30 * C.DAY)
        c_spot = B.SPOT_FEE + B._tier(B._med30(sp["ts"], sp["turn"], t), B.SPOT_TIERS) if lo < len(sp["ts"]) else float("nan")
        # realised perp funding over (t, settlement] for the CME-PERP pair (paid by the long)
        i0, i1 = np.searchsorted(ft, t, side="right"), np.searchsorted(ft, te, side="right")
        fsum = float(fr[i0:i1].sum()) if len(ft) and ft[-1] >= te else float("nan")
        # trailing / forward 7-day annualised perp funding (rate x 8760 / interval_h)
        iv = np.diff(ft, prepend=ft[0] - 8 * C.H) / C.H if len(ft) else np.zeros(0)
        ann = fr * 8760 / np.clip(iv, 1, 8) if len(ft) else np.zeros(0)
        a0, a1 = np.searchsorted(ft, t - 7 * C.DAY, side="right"), np.searchsorted(ft, t, side="right")
        b1 = np.searchsorted(ft, t + 7 * C.DAY, side="right")
        ytr = float(ann[a0:a1].mean()) if a1 - a0 >= 15 else float("nan")
        yfw = float(ann[a1:b1].mean()) if b1 - a1 >= 15 and ft[-1] >= t + 7 * C.DAY else float("nan")
        rows.append({"date": d, "t": t, "E": E, "tau": tau, "F": float(F), "S": S, "P": P, "c_spot": c_spot,
                     "basis_ann": math.log(F / S) * 365 / tau if np.isfinite(S) else float("nan"),
                     "basis_perp_ann": math.log(F / P) * 365 / tau if np.isfinite(P) else float("nan"),
                     "fund_to_expiry": fsum, "y_trail": ytr, "y_fwd": yfw})
    return pl.DataFrame(rows), excl


def _mtm(o: pl.DataFrame, col: str) -> np.ndarray:
    """d ln(S / F) between consecutive observations on the same front contract (NaN across rolls)."""
    x = np.log(o[col].to_numpy() / o["F"].to_numpy())
    E = o["E"].to_numpy()
    m = np.full(o.height, np.nan)
    same = E[1:] == E[:-1]
    m[:-1] = np.where(same, x[1:] - x[:-1], np.nan)
    return m


def _regimes(o: pl.DataFrame) -> tuple:
    return C.regime_at(C.load_regimes(), o["t"].to_numpy().astype(np.int64))


def basis_row(coin: str, o: pl.DataFrame, hour_ct: int = 15) -> C.Row:
    o = o.filter(pl.col("basis_ann").is_finite() & pl.col("c_spot").is_finite())
    day = (o["t"].to_numpy() // C.DAY).astype(np.int64)
    vol, fund, v0 = _regimes(o)
    crt_spot = 2 * o["c_spot"].to_numpy()
    cost = ROLLS * C_ROLL[coin] + crt_spot * 365 / H_REF
    tb = C.tbill_day(day)
    g = o["basis_ann"].to_numpy()
    obs = pl.DataFrame({"day": day, "vol": vol, "fund": fund, "v0": v0, "gross": g, "cost": cost, "margin": g - cost,
                        "cash": tb * CAP_TIED, "tau": o["tau"].to_numpy(), "mtm": _mtm(o, "S"), "crt_spot": crt_spot})
    years = (day.max() - day.min()) / 365.25
    ppy = obs.height / years if years > 0 else 252.0
    risk, extra = {}, {"mean_tau": float(o["tau"].mean()), "mean_c_spot_rt_bp": float(crt_spot.mean() * 1e4), "obs_per_year": ppy,
                       "c_roll_bp": C_ROLL[coin] * 1e4, "capital_required": CAP_REQ, "hour_ct": hour_ct}
    for sg in ("IS", "HO"):
        s = obs.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        if s.height < 10:
            continue
        sd = float(np.nanstd(s["mtm"].to_numpy(), ddof=1) * math.sqrt(ppy))
        risk[sg] = float((s["margin"] - s["cash"]).mean() / sd) if sd > 0 else float("nan")
        extra[f"mtm_vol_ann_pct_{sg}"] = sd * 100
        extra[f"share_basis_gt_cost_plus_cash_{sg}"] = float((s["gross"] > s["cost"] + s["cash"]).mean())
        extra[f"after_cash_pct_per_capital_required_{sg}"] = float((s["margin"] - s["cash"]).mean() * 100 / CAP_REQ)
        for h in H_SENS:
            alt = ROLLS * C_ROLL[coin] + s["crt_spot"].to_numpy() * 365 / h
            extra[f"after_cash_H{int(h)}_{sg}_pct"] = float((s["gross"].to_numpy() - alt - s["cash"].to_numpy()).mean() * 100)
        opt = ROLLS * C_ROLL_OPT + 2 * SPOT_OPT * 365 / H_REF
        extra[f"after_cash_optimistic_{sg}_pct"] = float((s["gross"] - opt - s["cash"]).mean() * 100)
    return C.Row(f"CME-BASIS-{coin}", f"CME {coin} front-month basis vs Bybit spot, rolling cash-and-carry", "L",
                 "annualised rate per observation day (fraction per year)", "day", ppy, 1.0, 1.0, 7, obs, g, "day",
                 rt_cost=float(np.mean(crt_spot)), hold_days=float(o["tau"].mean()), extra=extra, risk_override=risk)


def perp_row(coin: str, o: pl.DataFrame) -> C.Row:
    o = o.filter(pl.col("basis_perp_ann").is_finite() & pl.col("fund_to_expiry").is_finite())
    day = (o["t"].to_numpy() // C.DAY).astype(np.int64)
    vol, fund, v0 = _regimes(o)
    g = (np.log(o["F"].to_numpy() / o["P"].to_numpy()) - o["fund_to_expiry"].to_numpy()) * 365 / o["tau"].to_numpy()
    cost = np.full(o.height, ROLLS * C_ROLL[coin] + PERP_RT * 365 / H_REF)
    tb = C.tbill_day(day)
    obs = pl.DataFrame({"day": day, "vol": vol, "fund": fund, "v0": v0, "gross": g, "cost": cost, "margin": g - cost, "cash": tb * 0.5,
                        "basis": o["basis_perp_ann"].to_numpy(), "funding": o["fund_to_expiry"].to_numpy() * 365 / o["tau"].to_numpy()})
    years = (day.max() - day.min()) / 365.25
    extra = {}
    for sg in ("IS", "HO"):
        s = obs.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        if s.height:
            extra[sg] = {"basis_vs_perp_ann_pct": float(s["basis"].mean() * 100), "funding_paid_ann_pct": float(s["funding"].mean() * 100),
                         "margin_vs_0_pct": float(s["margin"].mean() * 100), "after_cash_cap05_pct": float((s["margin"] - s["cash"]).mean() * 100)}
    return C.Row(f"CME-PERP-{coin}", f"long Bybit perp / short CME {coin} front to expiry, realised funding (information)", "C-cash",
                 "annualised rate per observation day (fraction per year)", "day", obs.height / years if years > 0 else 252.0, 1.0, 0.5, 7, obs,
                 g, "day", screened=False, rt_cost=float("nan"), extra=extra)


def _hac_ols(y: np.ndarray, X: np.ndarray, lag: int) -> dict:
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    if n < 30:
        return {"n": int(n)}
    Xc = np.c_[np.ones(n), X]
    XtX_inv = np.linalg.inv(Xc.T @ Xc)
    beta = XtX_inv @ Xc.T @ y
    e = y - Xc @ beta
    u = Xc * e[:, None]
    S = u.T @ u
    for L in range(1, min(lag, n - 1) + 1):
        w = 1 - L / (lag + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    sdy = y.std()
    return {"n": int(n), "b": beta[1:].tolist(), "t_hac": (beta[1:] / se[1:]).tolist(),
            "b_std": [float(beta[1 + j] * X[:, j].std() / sdy) if sdy > 0 else float("nan") for j in range(k)]}


def leadlag(o: pl.DataFrame) -> dict:
    o = o.filter(pl.col("basis_ann").is_finite())
    x = o["basis_ann"].to_numpy()
    t = o["t"].to_numpy()
    E = o["E"].to_numpy()
    x7 = np.full(len(x), np.nan)
    for i in range(len(x)):
        j = np.searchsorted(t, t[i] + 7 * C.DAY)
        if j < len(x) and E[j] == E[i]:
            x7[i] = x[j]
    ytr, yfw = o["y_trail"].to_numpy(), o["y_fwd"].to_numpy()
    day = t // C.DAY
    res = {}
    for sg, m in (("IS", day < C.CUT_D), ("HO", day >= C.CUT_D)):
        a = _hac_ols(yfw[m], np.c_[x[m], ytr[m]], 14)
        b = _hac_ols((x7 - x)[m], np.c_[ytr[m], x[m]], 14)
        ok = m & np.isfinite(x) & np.isfinite(ytr)
        ok7 = m & np.isfinite(x7) & np.isfinite(ytr) & np.isfinite(yfw)
        res[sg] = {"a_funding_fwd_on_basis": a, "b_basis_change_on_funding": b,
                   "corr_levels": float(np.corrcoef(x[ok], ytr[ok])[0, 1]) if ok.sum() > 10 else None,
                   "corr_7d_changes": float(np.corrcoef((x7 - x)[ok7], (yfw - ytr)[ok7])[0, 1]) if ok7.sum() > 10 else None,
                   "mean_basis_ann_pct": float(np.nanmean(x[m]) * 100), "mean_funding_ann_pct": float(np.nanmean(ytr[m]) * 100)}
    return res


def vs_basisq(coin: str, o: pl.DataFrame) -> dict:
    from ai_trader.research.payscan import basis as PB

    q = PB.series(coin).select("day", pl.col("basis_ann").alias("q_ann"))
    a = o.filter(pl.col("basis_ann").is_finite()).with_columns(((pl.col("t") // C.DAY) + 1).alias("day"))
    j = a.join(q, on="day", how="inner").sort("t")
    res = {}
    for sg in ("IS", "HO"):
        s = j.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))
        if s.height < 20:
            continue
        dlt = (s["basis_ann"] - s["q_ann"]).to_numpy()
        iv = C.interval(dlt, C.lag_for(C.ar1(dlt)["half_life"], 7))
        x, y = s["basis_ann"].to_numpy(), s["q_ann"].to_numpy()
        tt = s["t"].to_numpy()
        i7 = np.searchsorted(tt, tt + 7 * C.DAY)
        okk = i7 < len(tt)
        dx, dy = x[i7[okk]] - x[okk], y[i7[okk]] - y[okk]
        res[sg] = {"n": s.height, "cme_ann_pct": float(x.mean() * 100), "bybit_q_ann_pct": float(y.mean() * 100),
                   "diff_ann_pct": iv["mean"] * 100, "diff_lo": iv["lo"] * 100, "diff_hi": iv["hi"] * 100,
                   "corr_levels": float(np.corrcoef(x, y)[0, 1]), "corr_7d_changes": float(np.corrcoef(dx, dy)[0, 1])}
    return res


def roll_check(o: pl.DataFrame) -> dict:
    """Annualised basis by days-to-expiry bucket (a data check of the continuous series' roll timing)."""
    res = {}
    for lo, hi in ((7, 10), (10, 15), (15, 25), (25, 40)):
        s = o.filter((pl.col("tau") >= lo) & (pl.col("tau") < hi) & pl.col("basis_ann").is_finite())
        if s.height:
            res[f"tau_{lo}_{hi}"] = {"n": s.height, "mean_basis_ann_pct": float(s["basis_ann"].mean() * 100),
                                     "mean_ln_FS_bp": float((s["basis_ann"] * s["tau"] / 365).mean() * 1e4)}
    return res


def rows() -> tuple[list[C.Row], dict]:
    out, desc = [], {}
    for coin in ("BTC", "ETH"):
        o, excl = observations(coin)
        o.write_parquet(XD.out(f"cme_obs_{coin}.parquet"))
        r = basis_row(coin, o)
        o16, _ = observations(coin, 16)
        r16 = basis_row(coin, o16, 16)
        r.extra["exclusions"] = excl
        r.extra["sensitivity_16ct"] = {sg: float((r16.obs.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))["margin"]
                                                 - r16.obs.filter((pl.col("day") < C.CUT_D) == (sg == "IS"))["cash"]).mean() * 100)
                                       for sg in ("IS", "HO")}
        r.extra["roll_check"] = roll_check(o)
        out += [r, perp_row(coin, o)]
        desc[f"CME-VS-BASISQ-{coin}"] = vs_basisq(coin, o)
        desc[f"LEADLAG-{coin}"] = leadlag(o)
        bp = o.filter(pl.col("basis_perp_ann").is_finite())
        desc[f"CME-VS-PERP-{coin}"] = {sg: {"n": s.height, "basis_vs_perp_ann_pct": float(s["basis_perp_ann"].mean() * 100),
                                            "first": str(s["date"].min()), "last": str(s["date"].max())}
                                       for sg, s in (("IS", bp.filter(pl.col("t") // C.DAY < C.CUT_D)), ("HO", bp.filter(pl.col("t") // C.DAY >= C.CUT_D))) if s.height}
    return out, desc
