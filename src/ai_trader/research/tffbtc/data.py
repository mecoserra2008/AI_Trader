"""TFFBTC data: CME Bitcoin TFF weekly rows with FEEDQA's point-in-time release rule, the daily CME annualised basis on two spot
legs, the weekly (Delta L, Delta B) pairs of MEC-TFFBTC-BASIS and the weekly origins of OSA-COTR-BTC (read only).

Point in time. Positions are as of the report date (Tuesday; Wednesday in the twice-weekly regime from 2026-12-14, where
cotx_data.weekly_keep keeps the Friday-released report). A report is public on cotx_data.release_date (Friday 15:30 ET, one
business day later in holiday weeks). Reports inside cotx_data.SHUTDOWNS (unknown catch-up release dates) are never used in a
primary (an arm adds them back for the contemporaneous basis measurement). MEC-TFFBTC-BASIS is a contemporaneous measurement
(both changes span the same report week); it only uses reports released by the file's fetch date. OSA-COTR-BTC is predictive:
its origin is the close of the first UTC day strictly after the release date, and every target return is dated after it.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl

from . import common as C


# ============================================================================ TFF
def tff_raw() -> pd.DataFrame:
    """All CME Bitcoin rows of the TFF file (numeric columns parsed), before any de-duplication."""
    d = pd.read_parquet(C.TFF_FILE)
    d = d[d.cftc_contract_market_code == C.CODE].copy()
    d["report"] = pd.to_datetime(d.report_date_as_yyyy_mm_dd).dt.date
    for c in ("open_interest_all", "lev_money_positions_long", "lev_money_positions_short", "asset_mgr_positions_long",
              "asset_mgr_positions_short", "dealer_positions_long_all", "dealer_positions_short_all"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.sort_values("report").reset_index(drop=True)


def tff_weekly(include_shutdown: bool = False) -> pd.DataFrame:
    """One row per report week (cotx_data.weekly_keep after keeping the largest-OI row per report date, as cot_frame does):
    report, release, shifted, shutdown, oi, L = leveraged money net SHORT / OI, W = asset managers net long / OI,
    S = leveraged money net long / OI (cotx's S_noi), D = dealers net long / OI."""
    from ai_trader.research import cotx_data as X

    d = tff_raw().sort_values(["report", "open_interest_all"]).drop_duplicates("report", keep="last")
    oi = d.open_interest_all.replace(0, np.nan)
    out = pd.DataFrame({"report": d.report.values, "oi": d.open_interest_all.values,
                        "L": ((d.lev_money_positions_short - d.lev_money_positions_long) / oi).values,
                        "S": ((d.lev_money_positions_long - d.lev_money_positions_short) / oi).values,
                        "W": ((d.asset_mgr_positions_long - d.asset_mgr_positions_short) / oi).values,
                        "D": ((d.dealer_positions_long_all - d.dealer_positions_short_all) / oi).values})
    out = X.weekly_keep(out)
    rel = [X.release_date(r) for r in out.report]
    out["release"] = [a for a, _ in rel]
    out["shifted"] = [b for _, b in rel]
    out["shutdown"] = [X.in_shutdown(r) for r in out.report]
    out = out[out.release <= C.FETCH_DATE]
    if not include_shutdown:
        out = out[~out.shutdown]
    return out.reset_index(drop=True)


# ============================================================================ daily CME basis
def _yf_close(name: str) -> dict:
    p = pd.read_parquet(C.COTX / f"{name}.parquet").dropna(subset=["close"])
    p["d"] = pd.to_datetime(p["date"]).dt.date
    p = p.drop_duplicates("d", keep="last")
    return dict(zip(p.d, p.close.astype(float), strict=True))


def basis_daily(bars=None) -> pl.DataFrame:
    """One row per CME trade date of cotx/raw BTC_F: FUTCARRY's frozen panel (15:00 CT settle, Bybit 1h LAST close at that
    minute, D-CME-ROLL validity, tau to 16:00 London on the contract's last trading day, contract E) plus the yfinance BTC-USD
    leg (x_yf = ln(F / BTC-USD close of the same date), the same QA). Primary leg: x_yf before BYBIT_FROM, x_by from it (no
    fill from yfinance after it). B = x x 365 / tau (annualised basis, fraction per year)."""
    from ai_trader.research.futcarry import data as FD

    c = FD.cme()
    p = FD.panel((15, 0), bars=bars if bars is not None else FD.perp_bars("1h"), cme_df=c)
    yf = _yf_close("BTC-USD")
    dates = p["date"].to_list()
    F = p["close"].to_numpy().astype(float)
    S = np.array([yf.get(z, np.nan) for z in dates])
    with np.errstate(divide="ignore", invalid="ignore"):
        x_yf = np.log(F / S)
    q = ~p["q_zero_vol"].to_numpy() & ~p["q_repeat"].to_numpy() & ~p["q_ltd"].to_numpy() & ~p["q_last"].to_numpy()
    v_yf = q & np.isfinite(x_yf) & (np.abs(np.nan_to_num(x_yf, nan=9.0)) <= 0.10)
    x_by = p["x"].to_numpy().astype(float)
    v_by = p["valid"].to_numpy()
    early = np.array([str(z) < C.BYBIT_FROM for z in dates])
    x = np.where(early, x_yf, x_by)
    v = np.where(early, v_yf, v_by)
    tau = p["tau"].to_numpy().astype(float)
    con = FD.contract_id(p["E"].to_list())
    with np.errstate(divide="ignore", invalid="ignore"):
        B, B_yf, B_by = x * 365 / tau, x_yf * 365 / tau, x_by * 365 / tau
    return pl.DataFrame({"date": dates, "tau": tau, "con": con, "x": x, "v": v, "B": B, "x_yf": x_yf, "v_yf": v_yf, "B_yf": B_yf,
                         "x_by": x_by, "v_by": v_by, "B_by": B_by, "src": np.where(early, "yf", "bybit"),
                         "q_ltd": p["q_ltd"].to_numpy()})


def basis_at(bd: pl.DataFrame, reports: list[date], leg: str = "") -> pd.DataFrame:
    """B at each report date: the valid CME row on the date, else the last valid row up to B_LOOKBACK days earlier."""
    suf = f"_{leg}" if leg else ""
    dd = bd["date"].to_list()
    v = bd[f"v{suf}"].to_numpy()
    B = bd[f"B{suf}"].to_numpy()
    tau = bd["tau"].to_numpy()
    con = bd["con"].to_numpy()
    idx = {z: i for i, z in enumerate(dd)}
    rows = []
    for r in reports:
        got = None
        for k in range(C.B_LOOKBACK + 1):
            i = idx.get(r - timedelta(days=k))
            if i is not None and v[i] and np.isfinite(B[i]):
                got = (i, k)
                break
        if got is None:
            rows.append({"report": r, "B": np.nan, "tau": np.nan, "con": -1, "lag": -1})
        else:
            i, k = got
            rows.append({"report": r, "B": float(B[i]), "tau": float(tau[i]), "con": int(con[i]), "lag": k})
    return pd.DataFrame(rows)


def trailing_sd(x: np.ndarray, n: int = C.SD_N, mn: int = C.SD_MIN) -> np.ndarray:
    """sd of the previous n values (ddof 1; >= mn of them), known before each row."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - n): i]
        if len(w) >= mn:
            out[i] = float(np.std(w, ddof=1))
    return out


def weekly_pairs(tff: pd.DataFrame, bd: pl.DataFrame, leg: str = "", tau_min: float = C.TAU_MIN) -> pd.DataFrame:
    """Pairs of consecutive USABLE reports (B valid with tau >= tau_min and L finite) 5..16 days apart: one weekly report may be
    skipped, which is how the expiry-week Tuesday (tau about 3 days) drops out while the old-contract -> new-contract change
    across it is kept (roll = contract changed). Changes dL, dW, dS, dD, dB are scaled by sqrt(7 / gap) (per-week variance), then
    z-scored by the sd of the previous 26 pairs (>= 8); period by the later report date."""
    t = tff.sort_values("report").reset_index(drop=True)
    b = basis_at(bd, list(t.report), leg)
    t = t.assign(B=b.B.values, tau=b.tau.values, con=b.con.values, lag=b.lag.values)
    t = t[np.isfinite(t.B) & (t.tau >= tau_min) & np.isfinite(t.L)].reset_index(drop=True)
    rows = []
    for i in range(1, len(t)):
        a, z = t.iloc[i - 1], t.iloc[i]
        gap = (z.report - a.report).days
        if not (C.GAP_DAYS[0] <= gap <= C.GAP_DAYS[1]):
            continue
        k = float(np.sqrt(7.0 / gap))
        rows.append({"report": z.report, "prev": a.report, "gap": gap, "dL": k * (z.L - a.L), "dW": k * (z.W - a.W),
                     "dS": k * (z.S - a.S), "dD": k * (z.D - a.D), "dB": k * (z.B - a.B), "roll": bool(a.con != z.con),
                     "tau0": a.tau, "tau1": z.tau, "lag1": int(z.lag), "L": z.L, "W": z.W, "B": z.B, "seg": C.period_of(str(z.report))})
    p = pd.DataFrame(rows)
    for k in ("dL", "dW", "dS", "dB", "dD"):
        p["z" + k[1:]] = p[k] / trailing_sd(p[k].to_numpy(float))
    return p[np.isfinite(p.zL) & np.isfinite(p.zB)].reset_index(drop=True)


def levels(tff: pd.DataFrame, bd: pl.DataFrame, leg: str = "") -> pd.DataFrame:
    """Weekly levels (report date, L, W, B) where B is valid with tau >= TAU_MIN (the levels / cointegration arm)."""
    b = basis_at(bd, list(tff.report), leg)
    t = tff.assign(B=b.B.values, tau=b.tau.values)
    t = t[np.isfinite(t.B) & (t.tau >= C.TAU_MIN) & np.isfinite(t.L)]
    return t.assign(seg=[C.period_of(str(r)) for r in t.report]).reset_index(drop=True)


# ============================================================================ daily BTC returns (OSA-COTR-BTC)
def btc_daily() -> pd.DataFrame:
    """UTC daily closes: yfinance BTC-USD before BN_FROM, casclong/bn1h BTCUSDT (close of the 23:00 UTC bar) from it; log
    returns between consecutive calendar days (r dated by the day whose close ends it)."""
    from ai_trader.research.vovrep.data import bn_bars

    yf = _yf_close("BTC-USD")
    lo = date.fromisoformat(C.BN_FROM)
    rows = {d: c for d, c in yf.items() if d < lo}
    bn, _ = bn_bars("BTCUSDT")
    bn = bn.select("ts", "close").to_pandas()
    bn["dt"] = pd.to_datetime(bn.ts, unit="ms", utc=True)
    last = bn[bn.dt.dt.hour == 23]
    for dt, c in zip(last.dt, last.close.astype(float), strict=True):
        if dt.date() >= lo:
            rows[dt.date()] = c
    s = pd.Series(rows).sort_index()
    out = pd.DataFrame({"d": s.index, "close": s.values})
    prev = out.d.shift(1)
    out["r"] = np.where([(a - b).days == 1 if isinstance(b, date) else False for a, b in zip(out.d, prev, strict=True)],
                        np.log(out.close / out.close.shift(1)), np.nan)
    return out


def ewma_var(r: np.ndarray, lam: float = C.EWMA_LAM, init: int = 20) -> np.ndarray:
    """EWMA of squared returns through each row (NaN returns skipped; first value = mean of the first `init` squares)."""
    out = np.full(len(r), np.nan)
    v, seen, buf = np.nan, 0, []
    for i, x in enumerate(r):
        if np.isfinite(x):
            if seen < init:
                buf.append(x * x)
                seen += 1
                if seen == init:
                    v = float(np.mean(buf))
            else:
                v = lam * v + (1 - lam) * x * x
        out[i] = v
    return out


def crowd_z(tff: pd.DataFrame, col: str) -> np.ndarray:
    s = tff[col].astype(float)
    mu, sd = s.rolling(C.Z_WIN, min_periods=C.Z_MIN).mean(), s.rolling(C.Z_WIN, min_periods=C.Z_MIN).std()
    return ((s - mu) / sd).to_numpy()


def cotr_panel(tff: pd.DataFrame, daily: pd.DataFrame, crowd: str = "W", end: date | None = None) -> pd.DataFrame:
    """Weekly origins (H-COTR-1's design on CME Bitcoin): origin day O = release + 1 day (its close is the origin); crowd z =
    z156 of the crowd's net / OI share (W asset managers, S leveraged money), s = sign(z), c = |z|; y = log(RSa_next28 + f),
    yw the with-crowd analogue, f = 0.01 x 28 x sigma_e^2 (EWMA 0.97 through O); HAR-RS terms over O-27..O, O-6..O, O-83..O;
    windows with a missing return dropped. seg: IS iff O + 28 < CUT; HO iff O >= CUT and O + 28 <= end."""
    t = tff.sort_values("report").reset_index(drop=True)
    z = crowd_z(t, crowd)
    dd = list(daily.d)
    r = daily.r.to_numpy(float)
    ev = ewma_var(r)
    ix = {d: i for i, d in enumerate(dd)}
    end = end or dd[-1]
    cut = date.fromisoformat(C.CUT)
    rows = []
    for k in range(len(t)):
        if not np.isfinite(z[k]) or z[k] == 0:
            continue
        O = t.release[k] + timedelta(days=1)
        i = ix.get(O)
        if i is None or i - C.PAST["long"] + 1 < 0 or i + C.H_DAYS >= len(dd):
            continue
        fut = r[i + 1: i + 1 + C.H_DAYS]
        if len(fut) < C.H_DAYS or not np.all(np.isfinite(fut)) or dd[i + C.H_DAYS] != O + timedelta(days=C.H_DAYS):
            continue
        past = r[i - C.PAST["long"] + 1: i + 1]
        if not np.all(np.isfinite(past)) or not np.isfinite(ev[i]):
            continue
        s = 1.0 if z[k] > 0 else -1.0
        f = 0.01 * C.H_DAYS * ev[i]
        p28, p7 = past[-C.PAST["rs"]:], past[-C.PAST["short"]:]
        w_end = O + timedelta(days=C.H_DAYS)
        seg = "IS" if w_end < cut else ("HO" if O >= cut and w_end <= end else None)
        if seg is None:
            continue
        rows.append({"report": t.report[k], "release": t.release[k], "origin": O, "z": z[k], "s": s, "c": abs(z[k]), "f": f,
                     "fdn": float(np.sum(fut ** 2 * (fut < 0))), "fup": float(np.sum(fut ** 2 * (fut > 0))),
                     "pdn": float(np.sum(p28 ** 2 * (p28 < 0))), "pup": float(np.sum(p28 ** 2 * (p28 > 0))),
                     "y": np.log(np.sum(fut ** 2 * (s * fut < 0)) + f), "yw": np.log(np.sum(fut ** 2 * (s * fut > 0)) + f),
                     "x_rsa": np.log(np.sum(p28 ** 2 * (s * p28 < 0)) + f), "x_rsw": np.log(np.sum(p28 ** 2 * (s * p28 > 0)) + f),
                     "x_rv7": np.log(np.sum(p7 ** 2) + f / 4), "x_rv84": np.log(np.sum(past ** 2) + 3 * f), "seg": seg,
                     "period": C.period_of(str(O))})
    return pd.DataFrame(rows)
