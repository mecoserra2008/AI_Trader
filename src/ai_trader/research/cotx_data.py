"""COTX data: CFTC Commitments-of-Traders history (public Socrata API, keyless), yfinance continuous futures + ETF / spot
proxies, point-in-time release calendar, roll-gap cleaning and the weekly instrument panel.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cotx_data fetch
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cotx_data build

Registered: research/hypotheses_pending/COTX.yaml (H-COTX-1..9, H-COTX-F; commit b31d335). Raw COT under data/raw/cftc,
everything else under data/research/cotx (git-ignored). Never writes to data/lake.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.core.config import load

ROOT = load().root
RAW_COT = ROOT / "data" / "raw" / "cftc"
OUT = ROOT / "data" / "research" / "cotx"
RAW_PX = OUT / "raw"
MACRO_DIR = ROOT / "data" / "research" / "macro"

API = "https://publicreporting.cftc.gov/resource/{ds}.json"
LEGACY, DISAGG, TFF = "6dca-aqww", "72hh-3qpy", "gpe5-46if"
CUTOFF = pd.Timestamp("2026-07-01")
HORIZONS = (3, 5, 10, 21)

# ticker: (class, cftc codes (spliced by larger OI), report (disagg|tff), proxy, tick, multiplier, roll interval days)
UNIVERSE: dict[str, tuple] = {
    "CL=F": ("energy", ["067651"], "disagg", "USO", 0.01, 1000, 21),
    "BZ=F": ("energy", ["06765T"], "disagg", "BNO", 0.01, 1000, 21),
    "NG=F": ("energy", ["023651"], "disagg", "UNG", 0.001, 10000, 21),
    "GC=F": ("metals", ["088691"], "disagg", "GLD", 0.10, 100, 42),
    "SI=F": ("metals", ["084691"], "disagg", "SLV", 0.005, 5000, 42),
    "HG=F": ("metals", ["085692"], "disagg", "CPER", 0.0005, 25000, 42),
    "PL=F": ("metals", ["076651"], "disagg", "PPLT", 0.10, 50, 42),
    "ZC=F": ("grains", ["002602"], "disagg", "CORN", 0.25, 50, 50),
    "ZS=F": ("grains", ["005602"], "disagg", "SOYB", 0.25, 50, 50),
    "ZW=F": ("grains", ["001602"], "disagg", "WEAT", 0.25, 50, 50),
    "KC=F": ("softs_livestock", ["083731"], "disagg", None, 0.05, 375, 50),
    "SB=F": ("softs_livestock", ["080732"], "disagg", "CANE", 0.01, 1120, 50),
    "LE=F": ("softs_livestock", ["057642"], "disagg", None, 0.025, 400, 42),
    "ES=F": ("equity", ["13874A"], "tff", "IVV", 0.25, 50, 63),
    "NQ=F": ("equity", ["209742"], "tff", "QQQ", 0.25, 20, 63),
    "YM=F": ("equity", ["124603"], "tff", "DIA", 1.0, 5, 63),
    "RTY=F": ("equity", ["239742", "23977A"], "tff", "IWM", 0.10, 50, 63),
    "ZT=F": ("rates", ["042601"], "tff", "SHY", 1 / 256, 2000, 63),
    "ZF=F": ("rates", ["044601"], "tff", "IEI", 1 / 128, 1000, 63),
    "ZN=F": ("rates", ["043602"], "tff", "IEF", 1 / 64, 1000, 63),
    "ZB=F": ("rates", ["020601"], "tff", "TLT", 1 / 32, 1000, 63),
    "6E=F": ("fx", ["099741"], "tff", "FXE", 0.00005, 125000, 63),
    "6J=F": ("fx", ["097741"], "tff", "FXY", 0.0000005, 12500000, 63),
    "6B=F": ("fx", ["096742"], "tff", "FXB", 0.0001, 62500, 63),
    "6A=F": ("fx", ["232741"], "tff", "FXA", 0.00005, 100000, 63),
    "6C=F": ("fx", ["090741"], "tff", "FXC", 0.00005, 100000, 63),
    "6S=F": ("fx", ["092741"], "tff", "FXF", 0.00005, 125000, 63),
    "DX=F": ("fx", ["098662"], "tff", "UUP", 0.005, 1000, 63),
    "BTC=F": ("crypto", ["133741"], "tff", "BTC-USD", 5.0, 5, 21),
}
COMMISSION = 2.50
# Deviations found at fetch (after registration, disclosed in the report): CC=F has no yfinance history (1 row) -> cocoa
# dropped; DX=F is not served -> the ICE dollar index spot DX-Y.NYB is the price series for the DX COT (no roll gaps).
EXCLUDED = {"CC=F": "yfinance returns 1 row (no history); cocoa dropped"}
PRICE_ALIAS = {"DX=F": "DX-Y.NYB"}

FIELDS = {
    DISAGG: {"S_long": "m_money_positions_long_all", "S_short": "m_money_positions_short_all",
             "H_long": "prod_merc_positions_long", "H_short": "prod_merc_positions_short",
             "W_long": "swap_positions_long_all", "W_short": "swap__positions_short_all"},
    TFF: {"S_long": "lev_money_positions_long", "S_short": "lev_money_positions_short",
          "H_long": "dealer_positions_long_all", "H_short": "dealer_positions_short_all",
          "W_long": "asset_mgr_positions_long", "W_short": "asset_mgr_positions_short"},
    LEGACY: {"S_long": "noncomm_positions_long_all", "S_short": "noncomm_positions_short_all",
             "H_long": "comm_positions_long_all", "H_short": "comm_positions_short_all"},
}

# Shutdown windows (report dates) with unknown actual release dates: excluded (registered).
SHUTDOWNS = [(date(2013, 10, 1), date(2013, 10, 29)), (date(2018, 12, 24), date(2019, 2, 26)),
             (date(2025, 9, 30), date(2026, 1, 13))]
EXTRA_CLOSURES = [date(2004, 6, 11), date(2007, 1, 2), date(2018, 12, 5), date(2025, 1, 9), date(2001, 12, 24),
                  date(2007, 12, 24), date(2012, 12, 24), date(2014, 12, 26), date(2015, 12, 24), date(2018, 12, 24),
                  date(2019, 12, 24), date(2020, 12, 24), date(2024, 12, 24), date(2025, 12, 24), date(2025, 12, 26)]


# ------------------------------------------------------------------------------------------------------------- fetch
def _get(ds: str, where: str, select: str) -> list[dict]:
    rows, off = [], 0
    while True:
        q = {"$where": where, "$select": select, "$order": "report_date_as_yyyy_mm_dd", "$limit": "50000", "$offset": str(off)}
        url = API.format(ds=ds) + "?" + urllib.parse.urlencode(q)
        for k in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    part = json.load(r)
                break
            except Exception:  # noqa: BLE001
                if k == 3:
                    raise
                time.sleep(3 * (k + 1))
        rows += part
        if len(part) < 50000:
            return rows
        off += 50000


def fetch_cot() -> dict:
    RAW_COT.mkdir(parents=True, exist_ok=True)
    log = {}
    codes = sorted({c for v in UNIVERSE.values() for c in v[1]})
    for ds in (LEGACY, DISAGG, TFF):
        sel = ",".join(["report_date_as_yyyy_mm_dd", "cftc_contract_market_code", "market_and_exchange_names",
                        "open_interest_all", *FIELDS[ds].values()])
        where = "cftc_contract_market_code in (" + ",".join(f"'{c}'" for c in codes) + ")"
        rows = _get(ds, where, sel)
        df = pd.DataFrame(rows)
        df.to_parquet(RAW_COT / f"{ds}.parquet")
        log[ds] = {"rows": len(df), "codes": int(df.cftc_contract_market_code.nunique()) if len(df) else 0}
        print(ds, log[ds], flush=True)
    return log


def fetch_prices() -> dict:
    import yfinance as yf

    RAW_PX.mkdir(parents=True, exist_ok=True)
    log = {}
    tick = [PRICE_ALIAS.get(t, t) for t in UNIVERSE] + sorted({v[3] for v in UNIVERSE.values() if v[3]})
    for tk in tick:
        assert tk.upper() not in ("SPY", "SPYUSDT")
        futures = tk.endswith("=F")
        for k in range(3):
            try:
                d = yf.Ticker(tk).history(period="max", auto_adjust=not futures, actions=False)
                break
            except Exception as e:  # noqa: BLE001
                d = pd.DataFrame()
                err = str(e)[:80]
                time.sleep(2)
        if d is None or d.empty:
            log[tk] = f"empty {locals().get('err', '')}"
            continue
        d = d.reset_index()
        d["date"] = pd.to_datetime(d["Date"]).dt.tz_localize(None).dt.normalize()
        d = d[["date", "Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
        d.to_parquet(RAW_PX / f"{tk.replace('=', '_').replace('^', '')}.parquet")
        log[tk] = {"rows": len(d), "start": str(d.date.min().date()), "end": str(d.date.max().date())}
        print(tk, log[tk], flush=True)
        time.sleep(0.4)
    return log


# ---------------------------------------------------------------------------------------------------- release calendar
def _holidays(start: str = "1999-01-01", end: str = "2027-12-31") -> set[date]:
    from pandas.tseries.holiday import USFederalHolidayCalendar

    hs = {d.date() for d in USFederalHolidayCalendar().holidays(start, end)}
    return hs | set(EXTRA_CLOSURES)


_HOL = None


def release_date(report: date) -> tuple[date, bool]:
    """Conservative public release date of a COT report (date only; 15:30 ET) and whether it was holiday-shifted."""
    global _HOL
    if _HOL is None:
        _HOL = _holidays()
    wd = report.weekday()
    if report >= date(2026, 12, 14):          # twice-weekly regime: Mon -> Wed, Wed -> Fri
        rel = report + timedelta(days=2)
        lo = report
    else:                                      # Friday of the report week; window from that week's Monday
        lo = report - timedelta(days=wd)
        rel = lo + timedelta(days=4)
        if rel <= report:
            rel += timedelta(days=7)
    shifted = any((lo + timedelta(days=i)) in _HOL for i in range((rel - lo).days + 1))
    if shifted:
        rel = rel + timedelta(days=1)
        while rel.weekday() >= 5 or rel in _HOL:
            rel += timedelta(days=1)
    return rel, shifted


def in_shutdown(report: date) -> bool:
    return any(a <= report <= b for a, b in SHUTDOWNS)


# ------------------------------------------------------------------------------------------------------------ COT panel
def cot_frame(ds: str, codes: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(RAW_COT / f"{ds}.parquet")
    df = df[df.cftc_contract_market_code.isin(codes)].copy()
    if df.empty:
        return df
    df["report"] = pd.to_datetime(df.report_date_as_yyyy_mm_dd).dt.date
    for c in ["open_interest_all", *FIELDS[ds].values()]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # splice codes / duplicate rows: keep the row with the largest OI per report date
    df = df.sort_values(["report", "open_interest_all"]).drop_duplicates("report", keep="last")
    out = pd.DataFrame({"report": df.report.values, "oi": df.open_interest_all.values, "code": df.cftc_contract_market_code.values})
    f = FIELDS[ds]
    out["S_net"] = (df[f["S_long"]] - df[f["S_short"]]).values
    out["H_net"] = (df[f["H_long"]] - df[f["H_short"]]).values
    if "W_long" in f:
        out["W_net"] = (df[f["W_long"]] - df[f["W_short"]]).values
    return out.reset_index(drop=True)


def weekly_keep(cot: pd.DataFrame) -> pd.DataFrame:
    """One report per week: in the twice-weekly regime keep the Wednesday (Friday-released) report."""
    c = cot.copy()
    c["wk"] = [pd.Timestamp(d).to_period("W-SAT") for d in c.report]
    c = c.sort_values("report").groupby("wk", as_index=False).tail(1)
    return c.drop(columns="wk").reset_index(drop=True)


def fracdiff(x: np.ndarray, d: float = 0.4, thresh: float = 1e-4) -> np.ndarray:
    w = [1.0]
    k = 1
    while True:
        wk = -w[-1] * (d - k + 1) / k
        if abs(wk) < thresh:
            break
        w.append(wk)
        k += 1
    w = np.array(w)
    out = np.full(len(x), np.nan)
    for i in range(len(w) - 1, len(x)):
        seg = x[i - len(w) + 1: i + 1][::-1]
        if np.all(np.isfinite(seg)):
            out[i] = float(w @ seg)
    return out


def features(cot: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Positioning features from a weekly COT frame (rows sorted by report; windows backward only)."""
    c = cot.sort_values("report").reset_index(drop=True).copy()
    for g in ("S", "H"):
        c[f"{g}_noi"] = c[f"{g}_net"] / c.oi.replace(0, np.nan)
    s = c.S_noi
    out = pd.DataFrame({"report": c.report})
    for w in (52, 156, 260):
        mn = max(52, w // 3) if w != 52 else 26
        mu, sd = s.rolling(w, min_periods=mn).mean(), s.rolling(w, min_periods=mn).std()
        out[f"L{w}"] = (s - mu) / sd
    out["L"] = out["L156"]
    lo, hi = s.rolling(156, min_periods=52).min(), s.rolling(156, min_periods=52).max()
    idx = (s - lo) / (hi - lo)
    out["cotidx"] = idx
    out["X"] = np.where(idx >= 0.90, 1.0, np.where(idx <= 0.10, -1.0, 0.0))
    out.loc[idx.isna(), "X"] = np.nan
    for k, name in ((1, "D1"), (4, "D4")):
        dk = s.diff(k)
        out[name] = dk / dk.rolling(156, min_periods=52).std()
    h = c.H_noi
    out["HL"] = (h - h.rolling(156, min_periods=52).mean()) / h.rolling(156, min_periods=52).std()
    hd = h.diff(4)
    out["HD4"] = hd / hd.rolling(156, min_periods=52).std()
    fd = pd.Series(fracdiff(s.to_numpy(float)))
    out["LFD"] = (fd - fd.rolling(156, min_periods=52).mean()) / fd.rolling(156, min_periods=52).std()
    out["S_noi"] = s.values
    out["H_noi"] = h.values
    if prefix:
        out = out.rename(columns={k: prefix + k for k in out.columns if k != "report"})
    return out


# --------------------------------------------------------------------------------------------------------- prices
def px(tk: str) -> pd.DataFrame | None:
    tk = PRICE_ALIAS.get(tk, tk)
    p = RAW_PX / f"{tk.replace('=', '_').replace('^', '')}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p).dropna(subset=["close"])
    d = d.drop_duplicates("date").sort_values("date").set_index("date")
    if tk.endswith("=F"):
        d = d[d.index.day_of_week < 5]
    return d


def ewma_sigma(r: pd.Series, lam: float = 0.97, init: int = 20) -> pd.Series:
    """EWMA daily sigma using returns through t (sigma_t is known at the close of t)."""
    x = r.fillna(0.0).to_numpy()
    out = np.full(len(x), np.nan)
    v = np.nanvar(x[:init]) if len(x) > init else np.nan
    for i in range(len(x)):
        v = lam * v + (1 - lam) * x[i] ** 2
        if i >= init:
            out[i] = np.sqrt(v)
    return pd.Series(out, index=r.index)


def clean_returns(tk: str) -> pd.DataFrame:
    """Daily frame: close, r_raw, r (roll-cleaned primary), r_roll0 (all candidates zeroed), sigma (ex-ante through t),
    flags. Proxy-confirmed roll gaps are zeroed in r."""
    d = px(tk)
    pr = UNIVERSE[tk][3]
    out = pd.DataFrame(index=d.index)
    c = d.close.astype(float)
    out["close"] = c
    bad = c <= 0
    lr = np.log(c.where(~bad))
    r = lr.diff()
    r[bad | bad.shift(1, fill_value=False)] = np.nan
    out["r_raw"] = r
    # ex-ante sigma for the candidate test: built iteratively on cleaned returns
    prox = px(pr) if pr else None
    rp = np.log(prox.close).diff().reindex(out.index) if prox is not None else pd.Series(np.nan, index=out.index)
    lam = 0.97
    x = r.to_numpy()
    xp = rp.to_numpy()
    clean = x.copy()
    clean0 = x.copy()
    cand = np.zeros(len(x), bool)
    conf = np.zeros(len(x), bool)
    v = np.nan
    first = np.where(np.isfinite(x))[0]
    if len(first) > 25:
        v = np.nanvar(x[first[0]: first[0] + 20])
    for i in range(len(x)):
        s_prev = np.sqrt(v) if np.isfinite(v) else np.nan
        xi = x[i]
        if np.isfinite(xi) and np.isfinite(s_prev) and abs(xi) > 4 * s_prev:
            cand[i] = True
            clean0[i] = 0.0
            if np.isfinite(xp[i]) and abs(xi - xp[i]) > 3 * s_prev:
                conf[i] = True
                clean[i] = 0.0
        ci = clean[i]
        if np.isfinite(ci):
            v = ci * ci if not np.isfinite(v) else lam * v + (1 - lam) * ci * ci
    out["r"] = clean
    out["r_roll0"] = clean0
    out["roll_cand"] = cand
    out["roll_conf"] = conf
    out["sigma"] = ewma_sigma(pd.Series(clean, index=out.index))
    return out


def fwd_targets(daily: pd.DataFrame, entry_idx: np.ndarray, col: str = "r") -> pd.DataFrame:
    """y_h = sum of next h daily returns / (sigma_e sqrt h); NaN if any return in the window is NaN or too short."""
    r = daily[col].to_numpy(float)
    sig = daily["sigma"].to_numpy(float)
    cs = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(r))])
    nanc = np.concatenate([[0], np.cumsum(~np.isfinite(r))])
    n = len(r)
    res = {}
    for h in HORIZONS:
        y = np.full(len(entry_idx), np.nan)
        ex = np.full(len(entry_idx), -1)
        for j, e in enumerate(entry_idx):
            if e < 0 or e + h >= n:
                continue
            if nanc[e + h + 1] - nanc[e + 1] > 0 or not np.isfinite(sig[e]) or sig[e] <= 0:
                continue
            y[j] = (cs[e + h + 1] - cs[e + 1]) / (sig[e] * np.sqrt(h))
            ex[j] = e + h
        res[f"y{h}"] = y
        res[f"ex{h}"] = ex
    return pd.DataFrame(res)


def build_panel() -> pd.DataFrame:
    """Weekly instrument panel: one row per (ticker, report) with features (disagg/TFF primary + legacy), release,
    entry dates (base Monday-close and Friday-close sensitivity), forward targets for every variant."""
    rows = []
    cover = {}
    for tk, (cls, codes, rep, proxy, *_rest) in UNIVERSE.items():
        ds = DISAGG if rep == "disagg" else TFF
        prim = weekly_keep(cot_frame(ds, codes))
        leg = weekly_keep(cot_frame(LEGACY, codes))
        if prim.empty and leg.empty:
            cover[tk] = "no COT"
            continue
        fp = features(prim) if not prim.empty else pd.DataFrame({"report": []})
        fl = features(leg, prefix="G_") if not leg.empty else pd.DataFrame({"report": []})
        f = fl.merge(fp, on="report", how="outer").sort_values("report").reset_index(drop=True)
        daily = clean_returns(tk)
        if daily is None or daily.empty:
            cover[tk] = "no prices"
            continue
        dates = daily.index.to_numpy()
        rel = [release_date(r) for r in f.report]
        f["release"] = [pd.Timestamp(a) for a, _ in rel]
        f["shifted"] = [b for _, b in rel]
        f["shutdown"] = [in_shutdown(r) for r in f.report]
        # base entry: first trading day with date > release; Friday sensitivity: first trading day >= release
        e_base = np.searchsorted(dates, f.release.to_numpy(dtype="datetime64[ns]"), side="right")
        e_fri = np.searchsorted(dates, f.release.to_numpy(dtype="datetime64[ns]"), side="left")
        e_base = np.where(e_base < len(dates), e_base, -1)
        e_fri = np.where(e_fri < len(dates), e_fri, -1)
        f["entry"] = [pd.Timestamp(dates[i]) if i >= 0 else pd.NaT for i in e_base]
        f["sigma_e"] = [daily.sigma.iloc[i] if i >= 0 else np.nan for i in e_base]
        f["price_e"] = [daily.close.iloc[i] if i >= 0 else np.nan for i in e_base]
        f["e_idx"] = e_base
        base = fwd_targets(daily, e_base, "r")
        raw = fwd_targets(daily, e_base, "r_raw").add_suffix("_raw")
        r0 = fwd_targets(daily, e_base, "r_roll0").add_suffix("_r0")
        fri = fwd_targets(daily, e_fri, "r").add_suffix("_fri")
        g = pd.concat([f, base, raw[[c for c in raw if c.startswith("y")]], r0[[c for c in r0 if c.startswith("y")]],
                       fri[[c for c in fri if c.startswith("y")]]], axis=1)
        for h in HORIZONS:
            g[f"exit{h}"] = [pd.Timestamp(dates[i]) if i >= 0 else pd.NaT for i in base[f"ex{h}"]]
        g = g.drop(columns=[c for c in g if c.startswith("ex") and c[2:].isdigit()])
        # ETF proxy variant
        if proxy:
            pd_ = px(proxy)
            if pd_ is not None:
                pdl = pd.DataFrame(index=pd_.index)
                pdl["r"] = np.log(pd_.close).diff()
                pdl["sigma"] = ewma_sigma(pdl.r)
                pdates = pdl.index.to_numpy()
                pe = np.searchsorted(pdates, f.release.to_numpy(dtype="datetime64[ns]"), side="right")
                pe = np.where(pe < len(pdates), pe, -1)
                et = fwd_targets(pdl, pe, "r")
                for h in HORIZONS:
                    g[f"y{h}_etf"] = et[f"y{h}"].values
        g["ticker"] = tk
        g["cls"] = cls
        g["n_roll_conf"] = int(daily.roll_conf.sum())
        g["n_roll_cand"] = int(daily.roll_cand.sum())
        rows.append(g)
        cover[tk] = {"cot_primary": [str(prim.report.min()) if len(prim) else None, str(prim.report.max()) if len(prim) else None, len(prim)],
                     "cot_legacy": [str(leg.report.min()) if len(leg) else None, len(leg)],
                     "px": [str(daily.index.min().date()), str(daily.index.max().date()), len(daily)],
                     "roll_conf": int(daily.roll_conf.sum()), "roll_cand": int(daily.roll_cand.sum()),
                     "shifted_weeks": int(f.shifted.sum()), "shutdown_weeks": int(f.shutdown.sum())}
        print(tk, cover[tk], flush=True)
    p = pd.concat(rows, ignore_index=True)
    p = p[~p.shutdown].copy()
    p["report"] = pd.to_datetime(p.report)
    # segments (entry-based; IS windows must end before the cutoff for each horizon)
    for h in HORIZONS:
        seg = np.where(p.entry >= CUTOFF, "clean_holdout", np.where(p[f"exit{h}"] < CUTOFF, "llm_in_sample", "purged"))
        p[f"seg{h}"] = seg
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / "panel.parquet")
    (OUT / "coverage.json").write_text(json.dumps(cover, indent=1, default=str))
    return p


def daily_returns_all() -> pd.DataFrame:
    """Wide frame of cleaned daily log returns and sigmas for all tickers (for books / pairs)."""
    r, s, c = {}, {}, {}
    for tk in UNIVERSE:
        d = clean_returns(tk)
        r[tk], s[tk], c[tk] = d.r, d.sigma, d.close
    R, S, C = pd.DataFrame(r), pd.DataFrame(s), pd.DataFrame(c)
    R.to_parquet(OUT / "daily_r.parquet")
    S.to_parquet(OUT / "daily_sigma.parquet")
    C.to_parquet(OUT / "daily_close.parquet")
    return R


def macro_pit() -> pd.DataFrame:
    """Daily (calendar) frame of macro series as known at each date: value of the latest obs with rule_ts < date."""
    ids = ["DGS3MO", "DGS2", "DGS10", "T10YIE", "DFII10", "BAA10Y", "DTWEXBGS", "VIXCLS", "DFF"]
    idx = pd.date_range("1999-01-01", "2027-01-31", freq="D")
    out = pd.DataFrame(index=idx)
    meta = {}
    for sid in ids:
        d = pd.read_parquet(MACRO_DIR / f"{sid}.parquet")
        d = d.dropna(subset=["value"])
        known = pd.to_datetime(d.rule_ts).dt.tz_convert(None).dt.normalize() + pd.Timedelta(days=1)  # usable from the next day
        s = pd.Series(d.value.to_numpy(float), index=known).groupby(level=0).last().sort_index()
        out[sid] = s.reindex(idx, method="ffill")
        lag = (pd.to_datetime(d.rule_ts).dt.tz_convert(None) - pd.to_datetime(d.obs_date)).dt.days
        meta[sid] = {"start": str(d.obs_date.min()), "end": str(d.obs_date.max()), "median_release_lag_days": float(lag.median())}
    out.to_parquet(OUT / "macro_pit.parquet")
    (OUT / "macro_meta.json").write_text(json.dumps(meta, indent=1))
    return out


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "build"
    if cmd == "fetch":
        log = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "cot": fetch_cot(), "px": fetch_prices()}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "fetch_log.json").write_text(json.dumps(log, indent=1, default=str))
    elif cmd == "build":
        build_panel()
        daily_returns_all()
        macro_pit()


if __name__ == "__main__":
    main(sys.argv[1:])
