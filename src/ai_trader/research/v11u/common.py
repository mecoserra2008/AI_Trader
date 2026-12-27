"""V11U common layer (registered ae39979, block V11U): the U47 panel (the 46 V11 markets + YM), point-in-time liquidity
(yfinance dollar volume; cached CFTC legacy open interest), segments and statistics.

Nothing here edits the TRENDSR engine or data modules: YM is added to a COPY of the TRENDSR universe table only while its
frame is built.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "v11u"
SEED = 20261227
IS0 = pd.Timestamp("2005-01-04")
CUT = pd.Timestamp("2026-07-01")
IS1 = pd.Timestamp("2026-06-30")
YEARS = tuple(range(2001, 2028))                 # decision years (1 Jan); 2000 uses the 2001 set; 2027 = forward set
FLOOR = 50e6
YM = ("YM=F", "Equity", "F", "USD", 5, 1.0, "HMUZ", 15)
PROXIES = ("DX", "FESX9", "FDAX9", "LFT9", "HSI", "YAP4", "SXF")
N_TRIALS = 903
COT_OI_FLOOR = 1e9
# TRENDSR code -> cached CFTC legacy codes (data/raw/cftc/6dca-aqww.parquet; spliced by the larger OI per report)
COT_CODES = {"6E": ["099741"], "6J": ["097741"], "6B": ["096742"], "6A": ["232741"], "6C": ["090741"], "6S": ["092741"],
             "ZT": ["042601"], "ZF": ["044601"], "ZN": ["043602"], "ZB": ["020601"], "ES": ["13874A"], "NQ": ["209742"],
             "YM": ["124603"], "RTY": ["239742", "23977A"], "CL": ["067651"], "BRN": ["06765T"], "NG": ["023651"],
             "GC": ["088691"], "SI": ["084691"], "HG": ["085692"], "PL": ["076651"], "ZC": ["002602"], "ZS": ["005602"],
             "ZW": ["001602"], "KC": ["083731"], "SB": ["080732"], "LE": ["057642"], "BTC": ["133741"]}


def panel_frames() -> tuple[dict, dict, dict]:
    """(frames, meta, cls) for U47: trendsr futures_frames('cal', 'FS') + YM, base costs."""
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as R

    fr, meta0 = R.futures_frames("cal", "FS")
    assert len(fr) == 46, sorted(fr)
    had = "YM" in D.UNIVERSE
    assert not had
    D.UNIVERSE["YM"] = YM
    try:
        f = D.roll_frame("YM", mode="cal")
    finally:
        D.UNIVERSE.pop("YM", None)
    f = f[f.index >= R.START]
    fr["YM"] = f
    meta0["YM"] = {"mult": float(YM[4]), "ccy": "USD", "cls": "Equity", "tier": "F", "tick": YM[5]}
    meta = R.set_costs(meta0, "base")
    return fr, meta, {k: v["cls"] for k, v in meta.items()}


def official_names(names) -> list[str]:
    return [n for n in names if n != "YM"]


# ------------------------------------------------------------------------------------------------ liquidity (PIT)
def fx_usd(fx: dict, ccy: str, index: pd.DatetimeIndex) -> pd.Series:
    if ccy == "USD":
        return pd.Series(1.0, index=index)
    return fx[ccy].reindex(index, method="ffill")


def dollar_volume(frames: dict, meta: dict, fx: dict) -> dict[str, pd.Series]:
    """Daily yfinance volume x raw close x multiplier x FX (USD) per future (proxies excluded); NaN where volume <= 0."""
    out = {}
    for n, f in frames.items():
        if meta[n]["tier"] != "F":
            continue
        v = f["volume"].astype(float)
        dv = v * f["close"].astype(float) * meta[n]["mult"] * fx_usd(fx, meta[n]["ccy"], f.index).to_numpy()
        out[n] = dv.where(v > 0)
    return out


def liquidity_table(dv: dict[str, pd.Series], years=YEARS, win: int = 250, min_pos: int = 50, carry: int = 3) -> pd.DataFrame:
    """L(m, Y): median positive dollar volume over the last `win` sessions BEFORE 1 Jan Y (>= min_pos positive sessions);
    else the last L(m, Y-k), k <= carry; else NaN (unknown)."""
    L = pd.DataFrame(index=list(years), columns=sorted(dv), dtype=float)
    for n, s in dv.items():
        raw = {}
        for y in years:
            past = s.loc[: pd.Timestamp(f"{y - 1}-12-31")]
            w = past.iloc[-win:]
            pos = w.dropna()
            raw[y] = float(pos.median()) if len(w) and len(pos) >= min_pos else np.nan
        for y in years:
            val = raw[y]
            k = 1
            while not np.isfinite(val) and k <= carry and (y - k) in raw:
                val = raw[y - k]
                k += 1
            L.loc[y, n] = val
    return L


def cot_oi_table(frames: dict, meta: dict, fx: dict, years=YEARS) -> pd.DataFrame:
    """Notional legacy open interest (USD) of the last cached report RELEASED (report + 3 days) before 1 Jan Y."""
    raw = pd.read_parquet(ROOT / "data" / "raw" / "cftc" / "6dca-aqww.parquet")
    raw["report"] = pd.to_datetime(raw.report_date_as_yyyy_mm_dd)
    raw["oi"] = pd.to_numeric(raw.open_interest_all, errors="coerce")
    T = pd.DataFrame(index=list(years), columns=sorted(COT_CODES), dtype=float)
    for n, codes in COT_CODES.items():
        if n not in frames:
            continue
        d = raw[raw.cftc_contract_market_code.isin(codes)].sort_values(["report", "oi"]).drop_duplicates("report", keep="last")
        d = d.set_index("report")["oi"]
        px = frames[n]["close"].astype(float) * meta[n]["mult"] * fx_usd(fx, meta[n]["ccy"], frames[n].index).to_numpy()
        for y in years:
            rel = d[d.index + pd.Timedelta(days=3) <= pd.Timestamp(f"{y - 1}-12-31")]
            if rel.empty:
                continue
            rd = rel.index[-1]
            p = px.loc[:rd]
            if p.empty:
                continue
            T.loc[y, n] = float(rel.iloc[-1] * p.iloc[-1])
    return T


def first_session(frames: dict) -> dict[str, pd.Timestamp]:
    return {n: f.index[0] for n, f in frames.items()}


def sessions_before(frames: dict, y: int) -> dict[str, int]:
    d = pd.Timestamp(f"{y}-01-01")
    return {n: int((f.index < d).sum()) for n, f in frames.items()}


# ------------------------------------------------------------------------------------------------ statistics
def sharpe252(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * math.sqrt(252)) if s > 0 else float("nan")


def seg(r: pd.Series, which: str) -> pd.Series:
    r = r.dropna()
    return r.loc[IS0:IS1] if which == "IS" else r.loc[CUT:]


def stats(r: pd.Series) -> dict:
    from ai_trader.research.trendsr import run as R

    out = {}
    for k in ("IS", "HO"):
        x = seg(r, k)
        if len(x) < 20:
            out[k] = {"n": len(x)}
            continue
        t, p = R.nw_t(x.to_numpy())
        eq = np.cumprod(1 + x.to_numpy())
        out[k] = {"n": len(x), "sharpe": sharpe252(x), "hac_t": t, "p_pos": p, "ann_ret": float(x.mean() * 252),
                  "ann_vol": float(x.std(ddof=1) * math.sqrt(252)), "max_dd": float((1 - eq / np.maximum.accumulate(eq)).max())}
    return out


def diff_vs(a: pd.Series, off: pd.Series, which: str = "IS") -> dict:
    """Rule a minus official: paired stationary-bootstrap Sharpe difference and the HAC (NW) t of the daily difference
    with a scaled to the official IS vol."""
    from ai_trader.research.trendsr import run as R

    j = pd.concat([seg(a, which), seg(off, which)], axis=1).dropna()
    if len(j) < 60:
        return {"n": len(j)}
    sa = seg(a, "IS").std(ddof=1)
    so = seg(off, "IS").std(ddof=1)
    d = j.iloc[:, 0] * (so / sa) - j.iloc[:, 1]
    t, _p = R.nw_t(d.to_numpy())
    b = R.sharpe_diff_boot(j.iloc[:, 0], j.iloc[:, 1])
    return {"n": len(j), "diff": b.get("diff"), "se_boot": b.get("se"), "p_boot_pos": b.get("p_pos"), "p_boot_neg": b.get("p_neg"),
            "corr": b.get("corr"), "nw_t_diff": t, "ann_diff_volmatched": float(d.mean() * 252)}


def q(a, ps=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{round(p * 100):02d}": float(np.quantile(a, p)) for p in ps} if len(a) else {}
