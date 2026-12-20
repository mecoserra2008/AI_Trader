"""VOLX data: forecasts, realised variance, implied vol and option prices per entry (H-VOLX-1..3; research / paper only).

Registered before any statistic: research/hypotheses.yaml block VOLX (draft research/hypotheses_pending/VOLX.yaml, commit
8e48bee; registration + operational clarifications commit d399297). Every definition below is the registered one.

Reused, not rebuilt:
  * VOLTF stage 1 (voltf_vol / voltf_data): the 5 m Bybit perp grid, the M2 log-HAR design and its monthly expanding OLS.
    1d forecast = the stored M2 24h prediction at the 08:00 row; 7d forecast = the same code at h = 2016 5 m bars.
  * vols_study (audit2): straddle_entry on Deribit prints (hourly aggregates, OPX every-print fallback), Black-76.

Per entry (underlying x tenor) one row: S0, K, IV_ATM, call / put mid and half-spread in USD, the price source, RV_hat and
RV_realised (annualised vols). ETH 1d is not available (no prints, no 1d surface point).
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "volx"
AS_OF = datetime(2026, 12, 20, 21, 0, tzinfo=UTC)
CUT = date(2026, 7, 1)
START = date(2022, 7, 1)
DAY_MS, H_MS, FIVE_MS = 86_400_000, 3_600_000, 300_000
TENORS = {"1d": 1, "7d": 7}
BARS_5M = {"1d": 288, "7d": 2016}
SYMS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
CELLS = [("BTC", "1d"), ("BTC", "7d"), ("ETH", "7d")]          # ETH 1d: not available (registered)
HALF_FIT_START, HALF_FIT_END = date(2021, 1, 1), date(2026, 6, 30)


def segment(d: date) -> str:
    return "llm_in_sample" if d < CUT else "clean_holdout"


def ms_of(d: date, hour: int = 8) -> int:
    return int(datetime(d.year, d.month, d.day, hour, tzinfo=UTC).timestamp() * 1000)


def tick_coin(price_coin: float) -> float:
    """Deribit BTC / ETH option tick: 0.0001 coin below 0.005, 0.0005 at or above."""
    return 0.0005 if price_coin >= 0.005 else 0.0001


# ====================================================================== lake reads (point in time)
def lake():
    from ai_trader.storage.lake import Lake

    return Lake()


def perp_1h(sym: str, L=None) -> pl.DataFrame:
    if sym.upper().startswith("SPY"):
        raise ValueError("SPY / SPYUSDT is never used")
    L = L or lake()
    b = L.read_asof("bars", AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                    columns=["event_ts", "open", "close"])
    b = b.sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    return b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms"))


def funding(sym: str, L=None) -> pl.DataFrame:
    L = L or lake()
    f = L.read_asof("funding", AS_OF, symbols=[sym], filters={"venue": "bybit"}, columns=["event_ts", "rate"])
    return f.sort("event_ts").unique("event_ts", keep="last").sort("event_ts").with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms"))


def svi_atm7(coin: str, L=None) -> dict[date, float]:
    """deribit_svi iv_atm_7 of each day's 08:00 fit, known by 08:01 (point in time)."""
    L = L or lake()
    a = L.read_asof("alt_series", AS_OF, symbols=[coin], filters={"source": "deribit_svi"},
                    columns=["series_id", "entity", "event_ts", "value", "known_ts"])
    a = a.filter(pl.col("series_id") == "iv_atm_7").sort("known_ts")
    out = {}
    for ev, kn, v in a.select("event_ts", "known_ts", "value").iter_rows():
        d = ev.astimezone(UTC).date()
        if kn.timestamp() * 1000 <= ms_of(d) + 60_000 and v is not None and np.isfinite(v):
            out[d] = float(v)
    return out


# ====================================================================== forecasts and realised variance (VOLTF code)
def grid(sym: str):
    from ai_trader.research import voltf_data as V
    from ai_trader.research.voltf_vol import Grid

    t0, n = V.common_grid()
    return Grid(t0, FIVE_MS, V.grid_5m(sym, t0, n))


def idx_0800(G) -> np.ndarray:
    """Bar indices whose close is at 08:00 UTC (features use bars closing <= 08:00)."""
    i = np.arange(95, G.n, 288)
    assert np.all((G.time_ms(i) // H_MS) % 24 == 8)
    return i


def forecast_1d(sym: str) -> dict[date, float]:
    """Stored VOLTF M2 24h prediction at the 08:00 row: variance over the next 24h = exp(m2 + s2^2 / 2)."""
    from ai_trader.research import voltf_data as V

    p = pl.read_parquet(V.OUT / "stage1" / "L" / f"pred_{sym}_24h.parquet", columns=["ms", "m2", "s2"])
    p = p.filter(((pl.col("ms") // H_MS) % 24 == 8) & pl.col("m2").is_not_nan() & pl.col("s2").is_not_nan())
    return {datetime.fromtimestamp(ms / 1000, UTC).date(): float(math.exp(m + s * s / 2)) for ms, m, s in p.select("ms", "m2", "s2").iter_rows()}


def forecast_7d(G) -> dict[date, float]:
    """VOLTF M2 design at h = 2016 5 m bars (HAR windows 1d / 7d / 30d, diurnal terms zeroed as at 24h), origins every day at
    08:00, monthly expanding OLS on origins whose target window ended before the refit (voltf_vol.fit_ols_piecewise)."""
    from ai_trader.research import voltf_vol as VV

    VV.L_H.setdefault("7d", 2016)
    VV.L_W.setdefault("7d", [288, 2016, 8640])
    i = idx_0800(G)
    first_ok = int(np.argmax(np.isfinite(G.r)))
    i = i[i >= first_ok + 8640]
    f = VV.features(G, "7d", i, "L", None, None, "X")
    for k in ("s1", "c1", "s2", "c2", "s3", "c3"):
        f[k] = np.zeros(len(i))
    X = VV.design(f, "7d", "L", "M2")
    end = f["ms"] + 2016 * FIVE_MS
    refits = VV.month_starts(int(G.time_ms(np.array([first_ok]))[0]), VV.MIN_DAYS["L"])
    ((m, s, _),) = VV.fit_ols_piecewise(X, f["lrv_next"], end, refits, [(X, f["ms"])])
    out = {}
    for t, mm, ss in zip(f["ms"], m, s, strict=True):
        if np.isfinite(mm) and np.isfinite(ss):
            out[datetime.fromtimestamp(t / 1000, UTC).date()] = float(math.exp(mm + ss * ss / 2))
    return out


def realised(G, tenor: str) -> dict[date, float]:
    """Sum of squared 5 m log returns over (08:00 D, 08:00 D + T] (coverage >= 80 %, rescaled)."""
    i = idx_0800(G)
    v = G.fwd("rv", i, BARS_5M[tenor], min_cov=0.8)
    t = G.time_ms(i)
    return {datetime.fromtimestamp(tt / 1000, UTC).date(): float(x) for tt, x in zip(t, v, strict=True) if np.isfinite(x)}


def ann_vol(var_T: float, t_days: float) -> float:
    return math.sqrt(var_T * 365.0 / t_days) if np.isfinite(var_T) and var_T > 0 else float("nan")


# ====================================================================== option prices
def b76(F: float, K: float, s: float, T: float) -> tuple[float, float, float]:
    from ai_trader.research.vols_study import b76 as _b76

    return _b76(F, K, s, T)


def print_entry(entry: date, expiry: date) -> dict | None:
    """BTC straddle at real prints (vols_study.straddle_entry), half-spread floored at half a tick (registered)."""
    from ai_trader.research.vols_study import straddle_entry

    en = straddle_entry(entry, expiry)
    if en is None:
        return None
    L = en["legs"]
    iv = float(np.nanmean([L["C"]["iv"], L["P"]["iv"]]))
    if not np.isfinite(iv) or iv <= 0:
        return None
    out = {"S0": en["S0"], "K": en["K"], "iv": iv, "hour": en["hour"], "src": "prints"}
    for cp in ("C", "P"):
        out[f"mid_{cp}"] = L[cp]["mark"]
        out[f"half_{cp}"] = max(L[cp]["half"], L[cp]["half_tick"])
        out[f"n_{cp}"] = L[cp]["n"]
    return out


def fit_half_model() -> dict:
    """OLS of log(max(mad, half tick) / mark) on [1, |ln K/S|, ln DTE, ln IV], BTC entry-hour rows, IS fit window."""
    from ai_trader.research.vols_study import OPT

    rows = []
    m = date(HALF_FIT_START.year, HALF_FIT_START.month, 1)
    while m <= HALF_FIT_END:
        f = OPT / f"btc_{m:%Y-%m}.parquet"
        if f.exists():
            d = (pl.scan_parquet(f).select("expiry", "strike", "n", "last_iv", "last_mark", "last_index", "mad_mark", "hour")
                 .filter(pl.col("hour").dt.hour().is_in([8, 9]) & (pl.col("n") >= 2) & (pl.col("last_mark") > 0)
                         & pl.col("mad_mark").is_not_null() & (pl.col("last_iv") > 0))
                 .with_columns(pl.col("hour").dt.date().alias("day"))
                 .with_columns((pl.col("expiry") - pl.col("day")).dt.total_days().alias("dte"),
                               (pl.col("strike") / pl.col("last_index")).log().abs().alias("mny"))
                 .filter((pl.col("dte") >= 1) & (pl.col("dte") <= 30) & (pl.col("mny") <= 0.10) & (pl.col("day") <= HALF_FIT_END))
                 .collect())
            rows.append(d.select("mny", "dte", "last_iv", "last_mark", "mad_mark"))
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    d = pl.concat(rows)
    mark = d["last_mark"].to_numpy()
    tick = np.where(mark >= 0.005, 0.0005, 0.0001)
    y = np.log(np.maximum(d["mad_mark"].to_numpy(), 0.5 * tick) / mark)
    X = np.column_stack([np.ones(d.height), d["mny"].to_numpy(), np.log(d["dte"].to_numpy().astype(float)), np.log(d["last_iv"].to_numpy() / 100.0)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return {"beta": [float(b) for b in beta], "n": int(d.height), "r2": float(1 - res.var() / y.var()),
            "cols": ["const", "abs_ln_K_S", "ln_dte", "ln_iv"], "window": [str(HALF_FIT_START), str(HALF_FIT_END)]}


def half_from_model(model: dict, mid_usd: float, S0: float, mny: float, dte: float, iv: float) -> float:
    b = model["beta"]
    share = math.exp(b[0] + b[1] * mny + b[2] * math.log(dte) + b[3] * math.log(iv))
    return max(share * mid_usd, 0.5 * tick_coin(mid_usd / S0) * S0)


def svi_entry(S0: float, iv: float, t_days: float, model: dict) -> dict:
    """SVI-priced ATM straddle (strike S0, Black-76 mid at the SVI ATM IV, half-spread from the model)."""
    c, p, _ = b76(S0, S0, iv, t_days / 365.0)
    out = {"S0": S0, "K": S0, "iv": iv, "hour": 8, "src": "svi", "mid_C": c, "mid_P": p, "n_C": 0, "n_P": 0}
    out["half_C"] = half_from_model(model, c, S0, 0.0, t_days, iv)
    out["half_P"] = half_from_model(model, p, S0, 0.0, t_days, iv)
    return out


def fridays(start: date, end: date) -> list[date]:
    d = start + timedelta(days=(4 - start.weekday()) % 7)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def entry_dates(tenor: str, last: date) -> list[date]:
    if tenor == "7d":
        return fridays(START, last)
    return [START + timedelta(days=k) for k in range((last - START).days + 1)]
