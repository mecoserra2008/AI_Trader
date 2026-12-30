"""FEEDQA data: the frozen lake extracts, the players.v2 implied-vol word and its SVI twin, the Fear & Greed design
matrix, and the readers of the printed desk values. Pure functions are unit-tested (tests/test_feedqa.py)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from . import common as C

INPUTS = {"dvol": "inputs/dvol.parquet", "svi": "inputs/svi.parquet", "fng": "inputs/fng.parquet"}
SVI_SERIES = ("iv_atm_30", "iv_atm_7", "iv_atm_90")


# ============================================================================ frozen extracts (premise only)
def extract() -> dict:
    """Lake.read_asof('alt_series', DATA_ASOF) for the three feeds; written once to data/research/feedqa/inputs/."""
    import polars as pl

    from ai_trader.storage.lake import Lake

    lake = Lake()
    out = {}
    d = lake.read_asof("alt_series", C.DATA_ASOF, symbols=list(C.COINS), filters={"source": "deribit", "series_id": "dvol_close"})
    out["dvol"] = d
    parts = [lake.read_asof("alt_series", C.DATA_ASOF, symbols=list(C.COINS), filters={"source": "deribit_svi", "series_id": s}) for s in SVI_SERIES]
    out["svi"] = pl.concat(parts)
    out["fng"] = lake.read_asof("alt_series", C.DATA_ASOF, filters={"source": "alternative_me", "series_id": "fear_greed"})
    res = {}
    for k, df in out.items():
        p = C.guard(C.OUT / INPUTS[k])
        df.write_parquet(p)
        res[k] = {"rows": df.height, "path": INPUTS[k]}
    return res


def load_input(k: str):
    import polars as pl

    return pl.read_parquet(C.OUT / INPUTS[k])


def to_ms(s) -> np.ndarray:
    import polars as pl

    return s.cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).to_numpy()


# ============================================================================ the implied-vol word (unit-tested)
def pct(x: np.ndarray, v: float) -> float | None:
    """live.players._pct (copied; a premise check asserts equality with the live function)."""
    x = x[np.isfinite(x)]
    if not len(x) or not np.isfinite(v):
        return None
    return float((np.sum(x < v) + 0.5 * np.sum(x == v)) / len(x))


def word(p: float | None, hi: float = C.HI, lo: float = C.LO) -> str:
    """players.pattern's implied-vol word for a 90-day percentile."""
    if p is None:
        return ""
    if p >= hi:
        return "high"
    if p <= lo:
        return "low"
    return ""


def window_pct(ev_ms: np.ndarray, kn_ms: np.ndarray, val: np.ndarray, as_of_ms: int, days: int = C.WINDOW_DAYS) -> tuple[int | None, float | None, float | None]:
    """players.dvol at as_of on one series (rows sorted by event_ts, nulls dropped): rows known <= as_of with event_ts >=
    as_of - days; returns (event_ts of the last row, its level, its percentile in the window)."""
    m = (kn_ms <= as_of_ms) & (ev_ms >= as_of_ms - days * C.DAY_MS) & np.isfinite(val)
    if not m.any():
        return None, None, None
    x = val[m]
    return int(ev_ms[m][-1]), float(x[-1]), pct(x, float(x[-1]))


def series(df, entity: str, series_id: str | None = None):
    import polars as pl

    d = df.filter(pl.col("entity") == entity)
    if series_id is not None:
        d = d.filter(pl.col("series_id") == series_id)
    d = d.sort("event_ts").drop_nulls("value")
    return to_ms(d["event_ts"]), to_ms(d["known_ts"]), d["value"].cast(pl.Float64).to_numpy()


def daily_words(dvol, svi, coin: str, svi_series: str = "iv_atm_30", d0: date = date(2021, 3, 24), d1: date = date(2026, 12, 31)) -> list[dict]:
    """Per UTC day d, at d 08:05: the DVOL word (players.dvol rule) and the same rule on the SVI series. A day is usable iff
    the DVOL row is the 07:00 bar and the SVI row is d 08:00 (both known by 08:05)."""
    ev_d, kn_d, v_d = series(dvol, coin)
    ev_s, kn_s, v_s = series(svi, coin, svi_series)
    out = []
    d = d0
    while d < d1:
        a = int(datetime(d.year, d.month, d.day, C.ASOF_HOUR, C.ASOF_MIN, tzinfo=UTC).timestamp() * 1000)
        td, ld, pd_ = window_pct(ev_d, kn_d, v_d, a)
        ts, ls, ps = window_pct(ev_s, kn_s, v_s, a)
        ok = td == a - C.ASOF_MIN * 60_000 - 3_600_000 and ts == a - C.ASOF_MIN * 60_000
        out.append({"day": d.isoformat(), "ok": bool(ok), "dvol": ld, "dvol_pct": pd_, "svi": ls, "svi_pct": ps,
                    "w_dvol": word(pd_) if ok else "", "w_svi": word(ps) if ok else ""})
        d += timedelta(days=1)
    return out


def agreement(wa, wb) -> tuple[float | None, int]:
    """Share of days on which the two words are equal, among days on which either prints a word."""
    wa, wb = np.asarray(wa), np.asarray(wb)
    m = (wa != "") | (wb != "")
    n = int(m.sum())
    return (float(np.mean(wa[m] == wb[m])) if n else None), n


def block_starts(n: int, block: int, rng, B: int) -> np.ndarray:
    """Moving-block bootstrap index matrix (B x n): ceil(n / block) blocks of consecutive days, truncated to n."""
    k = -(-n // block)
    st = rng.integers(0, max(n - block + 1, 1), size=(B, k))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return np.minimum(idx, n - 1)


def boot_agreement(wa, wb, block: int, B: int, rng) -> np.ndarray:
    wa, wb = np.asarray(wa), np.asarray(wb)
    either = ((wa != "") | (wb != "")).astype(float)
    agree = (((wa != "") | (wb != "")) & (wa == wb)).astype(float)
    idx = block_starts(len(wa), block, rng, B)
    den = either[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, agree[idx].sum(1) / den, np.nan)


def kappa(wa, wb) -> float | None:
    """Cohen's kappa of the three-way word (high / low / none) over all usable days (an arm)."""
    wa, wb = np.asarray(wa), np.asarray(wb)
    if not len(wa):
        return None
    cats = ("high", "low", "")
    po = float(np.mean(wa == wb))
    pe = float(sum(np.mean(wa == c) * np.mean(wb == c) for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else None


# ============================================================================ Fear & Greed design (unit-tested)
def btc_daily():
    import polars as pl

    d = pl.read_parquet(C.COTX / "BTC-USD.parquet").select("date", "close").drop_nulls().sort("date")
    return [x.date() if isinstance(x, datetime) else x for x in d["date"].to_list()], d["close"].to_numpy().astype(float)


def btc_features(days: list[date], close: np.ndarray) -> dict[date, dict]:
    """Per BTC-USD UTC day t (yfinance: the 00:00-24:00 UTC day, close at its end): r30 = ln C_t / C_{t-30}, lnrv30 =
    ln sd of the 30 daily log returns ending t (ddof 1), r7 = ln C_t / C_{t-7}, dd90 = ln C_t / max(C_{t-89..t}).
    Rows need 30 / 7 / 90 previous consecutive calendar days."""
    lc = np.log(close)
    ret = np.r_[np.nan, np.diff(lc)]
    gap = np.r_[False, np.array([(days[i] - days[i - 1]).days != 1 for i in range(1, len(days))])]
    out = {}
    for i in range(90, len(days)):
        if gap[i - 89:i + 1].any():
            continue
        out[days[i]] = {"r30": lc[i] - lc[i - 30], "lnrv30": float(np.log(np.std(ret[i - 29:i + 1], ddof=1))),
                        "r7": lc[i] - lc[i - 7], "dd90": lc[i] - float(np.max(lc[i - 89:i + 1]))}
    return out


def fng_design(fng, feats: dict, lag_days: int = 1) -> list[dict]:
    """F&G of day D (stamp D 00:00 UTC, known 01:00) against BTC features of day D - lag_days (lag 1 = closes through the end
    of D - 1, the last day the index can have seen; lag 0 = an arm)."""
    import polars as pl

    d = fng.sort("event_ts").drop_nulls("value")
    rows = []
    for t, v in zip(d["event_ts"].to_list(), d["value"].cast(pl.Float64).to_list(), strict=True):
        D = t.astimezone(UTC).date()
        f = feats.get(D - timedelta(days=lag_days))
        if f is not None:
            rows.append({"day": D, "y": float(v), **f})
    return rows


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    Z = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ b
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(e @ e) / sst if sst > 0 else float("nan")


def ols_fit(y: np.ndarray, X: np.ndarray, lags: int = 30) -> dict:
    """OLS with Newey-West (Bartlett, `lags`) standard errors (an arm)."""
    n = len(y)
    Z = np.column_stack([np.ones(n), X])
    ZZi = np.linalg.inv(Z.T @ Z)
    b = ZZi @ Z.T @ y
    e = y - Z @ b
    u = Z * e[:, None]
    S = u.T @ u
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = ZZi @ S @ ZZi
    return {"b": b.tolist(), "se_hac": np.sqrt(np.diag(V)).tolist(), "r2": ols_r2(y, X), "n": n}


def boot_r2(y: np.ndarray, X: np.ndarray, block: int, B: int, rng) -> np.ndarray:
    idx = block_starts(len(y), block, rng, B)
    return np.array([ols_r2(y[i], X[i]) for i in idx])


def ar1_phi(y: np.ndarray) -> float:
    y = y - y.mean()
    return float(np.dot(y[1:], y[:-1]) / np.dot(y[:-1], y[:-1]))


def ar1_sim(n: int, phi: float, rng, burn: int = 500) -> np.ndarray:
    from scipy.signal import lfilter

    e = rng.standard_normal(n + burn)
    e[0] /= np.sqrt(max(1 - phi * phi, 1e-6))
    return lfilter([1.0], [1.0, -phi], e)[burn:]


# ============================================================================ printed desk values
def snapshot_files(kind: str) -> list[Path]:
    return sorted((C.ROOT / "research" / "desk").glob(f"20*/*/{kind}.json"))


def printed_dvol() -> list[dict]:
    """players.dvol and the implied-vol word as printed in every tape.json (BTCUSDT / ETHUSDT)."""
    out = []
    for p in snapshot_files("tape"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a torn file is counted, not fatal
            out.append({"file": p.as_posix(), "error": "unreadable"})
            continue
        for t in d.get("tokens") or []:
            if t.get("symbol") not in ("BTCUSDT", "ETHUSDT"):
                continue
            pl_ = t.get("players") or {}
            dv = pl_.get("dvol") or {}
            pat = pl_.get("pattern") or ""
            w = "high" if "implied vol high" in pat else "low" if "implied vol low" in pat else ""
            out.append({"file": str(p.relative_to(C.ROOT)).replace("\\", "/"), "as_of": d.get("as_of"), "symbol": t["symbol"],
                        "status": dv.get("status"), "ts": dv.get("ts"), "level": dv.get("level"), "pct": dv.get("pct_90d"), "word": w,
                        "has_pattern": bool(pat)})
    return out


def printed_fng() -> list[dict]:
    out = []
    for p in snapshot_files("news"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        f = d.get("fear_greed") or {}
        if f.get("status") == "ok":
            out.append({"file": str(p.relative_to(C.ROOT)).replace("\\", "/"), "as_of": d.get("as_of"), "value": f.get("value"), "day": f.get("day")})
    return out


def iso_ms(s: str) -> int:
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    t = t if t.tzinfo else t.replace(tzinfo=UTC)
    return int(t.timestamp() * 1000)
