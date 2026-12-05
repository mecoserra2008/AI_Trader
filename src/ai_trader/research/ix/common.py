"""IX shared pieces: blocks, loaders, cost proxies, inference (NW, Holm, deflated Sharpe), trial log."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from ai_trader.research.ix.data import END, OUT, RAW, ROOT, universe

CUT = pd.Timestamp("2026-07-01", tz="UTC")       # research.knowledge_cutoff
VAL = pd.Timestamp("2026-11-14", tz="UTC")       # validation block start
FLOW0 = pd.Timestamp("2026-11-07", tz="UTC")     # lake flow start
START_1M = pd.Timestamp("2026-06-01", tz="UTC")
TAKER, MAKER, SLIP_FLOOR = 5.5, 2.0, 1.0
OUTD = OUT / "out"
TRIALS = OUT / "trials.jsonl"


def block(ts) -> np.ndarray:
    """'ins' (before the cutoff), 'disc' (07-01 .. 11-13), 'val' (11-14 .. END) for an array of UTC timestamps."""
    t = pd.DatetimeIndex(ts)
    return np.where(t < CUT, "ins", np.where(t < VAL, "disc", "val"))


# ----------------------------------------------------------------------------------------------------------- loaders
def k1m(sym: str) -> pd.DataFrame:
    """1m bars on a complete minute grid (missing minutes: OHLC = previous close, volume 0), index = open time."""
    d = pd.read_parquet(RAW / "k1m" / f"{sym}.parquet").set_index("event_ts").sort_index()
    if d.empty:
        return d
    idx = pd.date_range(d.index[0], END - pd.Timedelta(minutes=1), freq="1min")
    d = d.reindex(idx)
    c = d["close"].ffill()
    for col in ("open", "high", "low"):
        d[col] = d[col].fillna(c)
    d["close"] = c
    d["volume"] = d["volume"].fillna(0)
    d["turnover"] = d["turnover"].fillna(0)
    return d


def k1d(sym: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / "k1d" / f"{sym}.parquet").set_index("event_ts").sort_index()


def funding(sym: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / "funding" / f"{sym}.parquet")


def oi(sym: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / "oi" / f"{sym}.parquet")


def syms() -> list[str]:
    return [s for s in universe() if (RAW / "oi" / f"{s}.parquet").is_file()]


@lru_cache(1)
def instruments() -> dict:
    return json.loads((OUT / "instruments.json").read_text(encoding="utf-8"))


@lru_cache(1)
def half_spread() -> dict[str, float]:
    """Half-spread proxy in bp: flow_1m median spread_bps / 2 over 11-07 .. 11-13 where streamed, else the universe
    snapshot spread_bp / 2; floored at 0.5 bp (registered)."""
    snap = {u["symbol"]: float(u.get("spread_bp") or 0) for u in
            json.loads((ROOT / "data" / "mm" / "universe.json").read_text(encoding="utf-8"))["universe"]}
    out = {s: max(0.5, v / 2) for s, v in snap.items()}
    p = OUT / "spread_proxy.json"
    if p.is_file():
        for s, v in json.loads(p.read_text(encoding="utf-8")).items():
            out[s] = max(0.5, v / 2)
    return out


def taker_rt(sym: str) -> float:
    """Taker round trip cost in bp (registered): 2 x (5.5 + half spread + 1)."""
    return 2 * (TAKER + half_spread().get(sym, 5.0) + SLIP_FLOOR)


def build_spread_proxy() -> dict:
    import duckdb
    g = (ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear").as_posix()
    q = f"""select symbol, median(spread_bps) m from read_parquet('{g}/date=2026-11-*/*.parquet', hive_partitioning=1)
            where event_ts >= '2026-11-07' and event_ts < '2026-11-14' and book_cov >= 0.8 group by symbol"""
    d = duckdb.sql(q).df()
    res = {r.symbol: float(r.m) for r in d.itertuples() if np.isfinite(r.m)}
    (OUT / "spread_proxy.json").write_text(json.dumps(res, indent=0), encoding="utf-8")
    half_spread.cache_clear()
    return res


# --------------------------------------------------------------------------------------------------------- inference
def nw(x, lag: int) -> dict:
    """Mean, Newey-West (Bartlett) t and one-sided p for mean > 0 and mean < 0."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"mean": float(np.mean(x)) if n else float("nan"), "t": float("nan"), "n": n,
                "p_gt": float("nan"), "p_lt": float("nan"), "se": float("nan")}
    m = x.mean()
    e = x - m
    lag = int(max(0, min(lag, n - 2)))
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 1e-300) / n)
    t = m / se
    return {"mean": float(m), "t": float(t), "n": n, "se": float(se),
            "p_gt": float(1 - st.norm.cdf(t)), "p_lt": float(st.norm.cdf(t))}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((v if np.isfinite(v) else 1.0, k) for k, v in p.items()))
    m = len(items)
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def deflated_sharpe(sr: float, n: int, n_trials: int, skew: float = 0.0, kurt: float = 3.0, sr_var: float | None = None) -> float:
    """Bailey-Lopez de Prado DSR: P(true SR > expected max of n_trials null SRs). sr per observation (not annualised)."""
    if n < 3 or not np.isfinite(sr):
        return float("nan")
    g = 0.5772156649
    v = sr_var if sr_var is not None else 1.0 / n
    emax = math.sqrt(v) * ((1 - g) * st.norm.ppf(1 - 1 / n_trials) + g * st.norm.ppf(1 - 1 / (n_trials * math.e))) if n_trials > 1 else 0.0
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(st.norm.cdf((sr - emax) * math.sqrt(n - 1) / den))


def log_trial(study: str, name: str, metrics: dict) -> None:
    TRIALS.parent.mkdir(parents=True, exist_ok=True)
    with TRIALS.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": pd.Timestamp.utcnow().isoformat(), "study": study, "trial": name, **metrics}, default=float) + "\n")


def verdict(p_reg_holm: float, p_opp_raw: float, ins_ok: bool | None) -> str:
    if np.isfinite(p_reg_holm) and p_reg_holm < 0.05 and (ins_ok is None or ins_ok):
        return "supports"
    if np.isfinite(p_opp_raw) and p_opp_raw < 0.05:
        return "contradicts"
    return "inconclusive"


def save_out(name: str, df: pd.DataFrame | dict) -> Path:
    OUTD.mkdir(parents=True, exist_ok=True)
    if isinstance(df, dict):
        p = OUTD / f"{name}.json"
        p.write_text(json.dumps(df, indent=1, default=float), encoding="utf-8")
    else:
        p = OUTD / f"{name}.csv"
        df.to_csv(p, index=False, lineterminator="\n")
    return p
