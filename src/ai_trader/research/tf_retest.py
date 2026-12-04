"""TF: retest of the Sep-Oct 2026 trend-following folder (C:/Users/Asus/Documents/BACKTEST_TREND_FOLLOWING).

Registered before any rerun: research/hypotheses_pending/TF.yaml (H-TF-1..15), diary "TF retest design frozen" (2026-12-04).
Research only: no orders, no keys, no network. The folder is read-only: its code and data were copied to
data/research/tf/src_copy and are imported from there (bytecode writes off; `requests` stubbed).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tf_retest reproduce   # folder code on folder data
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tf_retest clean       # lake -> folder-format CSVs
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tf_retest run         # clean books, trades, grid
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tf_retest analyse [--record]

Outputs in data/research/tf/out (json + parquet of daily books).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TF = ROOT / "data" / "research" / "tf"
COPY = TF / "src_copy"
SHIM = TF / "shim"
CLEAN = TF / "clean"
OUT = TF / "out"
AS_OF = datetime(2026, 12, 4, tzinfo=UTC)
END_MS = int(AS_OF.timestamp() * 1000)
CUT = date(2026, 7, 1)
POST = date(2026, 9, 28)
SEED = 20261204
NB = 4000
BLOCK = 10.0
CORE = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
TFS = {"1h": 1, "4h": 4, "1d": 24}
H_MS = 3_600_000
RISK = 0.005
TAKER, SLIP, STOP_SLIP, MAKER, THROUGH = 5.5e-4, 2e-4, 10e-4, 2e-4, 1e-4
FAMILIES = {"tf_geo": ["H-TF-1", "H-TF-2", "H-TF-3", "H-TF-4"], "tf_champ": ["H-TF-5", "H-TF-6", "H-TF-7", "H-TF-8"],
            "tf_book": ["H-TF-9", "H-TF-10"], "tf_audit": ["H-TF-11", "H-TF-13", "H-TF-14"], "tf_pbo": ["H-TF-12"], "tf_opt": ["H-TF-15"]}


def folder(data_dir: Path | None = None):
    """Import the copied folder packages (never the folder itself)."""
    sys.dont_write_bytecode = True
    for p in (str(SHIM), str(COPY)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import gtf.data as gd  # noqa: PLC0415

    if data_dir is not None:
        gd.DATA_DIR = str(data_dir)
    return gd


# ====================================================================== statistics
def boot_idx(n: int, block: float, rng: np.random.Generator, nb: int = NB) -> np.ndarray:
    p = 1.0 / max(block, 1.0)
    start = rng.integers(0, n, size=(nb, n))
    new = rng.random((nb, n)) < p
    new[:, 0] = True
    pos = np.arange(n)[None, :]
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(start, last, axis=1) + (pos - last)) % n


def mean_test(x: np.ndarray, block: float = BLOCK, seed: int = SEED) -> dict:
    """Mean with a stationary-bootstrap one-sided p (H0 mean <= 0) and a 90% two-sided CI (= one-sided 95% bounds)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return {"n": n, "mean": float(np.mean(x)) if n else float("nan"), "p_gt0": float("nan"), "lo95": float("nan"), "hi95": float("nan")}
    rng = np.random.default_rng(seed)
    m = float(x.mean())
    mb = x[boot_idx(n, block, rng)].mean(axis=1)
    d = mb - m
    return {"n": n, "mean": m, "p_gt0": float((np.sum(d >= m) + 1) / (len(d) + 1)), "p_lt0": float((np.sum(d <= m) + 1) / (len(d) + 1)),
            "lo95": float(m - np.quantile(d, 0.95)), "hi95": float(m - np.quantile(d, 0.05)), "nw_t": nw_t(x)}


def nw_t(x: np.ndarray, lag: int = 10) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lag + 5:
        return float("nan")
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else float("nan")


def nw_ols(y: np.ndarray, X: np.ndarray, lag: int = 10) -> dict:
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu / n
    for j in range(1, lag + 1):
        G = Xu[j:].T @ Xu[:-j] / n
        S += (1 - j / (lag + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    se = np.sqrt(np.diag(V))
    return {"b": b.tolist(), "t": (b / se).tolist(), "n": int(n)}


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def seg_masks(idx: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    d = np.array([t.date() for t in idx])
    return {"llm_in_sample": d < CUT, "clean_holdout": d >= CUT, "post_selection": d >= POST, "pooled": np.ones(len(d), bool)}


def book_stats(s: pd.Series) -> dict:
    out = {}
    for seg, m in seg_masks(s.index).items():
        x = s.to_numpy()[m]
        r = mean_test(x)
        eq = np.cumsum(np.nan_to_num(x))
        r.update({"sharpe": sharpe(x), "ann_mean": float(np.nanmean(x) * 365) if len(x) else float("nan"),
                  "maxdd": float((eq - np.maximum.accumulate(eq)).min()) if len(x) else float("nan"),
                  "start": str(s.index[m][0].date()) if m.any() else None, "end": str(s.index[m][-1].date()) if m.any() else None})
        out[seg] = r
    return out


def day_of(ms: np.ndarray) -> np.ndarray:
    """UTC day in which an instant ending a bar falls (close time minus 1 ms)."""
    return (np.asarray(ms, np.int64) - 1) // 86_400_000


def to_daily(ms_close: np.ndarray, pnl: np.ndarray) -> pd.Series:
    d = day_of(ms_close)
    s = pd.Series(np.asarray(pnl, float)).groupby(d).sum()
    s.index = pd.to_datetime(s.index.to_numpy() * 86_400_000, unit="ms", utc=True)
    return s


# ====================================================================== data
def _ms(s) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def lake_1h(sym: str, lake=None):
    import polars as pl

    from ai_trader.core.config import load
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    b = lake.bars(sym, "1h", AS_OF).select("event_ts", "open", "high", "low", "close", "volume", "turnover")
    b = b.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                 & (pl.col("low") <= pl.min_horizontal("open", "close"))).unique("event_ts", keep="last").sort("event_ts")
    if b.height:
        rs = load().settings["research"]
        first = b["event_ts"].min()
        days = rs["burn_in_days_new"] if first.year >= rs["burn_in_new_listing_year"] else rs["burn_in_days"]
        b = b.filter(pl.col("event_ts") >= first + timedelta(days=days))
    b = b.filter(_ms_expr() + H_MS <= END_MS)
    return b


def _ms_expr():
    import polars as pl

    return pl.col("event_ts").dt.epoch("ms")


def agg(b, k: int):
    """k-hour bars from complete groups of 1h bars aligned to UTC multiples (stress._agg_frame rule)."""
    import polars as pl

    if k == 1:
        return b
    every = f"{k}h" if k < 24 else "1d"
    return (b.with_columns(pl.col("event_ts").dt.truncate(every).alias("_g")).group_by("_g")
            .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.col("volume").sum(),
                 pl.col("turnover").sum(), pl.len().alias("_n")).filter(pl.col("_n") == k).sort("_g").rename({"_g": "event_ts"}).drop("_n"))


def write_csv(b, path: Path) -> None:
    import polars as pl

    df = b.with_columns(_ms_expr().alias("start_ms")).with_columns(
        pl.col("event_ts").dt.strftime("%Y-%m-%d %H:%M:%S+00:00").alias("datetime")).select(
        "start_ms", "datetime", "open", "high", "low", "close", "volume", "turnover")
    df.write_csv(path)


def quality(b, k: int) -> dict:
    ms = _ms(b["event_ts"])
    d = np.diff(ms)
    step = k * H_MS
    return {"bars": int(len(ms)), "start": str(b["event_ts"].min()), "end": str(b["event_ts"].max()), "dups": int(np.sum(d == 0)),
            "gaps": int(np.sum(d > step)), "missing_bars": int(np.sum(np.maximum(d // step - 1, 0)))}


def cmd_clean(xs: bool = True) -> dict:
    import polars as pl

    from ai_trader.storage.lake import Lake

    lake = Lake()
    (CLEAN / "data" / "altdata").mkdir(parents=True, exist_ok=True)
    rep: dict = {"core": {}, "xs": {}}
    syms = list(CORE)
    if xs:
        import glob

        fs = glob.glob(str(ROOT / "data/lake/bars/venue=bybit/price_type=last/freq=4h/**/*.parquet"), recursive=True)
        allsym = pl.scan_parquet(fs).select("symbol").unique().collect()["symbol"].to_list()
        syms += sorted(s for s in allsym if s not in CORE and s.endswith("USDT") and s != "SPYUSDT")
    for sym in syms:
        b = lake_1h(sym, lake)
        if b.height < 24 * 60:
            rep["xs"][sym] = {"skipped": b.height}
            continue
        q = {}
        for tf, k in TFS.items():
            if sym not in CORE and tf != "4h":
                continue
            a = agg(b, k)
            write_csv(a, CLEAN / "data" / f"{sym}_{tf}.csv")
            q[tf] = quality(a, k)
        q["1h_raw"] = quality(b, 1)
        f = lake.read_asof("funding", AS_OF, symbols=[sym], filters={"venue": "bybit"})
        if f.height:
            f = f.select("event_ts", "rate").unique("event_ts", keep="last").sort("event_ts").filter(_ms_expr() < END_MS)
            f.with_columns(_ms_expr().alias("start_ms"), pl.col("event_ts").dt.strftime("%Y-%m-%d %H:%M:%S+00:00").alias("datetime"),
                           pl.col("rate").alias("fundingRate")).select("start_ms", "datetime", "fundingRate").write_csv(
                CLEAN / "data" / "altdata" / f"{sym}_funding.csv")
            q["funding"] = {"n": f.height, "start": str(f["event_ts"].min()), "end": str(f["event_ts"].max())}
        (rep["core"] if sym in CORE else rep["xs"])[sym] = q
    a = lake.read_asof("alt_series", AS_OF, filters={"source": "alternative_me"})
    a = a.filter(pl.col("series_id") == "fear_greed").select("event_ts", "value").unique("event_ts", keep="last").sort("event_ts")
    a = a.filter(_ms_expr() < END_MS)
    a.with_columns(_ms_expr().alias("start_ms"), pl.col("event_ts").dt.strftime("%Y-%m-%d %H:%M:%S+00:00").alias("datetime")).select(
        "start_ms", "datetime", "value").write_csv(CLEAN / "data" / "altdata" / "fng.csv")
    rep["fng"] = {"n": a.height, "start": str(a["event_ts"].min()), "end": str(a["event_ts"].max())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clean_quality.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rep["core"][k] for k in CORE}, indent=1, default=str))
    print("xs symbols:", len(rep["xs"]))
    return rep


# ====================================================================== reproduction (folder code, folder data)
def cmd_reproduce() -> dict:
    folder(COPY / "data")
    os.chdir(COPY)
    import build_portfolio as BP
    import run_multitf as RM
    import xsmom as X
    from gtf import config as C
    from gtf_fast import research as R
    from gtf_fast.config import StrategyConfig

    out: dict = {"multitf": {}, "claimed_multitf": {}}
    claimed = pd.read_csv(COPY / "results" / "summary_multitf.csv")
    for tf in ("15m", "1h", "4h", "1d"):
        _, mpb, _ = C.TIMEFRAMES[tf]
        _, port = RM.run_timeframe(tf, mpb, verbose=False)
        out["multitf"][tf] = {k: float(v["sharpe"]) for k, v in port.items()}
        c = claimed[(claimed.tf == tf) & (claimed.scope == "PORT")]
        out["claimed_multitf"][tf] = dict(zip(c.model, c.sharpe.astype(float), strict=True))
    champ = json.loads((COPY / "results" / "champion_robust.json").read_text())
    ev = R.evaluate_config(champ["config"], objective="robust")
    out["champion_robust"] = {"reproduced": ev["aggregate"], "claimed": champ["aggregate"]}
    oos = json.loads((COPY / "results" / "champion.json").read_text())
    ev2 = R.evaluate_config(oos["config"], objective="oos")
    out["champion_oos"] = {"reproduced": ev2["aggregate"], "claimed": oos.get("aggregate")}
    cfg = StrategyConfig.from_dict(champ["config"])
    cols = {f"{s}:{tf}": BP.cell_daily_returns(cfg, s, tf) for tf in ("1h", "4h", "1d") for s in CORE}
    fr = pd.DataFrame(cols).fillna(0.0).sort_index()
    port = fr.mean(axis=1)
    port.index = pd.DatetimeIndex(port.index).tz_localize(None) if pd.DatetimeIndex(port.index).tz is not None else port.index
    w = port[port.index >= pd.Timestamp("2024-09-26")]
    out["trend_sleeve"] = {"daily_sharpe_full": sharpe(port.to_numpy()), "start": str(port.index[0].date()), "end": str(port.index[-1].date()),
                           "daily_sharpe_from_2024_09_26": sharpe(w.to_numpy()), "claimed_deployable_mc_trend": 1.1148779835617413,
                           "cells_daily_sharpe": {k: sharpe(v.to_numpy()) for k, v in fr.items()}}
    syms = json.loads((COPY / "data" / "universe.json").read_text())
    for label, cost in (("xs_7p5", 7.5), ("xs_frictionless", 0.0)):
        xc = X.XSConfig(tf="4h", lookback=60, top_frac=0.3, rebalance=6, cost_bps=cost)
        close, struct, er = X.load_panel(syms, xc)
        res = X.backtest(close, X.score_panel(close, struct, er, xc), xc)
        daily = (1 + res["net"]).resample("1D").prod() - 1
        dn = daily.copy()
        dn.index = dn.index.tz_localize(None) if dn.index.tz is not None else dn.index
        out[label] = {"daily_sharpe_full": sharpe(daily.to_numpy()), "daily_sharpe_from_2024_09_26": sharpe(dn[dn.index >= pd.Timestamp("2024-09-26")].to_numpy()),
                      "start": str(daily.index[0].date()), "end": str(daily.index[-1].date())}
    out["xs_claimed"] = {"xs_broad_7p5": 1.1176136979219173, "frictionless_net": 1.1026835836687874}
    # Rust kernel vs the pure-Python reference on one cell (the folder's bit-identity claim)
    import gtf.execution as GE
    from gtf_fast.execution import ExecutionSimulator
    from gtf_fast.strategy import build_orders
    from gtf_fast.structure import build_structure

    df = folder().load_csv("BTCUSDT", "4h")
    rg = cfg.regime
    ctx = build_structure(df, structure_K=cfg.structure_K, atr_period=cfg.atr_period, vol_fast=rg.vol_fast, vol_slow=rg.vol_slow,
                          range_vol_ratio=rg.range_vol_ratio, use_vol_filter=rg.use_vol_filter, er_window=rg.er_window,
                          squeeze_window=rg.squeeze_window, ac_window=rg.ac_window, hysteresis=rg.hysteresis)
    R._attach_altdata(ctx, "BTCUSDT", df, cfg.altdata)
    od = build_orders(ctx, cfg)
    rs = ExecutionSimulator().simulate(ctx, od, risk_frac=cfg.risk_frac, cost_bps=cfg.cost_bps, slippage_bps=cfg.slippage_bps)
    py = GE.simulate(ctx.as_dict(), {"entry": od.entry, "stop0": od.stop0, "target": od.target, "trail_mode": od.trail_mode,
                                     "chand_mult": od.chand_mult, "trail_code": od.trail_code}, risk_frac=cfg.risk_frac, cost_bps=cfg.cost_bps,
                     slippage_bps=cfg.slippage_bps)
    out["rust_vs_python_btc_4h"] = {"max_abs_equity_diff": float(np.max(np.abs(np.asarray(rs.equity) - py["equity"]))),
                                    "trades_rust": rs.n_trades, "trades_python": len(py["trades"])}
    mine = sim_event(ctx, od, bar_ms=4 * H_MS, start_ms=df.start_ms.to_numpy(np.int64), fund=(np.zeros(0, np.int64), np.zeros(0)), px=None,
                     mode="folder", compound=True)
    out["tf_sim_vs_rust_btc_4h"] = {"max_abs_equity_diff": float(np.max(np.abs(np.asarray(rs.equity) - mine["equity"]))),
                                    "trades_tf": len(mine["trades"]), "trades_rust": rs.n_trades}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reproduce.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "trend_sleeve"}, indent=1, default=float)[:6000])
    print("trend sleeve", out["trend_sleeve"]["daily_sharpe_full"], out["trend_sleeve"]["daily_sharpe_from_2024_09_26"])
    return out


# ====================================================================== clean engines
class Px:
    """1h close lookup (for funding notionals and daily marks)."""

    def __init__(self, sym: str):
        d = pd.read_csv(CLEAN / "data" / f"{sym}_1h.csv")
        self.close_ms = d.start_ms.to_numpy(np.int64) + H_MS
        self.close = d.close.to_numpy(float)
        self.open_ms = d.start_ms.to_numpy(np.int64)
        self.o, self.h, self.l = d.open.to_numpy(float), d.high.to_numpy(float), d.low.to_numpy(float)

    def at(self, ms: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.close_ms, np.asarray(ms, np.int64), side="right") - 1
        return np.where(i >= 0, self.close[np.clip(i, 0, len(self.close) - 1)], np.nan)


def funding_series(sym: str) -> tuple[np.ndarray, np.ndarray]:
    p = CLEAN / "data" / "altdata" / f"{sym}_funding.csv"
    if not p.is_file():
        return np.zeros(0, np.int64), np.zeros(0)
    f = pd.read_csv(p)
    return f.start_ms.to_numpy(np.int64), f.fundingRate.to_numpy(float)


def sim_event(ctx, od, *, bar_ms: int, start_ms: np.ndarray, fund: tuple[np.ndarray, np.ndarray], px: Px, mode: str = "clean",
              compound: bool = False, risk: float = RISK) -> dict:
    """gtf.execution.simulate logic (next-open entry, stop-first, gap fills, chandelier / structure trails) with the clean
    cost model (mode='clean') or the folder's (mode='folder': 7.5 bp per side, entry slip 2 bp, stops at the stop, touch
    targets, no funding). Fixed risk on capital 1 unless compound."""
    O, H, L, C = ctx.open, ctx.high, ctx.low, ctx.close
    A, H0, L0 = ctx.atr, ctx.H0, ctx.L0
    n = ctx.n
    entry, stop0, target, tcode = od.entry, od.stop0, od.target, od.trail_code
    kind = getattr(od, "entry_kind", np.zeros(n, int))
    codes = {0: "none", 1: "structure", 2: "chandelier"}
    default = od.trail_mode
    chand = od.chand_mult
    clean = mode == "clean"
    c_in = (TAKER + SLIP) if clean else 7.5e-4
    eslip = SLIP if clean else 2e-4
    fts, frt = fund
    eq = np.empty(n)
    cash = 1.0
    pos, qty, epx, stop, tgt, sinit, ebar, ekind, fpaid, ecost = 0, 0.0, np.nan, np.nan, np.nan, np.nan, -1, 0, 0.0, 0.0
    mfe_h, mfe_l = -np.inf, np.inf
    cur = default
    trades = []

    def fee_fill(px_: float, why: str, d: int) -> tuple[float, float]:
        if not clean:
            return px_, 7.5e-4
        if why.startswith("stop"):
            return px_ * (1 - d * (SLIP + STOP_SLIP)), TAKER
        return px_, MAKER  # targets (resting limits)

    def close(px_: float, t: int, why: str) -> None:
        nonlocal cash, pos, qty, epx, stop, tgt, mfe_h, mfe_l
        x, fee = fee_fill(px_, why, pos)
        g = qty * (x - epx) * pos
        c = qty * x * fee
        cash += g - c
        trades.append({"entry_bar": ebar, "exit_bar": t, "dir": pos, "entry": epx, "exit": x, "why": why, "kind": int(ekind),
                       "pnl": g - c - ecost - fpaid, "funding": fpaid, "risk": risk_amt, "entry_ms": int(start_ms[ebar]),
                       "exit_ms": int(start_ms[t] + bar_ms)})
        pos, qty, epx, stop, tgt = 0, 0.0, np.nan, np.nan, np.nan
        mfe_h, mfe_l = -np.inf, np.inf

    risk_amt = risk

    def charge(a: int, b: int) -> None:
        """Funding settled in (a, b] on the open position (clean mode only)."""
        nonlocal cash, fpaid
        if not clean or pos == 0 or not len(fts):
            return
        i, j = np.searchsorted(fts, a, side="right"), np.searchsorted(fts, b, side="right")
        if j > i:
            f = float(np.nansum(pos * qty * px.at(fts[i:j]) * frt[i:j]))
            cash -= f
            fpaid += f

    for t in range(1, n):
        o, h, lo, c = O[t], H[t], L[t], C[t]
        t0, t1 = int(start_ms[t]), int(start_ms[t] + bar_ms)
        if pos != 0:
            xp = None
            if pos == 1:
                if o <= stop:
                    xp, why = o, "stop_gap"
                elif np.isfinite(tgt) and o >= tgt:
                    xp, why = o, "target_gap"
                else:
                    if lo <= stop:
                        xp, why = stop, "stop"
                    elif np.isfinite(tgt) and (h >= tgt * (1 + THROUGH) if clean else h >= tgt):
                        xp, why = tgt, "target"
            else:
                if o >= stop:
                    xp, why = o, "stop_gap"
                elif np.isfinite(tgt) and o <= tgt:
                    xp, why = o, "target_gap"
                else:
                    if h >= stop:
                        xp, why = stop, "stop"
                    elif np.isfinite(tgt) and (lo <= tgt * (1 - THROUGH) if clean else lo <= tgt):
                        xp, why = tgt, "target"
            charge(t0, t1 if xp is None else t0 + bar_ms // 2)
            if xp is not None:
                close(xp, t, why)
            else:
                mfe_h, mfe_l = max(mfe_h, h), min(mfe_l, lo)
                if cur == "structure":
                    if pos == 1 and np.isfinite(L0[t]):
                        stop = max(stop, L0[t])
                    elif pos == -1 and np.isfinite(H0[t]):
                        stop = min(stop, H0[t])
                elif cur == "chandelier" and np.isfinite(A[t]):
                    stop = max(stop, mfe_h - chand * A[t]) if pos == 1 else min(stop, mfe_l + chand * A[t])
        if pos == 0 and entry[t - 1] != 0:
            d = int(entry[t - 1])
            s0, tg = stop0[t - 1], target[t - 1]
            if np.isfinite(s0) and s0 != o:
                fill = o * (1 + eslip) if d == 1 else o * (1 - eslip)
                rd = abs(fill - s0)
                if rd > 0:
                    base = cash if compound else 1.0
                    risk_amt = risk * base
                    qty = risk_amt / rd
                    epx, stop, sinit, tgt, pos, ebar, ekind, fpaid = fill, s0, s0, tg, d, t, kind[t - 1], 0.0
                    cur = codes.get(int(tcode[t - 1]), default)
                    mfe_h, mfe_l = h, lo
                    ecost = qty * epx * c_in
                    cash -= ecost
                    sx = None
                    if pos == 1:
                        if lo <= stop:
                            sx = (stop, "stop_samebar")
                        elif np.isfinite(tgt) and (h >= tgt * (1 + THROUGH) if clean else h >= tgt):
                            sx = (tgt, "target_samebar")
                    else:
                        if h >= stop:
                            sx = (stop, "stop_samebar")
                        elif np.isfinite(tgt) and (lo <= tgt * (1 - THROUGH) if clean else lo <= tgt):
                            sx = (tgt, "target_samebar")
                    if sx is not None:
                        charge(t0, t0 + bar_ms // 2)
                        close(sx[0], t, sx[1])
                    else:
                        charge(t0, t1)
        eq[t] = cash + (qty * (c - epx) * pos if pos != 0 else 0.0)
    eq[0] = 1.0
    return {"equity": eq, "trades": trades}


def champion_cfg():
    return json.loads((COPY / "results" / "champion_robust.json").read_text())["config"]


def run_champion_cells(cfg_dict: dict, *, mode: str = "clean", data_dir: Path | None = None, compound: bool = False,
                       symbols=CORE, tfs=("1h", "4h", "1d")) -> dict:
    """Run a gtf_fast config on every cell; returns per-cell equity (indexed by bar close ms), trades."""
    gd = folder(data_dir or CLEAN / "data")
    from altdata.features import AltDataProvider
    from gtf_fast import research as R
    from gtf_fast.config import StrategyConfig
    from gtf_fast.strategy import build_orders
    from gtf_fast.structure import build_structure

    R._ALT_PROVIDER = AltDataProvider(alt_dir=str((data_dir or CLEAN / "data") / "altdata"))
    cfg = StrategyConfig.from_dict(cfg_dict)
    out = {}
    for tf in tfs:
        k = TFS[tf]
        for sym in symbols:
            df = gd.load_csv(sym, tf)
            rg = cfg.regime
            ctx = build_structure(df, structure_K=cfg.structure_K, atr_period=cfg.atr_period, vol_fast=rg.vol_fast, vol_slow=rg.vol_slow,
                                  range_vol_ratio=rg.range_vol_ratio, use_vol_filter=rg.use_vol_filter, er_window=rg.er_window,
                                  squeeze_window=rg.squeeze_window, ac_window=rg.ac_window, hysteresis=rg.hysteresis)
            if rg.mtf_confirm:
                ctx.mtf_trend = R._mtf_trend(sym, tf, df, cfg)
            ad = cfg.altdata
            if ad.use_funding or ad.use_oi or ad.use_fng:
                R._attach_altdata(ctx, sym, df, ad)
            od = build_orders(ctx, cfg)
            sm = df.start_ms.to_numpy(np.int64)
            px = Px(sym) if mode == "clean" else None
            fund = funding_series(sym) if mode == "clean" else (np.zeros(0, np.int64), np.zeros(0))
            r = sim_event(ctx, od, bar_ms=k * H_MS, start_ms=sm, fund=fund, px=px, mode=mode, compound=compound)
            r["close_ms"] = sm + k * H_MS
            r["regime"] = ctx.regime
            out[f"{sym}:{tf}"] = r
    return out


def cells_daily(cells: dict, compound: bool = False) -> pd.DataFrame:
    cols = {}
    for k, r in cells.items():
        eq = pd.Series(r["equity"], index=r["close_ms"])
        d = pd.Series(eq.groupby(day_of(r["close_ms"])).last())
        d.index = pd.to_datetime(d.index.to_numpy() * 86_400_000, unit="ms", utc=True)
        cols[k] = (np.log(d / d.shift(1)) if compound else np.log1p(d.diff()))  # fixed risk on capital 1: P&L / 1
    return pd.DataFrame(cols).iloc[1:]


def champion_book(cells: dict) -> pd.Series:
    return cells_daily(cells).fillna(0.0).mean(axis=1)


def trade_table(cells: dict) -> pd.DataFrame:
    rows = []
    for k, r in cells.items():
        for tr in r["trades"]:
            rows.append({"cell": k, **tr, "side": tr["dir"], "R": tr["pnl"] / tr["risk"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- faithful engine
def faithful_books(delay: int = 0) -> dict:
    """Per (model, tf): EW (BTC/ETH/SOL) daily P&L in sigma units, net of 7.5 bp/unit notional and funding."""
    gd = folder(CLEAN / "data")
    from gtf import config as C
    from gtf import models

    books: dict = {}
    for tf, k in TFS.items():
        tsl = C.lookback_bars(C.TSMOM_DAYS, 60 * k)
        trl = C.lookback_bars(C.TRB_DAYS, 60 * k)
        per = {}
        for sym in CORE:
            df = gd.load_csv(sym, tf)
            lvl = df.close.to_numpy(float)
            ret = np.concatenate([[np.nan], np.diff(lvl)])
            ens = models.build_signals(lvl, ret)
            sig = {"STRUCT": ens["STRUCT"], "PIVOT_BO": ens["PIVOT_BO"], "FLAG_BO": ens["FLAG_BO"], "LONG": models.bench_long(len(lvl)),
                   "TSMOM": models.bench_tsmom(lvl, lookback=tsl), "TRB": models.bench_trb(lvl, lookback=trl)}
            sm = df.start_ms.to_numpy(np.int64)
            cms = sm + k * H_MS
            fts, frt = funding_series(sym)
            px = Px(sym)
            # funding per bar per unit of u: sum over settlements in (open, close] of P_s * rate_s
            fpu = np.zeros(len(lvl))
            if len(fts):
                j = np.searchsorted(sm, fts, side="left") - 1  # bar whose (open, close] contains s: open < s <= close
                ok = (j >= 0) & (j < len(lvl)) & (fts > sm[np.clip(j, 0, len(sm) - 1)])
                np.add.at(fpu, j[ok], px.at(fts[ok]) * frt[ok])
            for name, s in sig.items():
                if delay:
                    s = np.concatenate([np.zeros(delay), s[:-delay]])
                u, net = pnl_faithful(s, ret, ens["_sigma"], lvl, fpu)
                per.setdefault(name, {})[sym] = to_daily(cms, net)
        for name, d in per.items():
            books[(name, tf)] = pd.DataFrame(d).fillna(0.0).mean(axis=1)
    return books


def pnl_faithful(sbar, r, sig, P, fpu, fee: float = 7.5e-4, band: float = 0.25):
    n = len(sbar)
    u = np.zeros(n)
    net = np.zeros(n)
    up = 0.0
    for t in range(n):
        rt = r[t] if np.isfinite(r[t]) else 0.0
        g = up * rt - up * fpu[t]
        us = sbar[t] / sig[t] if (np.isfinite(sig[t]) and sig[t] > 0 and np.isfinite(sbar[t])) else up
        if np.sign(sbar[t]) != np.sign(up) or up == 0.0 or abs(us - up) * (sig[t] if np.isfinite(sig[t]) else 0.0) > band:
            ut = us
        else:
            ut = up
        net[t] = g - fee * (P[t] if np.isfinite(P[t]) else 0.0) * abs(ut - up)
        u[t] = ut
        up = ut
    return u, net


# ---------------------------------------------------------------------- desk comparators (spec A / spec B)
def desk_books(entry_kind: str = "taker") -> dict:
    from ai_trader.agent.trend_sleeves import compute_signals, stop_sigma_4h, walk
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lake = Lake()
    res: dict = {"zoo_ew": {}, "tsmom_30d": {}}
    trades: dict = {"zoo_ew": [], "tsmom_30d": []}
    for sym in CORE:
        f4 = market_frame(sym, "4h", AS_OF, lake=lake, funding=False, oi=False, burn_in=True)
        f4 = f4.filter(f4["close_ts"].dt.epoch("ms") <= END_MS)
        sig = compute_signals(f4)
        sg = stop_sigma_4h(f4)
        cms = f4["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        cl = f4["close"].to_numpy().astype(float)
        px = Px(sym)
        path = {"ts": px.open_ms, "o": px.o, "h": px.h, "l": px.l}
        fund = funding_series(sym)
        for name in res:
            w = walk(cms, cl, sig[name], sg, path)
            tl = list(w["trades"])
            if w["open"] is not None:
                o = w["open"]
                tl.append({**o, "exit_ms": int(px.close_ms[-1]), "exit": float(px.close[-1]), "why": "end"})
            daily, tt = trades_daily(tl, px, fund, entry_kind)
            res[name][sym] = daily
            for x in tt:
                x["symbol"] = sym
            trades[name] += tt
    return {k: pd.DataFrame(v).fillna(0.0).mean(axis=1) for k, v in res.items()}, {k: pd.DataFrame(v) for k, v in trades.items()}


def trades_daily(tl: list[dict], px: Px, fund, entry_kind: str = "taker") -> tuple[pd.Series, list[dict]]:
    """Fixed-risk (0.5% of capital 1) daily P&L of a trade list marked on 1h closes, clean costs, funding."""
    fts, frt = fund
    ms_all, pnl_all, out = [], [], []
    c_in = (TAKER + SLIP) if entry_kind == "taker" else (MAKER + 1.3e-4)
    for tr in tl:
        d, e, x, st = int(tr["side"]), float(tr["entry"]), float(tr["exit"]), float(tr["stop"])
        em, xm = int(tr["entry_ms"]), int(tr["exit_ms"])
        if not (np.isfinite(e) and np.isfinite(x)) or abs(e - st) <= 0:
            continue
        q = RISK / abs(e - st)
        c_out = TAKER + SLIP + (STOP_SLIP if tr["why"] == "stop" else 0.0)
        xf = x * (1 - d * (SLIP + STOP_SLIP)) if tr["why"] == "stop" else x
        c_out_fee = TAKER if tr["why"] == "stop" else c_out
        i0 = np.searchsorted(px.close_ms, em, side="right")
        i1 = np.searchsorted(px.close_ms, xm, side="left")
        marks_ms = px.close_ms[i0:i1]
        marks = px.close[i0:i1]
        seq = np.r_[e, marks, xf]
        ms = np.r_[marks_ms, xm]
        pnl = q * d * np.diff(seq)
        pnl[0] -= q * e * c_in
        pnl[-1] -= q * xf * c_out_fee
        fp = 0.0
        if len(fts):
            a, b = np.searchsorted(fts, em, side="right"), np.searchsorted(fts, xm, side="right")
            if b > a:
                f = d * q * px.at(fts[a:b]) * frt[a:b]
                f = np.nan_to_num(f)
                fp = float(f.sum())
                ms = np.r_[ms, fts[a:b]]
                pnl = np.r_[pnl, -f]
        ms_all.append(ms)
        pnl_all.append(pnl)
        tot = q * d * (xf - e) - q * e * c_in - q * xf * c_out_fee - fp
        out.append({"side": d, "entry_ms": em, "exit_ms": xm, "why": tr["why"], "R": tot / RISK, "funding_R": fp / RISK})
    if not ms_all:
        return pd.Series(dtype=float), out
    return to_daily(np.concatenate(ms_all), np.concatenate(pnl_all)), out


# ---------------------------------------------------------------------- XS-MOM (point-in-time universe)
def xs_book(top_n: int = 50, cost_bps: float = 7.5, funding: bool = True) -> pd.Series:
    folder(CLEAN / "data")
    import glob

    import xsmom as X

    syms = sorted(Path(p).name[:-7] for p in glob.glob(str(CLEAN / "data" / "*_4h.csv")))
    xc = X.XSConfig(tf="4h", lookback=60, top_frac=0.3, rebalance=6, cost_bps=cost_bps)
    close, struct, er = X.load_panel(syms, xc)
    S = X.score_panel(close, struct, er, xc)
    to = {}
    for s in close.columns:
        d = pd.read_csv(CLEAN / "data" / f"{s}_4h.csv")
        to[s] = pd.Series(d.turnover.to_numpy(float), index=pd.to_datetime(d.datetime))
    TO = pd.DataFrame(to).reindex(close.index)
    hist = close.notna().cumsum()
    liq = TO.rolling(180, min_periods=60).mean()
    rank = liq.where(hist >= xc.min_history).rank(axis=1, ascending=False)
    elig = rank <= top_n
    live = TO.notna()  # a real bar this period (no stale forward-filled price)
    ret = close.pct_change().where(live)
    n = len(close)
    W = np.zeros((n, close.shape[1]))
    cur = np.zeros(close.shape[1])
    Sv, Ev, Lv = S.to_numpy(), elig.to_numpy(), live.to_numpy()
    for k in range(n):
        if k % xc.rebalance == 0:
            ok = np.isfinite(Sv[k]) & Ev[k] & Lv[k]
            m = int(ok.sum())
            if m >= 5:
                ns = max(1, int(round(xc.top_frac * m)))
                idx = np.where(ok)[0]
                order = idx[np.argsort(Sv[k][idx])]
                cur = np.zeros_like(cur)
                cur[order[-ns:]] = 0.5 / ns
                cur[order[:ns]] = -0.5 / ns
        W[k] = cur
    Wp = np.vstack([np.zeros(W.shape[1]), W[:-1]])
    gross = np.nansum(Wp * ret.to_numpy(), axis=1)
    cost = np.abs(np.diff(np.vstack([np.zeros(W.shape[1]), W]), axis=0)).sum(axis=1) * cost_bps / 1e4
    fcost = np.zeros(n)
    if funding:
        sm = ((close.index - pd.Timestamp(0, tz='UTC')) // pd.Timedelta(milliseconds=1)).to_numpy().astype(np.int64)
        for j, s in enumerate(close.columns):
            fts, frt = funding_series(s)
            if not len(fts):
                continue
            b = np.searchsorted(sm, fts, side="left") - 1
            ok = (b >= 0) & (b < n) & (fts > sm[np.clip(b, 0, n - 1)])
            np.add.at(fcost, b[ok], Wp[b[ok], j] * frt[ok])
    net = gross - cost - fcost
    cms = ((close.index - pd.Timestamp(0, tz='UTC')) // pd.Timedelta(milliseconds=1)).to_numpy().astype(np.int64) + 4 * H_MS
    return to_daily(cms, np.log1p(net))


# ====================================================================== run everything
def cmd_run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    books: dict[str, pd.Series] = {}
    fb = faithful_books()
    for (m, tf), s in fb.items():
        books[f"geo:{m}:{tf}"] = s
    fb1 = faithful_books(delay=1)
    for (m, tf), s in fb1.items():
        books[f"geo_delay1:{m}:{tf}"] = s
    print("faithful done", round(time.time() - t0))
    champ = champion_cfg()
    cells = run_champion_cells(champ)
    books["champ"] = champion_book(cells)
    for k, v in cells_daily(cells).items():
        books[f"champ_cell:{k}"] = v
    trade_table(cells).assign(regime=lambda d: [cells[c]["regime"][b] for c, b in zip(d.cell, d.entry_bar, strict=True)]).to_parquet(OUT / "champ_trades.parquet")
    noalt = json.loads(json.dumps(champ))
    noalt["altdata"]["use_funding"] = False
    noalt["altdata"]["use_fng"] = False
    noalt["stand_aside_on_block"] = False
    books["champ_noalt"] = champion_book(run_champion_cells(noalt))
    books["champ_foldercost"] = champion_book(run_champion_cells(champ, mode="folder"))
    print("champion done", round(time.time() - t0))
    da, dt = desk_books("taker")
    books["specA"], books["specB"] = da["zoo_ew"], da["tsmom_30d"]
    dt["zoo_ew"].to_parquet(OUT / "specA_trades.parquet")
    dt["tsmom_30d"].to_parquet(OUT / "specB_trades.parquet")
    dp, _ = desk_books("peg")
    books["specA_peg"], books["specB_peg"] = dp["zoo_ew"], dp["tsmom_30d"]
    print("desk done", round(time.time() - t0))
    books["xs"] = xs_book()
    books["xs_nofund"] = xs_book(funding=False)
    print("xs done", round(time.time() - t0))
    # PBO grid (H-TF-12)
    grid = grid_configs(champ)
    for name, cfg in grid.items():
        try:
            books[f"grid:{name}"] = champion_book(run_champion_cells(cfg))
        except Exception as e:  # noqa: BLE001 - a broken variant is reported, not fatal
            print("grid fail", name, e)
    print("grid done", round(time.time() - t0))
    pd.DataFrame(books).sort_index().to_parquet(OUT / "books.parquet")
    print("saved", OUT / "books.parquet", round(time.time() - t0))


def grid_configs(champ: dict) -> dict:
    import copy

    folder(CLEAN / "data")
    def mod(path: str, v):
        c = copy.deepcopy(champ)
        d = c
        ks = path.split(".")
        for k in ks[:-1]:
            d = d[k]
        d[ks[-1]] = v
        return c
    g = {"champion": champ}
    steps = {"structure_K": (1.5, 3.0), "atr_period": (5, 10), "noise.min_break_atr": (0.3, 0.6), "trend.chand_mult": (3.0, 5.0),
             "regime.range_vol_ratio": (0.6, 0.8), "regime.ac_window": (30, 60), "range.max_er": (0.3, 0.5), "range.stop_atr": (0.9, 1.25),
             "bos.target_rr": (2.0, 3.5), "altdata.funding_z_max": (1.5, 2.5), "altdata.fng_greed": (70, 80), "altdata.fng_fear": (10, 20)}
    for k, (a, b) in steps.items():
        g[f"{k}={a}"] = mod(k, a)
        g[f"{k}={b}"] = mod(k, b)
    g["vol=5/30"] = mod("regime.vol_slow", 30)
    g["vol=5/30"]["regime"]["vol_fast"] = 5
    g["vol=10/50"] = mod("regime.vol_slow", 50)
    g["vol=10/50"]["regime"]["vol_fast"] = 10
    g["folder_default"] = {}
    g["champion_oos"] = json.loads((COPY / "results" / "champion.json").read_text())["config"]
    return g


# ====================================================================== analysis and verdicts
def norm(s: pd.Series) -> pd.Series:
    m = seg_masks(s.index)["llm_in_sample"]
    sd = s[m].std(ddof=1)
    return s / sd if sd and sd > 0 else s


def verdict(is_mean: float, ho: dict, p_adj: float) -> str:
    if np.isfinite(ho.get("hi95", np.nan)) and ho["hi95"] < 0:
        return "contradicts"
    if np.isfinite(p_adj) and p_adj < 0.05 and is_mean > 0:
        return "supports"
    return "inconclusive"


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(((p if np.isfinite(p) else 1.0, k) for k, p in ps.items()))
    m = len(items)
    out, run = {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def trade_test(t: pd.DataFrame) -> dict:
    """Mean net R per closed trade, entry-day stationary bootstrap with block max(5, p90 holding days)."""
    if len(t) < 5:
        return {"n": len(t), "mean": float(t.R.mean()) if len(t) else float("nan")}
    t = t.sort_values("entry_ms")
    hold = (t.exit_ms - t.entry_ms) / 86_400_000
    blk = max(5.0, float(np.quantile(hold, 0.9)))
    day = (t.entry_ms // 86_400_000).to_numpy()
    g = t.groupby(day).R.agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    idx = boot_idx(len(g), blk, rng)
    sm, ct = g["sum"].to_numpy()[idx].sum(axis=1), g["count"].to_numpy()[idx].sum(axis=1)
    mb = sm / np.maximum(ct, 1)
    m = float(t.R.mean())
    d = mb - m
    return {"n": int(len(t)), "mean": m, "p_gt0": float((np.sum(d >= m) + 1) / (len(d) + 1)), "lo95": float(m - np.quantile(d, 0.95)),
            "hi95": float(m - np.quantile(d, 0.05)), "block_days": blk, "hit": float((t.R > 0).mean()),
            "long_mean": float(t[t.side > 0].R.mean()) if (t.side > 0).any() else None, "short_mean": float(t[t.side < 0].R.mean()) if (t.side < 0).any() else None}


def seg_trades(t: pd.DataFrame) -> dict:
    d = pd.to_datetime(t.entry_ms, unit="ms", utc=True).dt.date
    return {"llm_in_sample": trade_test(t[d < CUT]), "clean_holdout": trade_test(t[d >= CUT]), "post_selection": trade_test(t[d >= POST])}


def vrp_series() -> pd.DataFrame:
    import polars as pl

    from ai_trader.storage.lake import Lake

    lake = Lake()
    a = lake.read_asof("alt_series", AS_OF, filters={"source": "deribit"})
    a = a.filter(pl.col("series_id") == "dvol_close").select("entity", "event_ts", "value").to_pandas()
    rows = {}
    for coin, sym in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT")):
        dv = a[a.entity.str.upper().str.contains(coin)]
        if dv.empty:
            continue
        dv = dv.assign(d=pd.to_datetime(dv.event_ts, utc=True).dt.floor("1D")).groupby("d").value.last()
        px = Px(sym)
        r = pd.Series(np.diff(np.log(px.close)), index=pd.to_datetime(px.close_ms[1:], unit="ms", utc=True))
        rv_d = (r**2).groupby(r.index.floor("1D")).sum()
        rv_d = rv_d[rv_d.index < pd.Timestamp(AS_OF.date(), tz="UTC")]
        fwd = rv_d[::-1].rolling(30).sum()[::-1].shift(-1) * 365 / 30  # next 30 days, annualised variance
        vrp = (dv / 100) ** 2 - fwd.reindex(dv.index)
        rows[coin] = vrp
    return pd.DataFrame(rows)


def cmd_analyse(record: bool = False) -> dict:
    B = pd.read_parquet(OUT / "books.parquet")
    B.index = pd.to_datetime(B.index, utc=True)
    # common calendar: from the first day all core symbols trade (SOL 1h + burn-in) to the end
    res: dict = {}
    geo = [c for c in B.columns if c.startswith("geo:") and c.split(":")[1] in ("STRUCT", "PIVOT_BO", "FLAG_BO")]
    bench = {b: [f"geo:{b}:{tf}" for tf in TFS] for b in ("LONG", "TSMOM", "TRB")}
    start = max(B[c].first_valid_index() for c in geo + ["specA", "champ"])
    B = B[B.index >= start].fillna(0.0)
    cells = {c: book_stats(B[c]) for c in B.columns if c.startswith("geo:")}
    res["geo_cells"] = {c: {s: {k: v[k] for k in ("sharpe", "mean", "p_gt0", "n")} for s, v in st.items()} for c, st in cells.items()}

    def pooled(cols):
        return pd.concat([norm(B[c]) for c in cols], axis=1).mean(axis=1)

    geo_book = pooled(geo)
    geo_book_d1 = pooled([c.replace("geo:", "geo_delay1:") for c in geo])
    bench_books = {b: pooled(cols) for b, cols in bench.items()}
    H: dict[str, dict] = {}
    H["H-TF-1"] = {"kind": "book", "stats": book_stats(B["geo:STRUCT:1h"])}
    H["H-TF-2"] = {"kind": "book", "stats": book_stats(geo_book)}
    sp = {}
    for seg, m in seg_masks(geo_book.index).items():
        X = np.column_stack([np.ones(m.sum())] + [bench_books[b].to_numpy()[m] for b in ("LONG", "TSMOM", "TRB")])
        r = nw_ols(geo_book.to_numpy()[m], X)
        from scipy.stats import norm as N

        a, t = r["b"][0], r["t"][0]
        sp[seg] = {"alpha": a, "t": t, "p_gt0": float(1 - N.cdf(t)), "betas": r["b"][1:], "beta_t": r["t"][1:], "n": r["n"],
                   "hi95": float(a + 1.645 * abs(a / t)) if t else float("nan"), "mean": a}
    H["H-TF-3"] = {"kind": "ols", "stats": sp}
    H["H-TF-4"] = {"kind": "paired", "stats": book_stats(norm(geo_book) - norm(B["specA"]))}
    H["H-TF-5"] = {"kind": "book", "stats": book_stats(B["champ"])}
    ct = pd.read_parquet(OUT / "champ_trades.parquet")
    if "side" not in ct.columns:
        ct = ct.assign(side=ct["dir"])
    rng_t = ct[ct.kind.isin([2, 3])]
    H["H-TF-6"] = {"kind": "trades", "stats": seg_trades(rng_t)}
    H["H-TF-7"] = {"kind": "paired", "stats": book_stats(B["champ"] - B["champ_noalt"])}
    H["H-TF-8"] = {"kind": "paired", "stats": book_stats(norm(B["champ"]) - norm(B["specA"]))}
    xs = B["xs"][B["xs"].ne(0).cumsum() > 0]
    H["H-TF-9"] = {"kind": "book", "stats": book_stats(xs)}
    dep = deployable(B["champ"], B["xs"])
    H["H-TF-10"] = {"kind": "book", "stats": book_stats(dep)}
    H["H-TF-11"] = {"kind": "paired", "stats": book_stats(B["champ_foldercost"] - B["champ"])}
    H["H-TF-13"] = {"kind": "paired", "stats": book_stats(geo_book - geo_book_d1)}
    f1 = vol_target(B["champ"])
    H["H-TF-14"] = {"kind": "paired", "stats": book_stats(norm(f1) - norm(B["champ"]))}
    # PBO
    from ai_trader.research.trend_spec import deflated_sharpe, pbo_cscv

    gcols = [c for c in B.columns if c.startswith("grid:")]
    G = B[gcols]
    m_is = seg_masks(G.index)["llm_in_sample"]
    pb = pbo_cscv(G[m_is].to_numpy(), 16)
    ho = G[~m_is]
    rank_ho = ho.apply(lambda c: sharpe(c.to_numpy())).rank(ascending=False)
    H["H-TF-12"] = {"kind": "pbo", "stats": {"pbo": pb, "n_variants": len(gcols), "champion_is_rank": int(G[m_is].apply(lambda c: sharpe(c.to_numpy())).rank(ascending=False)["grid:champion"]),
                                             "champion_holdout_rank": int(rank_ho["grid:champion"]),
                                             "grid_sharpe_is": G[m_is].apply(lambda c: sharpe(c.to_numpy())).round(3).to_dict(),
                                             "grid_sharpe_holdout": ho.apply(lambda c: sharpe(c.to_numpy())).round(3).to_dict()}}
    v = vrp_series()
    vr = {}
    if not v.empty:
        pooled_v = v.mean(axis=1, skipna=True).dropna()
        for seg, m in seg_masks(pooled_v.index).items():
            x = pooled_v.to_numpy()[m]
            t = nw_t(x, 30)
            from scipy.stats import norm as N

            vr[seg] = {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else float("nan"), "nw_t": t,
                       "p_gt0": float(1 - N.cdf(t)) if np.isfinite(t) else float("nan"),
                       "hi95": float(np.mean(x) + 1.645 * abs(np.mean(x) / t)) if np.isfinite(t) and t else float("nan"),
                       "per_coin_mean": {c: float(np.nanmean(v[c].to_numpy()[seg_masks(v.index)[seg]])) for c in v.columns}}
    H["H-TF-15"] = {"kind": "nw", "stats": vr}
    # DSR
    is_m = seg_masks(B.index)["llm_in_sample"]
    srs = np.array([B[c][is_m].mean() / B[c][is_m].std(ddof=1) for c in geo + [f"geo:{b}:{tf}" for b in bench for tf in TFS]])
    res["dsr_struct_1h"] = deflated_sharpe(B["geo:STRUCT:1h"][is_m].to_numpy(), 30, float(np.var(srs, ddof=1)))
    gsr = np.array([G[c][is_m].mean() / G[c][is_m].std(ddof=1) for c in gcols])
    res["dsr_champ"] = {n: deflated_sharpe(B["champ"][is_m].to_numpy(), n, float(np.var(gsr, ddof=1))) for n in (100, 1000)}
    # comparators and descriptive books
    res["books"] = {k: book_stats(B[k]) for k in ("specA", "specB", "specA_peg", "specB_peg", "champ_noalt", "champ_foldercost", "xs_nofund")}
    res["books"]["geo_book"] = H["H-TF-2"]["stats"]
    res["books"]["f1_champ"] = book_stats(f1)
    res["paired_extra"] = {"champ_minus_specB": book_stats(norm(B["champ"]) - norm(B["specB"])),
                           "geo_minus_specB": book_stats(norm(geo_book) - norm(B["specB"]))}
    res["trades"] = {"champ_all": seg_trades(ct), "champ_trend_kind": seg_trades(ct[ct.kind == 1]), "champ_bos": seg_trades(ct[ct.kind == 2]),
                     "champ_fade": seg_trades(ct[ct.kind == 3]),
                     "specA": seg_trades(pd.read_parquet(OUT / "specA_trades.parquet").query("why != 'end'")),
                     "specB": seg_trades(pd.read_parquet(OUT / "specB_trades.parquet").query("why != 'end'"))}
    res["champ_by_tf"] = {tf: book_stats(B[[f"champ_cell:{s}:{tf}" for s in CORE]].mean(axis=1)) for tf in TFS}
    res["champ_by_year"] = {str(y): sharpe(g.to_numpy()) for y, g in B["champ"].groupby(B.index.year)}
    res["specA_by_year"] = {str(y): sharpe(g.to_numpy()) for y, g in B["specA"].groupby(B.index.year)}
    res["geo_by_year"] = {str(y): sharpe(g.to_numpy()) for y, g in geo_book.groupby(geo_book.index.year)}
    res["corr_is"] = B.loc[is_m, ["champ", "specA", "specB", "xs"]].assign(geo=geo_book[is_m]).corr().round(3).to_dict()
    # verdicts
    ver = {}
    for fam, ids in FAMILIES.items():
        if fam == "tf_pbo":
            p = H["H-TF-12"]["stats"]["pbo"]
            pv = p.get("pbo", p) if isinstance(p, dict) else p
            ver["H-TF-12"] = {"llm_in_sample": "supports" if pv <= 0.2 else ("contradicts" if pv >= 0.5 else "inconclusive")}
            continue
        ps = {i: H[i]["stats"]["clean_holdout"].get("p_gt0", np.nan) for i in ids if "clean_holdout" in H[i]["stats"]}
        adj = holm(ps)
        for i in ids:
            st = H[i]["stats"]
            if "clean_holdout" not in st:
                ver[i] = {"clean_holdout": "inconclusive", "note": "no data"}
                continue
            is_mean = st["llm_in_sample"].get("mean", np.nan)
            ho = st["clean_holdout"]
            ver[i] = {"clean_holdout": verdict(is_mean, ho, adj.get(i, np.nan)), "p_holm": adj.get(i),
                      "llm_in_sample": ("supports" if (st["llm_in_sample"].get("p_gt0", 1) < 0.05) else
                                        ("contradicts" if st["llm_in_sample"].get("hi95", 1) < 0 else "inconclusive"))}
    res["H"] = H
    res["verdicts"] = ver
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)), encoding="utf-8")
    if record:
        do_record(H, ver, res)
    summary(H, ver, res)
    return res


def deployable(tr: pd.Series, xs: pd.Series) -> pd.Series:
    def sc(s):
        sd = s.rolling(90, min_periods=60).std(ddof=1).shift(1) * math.sqrt(365)
        return s * (0.15 / sd)
    return (0.5 * (sc(tr) + sc(xs))).dropna()


def vol_target(s: pd.Series, hl: float = 20.0) -> pd.Series:
    """F1 of the folder's trend_drawdown study. The book is first put at 15% vol with one constant (llm_in_sample sd), as
    the folder's book ran at TREND_K (~15%), so the 3x cap binds as there; then 15% / EWMA vol known at the day's start."""
    m = seg_masks(s.index)["llm_in_sample"]
    s = s * (0.15 / (s[m].std(ddof=1) * math.sqrt(365)))
    v = (s**2).ewm(halflife=hl, min_periods=30).mean().shift(1)
    k = (0.15 / np.sqrt(v * 365)).clip(upper=3.0)
    return (s * k).dropna()


def do_record(H: dict, ver: dict, res: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = "lake Bybit 1h (4h/1d from complete 1h groups), lake funding + Fear & Greed + Deribit DVOL; folder code copied (data/research/tf/src_copy)"
    for hid, h in H.items():
        st = h["stats"]
        fam = next(f for f, ids in FAMILIES.items() if hid in ids)
        for seg in ("llm_in_sample", "clean_holdout"):
            if hid == "H-TF-12":
                if seg != "llm_in_sample":
                    continue
                m = {"family": fam, **{k: v for k, v in st.items() if k not in ("grid_sharpe_is", "grid_sharpe_holdout")}}
                record(hid, seg, ver[hid]["llm_in_sample"], m, note="single segment (PBO on llm_in_sample); holdout rank descriptive", data=data)
                continue
            if seg not in st:
                continue
            m = {"family": fam, **_clean(st[seg]), "post_selection": _clean(st.get("post_selection", {}))}
            if seg == "clean_holdout":
                m["p_holm"] = ver[hid].get("p_holm")
            if hid == "H-TF-1":
                m["dsr_llm_in_sample_N30"] = _clean(res["dsr_struct_1h"])
            if hid == "H-TF-5":
                m["dsr_llm_in_sample"] = {str(k): _clean(v) for k, v in res["dsr_champ"].items()}
            vv = ver[hid]["clean_holdout"] if seg == "clean_holdout" else ver[hid]["llm_in_sample"]
            record(hid, seg, vv, m, note="segment verdict; overall = clean_holdout row", data=data)


def _clean(d: dict) -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out[k] = _clean(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [float(x) if isinstance(x, (int, float, np.floating)) else x for x in v]
        elif isinstance(v, (float, np.floating)):
            out[k] = None if not np.isfinite(v) else float(v)
        else:
            out[k] = v
    return out


def summary(H: dict, ver: dict, res: dict) -> None:
    for hid in sorted(H, key=lambda s: int(s.split("-")[-1])):
        st = H[hid]["stats"]
        if hid == "H-TF-12":
            print(hid, "PBO", st["pbo"], "ranks IS/HO", st["champion_is_rank"], st["champion_holdout_rank"], ver[hid])
            continue
        line = []
        for seg in ("llm_in_sample", "clean_holdout", "post_selection"):
            x = st.get(seg, {})
            line.append(f"{seg[:4]} sh {x.get('sharpe', float('nan')):+.2f} m {x.get('mean', float('nan')):+.5f} p {x.get('p_gt0', float('nan')):.3f} n {x.get('n')}")
        print(hid, " | ".join(line), ver[hid])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reproduce")
    c = sub.add_parser("clean")
    c.add_argument("--no-xs", action="store_true")
    sub.add_parser("run")
    a = sub.add_parser("analyse")
    a.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.cmd == "reproduce":
        cmd_reproduce()
    elif args.cmd == "clean":
        cmd_clean(xs=not args.no_xs)
    elif args.cmd == "run":
        cmd_run()
    else:
        cmd_analyse(record=args.record)


if __name__ == "__main__":
    main()
