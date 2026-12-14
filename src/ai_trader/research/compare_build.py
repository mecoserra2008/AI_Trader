"""CMP: equity curves and factor risk/return of the best strategies tested so far (research only, agent CMP, 2026-12-14).

No orders, no venue calls, nothing in data/live, no live loop touched, no keys, no SPY-type symbol. The LLM decision layer
is not part of any series here (it is never backtested).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.compare_build specs    # spec A / B daily MTM (heavy, cached)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.compare_build voltf    # VOLTF 4h EW grid by exit day (heavy)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.compare_build build    # assemble -> data/research/compare/*.json

Series (daily, UTC dates, START .. END)
---------------------------------------
* spec_a / spec_b: WS16 trade layer (trend_spec.walk, Spec zoo_ew / tsmom_30d, theta 0.30, 4 sigma stop, pegged entries,
  rule exits) re-walked point in time to AS_OF on universe L; each trade marked to market at every 00:00 UTC 1h close
  (port_study.mtm: daily increments sum to stress.r_net, costs and funding booked on the exit day). Native unit: R per day
  summed over the 23 perps.
* voltf_ew4h: VOLTF's 105-rule 4h grid, ungated (mode U), equal weight over rules of the daily R summed over the 23 perps.
  Re-run with the at-voltf `attr = exit` flag so each closed trade is booked on its EXIT day (VOLTF's own statistics are
  by entry day, which is not causal for an equity curve). Native unit: R per day.
* xsew_h0 / xsew_f2 / xsmom30 / bench_ew: XSEW's replayed books (data/research/xsew/books/lake_1d), net of fees and
  funding; simple return per unit of capital.
* carry_har: CARRY-F selected cell P_HAR_zero (real spot hedge, all costs), return on capital.
* wkmmr_f0: WKMMR R* (D 32 sigma, L 1, m 1), no filter (F0), exit E1; weekly; booked on the Sunday; native return =
  equal-weight mean over symbols of USD net / lot notional (return on the one-lot maximum gross per symbol).
* bench_btc: BTCUSDT Bybit linear 1d last-price closes from the lake (Lake.read_asof).

Vol matching: r_vm[t] = r[t] * 0.10 / sqrt(365) / s[t], s[t] = std of r over the 60 days ending t-1 (>= 30 obs), floored at
0.25 x the expanding median of past s (scale-free cap on leverage). No look-ahead.

Factors (daily, from XSEW's point-in-time lake_1d arrays, universe L eligibility `elig_l`): MKT = BTC; ALT = EW - BTC;
XSMOM = 30d (skip 1d) top minus bottom tercile; CARRY = low minus high trailing-7d funding tercile (returns net of funding);
LOWVOL = low minus high trailing-60d vol tercile; LIQ = high minus low 30d median turnover tercile. Every signal at row r
uses data that ended before the row's execution time (ret / fund rows <= r-2, medto of the last completed day). TradFi
set for the weekend MM: GOLD (PAXGUSDT) and NDX (QQQUSDT perp) daily closes from the lake.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "compare"
CACHE = ROOT / "data" / "research" / "compare_cache"
AS_OF = datetime(2026, 12, 13, tzinfo=UTC)          # complete UTC days up to END
BAR_AS_OF = AS_OF + timedelta(hours=1)              # lake bars closing at AS_OF are known a few seconds later (known_ts)
START = date(2021, 9, 1)
END = date(2026, 12, 12)
EPOCH = date(1970, 1, 1)
TARGET_VOL = 0.10
VOL_WIN, VOL_MIN, VOL_FLOOR, VOL_FLOOR_ALL = 60, 30, 0.25, 0.5
NW_LAG_D, NW_LAG_W = 10, 2
ROLL = 180
R_TO_CAPITAL = 0.001                               # display convention: 1 R = 0.1 % of capital in the native curve
FACTORS = ("MKT", "ALT", "XSMOM", "CARRY", "LOWVOL", "LIQ")
TRADFI = ("MKT", "GOLD", "NDX")


def cutoff() -> date:
    from ai_trader.core.config import load

    v = load().settings["research"]["knowledge_cutoff"]
    return date.fromisoformat(str(v)[:10])


def _cap_duckdb() -> None:
    from ai_trader.research import port_study as P

    P._cap_duckdb()


def d2i(d: date) -> int:
    return (d - EPOCH).days


def i2d(i: int) -> date:
    return EPOCH + timedelta(days=int(i))


# ====================================================================== heavy builders
def spec_symbol(sym: str) -> dict:
    """Spec A / B trades for one symbol, daily MTM R (net) and gross R, and exits per day."""
    from ai_trader.research import port_study as P
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    _cap_duckdb()
    ctx = S.load_ctx(sym, AS_OF, need_rb=False)
    if ctx is None:
        return {"symbol": sym, "skip": True}
    zs = TS.zoo_signals(ctx.f4)
    sig = {"spec_a": TS.ensembles(zs, ctx.f4, None)["zoo_ew"], "spec_b": TS.single_signal("tsmom_30d", ctx.f4, 1.0, zs)}
    spec = {"spec_a": TS.Spec("zoo_ew"), "spec_b": TS.Spec("tsmom_30d", signal="tsmom_30d")}
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    f1 = ctx.f1.filter((pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
    mid_ms, mid_px = S._ms(f1["close_ts"]), f1["close"].to_numpy().astype(float)
    zero = S.Costs(maker_bps=0.0, taker_bps=0.0, slip_bps=0.0, peg_slip_bps=0.0)
    rows = []
    for k in ("spec_a", "spec_b"):
        tr = S._norm(S.annotate(TS.walk(sig[k], bars, spec[k]), ctx, k, "base"))
        if tr.height == 0:
            continue
        rn = S.r_net(tr)
        rg = S.r_net(tr, c=zero, base=S.Costs(), funding=False)
        dn, vn = P.mtm(tr, rn, mid_ms, mid_px)
        dg, vg = P.mtm(tr, rg, mid_ms, mid_px)
        xd = P._day(S._ms(tr["exit_ts"]))
        a = pl.DataFrame({"day": dn, "r": vn}).group_by("day").agg(pl.col("r").sum())
        g = pl.DataFrame({"day": dg, "r_gross": vg}).group_by("day").agg(pl.col("r_gross").sum())
        x = pl.DataFrame({"day": xd, "n_exit": np.ones(len(xd)), "r_exit": rn}).group_by("day").agg(pl.col("n_exit").sum(), pl.col("r_exit").sum())
        d = (a.join(g, on="day", how="full", coalesce=True).join(x, on="day", how="full", coalesce=True).fill_null(0.0)
             .with_columns(pl.col("day").cast(pl.Int64)))
        rows.append(d.with_columns(pl.lit(k).alias("spec"), pl.lit(sym).alias("symbol"),
                                   pl.lit(int(S._ms(tr["entry_ts"]).min() // 86_400_000)).alias("first_day")))
    if not rows:
        return {"symbol": sym, "skip": True}
    df = pl.concat(rows, how="vertical_relaxed")
    (CACHE / "specs").mkdir(parents=True, exist_ok=True)
    df.write_parquet(CACHE / "specs" / f"{sym}.parquet")
    return {"symbol": sym, "rows": df.height}


def build_specs() -> None:
    from ai_trader.research import voltf_data as V

    t0 = time.time()
    for s in V.UNIVERSE_L:
        if (CACHE / "specs" / f"{s}.parquet").exists():
            continue
        print(json.dumps(spec_symbol(s)), f"{time.time() - t0:.0f}s", flush=True)


def build_voltf() -> None:
    """VOLTF 4h ungated grid with exit-day booking (at-voltf `attr: exit`); inputs as voltf_rules.run_grid."""
    from ai_trader.research import voltf_data as V
    from ai_trader.research import voltf_rules as VR

    syms = list(V.UNIVERSE_L)
    V.refuse_spy(syms)
    tmp = CACHE / "voltf_in"
    entries = []
    for s in syms:
        if not (V.BARS / f"{s}_4h.parquet").exists():
            continue
        VR.sym_inputs(s, "L", "4h", tmp / s)
        entries.append({"symbol": s, "stem": str(tmp / s), "group": 0 if s in V.D8 else 1})
    d0, nd = VR.n_days()
    man = {"out": str(CACHE / "voltf_grid_L_4h_exit"), "n_groups": 2, "day0_ms": d0, "n_days": nd,
           "cut_ms": int(V.CUTOFF.timestamp() * 1000), "stop_k": VR.STOP_K, "gap_aware": True, "theta_med": VR.theta_med("24h"),
           "modes": [0], "attr": "exit", "symbols": entries}
    mp = CACHE / "voltf_grid_L_4h_exit_manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    r = subprocess.run([str(VR.BIN), "grid", "--manifest", str(mp)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    shutil.rmtree(tmp, ignore_errors=True)
    print(r.stderr[-400:], flush=True)


# ====================================================================== loaders (native daily series on the date grid)
def grid_index() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="D")


def load_specs() -> dict[str, dict]:
    d = pl.concat([pl.read_parquet(p) for p in sorted((CACHE / "specs").glob("*.parquet"))], how="vertical_relaxed")
    out = {}
    idx = grid_index()
    for k in ("spec_a", "spec_b"):
        s = d.filter(pl.col("spec") == k)
        first = int(s["first_day"].min())
        g = s.group_by("day").agg(pl.col("r").sum(), pl.col("r_gross").sum(), pl.col("n_exit").sum(), pl.col("r_exit").sum()).sort("day")
        ser = pd.Series(g["r"].to_numpy(), index=pd.to_datetime([i2d(x) for x in g["day"].to_list()]))
        gross = pd.Series(g["r_gross"].to_numpy(), index=ser.index)
        nx = pd.Series(g["n_exit"].to_numpy(), index=ser.index)
        f0 = pd.Timestamp(i2d(first))
        r = ser.reindex(idx).fillna(0.0).where(idx >= f0)
        rx = pd.Series(g["r_exit"].to_numpy(), index=ser.index)
        out[k] = {"r": r, "gross": gross.reindex(idx).fillna(0.0).where(idx >= f0), "n_exit": nx.reindex(idx).fillna(0.0).where(idx >= f0),
                  "r_exit": rx.reindex(idx).fillna(0.0).where(idx >= f0)}
    return out


def load_voltf() -> dict:
    stem = CACHE / "voltf_grid_L_4h_exit"
    hdr = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    st = np.fromfile(stem.with_suffix(".bin"), dtype="<f8").reshape(hdr["n_groups"], hdr["n_cfg"], hdr["n_modes"], hdr["n_days"], hdr["n_stats"])
    P = st.sum(axis=0)[:, 0]                       # (rules, days, stats), mode U
    ew = P[:, :, 1].mean(axis=0)                   # equal weight over rules of the daily R summed over symbols
    n = P[:, :, 0].sum(axis=0)
    days = pd.to_datetime([datetime.fromtimestamp((hdr["day0_ms"] + i * 86_400_000) / 1000, UTC).date() for i in range(hdr["n_days"])])
    act = np.flatnonzero(n > 0)
    first = days[act[0]]
    idx = grid_index()
    r = pd.Series(ew, index=days).reindex(idx).where(idx >= first)
    r = r.where(idx < first, r.fillna(0.0))
    return {"r": r, "n": pd.Series(n, index=days).reindex(idx), "n_rules": hdr["n_cfg"], "attr": hdr.get("attr")}


def load_xsew() -> dict[str, dict]:
    from ai_trader.research import xsew_book as XB

    b = XB.Books("lake_1d")
    days = pd.to_datetime([i2d(x) for x in b.days])
    ew = "pit|H2e|EW|B0|q1|EW|DN|taker"
    g = np.abs(b.col(ew, "lo_g"))
    first = days[np.flatnonzero(g > 0)[0]]
    idx = grid_index()
    picks = {"xsew_h0": ("pit|H0|S|B0|q5|EW|DN|taker", "ls"), "xsew_f2": ("pit|TSMOM30|S|B0|q5|EW|DN|taker", "lo"),
             "xsmom30": ("pit|XSMOM30|X|B0|q5|EW|DN|taker", "ls"), "bench_ew": (ew, "lo")}
    out = {}
    for k, (cid, book) in picks.items():
        net = pd.Series(b.stream(cid, book, "fund"), index=days)
        gross = pd.Series(b.stream(cid, book, "gross"), index=days)
        fee = pd.Series(b.col(cid, f"{book}_fee"), index=days)
        fund = pd.Series(b.col(cid, f"{book}_fund"), index=days)
        i = b.index[cid]
        sums = dict(zip(b.sum_cols, b.sums[i], strict=True))
        mask = (idx >= first) & (idx <= days.max())
        out[k] = {"r": net.reindex(idx).where(mask), "gross": gross.reindex(idx).where(mask), "fee": fee.reindex(idx).where(mask),
                  "fund": fund.reindex(idx).where(mask), "id": cid, "book": book,
                  "turnover_total": float(sums[f"{book}_turnover"]), "n_days_book": int(b.n_days)}
    return out


def load_carry() -> dict:
    s = pl.read_parquet(ROOT / "data" / "research" / "carry" / "streams" / "grid1_P_HAR_zero.parquet").sort("day")
    days = pd.to_datetime([i2d(x) for x in s["day"].to_list()])
    idx = grid_index()
    mask = idx <= days.max()
    r = pd.Series(s["net"].to_numpy(), index=days).reindex(idx).where(mask)
    costs = pd.Series(s["costs"].to_numpy(), index=days).reindex(idx).where(mask)
    fundg = pd.Series(s["funding"].to_numpy(), index=days).reindex(idx).where(mask)
    on = pd.Series((s["n_held"].to_numpy() > 0).astype(float), index=days).reindex(idx).where(mask)
    return {"r": r, "costs": costs, "funding": fundg, "on": on}


def load_wkmmr() -> dict:
    base = ROOT / "data" / "research" / "wkmmr"
    frames = [pl.read_parquet(base / "rep.parquet")]
    fwd = sorted((base / "fwd").glob("20*/rows.parquet"))
    for p in fwd:
        frames.append(pl.read_parquet(p))
    cols = ["fri", "segment", "strat", "cell", "symbol", "net", "fees", "exit_cost", "fills", "lot_usd"]
    r = pl.concat([f.select(cols) for f in frames], how="vertical_relaxed")
    r = r.filter((pl.col("strat") == "R_D32_L1_m1") & (pl.col("cell") == "F0") & (pl.col("lot_usd") > 0)).unique(["fri", "symbol"], keep="last")
    w = (r.group_by("fri").agg((pl.col("net") / pl.col("lot_usd")).mean().alias("ret"), pl.col("net").sum().alias("usd"),
                                pl.col("net").mean().alias("usd_per_sym"), pl.len().alias("n_sym"), pl.col("fills").sum().alias("fills"),
                                (-(pl.col("fees") + pl.col("exit_cost")) / pl.col("lot_usd")).mean().alias("cost_ret"))
         .sort("fri"))
    sun = pd.to_datetime([d + timedelta(days=2) for d in w["fri"].to_list()])
    idx = grid_index()
    first = sun.min()
    last = sun.max()
    mask = (idx >= first) & (idx <= last)
    rr = pd.Series(w["ret"].to_numpy(), index=sun).reindex(idx).fillna(0.0).where(mask)
    fwd_fri = {f.parent.name for f in fwd}
    return {"r": rr, "weekly": w, "first": first, "last": last, "forward_weekends": sorted(fwd_fri)}


def lake_daily_close(sym: str, freq: str = "1d") -> pd.Series:
    """Daily close of a Bybit linear perp from the lake (as of AS_OF). freq 1d: the bar opened on day D closes D+1 00:00;
    freq 1h: last 1h close of each UTC day. Index = day D (the return of day D is close(D) / close(D-1) - 1)."""
    from ai_trader.storage.lake import Lake

    _cap_duckdb()
    lk = Lake()
    f = lk.read_asof("bars", BAR_AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": freq},
                     columns=["event_ts", "close_ts", "close"])
    if f.height == 0:
        return pd.Series(dtype=float)
    f = f.filter(pl.col("close_ts") <= AS_OF).sort("event_ts")
    if freq == "1d":
        d = f.select(pl.col("event_ts").dt.convert_time_zone("UTC").dt.date().alias("d"), "close")
    else:
        d = (f.with_columns((pl.col("close_ts").dt.convert_time_zone("UTC") - timedelta(microseconds=1)).dt.date().alias("d"))
             .group_by("d").agg(pl.col("close").last(), pl.len().alias("n")).filter(pl.col("n") >= 20).select("d", "close"))
    d = d.unique("d", keep="last").sort("d")
    return pd.Series(d["close"].to_numpy().astype(float), index=pd.to_datetime(d["d"].to_list()))


def load_btc() -> pd.Series:
    c = lake_daily_close("BTCUSDT", "1d")
    r = c.pct_change()
    return r.reindex(grid_index())


# ====================================================================== factors
def _tercile_ls(score: np.ndarray, ok: np.ndarray, ret: np.ndarray, high_minus_low: bool) -> float:
    m = ok & np.isfinite(score) & np.isfinite(ret)
    n = int(m.sum())
    if n < 6:
        return float("nan")
    k = max(1, n // 3)
    s, r = score[m], ret[m]
    o = np.argsort(s, kind="stable")
    lo, hi = r[o[:k]].mean(), r[o[-k:]].mean()
    return float(hi - lo) if high_minus_low else float(lo - hi)


def factor_panel(d: dict | None = None) -> pd.DataFrame:
    """Daily factor returns from XSEW's PIT lake_1d arrays (universe L). Row r: signal at t_ms[r], return over the
    holding interval ex[r] -> ex[r+1] (01:00 -> 01:00 UTC); past returns / funding used for signals are rows <= r-2."""
    from ai_trader.research import xsew_features as XF

    d = d or XF.read_grid("lake_1d")
    f, i = d["f64"], d["i64"]
    syms = d["meta"]["syms"]
    ret, fund, el = f["ret"], f["fund"], f["elig_l"] > 0.5
    R, K = ret.shape
    btc = syms.index("BTCUSDT")
    # trailing 60d vol from rows r-61..r-2 and trailing 7d funding from rows r-8..r-2 (strictly before the signal time)
    rr = ret
    vol = np.full((R, K), np.nan)
    car = np.full((R, K), np.nan)
    cs = np.cumsum(np.vstack([np.zeros(K), np.nan_to_num(fund)]), axis=0)
    for r in range(R):
        a, b = r - 61, r - 1          # rows a .. r-2
        if a >= 0:
            w = rr[a:b]
            cnt = np.isfinite(w).sum(axis=0)
            with np.errstate(invalid="ignore"):
                v = np.nanstd(w, axis=0, ddof=1)
            vol[r] = np.where(cnt >= 45, v, np.nan)
        if r - 8 >= 0:
            car[r] = cs[r - 1] - cs[r - 8]          # rows r-8 .. r-2
    rows = []
    for r in range(R):
        ok = el[r]
        if ok.sum() < 6:
            rows.append((int(i["day"][r]),) + (float("nan"),) * len(FACTORS))
            continue
        mkt = ret[r, btc]
        ew = float(np.nanmean(ret[r][ok]))
        xs = _tercile_ls(f["score_XSMOM30"][r], ok, ret[r], True)
        ca = _tercile_ls(car[r], ok, ret[r] - fund[r], False)
        lv = _tercile_ls(vol[r], ok, ret[r], False)
        lq = _tercile_ls(f["medto"][r], ok, ret[r], True)
        rows.append((int(i["day"][r]), mkt, ew - mkt, xs, ca, lv, lq))
    df = pd.DataFrame(rows, columns=["day", *FACTORS])
    df.index = pd.to_datetime([i2d(x) for x in df["day"]])
    return df.drop(columns="day").reindex(grid_index())


def tradfi_factors(mkt: pd.Series) -> pd.DataFrame:
    gold = lake_daily_close("PAXGUSDT", "1h").pct_change()
    ndx = lake_daily_close("QQQUSDT", "1h").pct_change()
    return pd.DataFrame({"MKT": mkt, "GOLD": gold.reindex(grid_index()), "NDX": ndx.reindex(grid_index())})


# ====================================================================== statistics
def vol_match(r: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Ex-ante 10 % vol scaling with the trailing 60-day realised vol lagged one day. Floors (both causal, scale-free): 0.25 x
    the expanding median of past 60-day vols and 0.5 x the std of all past returns, so a stream that was flat for months
    (carry gate off) is not levered without bound when it switches on."""
    s = r.rolling(VOL_WIN, min_periods=VOL_MIN).std().shift(1)
    med = s.expanding(min_periods=1).median()
    allv = r.expanding(min_periods=VOL_WIN).std().shift(1)          # all past returns: binds for on/off streams (carry)
    sf = np.maximum(np.maximum(s, VOL_FLOOR * med), VOL_FLOOR_ALL * allv.fillna(0.0))
    lev = (TARGET_VOL / math.sqrt(365)) / sf
    lev = lev.where(np.isfinite(lev) & (sf > 0))
    return r * lev, lev


def nw_se_mean(x: np.ndarray, lag: int) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    s = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return math.sqrt(max(s, 0.0) / n)


def ols_nw(y: np.ndarray, X: np.ndarray, lag: int) -> dict:
    n, k = X.shape
    Xc = np.column_stack([np.ones(n), X])
    XtX_inv = np.linalg.pinv(Xc.T @ Xc)
    b = XtX_inv @ Xc.T @ y
    e = y - Xc @ b
    u = Xc * e[:, None]
    S = u.T @ u
    for j in range(1, min(lag, n - 1) + 1):
        w = 1 - j / (lag + 1)
        G = u[j:].T @ u[:-j]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    vy = float(np.var(y, ddof=1))
    r2 = 1 - float(e @ e) / ((n - 1) * vy) if vy > 0 else float("nan")
    share = [float(b[j + 1] * np.cov(X[:, j], y)[0, 1] / vy) if vy > 0 else float("nan") for j in range(k)]
    bstd = [float(b[j + 1] * np.std(X[:, j], ddof=1) / math.sqrt(vy)) if vy > 0 else float("nan") for j in range(k)]
    return {"b": b, "t": np.where(se > 0, b / np.where(se > 0, se, 1), np.nan), "r2": r2, "share": share, "bstd": bstd, "n": n}


def max_dd(eq: np.ndarray) -> tuple[float, int, float]:
    """(max drawdown, longest run under water in days, share of days under water) of an equity path."""
    if len(eq) == 0:
        return float("nan"), 0, float("nan")
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    under = dd < -1e-12
    run = longest = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return float(dd.min()), int(longest), float(under.mean())


def dsr(x: np.ndarray, n_trials: int | None) -> float | None:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) of a daily series; the trial Sharpe variance is taken as the
    null sampling variance 1/(T-1) (no cross-trial dispersion is stored for most studies), so SR0 is the expected maximum of
    N zero-skill Sharpe estimates. N = 1 gives the PSR against 0."""
    from scipy.stats import norm

    if not n_trials:
        return None
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 30 or x.std(ddof=1) == 0:
        return None
    sr = x.mean() / x.std(ddof=1)
    g3 = float(pd.Series(x).skew())
    g4 = float(pd.Series(x).kurt()) + 3.0
    em = 0.5772156649
    N = max(int(n_trials), 1)
    sr0 = 0.0 if N == 1 else math.sqrt(1 / (T - 1)) * ((1 - em) * norm.ppf(1 - 1 / N) + em * norm.ppf(1 - 1 / (N * math.e)))
    den = 1 - g3 * sr + (g4 - 1) / 4 * sr * sr
    if den <= 0:
        return None
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(den)))


def series_metrics(r: pd.Series, rvm: pd.Series, n_trials: int | None, periods: int = 365, lag: int = NW_LAG_D) -> dict:
    x = r.to_numpy(dtype=float)
    fin = np.isfinite(x)
    x = x[fin]
    v = rvm.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    out: dict = {"n_days": int(len(x)), "active_days": int((np.abs(x) > 0).sum())}
    if len(x) < (10 if periods == 52 else 20):
        return out
    sd = x.std(ddof=1)
    se = nw_se_mean(x, lag)
    act = x[np.abs(x) > 0]
    out.update({
        "ann_return_native": float(x.mean() * periods), "ann_vol_native": float(sd * math.sqrt(periods)),
        "sharpe": float(x.mean() / sd * math.sqrt(periods)) if sd > 0 else None,
        "nw_t": float(x.mean() / se) if se and se > 0 else None,
        "hit_rate": float((act > 0).mean()) if len(act) else None,
        "skew": float(pd.Series(x).skew()), "excess_kurtosis": float(pd.Series(x).kurt()),
        "worst_day_native": float(x.min()), "dsr": dsr(x, n_trials),
    })
    if len(v) >= (10 if periods == 52 else 20):
        sv = v.std(ddof=1)
        down = math.sqrt(float(np.mean(np.minimum(v, 0) ** 2))) * math.sqrt(periods)
        eq = np.cumprod(1 + v)
        mdd, tuw_max, tuw_share = max_dd(np.r_[1.0, eq])
        yrs = len(v) / periods
        cagr = float(eq[-1] ** (1 / yrs) - 1) if eq[-1] > 0 and yrs > 0 else None
        wk = rvm.dropna()
        weekly = (1 + wk).groupby(pd.Grouper(freq="W-SUN")).prod() - 1 if periods == 365 else wk
        out.update({
            "ann_return": float(v.mean() * periods), "cagr": cagr, "ann_vol": float(sv * math.sqrt(periods)),
            "sharpe_vm": float(v.mean() / sv * math.sqrt(periods)) if sv > 0 else None,
            "sortino": float(v.mean() * periods / down) if down > 0 else None,
            "max_dd": mdd, "calmar": float(v.mean() * periods / abs(mdd)) if mdd < 0 else None,
            "worst_day": float(v.min()), "worst_week": float(weekly.min()) if len(weekly) else None,
            "max_days_under_water": tuw_max, "share_under_water": tuw_share,
        })
    return out


# ====================================================================== the strategy table
def strategy_specs() -> dict[str, dict]:
    return {
        "spec_a": dict(label="Spec A trend (zoo_ew, 4h)", evidence="inconclusive-positive", unit="R/day", posthoc=False,
                       status="paper sleeve since 2026-11-27 (D4)", n_trials=111,
                       description="4h equal-weight 21-rule trend zoo on 23 perps, 4-sigma stop, 1 R per trade, marked to market daily.",
                       source_report="research/reports/ws16_2026-11-27.md; research/reports/port_audit_2026-12-07.md"),
        "spec_b": dict(label="Spec B trend (tsmom_30d, 4h)", evidence="inconclusive-positive", unit="R/day", posthoc=False,
                       status="paper sleeve since 2026-11-27 (benchmark)", n_trials=111,
                       description="4h 30-day time-series momentum, same trade layer as spec A, 1 R per trade, marked to market daily.",
                       source_report="research/reports/ws16_2026-11-27.md"),
        "voltf_ew4h": dict(label="VOLTF 4h MA grid, equal weight", evidence="inconclusive-positive", unit="R/day", posthoc=False,
                           status="research only", n_trials=20,
                           description="Equal weight over 105 MA/Donchian/TSMOM rules on 4h bars, 23 perps, ungated, closed trades booked on exit day.",
                           source_report="research/reports/voltf_2026-12-13.md"),
        "xsew_h0": dict(label="XSEW H0 1d-EWMA long/short", evidence="post-hoc", unit="return", posthoc=True,
                        status="research only", n_trials=3015,
                        description="Cross-sectional long top-5 / short bottom-5 on the single 1d EWMA trend state, daily, dollar-neutral, PIT top-15 universe.",
                        source_report="research/reports/xsew_2026-12-14.md"),
        "xsew_f2": dict(label="XSEW-F2 long-only TSMOM30 top-5", evidence="post-hoc", unit="return", posthoc=True,
                        status="forward-only H-XSEW-F2 from 2026-12-15", n_trials=3015,
                        description="Long-only top-5 by spec B's 30-day TSMOM signal among positive-trend perps, daily, flat when none qualify.",
                        source_report="research/reports/xsew_2026-12-14.md"),
        "xsmom30": dict(label="Plain 30d XS momentum L/S", evidence="reference", unit="return", posthoc=False,
                        status="research only", n_trials=3015,
                        description="Pure cross-sectional 30-day (skip 1 day) momentum, top-5 minus bottom-5, daily, dollar-neutral, PIT top-15 universe.",
                        source_report="research/reports/xsew_2026-12-14.md; research/reports/ws08_2026-11-27.md"),
        "carry_har": dict(label="Funding carry, real hedge (P_HAR_zero)", evidence="inconclusive-positive", unit="return", posthoc=False,
                          status="forward paper runner (CARRY-F), gate OFF", n_trials=8,
                          description="Short perp / long spot when the HAR funding forecast covers a 7-day round trip; real costs; return on capital.",
                          source_report="research/reports/carry_2026-12-08.md"),
        "wkmmr_f0": dict(label="WKMMR R* weekend MM (no filter)", evidence="inconclusive-positive", unit="return (weekly)", posthoc=False,
                         status="forward-only H-WKMMR-F (descriptive F0)", n_trials=12,
                         description="Weekend TradFi-perp MM: sell only 32 sigma above / buy 32 sigma below the Friday close, flatten Sunday; weekly.",
                         source_report="research/reports/wkmmr_2026-12-13.md"),
        "bench_btc": dict(label="BTC buy and hold", evidence="benchmark", unit="return", posthoc=False, status="benchmark", n_trials=None,
                          description="BTCUSDT perp last-price daily close to close (no funding).", source_report="lake bars (Bybit 1d)"),
        "bench_ew": dict(label="Equal-weight crypto long-only", evidence="benchmark", unit="return", posthoc=False, status="benchmark", n_trials=None,
                         description="Equal-weight long of XSEW's point-in-time top-15 turnover universe, daily, net of fees and funding.",
                         source_report="research/reports/xsew_2026-12-14.md"),
    }


def native_to_capital(k: str, r: pd.Series) -> pd.Series:
    return r * R_TO_CAPITAL if strategy_specs()[k]["unit"] == "R/day" else r


def _js(o):  # noqa: ANN001
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, (np.floating,)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {k: _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    return o


def _r(x, nd: int = 6):  # noqa: ANN001
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(f):
        return None
    return round(f, nd)


def write_json(name: str, rows: list[dict], extra_meta: list[dict]) -> int:
    src = Path(__file__).read_text(encoding="utf-8")
    meta = [{"label": "compare_build.py", "value": src, "type": "code", "lang": "python"}, *extra_meta]
    p = OUT / name
    p.write_text(json.dumps(_js({"rows": rows, "meta": meta}), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return p.stat().st_size


def seg_masks(idx: pd.DatetimeIndex, cut: date) -> dict[str, np.ndarray]:
    c = pd.Timestamp(cut)
    return {"all": np.ones(len(idx), bool), "llm_in_sample": np.asarray(idx < c), "clean_holdout": np.asarray(idx >= c)}


def weekly_sum(df: pd.DataFrame, weekend_only: bool = False) -> pd.DataFrame:
    if weekend_only:
        df = df[df.index.day_of_week >= 5]
    return df.groupby(pd.Grouper(freq="W-SUN")).sum(min_count=1)


# ====================================================================== assemble
def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cut = cutoff()
    idx = grid_index()
    S = strategy_specs()
    raw: dict[str, pd.Series] = {}
    extra: dict[str, dict] = {k: {} for k in S}
    sp = load_specs()
    for k in ("spec_a", "spec_b"):
        raw[k] = sp[k]["r"]
        g, n = sp[k]["gross"], sp[k]["n_exit"]
        extra[k].update(trades=int(np.nansum(n)), cost_r_per_year=float(np.nanmean(g - sp[k]["r"]) * 365),
                        costs_share_of_gross=float(np.nansum(g - sp[k]["r"]) / np.nansum(np.abs(g))) if np.nansum(np.abs(g)) > 0 else None)
    vt = load_voltf()
    raw["voltf_ew4h"] = vt["r"]
    extra["voltf_ew4h"].update(trades=int(np.nansum(vt["n"].to_numpy())), n_rules=vt["n_rules"], booking=vt["attr"])
    xs = load_xsew()
    for k, v in xs.items():
        raw[k] = v["r"]
        yrs = v["n_days_book"] / 365
        extra[k].update(cfg=v["id"], book=v["book"], fees_per_year=float(np.nanmean(v["fee"]) * 365), funding_per_year=float(np.nanmean(v["fund"]) * 365),
                        turnover_per_year=v["turnover_total"] / yrs if yrs > 0 else None,
                        costs_share_of_gross=float(-np.nansum(v["fee"] + v["fund"]) / np.nansum(np.abs(v["gross"]))) if np.nansum(np.abs(v["gross"])) > 0 else None)
    ca = load_carry()
    raw["carry_har"] = ca["r"]
    extra["carry_har"].update(costs_per_year=float(np.nanmean(ca["costs"]) * 365), funding_per_year=float(np.nanmean(ca["funding"]) * 365),
                              days_on=int(np.nansum(ca["on"])))
    wk = load_wkmmr()
    raw["wkmmr_f0"] = wk["r"]
    ww = wk["weekly"]
    extra["wkmmr_f0"].update(weekends=int(ww.height), fills=int(ww["fills"].sum()), usd_per_weekend_book=float(ww["usd"].mean()),
                             usd_per_symbol_weekend=float(ww["usd_per_sym"].mean()), cost_ret_per_weekend=float(ww["cost_ret"].mean()),
                             forward_weekends=wk["forward_weekends"])
    raw["bench_btc"] = load_btc()
    # ---------------------------------------------------------------- vol matching, equity, drawdown
    vm: dict[str, pd.Series] = {}
    lev: dict[str, pd.Series] = {}
    for k in S:
        r = raw[k].astype(float)
        vm[k], lev[k] = vol_match(r)
    # ---------------------------------------------------------------- factors
    fac = factor_panel()
    tf = tradfi_factors(fac["MKT"])
    masks = seg_masks(idx, cut)
    # ---------------------------------------------------------------- equity.json (weekly thinned)
    eq_rows = []
    for k in S:
        r = raw[k]
        nat = native_to_capital(k, r)
        eqn = (1 + nat.fillna(0.0)).cumprod().where(r.notna().cumsum() > 0)
        v = vm[k]
        eqv = (1 + v.fillna(0.0)).cumprod().where(r.notna().cumsum() > 0)
        dd = eqv / eqv.cummax() - 1
        live = r.notna()
        df = pd.DataFrame({"ret": nat, "eqn": eqn, "eqv": eqv, "dd": dd, "live": live})
        wkly = df.groupby(pd.Grouper(freq="W-SUN")).agg(
            ret=("ret", lambda s: float(np.prod(1 + s.dropna()) - 1) if s.notna().any() else np.nan),
            eqn=("eqn", "last"), eqv=("eqv", "last"), dd=("dd", "min"), live=("live", "any"))
        for d, row in wkly.iterrows():
            if not row["live"] or not np.isfinite(row["eqv"]):
                continue
            dd_ = row["dd"]
            eq_rows.append({"date": d.date().isoformat(), "strategy": k, "ret": _r(row["ret"]), "eq_native": _r(row["eqn"], 5),
                            "eq_vm": _r(row["eqv"], 5), "dd_vm": _r(dd_, 5),
                            "segment": "llm_in_sample" if d.date() < cut else "clean_holdout"})
    # ---------------------------------------------------------------- metrics + factor regressions
    met_rows, fac_rows = [], []
    reg_cache: dict[tuple[str, str], dict] = {}
    for k, spec in S.items():
        r, v = raw[k], vm[k]
        weekly_mode = k == "wkmmr_f0"
        for sg, m in masks.items():
            rs, vs = r[m], v[m]
            if weekly_mode:
                rw = rs.dropna()
                rw = rw[rw.index.day_of_week == 6]
                vw = vs.dropna()
                vw = vw[vw.index.day_of_week == 6]
                mt = series_metrics(rw, vw, spec["n_trials"], periods=52, lag=NW_LAG_W)
                mt["frequency"] = "weekly (Sunday)"
            else:
                mt = series_metrics(rs, vs, spec["n_trials"])
                mt["frequency"] = "daily"
            first = r.dropna().index.min()
            last = r.dropna().index.max()
            row = {"strategy": k, "segment": sg, "label": spec["label"], "evidence": spec["evidence"], "posthoc": spec["posthoc"],
                   "status": spec["status"], "description": spec["description"], "source_report": spec["source_report"],
                   "unit": spec["unit"], "n_trials_dsr": spec["n_trials"],
                   "first_date": first.date().isoformat() if first is not None else None,
                   "last_date": last.date().isoformat() if last is not None else None, **mt}
            if sg == "all":
                row.update(extra[k])
            if k in ("spec_a", "spec_b"):     # booking diagnostic: the same trades booked on their exit day (as the VOLTF grid)
                xe = sp[k]["r_exit"][m].dropna().to_numpy()
                row["sharpe_exit_booked"] = float(xe.mean() / xe.std(ddof=1) * math.sqrt(365)) if len(xe) > 30 and xe.std() > 0 else None
            # factor regression (vol-matched returns)
            sets = [("crypto6", list(FACTORS), fac)]
            if weekly_mode:
                sets = [("crypto6_weekend", list(FACTORS), fac), ("tradfi_weekend", list(TRADFI), tf)]
            for set_name, cols, F in sets:
                y = v.where(pd.Series(m, index=idx))
                if weekly_mode:
                    Fw = weekly_sum(F[cols], weekend_only=True)
                    yw = y[y.index.day_of_week == 6]
                    yw.index = yw.index  # Sunday = the W-SUN label
                    J = pd.concat([yw.rename("y"), Fw], axis=1).dropna()
                    lag, per = NW_LAG_W, 52
                else:
                    J = pd.concat([y.rename("y"), F[cols]], axis=1).dropna()
                    lag, per = NW_LAG_D, 365
                if len(J) < max(30, 4 * len(cols)) if not weekly_mode else len(J) < 15:
                    continue
                res = ols_nw(J["y"].to_numpy(), J[cols].to_numpy(), lag)
                reg_cache[(k, sg, set_name)] = res
                fac_rows.append({"strategy": k, "segment": sg, "factor_set": set_name, "factor": "alpha", "beta": _r(res["b"][0] * per),
                                 "t": _r(res["t"][0], 3), "var_share": None, "n": res["n"]})
                for j, c in enumerate(cols):
                    fac_rows.append({"strategy": k, "segment": sg, "factor_set": set_name, "factor": c, "beta": _r(res["b"][j + 1], 4),
                                     "t": _r(res["t"][j + 1], 3), "var_share": _r(res["share"][j], 4), "beta_std": _r(res["bstd"][j], 4),
                                     "n": res["n"]})
                fac_rows.append({"strategy": k, "segment": sg, "factor_set": set_name, "factor": "r2", "beta": _r(res["r2"], 4), "t": None,
                                 "var_share": _r(1 - res["r2"], 4) if res["r2"] is not None else None, "n": res["n"]})
                if set_name in ("crypto6", "crypto6_weekend"):
                    row.update(alpha_ann=_r(res["b"][0] * per), alpha_t=_r(res["t"][0], 3), beta_mkt=_r(res["b"][1], 4),
                               beta_mkt_std=_r(res["bstd"][0], 4), beta_mkt_t=_r(res["t"][1], 3), r2=_r(res["r2"], 4), factor_n=res["n"])
            met_rows.append({kk: (_r(vv) if isinstance(vv, float) else vv) for kk, vv in row.items()})
    # ---------------------------------------------------------------- factor returns (weekly sampled cumulative)
    fall = pd.concat([fac, tf[["GOLD", "NDX"]]], axis=1)
    fr_rows = []
    for c in fall.columns:
        s = fall[c]
        eq = (1 + s.fillna(0.0)).cumprod().where(s.notna().cumsum() > 0)
        w = eq.groupby(pd.Grouper(freq="W-SUN")).last()
        for d, val in w.items():
            if np.isfinite(val):
                fr_rows.append({"date": d.date().isoformat(), "factor": c, "eq": _r(val, 5)})
    fstats = []
    for c in fall.columns:
        for sg, m in masks.items():
            x = fall[c][m].dropna().to_numpy()
            if len(x) > 30:
                fstats.append({"factor": c, "segment": sg, "ann_return": _r(x.mean() * 365), "ann_vol": _r(x.std(ddof=1) * math.sqrt(365)),
                               "sharpe": _r(x.mean() / x.std(ddof=1) * math.sqrt(365), 3), "nw_t": _r(x.mean() / nw_se_mean(x, NW_LAG_D), 3), "n": len(x)})
    # ---------------------------------------------------------------- correlations
    V = pd.DataFrame(vm)
    corr_rows = []
    keys = list(S)
    for sg, m in masks.items():
        Vm = V[m]
        for a in keys:
            for b in keys:
                J = Vm[[a, b]].dropna() if a != b else Vm[[a]].dropna()
                n = len(J)
                rho = 1.0 if a == b else (float(J[a].corr(J[b])) if n >= 30 else None)
                corr_rows.append({"a": a, "b": b, "rho": _r(rho, 4), "n": n, "segment": sg})
    Vmo = V.resample("ME").sum(min_count=5)      # monthly sums: booking-timing differences (exit vs MTM) wash out
    for a in keys:
        for b in keys:
            J = Vmo[[a, b]].dropna() if a != b else Vmo[[a]].dropna()
            n = len(J)
            rho = 1.0 if a == b else (float(J[a].corr(J[b])) if n >= 12 else None)
            corr_rows.append({"a": a, "b": b, "rho": _r(rho, 4), "n": n, "segment": "all_monthly"})
    fcorr = []
    for sg, m in masks.items():
        Fm = fall[m]
        for a in fall.columns:
            for b in fall.columns:
                J = Fm[[a, b]].dropna() if a != b else Fm[[a]].dropna()
                n = len(J)
                rho = 1.0 if a == b else (float(J[a].corr(J[b])) if n >= 30 else None)
                fcorr.append({"a": a, "b": b, "rho": _r(rho, 4), "n": n, "segment": sg})
    # ---------------------------------------------------------------- rolling 180-day Sharpe and MKT beta (weekly samples)
    roll_rows = []
    mkt = fac["MKT"]
    for k in S:
        r = raw[k]
        if k == "wkmmr_f0":
            continue                                       # 37 weekends: a 180-day window holds ~26 observations
        mu = r.rolling(ROLL, min_periods=120).mean()
        sd = r.rolling(ROLL, min_periods=120).std()
        sh = mu / sd * math.sqrt(365)
        J = pd.concat([r.rename("y"), mkt.rename("x")], axis=1)
        J = J.where(J.notna().all(axis=1))
        cov = J["y"].rolling(ROLL, min_periods=120).cov(J["x"])
        var = J["x"].rolling(ROLL, min_periods=120).var()
        beta = cov / var
        # beta of the vol-matched return (comparable across strategies): scale by the median leverage over the window
        lv = lev[k].rolling(ROLL, min_periods=60).median()
        beta_vm = beta * lv
        df = pd.DataFrame({"sh": sh, "b": beta_vm}).groupby(pd.Grouper(freq="W-SUN")).last()
        for d, row in df.iterrows():
            if np.isfinite(row["sh"]) or np.isfinite(row["b"]):
                roll_rows.append({"date": d.date().isoformat(), "strategy": k, "sharpe180": _r(row["sh"], 3), "beta180": _r(row["b"], 4)})
    # ---------------------------------------------------------------- notes
    notes = build_notes(cut, extra, wk)
    Jb = pd.concat([sp["spec_a"]["r"].rename("mtm"), sp["spec_a"]["r_exit"].rename("exit"), raw["voltf_ew4h"].rename("voltf")], axis=1).dropna()
    cd, cm = Jb.corr(), Jb.resample("ME").sum().corr()
    notes.append({"topic": "booking_check", "text": (
        f"Booking matters. Spec A's own trades booked on their exit day have daily Sharpe {extra_sh(sp['spec_a']['r_exit'], masks['llm_in_sample'])} "
        f"in-sample vs {extra_sh(raw['spec_a'], masks['llm_in_sample'])} marked to market: realised-P&L streams hide open-trade swings and "
        f"overstate Sharpe. The VOLTF grid can only be booked at exit, so read its Sharpe ({extra_sh(raw['voltf_ew4h'], masks['llm_in_sample'])} "
        f"in-sample) against spec A's exit-booked figure, not the MTM one. Daily correlation VOLTF vs spec A MTM {cd.loc['voltf', 'mtm']:+.2f} "
        f"(a timing artefact), monthly {cm.loc['voltf', 'mtm']:+.2f}; corr.json has an all_monthly block for this reason.")})
    inputs = [
        {"label": "as_of", "value": AS_OF.isoformat()}, {"label": "grid", "value": f"{START} .. {END} (daily, UTC)"},
        {"label": "knowledge_cutoff (config/settings.yaml research.knowledge_cutoff)", "value": cut.isoformat()},
        {"label": "spec A / B", "value": "re-walked: trend_spec.walk (WS16 Spec zoo_ew / tsmom_30d) on stress.load_ctx(sym, AS_OF); MTM port_study.mtm; cache data/research/compare_cache/specs/"},
        {"label": "VOLTF grid", "value": "at-voltf grid, mode U, attr=exit; inputs voltf_rules.sym_inputs (data/research/voltf/bars, gate); cache data/research/compare_cache/voltf_grid_L_4h_exit.*"},
        {"label": "XSEW books", "value": "data/research/xsew/books/lake_1d.{bin,json,cfg.json} (AS_OF 2026-12-14 00:00Z)"},
        {"label": "carry", "value": "data/research/carry/streams/grid1_P_HAR_zero.parquet (to 2026-12-07)"},
        {"label": "WKMMR", "value": "data/research/wkmmr/rep.parquet + fwd/*/rows.parquet (R_D32_L1_m1, F0, E1)"},
        {"label": "factors", "value": "data/research/xsew/arrays/lake_1d (XSEW PIT arrays, elig_l); GOLD/NDX: lake bars PAXGUSDT / QQQUSDT 1h"},
        {"label": "vol matching", "value": f"target {TARGET_VOL:.0%} ann., trailing {VOL_WIN}d std lagged 1 day (>= {VOL_MIN} obs), floors {VOL_FLOOR} x expanding median and {VOL_FLOOR_ALL} x all-past std"},
        {"label": "native R scaling", "value": f"R-unit strategies: eq_native uses 1 R = {R_TO_CAPITAL:.1%} of capital (display convention)"},
        {"label": "thinning", "value": "equity / factor_returns / rolling rows are weekly (W-SUN) samples of daily series: ret = compounded week return, eq = end of week, dd_vm = worst daily drawdown in the week"},
    ]
    sizes = {
        "equity.json": write_json("equity.json", eq_rows, inputs),
        "metrics.json": write_json("metrics.json", met_rows, inputs),
        "factors.json": write_json("factors.json", fac_rows, inputs + [{"label": "factor_stats", "value": json.dumps(_js(fstats))}]),
        "factor_returns.json": write_json("factor_returns.json", fr_rows, inputs + [{"label": "factor_stats", "value": json.dumps(_js(fstats))}]),
        "corr.json": write_json("corr.json", corr_rows, inputs),
        "factor_corr.json": write_json("factor_corr.json", fcorr, inputs),
        "rolling.json": write_json("rolling.json", roll_rows, inputs),
        "notes.json": write_json("notes.json", notes, inputs),
    }
    print(json.dumps(sizes), flush=True)
    return {"sizes": sizes, "metrics": met_rows, "factors": fac_rows}


def extra_sh(r: pd.Series, m: np.ndarray) -> str:
    x = r[m].dropna().to_numpy()
    return f"{x.mean() / x.std(ddof=1) * math.sqrt(365):+.2f}" if len(x) > 30 and x.std() > 0 else "n/a"


def build_notes(cut: date, extra: dict, wk: dict) -> list[dict]:
    n = [
        {"topic": "selection", "text": (
            "Chosen from research/hypotheses_results.jsonl, hypotheses.yaml and research/reports: the strategies whose net-of-cost "
            "evidence is least bad. No strategy in the registry has a registered 'supports' verdict for net P&L in both segments that "
            "survives realistic costs; every pick is inconclusive, post hoc, or a reference. Spec A / B (WS16, FRAGILE-positive, paper "
            "sleeves), the VOLTF equal-weight 4h grid (the only bar size near break-even), the funding carry with a real hedge (CARRY-F "
            "selected cell, positive in-sample, flat in the holdout), and WKMMR's R* weekend MM (exploratory; holdout t 1.9, Holm 0.42) "
            "are the most defensible. XSEW H0 and XSEW-F2 are post-hoc picks the coordinator asked for; plain 30d XS momentum is a "
            "reference (registered null).")},
        {"topic": "exclusions", "text": (
            "Excluded: PAXG/USDC and IBIT/BTC ECM spreads (BLEND/PAIRSTRESS): the PAXG edge is a stale-thin-leg artefact (printed-only "
            "Sharpe -2.77) and IBIT has 83 days; H-C1 carry with a perfect hedge (superseded by CARRY-F's real-cost version); xs_v3/v4 "
            "networks (not reproducible point in time; their IC equals the low-vol ranking, LOWVOL factor stands in); NN / ML sleeves "
            "(vol forecasters, not P&L streams); XSEW's 198-name IX breadth book (survivors only, funding from 2026-04); the legacy "
            "trend_4h bracket (its holdout is crash-month shorts, not evidence); the 1h mean-reversion, positioning and calendar units "
            "(lose net of costs, PORT inventory).")},
        {"topic": "posthoc", "text": (
            "Post hoc: xsew_h0 (the best 1d aggregation chosen after seeing XSEW's results), xsew_f2 (TSMOM30 long-only, registered "
            "forward-only after the results; its +95%/yr holdout is mostly being flat during the 2026H2 drawdown). Their in-sample and "
            "holdout numbers are not confirmatory. WKMMR R* was selected on 14 in-sample weekends; F0 (no filter) is descriptive in its "
            "forward registration.")},
        {"topic": "segments", "text": (
            f"llm_in_sample = dates before {cut.isoformat()} (config research.knowledge_cutoff); clean_holdout = on/after. The holdout is "
            f"~165 days and was mostly a crypto drawdown (BTC regime R6/R8); every Sharpe there has a 95% band of about +-3.")},
        {"topic": "units", "text": (
            "Native units differ: spec A / B and the VOLTF grid are R per day summed over 23 perps (1 R = the stop distance plus the "
            f"cost budget); their eq_native uses 1 R = {R_TO_CAPITAL:.1%} of capital as a display convention. XSEW books, carry and the "
            "benchmarks are simple returns per unit of capital. WKMMR is weekly: the equal-weight mean over symbols of USD net / lot "
            "notional, booked on the Sunday, i.e. a return on the one-lot maximum gross per symbol; it earns ~1-2 USD per weekend for "
            "the whole ~97-book set at minimum lots. Compare strategies on the vol-matched (10% ex-ante) curves, Sharpe and factor "
            "loadings, not on native return levels.")},
        {"topic": "vol_matching", "text": (
            "eq_vm scales each day's return by 10%/sqrt(365) over the trailing 60-day realised vol ending the day before (>= 30 obs), "
            "floored at 0.25 x its expanding median and at 0.5 x the std of all past returns, so that a strategy that was flat for months "
            "(the carry gate) cannot be levered without bound when it switches on. Realised vol is close to, not exactly, 10%. Sparse "
            "or lumpy streams (carry, WKMMR, the exit-booked VOLTF grid) land further from target, and vol targeting itself changes "
            "their Sharpe (compare `sharpe` native vs `sharpe_vm`).")},
        {"topic": "booking", "text": (
            "Spec A / B are marked to market at every 00:00 UTC (costs and funding on the exit day). The VOLTF grid is booked on each "
            "closed trade's exit day (at-voltf gained an opt-in `attr: exit` manifest flag for this; VOLTF's own statistics are by entry "
            "day, which is not causal), so its daily series is lumpier and its contemporaneous factor betas are biased toward 0. XSEW "
            "books are daily close-to-close (01:00 UTC execution); carry on settlement days.")},
        {"topic": "costs", "text": (
            "As each study defined them. Trend (spec A/B, VOLTF): pegged maker entry 2.0 + 1.3 bp, taker exits 5.5 + 2.0 bp, gap-aware "
            "stops (VOLTF) / price fills (spec), funding charged. XSEW: taker 5.5 bp + tier slip 2/6/16 bp per unit traded, funding at "
            "every settlement. CARRY-F: real spot + perp fees, rebalancing and liquidation costs. WKMMR: maker 0 (2 bp for gold tokens), "
            "flatten at the close +- half spread + taker. Costs per strategy are in metrics.json (all-segment rows).")},
        {"topic": "factors", "text": (
            "Daily long/short factors on universe L (23 perps, >= 90 days of history), terciles: MKT = BTC; ALT = equal-weight minus BTC; "
            "XSMOM = 30-day (skip 1 day) winners minus losers; CARRY = low minus high trailing 7-day funding (returns net of funding); "
            "LOWVOL = low minus high trailing 60-day vol; LIQ = high minus low 30-day median turnover. Signals use only data that ended "
            "before the row's execution time. Factors are gross (no costs). Regressions use the vol-matched strategy returns, Newey-West "
            "SEs (10 daily lags, 2 weekly), alpha annualised in return at 10% vol. var_share = beta_i cov(f_i, y) / var(y); the shares sum "
            "to R^2 and can be negative. WKMMR is regressed on weekend (Sat + Sun) factor sums, weekly, and separately on MKT / GOLD "
            "(PAXGUSDT) / NDX (QQQUSDT perp, from 2026-05) because it trades TradFi perps.")},
        {"topic": "survivorship", "text": (
            "Universe L is today's 23 liquid perps, all still listed: the factors and the trend streams carry survivorship bias. XSEW's "
            "U_PIT is point in time on turnover but drawn from the same lake list (the other lake perps start 2026-11-05).")},
        {"topic": "dsr", "text": (
            "Deflated Sharpe uses the study's trial count (WS16 111, VOLTF 20 grid choices, XSEW 3,015, CARRY-F 8, WKMMR 12 ladders) and the "
            "null Sharpe variance 1/(T-1) because cross-trial dispersion is not stored; with the registry-wide count (~1,000+) every DSR "
            "would be about 0 (PORT).")},
        {"topic": "end_dates", "text": (
            f"Series end on {END.isoformat()} except carry (stream ends 2026-12-07; gate OFF since 2025-10-16) and WKMMR (last weekend "
            f"Fri {wk['weekly']['fri'].max()}, incl. forward weekend(s) {', '.join(wk['forward_weekends']) or 'none'}).")},
    ]
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["specs", "voltf", "build"])
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.cmd == "specs":
        build_specs()
    elif a.cmd == "voltf":
        build_voltf()
    else:
        build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
