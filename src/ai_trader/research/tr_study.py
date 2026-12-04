"""TR: trend following in the light of the regimes (stage 1: design and inventory only).

Registered before any outcome was computed: research/hypotheses_pending/TR.yaml (H-TR-1..), design note
research/reports/tr_design_2026-12-04.md, diary "TR design frozen". Research only: no orders, no venue calls.

Stage 1 (this file, `inventory`): descriptive data inventory that touches NO outcome (no returns after a decision point,
no trade P&L, no R). It counts what exists: lake coverage of every input the TR hypotheses need, bars per v0 cell / vol
state / episode on the 1h frames of universe L, and spec A (zoo_ew) entries per year / side / cell from the WS16 stream.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 2 --name tr -- \
        .venv/Scripts/python.exe -m ai_trader.research.tr_study inventory

Output: data/research/tr/inventory.json (small).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "tr"
AS_OF = datetime(2026, 12, 4, 0, 0, tzinfo=UTC)
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
UNIVERSE_L = (
    "BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
    "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT"
).split()


def _seg(ts: pl.Expr) -> pl.Expr:
    return pl.when(ts < pl.lit(CUTOFF)).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout"))


def coverage(lake) -> dict:
    """First / last / rows per symbol of every auxiliary input (plain aggregates on the parquet files, known_ts <= AS_OF;
    no values are summarised, only timestamps and counts)."""
    syms = list(UNIVERSE_L)
    out: dict = {}
    q = {
        "bars_1h": ("bars", "venue = 'bybit' AND price_type = 'last' AND freq = '1h'"),
        "funding": ("funding", "venue = 'bybit'"),
        "oi_1h": ("open_interest", "venue = 'bybit' AND interval = '1h'"),
        "oi_4h": ("open_interest", "venue = 'bybit' AND interval = '4h'"),
        "ls_ratio": ("ls_ratio", "venue = 'bybit'"),
        "liquidations": ("liquidations", "venue = 'bybit'"),
    }
    for key, (table, where) in q.items():
        if not lake.has_data(table):
            out[key] = "no data"
            continue
        sql = f"""SELECT symbol, count(*) AS rows, min(event_ts)::VARCHAR AS first, max(event_ts)::VARCHAR AS last,
                         count(DISTINCT CAST(event_ts AS DATE)) AS days
                  FROM read_parquet('{lake._glob(table)}', hive_partitioning = true, union_by_name = true)
                  WHERE {where} AND known_ts <= ? AND symbol IN (SELECT unnest(?)) GROUP BY symbol ORDER BY symbol"""
        try:
            out[key] = pl.from_arrow(lake.con.sql(sql, params=[AS_OF, syms]).to_arrow_table()).to_dicts()
        except Exception as e:  # noqa: BLE001 - descriptive only
            out[key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    sql = f"""SELECT series_id, entity, count(*) AS rows, min(event_ts)::VARCHAR AS first, max(event_ts)::VARCHAR AS last
              FROM read_parquet('{lake._glob("alt_series")}', hive_partitioning = true, union_by_name = true)
              WHERE source IN ('deribit', 'alternative_me') AND known_ts <= ? GROUP BY series_id, entity ORDER BY series_id, entity"""
    out["alt_series_deribit_fng"] = pl.from_arrow(lake.con.sql(sql, params=[AS_OF]).to_arrow_table()).to_dicts()
    return out


def v0_counts(lake) -> dict:
    """Bars, episodes and median episode length per v0 cell / vol state / dir state on the 1h frames (labels only)."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    rows = []
    for s in UNIVERSE_L:
        f = market_frame(s, "1h", AS_OF, lake=lake, funding=False, oi=False)
        if f.height < 500:
            continue
        lab = label(f.select("event_ts", "close_ts", "close", "sigma_next")).select("event_ts", "cell", "dir_state", "vol_state")
        rows.append(lab.with_columns(pl.lit(s).alias("symbol")))
    p = pl.concat(rows).drop_nulls("cell").with_columns(_seg(pl.col("event_ts")).alias("seg"))
    out: dict = {}
    for col in ("cell", "vol_state", "dir_state"):
        ep = p.with_columns((pl.col(col) != pl.col(col).shift(1).over("symbol")).fill_null(True).cum_sum().over("symbol").alias("_ep"))
        g = ep.group_by("seg", col).agg(pl.len().alias("bars"), pl.col("_ep").n_unique().alias("episodes"))
        lens = ep.group_by("seg", col, "symbol", "_ep").agg(pl.len().alias("n")).group_by("seg", col).agg(pl.col("n").median().alias("median_episode_bars"))
        out[col] = g.join(lens, on=["seg", col]).sort("seg", col).to_dicts()
    out["symbols"] = p["symbol"].n_unique()
    return out


def spec_a_entries() -> dict:
    """WS16 zoo_ew (spec A, base execution) entries per year / segment / side / 1h v0 cell at entry. No exits, no R."""
    files = sorted((ROOT / "data" / "research" / "ws16" / "trades").glob("*.parquet"))
    t = pl.concat([pl.read_parquet(f, columns=["variant", "symbol", "side", "entry_ts", "cell", "seg", "exec", "s_entry", "entry_hour", "weekend"])
                   for f in files])
    t = t.filter((pl.col("variant") == "zoo_ew") & (pl.col("exec") == "base"))
    t = t.with_columns(pl.col("entry_ts").dt.year().alias("year"), pl.col("s_entry").abs().alias("abs_s"))
    q = t["abs_s"].quantile(0.333), t["abs_s"].quantile(0.667)
    return {
        "source": "data/research/ws16/trades (zoo_ew, exec base; as_of 2026-11-26T23:00Z)",
        "n": t.height,
        "first_entry": str(t["entry_ts"].min()), "last_entry": str(t["entry_ts"].max()),
        "by_year_seg": t.group_by("year", "seg").agg(pl.len().alias("n")).sort("year", "seg").to_dicts(),
        "by_seg_side": t.group_by("seg", "side").agg(pl.len().alias("n")).sort("seg", "side").to_dicts(),
        "by_seg_cell": t.group_by("seg", "cell").agg(pl.len().alias("n")).sort("seg", "cell").to_dicts(),
        "by_seg_symbol_count": t.group_by("seg").agg(pl.col("symbol").n_unique().alias("symbols")).to_dicts(),
        "abs_s_entry_terciles_pooled": [float(q[0]), float(q[1])],
        "by_seg_weekend": t.group_by("seg", "weekend").agg(pl.len().alias("n")).sort("seg", "weekend").to_dicts(),
        "by_seg_entry_hour": t.group_by("seg", "entry_hour").agg(pl.len().alias("n")).sort("seg", "entry_hour").to_dicts(),
    }


def ws07_fits() -> dict:
    out = {}
    for f in sorted((ROOT / "data" / "research" / "ws07" / "fits").glob("*.parquet")):
        d = pl.read_parquet(f, columns=["symbol", "date", "oos"])
        o = d.filter(pl.col("oos"))
        out[f.stem] = {"rows": d.height, "oos_rows": o.height, "symbols": d["symbol"].n_unique(),
                       "oos_first": str(o["date"].min()) if o.height else None, "oos_last": str(o["date"].max()) if o.height else None,
                       "oos_holdout_days": int(o.filter(pl.col("date") >= date(2026, 7, 1))["date"].n_unique()) if o.height else 0}
    return out


# ====================================================================== STAGE 2: build (per symbol, no statistics)
TMP = OUT / "tmp"
RES = OUT / "out"
SEED = 20261204
NB = 4000
H4 = 4 * 3_600_000
DAY = 86_400_000
COST = 7.5e-4
LEGS = {"fast": (1, 2, 3, 5), "medium": (10, 14, 20, 30), "slow": (60, 90, 120)}
CUT_MS = int(CUTOFF.timestamp() * 1000)
END_DAY = (int(AS_OF.timestamp() * 1000) - 1) // DAY       # last complete UTC day (2026-12-03)


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def run_age(x) -> np.ndarray:
    """Bars since the value last changed (0 on the bar of a change)."""
    x = list(x)
    age = np.zeros(len(x), dtype=np.int64)
    for i in range(1, len(x)):
        age[i] = age[i - 1] + 1 if x[i] == x[i - 1] else 0
    return age


def leg_signal(f4: pl.DataFrame, days: tuple[int, ...]) -> np.ndarray:
    """Mean of tanh(z_k) of vol-scaled TSMOM over k days (trend_zoo construction); NaN until every k is warm."""
    from ai_trader.strategies.trend import arr
    from ai_trader.strategies.trend_zoo import _filter_z, tsmom_weights

    c, sg = arr(f4, "close"), arr(f4, "sigma_next")
    return np.mean(np.vstack([np.tanh(_filter_z(c, sg, tsmom_weights(6 * d))) for d in days]), axis=0)


def walk_x(sig: np.ndarray, b, *, theta: float = 0.3, stop_k: float = 4.0, delay: int = 0, block: np.ndarray | None = None) -> list[dict]:
    """trend_spec.walk for the base zoo_ew Spec (peg, sigma stop, signal-flat exit, no re-entry after a stop until s is flat
    or flips) plus an entry delay of `delay` 4h bars (taken at the close of t+delay only if s still has the side and
    |s| >= theta there) and an entry mask `block` (True = no entry at that close). delay 0 / block None == trend_spec.walk."""
    from ai_trader.research import stress as S

    path = b.path
    n = len(sig)
    a = np.r_[np.searchsorted(path.ts, b.close_ms, side="left"), len(path)]
    sig = np.nan_to_num(np.asarray(sig, dtype=float))
    out: list[dict] = []
    pos, entry, stop, stop0, ets, ebar, et, s_e = 0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0
    armed, stopped_side, pend = True, 0, None

    def close_trade(x: float, xms: int, why: str, gap: bool = False) -> None:
        out.append({"side": pos, "entry_ms": ets, "exit_ms": xms, "entry": entry, "stop": stop0, "exit": x, "why": why, "gap": gap,
                    "kind": "peg", "ev": float("nan"), "s_entry": s_e, "entry_hour": int(b.hour[et]) if et < len(b.hour) else -1,
                    "peg_filled": -1})

    for t in range(n - 1):
        st = sig[t]
        if pos != 0 and st * pos <= 0.0:
            x = float(b.close[t])
            if np.isfinite(x):
                close_trade(x, int(b.close_ms[t]), "signal")
            pos = 0
        if not armed and st * stopped_side <= 0:
            armed = True
        ok = bool(np.isfinite(b.sigma[t]) and b.sigma[t] > 0)
        side, go = 0, False
        if pend is not None and t == pend[1]:
            ps, pend = pend[0], None
            if pos == 0 and armed and st * ps >= theta and ok and (block is None or not block[t]):
                side, go = ps, True
        if not go and pos == 0 and armed and pend is None and abs(st) >= theta and ok and (block is None or not block[t]):
            if delay == 0:
                side, go = (1 if st > 0 else -1), True
            else:
                pend = (1 if st > 0 else -1, t + delay)
        if go:
            e = float(b.close[t])
            if np.isfinite(e) and e > 0:
                pos, entry, ets, ebar, et, s_e = side, e, int(b.close_ms[t]), int(a[t]), t, float(abs(st))
                stop = stop0 = e * math.exp(-pos * stop_k * float(b.sigma[t]))
        if pos != 0:
            for i in range(max(int(a[t]), ebar), int(a[t + 1])):
                if (pos > 0 and path.lo[i] <= stop) or (pos < 0 and path.h[i] >= stop):
                    x, xms, gap = S._stop_fill(path, i, pos, stop, "price")
                    close_trade(x, xms, "stop", gap)
                    armed, stopped_side, pos = False, pos, 0
                    break
    if pos != 0 and len(path):
        close_trade(float(path.c[-1]), int(path.ts[-1] + path.bar_min * 60_000), "end")
    return out


def prep(sym: str) -> dict | None:
    """Everything one symbol needs: 1h ctx (v0 labels, funding, OI 4h), 4h grid from complete 1h groups, zoo signals, Bars."""
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    ctx = S.load_ctx(sym, AS_OF, need_rb=False)
    if ctx is None:
        return None
    f1 = ctx.f1
    f4 = S._agg_frame(f1, 4)
    zs = TS.zoo_signals(f4)
    M = np.vstack(list(zs.values()))
    s = np.clip(M.mean(axis=0), -1, 1)                       # == trend_zoo.ensemble == trend_spec zoo_ew
    cms = _ms(f4["close_ts"])
    c1 = _ms(f1["close_ts"])
    j = np.searchsorted(c1, cms, side="right") - 1           # the 1h row closing at (or last before) each 4h close
    j = np.clip(j, 0, len(c1) - 1)
    cell1 = f1["cell"].to_list()
    age1 = run_age(cell1)
    g = {
        "cell": np.array([cell1[k] for k in j], dtype=object),
        "dir": np.array(f1["dir_state"].to_list(), dtype=object)[j],
        "vol": np.array(f1["vol_state"].to_list(), dtype=object)[j],
        "ep_age": age1[j].astype(float),
    }
    oi = f1["open_interest"].cast(pl.Float64).fill_null(float("nan")).to_numpy() if "open_interest" in f1.columns else np.full(len(c1), np.nan)
    jl = np.clip(np.searchsorted(c1, cms - 72 * 3_600_000, side="right") - 1, 0, len(c1) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g["d_oi"] = np.where((c1[j] == cms) & (c1[jl] == cms - 72 * 3_600_000), np.log(oi[j]) - np.log(oi[jl]), np.nan)
    bars = TS.make_bars(f4, f1, ctx.path, None)
    return {"ctx": ctx, "f4": f4, "M": M, "s": s, "cms": cms, "g": g, "bars": bars}


def build_symbol(sym: str) -> dict:
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS
    from ai_trader.storage.lake import Lake
    from ai_trader.strategies.trend_zoo import lookback_bars

    P = prep(sym)
    if P is None:
        return {"symbol": sym, "skipped": True}
    f4, s, cms, g, M = P["f4"], P["s"], P["cms"], P["g"], P["M"]
    n = len(s)
    ret = f4["ret"].to_numpy().astype(float)
    sg = f4["sigma_next"].to_numpy().astype(float)
    nxt_ok = np.r_[np.diff(cms) == H4, False]
    ret1 = np.r_[ret[1:], np.nan]
    with np.errstate(divide="ignore", invalid="ignore"):
        z1 = np.where(nxt_ok, ret1 / sg, np.nan)
        s_prev = np.r_[np.nan, s[:-1]]
        y = s * z1 - COST * np.abs(s - s_prev) / sg
        legs = {k: leg_signal(f4, d) for k, d in LEGS.items()}
        ly = {k: v * z1 - COST * np.abs(v - np.r_[np.nan, v[:-1]]) / sg for k, v in legs.items()}
        sbar = pl.Series(sg).rolling_mean(2190, min_samples=2190).to_numpy()
        y_u = s * np.where(nxt_ok, ret1, np.nan) / sbar - COST * np.abs(s - s_prev) / sbar
    y_same = np.r_[np.nan, y[:-1]]
    warm = np.arange(n) >= lookback_bars(6)
    common = warm & np.all(np.vstack([np.isfinite(v) for v in legs.values()]), axis=0)
    keep = warm & (s != 0) & np.isfinite(y) & np.isfinite(sg) & (sg > 0)
    sig_age = run_age(np.sign(s)).astype(float)
    disp = M.std(axis=0)
    seg_is = cms < CUT_MS
    d_oi = g["d_oi"]
    sd_oi = float(np.nanstd(d_oi[warm & seg_is], ddof=1)) if np.isfinite(d_oi[warm & seg_is]).sum() > 30 else float("nan")
    panel = pl.DataFrame({
        "symbol": sym, "t_ms": cms, "day1": (cms + H4 - 1) // DAY, "s": s, "z1": z1, "y": y, "y_same": y_same,
        "cell": g["cell"].tolist(), "dir": g["dir"].tolist(), "vol": g["vol"].tolist(), "ep_age": g["ep_age"], "sig_age": sig_age, "disp": disp,
        "y_fast": ly["fast"], "y_medium": ly["medium"], "y_slow": ly["slow"], "common": common, "y_u": y_u,
    }, strict=False).filter(pl.Series(keep))
    TMP.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(TMP / f"panel_{sym}.parquet", compression="zstd")

    # trades
    bars = P["bars"]
    base = TS.walk(s, bars, TS.Spec("zoo_ew"))
    chk = walk_x(s, bars)
    same = len(chk) == len(base) and all(
        (a_["entry_ms"], a_["exit_ms"], a_["why"], round(a_["exit"], 10)) == (b_["entry_ms"], b_["exit_ms"], b_["why"], round(b_["exit"], 10))
        for a_, b_ in zip(base, chk, strict=False))
    runs = {"base": base, "stop10": TS.walk(s, bars, TS.Spec("zoo_ew_stop10", stop_k=10.0)),
            "delay1": walk_x(s, bars, delay=1), "delay2": walk_x(s, bars, delay=2)}
    fr = Lake().read_asof("funding", AS_OF, symbols=[sym], filters={"venue": "bybit"}, columns=["event_ts", "rate", "known_ts"])
    fr = fr.sort("event_ts")
    f_ev, f_kn, f_rt = _ms(fr["event_ts"]), _ms(fr["known_ts"]), fr["rate"].cast(pl.Float64).to_numpy()
    frames = []
    for name, tr in runs.items():
        df = TS.trades_frame(tr, P["ctx"], name, "base")
        if df.height == 0:
            continue
        ems = _ms(df["entry_ts"])
        ti = np.clip(np.searchsorted(cms, ems, side="left"), 0, n - 1)
        fx = np.full(df.height, np.nan)
        for k_, e in enumerate(ems):
            kn = f_kn <= e
            r3 = f_rt[kn & (f_ev > e - 3 * DAY)]
            r90 = f_rt[kn & (f_ev > e - 90 * DAY)]
            if len(r3) and len(r90) >= 10:
                fx[k_] = float(np.mean(r3) - np.median(r90))
        df = df.with_columns(
            pl.Series("t_idx_ok", cms[ti] == ems), pl.Series("vol_e", g["vol"][ti].tolist(), dtype=pl.Utf8),
            pl.Series("ep_age_e", g["ep_age"][ti]), pl.Series("fund_x", fx * df["side"].to_numpy().astype(float)),
            pl.Series("oi_x", d_oi[ti] / sd_oi if np.isfinite(sd_oi) and sd_oi > 0 else np.full(df.height, np.nan)),
        )
        frames.append(df)
    pl.concat(frames, how="vertical_relaxed").write_parquet(TMP / f"trades_{sym}.parquet", compression="zstd")
    if sym == "BTCUSDT":
        f1 = P["ctx"].f1
        bd = f1.filter(pl.col("close_ts").dt.hour() == 0).select(
            ((pl.col("close_ts").dt.epoch("ms")) // DAY).alias("day"), pl.col("close").alias("btc_close"), pl.col("vol_state").alias("btc_vol"))
        bd.write_parquet(TMP / "btc_daily.parquet")
    return {"symbol": sym, "panel_rows": panel.height, "walk_x_matches_walk": bool(same), "n_base": len(base)}


def build_dvol() -> dict:
    """BTC DVOL percentile within its trailing 365 days (hourly prints known at t), at every 4h close from 2021."""
    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("alt_series", AS_OF, filters={"source": "deribit", "series_id": "dvol_close", "entity": "BTC"},
                         columns=["event_ts", "value", "known_ts"]).drop_nulls("value").sort("known_ts")
    kn, v = _ms(d["known_ts"]), d["value"].to_numpy().astype(float)
    ev = _ms(d["event_ts"])
    t0 = (int(kn[0]) // H4 + 1) * H4
    grid = np.arange(t0, int(AS_OF.timestamp() * 1000) + 1, H4, dtype=np.int64)
    j = np.searchsorted(kn, grid, side="right") - 1
    pct = np.full(len(grid), np.nan)
    for i, (t, k) in enumerate(zip(grid, j, strict=True)):
        if k < 0:
            continue
        lo = np.searchsorted(ev, t - 365 * DAY, side="right")
        if ev[lo] > t - 365 * DAY + 3 * 3_600_000 or k - lo < 8000:      # require a full trailing year of prints
            continue
        w = v[lo:k + 1]
        pct[i] = float(np.mean(w <= v[k]))
    TMP.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"t_ms": grid, "dvol_pct": pct}).write_parquet(TMP / "dvol.parquet")
    return {"rows": len(grid), "first_pct": str(datetime.fromtimestamp(grid[np.isfinite(pct)][0] / 1000, UTC)) if np.isfinite(pct).any() else None}


# ====================================================================== STAGE 2: statistics helpers
def boot_stat(A: np.ndarray, stat, block: float, seed: int = SEED, nb: int = NB, chunk: int = 250) -> dict:
    """Stationary bootstrap of days (rows of A = per-day sufficient statistics; mean block `block` days). theta = stat(sum
    of A over the days). One-sided centred p-values and one-sided 95% bounds, as tf_retest.mean_test."""
    from ai_trader.research.tf_retest import boot_idx

    A = np.asarray(A, float)
    n = len(A)
    th = float(stat(A.sum(axis=0)[None, :])[0])
    if n < 10 or not np.isfinite(th):
        return {"est": th, "n_days": n, "p_gt": float("nan"), "p_lt": float("nan"), "lo95": float("nan"), "hi95": float("nan")}
    rng = np.random.default_rng(seed)
    out = []
    for k in range(0, nb, chunk):
        idx = boot_idx(n, block, rng, nb=min(chunk, nb - k))
        out.append(stat(A[idx].sum(axis=1)))
    tb = np.concatenate(out)
    tb = tb[np.isfinite(tb)]
    d = tb - th
    return {"est": th, "n_days": n, "B": len(tb), "block": block,
            "p_gt": float((np.sum(d >= th) + 1) / (len(d) + 1)), "p_lt": float((np.sum(d <= th) + 1) / (len(d) + 1)),
            "lo95": float(th - np.quantile(d, 0.95)), "hi95": float(th - np.quantile(d, 0.05))}


def mean_boot(x: np.ndarray, block: float = 10.0) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    r = boot_stat(np.c_[x, np.ones(len(x))], lambda S_: S_[:, 0] / S_[:, 1], block)
    from ai_trader.research.tf_retest import nw_t

    r.update({"nw_t": nw_t(x) if len(x) > 20 else float("nan"), "sharpe": float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")})
    return r


def ratio_stat(S_: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return S_[:, 1] / S_[:, 0]


def slope_stat(S_: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, sxy = (S_[:, i] for i in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def day_grid(day: np.ndarray, cols: list[np.ndarray], lo: int, hi: int) -> np.ndarray:
    """Per-day sums of `cols` over days lo..hi inclusive (days without rows = 0)."""
    m = (day >= lo) & (day <= hi)
    out = np.zeros((hi - lo + 1, len(cols)))
    for k, c in enumerate(cols):
        np.add.at(out[:, k], (day[m] - lo).astype(np.int64), np.asarray(c, float)[m])
    return out


def dk_ols(y: np.ndarray, X: np.ndarray, tid: np.ndarray, lag: int) -> dict:
    """Pooled OLS with Driscoll-Kraay (Bartlett, `lag` time units) covariance; time ids = tid."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, tid = y[ok], X[ok], tid[ok]
    keep = np.any(X != 0, axis=0)
    X = X[:, keep]
    o = np.argsort(tid, kind="stable")
    y, X, tid = y[o], X[o], tid[o]
    XtX = X.T @ X
    Bi = np.linalg.pinv(XtX)
    b = Bi @ (X.T @ y)
    u = y - X @ b
    _, st = np.unique(tid, return_index=True)
    H = np.add.reduceat(X * u[:, None], st, axis=0)
    Sm = H.T @ H
    for k in range(1, lag + 1):
        G = H[k:].T @ H[:-k]
        Sm += (1 - k / (lag + 1)) * (G + G.T)
    V = Bi @ Sm @ Bi
    bf = np.full(len(keep), np.nan)
    bf[keep] = b
    Vf = np.full((len(keep), len(keep)), np.nan)
    Vf[np.ix_(keep, keep)] = V
    return {"b": bf, "V": Vf, "n": int(len(y)), "T": int(len(st))}


def contrast(r: dict, c: np.ndarray) -> dict:
    from scipy.stats import norm

    c = np.asarray(c, float)
    nz = c != 0
    est = float(c[nz] @ r["b"][nz])
    se = float(math.sqrt(max(c[nz] @ r["V"][np.ix_(nz, nz)] @ c[nz], 0.0)))
    t = est / se if se > 0 else float("nan")
    return {"est": est, "se": se, "t": t, "p_gt": float(1 - norm.cdf(t)), "p_lt": float(norm.cdf(t)),
            "lo95": est - 1.645 * se, "hi95": est + 1.645 * se, "n": r["n"], "T": r["T"]}


def fe_design(df: pl.DataFrame, extras: dict[str, np.ndarray], *, k_fe: bool = True, sym_fe: bool = True, intercept: bool = False) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    if k_fe:
        kc = df["kc"].to_numpy()
        for c in range(6):
            cols.append((kc == c).astype(float))
            names.append(f"K{c}")
    if sym_fe:
        syms = sorted(df["symbol"].unique().to_list())
        sv = df["symbol"].to_numpy()
        for s_ in (syms[1:] if (k_fe or intercept) else syms):
            cols.append((sv == s_).astype(float))
            names.append(f"S:{s_}")
    if intercept:
        cols.append(np.ones(df.height))
        names.append("const")
    for k, v in extras.items():
        cols.append(np.asarray(v, float))
        names.append(k)
    return np.column_stack(cols), names


def panel_test(df: pl.DataFrame, extras_fn, c_fn, *, yname: str = "y", tcol: str = "tid", lag: int = 18, k_fe: bool = True,
               sym_fe: bool = True, intercept: bool = False) -> dict:
    ex = extras_fn(df)
    X, names = fe_design(df, ex, k_fe=k_fe, sym_fe=sym_fe, intercept=intercept)
    r = dk_ols(df[yname].to_numpy().astype(float), X, df[tcol].to_numpy(), lag)
    c = np.zeros(len(names))
    for k, w in c_fn.items():
        c[names.index(k)] = w
    out = contrast(r, c)
    out["coefs"] = {k: float(r["b"][names.index(k)]) for k in ex}
    return out


# ====================================================================== STAGE 2: loading, trades, gates
SEGS = ("llm_in_sample", "clean_holdout")
CUT_DAY = CUT_MS // DAY
FAMILIES = {"tr_reg": [f"H-TR-{i}" for i in range(1, 7)], "tr_fac": [f"H-TR-{i}" for i in range(7, 18)],
            "tr_bias": [f"H-TR-{i}" for i in range(18, 26)]}
DIRECTION = {h: ">" for f in FAMILIES.values() for h in f} | {"H-TR-5": "<", "H-TR-18": "<", "H-TR-20": "<", "H-TR-23": "<"}
DATA = ("lake Bybit 1h (as_of 2026-12-04 00:00 UTC; 4h = complete groups of four 1h bars), v0 labels on 1h, lake funding + OI 4h + "
        "Deribit DVOL BTC; WS07 ghmm3 oos labels; universe L (23)")


def seg_of_day(d) -> np.ndarray:
    return np.where(np.asarray(d) < CUT_DAY, "llm_in_sample", "clean_holdout")


def load_panel() -> pl.DataFrame:
    p = pl.concat([pl.read_parquet(f) for f in sorted(TMP.glob("panel_*.parquet"))], how="vertical_relaxed")
    return p.with_columns(pl.when(pl.col("t_ms") < CUT_MS).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("seg"),
                          (pl.col("t_ms") // H4).alias("tid"), pl.col("s").abs().alias("abs_s"))


def load_trades() -> pl.DataFrame:
    from ai_trader.research import stress as S

    t = pl.concat([pl.read_parquet(f) for f in sorted(TMP.glob("trades_*.parquet"))], how="vertical_relaxed")
    t = t.filter(pl.col("why") != "end")                                          # closed trades only
    c_in, c_out = S.leg_costs(t["kind"].to_numpy(), t["why"].to_numpy(), t["tier"].to_numpy(), S.Costs())
    e, st, x, sd = (t[k].to_numpy().astype(float) for k in ("entry", "stop", "exit", "side"))
    den = np.abs(e - st) + e * S.base_budget(t["kind"].to_numpy())
    f = np.nan_to_num(t["funding"].cast(pl.Float64).fill_null(float("nan")).to_numpy())
    sig_e = np.abs(np.log(e / st)) / np.where(t["variant"] == "stop10", 10.0, 4.0)
    return t.with_columns(
        pl.Series("R", S.r_net(t)), pl.Series("R_xf", S.r_net(t, funding=False)), pl.Series("fund_R", f * e / den),
        pl.Series("pnl_sig", (sd * (x - e) - c_in * e - c_out * x - f * e) / (e * sig_e)),
        (pl.col("entry_ts").dt.epoch("ms") // DAY).alias("eday"), (pl.col("exit_ts").dt.epoch("ms") // DAY).alias("xday"),
    )


def trade_block(t: pl.DataFrame) -> float:
    b = t.filter(pl.col("variant") == "base")
    h = ((b["exit_ts"] - b["entry_ts"]).dt.total_seconds().to_numpy() / 86400.0)
    return float(max(10.0, np.quantile(h, 0.9)))


def seg_days(seg: str, first_day: int) -> tuple[int, int]:
    return (first_day, CUT_DAY - 1) if seg == "llm_in_sample" else (CUT_DAY, END_DAY)


def ghmm_labels() -> pl.DataFrame:
    g = pl.read_parquet(ROOT / "data" / "research" / "ws07" / "fits" / "ghmm3.parquet", columns=["symbol", "date", "oos", "label"])
    g = g.filter(pl.col("oos") & (pl.col("label") >= 0)).select("symbol", (pl.col("date").cast(pl.Datetime("ms")).dt.epoch("ms") // DAY).alias("day"),
                                                                pl.col("label").cast(pl.Int64).alias("hmm"))
    return g.unique(["symbol", "day"], keep="last")


def gate_buckets(t: pl.DataFrame, gm: pl.DataFrame, med_age: float) -> pl.DataFrame:
    """Bucket of each trade under G1..G4 (strings; None = no label = pass)."""
    t = t.join(gm.rename({"day": "eday"}), on=["symbol", "eday"], how="left")
    return t.with_columns(
        pl.col("vol_e").alias("G1"), pl.col("cell").alias("G2"), pl.col("hmm").cast(pl.Utf8).alias("G3"),
        pl.when(pl.col("ep_age_e") > med_age).then(pl.lit("above")).otherwise(pl.lit("below")).alias("G4"),
    )


def gates_choose() -> dict:
    """In-sample only: blocked buckets per gate (shrunk mean net R <= 0, w = n / (n + 50) toward the pooled in-sample mean)."""
    t = load_trades().filter(pl.col("variant") == "base")
    gm = ghmm_labels()
    tis = t.filter(pl.col("seg") == "llm_in_sample")
    med_age = float(tis["ep_age_e"].median())
    tis = gate_buckets(tis, gm, med_age)
    pooled = float(tis["R"].mean())
    out = {"median_ep_age_is": med_age, "pooled_is_mean_R": pooled, "gates": {}}
    for G in ("G1", "G2", "G3", "G4"):
        st = tis.filter(pl.col(G).is_not_null()).group_by(G).agg(pl.len().alias("n"), pl.col("R").mean().alias("m")).sort(G)
        rows = []
        for r in st.iter_rows(named=True):
            w = r["n"] / (r["n"] + 50)
            rows.append({"bucket": r[G], "n": r["n"], "mean": r["m"], "shrunk": w * r["m"] + (1 - w) * pooled})
        out["gates"][G] = {"buckets": rows, "blocked": [r["bucket"] for r in rows if r["shrunk"] <= 0]}
    return out


def gates_walk(spec: dict) -> None:
    """Re-walk spec A per symbol with each gate's blocked buckets as an entry mask (re-entry rules apply)."""
    from ai_trader.research import trend_spec as TS

    gm = ghmm_labels()
    for sym in UNIVERSE_L:
        P = prep(sym)
        if P is None:
            continue
        g, cms = P["g"], P["cms"]
        hm = dict(zip(*gm.filter(pl.col("symbol") == sym).select("day", "hmm").to_dict(as_series=False).values(), strict=True))
        bars_day = (cms // DAY).tolist()
        bk = {
            "G1": np.array([v if v is not None else None for v in g["vol"]], dtype=object),
            "G2": g["cell"],
            "G3": np.array([str(hm[d]) if d in hm else None for d in bars_day], dtype=object),
            "G4": np.where(g["ep_age"] > spec["median_ep_age_is"], "above", "below").astype(object),
        }
        frames = []
        for G, info in spec["gates"].items():
            blocked = set(info["blocked"])
            if not blocked:
                continue
            block = np.array([b_ is not None and b_ in blocked for b_ in bk[G]], dtype=bool)
            df = TS.trades_frame(walk_x(P["s"], P["bars"], block=block), P["ctx"], f"gate_{G}", "base")
            if df.height:
                frames.append(df)
        if frames:
            pl.concat(frames, how="vertical_relaxed").write_parquet(TMP / f"gates_{sym}.parquet", compression="zstd")
        del P


# ====================================================================== STAGE 2: the registered tests
def _day_factor(p: pl.DataFrame, col: str) -> pl.DataFrame:
    """F_d = mean over symbols live on day d of the symbol's sum of `col` over bars whose return ends in d."""
    return (p.group_by("symbol", "day1").agg(pl.col(col).sum().alias("Y")).group_by("day1").agg(pl.col("Y").mean().alias("F"))
            .sort("day1"))


def _seg_series(F: pl.DataFrame, seg: str, col: str = "F") -> np.ndarray:
    d = F["day1"].to_numpy()
    m = (d < CUT_DAY) if seg == "llm_in_sample" else ((d >= CUT_DAY) & (d <= END_DAY))
    return F[col].to_numpy()[m]


def _paired(a: pl.DataFrame, b: pl.DataFrame, seg: str, sd: tuple[float, float] | None = None) -> np.ndarray:
    j = a.join(b, on="day1", how="inner", suffix="_b")
    x, y = _seg_series(j, seg, "F"), _seg_series(j, seg, "F_b")
    if sd is not None:
        x, y = x / sd[0], y / sd[1]
    return x - y


def _trade_daily(t: pl.DataFrame, seg: str, col: str, lo_is: int, daycol: str = "eday") -> np.ndarray:
    """Per-day sum of `col` by `daycol` over the segment's full day span (zeros on days without trades)."""
    lo, hi = (lo_is, CUT_DAY - 1) if seg == "llm_in_sample" else (CUT_DAY, END_DAY)
    s_ = t.filter(pl.col("seg") == seg)
    return day_grid(s_[daycol].to_numpy(), [s_[col].to_numpy()], lo, hi)[:, 0]


def run_tests() -> tuple[dict, dict]:
    """All 25 registered tests; returns (results[hid][seg] = stats dict, descriptive outputs)."""
    from ai_trader.research.tf_retest import nw_ols

    P = load_panel()
    T = load_trades()
    blk_tr = trade_block(T)
    R: dict[str, dict] = {h: {} for f in FAMILIES.values() for h in f}
    D: dict = {"trade_block_days": blk_tr}
    pis = P.filter(pl.col("seg") == "llm_in_sample")
    q1, q2 = (float(pis["abs_s"].quantile(0.3333333)), float(pis["abs_s"].quantile(0.6666667)))
    dq1, dq2 = (float(pis["disp"].quantile(0.3333333)), float(pis["disp"].quantile(0.6666667)))
    D["K_cuts_abs_s"], D["disp_cuts"] = [q1, q2], [dq1, dq2]
    P = P.with_columns(
        (pl.when(pl.col("abs_s") <= q1).then(0).when(pl.col("abs_s") <= q2).then(1).otherwise(2) * 2 + (pl.col("s") > 0).cast(pl.Int32)).alias("kc"),
        pl.when(pl.col("disp") <= dq1).then(pl.lit("low")).when(pl.col("disp") <= dq2).then(pl.lit("mid")).otherwise(pl.lit("high")).alias("disp_b"),
        (((pl.col("s") > 0) & (pl.col("dir") == "up")) | ((pl.col("s") < 0) & (pl.col("dir") == "down"))).alias("aligned"),
        (((pl.col("s") > 0) & (pl.col("dir") == "down")) | ((pl.col("s") < 0) & (pl.col("dir") == "up"))).alias("counter"),
    )
    dv = pl.read_parquet(TMP / "dvol.parquet")
    P = P.join(dv, on="t_ms", how="left")
    segs = {sg: P.filter(pl.col("seg") == sg) for sg in SEGS}

    def f64(df, expr):
        return df.select(expr.cast(pl.Float64)).to_series().to_numpy()

    for sg, p in segs.items():
        # H-TR-1 vol axis
        q = p.filter(pl.col("vol").is_not_null())
        R["H-TR-1"][sg] = panel_test(q, lambda d: {"high": f64(d, pl.col("vol") == "high"), "low": f64(d, pl.col("vol") == "low")}, {"high": 1, "low": -1})
        # H-TR-2 alignment
        q = p.filter(pl.col("dir").is_not_null())
        R["H-TR-2"][sg] = panel_test(q, lambda d: {"aligned": f64(d, pl.col("aligned")), "counter": f64(d, pl.col("counter"))}, {"aligned": 1})
        # H-TR-5 episode age on aligned bars
        q = p.filter(pl.col("aligned") & pl.col("cell").is_not_null())
        R["H-TR-5"][sg] = panel_test(q, lambda d: {"log_age": np.log1p(d["ep_age"].to_numpy())}, {"log_age": 1})
        # H-TR-18 signal age
        R["H-TR-18"][sg] = panel_test(p, lambda d: {"log_sig_age": np.log1p(d["sig_age"].to_numpy())}, {"log_sig_age": 1})
        # H-TR-22 DVOL
        q = p.filter(pl.col("dvol_pct").is_not_null() & pl.col("dvol_pct").is_not_nan())
        R["H-TR-22"][sg] = panel_test(q, lambda d: {"upper": f64(d, pl.col("dvol_pct") > 2 / 3), "lower": f64(d, pl.col("dvol_pct") < 1 / 3)},
                                      {"upper": 1, "lower": -1})
        # H-TR-24 dispersion
        R["H-TR-24"][sg] = panel_test(p, lambda d: {"low": f64(d, pl.col("disp_b") == "low"), "high": f64(d, pl.col("disp_b") == "high")},
                                      {"low": 1, "high": -1})
        # H-TR-10 own predictability: z1 on s, symbol FE
        R["H-TR-10"][sg] = panel_test(p, lambda d: {"s": d["s"].to_numpy()}, {"s": 1}, yname="z1", k_fe=False)
        # H-TR-12 BTC cross-serial
        btc = p.filter(pl.col("symbol") == "BTCUSDT").select("t_ms", pl.col("s").alias("s_btc"))
        q = p.filter(pl.col("symbol") != "BTCUSDT").join(btc, on="t_ms", how="inner")
        R["H-TR-12"][sg] = panel_test(q, lambda d: {"s": d["s"].to_numpy(), "s_btc": d["s_btc"].to_numpy()}, {"s_btc": 1}, yname="z1", k_fe=False)

    # H-TR-3 best cell chosen in-sample
    pc = segs["llm_in_sample"].filter(pl.col("cell").is_not_null())
    cells = [f"R{i}" for i in range(1, 10)]
    ex = lambda d: {c: f64(d, pl.col("cell") == c) for c in cells if c != "R5"}  # noqa: E731
    X, names = fe_design(pc, ex(pc))
    r = dk_ols(pc["y"].to_numpy(), X, pc["tid"].to_numpy(), 18)
    eff = {c: (float(r["b"][names.index(c)]) if c != "R5" else 0.0) for c in cells}
    epi = (pc.sort("symbol", "t_ms").with_columns((pl.col("cell") != pl.col("cell").shift(1).over("symbol")).fill_null(True).alias("_n"))
           .group_by("cell").agg(pl.col("_n").sum().alias("ep"), pl.len().alias("bars")))
    epd = {r_["cell"]: (r_["ep"], r_["bars"]) for r_ in epi.iter_rows(named=True)}
    pooled = sum(eff[c] * epd[c][1] for c in cells) / sum(epd[c][1] for c in cells)
    shr = {c: (epd[c][0] / (epd[c][0] + 10)) * eff[c] + (1 - epd[c][0] / (epd[c][0] + 10)) * pooled for c in cells}
    cstar = max(shr, key=shr.get)
    idx = [names.index(c) for c in cells if c != "R5"]
    bb = r["b"][idx]
    Vb = r["V"][np.ix_(idx, idx)]
    from scipy.stats import chi2
    wald = float(bb @ np.linalg.pinv(Vb) @ bb)
    D["H-TR-3_selection"] = {"effects_vs_R5": eff, "episodes": {c: epd[c][0] for c in cells}, "shrunk": shr, "c_star": cstar,
                             "wald_equal_cells": wald, "wald_p": float(1 - chi2.cdf(wald, 8))}
    for sg, p in segs.items():
        q = p.filter(pl.col("cell").is_not_null())
        R["H-TR-3"][sg] = panel_test(q, lambda d: {"cstar": f64(d, pl.col("cell") == cstar)}, {"cstar": 1}) | {"c_star": cstar}

    # H-TR-4 ghmm3 state (daily symbol panel)
    gm = ghmm_labels()
    Yd = P.group_by("symbol", "day1").agg(pl.col("y").sum().alias("Y")).rename({"day1": "day"})
    k0 = P.filter(pl.col("t_ms") % DAY == 0).select("symbol", (pl.col("t_ms") // DAY).alias("day"), "kc")
    dp = Yd.join(k0, on=["symbol", "day"], how="inner").join(gm, on=["symbol", "day"], how="inner")
    for sg in SEGS:
        q = dp.filter((pl.col("day") < CUT_DAY) if sg == "llm_in_sample" else (pl.col("day") >= CUT_DAY))
        R["H-TR-4"][sg] = panel_test(q, lambda d: {"hmm0": f64(d, pl.col("hmm") == 0), "hmm2": f64(d, pl.col("hmm") == 2)},
                                     {"hmm2": 1, "hmm0": -1}, yname="Y", tcol="day", lag=5)
        R["H-TR-4"][sg]["n_state"] = {str(k): int(v) for k, v in q["hmm"].value_counts().iter_rows()}

    # H-TR-7..9 legs (common sample), attribution
    pcm = P.filter(pl.col("common") & pl.all_horizontal([pl.col(f"y_{k}").is_finite() for k in LEGS]))
    LF = {k: _day_factor(pcm, f"y_{k}") for k in LEGS}
    FA_c = _day_factor(pcm, "y")
    for h, k in (("H-TR-7", "fast"), ("H-TR-8", "medium"), ("H-TR-9", "slow")):
        for sg in SEGS:
            R[h][sg] = mean_boot(_seg_series(LF[k], sg))
    att = {}
    J = FA_c.rename({"F": "A"})
    for k in LEGS:
        J = J.join(LF[k].rename({"F": k}), on="day1", how="inner")
    for sg in SEGS:
        yv = _seg_series(J, sg, "A")
        Xl = {k: _seg_series(J, sg, k) for k in LEGS}

        def r2(keys):
            if not keys:
                return 0.0
            Xm = np.column_stack([np.ones(len(yv))] + [Xl[k] for k in keys])
            b = np.linalg.lstsq(Xm, yv, rcond=None)[0]
            return float(1 - np.sum((yv - Xm @ b) ** 2) / np.sum((yv - yv.mean()) ** 2))
        from itertools import permutations
        ks = list(LEGS)
        shap = {k: 0.0 for k in ks}
        perms = list(permutations(ks))
        for pm in perms:
            for i, k in enumerate(pm):
                shap[k] += (r2(list(pm[:i + 1])) - r2(list(pm[:i]))) / len(perms)
        full = nw_ols(yv, np.column_stack([np.ones(len(yv))] + [Xl[k] for k in ks]), 10)
        att[sg] = {"r2": r2(ks), "shapley_r2": shap, "betas": dict(zip(["const", *ks], full["b"], strict=True)),
                   "t": dict(zip(["const", *ks], full["t"], strict=True)), "n_days": int(len(yv))}
    D["horizon_attribution"] = att
    eq = J.with_columns(pl.col("A").alias("specA")).select("day1", "specA", *LEGS)
    eq.write_parquet(RES / "legs_daily.parquet", compression="zstd")

    # H-TR-10 MOP descriptive and H-TR-11 drift term (bootstrap over days, symbols jointly)
    syms = sorted(P["symbol"].unique().to_list())
    mop = {}
    for sg, p in segs.items():
        per = p.group_by("symbol").agg((pl.col("s") * pl.col("z1")).mean().alias("sz"), pl.col("s").mean().alias("ms"), pl.col("z1").mean().alias("mz"))
        tot = float(per["sz"].mean())
        drift = float((per["ms"] * per["mz"]).mean())
        mop[sg] = {"mean_sz_gross": tot, "autocov_term": tot - drift, "drift_term": drift, "drift_share": drift / tot if tot else float("nan")}
        lo, hi = (int(p["day1"].min()), CUT_DAY - 1) if sg == "llm_in_sample" else (CUT_DAY, END_DAY)
        cols = []
        for s_ in syms:
            q = p.filter(pl.col("symbol") == s_)
            g_ = day_grid(q["day1"].to_numpy(), [q["s"].to_numpy(), q["z1"].to_numpy(), np.ones(q.height)], lo, hi)
            cols += [g_[:, 0], g_[:, 1], g_[:, 2]]
        A = np.column_stack(cols)
        ns = len(syms)

        def dstat(Sm, ns=ns):
            Ssum, Zsum, N = Sm[:, 0::3], Sm[:, 1::3], Sm[:, 2::3]
            with np.errstate(divide="ignore", invalid="ignore"):
                v = (Ssum / N) * (Zsum / N)
            return np.nanmean(np.where(N > 0, v, np.nan), axis=1)
        R["H-TR-11"][sg] = boot_stat(A, dstat, 10.0, chunk=100)
    D["mop"] = mop

    # H-TR-13/14 straddle on symbol-weeks
    wk = P.with_columns(((pl.col("t_ms") + H4 - 1 - 4 * DAY) // (7 * DAY)).alias("wk")).group_by("symbol", "wk").agg(
        pl.col("y").sum().alias("Y"), pl.col("z1").sum().alias("x"), pl.len().alias("nb")).filter(pl.col("nb") >= 36)
    wk = wk.with_columns((pl.col("wk") * 7 + 4).alias("wk_day")).with_columns(
        pl.when(pl.col("wk_day") + 7 <= CUT_DAY).then(pl.lit("llm_in_sample")).when(pl.col("wk_day") >= CUT_DAY).then(pl.lit("clean_holdout"))
        .otherwise(pl.lit("straddle_cutoff")).alias("seg"), (pl.col("x") ** 2).alias("x2"))
    wk.select("symbol", "wk_day", "seg", "x", "Y", "nb").write_parquet(RES / "straddle.parquet", compression="zstd")
    for sg in SEGS:
        q = wk.filter(pl.col("seg") == sg)
        R["H-TR-13"][sg] = panel_test(q, lambda d: {"x": d["x"].to_numpy(), "x2": d["x2"].to_numpy()}, {"x2": 1}, yname="Y", tcol="wk", lag=4, k_fe=False)
        R["H-TR-14"][sg] = panel_test(q, lambda d: {"x": d["x"].to_numpy(), "x2": d["x2"].to_numpy()}, {"const": 1}, yname="Y", tcol="wk", lag=4,
                                      k_fe=False, sym_fe=False, intercept=True)

    # H-TR-15 vol scaling
    pu = P.filter(pl.col("y_u").is_not_null() & pl.col("y_u").is_not_nan())
    Fs, Fu = _day_factor(pu, "y"), _day_factor(pu, "y_u")
    sd = (float(np.std(_seg_series(Fs, "llm_in_sample"), ddof=1)), float(np.std(_seg_series(Fu, "llm_in_sample"), ddof=1)))
    for sg in SEGS:
        R["H-TR-15"][sg] = mean_boot(_paired(Fs, Fu, sg, sd)) | {"sharpe_scaled": mean_boot(_seg_series(Fs, sg))["sharpe"],
                                                               "sharpe_unscaled": mean_boot(_seg_series(Fu, sg))["sharpe"]}

    # H-TR-17 alt alpha over BTC trend
    Falt = _day_factor(P.filter(pl.col("symbol") != "BTCUSDT"), "y")
    pb = P.filter(pl.col("symbol") == "BTCUSDT").group_by("day1").agg(pl.col("y").sum().alias("Fb"), pl.col("z1").sum().alias("xb"))
    J17 = Falt.join(pb, on="day1", how="inner").sort("day1")
    for sg in SEGS:
        yv, fb, xb = (_seg_series(J17, sg, c) for c in ("F", "Fb", "xb"))
        o = nw_ols(yv, np.column_stack([np.ones(len(yv)), fb, xb]), 10)
        from scipy.stats import norm
        t0 = o["t"][0]
        Xm = np.column_stack([np.ones(len(yv)), fb, xb])
        bb = np.linalg.lstsq(Xm, yv, rcond=None)[0]
        r2v = float(1 - np.sum((yv - Xm @ bb) ** 2) / np.sum((yv - yv.mean()) ** 2))
        se0 = o["b"][0] / t0 if t0 else float("nan")
        R["H-TR-17"][sg] = {"est": o["b"][0], "t": t0, "p_gt": float(1 - norm.cdf(t0)), "p_lt": float(norm.cdf(t0)), "lo95": o["b"][0] - 1.645 * se0,
                            "hi95": o["b"][0] + 1.645 * se0, "betas": o["b"], "r2": r2v, "n_days": o["n"]}

    # H-TR-23 panic state
    FA = _day_factor(P, "y")
    bd = pl.read_parquet(TMP / "btc_daily.parquet").sort("day")
    c_ = dict(zip(bd["day"].to_list(), bd["btc_close"].to_list(), strict=True))
    panic = {int(d): bool(v == "high" and (d - 60) in c_ and math.log(c_[d] / c_[d - 60]) < 0) for d, v in zip(bd["day"].to_list(), bd["btc_vol"].to_list(), strict=True)}
    pz = pb.select("day1", "xb")
    J23 = FA.join(pz, on="day1", how="left").with_columns(pl.col("day1").map_elements(lambda d: panic.get(int(d), False), return_dtype=pl.Boolean).alias("panic"))
    pd23 = {}
    for sg in SEGS:
        f_ = _seg_series(J23, sg, "F")
        pn = _seg_series(J23, sg, "panic").astype(bool)
        xb = _seg_series(J23, sg, "xb")
        A = np.column_stack([f_ * pn, pn, f_ * ~pn, ~pn])
        if pn.sum() < 3:
            R["H-TR-23"][sg] = {"est": float("nan"), "n_panic_days": int(pn.sum()), "p_gt": float("nan"), "p_lt": float("nan"),
                                "not_computable": "fewer than 3 panic days in the segment"}
        else:
            R["H-TR-23"][sg] = boot_stat(A, lambda S_: S_[:, 0] / S_[:, 1] - S_[:, 2] / S_[:, 3], 10.0) | {"n_panic_days": int(pn.sum())}
        sl = {}
        for nm, m in (("panic", pn), ("other", ~pn)):
            ok = m & np.isfinite(xb)
            sl[nm] = float(np.polyfit(xb[ok], f_[ok], 1)[0]) if ok.sum() > 5 else float("nan")
        pd23[sg] = sl
    D["H-TR-23_slope_on_btc_day_return"] = pd23

    # TRADES: H-TR-16, 19, 20, 21, 25, 6
    base = T.filter(pl.col("variant") == "base")
    LOE, LOX = int(base["eday"].min()), int(base["xday"].min())
    D["first_entry_day"] = LOE
    for sg in SEGS:
        b = base.filter(pl.col("seg") == sg)
        lo, hi = (int(base["eday"].min()), CUT_DAY - 1) if sg == "llm_in_sample" else (CUT_DAY, END_DAY)
        A = day_grid(b["eday"].to_numpy(), [np.ones(b.height), b["fund_R"].to_numpy()], lo, hi)
        R["H-TR-16"][sg] = boot_stat(A, ratio_stat, blk_tr) | {"n_trades": b.height, "mean_R": float(b["R"].mean()),
                                                              "gross_R_mean": float((b["R"] + b["fund_R"]).mean())}
        for h, var in (("H-TR-19", "delay2"),):
            dl = T.filter((pl.col("variant") == var))
            a_ = _trade_daily(base, sg, "R", LOE)
            d_ = _trade_daily(dl, sg, "R", LOE)
            R[h][sg] = mean_boot(a_ - d_, blk_tr) | {"n_base": b.height, "n_delay2": dl.filter(pl.col("seg") == sg).height,
                                                     "mean_R_base": float(b["R"].mean()), "mean_R_delay2": float(dl.filter(pl.col("seg") == sg)["R"].mean()),
                                                     "mean_R_delay1": float(T.filter((pl.col("variant") == "delay1") & (pl.col("seg") == sg))["R"].mean()),
                                                     "delay1_diff_per_day": float(np.mean(a_ - _trade_daily(T.filter(pl.col("variant") == "delay1"), sg, "R", LOE)))}
    sdf = float(base.filter(pl.col("seg") == "llm_in_sample")["fund_x"].std())
    base = base.with_columns((pl.col("fund_x") / sdf).alias("fund_xz"))
    for sg in SEGS:
        for h, xc, yc in (("H-TR-20", "fund_xz", "R_xf"), ("H-TR-21", "oi_x", "R")):
            b = base.filter((pl.col("seg") == sg) & pl.col(xc).is_not_null() & pl.col(xc).is_not_nan())
            lo, hi = (int(base["eday"].min()), CUT_DAY - 1) if sg == "llm_in_sample" else (CUT_DAY, END_DAY)
            x, yv = b[xc].to_numpy(), b[yc].to_numpy()
            A = day_grid(b["eday"].to_numpy(), [np.ones(len(x)), x, yv, x * x, x * yv], lo, hi)
            R[h][sg] = boot_stat(A, slope_stat, blk_tr) | {"n_trades": b.height}
    # H-TR-25 stop: books in sigma units by exit day, each / in-sample sd
    s10 = T.filter(pl.col("variant") == "stop10")
    ba = {sg: _trade_daily(base, sg, "pnl_sig", LOX, "xday") for sg in SEGS}
    bs = {sg: _trade_daily(s10, sg, "pnl_sig", LOX, "xday") for sg in SEGS}
    sda, sds = float(np.std(ba["llm_in_sample"], ddof=1)), float(np.std(bs["llm_in_sample"], ddof=1))
    stop_cmp = []
    for sg in SEGS:
        R["H-TR-25"][sg] = mean_boot(ba[sg] / sda - bs[sg] / sds, blk_tr) | {
            "n_base": base.filter(pl.col("seg") == sg).height, "n_stop10": s10.filter(pl.col("seg") == sg).height,
            "mean_R_base": float(base.filter(pl.col("seg") == sg)["R"].mean()),
            "stop_share_base": float((base.filter(pl.col("seg") == sg)["why"] == "stop").mean()),
            "stop_share_stop10": float((s10.filter(pl.col("seg") == sg)["why"] == "stop").mean())}
        lo = LOX if sg == "llm_in_sample" else CUT_DAY
        stop_cmp.append(pl.DataFrame({"day": np.arange(lo, lo + len(ba[sg])), "seg": sg, "stop4": ba[sg] / sda, "stop10": bs[sg] / sds}))
    pl.concat(stop_cmp).write_parquet(RES / "stop_compare.parquet", compression="zstd")

    # H-TR-6 gate chosen in-sample
    spec = json.loads((RES / "gates.json").read_text(encoding="utf-8"))
    gfiles = sorted(TMP.glob("gates_*.parquet"))
    gains, Gd = {}, {}
    if gfiles:
        from ai_trader.research import stress as S
        gt = pl.concat([pl.read_parquet(f) for f in gfiles], how="vertical_relaxed").filter(pl.col("why") != "end")
        gt = gt.with_columns(pl.Series("R", S.r_net(gt)), (pl.col("entry_ts").dt.epoch("ms") // DAY).alias("eday"))
        for G in spec["gates"]:
            v = gt.filter(pl.col("variant") == f"gate_{G}")
            if v.height == 0:
                continue
            Gd[G] = v
            gains[G] = float(np.mean(_trade_daily(v, "llm_in_sample", "R", LOE) - _trade_daily(base, "llm_in_sample", "R", LOE)))
    chosen = max(gains, key=gains.get) if gains and max(gains.values()) > 0 else None
    D["H-TR-6_selection"] = {"gains_is_R_per_day": gains, "chosen": chosen, "blocked": {G: spec["gates"][G]["blocked"] for G in spec["gates"]}}
    if chosen:
        from ai_trader.research.trend_spec import deflated_sharpe
        diffs = {G: _trade_daily(Gd[G], "llm_in_sample", "R", LOE) - _trade_daily(base, "llm_in_sample", "R", LOE) for G in gains}
        srs = [np.mean(x) / np.std(x, ddof=1) for x in diffs.values() if np.std(x, ddof=1) > 0]
        D["H-TR-6_selection"]["dsr_N4"] = deflated_sharpe(diffs[chosen], 4, float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0)
        for sg in SEGS:
            R["H-TR-6"][sg] = mean_boot(_trade_daily(Gd[chosen], sg, "R", LOE) - _trade_daily(base, sg, "R", LOE), blk_tr) | {
                "gate": chosen, "n_gated": Gd[chosen].filter(pl.col("seg") == sg).height, "n_base": base.filter(pl.col("seg") == sg).height}
    else:
        for sg in SEGS:
            R["H-TR-6"][sg] = {"est": float("nan"), "p_gt": float("nan"), "p_lt": float("nan"), "gate": None,
                               "not_computable": "no gate blocks anything or none gains in-sample: gate = none"}

    # ---------------------------------------------------------------- descriptive outputs (no verdicts)
    cp = (P.filter(pl.col("cell").is_not_null()).group_by("seg", "cell")
          .agg(pl.len().alias("n"), pl.col("y").mean().alias("forward"), pl.col("y_same").mean().alias("same_bar")).sort("seg", "cell"))
    cp.write_parquet(RES / "cell_pnl.parquet", compression="zstd")
    D["cell_pnl"] = cp.to_dicts()
    vp = P.filter(pl.col("vol").is_not_null()).group_by("seg", "vol").agg(pl.len().alias("n"), pl.col("y").mean().alias("forward"),
                                                                           pl.col("y_same").mean().alias("same_bar")).sort("seg", "vol")
    vp.write_parquet(RES / "vol_state_pnl.parquet", compression="zstd")
    D["vol_state_pnl"] = vp.to_dicts()
    al = P.filter(pl.col("aligned") & pl.col("cell").is_not_null())
    aq = [float(al.filter(pl.col("seg") == "llm_in_sample")["ep_age"].quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)]
    ep = al.with_columns(pl.col("ep_age").cut(aq, labels=["q1", "q2", "q3", "q4", "q5"]).alias("q")).group_by("seg", "q").agg(
        pl.len().alias("n"), pl.col("y").mean().alias("forward"), pl.col("ep_age").median().alias("median_age_1h")).sort("seg", "q")
    ep.write_parquet(RES / "ep_age_pnl.parquet", compression="zstd")
    D["ep_age_pnl"] = ep.with_columns(pl.col("q").cast(pl.Utf8)).to_dicts()
    sq = [float(segs["llm_in_sample"]["sig_age"].quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)]
    sa = P.with_columns(pl.col("sig_age").cut(sorted(set(sq)), labels=[f"q{i}" for i in range(1, len(set(sq)) + 2)]).alias("q")).group_by("seg", "q").agg(
        pl.len().alias("n"), pl.col("y").mean().alias("forward"), pl.col("sig_age").median().alias("median_age_4h")).sort("seg", "q")
    sa.write_parquet(RES / "sig_age_pnl.parquet", compression="zstd")
    D["sig_age_pnl"] = sa.with_columns(pl.col("q").cast(pl.Utf8)).to_dicts()
    dp_ = P.group_by("seg", "disp_b").agg(pl.len().alias("n"), pl.col("y").mean().alias("forward")).sort("seg", "disp_b")
    dp_.write_parquet(RES / "disp_pnl.parquet", compression="zstd")
    D["disp_pnl"] = dp_.to_dicts()
    D["panel_rows"] = {sg: segs[sg].height for sg in SEGS}
    D["trades_closed"] = T.group_by("variant", "seg").len().sort("variant", "seg").to_dicts()
    return R, D


def verdicts(R: dict) -> dict:
    """Holm within family and segment on the registered-direction p; verdict rule of the registration."""
    from ai_trader.research.tf_retest import holm

    V: dict = {h: {} for h in R}
    for fam, ids in FAMILIES.items():
        for sg in SEGS:
            pd_ = {}
            for h in ids:
                r = R[h].get(sg, {})
                pd_[h] = r.get("p_gt" if DIRECTION[h] == ">" else "p_lt", float("nan"))
            adj = holm(pd_)
            for h in ids:
                r = R[h].get(sg, {})
                p_opp = r.get("p_lt" if DIRECTION[h] == ">" else "p_gt", float("nan"))
                est_is = R[h].get("llm_in_sample", {}).get("est", float("nan"))
                on_side = np.isfinite(est_is) and ((est_is > 0) if DIRECTION[h] == ">" else (est_is < 0))
                if h == "H-TR-3" and sg == "clean_holdout":
                    on_side = True                                   # registered: holdout only (in-sample is the selection)
                if np.isfinite(p_opp) and p_opp < 0.05:
                    v = "contradicts"
                elif np.isfinite(adj[h]) and adj[h] < 0.05 and on_side and np.isfinite(pd_[h]):
                    v = "supports"
                else:
                    v = "inconclusive"
                V[h][sg] = {"verdict": v, "p_dir": pd_[h], "p_holm": adj[h], "p_opp": p_opp, "family": fam}
    return V

def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    return o


def record_all() -> int:
    from ai_trader.research.hypotheses import record

    res = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    n = 0
    for h, segs in res["verdicts"].items():
        for sg, v in segs.items():
            st = {k: x for k, x in res["stats"][h].get(sg, {}).items() if k not in ("V",)}
            m = {"family": v["family"], "direction": DIRECTION[h], "p_dir": v["p_dir"], "p_holm": v["p_holm"], "p_opp": v["p_opp"]} | st
            note = "segment verdict; Holm within family and segment; overall = clean_holdout row"
            if "not_computable" in st:
                note = "not computable as registered: " + st["not_computable"] + "; recorded as inconclusive"
            record(h, sg, v["verdict"], m, note=note, data=DATA)
            n += 1
    print("recorded", n)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory", "build", "gates", "analyse", "record"])
    ap.add_argument("--symbols", default=",".join(UNIVERSE_L))
    ap.add_argument("--parts", default="coverage,spec_a_entries,ws07_fits,v0_counts")
    a = ap.parse_args()
    from ai_trader.storage.lake import Lake

    if a.cmd == "build":
        TMP.mkdir(parents=True, exist_ok=True)
        log = []
        if not (TMP / "dvol.parquet").exists():
            log.append({"dvol": build_dvol()})
        for sym in a.symbols.split(","):
            r = build_symbol(sym)
            print(json.dumps(r), flush=True)
            log.append(r)
        with (TMP / "build_log.jsonl").open("a", encoding="utf-8") as f:
            for r in log:
                f.write(json.dumps(r, default=str) + "\n")
        return 0
    if a.cmd == "gates":
        RES.mkdir(parents=True, exist_ok=True)
        spec = gates_choose()
        (RES / "gates.json").write_text(json.dumps(_clean(spec), indent=1), encoding="utf-8")
        gates_walk(spec)
        print("gates done", {G: v["blocked"] for G, v in spec["gates"].items()})
        return 0
    if a.cmd == "analyse":
        RES.mkdir(parents=True, exist_ok=True)
        R, D = run_tests()
        V = verdicts(R)
        (RES / "results.json").write_text(json.dumps(_clean({"stats": R, "verdicts": V, "descriptive": D}), indent=1), encoding="utf-8")
        for h in R:
            print(h, {sg: (V[h][sg]["verdict"], R[h].get(sg, {}).get("est"), V[h][sg]["p_holm"]) for sg in SEGS}, flush=True)
        return 0
    if a.cmd == "record":
        return record_all()
    lake = Lake()
    lake.con.execute("SET memory_limit = '650MB'; SET threads = 2; SET preserve_insertion_order = false")
    OUT.mkdir(parents=True, exist_ok=True)
    fns = {"coverage": lambda: coverage(lake), "spec_a_entries": spec_a_entries, "ws07_fits": ws07_fits, "v0_counts": lambda: v0_counts(lake)}
    path = OUT / "inventory.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    res |= {"as_of": str(AS_OF), "cutoff": str(CUTOFF)}
    for part in a.parts.split(","):
        res[part] = fns[part]()
        path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print("wrote", part, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
