"""PORT: portfolio audit of the strategies we already have (H-PORT-1..3, research/hypotheses.yaml block PORT).

Registered before any stream was built (diary "PORT design registered before results", 2026-12-07). Research only: no
orders, nothing in live code or data/live. The LLM decision layer is not tested here. No new strategy is invented: every
stream comes from an existing point-in-time code path.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.port_study build     # trade layer + daily MTM (heavy)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.port_study analyse [--record]

Streams (daily, UTC dates, complete days before AS_OF)
-------------------------------------------------------
* STRESS trade layer (stress.run_unit, base params, base execution) for every stress unit on universe L except the
  BTC-only flow units, plus spec B (trend_spec.walk on Spec tsmom_30d). 1 R per trade; R = stress.r_net (live costs,
  funding paid). Each trade is marked to market at every 00:00 UTC 1h close between entry and exit; the daily increments
  sum exactly to r_net (costs and funding booked on the exit day). Stream = sum over symbols.
* carry: H-C1 rules (vol_fund_study.carry_book) re-dated to settlement days (weekly sums are checked against carry_book).
* xs_mom: the TF retest's XS-MOM book (data/research/tf/out/books.parquet column "xs"), clean costs + funding.
* ix_quality: IX short D10 vs EW (data/research/ix/out/quality_portfolio.csv "net"), 2024-01 onward, descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "port"
AS_OF = datetime(2026, 12, 7, tzinfo=UTC)
CUTOFF = date(2026, 7, 1)
GRID_START = date(2021, 6, 1)
EPOCH = date(1970, 1, 1)
SKIP_UNITS = ("flow_momentum", "cvd_divergence")
DATA_GEN = ("shock_regime", "shock_desk", "hs2_fade_blackout", "hrb2")
SPEC_A, SPEC_B = "zoo_ensemble", "spec_b_tsmom30"
NOT_CANDIDATE = DATA_GEN + ("ix_quality", "carry")
VOL_WIN, VOL_MIN, VOL_FLOOR = 90, 60, 0.1
BLOCK, N_BOOT, SEED = 20, 5000, 20261207
N_TRIALS, N_SENS = 1000, (100, 10_000)
MIN_IS_DAYS = 730


def _cap_duckdb() -> None:
    """Every Lake opened in this process gets a 350 MB DuckDB cap (governor rule for capped jobs)."""
    from ai_trader.storage import lake as L

    if getattr(L.Lake, "_port_capped", False):
        return
    orig = L.Lake.__init__

    def init(self, *a, **k):  # type: ignore[no-untyped-def]
        orig(self, *a, **k)
        self.con.execute("SET memory_limit = '350MB'")

    L.Lake.__init__ = init  # type: ignore[method-assign]
    L.Lake._port_capped = True  # type: ignore[attr-defined]


def _day(ms: np.ndarray | int) -> np.ndarray:
    """UTC day index (days since epoch) of the instant just before ms (a 00:00 boundary belongs to the day before)."""
    return (np.asarray(ms, dtype=np.int64) - 1) // 86_400_000


# ====================================================================== trade layer + MTM
def mtm(t: pl.DataFrame, rn: np.ndarray, mid_ms: np.ndarray, mid_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily R increments (day index, R) of every trade; per trade they sum to r_net exactly."""
    from ai_trader.research import stress as S

    if t.height == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    kind = t["kind"].to_numpy()
    e, s, x, d = (t[k].to_numpy().astype(float) for k in ("entry", "stop", "exit", "side"))
    den = np.abs(e - s) + e * S.base_budget(kind)
    ems, xms = S._ms(t["entry_ts"]), S._ms(t["exit_ts"])
    days, vals = [], []
    for i in range(t.height):
        a = int(np.searchsorted(mid_ms, ems[i], "right"))
        b = int(np.searchsorted(mid_ms, xms[i], "left"))
        px = np.r_[e[i], mid_px[a:b], x[i]]
        inc = d[i] * np.diff(px) / den[i]
        dd = np.r_[_day(mid_ms[a:b]), _day(xms[i])]
        inc[-1] += rn[i] - d[i] * (x[i] - e[i]) / den[i]   # costs + funding on the exit day
        days.append(dd)
        vals.append(inc)
    return np.concatenate(days), np.concatenate(vals)


def symbol_job(sym: str) -> dict:
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    _cap_duckdb()
    t0 = time.time()
    U = S.units()
    names = [n for n in U if n not in SKIP_UNITS and (U[n].symbols is None or sym in U[n].symbols)]
    ctx = S.load_ctx(sym, AS_OF, need_rb="hrb2" in names, need_15m="setup_c_proxy" in names)
    if ctx is None:
        return {"symbol": sym, "skip": "too little history"}
    frames = []
    for n in names:
        tr = S.run_unit(ctx, U[n], S.base_params(n))
        frames.append(S._norm(S.annotate(tr, ctx, n, "base")))
    sig_b = TS.single_signal("tsmom_30d", ctx.f4)
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    frames.append(S._norm(S.annotate(TS.walk(sig_b, bars, TS.Spec("tsmom_30d", signal="tsmom_30d")), ctx, SPEC_B, "base")))
    frames = [f for f in frames if f.height]
    tr_all = pl.concat(frames, how="vertical_relaxed")
    rn = S.r_net(tr_all)
    f1 = ctx.f1.filter((pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
    mid_ms, mid_px = S._ms(f1["close_ts"]), f1["close"].to_numpy().astype(float)
    rows = []
    for u in tr_all["unit"].unique().to_list():
        m = (tr_all["unit"] == u).to_numpy()
        dd, vv = mtm(tr_all.filter(pl.col("unit") == u), rn[m], mid_ms, mid_px)
        if len(dd):
            g = pl.DataFrame({"day": dd, "r": vv}).group_by("day").agg(pl.col("r").sum())
            rows.append(g.with_columns(pl.lit(u).alias("unit")))
    daily = pl.concat(rows).with_columns(pl.lit(sym).alias("symbol"))
    trades = tr_all.select("unit", "symbol", "side", "entry_ts", "exit_ts", "why", "seg", "cell", "kind").with_columns(pl.Series("r_net", rn))
    od = OUT / "build"
    od.mkdir(parents=True, exist_ok=True)
    daily.write_parquet(od / f"daily_{sym}.parquet")
    trades.write_parquet(od / f"trades_{sym}.parquet")
    if sym == "BTCUSDT":
        f1.select(pl.col("close_ts"), pl.col("close"), pl.col("cell")).write_parquet(OUT / "btc_midnight.parquet")
    return {"symbol": sym, "trades": trades.height, "secs": round(time.time() - t0, 1)}


# ====================================================================== external streams
def carry_daily() -> pl.DataFrame:
    """H-C1 carry (vol_fund_study.carry_book rules) with P&L on settlement days; checked against carry_book weekly."""
    from ai_trader.core.config import load
    from ai_trader.research import vol_fund_study as V
    from ai_trader.research.trend_zoo_study import UNIVERSE
    from ai_trader.storage.lake import Lake

    _cap_duckdb()
    syms = list(UNIVERSE)
    f = Lake().read_asof("funding", AS_OF, symbols=syms).select("symbol", "event_ts", "rate").sort("symbol", "event_ts")
    rs = load().settings["research"]
    first = f.group_by("symbol").agg(pl.col("event_ts").min().alias("first"))
    first = first.with_columns(pl.when(pl.col("first").dt.year() >= rs["burn_in_new_listing_year"])
                               .then(pl.col("first") + timedelta(days=rs["burn_in_days_new"]))
                               .otherwise(pl.col("first") + timedelta(days=rs["burn_in_days"])).alias("live"))
    f = f.join(first, on="symbol").filter(pl.col("event_ts") >= pl.col("live")).drop("first", "live")
    t0 = f["event_ts"].min()
    t0 = V._ts((t0 + timedelta(days=7 - t0.weekday() + 7)).date())
    last = f["event_ts"].max()
    weeks, t = [], t0
    while t + timedelta(days=7) <= last:
        weeks.append(t)
        t += timedelta(days=7)
    f = f.with_columns(((pl.col("event_ts") - timedelta(microseconds=1)).dt.truncate("1w")).alias("wk"),
                       ((pl.col("event_ts") - timedelta(microseconds=1)).dt.date()).alias("date"))
    hold = f.group_by("symbol", "wk").agg(pl.col("rate").sum().alias("fund"), pl.len().alias("n_set"))
    sig = hold.select("symbol", (pl.col("wk") + timedelta(days=7)).alias("wk"), (pl.col("fund") / pl.col("n_set")).alias("sig"))
    grid = pl.DataFrame({"wk": weeks}).with_columns(pl.col("wk").cast(pl.Datetime("us", "UTC")))
    g = grid.join(sig, on="wk", how="left").filter(pl.col("symbol").is_not_null()).with_columns((pl.col("sig") > 0).alias("on"))
    n_on = g.group_by("wk").agg(pl.col("on").sum().alias("n_active"))
    g = g.join(n_on, on="wk").with_columns(pl.when(pl.col("on")).then(1.0 / pl.col("n_active")).otherwise(0.0).alias("w"))
    wide = grid.join(g.pivot(on="symbol", index="wk", values="w"), on="wk", how="left").fill_null(0.0).sort("wk")
    W = wide.drop("wk").to_numpy()
    turnover = np.abs(np.diff(np.vstack([np.zeros(W.shape[1]), W]), axis=0)).sum(axis=1)
    cost = pl.DataFrame({"date": wide["wk"].dt.date(), "cost": 2 * V.COST_PER_LEG * turnover})
    inc = (f.join(g.select("symbol", "wk", "w"), on=["symbol", "wk"], how="inner")
           .group_by("date").agg((pl.col("w") * pl.col("rate")).sum().alias("gross")))
    end = (weeks[-1] + timedelta(days=7)).date()
    days = pl.DataFrame({"date": pl.date_range(weeks[0].date(), end - timedelta(days=1), "1d", eager=True)})
    out = (days.join(inc, on="date", how="left").join(cost, on="date", how="left").fill_null(0.0)
           .with_columns((pl.col("gross") - pl.col("cost")).alias("r")))
    ref = V.carry_book(syms, AS_OF)
    wk_sum = out.with_columns(pl.col("date").cast(pl.Datetime("us", "UTC")).dt.truncate("1w").dt.date().alias("w")).group_by("w").agg(pl.col("r").sum())
    chk = ref.with_columns(pl.col("origin").dt.date().alias("w")).join(wk_sum, on="w", how="inner")
    err = float(np.max(np.abs(chk["net"].to_numpy() - chk["r"].to_numpy()))) if chk.height else float("nan")
    print(f"carry: {out.height} days, weekly check vs carry_book on {chk.height} weeks: max |diff| {err:.2e}", flush=True)
    return out.select("date", "r")


def external_streams() -> dict[str, pl.DataFrame]:
    out = {"carry": carry_daily()}
    import pandas as pd

    pdf = pd.read_parquet(ROOT / "data" / "research" / "tf" / "out" / "books.parquet", columns=["xs"])
    xs = pl.DataFrame({"date": list(pd.to_datetime(pdf.index).date), "r": pdf["xs"].to_numpy().astype(float)})
    out["xs_mom"] = xs.filter(pl.col("r").is_finite())
    q = pl.read_csv(ROOT / "data" / "research" / "ix" / "out" / "quality_portfolio.csv")
    out["ix_quality"] = q.select(pl.col("date").str.slice(0, 10).str.to_date().alias("date"), pl.col("net").alias("r"))
    return out


def build() -> dict:
    from ai_trader.research.trend_zoo_study import UNIVERSE

    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    for sym in UNIVERSE:
        r = symbol_job(sym)
        print(json.dumps(r), flush=True)
        log.append(r)
    ext = external_streams()
    for k, v in ext.items():
        v.write_parquet(OUT / f"ext_{k}.parquet")
    meta = {"as_of": AS_OF.isoformat(), "symbols": log, "built": datetime.now(UTC).isoformat()}
    (OUT / "build_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return meta


# ====================================================================== statistics
def seg_of(d: date) -> str:
    return "llm_in_sample" if d < CUTOFF else "clean_holdout"


def load_streams() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """(wide daily R by stream on the full grid, trades, BTC per-day context)."""
    b = OUT / "build"
    daily = pl.concat([pl.read_parquet(p) for p in sorted(b.glob("daily_*.parquet"))])
    trades = pl.concat([pl.read_parquet(p) for p in sorted(b.glob("trades_*.parquet"))], how="vertical_relaxed")
    first = trades.group_by("unit").agg(pl.col("entry_ts").min().dt.date().alias("first"))
    st = (daily.group_by("unit", "day").agg(pl.col("r").sum())
          .with_columns((pl.lit(EPOCH) + pl.duration(days=pl.col("day"))).alias("date")))
    last = AS_OF.date() - timedelta(days=1)
    grid = pl.DataFrame({"date": pl.date_range(GRID_START, last, "1d", eager=True)})
    wide = grid
    for u in sorted(st["unit"].unique().to_list()):
        f0 = first.filter(pl.col("unit") == u)["first"][0]
        s = grid.join(st.filter(pl.col("unit") == u).select("date", pl.col("r").alias(u)), on="date", how="left")
        s = s.with_columns(pl.when(pl.col("date") >= f0).then(pl.col(u).fill_null(0.0)).otherwise(None).alias(u))
        wide = wide.join(s, on="date", how="left")
    for k in ("carry", "xs_mom", "ix_quality"):
        e = pl.read_parquet(OUT / f"ext_{k}.parquet").group_by("date").agg(pl.col("r").sum().alias(k))
        wide = wide.join(e, on="date", how="left")
    btc = pl.read_parquet(OUT / "btc_midnight.parquet").sort("close_ts").with_columns(
        (pl.col("close_ts") - timedelta(microseconds=1)).dt.date().alias("date_end"),
        pl.col("close").log().diff().alias("btc_r"), pl.col("cell").alias("cell_sod"))
    # close at 00:00 of D+1 closes day D (btc_r of day D); the cell known at 00:00 of D is the start-of-day cell of D
    ret = btc.select(pl.col("date_end").alias("date"), "btc_r")
    cell = btc.select(pl.col("close_ts").dt.date().alias("date"), "cell_sod")
    ctx = grid.join(ret, on="date", how="left").join(cell, on="date", how="left")
    return wide.sort("date"), trades, ctx


def vol_std(wide: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    out = wide.select("date")
    for c in cols:
        x = wide[c].to_numpy().astype(float)
        s = pl.Series(x).rolling_std(VOL_WIN, min_samples=VOL_MIN).shift(1).to_numpy()
        ok = np.isfinite(s)
        exp_med = np.full(len(s), np.nan)
        vals = s[ok]
        exp_med[ok] = [np.median(vals[: i + 1]) for i in range(len(vals))]  # expanding median of past sds (causal)
        sf = np.where(ok, np.maximum(s, VOL_FLOOR * exp_med), np.nan)
        z = np.where((sf > 0) & np.isfinite(x), x / sf, np.nan)
        out = out.with_columns(pl.Series(c, z))
    return out


def sharpe_ann(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365))


def nw_t(x: np.ndarray, lag: int = 10) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    u = x - x.mean()
    v = u @ u / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def cbb_idx(n: int, rng: np.random.Generator, block: int = BLOCK) -> np.ndarray:
    k = math.ceil(n / block)
    st = rng.integers(0, n, k)
    return ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


def mean_offdiag(C: np.ndarray) -> float:
    k = C.shape[0]
    if k < 2:
        return float("nan")
    return float((np.nansum(C) - np.nansum(np.diag(C))) / (k * (k - 1)))


def corr(Z: np.ndarray) -> np.ndarray:
    return np.corrcoef(Z, rowvar=False)


def spearman(Z: np.ndarray) -> np.ndarray:
    R = np.apply_along_axis(lambda c: np.argsort(np.argsort(c)).astype(float), 0, Z)
    return np.corrcoef(R, rowvar=False)


def enb(C: np.ndarray) -> float:
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(lam.sum() ** 2 / (lam**2).sum()) if lam.sum() > 0 else float("nan")


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, list[float]]:
    d0 = sharpe_ann(a) - sharpe_ann(b)
    ds = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = cbb_idx(len(a), rng)
        ds[i] = sharpe_ann(a[ix]) - sharpe_ann(b[ix])
    p = float(np.mean(ds - d0 >= d0)) if np.isfinite(d0) else float("nan")  # H0 centred: P(d* - d0 >= d0)
    return d0, p, [float(np.nanpercentile(ds, 2.5)), float(np.nanpercentile(ds, 97.5))]


def boot_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, list[float]]:
    m0 = float(x.mean())
    ms = np.array([x[cbb_idx(len(x), rng)].mean() for _ in range(N_BOOT)])
    p = float(np.mean(ms - m0 >= m0))
    return m0, p, [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]


def boot_corr_ub(Z: np.ndarray, rng: np.random.Generator, block: int) -> tuple[float, float]:
    """(point mean pairwise corr, one-sided upper 95% bound)."""
    c0 = mean_offdiag(corr(Z))
    cs = np.array([mean_offdiag(corr(Z[cbb_idx(len(Z), rng, block)])) for _ in range(N_BOOT)])
    return c0, float(np.nanpercentile(cs, 95))


# ====================================================================== analysis
def analyse(record: bool = False) -> dict:
    from ai_trader.research.trend_spec import deflated_sharpe

    wide, trades, ctx = load_streams()
    streams = [c for c in wide.columns if c != "date"]
    Zdf = vol_std(wide, streams)
    df = Zdf.join(ctx, on="date", how="left").with_columns(
        pl.col("date").map_elements(seg_of, return_dtype=pl.Utf8).alias("seg"))
    res: dict = {"as_of": AS_OF.isoformat(), "streams": streams, "per_stream": {}, "seg": {}}
    # ---- per-stream statistics (raw R per day and z), trade stats
    trades = trades.with_columns(pl.col("exit_ts").dt.date().alias("xd"))
    for s in streams:
        row: dict = {}
        for sg in ("llm_in_sample", "clean_holdout"):
            w = wide.filter(pl.col("date").map_elements(seg_of, return_dtype=pl.Utf8) == sg)[s].to_numpy().astype(float)
            z = df.filter(pl.col("seg") == sg)[s].to_numpy().astype(float)
            w, z = w[np.isfinite(w)], z[np.isfinite(z)]
            r = {"days": int(len(w)), "mean_day": float(w.mean()) if len(w) else None, "sharpe": sharpe_ann(w), "nw_t": nw_t(w),
                 "z_days": int(len(z)), "z_mean": float(z.mean()) if len(z) else None, "z_sharpe": sharpe_ann(z)}
            if s in trades["unit"].unique().to_list():
                t = trades.filter((pl.col("unit") == s) & (pl.col("seg") == sg) & (pl.col("why") != "end"))
                r.update({"closed": t.height, "mean_R": float(t["r_net"].mean()) if t.height else None,
                          "hit": float((t["r_net"] > 0).mean()) if t.height else None,
                          "per_month": t.height / max(1.0, len(w) / 30.44)})
            row[sg] = r
        res["per_stream"][s] = row
    # ---- candidates and selection (in-sample only)
    cand = []
    for s in streams:
        if s in NOT_CANDIDATE:
            continue
        isd = res["per_stream"][s]["llm_in_sample"]["z_days"]
        if isd >= MIN_IS_DAYS:
            cand.append(s)
    sel = [s for s in cand if (res["per_stream"][s]["llm_in_sample"]["z_mean"] or -1) > 0]
    res["candidates"], res["selected"] = cand, sel
    # common grid: all candidate streams have z
    allz = df.select(cand).to_numpy()
    common = np.all(np.isfinite(allz), axis=1)
    rng = np.random.default_rng(SEED)
    dsr_var = None
    for sg in ("llm_in_sample", "clean_holdout"):
        m = common & (df["seg"] == sg).to_numpy()
        D = df.filter(pl.Series(m))
        out: dict = {"days": int(m.sum()), "start": str(D["date"].min()), "end": str(D["date"].max())}
        Zall = D.select(streams).to_numpy()
        # full correlation matrices over all streams with data on these dates (pairwise complete via columns present)
        have = [s for s in streams if np.isfinite(D[s].to_numpy()).mean() > 0.95]
        Zh = D.select(have).to_numpy()
        okr = np.all(np.isfinite(Zh), axis=1)
        out["corr_streams"] = have
        out["pearson"] = np.round(corr(Zh[okr]), 3).tolist()
        out["spearman"] = np.round(spearman(Zh[okr]), 3).tolist()
        out["enb_all"] = enb(corr(Zh[okr]))
        btc = D["btc_r"].to_numpy()
        out["beta_corr_btc"] = {s: float(np.corrcoef(D[s].to_numpy()[okr & np.isfinite(btc)], btc[okr & np.isfinite(btc)])[0, 1]) for s in have}
        a_ix = have.index(SPEC_A) if SPEC_A in have else None
        if a_ix is not None:
            out["corr_with_specA"] = {s: float(corr(Zh[okr])[a_ix, j]) for j, s in enumerate(have)}
        del Zall
        # selected set
        Z = D.select(sel).to_numpy()
        M = Z.mean(axis=1)
        A = D[SPEC_A].to_numpy()
        out["sel_pearson_mean"], out["sel_pearson_ub"] = boot_corr_ub(Z, rng, BLOCK)
        out["sel_spearman_mean"] = mean_offdiag(spearman(Z))
        out["sel_enb"] = enb(corr(Z))
        thr = np.nanquantile(btc, 0.10)
        sd = np.isfinite(btc) & (btc <= thr)
        out["stress_days"], out["stress_thr_btc_r"] = int(sd.sum()), float(thr)
        out["stress_pearson_mean"], out["stress_pearson_ub"] = boot_corr_ub(Z[sd], rng, 3)
        out["stress_enb"] = enb(corr(Z[sd]))
        out["stress_mix_mean_z"] = float(M[sd].mean())
        out["stress_specA_mean_z"] = float(A[sd].mean())
        cells = D["cell_sod"].to_list()
        out["by_cell"] = {}
        for c in sorted({c for c in cells if c}):
            mc = np.array([x == c for x in cells])
            if mc.sum() >= 20:
                out["by_cell"][c] = {"days": int(mc.sum()), "pearson_mean": mean_offdiag(corr(Z[mc])), "mix_sharpe": sharpe_ann(M[mc]),
                                     "specA_sharpe": sharpe_ann(A[mc])}
        out["mix_sharpe"], out["specA_sharpe"] = sharpe_ann(M), sharpe_ann(A)
        out["mix_mean_z"], out["mix_nw_t"] = float(M.mean()), nw_t(M)
        d0, p, ci = boot_sharpe_diff(M, A, rng)
        out["H1_diff"], out["H1_p"], out["H1_ci"] = d0, p, ci
        mm, pm, cim = boot_mean(M, rng)
        out["H3_mean"], out["H3_p"], out["H3_ci"] = mm, pm, cim
        # leave-one-out and Euler-style marginal contribution
        loo = {}
        for j, s in enumerate(sel):
            Mj = np.delete(Z, j, axis=1).mean(axis=1)
            rho = float(np.corrcoef(Z[:, j], M)[0, 1])
            loo[s] = {"sharpe_without": sharpe_ann(Mj), "delta": out["mix_sharpe"] - sharpe_ann(Mj), "own_sharpe": sharpe_ann(Z[:, j]),
                      "corr_with_mix": rho, "adds_if": f"own SR > mix SR x rho = {out['mix_sharpe'] * rho:.2f}"}
        out["loo"] = loo
        # sensitivities
        Zc = D.select(cand).to_numpy()
        out["ew_all_candidates_sharpe"] = sharpe_ann(Zc.mean(axis=1))
        car = D["carry"].to_numpy()
        if np.isfinite(car).all():
            Mc = np.column_stack([Z, car]).mean(axis=1)
            out["mix_with_carry_sharpe"] = sharpe_ann(Mc)
            out["carry_corr_with_mix"] = float(np.corrcoef(car, M)[0, 1])
        nontrend = [s for s in sel if s not in ("zoo_ensemble", "spec_b_tsmom30", "tsmom", "ema_stack", "donchian_breakout", "trend_4h",
                                                 "geo_struct", "geo_pivot_bo", "geo_flag_bo", "compression_breakout")]
        out["selected_nontrend"] = nontrend
        if sg == "llm_in_sample":
            srs = np.array([np.nanmean(D[s].to_numpy()) / np.nanstd(D[s].to_numpy(), ddof=1) for s in cand])
            dsr_var = float(np.var(srs, ddof=1))
            out["dsr"] = {str(n): deflated_sharpe(M, n, dsr_var) for n in (N_TRIALS, *N_SENS)}
            out["dsr_var_sr_day"] = dsr_var
            out["dsr_specA"] = deflated_sharpe(A, N_TRIALS, dsr_var)
        res["seg"][sg] = out
    # carry and IX descriptive (their own coverage)
    res["verdicts"] = verdicts(res)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record:
        record_all(res)
    return res


def insample_registered_grid(record_rows: bool = False) -> dict:
    """Deviation fix (diary "mistake", 2026-12-07): analyse() intersected the candidates' dates, so the in-sample grid
    started 2024-05-04 (setup_c_proxy's 15m history), not at the registered 2021-06-01. This recomputes the in-sample
    statistics on the registered grid: M_t = mean of the members of S that have z on day t (S is unchanged: it was
    selected on each stream's own in-sample mean). The clean_holdout grid is unaffected (every candidate is present)."""
    from ai_trader.research.trend_spec import deflated_sharpe

    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    sel, cand = res["selected"], res["candidates"]
    wide, _, ctx = load_streams()
    Zdf = vol_std(wide, [c for c in wide.columns if c != "date"]).join(ctx, on="date", how="left")
    D = Zdf.filter(pl.col("date") < CUTOFF)
    Z = D.select(sel).to_numpy()
    ok = np.isfinite(Z).sum(axis=1) >= max(2, len(sel) // 2)
    D, Z = D.filter(pl.Series(ok)), Z[ok]
    M = np.nanmean(Z, axis=1)
    A = D[SPEC_A].to_numpy()
    okA = np.isfinite(A)
    M, A, Z, D = M[okA], A[okA], Z[okA], D.filter(pl.Series(okA))
    rng = np.random.default_rng(SEED + 1)
    Zf = np.where(np.isfinite(Z), Z, 0.0)   # pairwise correlation on days with all members (mask below)
    full = np.all(np.isfinite(Z), axis=1)
    out: dict = {"days": int(len(M)), "start": str(D["date"].min()), "end": str(D["date"].max()), "days_all_members": int(full.sum())}
    out["mix_sharpe"], out["specA_sharpe"] = sharpe_ann(M), sharpe_ann(A)
    out["H1_diff"], out["H1_p"], out["H1_ci"] = boot_sharpe_diff(M, A, rng)
    out["H3_mean"], out["H3_p"], out["H3_ci"] = boot_mean(M, rng)
    out["sel_pearson_mean"], out["sel_pearson_ub"] = boot_corr_ub(Zf[full], rng, BLOCK)
    btc = D["btc_r"].to_numpy()
    sd = np.isfinite(btc) & (btc <= np.nanquantile(btc, 0.10)) & full
    out["stress_days"] = int(sd.sum())
    out["stress_pearson_mean"], out["stress_pearson_ub"] = boot_corr_ub(Zf[sd], rng, 3)
    out["sel_enb"], out["stress_enb"] = enb(corr(Zf[full])), enb(corr(Zf[sd]))
    Cz = D.select(cand).to_numpy()
    srs = np.array([np.nanmean(c) / np.nanstd(c, ddof=1) for c in Cz.T])
    v = float(np.var(srs, ddof=1))
    out["dsr"] = {str(n): deflated_sharpe(M, n, v) for n in (N_TRIALS, *N_SENS)}
    out["dsr_specA"] = deflated_sharpe(A, N_TRIALS, v)
    out["by_year"] = {}
    years = np.array([d.year for d in D["date"].to_list()])
    for y in sorted(set(years.tolist())):
        m = years == y
        out["by_year"][str(y)] = {"mix_sharpe": sharpe_ann(M[m]), "specA_sharpe": sharpe_ann(A[m]), "days": int(m.sum())}
    is1 = out["H1_diff"] > 0 and out["H1_p"] < 0.05
    v1 = "supports" if is1 else ("contradicts" if out["H1_diff"] <= 0 else "inconclusive")
    ok2 = out["sel_pearson_ub"] < 0.30 and out["stress_pearson_ub"] < 0.50
    bad2 = out["sel_pearson_mean"] > 0.30 or out["stress_pearson_mean"] > 0.50
    v2 = "supports" if ok2 else ("contradicts" if bad2 else "inconclusive")
    v3 = "supports" if out["dsr"][str(N_TRIALS)]["dsr"] > 0.95 else ("contradicts" if out["mix_sharpe"] <= 0 else "inconclusive")
    out["verdicts"] = {"H-PORT-1": v1, "H-PORT-2": v2, "H-PORT-3": v3}
    res["insample_registered_grid"] = out
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record_rows:
        from ai_trader.research.hypotheses import record

        note = ("deviation fix: in-sample on the registered grid from 2021-06-01 (the first row used the candidates' date "
                "intersection, 2024-05-04..); S unchanged; supersedes the first llm_in_sample row")
        data = "PORT streams (port_study.insample_registered_grid), as_of 2026-12-07T00:00Z"
        record("H-PORT-1", "llm_in_sample", v1, {k: out[k] for k in ("days", "start", "end", "mix_sharpe", "specA_sharpe", "H1_diff", "H1_p", "H1_ci")},
               note=note + "; biased upward by the in-sample selection of S", data=data)
        record("H-PORT-2", "llm_in_sample", v2, {k: out[k] for k in ("days_all_members", "sel_pearson_mean", "sel_pearson_ub", "stress_days",
                                                                     "stress_pearson_mean", "stress_pearson_ub", "sel_enb", "stress_enb")}, note=note, data=data)
        record("H-PORT-3", "llm_in_sample", v3, {"mix_sharpe": out["mix_sharpe"], "H3_mean": out["H3_mean"], "H3_p": out["H3_p"],
                                                 "dsr": {k: {kk: d[kk] for kk in ("dsr", "sr_ann", "sr0_ann", "psr0", "N")} for k, d in out["dsr"].items()}},
               note=note, data=data)
    return out


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    k = len(items)
    for i, (h, p) in enumerate(items):
        run = max(run, min(1.0, (k - i) * p))
        out[h] = run
    return out


def verdicts(res: dict) -> dict:
    IS, HO = res["seg"]["llm_in_sample"], res["seg"]["clean_holdout"]
    v: dict = {}
    # H-PORT-1
    is_pass = IS["H1_diff"] > 0 and IS["H1_p"] < 0.05
    v["H-PORT-1"] = {"llm_in_sample": "supports" if is_pass else ("contradicts" if IS["H1_diff"] <= 0 else "inconclusive"),
                     "clean_holdout": ("supports" if is_pass and HO["H1_diff"] > 0 and HO["H1_p"] < 0.05
                                       else "contradicts" if HO["H1_diff"] <= 0 else "inconclusive")}
    # H-PORT-2
    def h2(s: dict) -> tuple[bool, bool]:
        ok = s["sel_pearson_ub"] < 0.30 and s["stress_pearson_ub"] < 0.50
        bad = s["sel_pearson_mean"] > 0.30 or s["stress_pearson_mean"] > 0.50
        return ok, bad
    ok_is, bad_is = h2(IS)
    ok_ho, bad_ho = h2(HO)
    v["H-PORT-2"] = {"llm_in_sample": "supports" if ok_is else ("contradicts" if bad_is else "inconclusive"),
                     "clean_holdout": "supports" if ok_is and ok_ho else ("contradicts" if bad_ho else "inconclusive")}
    # H-PORT-3
    dsr = IS["dsr"][str(N_TRIALS)]["dsr"]
    is3 = dsr > 0.95
    v["H-PORT-3"] = {"llm_in_sample": "supports" if is3 else ("contradicts" if IS["mix_sharpe"] <= 0 else "inconclusive"),
                     "clean_holdout": ("supports" if is3 and HO["H3_mean"] > 0 and HO["H3_p"] < 0.05
                                       else "contradicts" if HO["H3_mean"] <= 0 else "inconclusive")}
    # Holm over the one-sided p's per segment (H-PORT-2 uses a bound, reported as p = n/a)
    for sg, S_ in (("llm_in_sample", IS), ("clean_holdout", HO)):
        v[f"holm_{sg}"] = holm({"H-PORT-1": S_["H1_p"], "H-PORT-3": S_["H3_p"]})
    return v


def record_all(res: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = ("PORT streams (src/ai_trader/research/port_study.py): STRESS trade layer on universe L + spec B, MTM daily, live costs + funding; "
            "carry (H-C1 rules, sensitivity), XS-MOM (TF book); vol-standardised (90d trailing sd); as_of 2026-12-07T00:00Z")
    for sg in ("llm_in_sample", "clean_holdout"):
        S_ = res["seg"][sg]
        common = {"days": S_["days"], "start": S_["start"], "end": S_["end"], "selected": res["selected"], "candidates": res["candidates"]}
        record("H-PORT-1", sg, res["verdicts"]["H-PORT-1"][sg],
               {**common, "sharpe_mix": S_["mix_sharpe"], "sharpe_specA": S_["specA_sharpe"], "diff": S_["H1_diff"], "p_one_sided": S_["H1_p"],
                "ci95": S_["H1_ci"], "holm_p": res["verdicts"][f"holm_{sg}"]["H-PORT-1"], "ew_all_candidates_sharpe": S_["ew_all_candidates_sharpe"],
                "mix_with_carry_sharpe": S_.get("mix_with_carry_sharpe")},
               note="in-sample row biased upward by the in-sample selection of S" if sg == "llm_in_sample" else "", data=data)
        record("H-PORT-2", sg, res["verdicts"]["H-PORT-2"][sg],
               {**common, "pearson_mean": S_["sel_pearson_mean"], "pearson_ub95": S_["sel_pearson_ub"], "spearman_mean": S_["sel_spearman_mean"],
                "enb": S_["sel_enb"], "stress_days": S_["stress_days"], "stress_pearson_mean": S_["stress_pearson_mean"],
                "stress_pearson_ub95": S_["stress_pearson_ub"], "stress_enb": S_["stress_enb"]}, data=data)
        m3 = {**common, "mix_mean_z": S_["H3_mean"], "p_one_sided": S_["H3_p"], "ci95": S_["H3_ci"], "sharpe_mix": S_["mix_sharpe"],
              "holm_p": res["verdicts"][f"holm_{sg}"]["H-PORT-3"]}
        if sg == "llm_in_sample":
            m3["dsr"] = {k: {kk: S_["dsr"][k][kk] for kk in ("dsr", "sr_ann", "sr0_ann", "psr0", "N")} for k in S_["dsr"]}
        record("H-PORT-3", sg, res["verdicts"]["H-PORT-3"][sg], m3, data=data)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "analyse", "insample_fix"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(), default=str)[:2000])
    elif a.cmd == "insample_fix":
        print(json.dumps(insample_registered_grid(a.record), indent=1, default=float))
    else:
        r = analyse(a.record)
        print(json.dumps({"selected": r["selected"], "verdicts": r["verdicts"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
