"""PAIRSTRESS study: the two cost survivors (PAXG_USDC ECM, IBIT_BTC ECM; MT cost) run together, loss attribution by
condition, sample coverage vs historical extremes, stress scenarios, block-bootstrap Monte Carlo and exploratory kill rules.

    python -m ai_trader.research.pairstress.study   -> data/research/pairstress/{results.json, tables.md, charts/}

Trades are the PAIRMETRICS K-fold out-of-sample trades (same fits, same cells, asserted equal to the ECMDTW cache under
fill scenario i); costs and fill scenarios come from pairmetrics.engine.evaluate unchanged. Everything is exploratory
(post-cutoff pairs, no clean holdout); no hypotheses are registered and nothing touches live code, limits or the schema.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.ecmdtw import study as ES
from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairmetrics import study as PMS
from ai_trader.research.pairstress import core as K
from ai_trader.research.pairstress import data as XD
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreadmm.fills import impact_bp

NL = chr(10)
OUT = C.ROOT / "data" / "research" / "pairstress"
PIDS = ("PAXG_USDC", "IBIT_BTC")
METH, LV = "ECM", "MT"
E0, LEVS, NSIM = 1000.0, (1, 3), 100
SCHEMES = ("ivol30", "ivolx", "fixed")
NY = "America/New_York"


# ============================================================================================ sleeves
def sleeve(pid: str) -> dict:
    ctx = G.setup(pid)
    p = ctx.p
    folds = []
    for i, sp in enumerate(C.kfold_splits(ctx.K)):
        trm, te = C.split_masks(p, ctx.hist, ctx.blocks, sp, ctx.emb)
        inp, info, *_ = ES._method_inputs(p, ctx.L, ctx.W, ctx.F, ctx.sig, trm, ctx.stops)
        pan, es, sigs, cells = inp[METH]
        zc, T = cells[ctx.cache["kfold"][i]["models"][METH][LV]["cell"]]
        rows = [(a, x, s, hi) for lo, hi in C.segments(te) for a, x, s in C.find_trades(es[T], sigs[T], pan.live, zc, T, lo, hi, None)]
        arr = np.array(rows, float).reshape(-1, 4)
        h = pan.hedge[arr[:, 0].astype(int) + 1] if len(arr) else np.zeros(0)
        tr = np.column_stack([arr[:, :3], np.where(np.isfinite(h), h, -1.0), arr[:, 3]])
        edge = tr[:, 2] * (-es[T][tr[:, 0].astype(int)])  # forecast edge of the trade's side, bp of N_A
        folds.append({"tr": tr, "te": te, "edge": edge, "T": T, "info": info})
        ev = G.evaluate(ctx, tr, te, LV, "i")
        ref = np.array(ctx.cache["kfold"][i]["models"][METH][LV]["daily"])
        assert np.abs(ev["net"][0] - ref).max() < 1e-6, (pid, i)
    return {"ctx": ctx, "folds": folds}


def run_sleeve(S: dict, scen: str, nsim: int = 1, expect: bool = False, f: float = G.F_BASE, keep=None, lv: str = LV) -> dict:
    """K-fold concatenation through pairmetrics.engine.evaluate; keep = list of boolean masks over each fold's trades."""
    ctx, evs = S["ctx"], []
    for i, fd in enumerate(S["folds"]):
        tr = fd["tr"] if keep is None else fd["tr"][keep[i]]
        evs.append(G.evaluate(ctx, tr, fd["te"], lv, scen, f=f, nsim=nsim, seed=1000 * i + 7, expect=expect))
    return PMS._cat(evs)


def trade_table(S: dict) -> pd.DataFrame:
    ctx, p = S["ctx"], S["ctx"].p
    ca, cb = np.r_[0, np.cumsum(p.ra)], np.r_[0, np.cumsum(p.rb)]
    ii = run_sleeve(S, "ii_taker", expect=True)
    i1 = run_sleeve(S, "i")
    tr = np.vstack([fd["tr"] for fd in S["folds"]])
    I, X = tr[:, 0].astype(int), tr[:, 1].astype(int)
    e0 = I + 1
    cap = 1e4 * tr[:, 2] * ((ca[X + 1] - ca[e0 + 1]) + tr[:, 3] * (cb[X + 1] - cb[e0 + 1]))
    return pd.DataFrame({"I": I, "X": X, "side": tr[:, 2], "h": tr[:, 3], "entry": p.idx[e0], "exit": p.idx[X],
                         "fold": np.concatenate([np.full(len(fd["tr"]), k) for k, fd in enumerate(S["folds"])]),
                         "edge_bp": np.concatenate([fd["edge"] for fd in S["folds"]]), "capture_bp": cap,
                         "net_ii_bp": ii["tnet"][0], "net_i_bp": i1["tnet"][0], "hold_bars": X - e0})


def dates(S: dict, days: np.ndarray) -> pd.DatetimeIndex:
    return S["ctx"].p.idx[0].normalize() + pd.to_timedelta(days, unit="D")


# ============================================================================================ conditions
def _raw(sym: str, kind: str = "last_5m") -> pd.DataFrame:
    f = PMS.C._file(f"{kind}_{sym}.parquet")
    return pd.read_parquet(f).drop_duplicates("event_ts").set_index("event_ts").sort_index()


def btc_daily() -> pd.DataFrame:
    """BTC day table (UTC): log return, same-day 5m RV, 90-day drawdown, 2σ crash/squeeze flag, modal v0 cell."""
    import polars as pl

    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.regimes import label

    k = _raw("BTCUSDT")
    lr = np.log(k.close).diff()
    rv = (lr**2).groupby(k.index.normalize()).sum() ** 0.5
    c = k.close.groupby(k.index.normalize()).last()
    r = np.log(c).diff()
    sd = r.rolling(30, min_periods=20).std().shift(1)
    dd = 1 - c / c.rolling(90, min_periods=1).max()
    h = _raw("BTCUSDT", "last_1h").reset_index()
    b = pl.from_pandas(h[["event_ts", "open", "high", "low", "close", "volume", "turnover"]]).with_columns(
        (pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"))
    b = b.with_columns(pl.col("close_ts").alias("known_ts"))
    f1 = label(add_robust_vol(enrich_bars(b)), 1.0).select("event_ts", "cell").to_pandas().set_index("event_ts")
    cell = f1.cell.dropna().groupby(f1.cell.dropna().index.normalize()).agg(lambda s: s.mode().iloc[0])
    return pd.DataFrame({"ret": r, "rv": rv, "dd90": dd, "crash": (r.abs() > 2 * sd).where(sd.notna()), "cell": cell})


def liq_daily() -> pd.Series:
    import polars as pl

    q = pl.scan_parquet(str(C.ROOT / "data" / "lake" / "liquidations" / "venue=bybit" / "**" / "*.parquet"))
    d = (q.with_columns((pl.col("price") * pl.col("size")).alias("usd"), pl.col("event_ts").dt.date().alias("d"))
         .group_by("d").agg(pl.col("usd").sum()).collect().to_pandas())
    s = d.set_index(pd.to_datetime(d.d).dt.tz_localize("UTC")).usd.sort_index()
    return s.iloc[1:-1]  # partial first / last day


def session_of(ts: pd.DatetimeIndex) -> np.ndarray:
    t = ts.tz_convert(NY)
    mins = t.hour * 60 + t.minute
    wk = t.day_of_week >= 5
    us = (~wk) & (mins >= 570) & (mins < 960)
    return np.where(wk, "weekend", np.where(us, "us_cash", "off_hours"))


def us_close_moves(btc5: pd.Series) -> pd.DataFrame:
    """Per US trading day: BTC log move from the previous US close (16:00 NY) to the open (09:30 NY)."""
    t = btc5.index.tz_convert(NY)
    s = pd.Series(btc5.to_numpy(), index=t)
    days = sorted({d for d in t.normalize().unique() if d.day_of_week < 5})
    rows = []
    for a, b in zip(days[:-1], days[1:]):
        pc = s.asof(a + pd.Timedelta(hours=16))
        op = s.asof(b + pd.Timedelta(hours=9, minutes=30))
        if np.isfinite(pc) and np.isfinite(op):
            rows.append((b.tz_convert("UTC").normalize(), math.log(op / pc)))
    return pd.DataFrame(rows, columns=["date", "move"]).set_index("date")


def rolling_kappa(S: dict, win_days: int = 7) -> pd.DataFrame:
    """Past-only 7-day VECM (p = 1, β = 1) refit at each day start: κ = α_A − β α_B, half-life (h); flip = κ >= 0."""
    p, L = S["ctx"].p, S["ctx"].L
    out = []
    for dd in np.unique(p.day)[win_days:]:
        m = (p.day >= dd - win_days) & (p.day < dd) & p.live
        if m.sum() < 500:
            continue
        try:
            v = E.fit_vecm(L, p.live, m, 1.0, None, p=1)
        except Exception:  # noqa: BLE001
            continue
        k = v.kappa
        hl = math.log(2) / -math.log1p(k) * 5 / 60 if -1 < k < 0 else float("inf")
        out.append((dd, k, hl))
    df = pd.DataFrame(out, columns=["day", "kappa", "hl_h"])
    df.index = dates(S, df.day.to_numpy())
    return df


def conditions(pid: str, S: dict, T: pd.DataFrame, days: pd.DatetimeIndex, btc: pd.DataFrame, liq: pd.Series, ext: dict) -> tuple[dict, dict, dict]:
    """Day-level and trade-level 0/1 condition flags (NaN = not observed) + the raw driver values for coverage."""
    p = S["ctx"].p
    ps = p.ps
    D, Tr, raw = {}, {}, {}
    b = btc.reindex(days)
    for c in sorted(b.cell.dropna().unique()):
        D[f"regime:v0 {c}"] = (b.cell == c).astype(float).where(b.cell.notna())
    D["regime:v0 down cells R7-9"] = b.cell.isin(["R7", "R8", "R9"]).astype(float).where(b.cell.notna())
    D["regime:v0 high-vol cells R3/R6/R9"] = b.cell.isin(["R3", "R6", "R9"]).astype(float).where(b.cell.notna())
    t = K.terciles(b.rv)
    D["regime:BTC RV top tercile"] = (t == 2).astype(float).where(t.notna())
    D["regime:BTC RV bottom tercile"] = (t == 0).astype(float).where(t.notna())
    D["regime:BTC drawdown > 20 % (90d)"] = (b.dd90 > 0.20).astype(float)
    D["regime:BTC crash/squeeze day |r| > 2σ"] = b.crash.astype(float)
    lq = liq.reindex(days)
    D["regime:large liquidation day (top quintile, Nov-Dec only)"] = (lq > liq.quantile(0.8)).astype(float).where(lq.notna())
    raw.update({"btc_abs_ret": b.ret.abs(), "btc_dd90": b.dd90, "liq_usd": lq})
    D["calendar:weekend (UTC Sat/Sun)"] = pd.Series((days.day_of_week >= 5).astype(float), index=days)
    # funding
    idx = p.idx
    fd = pd.DataFrame({"fa": p.fa, "fb": p.fb}, index=idx)
    fday = fd.groupby(idx.normalize()).sum().reindex(days)
    for leg, sym in (("fa", ps.a), ("fb", ps.b)):
        t = K.terciles(fday[leg].abs())
        D[f"micro:|funding| top tercile {sym}"] = (t == 2).astype(float).where(t.notna())
        ev = fd[leg][fd[leg] != 0]
        flip = (np.sign(ev) != np.sign(ev.shift(1))) & ev.shift(1).notna()
        D[f"micro:funding flip {sym}"] = pd.Series(flip.groupby(ev.index.normalize()).any().reindex(days).fillna(False).astype(float).to_numpy(), index=days)
        raw[f"funding_abs_max_{sym}"] = fd[leg].abs().groupby(idx.normalize()).max().reindex(days)
    thin = ps.a if p.thin == "a" else ps.b
    k = _raw(thin).reindex(idx)
    hl = ((k.high - k.low) / k.close * 1e4).where(p.live)
    to = k.turnover
    t = K.terciles(hl.groupby(idx.normalize()).mean().reindex(days))
    D[f"micro:thin-leg bar range top tercile ({thin})"] = (t == 2).astype(float).where(t.notna())
    t = K.terciles(to.groupby(idx.normalize()).sum().reindex(days))
    D[f"micro:thin-leg turnover bottom tercile ({thin})"] = (t == 0).astype(float).where(t.notna())
    raw["thin_range_bp"] = hl
    e = T.I.to_numpy() + 1
    Tr["calendar:entry US cash session"] = (T.session == "us_cash").astype(float)
    Tr["calendar:entry US off-hours (weekday)"] = (T.session == "off_hours").astype(float)
    Tr["calendar:entry weekend"] = (T.session == "weekend").astype(float)
    hr = pd.Series(hl.to_numpy()[e - 1]).rolling(1).mean()
    t = K.terciles(hr)
    Tr[f"micro:thin-leg entry-bar range top tercile ({thin})"] = (t == 2).astype(float).where(t.notna()).to_numpy()
    stale = (k.volume.fillna(0) == 0).to_numpy()
    T["stale_sig"], T["stale_entry"], T["stale_exit"] = stale[e - 1], stale[e], stale[T.X.to_numpy()]
    Tr[f"micro:thin leg did not trade in the signal bar ({thin})"] = T.stale_sig.astype(float).to_numpy()
    Tr[f"micro:thin leg did not trade in the exit bar ({thin})"] = T.stale_exit.astype(float).to_numpy()
    raw["thin_stale_share"] = float(stale[p.live].mean())
    to1h = to.rolling(12, min_periods=1).sum().to_numpy()[e - 1]
    t = K.terciles(pd.Series(to1h))
    Tr[f"micro:thin-leg 1h turnover bottom tercile ({thin})"] = (t == 0).astype(float).where(t.notna()).to_numpy()
    # pair-specific
    if pid == "PAXG_USDC":
        u = ext["usdc_1h"].close
        ub = (np.log(u).abs() * 1e4)
        ubd = ub.groupby(ub.index.normalize()).max().reindex(days)
        t = K.terciles(ubd)
        D["pair:USDC/USDT basis top tercile (daily max |log|)"] = (t == 2).astype(float).where(t.notna())
        raw["usdc_basis_bp"] = ubd
        pg = _raw("PAXGUSDT").close.reindex(idx).ffill()
        grv = (np.log(pg).diff() ** 2).groupby(idx.normalize()).sum().reindex(days) ** 0.5
        t = K.terciles(grv)
        D["pair:gold (PAXG) RV top tercile"] = (t == 2).astype(float).where(t.notna())
        gc = ext["gold_1d"]
        gap = np.log(gc.open / gc.close.shift(1)).abs()
        gd = gap.reindex(days)
        D["pair:gold futures open gap > 1 %"] = (gd > 0.01).astype(float).where(gd.notna())
        gr = np.log(gc.close).diff().abs().reindex(days)
        D["pair:gold futures |day| > 3 %"] = (gr > 0.03).astype(float).where(gr.notna())
        raw.update({"gold_abs_day": gr, "gold_gap": gd, "paxg_rv": grv})
        ue = ub.reindex(T.entry.dt.floor("h") - pd.Timedelta(hours=1)).to_numpy()  # last closed 1h bar
        T["usdc_basis_bp"] = ue
        t = K.terciles(pd.Series(ue))
        Tr["pair:USDC basis at entry top tercile"] = (t == 2).astype(float).where(t.notna()).to_numpy()
    else:
        ix = _raw("IBITUSDT", "index_5m").close.reindex(idx)
        last = _raw("IBITUSDT").close.reindex(idx)
        prem = (np.log(last / ix) * 1e4)
        us = pd.Series(session_of(idx) == "us_cash", index=idx)
        pd_ = prem.where(us).abs().groupby(idx.normalize()).mean().reindex(days)
        t = K.terciles(pd_)
        D["pair:IBIT perp premium to index top tercile (US hours)"] = (t == 2).astype(float).where(t.notna())
        raw["ibit_prem_bp"] = prem.where(us)
        T["prem_bp"] = prem.to_numpy()[e - 1]
        t = K.terciles(T.prem_bp.abs())
        Tr["pair:|perp premium| at entry top tercile"] = (t == 2).astype(float).where(t.notna()).to_numpy()
        ib = ext["ibit_1d"]
        og = np.log(ib.open / ib.close.shift(1)).abs().reindex(days)
        t = K.terciles(og)
        D["pair:IBIT US-open gap top tercile"] = (t == 2).astype(float).where(t.notna())
        raw["ibit_open_gap"] = og
        mv = us_close_moves(_raw("BTCUSDT").close).move
        sd = mv.rolling(30, min_periods=10).std().shift(1)
        z = (mv / sd).reindex(days)
        D["pair:BTC move while cash closed > 1σ"] = (z.abs() > 1).astype(float).where(z.notna())
        raw["btc_offhours_move"] = mv.reindex(days)
        # per trade: BTC move since the last US close at entry, in daily σ
        btc = _raw("BTCUSDT").close
        bt = btc.reindex(idx).ffill()
        tny = T.entry.dt.tz_convert(NY)
        lastclose = [_last_us_close(x) for x in tny]
        pc = btc.asof(pd.DatetimeIndex(lastclose).tz_convert("UTC")) if len(T) else np.zeros(0)
        sdd = btc_daily_sd(btc).reindex(T.entry.dt.normalize()).to_numpy()
        T["btc_since_close_sd"] = np.log(bt.to_numpy()[e - 1] / np.asarray(pc, float)) / sdd
        off = T.session != "us_cash"
        Tr["pair:off-hours entry with |BTC since US close| > 1σ"] = ((T.btc_since_close_sd.abs() > 1) & off).astype(float).to_numpy()
    # model
    kp = S["kappa"].reindex(days)
    D["model:rolling 7d κ >= 0 (error correction lost)"] = (kp.kappa >= 0).astype(float).where(kp.kappa.notna())
    med = kp.hl_h[np.isfinite(kp.hl_h)].median()
    D["model:half-life > 3x median or κ >= 0"] = ((kp.hl_h > 3 * med) | (kp.kappa >= 0)).astype(float).where(kp.kappa.notna())
    raw["kappa"], raw["hl_h"] = kp.kappa, kp.hl_h
    fe = (T.capture_bp - T.edge_bp).abs()
    t = K.terciles(fe)
    Tr["model:|forecast error| top tercile (ex post, mechanical)"] = (t == 2).astype(float).to_numpy()
    for k_, v in D.items():  # day flags onto trades by entry date
        Tr.setdefault(k_, v.reindex(T.entry.dt.normalize()).to_numpy())
    return D, Tr, raw


def _last_us_close(x: pd.Timestamp) -> pd.Timestamp:
    d = x.normalize() if x.hour >= 16 else x.normalize() - pd.Timedelta(days=1)
    while d.day_of_week >= 5:
        d -= pd.Timedelta(days=1)
    return d + pd.Timedelta(hours=16)


def btc_daily_sd(btc5: pd.Series) -> pd.Series:
    c = btc5.groupby(btc5.index.normalize()).last()
    return np.log(c).diff().rolling(30, min_periods=20).std().shift(1)


# ============================================================================================ coverage
def coverage(sl: dict, ext: dict, btc_all: pd.DataFrame) -> list[dict]:
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    lk = Lake()
    asof = datetime(2026, 12, 9, tzinfo=UTC)
    b1 = lk.read_asof("bars", asof, symbols=["BTCUSDT"], start=datetime(2019, 1, 1, tzinfo=UTC),
                      filters={"venue": "bybit", "freq": "1d", "price_type": "last"}, columns=["event_ts", "close"]).to_pandas()
    b1 = b1.drop_duplicates("event_ts").set_index("event_ts").close.sort_index()
    br = np.log(b1).diff()
    bdd = (1 - b1 / b1.cummax()).max()
    fu = lk.read_asof("funding", asof, start=datetime(2019, 1, 1, tzinfo=UTC), filters={"venue": "bybit"}).to_pandas()
    fmax = fu.groupby("symbol").rate.apply(lambda s: s.abs().max())
    btc_fmax = float(fmax.get("BTCUSDT", np.nan))
    n_sym_1pct = int((fmax >= 0.01).sum())
    h1 = _raw("BTCUSDT", "last_1h").close
    lk_h = lk.read_asof("bars", asof, symbols=["BTCUSDT"], start=datetime(2019, 1, 1, tzinfo=UTC),
                        filters={"venue": "bybit", "freq": "1h", "price_type": "last"}, columns=["event_ts", "close"]).to_pandas()
    h_all = lk_h.drop_duplicates("event_ts").set_index("event_ts").close.sort_index() if len(lk_h) else h1
    off_all = us_close_moves(h_all).move
    gc = ext["gold_1d"]
    gr = np.log(gc.close).diff()
    gg = np.log(gc.open / gc.close.shift(1))
    ib = ext["ibit_1d"]
    ig = np.log(ib.open / ib.close.shift(1))
    u23 = ext["usdc_1h_2023"]
    ud = ext["usdc_1d"]
    rows = []

    def row(driver, pid, n_in, n_tot, s_ext, h_ext, covered, note=""):
        rows.append({"driver": driver, "pair": pid, "n_in_condition": n_in, "n_sample": n_tot, "sample_extreme": s_ext,
                     "historical_extreme": h_ext, "covered": covered, "note": note})

    for pid, s in sl.items():
        raw, days, T = s["raw"], s["days"], s["T"]
        nd = len(days)
        a = raw["btc_abs_ret"]
        row("BTC |1d return|", pid, int((s["D"]["regime:BTC crash/squeeze day |r| > 2σ"] > 0).sum()), nd,
            f"{a.max():.1%} ({a.idxmax():%Y-%m-%d})", f"{br.abs().max():.1%} ({br.abs().idxmax():%Y-%m-%d}, lake since 2020-03-25); "
            "2020-03-12 ≈ −39 % is before the lake starts", "partly" if a.max() > 0.08 else "no",
            "2σ days in sample; the 2020-03, 2021-05 and 2022-06/11 crashes are not in either pair's sample")
        row("BTC drawdown from 90d high", pid, int((raw["btc_dd90"] > 0.2).sum()), nd, f"{raw['btc_dd90'].max():.1%}",
            f"{bdd:.1%} peak-to-trough (lake)", "partly" if raw["btc_dd90"].max() > 0.2 else "no", "the 2026-11 selloff is in sample")
        lq = raw["liq_usd"].dropna()
        row("Large liquidation day", pid, int(len(lq)), nd, f"${lq.max() / 1e6:.0f}M/day (lake, Bybit, from 2026-11-08)" if len(lq) else "n/a",
            "2025-10-10: about $19B across venues (not in our data)", "no", "liquidation data only cover the last month")
        fa = max(raw[k].max() for k in raw if k.startswith("funding_abs_max_"))
        row("Funding spike per settlement", pid, int(sum((raw[k] >= 0.01).sum() for k in raw if k.startswith("funding_abs_max_"))), nd,
            f"{fa:.3%}", f"BTCUSDT {btc_fmax:.3%}; {n_sym_1pct} Bybit symbols ever reached >= 1 % (lake)", "no" if fa < 0.01 else "yes")
        rg = raw["thin_range_bp"]
        row("Thin-leg 5m bar range (spread proxy)", pid, int((rg > 50).sum()), int(rg.notna().sum()),
            f"max {rg.max():.0f} bp, median {rg.median():.1f} bp", "n/a (no long book history)", "partly",
            "5m bars with range > 50 bp; L1 depth has only a handful of snapshots, so depth stress is not observable")
        gap = (~s["ctx"].p.live).astype(int)
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, gap, 0]) != 0))[::2] if gap.any() else np.array([0])
        row("Exchange outage / no-print gap (both legs)", pid, int((runs * 5 >= 60).sum()), nd, f"longest gap {runs.max() * 5} min",
            "Bybit had no multi-hour outage in our data; venue outages of 1-4 h are documented elsewhere", "no",
            "gap runs of non-live bars; includes IBIT/TradFi off-session halts")
        row("Thin leg has no trade in the 5m bar (stale last price)", pid, int(T.stale_sig.sum()), len(T),
            f"{raw['thin_stale_share']:.0%} of live bars", "n/a", "n/a", "trades whose signal bar had no thin-leg print (n in) of all trades")
        kp = raw["kappa"]
        row("Rolling 7d κ >= 0 (no error correction)", pid, int((kp >= 0).sum()), int(kp.notna().sum()), f"max κ {kp.max():.4f}/bar",
            "n/a", "partly", "")
        if pid == "PAXG_USDC":
            ub = raw["usdc_basis_bp"]
            row("USDC/USDT depeg", pid, int((ub > 20).sum()), int(ub.notna().sum()), f"{ub.max():.0f} bp",
                f"USDCUSDT low {u23.low.min():.4f} on {u23.low.idxmin():%Y-%m-%d %H:%M} (−{-math.log(u23.low.min()) * 1e4:.0f} bp); "
                f"daily-close low since 2022-06 {ud.close.min():.4f}", "no", "days with basis > 20 bp")
            g = raw["gold_abs_day"].dropna()
            row("Gold |1d move| (GC=F)", pid, int((g > 0.05).sum()), int(len(g)), f"{g.max():.1%} ({g.idxmax():%Y-%m-%d})",
                f"{gr.abs().max():.1%} ({gr.abs().idxmax():%Y-%m-%d}); {(gr.abs() > 0.05).sum()} days > 5 % since 2000",
                "yes" if g.max() > 0.05 else "no", "the January 2026 gold crash is inside the PAXG sample")
            gg_s = raw["gold_gap"].dropna()
            row("Gold futures open gap", pid, int((gg_s > 0.01).sum()), int(len(gg_s)), f"{gg_s.max():.1%}",
                f"{gg.abs().max():.1%} ({gg.abs().idxmax():%Y-%m-%d})", "partly")
        else:
            pr = raw["ibit_prem_bp"].abs()
            row("IBIT perp premium to index (US hours)", pid, int((pr > 50).sum()), int(pr.notna().sum()), f"{pr.max():.0f} bp",
                "no NAV history; ETF premium spikes of 1-2 % happened at the Jan-2024 launch", "unknown", "5m bars with |prem| > 50 bp")
            og = raw["ibit_open_gap"].dropna()
            row("IBIT US-open gap", pid, int((og > 0.03).sum()), int(len(og)), f"{og.max():.1%}",
                f"{ig.abs().max():.1%} ({ig.abs().idxmax():%Y-%m-%d}, since 2024-01-11)", "yes" if og.max() >= 0.8 * ig.abs().max() else "partly")
            om = raw["btc_offhours_move"].abs().dropna()
            row("BTC move while US cash closed", pid, int((om > 0.05).sum()), int(len(om)), f"{om.max():.1%}",
                f"{off_all.abs().max():.1%} ({off_all.abs().idxmax():%Y-%m-%d}, lake 1h since 2020)", "yes" if om.max() >= 0.8 * off_all.abs().max() else "partly")
    return rows


# ============================================================================================ main
def run() -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "charts").mkdir(exist_ok=True)
    XD.fetch_all()
    ext = {k: XD.load(k) for k in ("usdc_1d", "usdc_1h_2023", "usdc_1h", "gold_1d", "ibit_1d")}
    btc = btc_daily()
    liq = liq_daily()
    sl, res = {}, {"segment": "exploratory_post_cutoff", "method": METH, "level": LV, "E0": E0}
    for pid in PIDS:
        S = sleeve(pid)
        S["T"] = trade_table(S)
        S["T"]["session"] = session_of(pd.DatetimeIndex(S["T"].entry))
        S["kappa"] = rolling_kappa(S)
        ci = run_sleeve(S, "i")
        cii = run_sleeve(S, "ii_taker", nsim=NSIM)
        cex = run_sleeve(S, "ii_taker", expect=True)
        S["days"] = dates(S, ci["days"])
        S["hbar"] = float(np.median(np.abs(S["T"].h)))
        S["net"] = {"i": ci["net"], "ii_taker": cii["net"], "ii_exp": cex["net"]}
        S["comps_exp"] = {k: v[0] for k, v in cex["comps"].items()}
        S["D"], S["Tr"], S["raw"] = conditions(pid, S, S["T"], S["days"], btc, liq, ext)
        sl[pid] = S
        print(pid, "trades", len(S["T"]), "days", len(S["days"]), round(time.time() - t0), flush=True)
    res["sleeves"] = {pid: {"start": str(S["days"][0].date()), "end": str(S["days"][-1].date()), "days": len(S["days"]),
                            "trades": len(S["T"]), "hbar": S["hbar"], "listing_first_bar": {
                                S["ctx"].p.ps.a: str(PMS.C.klines(S["ctx"].p.ps.a).index.min()),
                                S["ctx"].p.ps.b: str(PMS.C.klines(S["ctx"].p.ps.b).index.min())}} for pid, S in sl.items()}
    # ---------------------------------------------------------------- 1. combined book
    idx = sl["PAXG_USDC"]["days"].union(sl["IBIT_BTC"]["days"])
    ov = sl["PAXG_USDC"]["days"].intersection(sl["IBIT_BTC"]["days"])

    def frame(sc: str, s: int, L: float) -> pd.DataFrame:
        return pd.DataFrame({pid: pd.Series(S["net"][sc][min(s, S["net"][sc].shape[0] - 1)] / 1e4 * L / (1 + S["hbar"]), index=S["days"])
                             for pid, S in sl.items()}).reindex(idx)

    book, paths = {}, {}
    for sc, ns in (("i", 1), ("ii_taker", NSIM), ("ii_exp", 1)):
        for L in LEVS:
            for sch in SCHEMES:
                Xf, Xo, Ws = [], [], []
                for s in range(ns):
                    R = frame(sc, s, L)
                    br, w = K.combine(R, sch)
                    Xf.append(br.to_numpy())
                    Xo.append(br.reindex(ov).to_numpy())
                    Ws.append(w)
                key = f"{sc}|L{L}|{sch}"
                book[key] = {"full": K.med_sheets(np.array(Xf), idx), "overlap": K.med_sheets(np.array(Xo), ov),
                             "w_mean": {k: float(v) for k, v in Ws[0].mean().items()}}
                paths[key] = np.array(Xf)
            for pid, S in sl.items():  # standalone sleeves for reference
                X = S["net"][sc] / 1e4 * L / (1 + S["hbar"])
                book[f"{sc}|L{L}|{pid}"] = {"full": K.med_sheets(X, S["days"])}
    res["book"] = book
    # correlations
    cols = {f"{pid} {sc}": pd.Series(S["net"][sc][0], index=S["days"]) for pid, S in sl.items() for sc in ("i", "ii_exp")}
    cols["BOOK ivol30 ii_exp"] = pd.Series(paths["ii_exp|L1|ivol30"][0], index=idx)
    try:
        from ai_trader.research import port_study as PS

        wide = PS.load_streams()[0].to_pandas().set_index("date")
        sa = wide[PS.SPEC_A].dropna()
        sa.index = pd.DatetimeIndex(sa.index).tz_localize("UTC")
        cols["SPEC_A"] = sa
    except Exception as e:  # noqa: BLE001
        res["spec_a_error"] = repr(e)
    Dc = pd.DataFrame(cols)
    cr = Dc.corr(min_periods=20)
    res["corr"] = {a: {b: (None if not np.isfinite(cr.loc[a, b]) else round(float(cr.loc[a, b]), 3)) for b in cr} for a in cr}
    res["corr_overlap_days"] = {a: int(Dc[[a, "SPEC_A"]].dropna().shape[0]) if "SPEC_A" in Dc else 0 for a in Dc}
    # ---------------------------------------------------------------- 2. attribution
    attr = []
    bk = pd.Series(paths["ii_exp|L1|ivol30"][0] * 1e4, index=idx)  # book daily, bp of equity
    for pid, S in sl.items():
        yd = S["net"]["ii_exp"][0]
        yt = S["T"].net_ii_bp.to_numpy()
        for name, flag in S["D"].items():
            r = K.hac_diff(yd, flag.to_numpy(), 5)
            attr.append({"pair": pid, "unit": "day (bp of N_A)", "condition": name, **r})
            rb = K.hac_diff(bk.reindex(S["days"]).to_numpy(), flag.to_numpy(), 5)
            attr.append({"pair": f"BOOK via {pid}", "unit": "day (bp of equity, ivol30 L1)", "condition": name, **rb})
        o = np.argsort(S["T"].entry.to_numpy())
        for name, flag in S["Tr"].items():
            r = K.hac_diff(yt[o], np.asarray(flag, float)[o], 10)
            attr.append({"pair": pid, "unit": "trade (bp of N_A)", "condition": name, **r})
    q = K.bh([a["p"] for a in attr])
    for a, qq in zip(attr, q):
        a["q_bh"] = qq
    res["attribution"] = attr
    sd = {}
    for pid, S in sl.items():
        T = S["T"]
        both = ~T.stale_entry & ~T.stale_exit
        grp = {"all": np.ones(len(T), bool), "signal bar stale": T.stale_sig.to_numpy(), "signal bar printed": ~T.stale_sig.to_numpy(),
               "entry and exit bars both printed": both.to_numpy(), "entry or exit bar stale": ~both.to_numpy()}
        sd[pid] = {k: {"n": int(m.sum()), "net_i_bp": float(T.net_i_bp[m].mean()) if m.any() else None,
                       "net_ii_bp": float(T.net_ii_bp[m].mean()) if m.any() else None, "hit_ii": float((T.net_ii_bp[m] > 0).mean()) if m.any() else None,
                       "t_ii": float(T.net_ii_bp[m].mean() / T.net_ii_bp[m].std(ddof=1) * math.sqrt(m.sum())) if m.sum() > 2 else None}
                   for k, m in grp.items()}
    res["stale_diag"] = sd
    # ---------------------------------------------------------------- 3. coverage
    res["coverage"] = coverage(sl, ext, btc)
    # ---------------------------------------------------------------- 4. scenarios
    res["scenarios"], res["budget30"] = scenarios(sl, ext)
    res["lat"] = {pid: S["lat"] for pid, S in sl.items()}
    res["phi"] = {pid: S.get("phi") for pid, S in sl.items()}
    # ---------------------------------------------------------------- 4b. Monte Carlo
    mc = {}
    for key in ("ii_taker|L1|ivol30", "ii_taker|L3|ivol30", "ii_taker|L1|fixed", "i|L1|ivol30"):
        X = paths[key]
        mc[key + "|full"] = K.mc_summary(X, n_paths=5000, seed=1)
        mc[key + "|overlap"] = K.mc_summary(X[:, np.isin(idx, ov)], n_paths=5000, seed=2)
    for pid, S in sl.items():
        mc[f"ii_taker|L1|{pid}"] = K.mc_summary(S["net"]["ii_taker"] / 1e4 / (1 + S["hbar"]), n_paths=5000, seed=3)
    res["mc"] = mc
    # ---------------------------------------------------------------- 5. kill rules + daily $ stops
    res["kill"] = kill_rules(sl, idx, ext)
    res["daily_stop"] = stops(sl, res["budget30"])
    res["charts"] = charts(sl, paths, idx, res)
    res["secs"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1, default=str), encoding="utf-8")
    (OUT / "tables.md").write_text(tables(res), encoding="utf-8")
    print("done", res["secs"], flush=True)
    return res


# ============================================================================================ scenarios
def _liq(sym: str) -> dict:
    try:
        return PMS.leg_liquidity(sym)
    except Exception:  # noqa: BLE001
        return {"l1_usd": 0.0, "depth25_side_usd": 0.0, "v1m_usd": 0.0, "sigma1m_bp": 0.0}


def scenarios(sl: dict, ext: dict) -> tuple[list[dict], dict]:
    """$ loss per scenario per sleeve at E0 = $1,000, L = 1 and 3, standalone (w = 1) and in a 50/50 book (w = 0.5).
    `per_usd` = loss per $1 of leg-A notional (for budget sizing)."""
    rows = []
    u23 = ext["usdc_1h_2023"]
    for pid, S in sl.items():
        p, T, hb = S["ctx"].p, S["T"], S["hbar"]
        days = len(S["days"])
        tpd = len(T) / days
        thin = p.ps.a if p.thin == "a" else p.ps.b
        lq = _liq(thin)
        d = pd.Series(p.d, index=p.idx).where(p.live)
        d1h = (d - d.shift(12)).abs() * 1e4
        dr = (d.groupby(p.idx.normalize()).max() - d.groupby(p.idx.normalize()).min()) * 1e4
        losers = T.net_ii_bp[T.net_ii_bp < 0]
        comps = S["comps_exp"]
        sc = []
        sc.append(("synthetic", "−10 % gap on one leg, other leg flat (hedge break), position open", 0.10, "trade"))
        sc.append(("synthetic", "pair spread blows out to 5x its p95 daily range against an open position",
                   4 * float(dr.quantile(0.95)) / 1e4, "trade"))
        slip_day = -comps["slip"]
        sc.append(("synthetic", "bid/ask spread 5x for 1 day (worst sample day's slippage x 4 extra)", 4 * float(slip_day.max()) / 1e4, "day"))
        imp0 = impact_bp(1.0, lq["sigma1m_bp"], lq["v1m_usd"], lq["depth25_side_usd"])
        sc.append(("synthetic", "L1 / 25 bp depth −90 % (extra taker impact, 2 thin-leg fills per trade, max trades/day)", None, "depth"))
        tex = run_sleeve(S, "ii_taker", expect=True, f=0.0)["net"][0]
        base = S["net"]["ii_exp"][0]
        tt = run_sleeve(S, "i", lv="TT")["net"][0]
        delay = run_sleeve(S, "ii_taker", expect=True, f=0.0)["comps"]["delay"][0]
        lat30 = tt + math.sqrt(30 / 300) * delay
        sc.append(("synthetic", "maker fill 0 %, 5-min taker completion (worst sample day vs base)", float(max(0.0, (base - tex).max())) / 1e4, "day"))
        sc.append(("synthetic", "funding spike 2 %/8h on one leg, 1 settlement while open", 0.02, "trade"))
        sc.append(("synthetic", "funding spike 2 %/8h, held to the 24 h time stop (3 settlements)", 0.06, "trade"))
        sc.append(("synthetic", "exchange outage 1 h with a position open (worst sample 1h |Δd|)", float(d1h.max()) / 1e4, "trade"))
        sc.append(("synthetic", "α flips, no reversion for 10 days: every trade loses the mean losing-trade bp",
                   10 * tpd * float(-losers.mean()) / 1e4, "10 days"))
        sc.append(("synthetic", "α flips, 10 days at the p10 losing trade", 10 * tpd * float(-losers.quantile(0.1)) / 1e4, "10 days"))
        if pid == "PAXG_USDC":
            u = float(u23.low.min())
            dp = K.depeg_loss(1.0 * max(hb, 1.0), u)
            sc.append(("historical", f"USDC depeg 2023-03-11 path (USDC low {u:.4f}) on the USDC-quoted leg, wrong side", dp["leg"], "episode"))
            sc.append(("historical", "  + collateral: half the account equity held as USDC (per $ of N_A at L = 1)", (1 - u) * 1.0, "episode"))
            gc = ext["gold_1d"]
            gr = float(np.log(gc.close).diff().abs().max())
            ra, rb = pd.Series(p.ra).where(p.live), pd.Series(p.rb).where(p.live)
            big = ra.abs() > ra.abs().quantile(0.999)
            phi = float(np.clip((rb[big] / ra[big]).median(), 0, 1))
            sc.append(("historical", f"largest gold day since 2000 ({gr:.1%}) with the thin leg following {phi:.2f} in the bar", gr * (1 - phi), "trade"))
            S["phi"] = phi
        else:
            mv = us_close_moves(_raw("BTCUSDT").close).move
            pl_ = _raw("IBITUSDT").close
            per = []
            for dte in mv.index:
                a = pd.Timestamp(dte.date(), tz=NY)
                op = (a + pd.Timedelta(hours=9, minutes=25)).tz_convert("UTC")
                pc_ = (a - pd.Timedelta(days=1 if a.day_of_week > 0 else 3) + pd.Timedelta(hours=15, minutes=55)).tz_convert("UTC")
                try:
                    per.append((math.log(pl_.asof(op) / pl_.asof(pc_)), mv.loc[dte]))
                except (KeyError, ValueError, ZeroDivisionError):
                    pass
            pr = np.array([x for x in per if np.isfinite(x[0]) and np.isfinite(x[1])])
            phi = float(np.polyfit(pr[:, 1], pr[:, 0], 1)[0]) if len(pr) > 10 else 1.0
            from datetime import UTC, datetime

            from ai_trader.storage.lake import Lake

            lk = Lake().read_asof("bars", datetime(2026, 12, 9, tzinfo=UTC), symbols=["BTCUSDT"], start=datetime(2019, 1, 1, tzinfo=UTC),
                                  filters={"venue": "bybit", "freq": "1h", "price_type": "last"}, columns=["event_ts", "close"]).to_pandas()
            hall = lk.drop_duplicates("event_ts").set_index("event_ts").close.sort_index()
            off_all = us_close_moves(hall).move
            worst = float(off_all.abs().max())
            sc.append(("historical", f"worst BTC move while US cash closed since 2020 ({worst:.1%}, {off_all.abs().idxmax():%Y-%m-%d}), perp follows β={phi:.2f}",
                       worst * abs(1 - phi), "trade"))
            snap = (d.shift(-1) - d).abs()
            opn = pd.Series(session_of(p.idx), index=p.idx)
            o_bars = (opn == "us_cash") & (opn.shift(1) != "us_cash")
            sn = float(snap[o_bars].max()) if o_bars.any() else 0.0
            scale = worst / max(float(mv.abs().max()), 1e-9)
            sc.append(("historical", f"US-open snap of d: sample worst {sn * 1e4:.0f} bp scaled by the historical / sample off-hours BTC move ({scale:.1f}x)",
                       sn * scale, "trade"))
            S["phi"] = phi
        for kind, name, per_usd, unit in sc:
            for L in LEVS:
                for w, tag in ((1.0, "standalone"), (0.5, "50/50 book")):
                    na = K.notional_a(E0, L, w, hb)
                    if per_usd is None:  # depth scenario
                        imp1 = impact_bp(na, lq["sigma1m_bp"], lq["v1m_usd"], lq["depth25_side_usd"] * 0.1)
                        imp0n = impact_bp(na, lq["sigma1m_bp"], lq["v1m_usd"], lq["depth25_side_usd"])
                        per_trade = 2 * (imp1 - imp0n) / 1e4 * na if lq["depth25_side_usd"] > 0 else float("nan")
                        mx = int(pd.Series(1, index=T.entry.dt.normalize()).groupby(level=0).sum().max())
                        loss_trade, loss_day = per_trade, per_trade * mx
                        pu = loss_day / na
                    else:
                        loss = per_usd * na
                        loss_trade = loss if unit in ("trade", "episode") else None
                        loss_day = loss
                        pu = per_usd
                    rows.append({"pair": pid, "kind": kind, "scenario": name, "unit": unit, "L": L, "weight": tag, "N_A": round(na, 2),
                                 "loss_usd": round(loss_day, 2), "loss_bp_equity": round(loss_day / E0 * 1e4, 1),
                                 "per_trade_usd": None if loss_trade is None else round(loss_trade, 2),
                                 "within_2usd_trade": None if loss_trade is None else bool(loss_trade <= 2.0),
                                 "within_10usd_day": bool(loss_day <= 10.0), "within_30usd_day": bool(loss_day <= 30.0),
                                 "max_NA_for_30usd": round(K.size_for_budget(pu, 30.0), 0), "max_NA_for_2usd_trade": round(K.size_for_budget(pu, 2.0), 0)})
        S["lat"] = {"base_ii_exp_bp_day": float(base.mean()), "maker0_5min_bp_day": float(tex.mean()), "tt_0s_bp_day": float(tt.mean()),
                    "lat30s_bp_day": float(lat30.mean()), "sharpe_base": K.ann_sharpe(base), "sharpe_maker0_5min": K.ann_sharpe(tex),
                    "sharpe_lat30s": K.ann_sharpe(lat30), "sharpe_tt": K.ann_sharpe(tt), "imp_bp_1usd": imp0, "liq": lq}
    # $30/day budget sizing: binding scenario per pair (excluding the collateral line, which is an account choice)
    bud = {}
    for pid, S in sl.items():
        rr = [r for r in rows if r["pair"] == pid and r["L"] == 1 and r["weight"] == "standalone" and "collateral" not in r["scenario"]]
        binding = min([r for r in rr if np.isfinite(r["max_NA_for_30usd"])], key=lambda r: r["max_NA_for_30usd"])
        na = float(binding["max_NA_for_30usd"])
        lq = S["lat"]["liq"]
        cap = lq.get("l1_usd", 0.0) or float("nan")
        mean_bp = float(S["net"]["ii_exp"][0].mean())
        na_eff = min(na, cap) if np.isfinite(cap) and cap > 0 else na
        bud[pid] = {"binding_scenario": binding["scenario"], "N_A_max": na, "thin_leg_L1_usd": cap, "N_A_used": na_eff,
                    "N_B_used": na_eff * S["hbar"], "exp_usd_day": mean_bp / 1e4 * na_eff, "exp_usd_year": mean_bp / 1e4 * na_eff * 365,
                    "cagr_on_1000": (1 + mean_bp / 1e4 * na_eff / E0) ** 365 - 1,
                    "all_scenarios": {r["scenario"]: r["max_NA_for_30usd"] for r in rr}}
    return rows, bud


# ============================================================================================ kill rules / stops
def kill_rules(sl: dict, idx: pd.DatetimeIndex, ext: dict) -> list[dict]:
    """Exploratory: drop trades whose ENTRY meets a causal pause condition, re-run the same engine (expectation and the
    100 ii_taker simulations). Skipped trades are not replaced by later candidates (slightly conservative)."""
    out = []

    def masks(S, cond):
        n = [len(fd["tr"]) for fd in S["folds"]]
        c = np.asarray(cond, bool)
        return [~c[a:b] for a, b in zip(np.r_[0, np.cumsum(n)[:-1]], np.cumsum(n))]

    def score(S, keep, label, pid):
        ex = run_sleeve(S, "ii_taker", expect=True, keep=keep)["net"][0] / 1e4 / (1 + S["hbar"])
        sims = run_sleeve(S, "ii_taker", nsim=NSIM, keep=keep)["net"] / 1e4 / (1 + S["hbar"])
        sh = np.array([K.ann_sharpe(x) for x in sims])
        dd = K.M.drawdown(ex)["maxdd"]
        out.append({"pair": pid, "rule": label, "trades_kept": int(sum(k.sum() for k in keep)) if keep else len(S["T"]),
                    "mean_bp_equity_day": float(ex.mean() * 1e4), "sharpe_exp": K.ann_sharpe(ex), "sharpe_sims_median": float(np.median(sh)),
                    "maxdd_exp": dd, "cagr_exp": K.M.cagr(ex)})
        return ex

    for pid, S in sl.items():
        T = S["T"]
        score(S, None, "baseline", pid)
        if pid == "PAXG_USDC":
            for x in (5, 10, 20):
                score(S, masks(S, np.nan_to_num(T.usdc_basis_bp.to_numpy(), nan=0) > x), f"pause when USDC basis (last 1h) > {x} bp", pid)
        else:
            for y in (1.0, 2.0):
                score(S, masks(S, (T.session != "us_cash").to_numpy() & (T.btc_since_close_sd.abs().to_numpy() > y)),
                      f"pause off-hours entries when |BTC since US close| > {y:.0f}σ", pid)
            score(S, masks(S, (T.session != "us_cash").to_numpy()), "trade US cash session only", pid)
            score(S, masks(S, (T.session == "weekend").to_numpy()), "no weekend entries", pid)
        score(S, masks(S, T.stale_sig.to_numpy()), "skip entries whose thin-leg signal bar did not trade", pid)
        kp = S["kappa"].reindex(T.entry.dt.normalize())
        score(S, masks(S, (kp.kappa >= 0).to_numpy()), "pause when rolling 7d κ >= 0", pid)
        med = S["kappa"].hl_h[np.isfinite(S["kappa"].hl_h)].median()
        score(S, masks(S, ((kp.hl_h > 3 * med) | (kp.kappa >= 0)).to_numpy()), "pause when half-life > 3x median or κ >= 0", pid)
        # drawdown pause: from the sleeve's own past-only expectation path, pause 5 days after DD > Z
        base = S["net"]["ii_exp"][0] / 1e4 / (1 + S["hbar"])
        for Z in (0.02, 0.03):
            eq = np.exp(np.cumsum(np.log1p(base)))
            pause = np.zeros(len(base), bool)
            pk, j = 1.0, 0
            cur = 1.0
            while j < len(base):
                cur *= 1 + (0 if pause[j] else base[j])
                pk = max(pk, cur)
                if 1 - cur / pk > Z:
                    pause[j + 1:j + 6] = True
                    pk = cur
                    j += 6
                    continue
                j += 1
            del eq
            dmap = pd.Series(pause, index=S["days"])
            score(S, masks(S, dmap.reindex(T.entry.dt.normalize()).fillna(False).to_numpy()), f"stop sleeve 5 days after DD > {Z:.0%} (L = 1)", pid)
    return out


def bar_dollars(S: dict, na: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expected (ii_taker) $ P&L per 5m bar at leg-A notional na: capture + funding along the hold, the trade's expected
    costs and delay booked at the exit bar; exit cost of open positions (taker both legs) per bar."""
    p, T = S["ctx"].p, S["T"]
    n = len(p.idx)
    pnl = np.zeros(n)
    xc = np.zeros(n)
    cT = G.fill_cost(S["ctx"], ("T", "T"), 0.0, T.h.to_numpy())
    tot = sum(cT.values())
    for k, (I, X, s, h, net) in enumerate(zip(T.I, T.X, T.side, T.h, T.net_ii_bp)):
        b = np.arange(I + 2, X + 1)
        path = 1e4 * s * ((p.ra[b] - p.fa[b]) + h * (p.rb[b] - p.fb[b]))
        pnl[b] += path
        pnl[X] += net - path.sum()
        xc[b] += tot[k]
    return pnl / 1e4 * na, p.day, xc / 1e4 * na


def stops(sl: dict, bud: dict) -> list[dict]:
    out = []
    for pid, S in sl.items():
        for label, na in (("E0 1000 L1", K.notional_a(E0, 1, 1.0, S["hbar"])), ("E0 1000 L3", K.notional_a(E0, 3, 1.0, S["hbar"])),
                          ("$30 budget size", bud[pid]["N_A_used"])):
            pnl, day, xc = bar_dollars(S, na)
            live = np.isin(day, np.unique(S["ctx"].p.day[S["ctx"].hist]))
            for stop in (10.0, 30.0):
                r = K.daily_stop(pnl[live], day[live], stop, xc[live])
                out.append({"pair": pid, "size": label, "N_A": round(na, 1), "stop_usd": stop, "triggers": len(r["trigger_days"]),
                            "worst_day_raw": float(r["raw"].min()), "worst_day_stopped": float(r["stopped"].min()),
                            "total_raw": float(r["raw"].sum()), "total_stopped": float(r["stopped"].sum()),
                            "trigger_days": [str(dates(S, np.array([t]))[0].date()) for t in r["trigger_days"]][:10]})
    return out


# ============================================================================================ output
def charts(sl: dict, paths: dict, idx: pd.DatetimeIndex, res: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = OUT / "charts"
    files = []
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, col, ls in (("i|L1|ivol30", "#2a78d6", "-"), ("ii_exp|L1|ivol30", "#1baf7a", "-"), ("ii_exp|L1|fixed", "#eb6834", "--")):
        ax.plot(idx, E0 * np.exp(np.cumsum(np.log1p(paths[key][0]))), color=col, ls=ls, lw=1.4, label=key)
    ax.set_ylabel("equity $ (E0 = 1,000, L = 1)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "book_equity.png", dpi=120)
    plt.close(fig)
    files.append("book_equity.png")
    a = [r for r in res["attribution"] if r["diff"] is not None and not r["pair"].startswith("BOOK") and "mechanical" not in r["condition"]]
    a = sorted(a, key=lambda r: r["t"])[:15]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([f"{r['pair'][:4]} {r['unit'][:5]} {r['condition'][:48]}" for r in a][::-1], [r["t"] for r in a][::-1], color="#eb6834")
    ax.axvline(-1.96, color="#888", ls=":", lw=1)
    ax.set_xlabel("HAC t of (mean in condition − mean outside)")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(d / "loss_drivers.png", dpi=120)
    plt.close(fig)
    files.append("loss_drivers.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, col in (("ii_taker|L1|ivol30", "#1baf7a"), ("ii_taker|L3|ivol30", "#eb6834")):
        X = paths[key]
        rng = np.random.default_rng(1)
        rows = rng.integers(0, X.shape[0], 5000)
        ix = K.stationary_paths(X.shape[1], 365, 5.0, 5000, rng)
        eq = np.exp(np.cumsum(np.log1p(X[rows[:, None], ix]), axis=1))
        mdd = (1 - eq / np.maximum.accumulate(np.c_[np.ones(5000), eq], axis=1)[:, 1:]).max(axis=1)
        ax.hist(mdd * 100, bins=60, alpha=0.6, color=col, label=key)
    ax.set_xlabel("1-year MaxDD % (stationary bootstrap, 5,000 paths)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "mc_maxdd.png", dpi=120)
    plt.close(fig)
    files.append("mc_maxdd.png")
    sc = [r for r in res["scenarios"] if r["L"] == 1 and r["weight"] == "standalone"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([f"{r['pair'][:4]} {r['scenario'][:60]}" for r in sc][::-1], [r["loss_usd"] for r in sc][::-1], color="#2a78d6")
    for x in (2, 10, 30):
        ax.axvline(x, color="#888", ls=":", lw=1)
    ax.set_xlabel("$ loss, E0 = 1,000, L = 1, standalone (lines: $2, $10, $30)")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(d / "scenario_losses.png", dpi=120)
    plt.close(fig)
    files.append("scenario_losses.png")
    return files


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _f(x, k=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:.{max(k - 1, 0)}f}%" if pct else f"{x:.{k}f}"


def tables(o: dict) -> str:
    L = ["# PAIRSTRESS tables (auto)\n"]
    L.append("## Combined book (median of sims for ii_taker)\n")
    L.append("| fills | L | weights | span | CAGR | vol | Sharpe [p5,p95] | Sortino | MaxDD | DD days | Calmar | VaR95/CVaR95 d | VaR99/CVaR99 d | worst day | worst week | hit days | final $ |")
    L.append("|" + "---|" * 17)
    for key, v in o["book"].items():
        sc, Lv, sch = key.split("|")
        if sc == "ii_exp":
            continue
        for span in ("full", "overlap"):
            if span not in v:
                continue
            m = v[span]
            spr = f" [{_f(m.get('sharpe_p5'), 1)}, {_f(m.get('sharpe_p95'), 1)}]" if "sharpe_p5" in m else ""
            L.append(f"| {sc} | {Lv} | {sch} | {span} | {_f(m['cagr'], 2, True)} | {_f(m['ann_vol'], 2, True)} | {_f(m['sharpe'], 2)}{spr} | "
                     f"{_f(m['sortino'], 1)} | {_f(m['maxdd'], 2, True)} | {_f(m['dd_days_max'], 0)} | {_f(m['calmar'], 1)} | "
                     f"{_f(m['var95'], 3, True)}/{_f(m['cvar95'], 3, True)} | {_f(m['var99'], 3, True)}/{_f(m['cvar99'], 3, True)} | "
                     f"{_f(m['worst_day'], 3, True)} | {_f(m['worst_week'], 3, True)} | {_f(m['hit_days_active'], 2)} | {_f(m['final_equity'], 0)} |")
    L.append("\n## Correlations\n")
    L.append("```\n" + json.dumps(o["corr"], indent=0) + "\n```\n")
    L.append("## Attribution (sorted by t)\n")
    L.append("| pair | unit | condition | n in | mean in | mean out | diff | t | p | q(BH) | share of losses |")
    L.append("|" + "---|" * 11)
    for a in sorted([a for a in o["attribution"] if a["t"] is not None], key=lambda a: a["t"]):
        L.append(f"| {a['pair']} | {a['unit']} | {a['condition']} | {a['n_in']} | {_f(a['mean_in'], 2)} | {_f(a['mean_out'], 2)} | "
                 f"{_f(a['diff'], 2)} | {_f(a['t'], 2)} | {_f(a['p'], 3)} | {_f(a['q_bh'], 3)} | {_f(a.get('share_loss_in'), 2)} |")
    L.append("\n## Coverage\n")
    L.append("| driver | pair | n in cond | n sample | sample extreme | historical extreme | covered | note |")
    L.append("|" + "---|" * 8)
    for r in o["coverage"]:
        L.append(f"| {r['driver']} | {r['pair']} | {r['n_in_condition']} | {r['n_sample']} | {r['sample_extreme']} | {r['historical_extreme']} | {r['covered']} | {r['note']} |")
    L.append("\n## Scenarios\n")
    L.append("| pair | kind | scenario | unit | L | weight | N_A | loss $ | bp equity | per trade $ | <=$2/trade | <=$10/day | <=$30/day | N_A max $30 | N_A max $2 |")
    L.append("|" + "---|" * 15)
    for r in o["scenarios"]:
        L.append(f"| {r['pair']} | {r['kind']} | {r['scenario']} | {r['unit']} | {r['L']} | {r['weight']} | {r['N_A']} | {r['loss_usd']} | "
                 f"{r['loss_bp_equity']} | {r['per_trade_usd']} | {r['within_2usd_trade']} | {r['within_10usd_day']} | {r['within_30usd_day']} | "
                 f"{r['max_NA_for_30usd']} | {r['max_NA_for_2usd_trade']} |")
    L.append("\n## $30/day budget sizing\n```\n" + json.dumps(_clean(o["budget30"]), indent=1) + "\n```\n")
    L.append("## Stale thin-leg prints" + NL + "```" + NL + json.dumps(_clean(o["stale_diag"]), indent=1) + NL + "```" + NL)
    L.append("## Monte Carlo\n")
    L.append("| series | MaxDD p50 / p95 / p99 | underwater days p50 / p95 | ann ret p5 / p50 / p95 | P(loss yr) | P(DD>5%) | P(DD>10%) | ES5 ann | ES1 daily |")
    L.append("|" + "---|" * 9)
    for k, m in o["mc"].items():
        L.append(f"| {k} | {_f(m['maxdd']['p50'], 2, True)} / {_f(m['maxdd']['p95'], 2, True)} / {_f(m['maxdd']['p99'], 2, True)} | "
                 f"{_f(m['underwater_days']['p50'], 0)} / {_f(m['underwater_days']['p95'], 0)} | {_f(m['ann_return']['p5'], 2, True)} / "
                 f"{_f(m['ann_return']['p50'], 2, True)} / {_f(m['ann_return']['p95'], 2, True)} | {_f(m['p_loss_year'], 3)} | {_f(m['p_dd_gt_5pct'], 3)} | "
                 f"{_f(m['p_dd_gt_10pct'], 3)} | {_f(m['es5_ann_return'], 2, True)} | {_f(m['es1_daily'], 3, True)} |")
    L.append("\n## Kill rules (exploratory)\n")
    L.append("| pair | rule | trades kept | mean bp eq/day | Sharpe exp | Sharpe sims med | MaxDD exp | CAGR exp |")
    L.append("|" + "---|" * 8)
    for r in o["kill"]:
        L.append(f"| {r['pair']} | {r['rule']} | {r['trades_kept']} | {_f(r['mean_bp_equity_day'], 2)} | {_f(r['sharpe_exp'], 2)} | "
                 f"{_f(r['sharpe_sims_median'], 2)} | {_f(r['maxdd_exp'], 2, True)} | {_f(r['cagr_exp'], 2, True)} |")
    L.append("\n## Daily $ stops\n")
    L.append("| pair | size | N_A | stop $ | triggers | worst day raw | worst day stopped | total raw | total stopped | days |")
    L.append("|" + "---|" * 10)
    for r in o["daily_stop"]:
        L.append(f"| {r['pair']} | {r['size']} | {r['N_A']} | {r['stop_usd']} | {r['triggers']} | {_f(r['worst_day_raw'], 2)} | "
                 f"{_f(r['worst_day_stopped'], 2)} | {_f(r['total_raw'], 1)} | {_f(r['total_stopped'], 1)} | {', '.join(r['trigger_days'])} |")
    L.append("\n## Latency / maker-0\n```\n" + json.dumps(_clean({pid: v for pid, v in o.get("lat", {}).items()}), indent=1) + "\n```\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    run()
