"""NNX panel (program NNX, stage 2; design research/reports/nnx_design_2026-12-04.md, registry H-NNX-1..20).

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.nnx_data build

One dense (T hours, N tokens) panel on the global hourly grid, universe L, point in time as of AS_OF:
  X      (T, N, F) per-token features at the open of hour t (bars <= t-1): xs_net.feature_names() (38, built by the
         pure xs_network_study.token_rows / assemble functions) + TIER_A_EXTRA (basis_1, basis_24m, ls_z, v0_dir, v0_vol)
  M      (T, 8) market block (xs_net.MKT_FEATURES)
  B      (T, N, 7) Tier B taker-flow features (flow_bars 1h, NaN before 2026-05-11)
  Z      (T, N, 3) targets z_h = R(t, h) / (sqrt(h) s_t), h = 1, 4, 24 (R = log C_{t+h-1} - log C_{t-1})
  lfac   (T, N, 3) log hour-of-week factor over the next 1 / 4 / 24 hours (desk scale for B0)
  s      (T, N) desk sigma (robust_bc sigma_risk_next of bar t-1); spec (T, N) spec A zoo_ew s of the last 4h close <= t
  cell   (T, N) v0 1h cell code of bar t-1 (1..9 = R1..R9, 0 unknown)
  present, sector (N,), ts (T,) int64 us UTC.
Timing: every value in row t is known at the close of bar t-1 (+ the lake's 2 s known_ts lag): funding / OI / ls_ratio /
flow_bars rows with known_ts <= close of t-1 (flow_bars known_ts = close + 2 s, checked), index bars of bar t-1.
Caches: data/research/nnx/cache/ (deleted at the end of the program).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

AS_OF = datetime(2026, 12, 4, 22, 40, tzinfo=UTC)  # data snapshot (labels needing later bars are NaN)
# forward scoring (H-NNX-8..11) rebuilds the panel at a later as-of into its own cache directory
_FWD = os.environ.get("NNX_AS_OF")
if _FWD:
    AS_OF = datetime.fromisoformat(_FWD).astimezone(UTC)
LABEL_END = datetime(2026, 12, 5, 0, 0, tzinfo=UTC)  # historical evaluation: t + h <= LABEL_END
TIER_A_EXTRA = ("basis_1", "basis_24m", "ls_z", "v0_dir", "v0_vol")
TIER_B = ("timb_1", "timb_4", "timb_24", "timb_z", "lint_1", "maxshare_1", "mkt_timb_1")
H = (1, 4, 24)
SECTORS = ("btc", "l1", "payments", "meme", "oracle", "exchange", "infra", "defi", "other")


def root() -> Path:
    from ai_trader.core.config import load

    p = load().root / "data" / "research" / "nnx"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache() -> Path:
    p = root() / ("cache" if not _FWD else f"cache_fwd_{AS_OF:%Y%m%d%H%M}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def universe() -> list[str]:
    from ai_trader.research.trend_zoo_study import UNIVERSE

    return list(UNIVERSE)


def _us(s: pl.Series) -> np.ndarray:
    return s.dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()


def _asof_on_grid(grid_close_us: np.ndarray, known_us: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Value of the latest row with known_us <= grid_close_us (rows sorted by known)."""
    o = np.argsort(known_us, kind="stable")
    k, v = known_us[o], vals[o]
    j = np.searchsorted(k, grid_close_us, side="right") - 1
    return np.where(j >= 0, v[np.maximum(j, 0)], np.nan)


def symbol_rows(sym: str, lake=None) -> pl.DataFrame | None:
    """token_rows (xs) + Tier A extras + Tier B + spec A + v0 cell on the symbol's own hourly grid."""
    from ai_trader.research import xs_network_study as xsn
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label
    from ai_trader.storage.lake import Lake
    from ai_trader.strategies.trend_zoo import ensemble

    lake = lake or Lake()
    p = cache() / f"rows_{sym}.parquet"
    if p.is_file():
        return pl.read_parquet(p)
    f = market_frame(sym, "1h", AS_OF, funding=True, oi=True, oi_interval="4h", lake=lake)
    if f.height < 24 * 120:
        return None
    lab = label(f.sort("event_ts"), bar_hours=1.0).select("event_ts", "dir_state", "vol_state", "cell")
    base = f.select("event_ts", "close_ts", "known_ts", "open", "high", "low", "close", "ret", "sigma_risk_next", "funding_rate", "open_interest")
    rows = xsn.token_rows(base)
    g_us = _us(rows["event_ts"])  # bar t open = origin; inputs known at close of t-1 = g_us
    n = len(g_us)

    def prev_bar(df: pl.DataFrame, cols) -> dict:
        """values of bar t-1 (joined on event_ts = t - 1h)."""
        df = df.with_columns(pl.col("event_ts").cast(rows["event_ts"].dtype))
        m = pl.DataFrame({"event_ts": rows["event_ts"] - timedelta(hours=1)}).join(df, on="event_ts", how="left")
        return {c: m[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in cols}

    # v0 state of bar t-1
    lab = lab.with_columns(
        pl.when(pl.col("dir_state") == "up").then(1.0).when(pl.col("dir_state") == "down").then(-1.0)
        .when(pl.col("dir_state") == "range").then(0.0).otherwise(None).alias("v0_dir"),
        pl.when(pl.col("vol_state") == "low").then(0.0).when(pl.col("vol_state") == "normal").then(1.0)
        .when(pl.col("vol_state") == "high").then(2.0).otherwise(None).alias("v0_vol"),
        pl.col("cell").str.slice(1).cast(pl.Float64, strict=False).alias("cell_code"))
    v0 = prev_bar(lab.select("event_ts", "v0_dir", "v0_vol", "cell_code"), ("v0_dir", "v0_vol", "cell_code"))
    # basis (bar t-1 last close vs index close, bp) and its trailing 24h mean
    idx = lake.bars(sym, "1h", AS_OF, price_type="index").select("event_ts", pl.col("close").alias("iclose"))
    lastc = prev_bar(base.select("event_ts", "close"), ("close",))["close"]
    ic = prev_bar(idx, ("iclose",))["iclose"] if idx.height else np.full(n, np.nan)
    with np.errstate(all="ignore"):
        b1 = np.clip(1e4 * np.log(lastc / ic), -200, 200)
    b24 = pl.Series(b1).fill_nan(None).rolling_mean(24, min_samples=18).to_numpy().astype(float)
    # account long / short ratio (4h), as of the close of t-1, z vs trailing 2160 hourly values
    ls = lake.read_asof("ls_ratio", AS_OF, symbols=[sym], filters={"venue": "bybit", "period": "4h"})
    if ls.height:
        with np.errstate(all="ignore"):
            lv = np.log(ls["buy_ratio"].cast(pl.Float64).to_numpy() / ls["sell_ratio"].cast(pl.Float64).to_numpy())
        lsv = _asof_on_grid(g_us, _us(ls["known_ts"]), lv)
        from ai_trader.ml.xs_net import lagged_rolling_z

        lsz = np.clip(lagged_rolling_z(lsv[:, None])[:, 0], -6, 6)
    else:
        lsz = np.full(n, np.nan)
    # spec A (zoo_ew) on lake 4h bars: s of the last 4h bar whose close_ts <= origin
    f4 = market_frame(sym, "4h", AS_OF, funding=False, oi=False, lake=lake).sort("event_ts")
    s4 = ensemble(f4, 6).cast(pl.Float64).fill_null(np.nan).to_numpy()
    spec = _asof_on_grid(g_us, _us(f4["close_ts"]), s4)
    # Tier B: flow_bars 1h of bar t-1 (known_ts = close + 2 s)
    fb = lake.read_asof("flow_bars", AS_OF, symbols=[sym], filters={"venue": "bybit", "freq": "1h"})
    tb = {c: np.full(n, np.nan) for c in TIER_B if c != "mkt_timb_1"}
    tb["bt"], tb["st"] = np.full(n, np.nan), np.full(n, np.nan)
    if fb.height:
        fb = fb.sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
        m = prev_bar(fb.select("event_ts", "buy_turnover", "sell_turnover", "n_trades", "max_trade_size", "vwap"),
                     ("buy_turnover", "sell_turnover", "n_trades", "max_trade_size", "vwap"))
        bt, st = m["buy_turnover"], m["sell_turnover"]
        tot = bt + st
        with np.errstate(all="ignore"):
            def rs(x, w, mn):
                return pl.Series(x).fill_nan(None).rolling_sum(w, min_samples=mn).to_numpy().astype(float)
            tb["timb_1"] = (bt - st) / tot
            tb["timb_4"] = (rs(bt, 4, 4) - rs(st, 4, 4)) / rs(tot, 4, 4)
            tb["timb_24"] = (rs(bt, 24, 20) - rs(st, 24, 20)) / rs(tot, 24, 20)
            prev = pl.Series(tb["timb_1"]).fill_nan(None).shift(1)
            mu = prev.rolling_mean(168, min_samples=120).to_numpy().astype(float)
            sd = prev.rolling_std(168, min_samples=120).to_numpy().astype(float)
            tb["timb_z"] = np.clip((tb["timb_1"] - mu) / np.where(sd > 1e-9, sd, np.nan), -6, 6)
            nt = m["n_trades"]
            mt = pl.Series(nt).fill_nan(None).shift(1).rolling_mean(168, min_samples=120).to_numpy().astype(float)
            tb["lint_1"] = np.clip(np.log(nt / mt), -5, 5)
            tb["maxshare_1"] = np.clip(m["max_trade_size"] * m["vwap"] / tot, 0, 1)
        tb["bt"], tb["st"] = bt, st
    out = rows.with_columns(
        pl.Series("basis_1", b1), pl.Series("basis_24m", b24), pl.Series("ls_z", lsz),
        pl.Series("v0_dir", v0["v0_dir"]), pl.Series("v0_vol", v0["v0_vol"]), pl.Series("cell_code", v0["cell_code"]),
        pl.Series("spec", spec), *[pl.Series(k, v) for k, v in tb.items()],
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    out.write_parquet(p)
    return out


def build(symbols: list[str] | None = None) -> dict:
    from ai_trader.ml import xs_net as xs
    from ai_trader.research import xs_network_study as xsn
    from ai_trader.storage.lake import Lake

    p = cache() / "panel.npz"
    if p.is_file():
        return load_panel()
    syms = symbols or universe()
    lake = Lake()
    from ai_trader.ml.hourly import HOURLY_FEATURES

    acols = (*HOURLY_FEATURES, "s2", "lfac4", "lfac24", "logc", "fund_raw", "oi_raw")
    present_syms = []
    for s in syms:
        t0 = time.time()
        r = symbol_rows(s, lake)
        if r is None:
            print(s, "skipped (short)", flush=True)
            continue
        present_syms.append(s)
        print(s, r.height, round(time.time() - t0, 1), flush=True)
        del r
    import gc

    gc.collect()
    rows = {s: (lambda s=s: pl.read_parquet(cache() / f"rows_{s}.parquet", columns=["event_ts", *acols])) for s in present_syms}
    P = assemble32(rows, syms, n_extra=len(TIER_A_EXTRA))
    rows = {s: None for s in present_syms}
    T, N = len(P["ts"]), len(syms)
    G = pl.DataFrame({"event_ts": pl.Series(P["ts"]).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")})
    extra_cols = (*TIER_A_EXTRA, "spec", "cell_code", "timb_1", "timb_4", "timb_24", "timb_z", "lint_1", "maxshare_1", "bt", "st")
    E = {c: np.full((T, N), np.nan, dtype=np.float32) for c in extra_cols}
    for j, s in enumerate(syms):
        if s not in rows:
            continue
        rows.pop(s)
        r = pl.read_parquet(cache() / f"rows_{s}.parquet", columns=["event_ts", *extra_cols])
        r = r.with_columns(pl.col("event_ts").dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC")))
        m = G.join(r.select("event_ts", *extra_cols), on="event_ts", how="left")
        for c in extra_cols:
            E[c][:, j] = m[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
    with np.errstate(all="ignore"):
        bt, st = E.pop("bt"), E.pop("st")
        ok = np.isfinite(bt) & np.isfinite(st) & P["present"]
        mk = np.where(ok, bt - st, 0).sum(1) / np.where(ok, bt + st, 0).sum(1)
        mk = np.where(ok.sum(1) >= 5, mk, np.nan)
    Bf = np.stack([E[c] for c in TIER_B if c != "mkt_timb_1"] + [np.broadcast_to(mk[:, None], (T, N)).astype(np.float32)], axis=-1)
    s = np.sqrt(np.where(P["s2"] > 0, P["s2"], np.nan))
    Rf = P["Rf_vol"].astype(np.float64)
    with np.errstate(all="ignore"):
        Z = np.stack([Rf[..., k] / (np.sqrt(h) * s) for k, h in enumerate(H)], -1).astype(np.float32)
    names = list(P["features"])
    X = P.pop("X")
    for k, c in enumerate(TIER_A_EXTRA):
        X[..., len(names) + k] = E.pop(c)
    X[~P["present"]] = np.nan
    lf = np.stack([X[..., names.index("lfac")], X[..., names.index("lfac4")], X[..., names.index("lfac24")]], -1)
    sec = xsn.sectors(syms)
    out = {"ts": P["ts"], "symbols": np.array(syms), "features": np.array([*names, *TIER_A_EXTRA]), "X": X,
           "M": P["M"], "B": Bf.astype(np.float32), "Z": Z, "lfac": lf.astype(np.float32), "s": s.astype(np.float32),
           "spec": E["spec"], "cell": np.nan_to_num(E["cell_code"], nan=0).astype(np.int8), "present": P["present"],
           "sector": np.array([x if x in SECTORS else "other" for x in sec])}
    keep = out["present"].any(1)
    first = int(np.argmax(keep))
    out = {k: (v[first:] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == T else v) for k, v in out.items()}
    np.savez(p, **out)
    meta = {"as_of": AS_OF.isoformat(), "symbols": syms, "hours": int(len(out["ts"])), "present_cells": int(out["present"].sum()),
            "first": str(np.datetime64(int(out["ts"][0]), "us")), "last": str(np.datetime64(int(out["ts"][-1]), "us")),
            "tierB_cells": int((np.isfinite(out["B"][..., 0]) & out["present"]).sum())}
    (cache() / "panel.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1), flush=True)
    return load_panel()


def assemble32(rows: dict, symbols: list[str], n_extra: int = 0) -> dict:
    """xs_network_study.assemble with float32 working arrays (memory cap 1000 MB); logc and s stay float64.
    Same formulas and order; tested equal to the float64 version to float32 precision (tests/test_nnx.py)."""
    import gc

    from ai_trader.ml import xs_net as xs
    from ai_trader.ml.hourly import HOURLY_FEATURES

    # rows: {symbol: DataFrame} or {symbol: callable -> DataFrame}; filled one symbol at a time straight into X
    def get(s_):
        r = rows[s_]
        return r() if callable(r) else r

    us_of = lambda df: df["event_ts"].dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()  # noqa: E731
    lo_hi = []
    for s_ in rows:
        e = us_of(get(s_).select("event_ts"))
        lo_hi.append((int(e.min()), int(e.max())))
    lo, hi = min(x[0] for x in lo_hi), max(x[1] for x in lo_hi)
    HR = 3600 * 1_000_000
    ts = np.arange(lo, hi + HR, HR, dtype=np.int64)
    T, N = len(ts), len(symbols)
    names = xs.feature_names()
    X = np.full((T, N, len(names) + n_extra), np.nan, dtype=np.float32)
    raw = {c: np.full((T, N), np.nan) for c in ("s2", "logc", "fund_raw", "oi_raw")}
    xcols = (*HOURLY_FEATURES, "lfac4", "lfac24")
    for j, s_ in enumerate(symbols):
        if s_ not in rows:
            continue
        df = get(s_)
        idx = ((us_of(df) - lo) // HR).astype(np.int64)
        for c in xcols:
            X[idx, j, names.index(c)] = df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        for c in raw:
            raw[c][idx, j] = df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        del df
        gc.collect()
    s2, logc = raw.pop("s2"), raw.pop("logc")
    with np.errstate(all="ignore"):
        s = np.sqrt(np.where(s2 > 0, s2, np.nan))
    put = lambda c, v: X.__setitem__((Ellipsis, names.index(c)), v)  # noqa: E731
    G = pl.DataFrame({"event_ts": pl.Series(ts).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")})
    hr = G["event_ts"].dt.hour().to_numpy().astype(float)
    put("hod_sin", np.broadcast_to(np.sin(2 * np.pi * hr / 24)[:, None], (T, N)))
    put("hod_cos", np.broadcast_to(np.cos(2 * np.pi * hr / 24)[:, None], (T, N)))
    back = {}
    for h in (1, 4, 24, 168):
        b = xs.back_ret(logc, h)
        with np.errstate(all="ignore"):
            put(f"ret{h}_z", b / (np.sqrt(h) * s))
            put(f"rel{h}_z", xs.relative(b, np.isfinite(b), min_n=3) / (np.sqrt(h) * s))
        back[h] = b.astype(np.float32)
        del b
    gc.collect()
    r1 = np.full((T, N), np.nan)
    r1[1:] = logc[1:] - logc[:-1]
    fin = np.isfinite(r1)
    with np.errstate(all="ignore"):
        r_ew = np.where(fin.sum(1) >= 3, np.nansum(r1, axis=1) / fin.sum(1), np.nan)
    btc = symbols.index("BTCUSDT")
    put("beta_btc", xs.rolling_beta(r1, r1[:, btc]))
    gc.collect()
    put("beta_ew", xs.rolling_beta(r1, r_ew))
    del r1, fin
    gc.collect()
    fund = np.full((T, N), np.nan)
    fund[1:] = raw.pop("fund_raw")[:-1]
    oi = np.full((T, N), np.nan)
    oi[1:] = raw.pop("oi_raw")[:-1]
    with np.errstate(all="ignore"):
        loi = np.log(np.where(oi > 0, oi, np.nan))
        put("fund_bp", np.clip(fund * 1e4, -30, 30))
        put("fund_z90", np.clip(xs.lagged_rolling_z(fund), -10, 10))
        o4 = np.full((T, N), np.nan)
        o24 = np.full((T, N), np.nan)
        o4[4:] = loi[4:] - loi[:-4]
        o24[24:] = loi[24:] - loi[:-24]
    put("oi4", np.clip(o4, -1, 1))
    put("oi24", np.clip(o24, -1, 1))
    put("oi_ok", (np.isfinite(o4) & np.isfinite(o24)).astype(float))
    del fund, oi, loi, o4, o24
    gc.collect()
    lu1, lsig2 = X[..., names.index("lu_1")], X[..., names.index("lsig2")]
    core = [i for i, c in enumerate(names) if c not in xs.OPTIONAL]
    present = np.all(np.isfinite(X[..., core]), axis=-1) & np.isfinite(s) & (s > 0)
    npres = present.sum(1)
    with np.errstate(all="ignore"):
        cnt = np.maximum(npres, 1)
        ms = np.where(present, s, 0).sum(1) / cnt
        mk = {}
        for h in (1, 4, 24, 168):
            mk[f"mkt_r{h}_z"] = np.where(present, back[h], 0).sum(1) / cnt / (np.sqrt(h) * ms)
        mk["mkt_lu1"] = np.where(present, lu1, 0).sum(1) / cnt
        mk["mkt_lsig2"] = np.where(present, lsig2, 0).sum(1) / cnt
        b24 = np.where(present, back[24], np.nan)
        mk["mkt_disp24"] = np.log(np.nanstd(b24, axis=1) / (np.sqrt(24) * ms))
        mk["n_frac"] = npres / N
    del back, b24
    M = np.stack([mk[c] for c in xs.MKT_FEATURES], axis=-1)
    valid = (npres >= xs.MIN_TOKENS) & np.all(np.isfinite(M), axis=1)
    present &= valid[:, None]
    X[~present] = np.nan
    Rf = np.stack([xs.fwd_ret(logc, h) for h in xs.VOL_H], -1).astype(np.float32)
    return {"ts": ts, "symbols": np.array(symbols), "features": np.array(names), "X": X, "M": M.astype(np.float32),
            "present": present, "valid": valid, "s2": s2, "Rf_vol": Rf}


def load_panel() -> dict:
    d = np.load(cache() / "panel.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build()
