"""VOLS: sell volatility when our forecast says vol will fall (H-VOLS-1..4; research only, options NOT authorised).

Registered before any statistic was computed: research/hypotheses.yaml block VOLS (pending copy
research/hypotheses_pending/VOLS.yaml), diary 2026-12-08 "AUDIT2/VOLS design registered before results".
Report: research/reports/audit2_vols_2026-12-08.md. Every definition below is the registered one.

  forecast  desk log-HAR (features.vol_models.har_forecast arithmetic) estimated directly at horizon h:
            y_d = log(mean daily RV over d+1..d+h), X_d = [1, log RV_d, mean_7 log RV, mean_30 log RV];
            expanding OLS refit every 30 days on pairs whose target window ended on or before the refit day.
  H-VOLS-1  VRP_d = DVOL_d^2 - RVfwd30_d^2, gate G = sigma_hat_30 <= 0.85 DVOL; pooled BTC/ETH, Driscoll-Kraay lag 30.
  H-VOLS-2  BTC weekly delta-hedged short ATM straddle at real Deribit prints (data/research/options hourly aggregates),
            gate sigma_hat_7 <= 0.85 iv_atm_7; Bybit perp hedge, funding, Deribit fees.
  H-VOLS-3  falling F = sigma_hat_30 < RV_trail30: log(RVfwd30/RV_trail30) < 0 and VRP > 0 on F days.
  H-VOLS-4  daily maker grid on universe L perps, F1 = daily HAR forecast < trailing 30-day mean daily RV.

    uv run python -m ai_trader.research.vols_study run        (computes everything, writes data/research/vols/)
    uv run python -m ai_trader.research.vols_study record     (records the registered verdicts)
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "vols"
OPT = ROOT / "data" / "research" / "options"
AS_OF = datetime(2026, 12, 8, tzinfo=UTC)
CUT = date(2026, 7, 1)
GATE = 0.85
HEDGE_BAND = 0.10
TAKER = (5.5 + 2.0) / 1e4
MAKER = 2.0 / 1e4
DERIBIT_FEE, DERIBIT_CAP, DELIV_FEE, DELIV_CAP = 0.0003, 0.125, 0.00015, 0.125
BYBIT_CAP = 0.07
ASSETS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
UNIVERSE_L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
              "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()
GRID_LEVELS, GRID_STEP = 4, 0.25
DAY_MS, H_MS = 86_400_000, 3_600_000


# ====================================================================== statistics
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def nw_var(h: np.ndarray, lag: int) -> np.ndarray:
    """Bartlett long-run covariance of the rows of h (T x k), rows in time order."""
    h = np.atleast_2d(h)
    if h.shape[0] == 1 and h.shape[1] > 1 and h.ndim == 2:
        pass
    T = h.shape[0]
    S = h.T @ h
    for k in range(1, min(lag, T - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        G = h[k:].T @ h[:-k]
        S += w * (G + G.T)
    return S


def dk_ols(y: np.ndarray, X: np.ndarray, t: np.ndarray, lag: int) -> dict:
    """OLS with Driscoll-Kraay standard errors: scores summed per time index t (integers, e.g. epoch days), then a
    Bartlett-weighted long-run covariance over the full calendar of t (missing dates contribute zero scores)."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, t = y[ok], X[ok], t[ok]
    n, k = X.shape
    if n < k + 10:
        return {"n": int(n), "beta": [float("nan")] * k, "se": [float("nan")] * k}
    if np.linalg.matrix_rank(X) < k:
        return {"n": int(n), "n_t": int(len(np.unique(t))), "beta": [float("nan")] * k, "se": [float("nan")] * k,
                "V": np.full((k, k), np.nan).tolist(), "rank_deficient": True}
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    t0 = int(t.min())
    T = int(t.max()) - t0 + 1
    H = np.zeros((T, k))
    np.add.at(H, (t - t0).astype(int), X * e[:, None])
    S = nw_var(H, lag)
    V = XtX_inv @ S @ XtX_inv
    return {"n": int(n), "n_t": int(len(np.unique(t))), "beta": b.tolist(), "se": np.sqrt(np.maximum(np.diag(V), 0)).tolist(), "V": V.tolist()}


def lin_t(res: dict, c: np.ndarray) -> tuple[float, float]:
    """Estimate and t of c'beta."""
    b, V = np.asarray(res["beta"]), np.asarray(res.get("V", np.full((len(res["beta"]),) * 2, np.nan)))
    est = float(c @ b)
    se = float(np.sqrt(max(c @ V @ c, 0.0)))
    return est, (est / se if se > 0 else float("nan"))


def p_one(t: float, direction: str = "gt") -> float:
    if not np.isfinite(t):
        return float("nan")
    return float(1 - norm_cdf(t)) if direction == "gt" else float(norm_cdf(t))


def nw_mean(x: np.ndarray, lag: int) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"n": n, "mean": float(np.mean(x)) if n else float("nan"), "t": float("nan")}
    e = (x - x.mean())[:, None]
    s = float(nw_var(e, lag)[0, 0]) / n
    se = math.sqrt(s / n) if s > 0 else float("nan")
    return {"n": n, "mean": float(x.mean()), "t": float(x.mean() / se) if se else float("nan"), "sd": float(x.std(ddof=1))}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((v, k) for k, v in p.items() if np.isfinite(v)))
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    for k, v in p.items():
        out.setdefault(k, float("nan"))
    return out


def deflated_sharpe(x: np.ndarray, n_trials: int, var_sr: float, ppy: float) -> dict:
    """Bailey & Lopez de Prado DSR on per-period returns x (non-annualised SR inside, as in the paper)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or x.std(ddof=1) == 0:
        return {"dsr": float("nan")}
    sr = x.mean() / x.std(ddof=1)
    g3 = float(((x - x.mean()) ** 3).mean() / x.std(ddof=0) ** 3)
    g4 = float(((x - x.mean()) ** 4).mean() / x.std(ddof=0) ** 4)
    emc = 0.5772156649
    from statistics import NormalDist

    nd = NormalDist()
    sr0 = math.sqrt(max(var_sr, 1e-12)) * ((1 - emc) * nd.inv_cdf(1 - 1 / n_trials) + emc * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    z = (sr - sr0) * math.sqrt(n - 1) / den
    return {"sr_ann": float(sr * math.sqrt(ppy)), "sr0_ann": float(sr0 * math.sqrt(ppy)), "dsr": float(nd.cdf(z)), "n_trials": n_trials, "n": n}


# ====================================================================== data
def lake():
    from ai_trader.storage.lake import Lake

    return Lake()


def perp_1h(sym: str, L=None) -> pl.DataFrame:
    if sym == "SPYUSDT":
        raise ValueError("SPYUSDT is never used")
    L = L or lake()
    b = L.read_asof("bars", AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                    columns=["event_ts", "open", "high", "low", "close"])
    b = b.sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    return b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms"))


def funding(sym: str, L=None) -> pl.DataFrame:
    L = L or lake()
    f = L.read_asof("funding", AS_OF, symbols=[sym], filters={"venue": "bybit"}, columns=["event_ts", "rate"])
    return f.sort("event_ts").with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms"))


def daily_rv(b: pl.DataFrame) -> pl.DataFrame:
    """UTC-day realised variance from 1h log returns (complete days only). ret of bar t = ln(close_t / close_{t-1})."""
    r = b.with_columns((pl.col("close").log() - pl.col("close").log().shift(1)).alias("r"),
                       (pl.col("ms") - pl.col("ms").shift(1)).alias("dt"))
    r = r.filter(pl.col("dt") == H_MS)
    return (r.with_columns(pl.col("event_ts").dt.date().alias("d")).group_by("d")
            .agg((pl.col("r") ** 2).sum().alias("rv"), pl.len().alias("n")).filter(pl.col("n") == 24).sort("d"))


def calendar_rv(rvd: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Daily RV on a full calendar (NaN for missing days): (dates as np.datetime64[D], rv)."""
    d0, d1 = rvd["d"].min(), rvd["d"].max()
    cal = pl.DataFrame({"d": pl.date_range(d0, d1, "1d", eager=True)})
    j = cal.join(rvd.select("d", "rv"), on="d", how="left")
    return j["d"].to_numpy().astype("datetime64[D]"), j["rv"].cast(pl.Float64).fill_null(np.nan).to_numpy()


def har_direct(rv: np.ndarray, h: int, refit: int = 30, min_days: int = 180) -> np.ndarray:
    """Registered direct-horizon log-HAR. out[d] = forecast (mean daily variance over d+1..d+h) made at the end of day d."""
    rv = np.asarray(rv, float)
    lrv = np.where(np.isfinite(rv) & (rv > 0), np.log(np.maximum(rv, 1e-14)), np.nan)
    n = len(lrv)
    s = pl.Series(lrv).fill_nan(None)
    w = s.rolling_mean(7, min_samples=5).to_numpy().astype(float)
    m = s.rolling_mean(30, min_samples=20).to_numpy().astype(float)
    X = np.column_stack([np.ones(n), lrv, w, m])
    fwd = pl.Series(rv).fill_nan(None).rolling_mean(h, min_samples=max(1, int(0.8 * h))).shift(-h).to_numpy().astype(float)
    y = np.where(np.isfinite(fwd) & (fwd > 0), np.log(np.maximum(fwd, 1e-14)), np.nan)   # y[j] = log mean rv[j+1..j+h]
    out = np.full(n, np.nan)
    coef, s2, last = None, 0.0, -(10**9)
    for d in range(30, n):
        if d >= min_days and (coef is None or d - last >= refit):
            hi = d - h + 1            # pairs j with j + h <= d
            if hi > 31:
                Xj, yj = X[30:hi], y[30:hi]
                ok = np.isfinite(Xj).all(axis=1) & np.isfinite(yj)
                if ok.sum() > 60:
                    coef, *_ = np.linalg.lstsq(Xj[ok], yj[ok], rcond=None)
                    s2, last = float(np.var(yj[ok] - Xj[ok] @ coef)), d
        if coef is not None and np.isfinite(X[d]).all():
            out[d] = float(np.exp(X[d] @ coef + 0.5 * s2))
    return out


def alt_series(source: str, series: str, entity: str, L=None) -> pl.DataFrame:
    L = L or lake()
    a = L.read_asof("alt_series", AS_OF, symbols=[entity], filters={"source": source}, columns=["series_id", "entity", "event_ts", "value", "known_ts"])
    return a.filter(pl.col("series_id") == series).sort("known_ts").select("event_ts", "known_ts", "value")


def asof_at(series: pl.DataFrame, ts_ms: np.ndarray) -> np.ndarray:
    """Value of the last row with known_ts <= ts (ms)."""
    k = series["known_ts"].dt.epoch("ms").to_numpy()
    v = series["value"].to_numpy().astype(float)
    i = np.searchsorted(k, ts_ms, side="right") - 1
    return np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)


# ====================================================================== H-VOLS-1 / 3 panel
def vrp_panel() -> pl.DataFrame:
    L = lake()
    rows = []
    for coin, sym in ASSETS.items():
        b = perp_1h(sym, L)
        rvd = daily_rv(b)
        days, rv = calendar_rv(rvd)
        f30 = har_direct(rv, 30)
        f7 = har_direct(rv, 7)
        trail30 = pl.Series(rv).fill_nan(None).rolling_mean(30, min_samples=25).to_numpy().astype(float)   # rv[d-29..d]
        dv = alt_series("deribit", "dvol_close", coin, L)
        a30 = alt_series("deribit_svi", "iv_atm_30", coin, L)
        a7 = alt_series("deribit_svi", "iv_atm_7", coin, L)
        ms = b["ms"].to_numpy()
        lr = np.log(b["close"].to_numpy())
        r = np.r_[np.nan, np.diff(lr)]
        okr = np.r_[False, np.diff(ms) == H_MS]
        r2 = np.where(okr, r * r, np.nan)
        # entry dates: day index i (calendar day days[i]), entry at 08:00 of days[i]; forecast from the end of day i-1
        for i in range(1, len(days)):
            d = days[i].astype(date)
            t8 = int(datetime(d.year, d.month, d.day, 8, tzinfo=UTC).timestamp() * 1000)
            s30 = f30[i - 1]
            if not np.isfinite(s30):
                continue
            # forward RV 08:00 d -> 08:00 d+30 : bars with event_ts in [t8, t8 + 30d) ; ret of bar at event_ts t spans t-1h..t ...
            # bar event_ts = open time; its close is at event_ts + 1h. r[j] = ln(close_j / close_{j-1}) spans open_j..close_j.
            j0, j1 = np.searchsorted(ms, [t8, t8 + 30 * DAY_MS])
            seg = r2[j0:j1]
            fwd = float(np.nansum(seg) * 365 / 30) if (j1 - j0) >= 0.95 * 720 and np.isfinite(seg).sum() >= 0.95 * 720 else float("nan")
            if j1 >= len(ms) or ms[min(j1, len(ms) - 1)] < t8 + 30 * DAY_MS - H_MS:
                fwd = float("nan")
            rows.append({
                "coin": coin, "d": d, "t8": t8,
                "sig30": math.sqrt(s30 * 365), "sig7": math.sqrt(f7[i - 1] * 365) if np.isfinite(f7[i - 1]) else float("nan"),
                "trail30": math.sqrt(trail30[i - 1] * 365) if np.isfinite(trail30[i - 1]) else float("nan"),
                "dvol": float(asof_at(dv, np.array([t8]))[0]) / 100.0,
                "atm30": float(asof_at(a30, np.array([t8 + 60_000]))[0]),
                "atm7": float(asof_at(a7, np.array([t8 + 60_000]))[0]),
                "rvfwd30": fwd,
            })
    p = pl.DataFrame(rows)
    # stale implied guard: DVOL must be from the last 2 hours, the svi row from that day's 08:00 fit
    return p.with_columns(
        (pl.col("dvol") ** 2 - pl.col("rvfwd30")).alias("vrp"),
        (pl.col("atm30") ** 2 - pl.col("rvfwd30")).alias("vrp_atm"),
        (pl.col("sig30") <= GATE * pl.col("dvol")).cast(pl.Int8).alias("G"),
        (pl.col("sig30") <= GATE * pl.col("atm30")).cast(pl.Int8).alias("G_atm"),
        (pl.col("sig30") < pl.col("trail30")).cast(pl.Int8).alias("F"),
        (pl.col("rvfwd30").sqrt() / pl.col("trail30")).log().alias("lr_fwd_trail"),
        pl.when(pl.col("d") < CUT).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("segment"),
        (pl.col("d").cast(pl.Int32)).alias("tday"),
    )


def check_dvol_fresh(coin: str) -> dict:
    """How stale is the DVOL used at 08:00 (hours between its event_ts and 08:00)?"""
    dv = alt_series("deribit", "dvol_close", coin)
    return {"rows": dv.height, "first": str(dv["event_ts"].min()), "last": str(dv["event_ts"].max())}


def vols1(p: pl.DataFrame, seg: str, implied: str = "dvol") -> dict:
    g = "G" if implied == "dvol" else "G_atm"
    v = "vrp" if implied == "dvol" else "vrp_atm"
    q = p.filter((pl.col("segment") == seg) & pl.col(v).is_finite() & pl.col(implied).is_finite() & pl.col("sig30").is_finite())
    y = q[v].to_numpy()
    G = q[g].to_numpy().astype(float)
    X = np.column_stack([np.ones(len(y)), G])
    r = dk_ols(y, X, q["tday"].to_numpy(), 30)
    b_est, b_t = lin_t(r, np.array([0.0, 1.0]))
    ab_est, ab_t = lin_t(r, np.array([1.0, 1.0]))
    r45 = dk_ols(y, X, q["tday"].to_numpy(), 45)
    out = {"n": r["n"], "n_dates": r.get("n_t"), "share_gate": float(G.mean()) if len(G) else float("nan"),
           "mean_vrp_all": float(np.mean(y)) if len(y) else float("nan"),
           "b": b_est, "b_t": b_t, "b_p": p_one(b_t), "ab": ab_est, "ab_t": ab_t, "ab_p": p_one(ab_t),
           "b_t_lag45": lin_t(r45, np.array([0.0, 1.0]))[1], "ab_t_lag45": lin_t(r45, np.array([1.0, 1.0]))[1],
           "vol_pts_gate": float(np.mean(np.sqrt(np.maximum(q.filter(pl.col(g) == 1)[implied].to_numpy() ** 2, 0)) - np.sqrt(q.filter(pl.col(g) == 1)["rvfwd30"].to_numpy()))) if G.sum() else float("nan"),
           "vol_pts_nogate": float(np.mean(q.filter(pl.col(g) == 0)[implied].to_numpy() - np.sqrt(q.filter(pl.col(g) == 0)["rvfwd30"].to_numpy()))) if (1 - G).sum() else float("nan")}
    out["per_coin"] = {c: {"n": int(qq.height), "mean_vrp_gate": float(qq.filter(pl.col(g) == 1)[v].mean() or float("nan")),
                           "mean_vrp_nogate": float(qq.filter(pl.col(g) == 0)[v].mean() or float("nan")), "share_gate": float(qq[g].mean())}
                       for c in ASSETS for qq in [q.filter(pl.col("coin") == c)] if qq.height}
    return out


def vols3(p: pl.DataFrame, seg: str) -> dict:
    q = p.filter((pl.col("segment") == seg) & pl.col("vrp").is_finite() & pl.col("lr_fwd_trail").is_finite())
    F = q["F"].to_numpy().astype(float)
    X = np.column_stack([np.ones(len(F)), F])
    t = q["tday"].to_numpy()
    r1 = dk_ols(q["lr_fwd_trail"].to_numpy(), X, t, 30)
    i_ab, i_ab_t = lin_t(r1, np.array([1.0, 1.0]))
    i_b, i_b_t = lin_t(r1, np.array([0.0, 1.0]))
    r2 = dk_ols(q["vrp"].to_numpy(), X, t, 30)
    v_ab, v_ab_t = lin_t(r2, np.array([1.0, 1.0]))
    # Mincer-Zarnowitz calibration: log RVfwd30 on log sigma_hat^2
    yz = np.log(q["rvfwd30"].to_numpy())
    xz = np.log(q["sig30"].to_numpy() ** 2)
    mz = dk_ols(yz, np.column_stack([np.ones(len(xz)), xz]), t, 30)
    res = yz - (np.asarray(mz["beta"])[0] + np.asarray(mz["beta"])[1] * xz)
    r2_mz = float(1 - res.var() / yz.var()) if len(yz) > 2 else float("nan")
    # IV as a forecast for comparison
    xi = np.log(q["dvol"].to_numpy() ** 2)
    mzi = dk_ols(yz, np.column_stack([np.ones(len(xi)), xi]), t, 30)
    resi = yz - (np.asarray(mzi["beta"])[0] + np.asarray(mzi["beta"])[1] * xi)
    return {"n": int(q.height), "share_F": float(F.mean()) if len(F) else float("nan"),
            "i_ab": i_ab, "i_ab_t": i_ab_t, "i_ab_p": p_one(i_ab_t, "lt"), "i_b": i_b, "i_b_t": i_b_t, "i_b_p": p_one(i_b_t, "lt"),
            "vrp_F": v_ab, "vrp_F_t": v_ab_t, "vrp_F_p": p_one(v_ab_t), "vrp_notF": float(np.asarray(r2["beta"])[0]),
            "mz_har": {"a": mz["beta"][0], "b": mz["beta"][1], "b_se": mz["se"][1], "r2": r2_mz,
                       "bias_mean_log": float(np.mean(yz - xz))},
            "mz_dvol": {"a": mzi["beta"][0], "b": mzi["beta"][1], "b_se": mzi["se"][1], "r2": float(1 - resi.var() / yz.var()),
                        "bias_mean_log": float(np.mean(yz - xi))},
            "qlike_har_minus_dvol": float(np.mean((np.exp(yz) / np.exp(xz) - (yz - xz) - 1) - (np.exp(yz) / np.exp(xi) - (yz - xi) - 1)))}


def v0_cells(p: pl.DataFrame) -> pl.DataFrame:
    """BTC v0 cell at the start of day d (1d frame, the cell of the last closed day) joined to the panel (descriptive)."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    f = market_frame("BTCUSDT", "1d", AS_OF, funding=False, oi=False)
    lab = label(f).select(pl.col("close_ts").dt.date().alias("d"), "cell")   # close_ts 00:00 of d+1 -> known at the start of d+1
    q = p.join(lab, on="d", how="left")
    return (q.filter(pl.col("vrp").is_finite()).group_by("segment", "cell")
            .agg(pl.len().alias("n"), pl.col("vrp").mean().alias("vrp"), pl.col("F").mean().alias("share_F"),
                 pl.col("lr_fwd_trail").mean().alias("lr_fwd_trail"), pl.col("G").mean().alias("share_G"))
            .sort("segment", "cell"))


# ====================================================================== H-VOLS-2: BTC weekly straddle at real prints
def b76(F: float, K: float, s: float, T: float) -> tuple[float, float, float]:
    """Black-76 call, put and call delta (r = 0)."""
    if T <= 0 or s <= 0:
        return max(F - K, 0.0), max(K - F, 0.0), float(F > K)
    v = s * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    c = F * norm_cdf(d1) - K * norm_cdf(d2)
    return c, c - (F - K), norm_cdf(d1)


def option_rows(entry: date, expiry: date) -> pl.DataFrame:
    """Hourly aggregates of the expiry's instruments in the 08:00 and 09:00 hours of the entry day."""
    f = OPT / f"btc_{entry:%Y-%m}.parquet"
    h0 = datetime(entry.year, entry.month, entry.day, 8, tzinfo=UTC)
    out = pl.DataFrame()
    if f.exists():
        out = (pl.scan_parquet(f).filter((pl.col("expiry") == expiry) & (pl.col("hour") >= h0) & (pl.col("hour") < h0 + timedelta(hours=2)))
               .collect())
    if out.height == 0:
        out = opx_rows(entry, expiry, h0)
    return out


def opx_rows(entry: date, expiry: date, h0: datetime) -> pl.DataFrame:
    """Fallback for days after the hourly download (2026-11-14 ..): the OPX study's every-print files
    (data/research/opx/raw/opt), aggregated exactly like options_download (block and combo prints excluded)."""
    f = ROOT / "data" / "research" / "opx" / "raw" / "opt" / f"{entry:%Y-%m-%d}.parquet"
    if not f.exists():
        return pl.DataFrame()
    t0 = int(h0.timestamp() * 1000)
    exp_ms = int(datetime(expiry.year, expiry.month, expiry.day, 8, tzinfo=UTC).timestamp() * 1000)
    d = (pl.read_parquet(f).filter((pl.col("ts") >= t0) & (pl.col("ts") < t0 + 2 * H_MS) & (pl.col("exp_ms") == exp_ms)
                                    & ~pl.col("block") & ~pl.col("combo")).sort("ts"))
    if d.height == 0:
        return pl.DataFrame()
    d = d.with_columns(((pl.col("ts") // H_MS) * H_MS).alias("hms"), pl.when(pl.col("cp") > 0).then(pl.lit("C")).otherwise(pl.lit("P")).alias("cps"))
    g = d.group_by("instrument", "hms").agg(
        pl.col("K").first().alias("strike"), pl.col("cps").first().alias("cp"), pl.len().cast(pl.UInt32).alias("n"),
        pl.col("amount").sum().alias("volume"), pl.col("price").last().alias("last_price"),
        ((pl.col("price") * pl.col("amount")).sum() / pl.col("amount").sum()).alias("vwap"),
        pl.col("price").min().alias("min_price"), pl.col("price").max().alias("max_price"),
        pl.col("iv").last().alias("last_iv"), pl.col("mark").last().alias("last_mark"), pl.col("index").last().alias("last_index"),
        (pl.col("price") - pl.col("mark")).abs().median().alias("mad_mark"))
    return g.with_columns(pl.from_epoch("hms", time_unit="ms").dt.replace_time_zone("UTC").alias("hour"), pl.lit(expiry).alias("expiry"))


def straddle_entry(entry: date, expiry: date) -> dict | None:
    o = option_rows(entry, expiry)
    if o.height == 0:
        return None
    o = o.with_columns(pl.col("hour").dt.hour().alias("hh"))
    S0 = float(o.filter(pl.col("hh") == 8)["last_index"].median() or o["last_index"].median())
    for hh in (8, 9):
        oh = o.filter(pl.col("hh") == hh)
        both = (oh.group_by("strike").agg(pl.col("cp").n_unique().alias("k")).filter(pl.col("k") == 2)["strike"].to_numpy())
        if len(both) == 0:
            continue
        K = float(both[np.argmin(np.abs(both - S0))])
        if abs(math.log(K / S0)) > 0.03:
            continue
        legs = {}
        for cp in ("C", "P"):
            r = oh.filter((pl.col("strike") == K) & (pl.col("cp") == cp)).row(0, named=True)
            mark_usd = r["last_mark"] * r["last_index"]
            half = (r["mad_mark"] or 0.0) * r["last_index"]
            tick = 0.0005 if r["last_mark"] >= 0.005 else 0.0001
            legs[cp] = {"mark": mark_usd, "half": half, "bid": max(mark_usd - half, 0.0), "half_tick": 0.5 * tick * r["last_index"], "iv": (r["last_iv"] or float("nan")) / 100.0,
                        "n": int(r["n"]), "vwap": r["vwap"] * r["last_index"], "min": r["min_price"] * r["last_index"], "index": r["last_index"]}
        return {"K": K, "S0": S0, "hour": hh, "legs": legs}
    return None


def hedge_cycle(b: pl.DataFrame, fund: pl.DataFrame, t0: int, t1: int, K: float, sig: float, side: int = -1) -> dict | None:
    """Delta hedge of `side` straddles (side -1 = short) on the perp, hourly checks, band HEDGE_BAND, Black-76 at sig."""
    ms = b["ms"].to_numpy()
    op = b["open"].to_numpy()
    j0, j1 = np.searchsorted(ms, [t0, t1])
    if j1 >= len(ms) or ms[j0] != t0 or ms[j1] != t1 or (j1 - j0) != (t1 - t0) // H_MS:
        return None
    S = op[j0 : j1 + 1]                       # S[k] = perp price at t0 + k h (open of that bar), S[-1] = settlement
    nh = len(S) - 1
    h, pnl, cost = 0.0, 0.0, 0.0
    hpos = np.zeros(nh)
    for k in range(nh):
        tau = (nh - k) / 24 / 365
        _, _, dc = b76(S[k], K, sig, tau)
        target = -side * (2 * dc - 1)         # short straddle delta = -(2N(d1)-1): hedge long that
        if k == 0 or abs(target - h) > HEDGE_BAND:
            cost += TAKER * S[k] * abs(target - h)
            h = target
        hpos[k] = h
        pnl += h * (S[k + 1] - S[k])
    cost += TAKER * S[-1] * abs(h)
    # funding: settlements in (t0, t1]; position held through the settlement = the one set at the last check before it
    fm = fund["ms"].to_numpy()
    fr = fund["rate"].to_numpy()
    sel = (fm > t0) & (fm <= t1)
    fpay = 0.0
    for tm, rt in zip(fm[sel], fr[sel], strict=True):
        k = min(int((tm - t0) // H_MS) - (1 if (tm - t0) % H_MS == 0 else 0), nh - 1)
        k = max(k, 0)
        px = S[min(k + 1, nh)]
        fpay += hpos[k] * px * rt            # long pays a positive rate
    return {"S_T": float(S[-1]), "hedge_pnl": float(pnl), "hedge_cost": float(cost), "funding": float(fpay),
            "max_abs_move": float(np.max(np.abs(np.log(S / S[0]))))}


def fridays(start: date, end: date) -> list[date]:
    d = start + timedelta(days=(4 - start.weekday()) % 7)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def vols2_cycles(p: pl.DataFrame) -> pl.DataFrame:
    L = lake()
    b = perp_1h("BTCUSDT", L)
    fund = funding("BTCUSDT", L)
    pb = p.filter(pl.col("coin") == "BTC").select("d", "sig7", "atm7", "dvol")
    look = {r["d"]: r for r in pb.iter_rows(named=True)}
    rows = []
    for E in fridays(date(2020, 10, 1), (AS_OF - timedelta(days=8)).date()):
        X = E + timedelta(days=7)
        info = look.get(E)
        rec = {"entry": E, "expiry": X, "sig7": info["sig7"] if info else float("nan"), "atm7": info["atm7"] if info else float("nan")}
        en = straddle_entry(E, X)
        if en is None:
            rows.append({**rec, "status": "no_prints"})
            continue
        legs = en["legs"]
        iv = np.nanmean([legs["C"]["iv"], legs["P"]["iv"]])
        t0 = int(datetime(E.year, E.month, E.day, 8, tzinfo=UTC).timestamp() * 1000)
        t1 = t0 + 7 * DAY_MS
        hc = hedge_cycle(b, fund, t0, t1, en["K"], float(iv))
        if hc is None:
            rows.append({**rec, "status": "no_bars"})
            continue
        K, S0, ST = en["K"], en["S0"], hc["S_T"]
        prem_bid = legs["C"]["bid"] + legs["P"]["bid"]
        prem_mark = legs["C"]["mark"] + legs["P"]["mark"]
        fee = sum(min(DERIBIT_FEE * S0, DERIBIT_CAP * legs[c]["bid"]) for c in "CP")
        fee_by = sum(min(DERIBIT_FEE * S0, BYBIT_CAP * legs[c]["bid"]) for c in "CP")
        payoff = abs(ST - K)
        deliv = min(DELIV_FEE * ST, DELIV_CAP * payoff) if payoff > 0 else 0.0
        opt_leg = prem_bid - payoff
        net = opt_leg + hc["hedge_pnl"] - hc["hedge_cost"] - hc["funding"] - fee - deliv
        net_by = opt_leg + hc["hedge_pnl"] - hc["hedge_cost"] - hc["funding"] - fee_by - deliv
        # model price: Black-76 straddle mid at the svi iv_atm_7 (constant-maturity 7D) minus the same measured half-spread
        mc, mp, _ = b76(S0, K, info["atm7"], 7 / 365) if info and np.isfinite(info["atm7"]) else (float("nan"), float("nan"), 0)
        model_bid = mc + mp - (legs["C"]["half"] + legs["P"]["half"])
        rows.append({**rec, "status": "ok", "K": K, "S0": S0, "S_T": ST, "iv_entry": float(iv), "hour": en["hour"],
                     "prem_mark": prem_mark, "prem_bid": prem_bid, "half_spread": legs["C"]["half"] + legs["P"]["half"],
                     "n_prints": legs["C"]["n"] + legs["P"]["n"], "payoff": payoff, "hedge_pnl": hc["hedge_pnl"],
                     "hedge_cost": hc["hedge_cost"], "funding": hc["funding"], "fee": fee, "deliv": deliv,
                     "net_usd": net, "net_pct": net / S0 * 100, "net_pct_bybitfee": net_by / S0 * 100,
                     "extra_tickfloor": sum(max(0.0, legs[c]["half_tick"] - legs[c]["half"]) for c in "CP"),
                     "model_prem_bid": model_bid, "net_pct_model": (net - prem_bid + model_bid) / S0 * 100,
                     "max_abs_move": hc["max_abs_move"]})
    c = pl.DataFrame(rows, infer_schema_length=None)
    if "extra_tickfloor" in c.columns:
        c = c.with_columns((pl.col("net_pct") - pl.col("extra_tickfloor") / pl.col("S0") * 100).alias("net_pct_tickfloor"))
    return c.with_columns(
        (pl.col("sig7") <= GATE * pl.col("atm7")).fill_null(False).cast(pl.Int8).alias("G"),
        pl.when(pl.col("entry") < CUT).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("segment"))


def vols2_eth(p: pl.DataFrame) -> pl.DataFrame:
    """Descriptive ETH model-price version: Black-76 at iv_atm_7 (continuous ATM strike) minus a half-spread equal to the
    BTC in-sample median half-spread share of premium; same hedge rules on ETHUSDT."""
    L = lake()
    b = perp_1h("ETHUSDT", L)
    fund = funding("ETHUSDT", L)
    pe = {r["d"]: r for r in p.filter(pl.col("coin") == "ETH").iter_rows(named=True)}
    btc = pl.read_parquet(OUT / "vols2_cycles.parquet").filter((pl.col("status") == "ok") & (pl.col("segment") == "llm_in_sample"))
    hs = float((btc["half_spread"] / btc["prem_mark"]).median())
    ms = b["ms"].to_numpy()
    op = b["open"].to_numpy()
    rows = []
    for E in fridays(date(2021, 10, 1), (AS_OF - timedelta(days=8)).date()):
        info = pe.get(E)
        if info is None or not np.isfinite(info["atm7"]):
            continue
        t0 = int(datetime(E.year, E.month, E.day, 8, tzinfo=UTC).timestamp() * 1000)
        j = np.searchsorted(ms, t0)
        if j >= len(ms) or ms[j] != t0:
            continue
        S0 = float(op[j])
        K = S0
        c, pp, _ = b76(S0, K, info["atm7"], 7 / 365)
        mid = c + pp
        bid = mid * (1 - hs)
        hc = hedge_cycle(b, fund, t0, t0 + 7 * DAY_MS, K, info["atm7"])
        if hc is None:
            continue
        payoff = abs(hc["S_T"] - K)
        fee = 2 * min(DERIBIT_FEE * S0, DERIBIT_CAP * bid / 2)
        deliv = min(DELIV_FEE * hc["S_T"], DELIV_CAP * payoff) if payoff > 0 else 0.0
        net = bid - payoff + hc["hedge_pnl"] - hc["hedge_cost"] - hc["funding"] - fee - deliv
        rows.append({"entry": E, "S0": S0, "atm7": info["atm7"], "sig7": info["sig7"], "net_pct": net / S0 * 100,
                     "G": int(np.isfinite(info["sig7"]) and info["sig7"] <= GATE * info["atm7"]),
                     "segment": "llm_in_sample" if E < CUT else "clean_holdout"})
    return pl.DataFrame(rows)


def vols2_stats(c: pl.DataFrame, seg: str, col: str = "net_pct") -> dict:
    q = c.filter((pl.col("status") == "ok") & (pl.col("segment") == seg)) if "status" in c.columns else c.filter(pl.col("segment") == seg)
    if q.height == 0:
        return {"n": 0}
    x = q[col].to_numpy()
    G = q["G"].to_numpy().astype(float)
    a = nw_mean(x[G == 1], 2)
    allm = nw_mean(x, 2)
    X = np.column_stack([np.ones(len(x)), G])
    r = dk_ols(x, X, np.arange(len(x)), 2)       # weekly cycles in order: DK with one obs per week = NW(2)
    b_est, b_t = lin_t(r, np.array([0.0, 1.0]))
    gated_book = np.where(G == 1, x, 0.0)
    sh = lambda v: float(np.mean(v) / np.std(v, ddof=1) * math.sqrt(52)) if len(v) > 2 and np.std(v, ddof=1) > 0 else float("nan")  # noqa: E731
    return {"n_cycles": int(len(x)), "n_gated": int(G.sum()), "share_gated": float(G.mean()),
            "gated_mean_pct": a["mean"], "gated_t": a["t"], "gated_p": p_one(a["t"]),
            "all_mean_pct": allm["mean"], "all_t": allm["t"], "ungated_mean_pct": float(np.mean(x[G == 0])) if (G == 0).any() else float("nan"),
            "diff_b": b_est, "diff_t": b_t, "diff_p": p_one(b_t),
            "sharpe_always": sh(x), "sharpe_gated_book": sh(gated_book),
            "worst_cycle_pct": float(np.min(x)), "worst_gated_pct": float(np.min(x[G == 1])) if (G == 1).any() else float("nan"),
            "best_cycle_pct": float(np.max(x)), "hit": float((x > 0).mean()),
            "worst_entry": str(q["entry"][int(np.argmin(x))])}


def gap_stress(S0: float, iv: float, tau_days: float = 7.0, gap: float = -0.30, iv_mult: float = 2.0) -> dict:
    """Short ATM straddle (hedged to zero delta at entry) hit by an instantaneous gap with IV x iv_mult: loss in % of notional."""
    K = S0
    c0, p0, _ = b76(S0, K, iv, tau_days / 365)
    S1 = S0 * (1 + gap)
    c1, p1, _ = b76(S1, K, iv * iv_mult, tau_days / 365)
    loss = (c1 + p1) - (c0 + p0)
    return {"S0": S0, "iv": iv, "gap": gap, "iv_mult": iv_mult, "loss_pct_notional": loss / S0 * 100,
            "loss_usd_001btc": loss * 0.01, "loss_usd_01btc": loss * 0.1, "premium_pct": (c0 + p0) / S0 * 100}


# ====================================================================== H-VOLS-4: daily maker grid, universe L
def grid_day(o0: float, closes: np.ndarray, delta: float, fund_k: list[tuple[int, float]]) -> tuple[float, int]:
    """One UTC day. closes = the 24 hourly closes; inventory q = -k, k = trunc(ln(c/P0)/delta) clipped to +-4; fills at
    the level price of each crossed boundary (maker), flatten at the last close (taker), funding at settlement hours."""
    k = 0
    cash, fees, fills = 0.0, 0.0, 0
    inv_hist = np.zeros(len(closes))
    for t, c in enumerate(closes):
        x = math.log(c / o0) / delta
        kt = int(math.trunc(x))
        kt = max(-GRID_LEVELS, min(GRID_LEVELS, kt))
        while k != kt:
            if kt > k:      # moving up: boundary between m=k and m+1
                m = k
                lvl = (m + 1) if (m + 1) > 0 else m
                px = o0 * math.exp(lvl * delta)
                cash += px / o0         # inventory -k: going up we SELL one unit
                k += 1
            else:
                m = k - 1   # boundary between m and m+1 = k
                lvl = (m + 1) if (m + 1) > 0 else m
                px = o0 * math.exp(lvl * delta)
                cash -= px / o0         # going down we BUY one unit
                k -= 1
            fees += MAKER * px / o0
            fills += 1
        inv_hist[t] = -k
    q = -k
    cash += q * closes[-1] / o0
    fees += TAKER * abs(q) * closes[-1] / o0
    fpay = 0.0
    for hour_idx, rate in fund_k:   # settlement at the start of hour `hour_idx` -> inventory after close hour_idx-1
        if 1 <= hour_idx <= 23:
            fpay += inv_hist[hour_idx - 1] * rate * closes[hour_idx - 1] / o0
    return cash - fees - fpay, fills


def vols4_panel() -> pl.DataFrame:
    from ai_trader.features.vol_models import har_forecast

    L = lake()
    rows = []
    for sym in UNIVERSE_L:
        b = perp_1h(sym, L)
        if b.height < 24 * 250:
            continue
        rvd = daily_rv(b)
        days, rv = calendar_rv(rvd)
        fc = har_forecast(rv)                   # fc[i] = forecast for day i+1 made at end of day i
        trail = pl.Series(rv).fill_nan(None).rolling_mean(30, min_samples=25).to_numpy().astype(float)
        fu = funding(sym, L)
        fms, frt = fu["ms"].to_numpy(), fu["rate"].to_numpy()
        ms = b["ms"].to_numpy()
        op, cl = b["open"].to_numpy(), b["close"].to_numpy()
        for i in range(1, len(days)):
            s2 = fc[i - 1]
            if not np.isfinite(s2) or s2 <= 0 or not np.isfinite(trail[i - 1]):
                continue
            d = days[i].astype(date)
            t0 = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
            j = np.searchsorted(ms, t0)
            if j + 24 > len(ms) or ms[j] != t0 or ms[j + 23] != t0 + 23 * H_MS:
                continue
            sig = math.sqrt(s2)
            sel = (fms > t0) & (fms < t0 + DAY_MS)
            fk = [(int((m - t0) // H_MS), float(r)) for m, r in zip(fms[sel], frt[sel], strict=True) if (m - t0) % H_MS == 0]
            pnl, fills = grid_day(float(op[j]), cl[j : j + 24], GRID_STEP * sig, fk)
            rows.append({"sym": sym, "d": d, "pnl_sig": pnl / sig, "pnl": pnl, "fills": fills, "sig": sig,
                         "F1": int(s2 < trail[i - 1]), "abs_ret_sig": abs(math.log(cl[j + 23] / op[j])) / sig})
    p = pl.DataFrame(rows)
    return p.with_columns(pl.when(pl.col("d") < CUT).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("segment"),
                          pl.col("d").cast(pl.Int32).alias("tday"))


def vols4(p: pl.DataFrame, seg: str) -> dict:
    q = p.filter(pl.col("segment") == seg)
    y = q["pnl_sig"].to_numpy()
    F = q["F1"].to_numpy().astype(float)
    r = dk_ols(y, np.column_stack([np.ones(len(y)), F]), q["tday"].to_numpy(), 5)
    ab, ab_t = lin_t(r, np.array([1.0, 1.0]))
    b_, b_t = lin_t(r, np.array([0.0, 1.0]))
    per = q.group_by("d").agg(pl.col("pnl_sig").mean().alias("m")).sort("d")["m"].to_numpy()
    return {"n": int(q.height), "n_days": int(len(per)), "share_F1": float(F.mean()), "mean_all": float(np.mean(y)),
            "mean_F1": ab, "mean_F1_t": ab_t, "mean_F1_p": p_one(ab_t), "b": b_, "b_t": b_t, "b_p": p_one(b_t),
            "mean_notF1": float(np.asarray(r["beta"])[0]), "fills_per_day": float(q["fills"].mean()),
            "sharpe_daily_book": float(np.mean(per) / np.std(per, ddof=1) * math.sqrt(365)) if len(per) > 2 else float("nan"),
            "gross_hint_mean_abs_ret_sig": float(q["abs_ret_sig"].mean())}


# ====================================================================== driver
def verdict(is_ok: bool, is_wrong: bool, ho_ok: bool) -> str:
    if is_wrong:
        return "contradicts"
    return "supports" if (is_ok and ho_ok) else "inconclusive"


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"as_of": AS_OF.isoformat(), "gate": GATE}
    p = vrp_panel()
    p.write_parquet(OUT / "vrp_panel.parquet")
    for seg in ("llm_in_sample", "clean_holdout"):
        res.setdefault("H-VOLS-1", {})[seg] = {"dvol": vols1(p, seg, "dvol"), "atm30": vols1(p, seg, "atm30")}
        res.setdefault("H-VOLS-3", {})[seg] = vols3(p, seg)
    try:
        res["v0_cells"] = v0_cells(p).to_dicts()
    except Exception as e:  # noqa: BLE001
        res["v0_cells_error"] = f"{type(e).__name__}: {e}"
    c = vols2_cycles(p)
    c.write_parquet(OUT / "vols2_cycles.parquet")
    for seg in ("llm_in_sample", "clean_holdout"):
        res.setdefault("H-VOLS-2", {})[seg] = {"print": vols2_stats(c, seg), "bybit_fee": vols2_stats(c, seg, "net_pct_bybitfee"),
                                               "tick_floor": vols2_stats(c, seg, "net_pct_tickfloor"),
                                               "model_price": vols2_stats(c.filter(pl.col("net_pct_model").is_finite()), seg, "net_pct_model")}
    ok = c.filter(pl.col("status") == "ok")
    res["H-VOLS-2"]["coverage"] = {"cycles": c.height, "ok": ok.height, "status": c.group_by("status").len().to_dicts()}
    mvp = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        q = ok.filter((pl.col("segment") == seg) & pl.col("model_prem_bid").is_finite())
        rel = (q["model_prem_bid"] - q["prem_bid"]) / q["prem_bid"]
        mvp[seg] = {"n": int(q.height), "mean_model_minus_print_pct_prem": float(rel.mean() * 100), "median_model_minus_print_pct_prem": float(rel.median() * 100),
                    "mean_atm7_minus_entry_iv_volpts": float(((q["atm7"] - q["iv_entry"]) * 100).mean()),
                    "half_spread_pct_prem_median": float((q["half_spread"] / q["prem_mark"]).median() * 100)}
    res["H-VOLS-2"]["model_vs_print"] = mvp
    # DSR for the gated weekly book (in-sample), N = 20 and 100; var of SR across this block's weekly variants
    isq = ok.filter(pl.col("segment") == "llm_in_sample")
    xs = isq["net_pct"].to_numpy()
    G = isq["G"].to_numpy()
    variants = [xs, np.where(G == 1, xs, 0.0), isq["net_pct_bybitfee"].to_numpy(), np.where(G == 1, isq["net_pct_bybitfee"].to_numpy(), 0.0),
                np.nan_to_num(isq["net_pct_model"].to_numpy()), np.where(G == 1, np.nan_to_num(isq["net_pct_model"].to_numpy()), 0.0)]
    srs = np.array([v.mean() / v.std(ddof=1) for v in variants])
    res["H-VOLS-2"]["dsr_gated"] = {n: deflated_sharpe(np.where(G == 1, xs, 0.0), n, float(np.var(srs, ddof=1)), 52) for n in (20, 100)}
    res["H-VOLS-2"]["dsr_always"] = {n: deflated_sharpe(xs, n, float(np.var(srs, ddof=1)), 52) for n in (20, 100)}
    last = perp_1h("BTCUSDT").tail(1)["close"][0]
    lastiv = float(p.filter(pl.col("coin") == "BTC").sort("d")["atm7"].drop_nans().drop_nulls()[-1])
    res["gap_stress_now"] = gap_stress(float(last), lastiv)
    res["gap_stress_now_ivx1.5"] = gap_stress(float(last), lastiv, iv_mult=1.5)
    try:
        e = vols2_eth(p)
        e.write_parquet(OUT / "vols2_eth.parquet")
        res["H-VOLS-2"]["eth_model"] = {seg: vols2_stats(e, seg) for seg in ("llm_in_sample", "clean_holdout")}
    except Exception as ex:  # noqa: BLE001
        res["H-VOLS-2"]["eth_model_error"] = f"{type(ex).__name__}: {ex}"
    g = vols4_panel()
    g.write_parquet(OUT / "vols4_grid.parquet")
    for seg in ("llm_in_sample", "clean_holdout"):
        res.setdefault("H-VOLS-4", {})[seg] = vols4(g, seg)
    # ---------------- verdicts (registered rules, Holm within segment)
    pv = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        v1 = res["H-VOLS-1"][seg]["dvol"]
        v2 = res["H-VOLS-2"][seg]["print"]
        v3 = res["H-VOLS-3"][seg]
        v4 = res["H-VOLS-4"][seg]
        pv[seg] = {"H-VOLS-1": max(v1["b_p"], v1["ab_p"]), "H-VOLS-2": max(v2.get("gated_p", float("nan")), v2.get("diff_p", float("nan"))),
                   "H-VOLS-3": max(v3["i_ab_p"], v3["i_b_p"], v3["vrp_F_p"]), "H-VOLS-4": max(v4["mean_F1_p"], v4["b_p"])}
    hp = {seg: holm(pv[seg]) for seg in pv}
    res["p_primary"], res["p_holm"] = pv, hp
    I, H = "llm_in_sample", "clean_holdout"
    crit = {}
    a, b_ = res["H-VOLS-1"][I]["dvol"], res["H-VOLS-1"][H]["dvol"]
    crit["H-VOLS-1"] = (hp[I]["H-VOLS-1"] < 0.05 and a["b"] > 0 and a["ab"] > 0, a["b"] <= 0,
                        b_["b"] > 0 and b_["ab"] > 0 and hp[H]["H-VOLS-1"] < 0.05)
    a, b_ = res["H-VOLS-2"][I]["print"], res["H-VOLS-2"][H]["print"]
    crit["H-VOLS-2"] = (hp[I]["H-VOLS-2"] < 0.05 and a["gated_mean_pct"] > 0 and a["diff_b"] > 0, a["gated_mean_pct"] <= 0,
                        b_.get("gated_mean_pct", -1) > 0 and b_.get("diff_b", -1) > 0 and hp[H]["H-VOLS-2"] < 0.05)
    a, b_ = res["H-VOLS-3"][I], res["H-VOLS-3"][H]
    crit["H-VOLS-3"] = (hp[I]["H-VOLS-3"] < 0.05 and a["i_ab"] < 0 and a["i_b"] < 0 and a["vrp_F"] > 0, a["i_ab"] >= 0 or a["vrp_F"] <= 0,
                        b_["i_ab"] < 0 and b_["i_b"] < 0 and b_["vrp_F"] > 0 and hp[H]["H-VOLS-3"] < 0.05)
    a, b_ = res["H-VOLS-4"][I], res["H-VOLS-4"][H]
    crit["H-VOLS-4"] = (hp[I]["H-VOLS-4"] < 0.05 and a["mean_F1"] > 0 and a["b"] > 0, a["mean_F1"] <= 0,
                        b_["mean_F1"] > 0 and b_["b"] > 0 and hp[H]["H-VOLS-4"] < 0.05)
    v = {k: verdict(*c) for k, c in crit.items()}
    res["verdict_is"] = {k: ("contradicts" if c[1] else ("supports" if c[0] else "inconclusive")) for k, c in crit.items()}
    res["verdicts"] = v
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    note = "AUDIT2/VOLS 2026-12-08; rules in research/hypotheses.yaml block VOLS; report research/reports/audit2_vols_2026-12-08.md"
    for hid in ("H-VOLS-1", "H-VOLS-2", "H-VOLS-3", "H-VOLS-4"):
        for seg in ("llm_in_sample", "clean_holdout"):
            m = res[hid][seg]
            if hid == "H-VOLS-1":
                m = m["dvol"]
            if hid == "H-VOLS-2":
                m = {k: m["print"].get(k) for k in ("n_cycles", "n_gated", "gated_mean_pct", "gated_t", "diff_b", "diff_t", "sharpe_always", "sharpe_gated_book", "worst_cycle_pct")}
            m = {k: vv for k, vv in m.items() if not isinstance(vv, (dict, list))}
            m["p_holm"] = res["p_holm"][seg][hid]
            seg_verdict = res["verdicts"][hid] if seg == "clean_holdout" else res["verdict_is"][hid]
            rec(hid, seg, seg_verdict, m, note=note, data="data/research/vols/results.json")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        r = run()
        print(json.dumps(r["verdicts"], indent=1))
    elif cmd == "record":
        record()
