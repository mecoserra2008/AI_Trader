"""SQZH common layer (block SQZH, registered 3976744): paths, segments, the reconciled Book v1c, weeks and bad weeks, the
point-in-time sleeve sides (fundr trades_A0), the 18 week-start features, the section-3a walk-forward gate, the
TRADE-OFF rule and the MEASURE rule.

Pure functions where possible; loaders only read (data/lake through Lake.read_asof, data/research/* parquet). Nothing
here writes outside data/research/sqzh.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sqzh"
FUNDR = ROOT / "data" / "research" / "fundr"

IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-18")
W_IS_END, W_HO0, W_HO_END = pd.Timestamp("2026-06-28"), pd.Timestamp("2026-07-06"), pd.Timestamp("2026-12-13")
SEED, REPS, BLOCK = 20261227, 4000, 20.0
DAY_MS = 86_400_000
COINS6 = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
FEATURES = ("net_side", "n_short", "btc_r1w", "btc_r4w", "alt_r1w", "btc_f24", "med6_f24", "btc_pct_f24_365", "btc_dloi24", "btc_ls_z",
            "basis30", "dvol", "dvol_chg1w", "rr25", "disp1w", "crypto_r4w", "fut_r4w", "v1c_dd")
SR_FLOOR = -0.05                     # trade-off rule: largest Sharpe cost the tail route tolerates


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "/deribit_ticks" in s or "/opx/raw" in s:
        raise PermissionError(f"refusing to write {p}")
    return Path(p)


def ms(ts: pd.Timestamp) -> int:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.timestamp() * 1000)


# ====================================================================== v1c
def load_base():
    """(W, V, meta, comp) with comp = the frozen compose of the v1 clusters, comp['v1c'] reconciled to book_daily_v1c."""
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.metals import book as MB

    W, V, meta = BT.load_v()
    comp = MB.compose_book(V, W, SP.clusters("v1"))
    ref = pd.read_parquet(ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    rc = float((comp["v1c"].reindex(ref.index) - ref["v1c"]).abs().max())
    if not rc < 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    comp.attrs["reconcile"] = rc
    return W, V, meta, comp


# ====================================================================== weeks
def week_start(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return (idx - pd.to_timedelta(idx.day_of_week, unit="D")).normalize()


def weekly(x: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Sum over Monday..Sunday weeks (index = Monday); only complete 7-day weeks are kept."""
    g = x.groupby(week_start(x.index))
    out = g.sum()
    n = g.size()
    return out.loc[n[n == 7].index]


def week_seg(ws: pd.DatetimeIndex) -> np.ndarray:
    ws = pd.DatetimeIndex(ws)
    we = ws + pd.Timedelta(days=6)
    return np.where(we <= W_IS_END, "IS", np.where((ws >= W_HO0) & (we <= W_HO_END), "HO", ""))


def bad_weeks(v1c_daily: pd.Series) -> tuple[pd.DataFrame, float]:
    """Weekly v1c with segment and the bad-week flag (IS 10 % quantile; HO uses the IS threshold)."""
    w = weekly(v1c_daily.loc[IS0:END]).to_frame("v1c")
    w = w.loc[w.index >= IS0]
    w["seg"] = week_seg(w.index)
    w = w[w["seg"] != ""]
    thr = float(w.loc[w["seg"] == "IS", "v1c"].quantile(0.10))
    w["bad"] = w["v1c"] <= thr
    return w, thr


def dd_episodes(r: pd.Series) -> pd.DataFrame:
    """Peak -> trough -> recovery episodes of compounded returns r (daily)."""
    eq = (1 + r.fillna(0.0)).cumprod()
    pk = eq.cummax()
    dd = eq / pk - 1
    rows, i, n = [], 0, len(eq)
    vals, idx = dd.to_numpy(), eq.index
    while i < n:
        if vals[i] < 0:
            j = i
            while j < n and vals[j] < 0:
                j += 1
            seg = vals[i:j]
            k = i + int(np.argmin(seg))
            rows.append({"peak": idx[i - 1] if i > 0 else idx[i], "trough": idx[k], "recovered": idx[j] if j < n else None,
                         "depth": float(seg.min()), "days_to_trough": int((idx[k] - (idx[i - 1] if i > 0 else idx[i])).days)})
            i = j
        else:
            i += 1
    return pd.DataFrame(rows)


# ====================================================================== sleeve sides (fundr trades_A0, spec A walk)
def a0_trades(coins=COINS6) -> pd.DataFrame:
    t = pd.read_parquet(FUNDR / "trades_A0.parquet", columns=["sym", "side", "entry_ms", "exit_ms"])
    return t[t["sym"].isin(coins)].reset_index(drop=True)


def sides_at(times_ms: np.ndarray, trades: pd.DataFrame, coins=COINS6) -> pd.DataFrame:
    """Side (+1 / -1 / 0) of each coin at each time t: a trade is open iff entry_ms <= t < exit_ms (known at t)."""
    times_ms = np.asarray(times_ms, dtype=np.int64)
    out = pd.DataFrame(0, index=times_ms, columns=list(coins), dtype=np.int64)
    for c in coins:
        g = trades[trades["sym"] == c]
        col = np.zeros(len(times_ms), dtype=np.int64)
        for s, a, b in g[["side", "entry_ms", "exit_ms"]].itertuples(index=False):
            lo, hi = np.searchsorted(times_ms, a, "left"), np.searchsorted(times_ms, b, "left")
            col[lo:hi] = int(s)
        out[c] = col
    return out


# ====================================================================== market inputs
def frames(sym: str) -> pd.DataFrame:
    f = pd.read_parquet(FUNDR / "frames" / f"{sym}.parquet", columns=["close_ms", "close", "sigma4"])
    return f.set_index("close_ms").sort_index()


def feat(sym: str) -> pd.DataFrame:
    f = pd.read_parquet(FUNDR / "feat" / f"{sym}.parquet")
    return f.set_index("close_ms").sort_index()


def funding(sym: str) -> pd.DataFrame:
    return pd.read_parquet(FUNDR / "feat" / f"{sym}_funding.parquet").sort_values("ev").reset_index(drop=True)


def l20() -> list[str]:
    return sorted(p.stem for p in (FUNDR / "frames").glob("*.parquet"))


def daily_closes(syms: list[str]) -> pd.DataFrame:
    """00:00 UTC closes (columns = syms, index = close day as Timestamp)."""
    cols = {}
    for s in syms:
        f = frames(s)
        f = f[f.index % DAY_MS == 0]
        cols[s] = pd.Series(f["close"].to_numpy(float), index=pd.to_datetime(f.index, unit="ms"))
    return pd.DataFrame(cols).sort_index()


def deribit_series(series: str, entity: str = "BTC", source: str = "deribit_svi") -> pd.DataFrame:
    """(known_ts ms, value) sorted, from the lake through Lake.read_asof (as_of now; asof-joined on known_ts by callers)."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    import polars as pl

    df = Lake().read_asof("alt_series", datetime.now(UTC), symbols=[entity], filters={"source": source, "series_id": series},
                          columns=["event_ts", "known_ts", "value"])
    kn = df["known_ts"].dt.epoch("ms") if df.schema["known_ts"] != pl.Int64 else df["known_ts"]
    out = pd.DataFrame({"kn": kn.to_numpy().astype(np.int64), "value": df["value"].to_numpy().astype(float)})
    return out.sort_values("kn").reset_index(drop=True)


def asof_value(src: pd.DataFrame, times_ms: np.ndarray) -> np.ndarray:
    """Latest value with known_ts <= t (NaN before the first)."""
    kn = src["kn"].to_numpy(np.int64)
    j = np.searchsorted(kn, np.asarray(times_ms, np.int64), "right") - 1
    v = src["value"].to_numpy(float)
    return np.where(j >= 0, v[np.clip(j, 0, None)], np.nan)


def feat_at(sym: str, col: str, times_ms: np.ndarray) -> np.ndarray:
    """fundr feature `col` at the close exactly at t (the features are point in time at their close)."""
    f = feat(sym)[col]
    return f.reindex(np.asarray(times_ms, np.int64)).to_numpy(float)


def features(times: pd.DatetimeIndex, comp: pd.DataFrame, closes: pd.DataFrame | None = None, trades: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 18 registered ex-ante features at each time t (00:00 UTC timestamps); every input has known_ts <= t."""
    times = pd.DatetimeIndex(times)
    tm = np.array([ms(t) for t in times], dtype=np.int64)
    syms = l20()
    closes = closes if closes is not None else daily_closes(syms)
    trades = trades if trades is not None else a0_trades()
    sd = sides_at(tm, trades)
    out = pd.DataFrame(index=times)
    out["net_side"] = sd.sum(axis=1).to_numpy()
    out["n_short"] = (sd < 0).sum(axis=1).to_numpy()
    lc = np.log(closes)
    r7 = lc - lc.shift(7, freq="D").reindex(lc.index)
    r28 = lc - lc.shift(28, freq="D").reindex(lc.index)
    out["btc_r1w"] = r7["BTCUSDT"].reindex(times).to_numpy()
    out["btc_r4w"] = r28["BTCUSDT"].reindex(times).to_numpy()
    alts = [s for s in syms if s not in ("BTCUSDT", "ETHUSDT")]
    out["alt_r1w"] = r7[alts].reindex(times).mean(axis=1, skipna=True).to_numpy()
    out["btc_f24"] = feat_at("BTCUSDT", "f24", tm)
    out["med6_f24"] = np.nanmedian(np.vstack([feat_at(c, "f24", tm) for c in COINS6]), axis=0)
    out["btc_pct_f24_365"] = feat_at("BTCUSDT", "pct_f24_365", tm)
    out["btc_dloi24"] = feat_at("BTCUSDT", "dloi24", tm)
    out["btc_ls_z"] = feat_at("BTCUSDT", "ls_z", tm)
    out["basis30"] = asof_value(deribit_series("iv_basis_ann_30"), tm)
    dv = deribit_series("dvol_close", source="deribit")
    out["dvol"] = asof_value(dv, tm)
    out["dvol_chg1w"] = out["dvol"] - asof_value(dv, tm - 7 * DAY_MS)
    out["rr25"] = asof_value(deribit_series("iv_rr25_30"), tm)
    dr = lc.diff()
    xs = dr.std(axis=1, skipna=True).where(dr.notna().sum(axis=1) >= 5)
    disp = xs.rolling(7, min_periods=5).mean()             # day index = close day; the close at t ends the window
    out["disp1w"] = disp.reindex(times).to_numpy()
    # book quantities: book day d (return over [d, d+1)) is known at d+1 00:00, so use days < t
    cr = comp["contrib_CRYPTO"].rolling(28, min_periods=20).sum().shift(1)
    fu = comp["contrib_FUT"].rolling(28, min_periods=20).sum().shift(1)
    eq = (1 + comp["v1c"].fillna(0.0)).cumprod()
    dd = (eq / eq.cummax() - 1).shift(1)
    out["crypto_r4w"] = cr.reindex(times).to_numpy()
    out["fut_r4w"] = fu.reindex(times).to_numpy()
    out["v1c_dd"] = dd.reindex(times).to_numpy()
    return out[list(FEATURES)]


# ====================================================================== statistics
def nw_ols_dummy(y: np.ndarray, d: np.ndarray, lag: int = 4) -> dict:
    """y = a + b d + e, Newey-West (Bartlett) SE of b; one-sided p for b > 0 and b < 0 (normal reference)."""
    from scipy.stats import norm

    y, d = np.asarray(y, float), np.asarray(d, float)
    ok = np.isfinite(y) & np.isfinite(d)
    y, d = y[ok], d[ok]
    n = len(y)
    if n < 10 or d.sum() < 1 or d.sum() >= n:
        return {"n": int(n), "n_bad": int(d.sum())}
    X = np.column_stack([np.ones(n), d])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, min(lag, n - 1) + 1):
        w = 1 - k / (lag + 1)
        G = u[k:].T @ u[:-k]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = math.sqrt(max(V[1, 1], 1e-300))
    t = beta[1] / se
    return {"n": int(n), "n_bad": int(d.sum()), "mean_bad": float(y[d == 1].mean()), "mean_other": float(y[d == 0].mean()), "b": float(beta[1]),
            "se": se, "t": float(t), "p_pos": float(1 - norm.cdf(t)), "p_neg": float(norm.cdf(t))}


def measure_verdict(is_: dict, ho: dict, alpha: float = 0.05) -> dict:
    def seg(r: dict) -> str:
        if "b" not in r:
            return "inconclusive"
        if r["b"] > 0 and r["p_pos"] < alpha and r["mean_bad"] > 0:
            return "supports"
        if r["b"] < 0 and r["p_neg"] < alpha:
            return "contradicts"
        return "inconclusive"

    a, b = seg(is_), seg(ho)
    v = "supports" if (a == b == "supports") else ("contradicts" if (a == b == "contradicts") else "inconclusive")
    return {"verdict": v, "llm_in_sample": a, "clean_holdout": b}


def tradeoff_point(x: np.ndarray, y: np.ndarray) -> dict:
    """Point estimates of the trade-off rule quantities, x = candidate daily book, y = v1c."""
    from ai_trader.research.volmon import sizing as Z

    return {"dSR": Z.sharpe(x) - Z.sharpe(y), "dES5": Z.es(x) - Z.es(y), "dMDD": Z.max_dd_comp(x) - Z.max_dd_comp(y)}


def gate_ok(pt: dict) -> bool:
    """Walk-forward gate condition on past point estimates."""
    return bool(pt["dSR"] > 0 or (pt["dES5"] < 0 and pt["dSR"] >= SR_FLOOR))


def wf_gate(static_book: pd.Series, base: pd.Series, first_live: pd.Timestamp, years=range(2022, 2027)) -> dict[int, bool]:
    """Section-3a walk-forward gate: active in year Y iff over [first_live, 31 Dec Y-1] (>= 365 days) the always-on book
    beat v1c by the trade-off rule's point estimates."""
    out = {}
    for y in years:
        hi = pd.Timestamp(f"{y - 1}-12-31")
        if (hi - first_live).days + 1 < 365:
            out[y] = False
            continue
        x = static_book.loc[first_live:hi].fillna(0.0).to_numpy()
        b = base.loc[first_live:hi].fillna(0.0).to_numpy()
        out[y] = gate_ok(tradeoff_point(x, b))
    return out


def gate_mask(index: pd.DatetimeIndex, g: dict[int, bool]) -> pd.Series:
    return pd.Series([1.0 if g.get(d.year, False) else 0.0 for d in index], index=index)


def size_cut_check(x: np.ndarray, y: np.ndarray) -> dict:
    """The O9 test: does the candidate beat the mean-matched size cut k*v1c on ES5 and max DD?"""
    from ai_trader.research.volmon import sizing as Z

    k = float(np.mean(x) / np.mean(y)) if np.mean(y) != 0 else float("nan")
    yk = (k if (np.isfinite(k) and k < 1) else 1.0) * y
    return {"k": k, "es5_x": Z.es(x), "es5_cut": Z.es(yk), "mdd_x": Z.max_dd_comp(x), "mdd_cut": Z.max_dd_comp(yk),
            "beats_cut": bool(Z.es(x) < Z.es(yk) and Z.max_dd_comp(x) < Z.max_dd_comp(yk))}      # both positive magnitudes


def tradeoff_verdict(cmp_is: dict, cmp_ho: dict, cut_is: dict, alpha: float = 0.15) -> dict:
    """The registered TRADE-OFF RULE. cmp_* = metals.book.compare entries (diff = Sharpe, es5_diff = ES5)."""
    s_is, s_ho, e_is, e_ho = cmp_is["diff"], cmp_ho["diff"], cmp_is["es5_diff"], cmp_ho["es5_diff"]
    sharpe_route = s_is["diff"] > 0 and s_is["p_le0"] < alpha and s_ho["diff"] > 0
    tail_route = (e_is["diff"] < 0 and e_is["p_ge0"] < alpha and e_ho["diff"] < 0 and s_is["diff"] >= SR_FLOOR and cut_is["beats_cut"])
    contra = s_is["diff"] < 0 and s_is["p_ge0"] < alpha and s_ho["diff"] < 0 and not tail_route
    v = "supports" if (sharpe_route or tail_route) else ("contradicts" if contra else "inconclusive")
    seg_is = ("supports" if ((s_is["diff"] > 0 and s_is["p_le0"] < alpha) or (e_is["diff"] < 0 and e_is["p_ge0"] < alpha and s_is["diff"] >= SR_FLOOR and cut_is["beats_cut"]))
              else ("contradicts" if (s_is["diff"] < 0 and s_is["p_ge0"] < alpha) else "inconclusive"))
    seg_ho = ("supports" if ((s_ho["diff"] > 0 and s_ho["p_le0"] < alpha) or (e_ho["diff"] < 0 and e_ho["p_ge0"] < alpha))
              else ("contradicts" if (s_ho["diff"] < 0 and s_ho["p_ge0"] < alpha) else "inconclusive"))
    strict = bool((sharpe_route and s_is["p_le0"] < 0.05 and s_ho["p_le0"] < 0.05) or (tail_route and e_is["p_ge0"] < 0.05 and e_ho["p_ge0"] < 0.05))
    p_bh = min(1.0, 2 * min(s_is["p_le0"], e_is["p_ge0"]))
    return {"verdict": v, "llm_in_sample": seg_is, "clean_holdout": seg_ho, "sharpe_route": bool(sharpe_route), "tail_route": bool(tail_route),
            "tier3a": bool(sharpe_route or tail_route), "strict": strict, "p_for_bh": p_bh}
