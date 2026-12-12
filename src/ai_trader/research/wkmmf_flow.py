"""WKMMF flow features on the WKMM weekend minute grid (block WKMMF; definitions frozen in the registration header).

    uv run python -m ai_trader.research.wkmmf_flow build    -> data/research/wkmmf/flow/<fri>.parquet  (tick subset)
                                                               data/research/wkmmf/bvc/<fri>.parquet   (all MM books)
                                                               data/research/wkmmf/flow_symwk.parquet  (per sym-weekend)

Every feature at W_q minute t uses only data with timestamps before the end of minute t (the decision minute: quotes for
t+1 are set from the close of t). Warm-up starts Fri 19:00 UTC (tick window start).

Tick features (true aggressor side, Bybit archive):
    tfi15 / tfi60   (B - S) / (B + S) of taker USD over the trailing 15 / 60 minutes
    vpin50 / vpin10 volume-clock VPIN (Easley, Lopez de Prado, O'Hara 2012): buckets of V_b USD (trades split across
                    bucket edges pro rata), VPIN = sum over the last n buckets of |B - S| / (n V_b); V_b = 5 x the mean
                    W_q USD volume per minute of the symbol's previous <= 4 weekends (WKMM panel turn_wq, point-in-time)
    vpin50_pct      ECDF of vpin50 against the symbol's own vpin50 minute values on previous weekends (W_q)
    lam60 / lam_exp Kyle lambda: OLS slope of the 1 m return (bp) on 1 m signed USD flow ($k) over the trailing 60 min /
                    expanding from Fri 19:00 UTC; lam_rel = lam60 / lam_exp
    tox60           taker toxicity: USD-weighted 5 min markout of taker flow, sum_u (B_u - S_u)(C_{u+5}/VWAP_u - 1) /
                    sum_u (B_u + S_u) over u in [t-64, t-5] (bp; only markouts known at t); tox_z = tox60 / (1e4 sigma_W sqrt 5)
    big60           share of taker USD in trades >= 10k USD over the trailing 60 min (descriptive)
BVC features (1 m klines, every MM book): buy share of a bar = Phi(r_1m / sigma_W) (bulk volume classification, Easley et
    al. 2016); bvc_vpin50 / bvc_vpin10 / bvc_tfi15 with the same buckets; bvc_vpin50_pct as above.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research.wkmmf_ticks import TICKS, window

OUT = ws.ROOT / "data" / "research" / "wkmmf"
BUCKET_MIN = 5.0
BIG_USD = 10_000.0
NS_MIN = 60_000_000_000


def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(ws.OUT / "panel.parquet")
    panel["fri"] = pd.to_datetime(panel.fri).dt.date
    return ws.with_sd_sigma(panel)


def bucket_usd(panel: pd.DataFrame, sym: str, fri: date) -> float:
    """V_b = 5 x mean W_q USD per minute over the symbol's previous <= 4 weekends (NaN if none)."""
    g = panel[(panel.symbol == sym) & (panel.fri < fri) & (panel.turn_wq > 0)].sort_values("fri").tail(4)
    if not len(g):
        return np.nan
    tt = ws.weekend_times(fri, "us_stock")
    n = (tt["te"] - tt["ws"]) / pd.Timedelta(minutes=1)
    return float(BUCKET_MIN * np.median(g.turn_wq.values) / n)


def vpin_buckets(ts_min: np.ndarray, usd: np.ndarray, buy_usd: np.ndarray, vb: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Volume-clock VPIN. ts_min: minute index of each trade (sorted); usd: trade USD; buy_usd: buyer-initiated USD of each
    trade (= usd for a buy, 0 for a sell, or a BVC fraction). Returns (minute index at which bucket k completes, VPIN_n
    at bucket k; NaN for k < n)."""
    if not np.isfinite(vb) or vb <= 0 or len(usd) == 0:
        return np.zeros(0, int), np.zeros(0)
    cv = np.r_[0.0, np.cumsum(usd)]
    cb = np.r_[0.0, np.cumsum(buy_usd)]
    nb = int(cv[-1] // vb)
    if nb < 1:
        return np.zeros(0, int), np.zeros(0)
    edges = vb * np.arange(1, nb + 1)
    cb_e = np.interp(edges, cv, cb)                    # pro-rata split inside the trade that crosses an edge
    buy = np.diff(np.r_[0.0, cb_e])
    oi = np.abs(2 * buy - vb) / vb                     # |B - S| / V_b
    k = np.searchsorted(cv, edges, side="left") - 1    # trade that completes bucket k
    k = np.clip(k, 0, len(ts_min) - 1)
    done = ts_min[k]
    cs = np.cumsum(oi)
    v = np.full(nb, np.nan)
    if nb >= n:
        v[n - 1:] = (cs[n - 1:] - np.r_[0.0, cs[:-n]]) / n
    return done, v


def at_minutes(done: np.ndarray, val: np.ndarray, M: int) -> np.ndarray:
    """Value of the latest bucket completed in minute <= t, for t = 0..M-1."""
    out = np.full(M, np.nan)
    if not len(done):
        return out
    idx = np.searchsorted(done, np.arange(M), side="right") - 1
    ok = idx >= 0
    out[ok] = val[idx[ok]]
    return out


def _roll(x: np.ndarray, w: int) -> np.ndarray:
    c = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
    out = c[w:] - c[:-w]
    return np.r_[c[1:w], out] if w > 1 else out


def kyle(r: np.ndarray, q: np.ndarray, w: int | None, min_n: int = 30) -> np.ndarray:
    """OLS slope of r on q (with intercept) over the trailing w minutes (None = expanding)."""
    ok = np.isfinite(r) & np.isfinite(q)
    r0, q0, one = np.where(ok, r, 0.0), np.where(ok, q, 0.0), ok.astype(float)
    if w is None:
        S = [np.cumsum(a) for a in (one, q0, r0, q0 * q0, q0 * r0)]
    else:
        S = [_roll(a, w) for a in (one, q0, r0, q0 * q0, q0 * r0)]
    n, sq, sr, sqq, sqr = S
    with np.errstate(divide="ignore", invalid="ignore"):
        var = sqq - sq * sq / n
        cov = sqr - sq * sr / n
        lam = np.where((n >= min_n) & (var > 1e-12), cov / var, np.nan)
    return lam


def tick_features(tk: pd.DataFrame, fri: date, vb: float, sig: float) -> dict[str, np.ndarray]:
    """Minute features on the extended axis [Fri 19:00 UTC, Mon 14:40 UTC)."""
    t0, t1 = window(fri)
    M = int((t1 - t0) / pd.Timedelta(minutes=1))
    tm = ((tk.ts_us.values * 1000 - t0.value) // NS_MIN).astype(int)
    tm = np.clip(tm, 0, M - 1)
    usd = tk.usd.values
    buy = np.where(tk.side.values > 0, usd, 0.0)
    B = np.bincount(tm, weights=buy, minlength=M)
    V = np.bincount(tm, weights=usd, minlength=M)
    S = V - B
    ntr = np.bincount(tm, minlength=M).astype(float)
    pv = np.bincount(tm, weights=usd * 0 + tk.price.values * usd, minlength=M)
    vwap = np.where(V > 0, pv / np.where(V > 0, V, 1), np.nan)
    last = pd.Series(tk.price.values).groupby(tm).last()
    C = pd.Series(np.nan, index=np.arange(M))
    C.loc[last.index] = last.values
    C = C.ffill().values
    big = np.bincount(tm, weights=np.where(usd >= BIG_USD, usd, 0.0), minlength=M)
    f = {"buy": B, "sell": S, "ntr": ntr, "close": C}
    for w in (15, 60):
        sb, sv = _roll(B - S, w), _roll(V, w)
        f[f"tfi{w}"] = np.where(sv > 0, sb / np.where(sv > 0, sv, 1), np.nan)
    f["big60"] = np.where(_roll(V, 60) > 0, _roll(big, 60) / np.where(_roll(V, 60) > 0, _roll(V, 60), 1), np.nan)
    for n in (50, 10):
        d, v = vpin_buckets(tm, usd, buy, vb, n)
        f[f"vpin{n}"] = at_minutes(d, v, M)
    r = np.r_[np.nan, np.diff(np.log(C))] * 1e4
    q = (B - S) / 1000.0
    f["lam60"] = kyle(r, q, 60)
    f["lam_exp"] = kyle(r, q, None, 120)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["lam_rel"] = np.where(f["lam_exp"] > 0, f["lam60"] / f["lam_exp"], np.nan)
    # taker toxicity: 5 min markout of taker flow known at t
    c5 = np.r_[C[5:], np.full(5, np.nan)]
    mk = np.where(V > 0, (c5 / vwap - 1) * 1e4, np.nan)
    num = np.nan_to_num((B - S) * mk)
    num = np.where(np.isfinite(mk), num, 0.0)
    den = np.where(np.isfinite(mk), V, 0.0)
    sn = np.r_[np.zeros(5), _roll(num, 60)[:-5]]       # u in [t-64, t-5]
    sd = np.r_[np.zeros(5), _roll(den, 60)[:-5]]
    f["tox60"] = np.where(sd > 0, sn / np.where(sd > 0, sd, 1), np.nan)
    f["tox_z"] = f["tox60"] / (1e4 * sig * np.sqrt(5)) if np.isfinite(sig) and sig > 0 else np.full(M, np.nan)
    return f


def bvc_features(bars: pd.DataFrame, fri: date, vb: float, sig: float) -> dict[str, np.ndarray]:
    t0, t1 = window(fri)
    M = int((t1 - t0) / pd.Timedelta(minutes=1))
    b = bars[(bars.t >= t0) & (bars.t < t1)].copy()
    out = {k: np.full(M, np.nan) for k in ("bvc_vpin50", "bvc_vpin10", "bvc_tfi15")}
    if not len(b) or not np.isfinite(sig) or sig <= 0:
        return out
    tm = ((b.t.values.astype("datetime64[ns]").astype("int64") - t0.value) // NS_MIN).astype(int)
    prev = bars[bars.t < t0].c
    c_prev = np.r_[prev.iloc[-1] if len(prev) else b.c.values[0], b.c.values[:-1]]
    r = np.log(b.c.values / c_prev)
    fb = stats.norm.cdf(r / sig)
    usd = b.to.values.astype(float)
    buy = usd * fb
    for n in (50, 10):
        d, v = vpin_buckets(tm, usd, buy, vb, n)
        out[f"bvc_vpin{n}"] = at_minutes(d, v, M)
    B = np.bincount(tm, weights=buy, minlength=M)
    V = np.bincount(tm, weights=usd, minlength=M)
    sv = _roll(V, 15)
    out["bvc_tfi15"] = np.where(sv > 0, _roll(2 * B - V, 15) / np.where(sv > 0, sv, 1), np.nan)
    return out


def wq_slice(fri: date) -> slice:
    t0, _ = window(fri)
    tt = ws.weekend_times(fri, "us_stock")
    off = int((tt["ws"] - t0) / pd.Timedelta(minutes=1))
    T = int((tt["te"] - tt["ws"]) / pd.Timedelta(minutes=1))
    return slice(off, off + T)


TICK_COLS = ("tfi15", "tfi60", "vpin50", "vpin10", "lam60", "lam_exp", "lam_rel", "tox60", "tox_z", "big60", "buy", "sell", "ntr")


def build() -> dict:
    panel = load_panel()
    rep = pd.read_parquet(ws.OUT / "replay.parquet", columns=["fri", "strat", "symbol"])
    rep = rep[rep.strat == "D"]
    rep["fri"] = pd.to_datetime(rep.fri).dt.date
    frs = sorted(rep.fri.unique())
    (OUT / "flow").mkdir(parents=True, exist_ok=True)
    (OUT / "bvc").mkdir(parents=True, exist_ok=True)
    pv = panel.set_index(["symbol", "fri"]).sig_w
    symwk = []
    hist_t: dict[str, list[np.ndarray]] = {}      # previous weekends' vpin50 minute values per symbol (ECDF)
    hist_b: dict[str, list[np.ndarray]] = {}
    kl_cache: dict[str, pd.DataFrame] = {}
    for fri in frs:
        sl = wq_slice(fri)
        syms = sorted(rep[rep.fri == fri].symbol.unique())
        rows_t, rows_b = [], []
        for sym in syms:
            vb = bucket_usd(panel, sym, fri)
            sig = float(pv.get((sym, fri), np.nan))
            if sym not in kl_cache:
                if len(kl_cache) > 12:
                    kl_cache.clear()
                kl_cache[sym] = ws.load_k1m(sym)
            fb = bvc_features(kl_cache[sym], fri, vb, sig)
            d = {k: v[sl] for k, v in fb.items()}
            pct = np.full(len(d["bvc_vpin50"]), np.nan)
            if hist_b.get(sym):
                ref = np.sort(np.concatenate(hist_b[sym]))
                ok = np.isfinite(d["bvc_vpin50"])
                pct[ok] = np.searchsorted(ref, d["bvc_vpin50"][ok], side="right") / len(ref)
            d["bvc_vpin50_pct"] = pct
            hv = d["bvc_vpin50"][np.isfinite(d["bvc_vpin50"])]
            if len(hv):
                hist_b.setdefault(sym, []).append(hv)
            df = pd.DataFrame({k: v.astype("float32") for k, v in d.items()})
            df.insert(0, "t", np.arange(len(df), dtype="int16"))
            df.insert(0, "symbol", sym)
            rows_b.append(df)
            f = TICKS / sym / f"{fri.isoformat()}.parquet"
            if not f.is_file():
                continue
            tk = pd.read_parquet(f)
            if not len(tk):
                continue
            ft = tick_features(tk, fri, vb, sig)
            d = {k: ft[k][sl] for k in TICK_COLS}
            pct = np.full(len(d["vpin50"]), np.nan)
            if hist_t.get(sym):
                ref = np.sort(np.concatenate(hist_t[sym]))
                ok = np.isfinite(d["vpin50"])
                pct[ok] = np.searchsorted(ref, d["vpin50"][ok], side="right") / len(ref)
            d["vpin50_pct"] = pct
            hv = d["vpin50"][np.isfinite(d["vpin50"])]
            if len(hv):
                hist_t.setdefault(sym, []).append(hv)
            df = pd.DataFrame({k: v.astype("float32") for k, v in d.items()})
            df.insert(0, "t", np.arange(len(df), dtype="int16"))
            df.insert(0, "symbol", sym)
            rows_t.append(df)
            # per symbol-weekend summary (W_q only) + BVC-vs-true agreement at minute level
            w = tk[(tk.ts_us * 1000 >= ws.weekend_times(fri, "us_stock")["ws"].value)
                   & (tk.ts_us * 1000 < ws.weekend_times(fri, "us_stock")["te"].value)]
            bv = bvc_features(kl_cache[sym], fri, vb, sig)
            Bm, Sm = ft["buy"][sl], ft["sell"][sl]
            act = (Bm + Sm) > 0
            symwk.append({"symbol": sym, "fri": fri, "segment": ws.segment(fri), "vb_usd": vb, "sig_w": sig,
                          "n_trades": int(len(w)), "usd": float(w.usd.sum()), "buy_share": float(w.usd[w.side > 0].sum() / max(w.usd.sum(), 1e-9)),
                          "rpi_share": float(w.usd[w.rpi > 0].sum() / max(w.usd.sum(), 1e-9)),
                          "big_share": float(w.usd[w.usd >= BIG_USD].sum() / max(w.usd.sum(), 1e-9)),
                          "med_trade_usd": float(w.usd.median()) if len(w) else np.nan,
                          "active_min": float(act.mean()), "vpin50_mean": float(np.nanmean(d["vpin50"])) if np.isfinite(d["vpin50"]).any() else np.nan,
                          "bvc_vpin50_mean": float(np.nanmean(bv["bvc_vpin50"][sl])) if np.isfinite(bv["bvc_vpin50"][sl]).any() else np.nan,
                          "corr_vpin_bvc": float(pd.Series(d["vpin50"]).corr(pd.Series(bv["bvc_vpin50"][sl]))),
                          "corr_tfi15_bvc": float(pd.Series(d["tfi15"]).corr(pd.Series(bv["bvc_tfi15"][sl])))})
        if rows_t:
            pd.concat(rows_t, ignore_index=True).to_parquet(OUT / "flow" / f"{fri.isoformat()}.parquet", index=False)
        if rows_b:
            pd.concat(rows_b, ignore_index=True).to_parquet(OUT / "bvc" / f"{fri.isoformat()}.parquet", index=False)
        print(fri, len(rows_t), len(rows_b), flush=True)
    sw = pd.DataFrame(symwk)
    sw.to_parquet(OUT / "flow_symwk.parquet", index=False)
    return {"n_symwk_ticks": int(len(sw))}


def load_flow(fri: date, kind: str = "flow") -> pd.DataFrame | None:
    f = OUT / kind / f"{fri.isoformat()}.parquet"
    return pd.read_parquet(f) if f.is_file() else None


def matrix(df: pd.DataFrame | None, col: str, syms: list[str], T: int) -> np.ndarray:
    """[T, N] array of feature `col` aligned to the book's symbols (NaN where missing)."""
    out = np.full((T, len(syms)), np.nan)
    if df is None or col not in df:
        return out
    pos = {s: j for j, s in enumerate(syms)}
    for s, g in df.groupby("symbol"):
        j = pos.get(s)
        if j is None:
            continue
        tt = g.t.values.astype(int)
        ok = tt < T
        out[tt[ok], j] = g[col].values[ok]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args(argv)
    print(json.dumps(build()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
