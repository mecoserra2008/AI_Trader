"""BLEND panel: one row per UTC calendar day, one column per series, values are daily LOG returns on equity.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.blend.panel   -> data/research/blend/panel.parquet

Strategy columns (re-derived with the PAIRMETRICS / PAIRSTRESS engines, logic unchanged):
  * Pair sleeves: PAIRMETRICS K-fold out-of-sample trades at MT cost, fill scenario ii_taker, 100 fill simulations with the
    PAIRMETRICS seeds; the column is the simulation whose final equity is the median (the PAIRMETRICS convention for its
    daily series). Capital: E0 per pair book, L = 1 gross (leg-A notional N_A = E / (1 + |h|), |h| the median hedge ratio),
    notional re-set to the same fraction of equity daily, simple equity return r = bp / 1e4 / (1 + |h|), column = log(1 + r).
    Days inside a sleeve's span with no test bar are 0 (flat); days outside the span are NaN.
  * Printed-only ("_po"): the PAIRSTRESS kill-rule variant "skip entries whose thin-leg signal bar did not trade" (the thin
    leg's 5 m bar has volume 0), same engine, same seeds.
  * Book: the PAIRSTRESS combined book (PAXG ECM + IBIT ECM, ivol30 past-only weights, L = 1), per simulation, median path.
  * spec A: PORT stream `zoo_ensemble` (R units per day, sum over symbols). R is not a capital unit, so r = k * R with k fixed
    so that spec A's llm_in_sample (2021-06-01 .. 2026-06-30) annualised vol is 10 % (k is a constant: Sharpe and correlations
    are unaffected; CAGR / MaxDD are those of a 10 %-vol sleeve).
Buy & hold columns: Bybit daily klines from the lake (BTCUSDT, ETHUSDT, PAXGUSDT; bar of day D closes 00:00 UTC D+1) and
yfinance daily closes (adjusted for dividends where yfinance does it: ETFs and stocks; ^GSPC / ^NDX are price indices).
A yfinance close dated D is assigned to UTC day D; non-trading days carry the price forward (0 log return).
cash_tbill = ^IRX (13-week T-bill, % p.a.) / 365 per calendar day, carried forward.
"""
from __future__ import annotations

import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairstress import core as K
from ai_trader.research.spreads2 import core as C

ROOT = C.ROOT
OUT = ROOT / "data" / "research" / "blend"
RAW = OUT / "raw"
START, END = "2021-01-01", "2026-12-07"  # last complete UTC day of the pair panels
NSIM = 100
PAIRS = {"PAXG_USDC": "ECM", "IBIT_BTC": "ECM", "BTC_CAL": "S", "CONL_COIN": "S", "NVDL_NVDA": "S", "SOXL_SOXX": "S"}
PRINTED = ("PAXG_USDC", "IBIT_BTC")
SPEC_A_VOL = 0.10
LAKE = {"bh_btc": "BTCUSDT", "bh_eth": "ETHUSDT", "bh_paxg": "PAXGUSDT"}
YF = {"bh_gspc": "^GSPC", "bh_ndx": "^NDX", "bh_ief": "IEF", "bh_tlt": "TLT", "bh_gold": "GC=F", "bh_coin": "COIN",
      "bh_nvda": "NVDA", "bh_soxx": "SOXX", "bh_ibit": "IBIT", "irx": "^IRX"}
CRYPTO_BH = ("bh_btc", "bh_eth", "bh_paxg")


# ============================================================================================ strategies
def _median_path(X: np.ndarray) -> int:
    return int(np.argsort(X.sum(1))[X.shape[0] // 2])


def pair_sims(pid: str, m: str) -> dict:
    """K-fold OOS ii_taker simulations (nsim x days, simple equity returns at L = 1) for all trades and, for the PRINTED pairs,
    for the printed-only subset. Seeds are PAIRMETRICS' (kfold splits come first in engine.splits, so si = fold i)."""
    from ai_trader.research.pairmetrics import study as PMS
    from ai_trader.research.pairstress import study as PST

    ctx = G.setup(pid)
    p = ctx.p
    folds = []
    for i, sp in enumerate(C.kfold_splits(ctx.K)):
        tr, te = C.split_masks(p, ctx.hist, ctx.blocks, sp, ctx.emb)
        T = G.split_trades(ctx, "kfold", i, tr, te)[(m, "MT")]
        folds.append((T, te))
    evs = [G.evaluate(ctx, T, te, "MT", "ii_taker", nsim=NSIM, seed=1000 * i + 7) for i, (T, te) in enumerate(folds)]
    cat = PMS._cat(evs)
    hbar = float(np.median(cat["ha"])) if len(cat["ha"]) else 1.0
    dt = p.idx[0].normalize() + pd.to_timedelta(cat["days"], unit="D")
    out = {"dates": dt, "hbar": hbar, "ub": cat["net"] / 1e4 / (1 + hbar), "n_trades": int(sum(len(T) for T, _ in folds))}
    if pid in PRINTED:
        thin = p.ps.a if p.thin == "a" else p.ps.b
        k = PST._raw(thin).reindex(p.idx)
        stale = (k.volume.fillna(0) == 0).to_numpy()
        keep, kept = [], 0
        for T, _ in folds:
            ks = ~stale[T[:, 0].astype(int)]  # signal bar = I; stale_sig = stale[(I + 1) - 1]
            keep.append(ks)
            kept += int(ks.sum())
        ev2 = [G.evaluate(ctx, T[keep[i]], te, "MT", "ii_taker", nsim=NSIM, seed=1000 * i + 7) for i, (T, te) in enumerate(folds)]
        c2 = PMS._cat(ev2)
        out["po"] = c2["net"] / 1e4 / (1 + hbar)
        out["n_trades_po"] = kept
        out["thin"] = thin
        out["thin_stale_share"] = float(stale[p.live].mean())
    return out


def book_path(sims: dict, key: str) -> tuple[pd.Series, pd.DataFrame]:
    """PAIRSTRESS book (ivol30, L = 1) per simulation over the union of days; returns the median path and its weights."""
    idx = sims["PAXG_USDC"]["dates"].union(sims["IBIT_BTC"]["dates"])
    n = min(sims[p][key].shape[0] for p in PRINTED)
    paths, ws = [], []
    for s in range(n):
        R = pd.DataFrame({p: pd.Series(sims[p][key][s], index=sims[p]["dates"]) for p in PRINTED}).reindex(idx)
        br, w = K.combine(R, "ivol30")
        paths.append(br.to_numpy())
        ws.append(w)
    X = np.array(paths)
    j = _median_path(X)
    return pd.Series(X[j], index=idx), ws[j]


# ============================================================================================ buy & hold
def _yf(tk: str, start: str = START) -> pd.Series:
    import yfinance as yf

    f = RAW / f"yf_{tk.replace('^', 'IX_').replace('=', '_')}.parquet"
    if f.is_file():
        return pd.read_parquet(f)["close"]
    last = None
    for attempt in range(4):
        try:
            d = yf.download(tk, start=start, progress=False, auto_adjust=True, threads=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            if len(d):
                s = d["Close"].dropna()
                s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
                pd.DataFrame({"close": s}).to_parquet(f)
                return s
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"yfinance {tk} failed: {last!r}")


def _lake_close(sym: str) -> pd.Series:
    from ai_trader.storage.lake import Lake

    d = Lake().bars(sym, "1d", datetime(2026, 12, 9, tzinfo=UTC)).to_pandas()
    s = d.set_index("event_ts")["close"].astype(float)
    s.index = pd.DatetimeIndex(s.index).tz_convert(None).normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def bh_returns(grid: pd.DatetimeIndex) -> pd.DataFrame:
    cols = {}
    for c, sym in LAKE.items():
        px = _lake_close(sym)
        r = np.log(px).diff().dropna()
        span = pd.date_range(r.index.min(), r.index.max(), freq="D")
        cols[c] = r.reindex(span).fillna(0.0).reindex(grid)
    for c, tk in YF.items():
        px = _yf(tk)
        if c == "irx":
            y = px.reindex(grid).ffill()
            cols["cash_tbill"] = np.log1p(y / 100 / 365)
            continue
        lp = np.log(px)
        r = lp.diff().dropna()
        full = r.reindex(grid).fillna(0.0)  # non-trading days: carried forward, 0 return
        cols[c] = full.where(grid > px.index.min())
    return pd.DataFrame(cols, index=grid)


# ============================================================================================ spec A
def spec_a(grid: pd.DatetimeIndex) -> tuple[pd.Series, float]:
    from ai_trader.research import port_study as PS

    w = PS.load_streams()[0].to_pandas().set_index("date")
    R = w[PS.SPEC_A].dropna()
    R.index = pd.DatetimeIndex(R.index)
    ins = R[R.index < "2026-07-01"]
    k = SPEC_A_VOL / (ins.std(ddof=1) * np.sqrt(365))
    return np.log1p(k * R).reindex(grid), float(k)


# ============================================================================================ build
def build() -> tuple[pd.DataFrame, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    grid = pd.date_range(START, END, freq="D")
    meta: dict = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "grid": [START, END], "pairs": {}}
    sims = {}
    t0 = time.time()
    for pid, m in PAIRS.items():
        sims[pid] = pair_sims(pid, m)
        print(pid, m, "trades", sims[pid]["n_trades"], "days", len(sims[pid]["dates"]), round(time.time() - t0), flush=True)
    cols = {}

    def put(name: str, dates: pd.DatetimeIndex, r: np.ndarray) -> None:
        s = pd.Series(np.log1p(r), index=pd.DatetimeIndex(dates).tz_convert(None) if dates.tz is not None else dates)
        full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D")).fillna(0.0)
        cols[name] = full.reindex(grid)

    for pid, m in PAIRS.items():
        S = sims[pid]
        j = _median_path(S["ub"])
        tag = f"s_{pid.lower()}_{m.lower()}"
        put(tag, S["dates"], S["ub"][j])
        meta["pairs"][tag] = {"pid": pid, "method": m, "hbar": S["hbar"], "n_trades": S["n_trades"], "days": len(S["dates"]),
                              "sim_index": j, "sharpe_rf0_simple": float(K.ann_sharpe(S["ub"][j]))}
        if "po" in S:
            jp = _median_path(S["po"])
            put(tag + "_po", S["dates"], S["po"][jp])
            meta["pairs"][tag + "_po"] = {"pid": pid, "method": m, "variant": "printed-only (signal bar of the thin leg traded)",
                                          "n_trades": S["n_trades_po"], "thin": S["thin"], "thin_stale_share": S["thin_stale_share"],
                                          "sharpe_rf0_simple": float(K.ann_sharpe(S["po"][jp])),
                                          "sharpe_sims_median": float(np.median([K.ann_sharpe(x) for x in S["po"]]))}
            meta["pairs"][tag]["sharpe_sims_median"] = float(np.median([K.ann_sharpe(x) for x in S["ub"]]))
    for key, name in (("ub", "s_book"), ("po", "s_book_po")):
        b, w = book_path(sims, key)
        put(name, b.index, b.to_numpy())
        meta["pairs"][name] = {"weights_mean": {k: float(v) for k, v in w.mean().items()}, "sharpe_rf0_simple": float(K.ann_sharpe(b.to_numpy()))}
    sa, k = spec_a(grid)
    cols["spec_a"] = sa
    meta["spec_a_k_per_R"] = k
    bh = bh_returns(grid)
    panel = pd.concat([pd.DataFrame(cols, index=grid), bh], axis=1)
    panel.index.name = "date"
    panel.to_parquet(OUT / "panel.parquet")
    meta["columns"] = {c: {"first": str(panel[c].first_valid_index().date()), "last": str(panel[c].last_valid_index().date()),
                           "n": int(panel[c].notna().sum())} for c in panel}
    meta["secs"] = round(time.time() - t0, 1)
    import json

    (OUT / "panel_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return panel, meta


if __name__ == "__main__":
    import json

    _, mt = build()
    print(json.dumps(mt, indent=1, default=str)[:4000])
