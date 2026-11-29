"""OFX windows: per-window buy / sell type compositions, the side-permutation null (H-OFX-2 b1), prices, RV, jumps,
house sigma and v0 regime cells; flow-state clustering (H-OFX-5 / 6).

    uv run python -m ai_trader.research.ofx_windows sigma     # 1 h house sigma + v0 cell per symbol (lake, point in time)
    uv run python -m ai_trader.research.ofx_windows windows   # data/research/ofx/windows_{5m,1h}.parquet
    uv run python -m ai_trader.research.ofx_windows states    # flow states (clr-PCA-GMM on FIT, k_s rule)
"""

from __future__ import annotations

import json
import pickle
import time
import zlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from ai_trader.research.ofx_data import (
    DAY_MS,
    OUT,
    SEED,
    UNIVERSE_L,
    day0_ms,
    plan,
    segment_of,
    split_of,
)

H_MS = {"5m": 300_000, "1h": 3_600_000}
N_PERM = {"5m": 10, "1h": 20}
TV_PSEUDO = 0.005
KS_GRID = tuple(range(5, 11))


def _log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with (OUT / "windows_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run_sigma() -> None:
    from ai_trader.research import regimes
    from ai_trader.research.frame import market_frame

    rows = []
    for s in UNIVERSE_L:
        f = market_frame(s, "1h", datetime(2026, 11, 29, tzinfo=UTC), start=datetime(2025, 3, 1, tzinfo=UTC), funding=False, oi=False)
        lab = regimes.label(f)
        rows.append(lab.select(pl.lit(s).alias("symbol"), (pl.col("known_ts").dt.epoch("ms")).alias("known_ms"),
                               pl.col("sigma_rbc_next").alias("sigma_1h"), "cell"))
        _log(f"sigma {s}: {f.height} bars")
    pl.concat(rows).sort("symbol", "known_ms").write_parquet(OUT / "sigma_1h.parquet")


def tv_distance(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """0.5 * L1 between row-normalised compositions (NaN where a side has no notional)."""
    bt, st = b.sum(1, keepdims=True), s.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 0.5 * np.abs(b / bt - s / st).sum(1)
    d[(bt[:, 0] <= 0) | (st[:, 0] <= 0)] = np.nan
    return d


def side_sums(win: np.ndarray, buy: np.ndarray, W: np.ndarray, nw: int) -> tuple[np.ndarray, np.ndarray]:
    k = W.shape[1]
    b = np.stack([np.bincount(win[buy], W[buy, j], minlength=nw) for j in range(k)], 1)
    s = np.stack([np.bincount(win[~buy], W[~buy, j], minlength=nw) for j in range(k)], 1)
    return b, s


def permuted_tv(win: np.ndarray, buy: np.ndarray, W: np.ndarray, nw: int, n_perm: int, rng) -> np.ndarray:
    """Mean TV distance when the taker sides are shuffled among the prints of each window (win sorted)."""
    out = np.zeros(nw)
    cnt = np.zeros(nw)
    for _ in range(n_perm):
        idx = np.lexsort((rng.random(len(win)), win))
        bp = buy[idx]
        b, s = side_sums(win, bp, W, nw)
        d = tv_distance(b, s)
        ok = np.isfinite(d)
        out[ok] += d[ok]
        cnt[ok] += 1
    with np.errstate(invalid="ignore"):
        return np.where(cnt > 0, out / cnt, np.nan)


def grid_last(ms: np.ndarray, px: np.ndarray, d0: int, step_ms: int) -> np.ndarray:
    """Last trade price at the end of each step bin of the day (forward-filled; first bins back-filled with the first price)."""
    n = DAY_MS // step_ms
    b = ((ms - d0) // step_ms).astype(np.int64)
    out = np.full(n, np.nan)
    out[b] = px     # ms sorted: the last assignment per bin wins
    s = pl.Series(out).fill_null(strategy="forward").fill_nan(None).fill_null(strategy="forward").fill_null(strategy="backward")
    return s.to_numpy()


def window_table(d: str, s: str, k: int, sig: pl.DataFrame, rng) -> dict[str, pl.DataFrame]:
    from ai_trader.research.ofx_types import load_soft

    df = load_soft(d, s, k)
    d0 = day0_ms(d)
    ms, side = df["ms"].to_numpy(), df["side"].to_numpy()
    notional = df["notional"].to_numpy().astype(float)
    px = df["last_price"].to_numpy()
    P = df.select([f"p{t}" for t in range(k)]).to_numpy().astype(float)
    W = P * notional[:, None]
    buy = side > 0
    p10 = grid_last(ms, px, d0, 10_000)
    p60 = grid_last(ms, px, d0, 60_000)
    lp10 = np.log(p10)
    r10 = np.diff(np.r_[np.log(px[0]), lp10])
    lp60 = np.log(p60)
    r60 = np.diff(np.r_[np.log(px[0]), lp60])
    sg = sig.filter(pl.col("symbol") == s)
    out = {}
    for h, hms in H_MS.items():
        nw = DAY_MS // hms
        win = ((ms - d0) // hms).astype(np.int64)
        b, sl = side_sums(win, buy, W, nw)
        d_obs = tv_distance(b, sl)
        d_null = permuted_tv(win, buy, W, nw, N_PERM[h], rng)
        n_buy = np.bincount(win[buy], minlength=nw)
        n_sell = np.bincount(win[~buy], minlength=nw)
        per = hms // 10_000
        rv = np.bincount(np.arange(len(r10)) // per, r10 ** 2, minlength=nw)[:nw]
        per1 = hms // 60_000
        mx1 = np.zeros(nw)
        np.maximum.at(mx1, np.arange(len(r60)) // per1, np.abs(r60))
        close = p10[per - 1::per][:nw]
        r = np.diff(np.r_[np.log(px[0]), np.log(close)])
        t0 = d0 + np.arange(nw) * hms
        # house sigma: last 1 h bar known at or before the window start (strict point in time)
        j = np.searchsorted(sg["known_ms"].to_numpy(), t0, side="right") - 1
        s1h = np.where(j >= 0, sg["sigma_1h"].to_numpy()[np.clip(j, 0, None)], np.nan)
        cell = np.where(j >= 0, sg["cell"].to_numpy()[np.clip(j, 0, None)], None)
        cols: dict[str, Any] = {
            "symbol": [s] * nw, "date": [d] * nw, "split": [split_of(d)] * nw, "segment": [segment_of(d)] * nw,
            "w": np.arange(nw), "t0": t0, "n_buy": n_buy, "n_sell": n_sell,
            "buy_not": b.sum(1), "sell_not": sl.sum(1), "close": close, "r": r, "rv": rv, "maxabs1m": mx1,
            "sigma_1h": s1h, "cell": list(cell), "D": d_obs, "D0": d_null,
        }
        for t in range(k):
            cols[f"b{t}"] = b[:, t]
            cols[f"s{t}"] = sl[:, t]
        out[h] = pl.DataFrame(cols)
    return out


def load_windows(h: str) -> pl.DataFrame:
    return pl.read_parquet(OUT / "windows" / f"{h}_s*.parquet").sort("symbol", "date", "w")


def run_windows(shard: int = 0, nshards: int = 1) -> None:
    from ai_trader.research.ofx_types import load_model

    _, order, _ = load_model()
    k = len(order)
    sig = pl.read_parquet(OUT / "sigma_1h.parquet")
    acc: dict[str, list] = {"5m": [], "1h": []}
    t0 = time.time()
    for i, (d, s) in enumerate(plan()):
        if i % nshards != shard or not (OUT / "prints" / d / f"{s}.parquet").exists():
            continue
        rng = np.random.default_rng(SEED + zlib.crc32(f"{d}{s}".encode()))
        tabs = window_table(d, s, k, sig, rng)
        for h in tabs:
            acc[h].append(tabs[h])
        if i % 50 == 0:
            _log(f"windows {i}/{len(plan())} ({time.time() - t0:.0f}s)")
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    for h, tabs in acc.items():
        pl.concat(tabs).write_parquet(OUT / "windows" / f"{h}_s{shard}.parquet")
    _log("windows: done")


# ----------------------------------------------------------------------------------------------------------------------
# flow states: clr-PCA-GMM of the two-sided composition (2k type x side notional fractions)
# ----------------------------------------------------------------------------------------------------------------------

def two_sided(w: pl.DataFrame, k: int) -> np.ndarray:
    B = w.select([f"b{t}" for t in range(k)]).to_numpy()
    S = w.select([f"s{t}" for t in range(k)]).to_numpy()
    C = np.hstack([B, S])
    tot = C.sum(1, keepdims=True)
    C = np.where(tot > 0, C / np.maximum(tot, 1e-12), 1.0 / (2 * k))
    L = np.log(C + TV_PSEUDO)
    return L - L.mean(1, keepdims=True)


def run_states() -> dict[str, Any]:
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture

    from ai_trader.research.ofx_types import load_model

    _, order, _ = load_model()
    k = len(order)
    res = {}
    for h in H_MS:
        w = load_windows(h)
        fit = w.filter(pl.col("split") == "FIT")
        Xf = two_sided(fit, k)
        pca = PCA(n_components=0.95, svd_solver="full", random_state=SEED).fit(Xf)
        Zf = pca.transform(Xf)
        rng = np.random.default_rng(SEED)
        stats, models = {}, {}
        for ks in KS_GRID:
            g = GaussianMixture(ks, covariance_type="full", reg_covar=1e-3, max_iter=300, n_init=2, random_state=SEED).fit(Zf)
            lab = g.predict(Zf)
            aris = []
            for r in range(4):
                idx = rng.choice(len(Zf), len(Zf) // 2, replace=False)
                gh = GaussianMixture(ks, covariance_type="full", reg_covar=1e-3, max_iter=300, n_init=1, random_state=SEED + 1 + r).fit(Zf[idx])
                aris.append(adjusted_rand_score(lab, gh.predict(Zf)))
            stats[ks] = {"bic": float(g.bic(Zf)), "ari_mean": float(np.mean(aris)), "aris": aris}
            models[ks] = g
            _log(f"states {h} k={ks} bic={stats[ks]['bic']:.0f} ari={stats[ks]['ari_mean']:.3f}")
        ok = [ks for ks in KS_GRID if stats[ks]["ari_mean"] >= 0.80]
        kst = min(ok, key=lambda q: stats[q]["bic"]) if ok else max(KS_GRID, key=lambda q: stats[q]["ari_mean"])
        g = models[kst]
        # order states by FIT buy fraction of notional (sell-heavy first)
        lab = g.predict(Zf)
        bf = (fit["buy_not"] / (fit["buy_not"] + fit["sell_not"])).fill_nan(0.5).to_numpy()
        ordr = np.argsort([np.nanmean(bf[lab == j]) if (lab == j).any() else 0.5 for j in range(kst)])
        with (OUT / f"states_{h}.pkl").open("wb") as f:
            pickle.dump({"pca": pca, "gmm": g, "order": ordr, "k_s": kst}, f)
        res[h] = {"k_s": int(kst), "passed": ok, "stats": stats, "n_pca": int(pca.n_components_), "order": ordr.tolist()}
    (OUT / "states.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def state_proba(w: pl.DataFrame, h: str, k: int) -> np.ndarray:
    with (OUT / f"states_{h}.pkl").open("rb") as f:
        m = pickle.load(f)
    Z = m["pca"].transform(two_sided(w, k))
    return m["gmm"].predict_proba(Z)[:, m["order"]]


# ----------------------------------------------------------------------------------------------------------------------
# who dominates each side: notional-weighted buy-side and sell-side type shares by symbol, regime cell and vol state
# ----------------------------------------------------------------------------------------------------------------------

def side_shares(w: pl.DataFrame, k: int, by: list[str]) -> pl.DataFrame:
    """Per group: buy-side share of type t = sum b_t / sum buy notional (sell alike), and the buy - sell gap with a
    t-stat over days (each symbol-day's gap is one observation)."""
    agg = [pl.col("buy_not").sum().alias("buy"), pl.col("sell_not").sum().alias("sell"), pl.len().alias("n_win")]
    agg += [pl.col(f"b{t}").sum().alias(f"B{t}") for t in range(k)] + [pl.col(f"s{t}").sum().alias(f"S{t}") for t in range(k)]
    g = w.group_by(by).agg(agg)
    g = g.with_columns([(pl.col(f"B{t}") / pl.col("buy")).alias(f"buy_sh{t}") for t in range(k)]
                       + [(pl.col(f"S{t}") / pl.col("sell")).alias(f"sell_sh{t}") for t in range(k)]
                       + [(pl.col("buy") / (pl.col("buy") + pl.col("sell"))).alias("buy_frac")])
    # day-level gaps for t-stats
    dd = w.group_by(by + ["symbol", "date"] if "symbol" not in by else by + ["date"]).agg(agg[:2] + agg[3:])
    dd = dd.with_columns([(pl.col(f"B{t}") / pl.col("buy") - pl.col(f"S{t}") / pl.col("sell")).alias(f"gap{t}") for t in range(k)])
    ts = dd.group_by(by).agg([(pl.col(f"gap{t}").mean() / (pl.col(f"gap{t}").std() / pl.len().sqrt())).alias(f"gap_t{t}") for t in range(k)]
                             + [pl.len().alias("n_days")])
    return g.join(ts, on=by, how="left").sort(by)


def run_sides() -> dict[str, Any]:
    from ai_trader.research.ofx_types import load_model

    _, order, _ = load_model()
    k = len(order)
    res = {}
    for h in H_MS:
        w = load_windows(h).filter((pl.col("buy_not") > 0) & (pl.col("sell_not") > 0))
        sc = 12.0 if h == "5m" else 1.0
        w = w.with_columns((pl.col("rv") / (pl.col("sigma_1h") ** 2 / sc)).alias("rvr"))
        q = w.filter(pl.col("split") == "FIT")["rvr"].quantile(0.33), w.filter(pl.col("split") == "FIT")["rvr"].quantile(0.67)
        w = w.with_columns(pl.when(pl.col("rvr") < q[0]).then(pl.lit("quiet")).when(pl.col("rvr") > q[1]).then(pl.lit("active"))
                           .otherwise(pl.lit("normal")).alias("vol_state"),
                           pl.when(pl.col("r") > 0).then(pl.lit("up")).otherwise(pl.lit("down")).alias("move"))
        out = {}
        for name, by in (("all", ["split"]), ("symbol", ["split", "symbol"]), ("cell", ["split", "cell"]),
                         ("vol_state", ["split", "vol_state"]), ("move", ["split", "move"]), ("vol_move", ["split", "vol_state", "move"])):
            t = side_shares(w, k, by)
            t.write_parquet(OUT / f"sides_{h}_{name}.parquet")
            out[name] = t.to_dicts()
        res[h] = out
    (OUT / "sides.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "windows" and len(sys.argv) > 2:
        run_windows(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit(0)
    {"sigma": run_sigma, "windows": run_windows, "states": run_states, "sides": run_sides}[sys.argv[1]]()
