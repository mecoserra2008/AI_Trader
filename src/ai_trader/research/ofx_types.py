"""OFX trader types: GMM on print features (k rule frozen in H-OFX-1), soft labels per print, stability tests.

    uv run python -m ai_trader.research.ofx_types sample      # FIT / HOLD samples (800 prints per symbol-day)
    uv run python -m ai_trader.research.ofx_types select      # k grid 4..12: BIC + half-sample ARI, chosen model
    uv run python -m ai_trader.research.ofx_types assign      # soft labels for every print -> data/research/ofx/prints/
    uv run python -m ai_trader.research.ofx_types stability   # H-OFX-1 tests (HOLD refit, core/rest refits, medians)
"""

from __future__ import annotations

import json
import os
import pickle
import time
import zlib
from typing import Any

import numpy as np
import polars as pl

from ai_trader.research.ofx_data import (
    CORE,
    GMM_FEATURES,
    OUT,
    SEED,
    UNIVERSE_L,
    book_refill_flag,
    liquidation_flag,
    load_liquidations,
    load_prints,
    plan,
    split_of,
)

TYP = OUT / "types"
N_PER_SYMDAY = 800
K_GRID = tuple(range(4, 13))
ARI_MIN = 0.80
N_HALF = 4
PROB_SCALE = 250.0


def _log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    TYP.mkdir(parents=True, exist_ok=True)
    with (TYP / "log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def build_sample(split: str, n: int = N_PER_SYMDAY) -> pl.DataFrame:
    rows = []
    for d, s in plan():
        if split_of(d) != split:
            continue
        try:
            p = load_prints(d, s)
        except FileNotFoundError:
            continue
        rng = np.random.default_rng(SEED + zlib.crc32(f'{d}{s}'.encode()) % 100_000)
        idx = np.sort(rng.choice(p.height, size=min(n, p.height), replace=False))
        rows.append(p[idx].select("ms", "side", "notional", *GMM_FEATURES).with_columns(pl.lit(s).alias("symbol"), pl.lit(d).alias("date")))
    return pl.concat(rows)


def scalers_from(sample: pl.DataFrame) -> dict[str, dict[str, list[float]]]:
    out = {}
    for s in sample["symbol"].unique().sort().to_list():
        x = sample.filter(pl.col("symbol") == s).select(GMM_FEATURES).to_numpy().astype(float)
        med = np.median(x, axis=0)
        q75, q25 = np.percentile(x, [75, 25], axis=0)
        sc = np.maximum((q75 - q25) / 1.349, 0.05)
        out[s] = {"med": med.tolist(), "sc": sc.tolist()}
    return out


def standardise(df: pl.DataFrame, scalers: dict, sym: str | None = None) -> np.ndarray:
    x = df.select(GMM_FEATURES).to_numpy().astype(np.float64)
    if sym is not None:
        m, s = np.array(scalers[sym]["med"]), np.array(scalers[sym]["sc"])
        return np.clip((x - m) / s, -6, 6)
    syms = df["symbol"].to_numpy()
    out = np.empty_like(x)
    for s in np.unique(syms):
        i = syms == s
        out[i] = np.clip((x[i] - np.array(scalers[s]["med"])) / np.array(scalers[s]["sc"]), -6, 6)
    return out


def fit_gmm(x: np.ndarray, k: int, seed: int):
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(k, covariance_type="full", reg_covar=1e-3, max_iter=200, tol=1e-3, n_init=1, random_state=seed).fit(x)


def run_sample(splits: tuple[str, ...] = ("FIT", "HOLD")) -> None:
    TYP.mkdir(parents=True, exist_ok=True)
    for split in splits:
        t0 = time.time()
        s = build_sample(split)
        s.write_parquet(TYP / f"sample_{split}.parquet")
        _log(f"sample {split}: {s.height:,} prints, {s.select(pl.struct('date', 'symbol').n_unique()).item()} symbol-days, {time.time() - t0:.0f}s")


def run_select() -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score

    fit = pl.read_parquet(TYP / "sample_FIT.parquet")
    sc = scalers_from(fit)
    (TYP / "scalers.json").write_text(json.dumps(sc), encoding="utf-8")
    x = standardise(fit, sc)
    rng = np.random.default_rng(SEED)
    stats, models = {}, {}
    for k in K_GRID:
        t0 = time.time()
        g = fit_gmm(x, k, SEED)
        lab = g.predict(x)
        aris = []
        for h in range(N_HALF):
            idx = rng.choice(len(x), size=len(x) // 2, replace=False)
            gh = fit_gmm(x[idx], k, SEED + 1 + h)
            aris.append(adjusted_rand_score(lab, gh.predict(x)))
        stats[k] = {"bic": float(g.bic(x)), "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris)),
                    "aris": [float(a) for a in aris], "converged": bool(g.converged_), "secs": time.time() - t0}
        models[k] = g
        _log(f"k={k} bic={stats[k]['bic']:.0f} ari={stats[k]['ari_mean']:.3f} ({time.time() - t0:.0f}s)")
    ok = [k for k in K_GRID if stats[k]["ari_mean"] >= ARI_MIN]
    k_star = min(ok, key=lambda k: stats[k]["bic"]) if ok else max(K_GRID, key=lambda k: stats[k]["ari_mean"])
    g = models[k_star]
    lab = g.predict(x)
    med_rel = [float(np.median(fit["rel_not"].to_numpy()[lab == j])) if (lab == j).any() else 0.0 for j in range(k_star)]
    order = np.argsort(med_rel)   # type t = component order[t]
    with (TYP / "gmm.pkl").open("wb") as f:
        pickle.dump({"gmm": g, "order": order, "k": k_star, "features": GMM_FEATURES}, f)
    res = {"k": int(k_star), "rule": "ARI>=0.80 then min BIC; else max ARI", "passed": ok, "stats": stats, "order": order.tolist(),
           "n_sample": len(x)}
    (TYP / "select.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    _log(f"chosen k={k_star} (passing {ok})")
    return res


def load_model() -> tuple[Any, np.ndarray, dict]:
    with (TYP / "gmm.pkl").open("rb") as f:
        m = pickle.load(f)
    sc = json.loads((TYP / "scalers.json").read_text(encoding="utf-8"))
    return m["gmm"], np.asarray(m["order"]), sc


def proba_typed(g, order: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Posterior columns re-ordered so that column t is type t."""
    out = np.empty((len(x), len(order)), dtype=np.float32)
    for i in range(0, len(x), 100_000):
        out[i:i + 100_000] = g.predict_proba(x[i:i + 100_000])[:, order]
    return out


def markout_trade(ms: np.ndarray, side: np.ndarray, vwap: np.ndarray, last_px: np.ndarray, h_ms: int) -> np.ndarray:
    """Descriptor: side * ln(last-trade price at the last print <= t + h / vwap) in bp (trade prices: includes bounce)."""
    k = np.searchsorted(ms, ms + h_ms, side="right") - 1
    return side * np.log(last_px[k] / vwap) * 1e4


def run_assign(shard: int = 0, nshards: int = 1) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    g, order, sc = load_model()
    k = len(order)
    liq = load_liquidations()
    dest = OUT / "prints"
    for i, (d, s) in enumerate(plan()):
        if i % nshards != shard:
            continue
        p_out = dest / d / f"{s}.parquet"
        if p_out.exists():
            continue
        try:
            p = load_prints(d, s)
        except FileNotFoundError:
            _log(f"assign: missing {d} {s}")
            continue
        if s not in sc:
            _log(f"assign: no scaler for {s}")
            continue
        x = standardise(p, sc, s).astype(np.float32)
        pr = proba_typed(g, order, x)
        del x
        ms, side = p["ms"].to_numpy(), p["side"].to_numpy()
        notional = p["notional"].to_numpy()
        lp = p["last_price"].to_numpy()
        vwap = notional / np.maximum(p["size"].to_numpy(), 1e-12)
        cols = {
            "ms": ms, "side": side, "notional": notional.astype(np.float32), "last_price": lp,
            "type": pr.argmax(1).astype(np.int8),
            "ticks_int": p["ticks_int"].to_numpy(), "n_fills": p["n_fills"].to_numpy(), "impact_bp": p["impact_bp"].to_numpy(),
            "react_ms": p["react_ms"].to_numpy(), "dt_same_ms": p["dt_same_ms"].to_numpy(), "sigdig": p["sigdig_int"].to_numpy(),
            "rel_not": p["rel_not"].to_numpy(),
            "liq": liquidation_flag(s, d, ms, side, liq) if d >= "2026-11-08" else np.zeros(len(ms), bool),
            "mk60": markout_trade(ms, side, vwap, lp, 60_000).astype(np.float32),
        }
        rf = book_refill_flag(d, s, ms, side)
        cols["refill"] = rf if rf is not None else np.zeros(len(ms), bool)
        cols["has_book"] = np.full(len(ms), rf is not None)
        for t in range(k):
            cols[f"p{t}"] = np.round(pr[:, t] * PROB_SCALE).astype(np.uint8)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(cols).write_parquet(p_out, compression="zstd")
    _log("assign: done")


def load_soft(d: str, s: str, k: int) -> pl.DataFrame:
    """Per-print soft labels (probabilities rescaled to sum to 1)."""
    df = pl.read_parquet(OUT / "prints" / d / f"{s}.parquet")
    P = df.select([f"p{t}" for t in range(k)]).to_numpy().astype(np.float32)
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-6)
    return df.with_columns([pl.Series(f"p{t}", P[:, t]) for t in range(k)])


# ----------------------------------------------------------------------------------------------------------------------
# H-OFX-1 stability
# ----------------------------------------------------------------------------------------------------------------------

def hungarian(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Permutation m with m[j] = the component of labelling b best matched to component j of a (max agreement)."""
    from scipy.optimize import linear_sum_assignment

    c = np.zeros((k, k))
    np.add.at(c, (a, b), 1)
    r, col = linear_sum_assignment(-c)
    m = np.zeros(k, dtype=int)
    m[r] = col
    return m


def run_stability() -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score

    g, order, sc = load_model()
    k = len(order)
    inv = np.argsort(order)   # component -> type
    fit = pl.read_parquet(TYP / "sample_FIT.parquet")
    hold = pl.read_parquet(TYP / "sample_HOLD.parquet")
    hold = hold.filter(pl.col("symbol").is_in(list(sc)))
    xf, xh = standardise(fit, sc), standardise(hold, sc)
    lf, lh = inv[g.predict(xf)], inv[g.predict(xh)]
    res: dict[str, Any] = {"k": k}
    # (i) HOLD refit
    gh = fit_gmm(xh, k, SEED + 101)
    lh2 = gh.predict(xh)
    res["ari_hold_refit"] = float(adjusted_rand_score(lh, lh2))
    m = hungarian(lh, lh2, k)
    res["hold_match_agreement"] = float(np.mean(m[lh] == lh2))
    # (ii) core-only / rest-only FIT refits
    for grp, syms in (("core", CORE), ("rest", tuple(s for s in UNIVERSE_L if s not in CORE))):
        i = fit["symbol"].is_in(list(syms)).to_numpy()
        gg = fit_gmm(xf[i], k, SEED + 202)
        res[f"ari_{grp}_refit"] = float(adjusted_rand_score(lf[i], gg.predict(xf[i])))
    # (iii) per type x feature median shift (standardised = robust SD units)
    shift = np.full((k, len(GMM_FEATURES)), np.nan)
    for t in range(k):
        a, b = xf[lf == t], xh[lh == t]
        if len(a) > 50 and len(b) > 50:
            shift[t] = np.abs(np.median(b, 0) - np.median(a, 0))
    res["median_shift"] = shift.tolist()
    res["share_cells_lt_0_5"] = float(np.nanmean(shift < 0.5))
    # (iv) shares
    nf, nh = fit["notional"].to_numpy(), hold["notional"].to_numpy()
    res["count_share_fit"] = np.bincount(lf, minlength=k).astype(float).__truediv__(len(lf)).tolist()
    res["count_share_hold"] = np.bincount(lh, minlength=k).astype(float).__truediv__(len(lh)).tolist()
    res["notional_share_fit"] = (np.bincount(lf, nf, minlength=k) / nf.sum()).tolist()
    res["notional_share_hold"] = (np.bincount(lh, nh, minlength=k) / nh.sum()).tolist()
    # FIT-segment value: the k-rule half-sample ARI
    sel = json.loads((TYP / "select.json").read_text(encoding="utf-8"))
    res["ari_fit_half"] = sel["stats"][str(k)]["ari_mean"]
    # per-symbol ARI of symbol-specific refits (descriptive, core names)
    per_sym = {}
    for s in CORE:
        i = fit["symbol"].to_numpy() == s
        if i.sum() > 2000:
            gs = fit_gmm(xf[i], k, SEED + 303)
            per_sym[s] = float(adjusted_rand_score(lf[i], gs.predict(xf[i])))
    res["ari_symbol_refit"] = per_sym
    ok = (res["ari_hold_refit"] >= 0.6 and res["ari_core_refit"] >= 0.6 and res["ari_rest_refit"] >= 0.6
          and res["share_cells_lt_0_5"] >= 0.8)
    res["verdict"] = "supports" if ok else ("contradicts" if res["ari_hold_refit"] < 0.3 else "inconclusive")
    (TYP / "stability.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    _log(f"stability: {json.dumps({x: res[x] for x in res if x.startswith('ari') or x in ('share_cells_lt_0_5', 'verdict')})}")
    return res


def run_describe() -> dict[str, Any]:
    """Per-type description on all prints (medians in natural units, shares by symbol, markouts, liquidation / refill)."""
    _, order, _ = load_model()
    k = len(order)
    acc: dict[str, list] = {}
    rows = []
    for d, s in plan():
        p = OUT / "prints" / d / f"{s}.parquet"
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        # informedness analogue of PART's mid-to-mid: last trade price strictly before the print -> last trade at t + 60 s
        ms_, lp_, sd_ = df["ms"].to_numpy(), df["last_price"].to_numpy(), df["side"].to_numpy().astype(float)
        j0 = np.searchsorted(ms_, ms_, side="left") - 1
        j1 = np.searchsorted(ms_, ms_ + 60_000, side="right") - 1
        pre = np.where(j0 >= 0, lp_[np.clip(j0, 0, None)], np.nan)
        df = df.with_columns(pl.Series("mm60", (sd_ * np.log(lp_[j1] / pre) * 1e4).astype(np.float32)))
        # PART5: 1 s book mid-to-mid (mid at the last state <= t, mid at the first state >= t + 60 s), PART's measure
        from ai_trader.research.ofx_data import book_path

        bp = book_path(d, s)
        if bp is not None:
            bk = pl.read_parquet(bp, columns=["ts", "mid"])
            bts, bmid = bk["ts"].to_numpy(), bk["mid"].to_numpy()
            k0 = np.clip(np.searchsorted(bts, ms_, side="right") - 1, 0, len(bts) - 1)
            k1 = np.searchsorted(bts, ms_ + 60_000, side="left")
            m1 = np.where(k1 < len(bts), bmid[np.clip(k1, 0, len(bts) - 1)], np.nan)
            mid60 = sd_ * np.log(m1 / bmid[k0]) * 1e4
        else:
            mid60 = np.full(len(ms_), np.nan)
        df = df.with_columns(pl.Series("mid60", mid60.astype(np.float32)))
        rng = np.random.default_rng(SEED + zlib.crc32(f'{d}{s}'.encode()) % 1000)
        n = df.height
        smp = df[np.sort(rng.choice(n, size=min(3000, n), replace=False))].with_columns(pl.lit(s).alias("symbol"), pl.lit(d).alias("date"))
        acc.setdefault("smp", []).append(smp)
        g = df.group_by("type").agg(pl.len().alias("n"), pl.col("notional").sum().alias("not"),
                                    pl.col("liq").sum().alias("n_liq"), pl.col("refill").sum().alias("n_refill"),
                                    pl.col("has_book").sum().alias("n_book"),
                                    (pl.col("mk60").fill_nan(None) * pl.col("notional")).sum().alias("mk_w"),
                                    pl.col("mk60").fill_nan(None).sum().alias("mk_sum"), pl.col("mk60").fill_nan(None).count().alias("mk_n"),
                                    pl.col("mm60").fill_nan(None).sum().alias("mm_sum"), pl.col("mm60").fill_nan(None).count().alias("mm_n"),
                                    pl.col("mid60").fill_nan(None).sum().alias("md_sum"), pl.col("mid60").fill_nan(None).count().alias("md_n"))
        rows.append(g.with_columns(pl.lit(s).alias("symbol"), pl.lit(d).alias("date"), pl.lit(split_of(d)).alias("split"),
                                   pl.lit(n).alias("n_day"), pl.lit(float(df["mk60"].fill_nan(None).mean() or 0.0)).alias("mk_day"),
                                   pl.lit(float(df["mm60"].fill_nan(None).mean() or 0.0)).alias("mm_day"),
                                   pl.lit(float(df["mid60"].fill_nan(None).mean() or 0.0)).alias("md_day")))
    agg = pl.concat(rows)
    agg.write_parquet(TYP / "type_counts.parquet")
    smp = pl.concat(acc["smp"])
    desc = []
    for t in range(k):
        x = smp.filter(pl.col("type") == t)
        a = agg.filter(pl.col("type") == t)
        desc.append({
            "type": t,
            "count_share_fit": float(a.filter(pl.col("split") == "FIT")["n"].sum() / agg.filter(pl.col("split") == "FIT")["n"].sum()),
            "count_share_hold": float(a.filter(pl.col("split") == "HOLD")["n"].sum() / agg.filter(pl.col("split") == "HOLD")["n"].sum()),
            "notional_share_fit": float(a.filter(pl.col("split") == "FIT")["not"].sum() / agg.filter(pl.col("split") == "FIT")["not"].sum()),
            "notional_share_hold": float(a.filter(pl.col("split") == "HOLD")["not"].sum() / agg.filter(pl.col("split") == "HOLD")["not"].sum()),
            "median_notional_usd": float(x["notional"].median()), "median_rel_not": float(x["rel_not"].median()),
            "median_fills": float(x["n_fills"].median()), "share_multi_level": float((x["ticks_int"] > 0).mean()),
            "median_impact_bp": float(x["impact_bp"].median()), "median_react_ms": float(x["react_ms"].median()),
            "share_react_le_5ms": float((x["react_ms"] <= 5).mean()),
            "median_dt_same_ms": float(x["dt_same_ms"].median()), "share_round_lot": float((x["sigdig"] <= 1).mean()),
            "liq_rate_per_1e4": float(a["n_liq"].sum() / max(a.filter(pl.col("date") >= "2026-11-08")["n"].sum(), 1) * 1e4),
            "refill_rate": float(a["n_refill"].sum() / max(a["n_book"].sum(), 1)),
        })
    # liquidation over-representation and markout per type
    base_liq = agg.filter(pl.col("date") >= "2026-11-08")
    tot_liq, tot_n = base_liq["n_liq"].sum(), base_liq["n"].sum()
    for t in range(k):
        b = base_liq.filter(pl.col("type") == t)
        desc[t]["liq_ratio"] = float((b["n_liq"].sum() / max(tot_liq, 1)) / max(b["n"].sum() / max(tot_n, 1), 1e-12))
        for split in ("FIT", "HOLD"):
            a = agg.filter((pl.col("type") == t) & (pl.col("split") == split) & (pl.col("mk_n") > 30))
            # relative markout: type mean minus the symbol-day all-print mean; t over symbol-days
            rel = (a["mk_sum"] / a["mk_n"] - a["mk_day"]).to_numpy()
            rel = rel[np.isfinite(rel)]
            desc[t][f"rel_mk60_{split}"] = float(rel.mean()) if len(rel) else float("nan")
            desc[t][f"rel_mk60_t_{split}"] = float(rel.mean() / (rel.std(ddof=1) / np.sqrt(len(rel)))) if len(rel) > 2 else float("nan")
            rel = (a["mm_sum"] / a["mm_n"] - a["mm_day"]).to_numpy()
            rel = rel[np.isfinite(rel)]
            desc[t][f"rel_mm60_{split}"] = float(rel.mean()) if len(rel) else float("nan")
            desc[t][f"rel_mm60_t_{split}"] = float(rel.mean() / (rel.std(ddof=1) / np.sqrt(len(rel)))) if len(rel) > 2 else float("nan")
            a2 = a.filter(pl.col("md_n") > 30)
            rel = (a2["md_sum"] / a2["md_n"] - a2["md_day"]).to_numpy()
            rel = rel[np.isfinite(rel)]
            desc[t][f"rel_mid60_{split}"] = float(rel.mean()) if len(rel) else float("nan")
            desc[t][f"rel_mid60_t_{split}"] = float(rel.mean() / (rel.std(ddof=1) / np.sqrt(len(rel)))) if len(rel) > 2 else float("nan")
            desc[t][f"n_symdays_mid60_{split}"] = len(rel)
    # by symbol group: count and notional shares
    by_sym = (agg.group_by("symbol", "type").agg(pl.col("n").sum(), pl.col("not").sum())
              .with_columns((pl.col("n") / pl.col("n").sum().over("symbol")).alias("count_share"),
                            (pl.col("not") / pl.col("not").sum().over("symbol")).alias("notional_share")).sort("symbol", "type"))
    by_sym.write_parquet(TYP / "type_by_symbol.parquet")
    (TYP / "describe.json").write_text(json.dumps(desc, indent=1), encoding="utf-8")
    smp.write_parquet(TYP / "describe_sample.parquet")
    return {"types": desc}


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1]
    if cmd == "assign" and len(sys.argv) > 2:
        run_assign(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit(0)
    if cmd == "sample" and len(sys.argv) > 2:
        run_sample((sys.argv[2],))
        sys.exit(0)
    {"sample": run_sample, "select": run_select, "assign": run_assign, "stability": run_stability, "describe": run_describe}[cmd]()
