"""SHMM H-SHMM-5: do asks just below a qualified resistance have better 300 s markouts than asks at the same sigma-depth
away from levels? Data = the WMQ replay probe fills (one minimum lot per side at x sigma_1h, re-pegged; real ob200 books
and tapes, 12 names x 76 weekend days); resistance from ALTWK 15m klines strictly before each fill. Operational reading:
the dated SHMM clarification block in research/hypotheses.yaml.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_pivot fills   -> data/research/shmm/pivot_fills.parquet
    ... eval                                                                      -> data/research/shmm/eval/h5.json
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import shmm_data as D

WMQ = D.ROOT / "data" / "research" / "wmq" / "days"
XS = {4: 0.5, 5: 0.75, 6: 1.0, 7: 1.5, 8: 2.0}
SW = 4                 # swing high = highest high of +-4 15m bars
LOOK = 3 * 96          # last 3 days
SEGS = ("llm_in_sample", "clean_holdout")


def round_step(p: float) -> float:
    return 10.0 ** (math.floor(math.log10(p)) - 1)


def near_round(level: float, tol_frac: float) -> bool:
    st = round_step(level)
    r = round(level / st) * st
    return abs(math.log(level / r)) <= tol_frac if r > 0 else False


def levels_at(t_ms: int, ts: np.ndarray, h: np.ndarray, c: np.ndarray, sig: float, m_day: float) -> list[float]:
    """Qualified resistances known at t_ms, drift-projected to t_ms: swing high (+-SW bars, confirmed by t) in the last 3 days
    with >= 2 later touch episodes (high within 0.25 sigma below it or above), never closed above it by > 0.25 sigma, and
    within 0.25 sigma of a round price ((a) AND (c); ob200 depth peaks (b) are not in the replay outputs)."""
    close = ts + D.M15
    k_end = int(np.searchsorted(close, t_ms, side="right"))       # bars [0, k_end) are closed by t
    k0 = max(SW, k_end - LOOK)
    out = []
    for k in range(k0, k_end - SW):
        hk = h[k]
        if hk < h[k - SW:k + SW + 1].max():
            continue
        lo = hk * math.exp(-0.25 * sig)
        hi = hk * math.exp(0.25 * sig)
        after_h = h[k + SW + 1:k_end]
        after_c = c[k + SW + 1:k_end]
        if (after_c > hi).any():
            continue
        tch = after_h >= lo
        n_ep = int(tch[0]) + int(((tch[1:]) & (~tch[:-1])).sum()) if len(tch) else 0
        if n_ep < 2:
            continue
        lev = hk * math.exp(m_day * (t_ms - close[k]) / D.DAY)
        if near_round(lev, 0.25 * sig):
            out.append(lev)
    return out


def fills() -> pl.DataFrame:
    codes, tsyms, _ = D.tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    mu = pl.read_parquet(D.OUT / "mu_hat.parquet").filter(pl.col("mu").is_not_nan()).select("symbol", "t", "mu")
    rows = []
    for sd in sorted(WMQ.iterdir()):
        s = sd.name
        if s not in tix:
            continue
        d15 = D.load_k15(s)
        g = D.grid15(d15)
        ts, h, c = g["ts"], g["h"], g["c"]
        mus = mu.filter(pl.col("symbol") == s).sort("t")
        mt, mv = mus["t"].to_numpy(), mus["mu"].to_numpy()
        for dd in sorted(sd.iterdir()):
            fp = dd / "fills.parquet"
            if not fp.exists():
                continue
            day = (int(datetime.fromisoformat(dd.name).replace(tzinfo=UTC).timestamp() * 1000) - D.DAY0_MS) // D.DAY
            tier = int(codes[tix[s], day])
            f = (pl.read_parquet(fp, columns=["variant", "queue", "latency", "ts", "s", "price", "mid_300s", "probe_j", "place_sigma"])
                 .filter((pl.col("variant") == "PROBE") & (pl.col("s") == -1) & pl.col("probe_j").is_in(list(XS)) & (pl.col("latency") == 150)
                         & pl.col("mid_300s").is_not_nan() & (pl.col("mid_300s") > 0)))
            if f.height == 0:
                continue
            j = np.searchsorted(mt, f["ts"].to_numpy(), side="right") - 1
            m_day = np.where(j >= 0, mv[np.maximum(j, 0)] / 30.0, 0.0)
            cache: dict = {}
            for r, md in zip(f.iter_rows(named=True), m_day):
                sig = float(r["place_sigma"])
                key = (r["ts"] // D.M15, round(sig, 6))
                if key not in cache:
                    cache[key] = levels_at(int(r["ts"]), ts, h, c, sig, float(md))
                levs = cache[key]
                p = float(r["price"])
                d = [math.log(p / L) for L in levs]
                near = any(-0.5 * sig <= x <= 0.0 for x in d)
                away = all(abs(x) > sig for x in d)
                rows.append({"symbol": s, "date": dd.name, "day": int(day), "tier": tier, "queue": r["queue"], "j": int(r["probe_j"]),
                             "x": XS[int(r["probe_j"])], "e300": (p - r["mid_300s"]) / p * 1e4 - 2.0, "near": near, "away": away,
                             "n_lev": len(levs)})
        print("pivot", s, len(rows), flush=True)
    out = pl.DataFrame(rows).with_columns(seg=pl.when(pl.col("day") >= D.CUT_DAY).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample")))
    out.write_parquet(D.OUT / "pivot_fills.parquet")
    return out


def _paired(f: pl.DataFrame) -> dict:
    """Per symbol-day and depth: mean e300(near) - mean e300(away); averaged over depths (weights = near counts) and then per day."""
    g = f.group_by("symbol", "date", "j").agg(
        en=pl.col("e300").filter(pl.col("near")).mean(), nn=pl.col("near").sum(),
        ea=pl.col("e300").filter(pl.col("away")).mean(), na=pl.col("away").sum())
    g = g.filter((pl.col("nn") > 0) & (pl.col("na") > 0)).with_columns(d=pl.col("en") - pl.col("ea"))
    sdd = g.group_by("symbol", "date").agg(d=(pl.col("d") * pl.col("nn")).sum() / pl.col("nn").sum(), nn=pl.col("nn").sum())
    day = sdd.group_by("date").agg(d=pl.col("d").mean(), n_sym=pl.len()).sort("date")
    x = day["d"].to_numpy()
    out = {"symbol_days": sdd.height, "days": day.height, "near_fills": int(f["near"].sum()), "away_fills": int(f["away"].sum()),
           "fills": f.height, "median_day_diff_bp": float(np.median(x)) if len(x) else np.nan, "mean_day_diff_bp": float(np.mean(x)) if len(x) else np.nan,
           "pooled_near_e300": float(f.filter(pl.col("near"))["e300"].mean()) if f["near"].sum() else np.nan,
           "pooled_away_e300": float(f.filter(pl.col("away"))["e300"].mean()) if f["away"].sum() else np.nan}
    if len(x) >= 3 and np.any(x != 0):
        w = stats.wilcoxon(x, alternative="greater")
        wl = stats.wilcoxon(x, alternative="less")
        out |= {"wilcoxon_p_gt": float(w.pvalue), "wilcoxon_p_lt": float(wl.pvalue)}
    else:
        out |= {"wilcoxon_p_gt": np.nan, "wilcoxon_p_lt": np.nan}
    return out


def eval_() -> dict:
    F = pl.read_parquet(D.OUT / "pivot_fills.parquet").filter(pl.col("tier").is_in([4, 5, 6]))
    res = {}
    for q in ("pessimistic", "prorata"):
        for seg in SEGS:
            f = F.filter((pl.col("queue") == q) & (pl.col("seg") == seg))
            res[f"{q}_{seg}"] = _paired(f)
            res[f"{q}_{seg}_x075plus"] = _paired(f.filter(pl.col("x") >= 0.75))
    a, b = res["pessimistic_llm_in_sample"], res["pessimistic_clean_holdout"]
    sup_is = a["wilcoxon_p_gt"] < 0.05
    con_is = a["wilcoxon_p_lt"] < 0.05
    is_v = "supports" if sup_is else "contradicts" if con_is else "inconclusive"
    ho_v = "supports" if sup_is and b["wilcoxon_p_gt"] < 0.05 else "contradicts" if b["wilcoxon_p_lt"] < 0.05 else "inconclusive"
    res["registered_holdout_median_gt0"] = bool(b["median_day_diff_bp"] > 0) if np.isfinite(b["median_day_diff_bp"]) else None
    res["coverage"] = {seg: {"symbol_days_tier45": int(F.filter(pl.col("seg") == seg).select("symbol", "date").unique().height),
                             "share_fills_with_any_level": float((F.filter(pl.col("seg") == seg)["n_lev"] > 0).mean())} for seg in SEGS}
    res["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    (D.OUT / "eval").mkdir(parents=True, exist_ok=True)
    (D.OUT / "eval" / "h5.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fills", "eval"])
    a = ap.parse_args()
    if a.cmd == "fills":
        print(fills().shape)
    else:
        print(json.dumps(eval_(), default=float, indent=1))


if __name__ == "__main__":
    main()
