"""TRX stage 1: H-TRX-1 (strategy momentum), H-TRX-2 (logit classifier), H-TRX-3 (OLS attention / AR vs OLS, kNN, logit),
H-TRX-4 (pooled C + F), and the descriptive attention output (block TRX, registered 2bddfde).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_stage1 h1
    ... wf C 1d                  -> data/research/trx/wf/C_1d.parquet (+ diags)   (walk-forward forecasts, all four models)
    ... eval                     -> data/research/trx/eval/h2.json, h3.json
    ... pooled 1d | pooled 4h    -> data/research/trx/wf/pooled_<tf>.parquet
    ... h4                       -> eval/h4.json
    ... attention                -> eval/attention.json
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import statsmodels.api as sm

from ai_trader.research import trx_data as D
from ai_trader.research import trx_features as F
from ai_trader.research import trx_models as M
from ai_trader.research import trx_rules as RU
from ai_trader.research.shmm_stats import holm, nw_mean

EVAL = D.OUT / "eval"
WF = D.OUT / "wf"
CELLS = (("C", "4h"), ("C", "1d"), ("F", "4h"), ("F", "1d"))
REPORTED = (("P", "4h"), ("P", "1d"))
SEGS = ("llm_in_sample", "clean_holdout")
SEED = 20261220
BLOCK_DAYS = {"1d": 20, "4h": 5}


def _f(x):
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _f(x.tolist())
    if isinstance(x, dict):
        return {str(k): _f(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_f(v) for v in x]
    return x


def save(name: str, obj: dict) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{name}.json").write_text(json.dumps(_f(obj), indent=1), encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((EVAL / f"{name}.json").read_text(encoding="utf-8"))


def feats_of(cls: str) -> list[str]:
    return list(F.BASE_FEATS) + (list(F.C_FEATS) if cls in ("C", "pooled") else [])


# ------------------------------------------------------------------ class book


def class_book(cls: str, tf: str, col: str = "ew_base") -> pl.DataFrame:
    """Per timestamp: mean over active symbols of the per-bar net P&L of `col` (risk units)."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(RU.PNL / f"{cls}_{tf}.parquet")
    cs, vs = [], []
    for i in range(f.metadata.num_row_groups):
        t = f.read_row_group(i, columns=["ts", "cts", "active", col])
        a = t.column("active").to_numpy(zero_copy_only=False) & (t.column("ts").to_numpy() >= D.START_MS)
        cs.append(t.column("cts").to_numpy()[a])
        vs.append(t.column(col).to_numpy(zero_copy_only=False)[a].astype(np.float64))
    c, v = np.concatenate(cs), np.concatenate(vs)
    u, inv = np.unique(c, return_inverse=True)
    n = np.bincount(inv)
    return pl.DataFrame({"cts": u, "r": np.bincount(inv, weights=v) / n, "n": n})


def median_trade_bars(cls: str, tf: str) -> int:
    import pyarrow.parquet as pq

    t = pq.read_table(RU.PNL / f"{cls}_{tf}_trades.parquet", columns=["bars"], filters=[("cfg", "=", "ew")])
    return max(1, int(np.median(t.column("bars").to_numpy())))


def h1_cell(cls: str, tf: str) -> dict:
    K = F.K_OF[tf]
    b = class_book(cls, tf)
    r, cts = b["r"].to_numpy().astype(float), b["cts"].to_numpy()
    nb = len(r) // K
    R = r[: nb * K].reshape(nb, K)
    start = cts[: nb * K : K]
    blk = R.sum(axis=1)
    srb = R.mean(axis=1) / np.where(R.std(axis=1, ddof=1) > 0, R.std(axis=1, ddof=1), np.nan) * math.sqrt(K)
    L = median_trade_bars(cls, tf)
    rng = np.random.default_rng(SEED)
    out = {"K": K, "blocks": nb, "median_trade_bars": L}
    seg_next = D.segment(start[1:])
    for si, sname in enumerate(SEGS):
        m = seg_next == si
        x, y = blk[:-1][m], blk[1:][m]
        res = {"pairs": int(m.sum())}
        if m.sum() >= 5:
            fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
            b1, t1 = float(fit.params[1]), float(fit.tvalues[1])
            from scipy import stats

            res.update({"slope": b1, "t": t1, "p_gt": float(stats.norm.sf(t1)), "p_lt": float(stats.norm.cdf(t1)),
                        "corr": float(np.corrcoef(x, y)[0, 1]), "mean_block": float(blk[1:][m].mean())})
        # dispersion of block Sharpes vs a circular block bootstrap (block length = median EW trade length)
        bm = D.segment(start) == si
        rs = r[: nb * K][np.repeat(bm, K)]
        obs = float(np.nanstd(srb[bm], ddof=1)) if bm.sum() > 2 else np.nan
        if len(rs) >= 3 * K and np.isfinite(obs):
            n = len(rs)
            nulls = np.empty(2000)
            for i in range(2000):
                st = rng.integers(0, n, n // L + 1)
                idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:n] % n
                z = rs[idx][: (n // K) * K].reshape(-1, K)
                sd = z.std(axis=1, ddof=1)
                nulls[i] = np.nanstd(z.mean(axis=1) / np.where(sd > 0, sd, np.nan) * math.sqrt(K), ddof=1)
            res.update({"disp_obs": obs, "disp_null_mean": float(np.nanmean(nulls)), "disp_p": float(np.mean(nulls >= obs))})
        res["book_sharpe_ann"] = float(np.nanmean(rs) / np.nanstd(rs) * math.sqrt((365 if cls != "F" else 260) * (6 if tf == "4h" else 1))) \
            if len(rs) > 10 and np.nanstd(rs) > 0 else None
        out[sname] = res
    return out


def h1() -> dict:
    cells = {f"{c}_{t}": h1_cell(c, t) for c, t in (*CELLS, *REPORTED)}
    keys = [f"{c}_{t}" for c, t in CELLS]
    p_is = [cells[k]["llm_in_sample"].get("p_gt", np.nan) for k in keys]
    ph = holm(p_is)
    pl_is = holm([cells[k]["llm_in_sample"].get("p_lt", np.nan) for k in keys])
    for k, a, b in zip(keys, ph, pl_is, strict=True):
        cells[k]["llm_in_sample"]["holm_p_gt"] = a
        cells[k]["llm_in_sample"]["holm_p_lt"] = b
    half = len(keys) / 2
    n_sup = sum(1 for k in keys if (cells[k]["llm_in_sample"].get("slope", 0) > 0 and cells[k]["llm_in_sample"]["holm_p_gt"] < 0.05))
    n_con = sum(1 for k in keys if (cells[k]["llm_in_sample"].get("slope", 0) < 0 and cells[k]["llm_in_sample"]["holm_p_lt"] < 0.05))
    ho = [cells[k]["clean_holdout"] for k in keys]
    n_ho_pos = sum(1 for h in ho if h.get("slope", np.nan) > 0)
    n_ho_test = sum(1 for h in ho if h.get("slope", np.nan) > 0 and h.get("p_gt", 1) < 0.05)
    v_is = "supports" if n_sup >= half else "contradicts" if n_con >= half else "inconclusive"
    v_ho = ("supports" if v_is == "supports" and n_ho_test >= half else
            "contradicts" if sum(1 for h in ho if h.get("slope", np.nan) < 0 and h.get("p_lt", 1) < 0.05) >= half else "inconclusive")
    out = {"cells": cells, "n_is_supporting_cells": n_sup, "n_is_contra_cells": n_con, "n_ho_positive": n_ho_pos,
           "n_ho_onesided_005": n_ho_test, "registered_holdout_reading": n_ho_pos >= half, "verdict": {SEGS[0]: v_is, SEGS[1]: v_ho}}
    save("h1", out)
    return out


# ------------------------------------------------------------------ walk-forward runs


def run_wf(cls: str, tf: str) -> None:
    df = F.load(cls, tf)
    if df.height < 1000:
        print(f"{cls} {tf}: {df.height} origins, skipped")
        return
    out, diags = M.walk_forward(df, tf, feats_of(cls))
    WF.mkdir(parents=True, exist_ok=True)
    out.write_parquet(WF / f"{cls}_{tf}.parquet")
    (WF / f"{cls}_{tf}_diags.json").write_text(json.dumps(_f(diags), indent=1), encoding="utf-8")


def run_pooled(tf: str, model: str) -> None:
    c, f = F.load("C", tf), F.load("F", tf)
    df = pl.concat([c.with_columns(pl.lit(0.0).alias("isF"), pl.lit("C").alias("cls")),
                    f.with_columns(pl.lit(1.0).alias("isF"), pl.lit("F").alias("cls"))], how="vertical_relaxed").sort("cts")
    out, diags = M.walk_forward(df, tf, [*feats_of("pooled"), "isF"], models=(model,) if model != "lpm" else ("ols",), extra=("cls",))
    out.write_parquet(WF / f"pooled_{tf}.parquet")
    (WF / f"pooled_{tf}_diags.json").write_text(json.dumps(_f(diags), indent=1), encoding="utf-8")


# ------------------------------------------------------------------ evaluation helpers


def block_dm(d: np.ndarray, cts: np.ndarray, tf: str) -> dict:
    """Per-origin loss differentials averaged per calendar block of K bars, NW (lag 1 block) over blocks."""
    bid = cts // (BLOCK_DAYS[tf] * D.DAY)
    df = pl.DataFrame({"b": bid, "d": d}).group_by("b").agg(pl.col("d").mean()).sort("b")
    r = nw_mean(df["d"].to_numpy(), 1)
    r["blocks"] = df.height
    r["n_origins"] = len(d)
    return r


def reliability(p: np.ndarray, g: np.ndarray, bins: int = 10) -> dict:
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = e == b
        if m.sum():
            rows.append([b, int(m.sum()), float(p[m].mean()), float(g[m].mean())])
            ece += m.sum() / len(p) * abs(p[m].mean() - g[m].mean())
    return {"ece": float(ece), "bins": rows}


def scored(cls: str, tf: str) -> pl.DataFrame | None:
    p = WF / f"{cls}_{tf}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p)
    return d.filter(pl.col("y").is_finite() & pl.col("base").is_finite())


def brier(p, g):
    return float(np.mean((p - g) ** 2))


def logloss(p, g):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(g * np.log(p) + (1 - g) * np.log(1 - p)))


# ------------------------------------------------------------------ H-TRX-2 / H-TRX-3


def eval23() -> tuple[dict, dict]:
    h2, h3 = {"cells": {}}, {"cells": {}}
    for cls, tf in (*CELLS, *REPORTED):
        d = scored(cls, tf)
        k = f"{cls}_{tf}"
        if d is None or d.height == 0:
            h2["cells"][k] = h3["cells"][k] = {"n": 0}
            continue
        c2, c3 = {}, {}
        for si, s in enumerate(SEGS):
            x = d.filter(pl.col("seg") == si)
            if x.height < 30:
                c2[s] = c3[s] = {"n": x.height}
                continue
            g, base, cts = x["good"].to_numpy(), x["base"].to_numpy(), x["cts"].to_numpy()
            y = x["y"].to_numpy()
            P = {m: x[f"p_{m}"].to_numpy() for m in ("logit", "lpm", "knn", "ar")}
            Yh = {m: x[f"y_{m}"].to_numpy() for m in ("ols", "knn", "ar")}
            bb = brier(base, g)
            c2[s] = {"n": x.height, "base_rate": float(g.mean()), "brier_base": bb, "brier_logit": brier(P["logit"], g),
                     "skill": 1 - brier(P["logit"], g) / bb, "logloss_base": logloss(base, g), "logloss_logit": logloss(P["logit"], g),
                     "dm": block_dm((g - base) ** 2 - (g - P["logit"]) ** 2, cts, tf),
                     "dm_logloss": block_dm(-(g * np.log(np.clip(base, 1e-6, 1)) + (1 - g) * np.log(np.clip(1 - base, 1e-6, 1)))
                                            + (g * np.log(np.clip(P["logit"], 1e-6, 1)) + (1 - g) * np.log(np.clip(1 - P["logit"], 1e-6, 1))), cts, tf),
                     "reliability": reliability(P["logit"], g), "auc": _auc(P["logit"], g)}
            mse = {m: float(np.mean((y - v) ** 2)) for m, v in Yh.items()}
            mse["zero"] = float(np.mean(y ** 2))
            tests = {
                "mse_vs_ols": block_dm((y - Yh["ols"]) ** 2 - (y - Yh["ar"]) ** 2, cts, tf),
                "mse_vs_knn": block_dm((y - Yh["knn"]) ** 2 - (y - Yh["ar"]) ** 2, cts, tf),
                "brier_vs_lpm": block_dm((g - P["lpm"]) ** 2 - (g - P["ar"]) ** 2, cts, tf),
                "brier_vs_knn": block_dm((g - P["knn"]) ** 2 - (g - P["ar"]) ** 2, cts, tf),
                "brier_vs_logit": block_dm((g - P["logit"]) ** 2 - (g - P["ar"]) ** 2, cts, tf),
            }
            c3[s] = {"n": x.height, "mse": mse, "brier": {m: brier(v, g) for m, v in P.items()} | {"base": bb},
                     "auc": {m: _auc(v, g) for m, v in P.items()}, "tests": tests,
                     "ols_r2_oos": 1 - mse["ols"] / mse["zero"], "ar_r2_oos": 1 - mse["ar"] / mse["zero"],
                     "corr_y_ols": float(np.corrcoef(y, Yh["ols"])[0, 1]), "corr_y_ar": float(np.corrcoef(y, Yh["ar"])[0, 1])}
        dg = json.loads((WF / f"{cls}_{tf}_diags.json").read_text(encoding="utf-8")) if (WF / f"{cls}_{tf}_diags.json").exists() else []
        c3["att_ols_maxdiff"] = max((x.get("att_ols_maxdiff", 0) for x in dg), default=None)
        c3["chosen"] = [[x.get("fold_start"), x.get("ar_y"), x.get("ar_g"), x.get("knn_y"), x.get("knn_g")] for x in dg]
        h2["cells"][k], h3["cells"][k] = c2, c3
    keys = [f"{c}_{t}" for c, t in CELLS]
    half = len(keys) / 2
    # H-TRX-2
    def g2(k, s, f):
        return h2["cells"][k].get(s, {}).get("dm", {}).get(f, np.nan) if isinstance(h2["cells"][k].get(s), dict) else np.nan
    hp = holm([g2(k, SEGS[0], "p_gt") for k in keys])
    hl = holm([g2(k, SEGS[0], "p_lt") for k in keys])
    n_sup = n_con = 0
    for k, a, b in zip(keys, hp, hl, strict=True):
        c = h2["cells"][k].get(SEGS[0], {})
        c["holm_p_gt"], c["holm_p_lt"] = a, b
        n_sup += int(c.get("skill", -1) > 0 and a < 0.05)
        n_con += int(c.get("skill", 1) < 0 and b < 0.05)
    hos = [h2["cells"][k].get(SEGS[1], {}) for k in keys]
    n_ho_pos = sum(1 for h in hos if h.get("skill", -1) > 0)
    n_ho_t = sum(1 for h in hos if h.get("skill", -1) > 0 and h.get("dm", {}).get("p_gt", 1) < 0.05)
    v_is = "supports" if n_sup >= half else "contradicts" if n_con >= half else "inconclusive"
    v_ho = "supports" if v_is == "supports" and n_ho_t >= half else (
        "contradicts" if sum(1 for h in hos if h.get("skill", 1) < 0 and h.get("dm", {}).get("p_lt", 1) < 0.05) >= half else "inconclusive")
    h2.update({"n_is_supporting_cells": n_sup, "n_is_contra_cells": n_con, "n_ho_positive": n_ho_pos, "n_ho_onesided_005": n_ho_t,
               "registered_holdout_reading": n_ho_pos >= half, "verdict": {SEGS[0]: v_is, SEGS[1]: v_ho}})
    # H-TRX-3
    names = ("mse_vs_ols", "mse_vs_knn", "brier_vs_lpm", "brier_vs_knn", "brier_vs_logit")
    flat = [(k, t) for k in keys for t in names]
    ps = [h3["cells"][k].get(SEGS[0], {}).get("tests", {}).get(t, {}).get("p_gt", np.nan) for k, t in flat]
    hp = holm(ps)
    adj = dict(zip(flat, hp, strict=True))
    att_ok = all((h3["cells"][k].get("att_ols_maxdiff") is not None and h3["cells"][k]["att_ols_maxdiff"] < 1e-8) for k in keys
                 if h3["cells"][k].get("n", 1) != 0)
    n_beat = 0
    for k in keys:
        c = h3["cells"][k].get(SEGS[0], {})
        if "tests" not in c:
            continue
        for t in names:
            c["tests"][t]["holm_p_gt"] = adj[(k, t)]
        c["beats_all"] = all(c["tests"][t]["mean"] > 0 and adj[(k, t)] < 0.05 for t in names)
        n_beat += int(c["beats_all"])
    lose = holm([h3["cells"][k].get(SEGS[0], {}).get("tests", {}).get("mse_vs_ols", {}).get("p_lt", np.nan) for k in keys])
    n_lose = sum(1 for p in lose if p < 0.05)
    ho3 = [h3["cells"][k].get(SEGS[1], {}) for k in keys]
    n_ho_sign = sum(1 for h in ho3 if "tests" in h and all(h["tests"][t]["mean"] > 0 for t in names))
    n_ho_t3 = sum(1 for h in ho3 if "tests" in h and all(h["tests"][t]["mean"] > 0 and h["tests"][t]["p_gt"] < 0.05 for t in names))
    v_is = "supports" if att_ok and n_beat >= half else "contradicts" if n_lose >= half else "inconclusive"
    v_ho = "supports" if v_is == "supports" and n_ho_t3 >= half else (
        "contradicts" if sum(1 for h in ho3 if "tests" in h and h["tests"]["mse_vs_ols"]["p_lt"] < 0.05) >= half else "inconclusive")
    h3.update({"attention_equals_ols": att_ok, "n_is_cells_beating_all": n_beat, "n_is_cells_losing_to_ols": n_lose,
               "n_ho_cells_sign_all": n_ho_sign, "n_ho_cells_onesided_all": n_ho_t3, "registered_holdout_reading": n_ho_sign >= half,
               "verdict": {SEGS[0]: v_is, SEGS[1]: v_ho}})
    save("h2", h2)
    save("h3", h3)
    return h2, h3


def _auc(p: np.ndarray, g: np.ndarray) -> float | None:
    from scipy.stats import rankdata

    n1, n0 = g.sum(), len(g) - g.sum()
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(p)
    return float((r[g == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ------------------------------------------------------------------ H-TRX-4


def best_model() -> str:
    h3 = load("h3")
    keys = [f"{c}_{t}" for c, t in CELLS]
    avg = {}
    for m in ("logit", "lpm", "knn", "ar"):
        v = [h3["cells"][k][SEGS[0]]["brier"][m] for k in keys if SEGS[0] in h3["cells"][k] and "brier" in h3["cells"][k][SEGS[0]]]
        avg[m] = float(np.mean(v))
    return min(avg, key=avg.get), avg


def h4() -> dict:
    model, avg = best_model()
    col = f"p_{model}"
    out = {"best_model": model, "mean_is_brier": avg, "cells": {}}
    keys = []
    for tf in ("4h", "1d"):
        pool = pl.read_parquet(WF / f"pooled_{tf}.parquet").filter(pl.col("y").is_finite())
        for cls in ("C", "F"):
            spec = scored(cls, tf)
            j = spec.select("sym", "cts", "seg", "good", "base", pl.col(col).alias("p_spec")).join(
                pool.filter(pl.col("cls") == cls).select("sym", "cts", pl.col(col).alias("p_pool")), on=["sym", "cts"], how="inner").drop_nulls()
            j = j.filter(pl.col("p_pool").is_finite() & pl.col("p_spec").is_finite())
            k = f"{cls}_{tf}"
            keys.append(k)
            c = {}
            for si, s in enumerate(SEGS):
                x = j.filter(pl.col("seg") == si)
                if x.height < 30:
                    c[s] = {"n": x.height}
                    continue
                g, ps, pp, b, cts = (x[n].to_numpy() for n in ("good", "p_spec", "p_pool", "base", "cts"))
                c[s] = {"n": x.height, "brier_spec": brier(ps, g), "brier_pool": brier(pp, g), "brier_base": brier(b, g),
                        "skill_pool": 1 - brier(pp, g) / brier(b, g), "skill_spec": 1 - brier(ps, g) / brier(b, g),
                        "dm_pool_vs_spec": block_dm((g - ps) ** 2 - (g - pp) ** 2, cts, tf),
                        "dm_pool_vs_base": block_dm((g - b) ** 2 - (g - pp) ** 2, cts, tf)}
            out["cells"][k] = c
    worse = holm([out["cells"][k].get(SEGS[0], {}).get("dm_pool_vs_spec", {}).get("p_lt", np.nan) for k in keys])
    beat = holm([out["cells"][k].get(SEGS[0], {}).get("dm_pool_vs_base", {}).get("p_gt", np.nan) for k in keys])
    for k, a, b in zip(keys, worse, beat, strict=True):
        if SEGS[0] in out["cells"][k] and "dm_pool_vs_spec" in out["cells"][k][SEGS[0]]:
            out["cells"][k][SEGS[0]]["holm_p_worse"] = a
            out["cells"][k][SEGS[0]]["holm_p_beats_base"] = b
    not_worse = all(np.isfinite(a) and a > 0.05 for a in worse)
    beats = all(np.isfinite(b) and b < 0.05 for b in beat)
    n_worse = sum(1 for a in worse if np.isfinite(a) and a < 0.05)
    ho = [out["cells"][k].get(SEGS[1], {}) for k in keys]
    ho_have = [h for h in ho if "skill_pool" in h]
    ho_agree = bool(ho_have) and all(h["skill_pool"] > 0 for h in ho_have)
    ho_test = bool(ho_have) and all(h["skill_pool"] > 0 and h["dm_pool_vs_base"]["p_gt"] < 0.05 for h in ho_have)
    v_is = "supports" if not_worse and beats else "contradicts" if n_worse >= len(keys) / 2 else "inconclusive"
    v_ho = "supports" if v_is == "supports" and ho_test else "inconclusive"
    out.update({"not_worse_all": not_worse, "beats_base_all": beats, "n_worse": n_worse, "ho_cells": len(ho_have),
                "registered_holdout_reading": ho_agree, "verdict": {SEGS[0]: v_is, SEGS[1]: v_ho}})
    save("h4", out)
    return out


# ------------------------------------------------------------------ descriptive attention


def _month(ms: np.ndarray) -> np.ndarray:
    return np.array([datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m") for t in ms])


def attention_for(cls_keys: str, tf: str, query: pl.DataFrame, qname: str, tau_m: tuple[float, int]) -> dict:
    keys = F.load(cls_keys, tf).filter(pl.col("y").is_finite())
    K = F.K_OF[tf]
    t_q = int(query["cts"][0])
    tr = keys.filter(pl.col("label_end") + K * D.TF_MS[tf] < t_q)
    feats = feats_of(cls_keys)
    Xtr = tr.select(feats).to_numpy().astype(float)
    xq = query.select(feats).to_numpy().astype(float)
    Xs, xs = M.standardise(Xtr, xq)
    X1, x1 = M.add1(Xs), M.add1(xs)
    A = M.gram_inv(X1)
    w = M.attention_weights(x1, X1, A)[0]
    y, g = tr["y"].to_numpy(), tr["good"].to_numpy()
    tau, m = tau_m
    wa = M.ar_weights(x1[0], X1, A, tau, m)
    grp = pl.DataFrame({"sym": tr["sym"], "month": _month(tr["cts"].to_numpy()), "w": w, "wa": wa, "y": y, "g": g})
    agg = grp.group_by("sym", "month").agg(pl.col("w").sum(), pl.col("wa").sum(), (pl.col("w") * pl.col("y")).sum().alias("contrib"),
                                           pl.col("y").mean().alias("y_mean"), pl.col("g").mean().alias("good_rate"), pl.len().alias("n"))
    mon = grp.group_by("month").agg(pl.col("w").sum(), pl.col("wa").sum(), pl.col("y").mean().alias("y_mean"), pl.col("g").mean().alias("good_rate"))
    def rows(d, n):
        return [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in d.head(n).iter_rows(named=True)]
    return {"query": qname, "keys": cls_keys, "tf": tf, "as_of": datetime.fromtimestamp(t_q / 1000, UTC).isoformat(),
            "n_train": tr.height, "features": {f: float(query[f][0]) for f in feats},
            "ols_forecast_y": float(w @ y), "ols_p_good": float(np.clip(w @ g, 0.01, 0.99)), "ar_forecast_y": float(wa @ y),
            "ar_p_good": float(wa @ g), "tau_m": [tau, m], "ols_weight_sum": float(w.sum()), "ols_neg_weight_share": float(-w[w < 0].sum() / np.abs(w).sum()),
            "top_ols_pos": rows(agg.sort("w", descending=True), 10), "top_ols_neg": rows(agg.sort("w"), 5),
            "top_ar": rows(agg.sort("wa", descending=True), 10),
            "top_months_ols": rows(mon.sort("w", descending=True), 8), "top_months_ar": rows(mon.sort("wa", descending=True), 8)}


def attention() -> dict:
    out = []
    for tf in ("1d", "4h"):
        for cls, syms in (("C", ("BTCUSDT", "ETHUSDT")), ("F", ("XAUUSD", "EURUSD"))):
            dg = json.loads((WF / f"{cls}_{tf}_diags.json").read_text(encoding="utf-8"))
            tm = tuple(dg[-1]["ar_y"])
            fe = F.load(cls, tf)
            for s in syms:
                q = fe.filter(pl.col("sym") == s).sort("cts").tail(1)
                if q.height:
                    out.append(attention_for(cls, tf, q, s, tm))
            if cls == "F":
                pf = F.load("P", tf)
                q = pf.filter(pl.col("sym") == "XAUUSDT").sort("cts").tail(1)
                if q.height:
                    out.append(attention_for("F", tf, q, "XAUUSDT (perp features vs F keys, flagged)", tm))
    save("attention", {"rows": out})
    return {"rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h1", "wf", "eval", "pooled", "h4", "attention"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "h1":
        r = h1()
        print(json.dumps(_f({k: r[k] for k in r if k != "cells"})))
    elif a.cmd == "wf":
        run_wf(a.args[0], a.args[1])
    elif a.cmd == "eval":
        h2, h3 = eval23()
        print(json.dumps(_f({"h2": h2["verdict"], "h3": h3["verdict"]})))
    elif a.cmd == "pooled":
        model, _ = best_model()
        run_pooled(a.args[0], model)
    elif a.cmd == "h4":
        print(json.dumps(_f(h4()["verdict"])))
    else:
        attention()


if __name__ == "__main__":
    main()
