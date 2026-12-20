"""XSEQ tests H-XSEQ-1..3: decile sorts with turnover costs, Fama-MacBeth, IC series, ridge walk-forward score, reliability.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_stats run     # -> data/research/xseq/stats.json, pred_*.parquet

Registered: research/hypotheses.yaml block XSEQ (+ operational clarifications, commit 24ed23b). Signals are computed on
the full history (xseq_features) and statistics are split by segment afterwards (segment = fill date).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.fundx_signals import holm, nw_t, rank_gauss
from ai_trader.research.xseq_data import OUT

SEGS = ("llm_in_sample", "clean_holdout")
COST_CASH = 5e-4                       # per side, U_US cash-equity case
H1_SIGS = {"a": "mom", "b": "resmom", "c": "ind"}
H2_SIGS = ["rev_idx", "rev_sec", "rsi_idx", "rsi_sec"]
FEATS = ["mom", "resmom", "ind", "rev_idx", "rsi_idx", "lnmcap", "vol"]
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
MIN_TRAIN_MONTHS = 60


def p_two(t: float, n: int) -> float:
    return float(2 * stats.t.sf(abs(t), df=max(n - 1, 1))) if np.isfinite(t) and n >= 3 else float("nan")


def p_one(t: float, n: int, sign: int = 1) -> float:
    return float(stats.t.sf(sign * t, df=max(n - 1, 1))) if np.isfinite(t) and n >= 3 else float("nan")


def seg_of(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {s: df.filter(pl.col("seg") == s) for s in SEGS}


def deciles(x: np.ndarray, q: int = 10) -> np.ndarray:
    """Decile 1..q of a signal by average rank (ties share a bucket)."""
    r = stats.rankdata(x, method="average")
    return np.ceil(r / len(x) * q).clip(1, q).astype(int)


# ------------------------------------------------------------------ H-XSEQ-1: decile L/S with turnover


def ls_series(df: pl.DataFrame, sig: str, weight: str, cost: float = COST_CASH, q: int = 10, min_n: int = 100) -> pl.DataFrame:
    """Per D: top-minus-bottom bucket simple-return spread (gross), leg turnovers vs drifted weights, net spread, bucket means."""
    rows = []
    prev = {"L": {}, "S": {}}
    for (d,), g in df.select("D", "seg", "security_id", sig, "r_fwd", "mcap").drop_nulls([sig, "r_fwd"]).filter(
            pl.col(sig).is_finite() & pl.col("r_fwd").is_finite()).group_by(["D"], maintain_order=True):
        if g.height < min_n:
            continue
        x = g[sig].to_numpy()
        R = np.exp(g["r_fwd"].to_numpy()) - 1
        b = deciles(x, q)
        sid = g["security_id"].to_numpy()
        mc = g["mcap"].to_numpy()
        out = {"D": d, "seg": g["seg"][0], "n": g.height}
        bm = [float(R[b == k].mean()) if (b == k).any() else float("nan") for k in range(1, q + 1)]
        for k in range(q):
            out[f"b{k + 1}"] = bm[k]
        legs = {}
        for leg, k in (("L", q), ("S", 1)):
            m = b == k
            w = (mc[m] / mc[m].sum()) if weight == "vw" else np.full(m.sum(), 1.0 / m.sum())
            r_leg = float(w @ R[m])
            new = dict(zip(sid[m], w, strict=True))
            old = prev[leg]
            names = set(new) | set(old)
            to = sum(abs(new.get(s, 0.0) - old.get(s, 0.0)) for s in names) if old else 1.0
            drift = w * (1 + R[m]) / (1 + r_leg)
            prev[leg] = dict(zip(sid[m], drift, strict=True))
            legs[leg] = (r_leg, to)
        out["gross"] = legs["L"][0] - legs["S"][0]
        out["to_L"], out["to_S"] = legs["L"][1], legs["S"][1]
        out["net"] = out["gross"] - cost * (out["to_L"] + out["to_S"])
        rows.append(out)
    return pl.DataFrame(rows)


def fm_series(df: pl.DataFrame, sig: str, y: str, controls: list[str], min_n: int = 30) -> pl.DataFrame:
    """Per D: Spearman IC of sig vs y and the FM slope on rank-gauss(sig) with rank-gauss controls."""
    rows = []
    cols = ["D", "seg", sig, y] + controls
    for (d,), g in df.select(cols).drop_nulls([sig, y]).filter(pl.col(sig).is_finite() & pl.col(y).is_finite()).group_by(["D"], maintain_order=True):
        if g.height < min_n:
            continue
        x = g[sig].to_numpy().astype(float)
        yy = g[y].to_numpy().astype(float)
        Z = [np.ones(len(x)), rank_gauss(x)]
        for c in controls:
            z = rank_gauss(g[c].to_numpy().astype(float))
            Z.append(np.nan_to_num(z))
        X = np.column_stack(Z)
        bta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        rows.append({"D": d, "seg": g["seg"][0], "ic": float(stats.spearmanr(x, yy).statistic), "fm": float(bta[1]), "n": g.height})
    return pl.DataFrame(rows)


def summ(s: pl.DataFrame, cols: list[str], lags: int, ppy: int) -> dict:
    out = {}
    for seg, sub in seg_of(s).items():
        r = {"n_periods": sub.height}
        for c in cols:
            m, t, n = nw_t(sub[c].to_numpy(), lags)
            r[c] = m
            r[f"t_{c}"] = t
        if "net" in cols and sub.height > 2:
            v = sub["net"].to_numpy()
            r["sharpe_net_ann"] = float(v.mean() / v.std(ddof=1) * math.sqrt(ppy)) if v.std() > 0 else float("nan")
            g = sub["gross"].to_numpy()
            r["sharpe_gross_ann"] = float(g.mean() / g.std(ddof=1) * math.sqrt(ppy)) if g.std() > 0 else float("nan")
            r["turnover_per_period"] = float((sub["to_L"] + sub["to_S"]).mean())
        out[seg] = r
    return out


def h1(mon: pl.DataFrame) -> dict:
    res = {"cells": {}, "deciles": {}, "fm": {}}
    pis = {}
    for lab, sig in H1_SIGS.items():
        f = fm_series(mon, sig, "r_fwd", ["lnmcap"])
        res["fm"][lab] = summ(f, ["ic", "fm"], 3, 12)
        for w in ("vw", "ew"):
            s = ls_series(mon, sig, w)
            cell = f"{lab}_{w}"
            sm = summ(s, ["gross", "net"], 3, 12)
            for seg in SEGS:
                r = sm[seg]
                r["p_net_one"] = p_one(r["t_net"], r["n_periods"])
                r["p_net_neg"] = p_one(r["t_net"], r["n_periods"], -1)
            res["cells"][cell] = sm
            pis[cell] = sm["llm_in_sample"]["p_net_one"]
            if w == "ew":
                res["deciles"][lab] = {seg: [float(np.nanmean(sub[f"b{k}"].to_numpy())) for k in range(1, 11)] for seg, sub in seg_of(s).items()}
            s.write_parquet(OUT / f"h1_{cell}.parquet")
    hp = holm(pis)
    for c in res["cells"]:
        res["cells"][c]["llm_in_sample"]["holm_p"] = hp.get(c, float("nan"))
    passing = [c for c in res["cells"] if hp.get(c, 1) < 0.05]
    is_neg = all(res["cells"][c]["llm_in_sample"]["net"] < 0 and res["cells"][c]["llm_in_sample"]["p_net_neg"] < 0.05 for c in res["cells"])
    v_is = "supports" if passing else ("contradicts" if is_neg else "inconclusive")
    if passing:
        best = min(passing, key=lambda c: hp[c])
        ho = res["cells"][best]["clean_holdout"]
        v_ho = "supports" if ho["net"] > 0 and ho["p_net_one"] < 0.05 else ("contradicts" if ho["net"] <= 0 else "inconclusive")
        res["best_cell"] = best
    else:
        ho_neg = all(res["cells"][c]["clean_holdout"]["net"] < 0 and res["cells"][c]["clean_holdout"]["p_net_neg"] < 0.05 for c in res["cells"])
        v_ho = "contradicts" if ho_neg else "inconclusive"
    res["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    return res


# ------------------------------------------------------------------ H-XSEQ-2: weekly FM of relative returns


def h2(wk: pl.DataFrame) -> dict:
    res = {"signals": {}}
    pis, sign = {}, {}
    for sig in H2_SIGS:
        f = fm_series(wk, sig, "rel_fwd", ["mom", "lnmcap"])
        sm = summ(f, ["ic", "fm"], 4, 52)
        for seg in SEGS:
            r = sm[seg]
            r["p_fm_two"] = p_two(r["t_fm"], r["n_periods"])
        s = ls_series(wk, sig, "ew", cost=0.0)
        sm["spread_d10_d1_ew_gross"] = {seg: float(np.nanmean(sub["gross"].to_numpy())) if sub.height else float("nan") for seg, sub in seg_of(s).items()}
        res["signals"][sig] = sm
        pis[sig] = sm["llm_in_sample"]["p_fm_two"]
        sign[sig] = int(np.sign(sm["llm_in_sample"]["fm"]))
        f.write_parquet(OUT / f"h2_{sig}.parquet")
    hp = holm(pis)
    for s_ in res["signals"]:
        res["signals"][s_]["llm_in_sample"]["holm_p"] = hp.get(s_, float("nan"))
    sig_is = [s_ for s_ in H2_SIGS if hp.get(s_, 1) < 0.05]
    none_adds = all(pis[s_] > 0.5 for s_ in H2_SIGS)
    v_is = "supports" if sig_is else ("contradicts" if none_adds else "inconclusive")
    if sig_is:
        best = min(sig_is, key=lambda s_: hp[s_])
        ho = res["signals"][best]["clean_holdout"]
        p_ho = p_one(ho["t_fm"], ho["n_periods"], sign[best])
        same = np.sign(ho["fm"]) == sign[best]
        v_ho = "supports" if same and p_ho < 0.05 else ("contradicts" if not same else "inconclusive")
        res["best_signal"], res["best_sign"], res["best_p_ho_one"] = best, sign[best], p_ho
    else:
        v_ho = "contradicts" if all(res["signals"][s_]["clean_holdout"]["p_fm_two"] > 0.5 for s_ in H2_SIGS) else "inconclusive"
    # joint regression (descriptive)
    rows = []
    jc = ["rel_fwd"] + H2_SIGS + ["mom", "lnmcap"]
    for (d,), g in wk.select(["D", "seg"] + jc).drop_nulls().filter(pl.all_horizontal([pl.col(c).is_finite() for c in jc])).group_by(["D"], maintain_order=True):
        if g.height < 30:
            continue
        X = np.column_stack([np.ones(g.height)] + [rank_gauss(g[c].to_numpy().astype(float)) for c in H2_SIGS + ["mom", "lnmcap"]])
        b, *_ = np.linalg.lstsq(X, g["rel_fwd"].to_numpy(), rcond=None)
        rows.append({"D": d, "seg": g["seg"][0], **{c: float(b[i + 1]) for i, c in enumerate(H2_SIGS + ["mom", "lnmcap"])}})
    res["joint"] = summ(pl.DataFrame(rows), H2_SIGS + ["mom", "lnmcap"], 4, 52)
    res["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    return res


# ------------------------------------------------------------------ H-XSEQ-3: ridge score, walk-forward


def design(df: pl.DataFrame) -> pl.DataFrame:
    """Per-D rank-gauss features (missing -> 0) and the target winsorised 1 / 99 % per D."""
    exprs = []
    for c in FEATS:
        exprs.append(pl.col(c).fill_nan(None).rank("average").over("D").alias(f"_r_{c}"))
        exprs.append(pl.col(c).fill_nan(None).count().over("D").alias(f"_n_{c}"))
    df = df.with_columns(exprs)
    z = []
    for c in FEATS:
        u = ((pl.col(f"_r_{c}") - 0.5) / pl.col(f"_n_{c}")).clip(1e-6, 1 - 1e-6)
        z.append(u.map_batches(lambda s: pl.Series(stats.norm.ppf(s.to_numpy())), return_dtype=pl.Float64).fill_null(0.0).fill_nan(0.0).alias(f"z_{c}"))
    df = df.with_columns(z).drop([f"_r_{c}" for c in FEATS] + [f"_n_{c}" for c in FEATS])
    lo = pl.col("rel_fwd").quantile(0.01).over("D")
    hi = pl.col("rel_fwd").quantile(0.99).over("D")
    return df.with_columns(pl.col("rel_fwd").clip(lo, hi).alias("y_w"))


def ridge_gcv(X: np.ndarray, y: np.ndarray, alphas: tuple[float, ...] = ALPHAS) -> tuple[np.ndarray, float, float]:
    """Ridge with intercept from second moments only; alpha by generalised cross-validation. Returns (beta, intercept, alpha)."""
    n = len(y)
    mx, my = X.mean(axis=0), y.mean()
    Xc = X - mx
    G = Xc.T @ Xc
    c = Xc.T @ (y - my)
    yy = float((y - my) @ (y - my))
    ev = np.linalg.eigvalsh(G)
    best = None
    for a in alphas:
        b = np.linalg.solve(G + a * np.eye(len(c)), c)
        rss = yy - 2 * b @ c + b @ G @ b
        df = float(np.sum(ev / (ev + a))) + 1
        gcv = n * rss / (n - df) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, b, a)
    _, b, a = best
    return b, float(my - mx @ b), float(a)


def walk_forward(df: pl.DataFrame, me_rows: list[int]) -> pl.DataFrame:
    """Refit at each month-end d (training rows with k1 <= d), predict the rows with d <= d_i < next month-end."""
    df = design(df.select(["D", "d_i", "k0", "k1", "seg", "security_id", "bybit", "rel_fwd", "r_fwd"] + FEATS))
    zc = [f"z_{c}" for c in FEATS]
    d_i = df["d_i"].to_numpy()
    k1 = df["k1"].to_numpy()
    X = df.select(zc).to_numpy()
    y = df["y_w"].to_numpy()
    preds = np.full(df.height, np.nan)
    alphas = np.full(df.height, np.nan)
    first = me_rows[0]
    for j, d in enumerate(me_rows):
        if j < MIN_TRAIN_MONTHS:
            continue
        tr = (k1 > 0) & (k1 <= d) & np.isfinite(y) & (d_i >= first)
        nxt = me_rows[j + 1] if j + 1 < len(me_rows) else 10**9
        te = (d_i >= d) & (d_i < nxt)
        if tr.sum() < 1000 or te.sum() == 0:
            continue
        b, b0, a = ridge_gcv(X[tr], y[tr])
        preds[te] = X[te] @ b + b0
        alphas[te] = a
    return df.with_columns(pl.Series("pred", preds), pl.Series("alpha", alphas)).filter(pl.col("pred").is_not_nan())


def reliability(p: pl.DataFrame) -> dict:
    out = {}
    for seg, sub in seg_of(p.filter(pl.col("rel_fwd").is_finite())).items():
        if sub.height == 0:
            continue
        sub = sub.with_columns(((pl.col("pred").rank("average").over("D") / pl.len().over("D")) * 10).ceil().clip(1, 10).cast(pl.Int32).alias("dec"))
        t = sub.group_by("dec").agg(pl.col("pred").mean().alias("pred"), pl.col("rel_fwd").mean().alias("real"), pl.len().alias("n")).sort("dec")
        sl = []
        for (_d,), g in sub.group_by(["D"]):
            x = g["pred"].to_numpy()
            if g.height >= 30 and x.std() > 0:
                sl.append(np.polyfit(x, g["rel_fwd"].to_numpy(), 1)[0])
        m, tt, n = nw_t(np.array(sl), 3)
        out[seg] = {"deciles": t.to_dicts(), "calib_slope": m, "t_calib_slope_vs0": tt, "n_dates": n,
                    "t_calib_slope_vs1": float((m - 1) / (m / tt)) if np.isfinite(tt) and tt != 0 else float("nan")}
    return out


def h3_horizon(hz: str, df: pl.DataFrame, me_rows: list[int]) -> dict:
    """One horizon of H-XSEQ-3 (own process for memory): walk-forward predictions, IC cells, reliability."""
    lags = 3 if hz == "h21" else 4
    p = walk_forward(df, me_rows)
    del df
    p = p.select("D", "d_i", "k0", "k1", "seg", "security_id", "bybit", "pred", "rel_fwd", "r_fwd", "alpha")
    p.write_parquet(OUT / f"pred_{hz}.parquet")
    res = {"cells": {}, "reliability": {}, f"alpha_counts_{hz}": p.group_by("alpha").len().sort("alpha").to_dicts()}
    for uni, sub in (("U_US", p), ("U_BY", p.filter(pl.col("bybit").is_not_null()))):
        f = fm_series(sub.with_columns(pl.col("pred").alias("score")), "score", "rel_fwd", [], min_n=30)
        sm = summ(f, ["ic", "fm"], lags, 12 if hz == "h21" else 52)
        for seg in SEGS:
            sm[seg]["p_ic_one"] = p_one(sm[seg]["t_ic"], sm[seg]["n_periods"])
        cell = f"{hz}_{uni}"
        res["cells"][cell] = sm
        res["reliability"][cell] = reliability(sub)
        f.write_parquet(OUT / f"h3_ic_{cell}.parquet")
    return res


def h3_merge(parts: list[dict]) -> dict:
    res = {"cells": {}, "reliability": {}}
    for r in parts:
        res["cells"].update(r["cells"])
        res["reliability"].update(r["reliability"])
        res.update({k: v for k, v in r.items() if k.startswith("alpha_counts")})
    pis = {c: v["llm_in_sample"]["p_ic_one"] for c, v in res["cells"].items()}
    hp = holm(pis)
    for c in res["cells"]:
        res["cells"][c]["llm_in_sample"]["holm_p"] = hp.get(c, float("nan"))
    us_pass = [c for c in res["cells"] if c.endswith("U_US") and hp.get(c, 1) < 0.05]
    all_nonpos = all(res["cells"][c]["llm_in_sample"]["ic"] <= 0 for c in res["cells"])
    v_is = "supports" if us_pass else ("contradicts" if all_nonpos else "inconclusive")
    if us_pass:
        ok = [c for c in us_pass if res["cells"][c]["clean_holdout"]["ic"] > 0 and res["cells"][c]["clean_holdout"]["p_ic_one"] < 0.05]
        neg = all(res["cells"][c]["clean_holdout"]["ic"] <= 0 for c in us_pass)
        v_ho = "supports" if ok else ("contradicts" if neg else "inconclusive")
    else:
        v_ho = "contradicts" if all(res["cells"][c]["clean_holdout"]["ic"] <= 0 for c in res["cells"]) else "inconclusive"
    res["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    return res


COLS = ["D", "d_i", "k0", "k1", "seg", "security_id", "bybit", "mcap", "lnmcap", "r_fwd", "rel_fwd", "idx_fwd"] + [c for c in FEATS if c != "lnmcap"] + ["rev_sec", "rsi_sec"]


def stage(name: str) -> dict:
    """Run one stage in its own process (memory): h1 (monthly), h2 (weekly), h3 (both); results in data/research/xseq/<stage>.json."""
    if name == "h1":
        r = h1(pl.read_parquet(OUT / "monthly.parquet", columns=COLS))
    elif name == "h2":
        r = h2(pl.read_parquet(OUT / "weekly.parquet", columns=COLS))
    elif name in ("h3m", "h3w"):
        me_rows = sorted(pl.read_parquet(OUT / "monthly.parquet", columns=["d_i"])["d_i"].unique().to_list())
        hz, f = ("h21", "monthly") if name == "h3m" else ("h5", "weekly")
        cols = [c for c in COLS if c not in ("rev_sec", "rsi_sec", "mcap", "idx_fwd")]
        r = h3_horizon(hz, pl.read_parquet(OUT / f"{f}.parquet", columns=cols), me_rows)
        r["verdict"] = None
    else:
        r = h3_merge([json.loads((OUT / f"{x}.json").read_text(encoding="utf-8")) for x in ("h3m", "h3w")])
    (OUT / f"{name}.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    print(name, r["verdict"], flush=True)
    return r


def run() -> dict:
    """Merge the stage results with coverage counts into stats.json and evaluate the S1 gate."""
    mon = pl.read_parquet(OUT / "monthly.parquet", columns=["D", "seg", "r_fwd", "bybit"])
    wk = pl.read_parquet(OUT / "weekly.parquet", columns=["D", "seg", "r_fwd"])
    res = {"coverage": {
        "monthly": {"dates": mon["D"].n_unique(), "rows": mon.height, "first": str(mon["D"].min()), "last_with_return": str(mon.filter(pl.col("r_fwd").is_finite())["D"].max()),
                    "ho_dates": mon.filter((pl.col("seg") == "clean_holdout") & pl.col("r_fwd").is_finite())["D"].n_unique()},
        "weekly": {"dates": wk["D"].n_unique(), "rows": wk.height, "first": str(wk["D"].min()), "last_with_return": str(wk.filter(pl.col("r_fwd").is_finite())["D"].max()),
                   "ho_dates": wk.filter((pl.col("seg") == "clean_holdout") & pl.col("r_fwd").is_finite())["D"].n_unique()},
        "u_by_mean_names_monthly": float(mon.filter(pl.col("bybit").is_not_null()).group_by("D").len()["len"].mean()),
        "no_return_share_monthly": float(mon["r_fwd"].is_nan().sum() / max(mon.height, 1))}}
    for h, f in (("H-XSEQ-1", "h1"), ("H-XSEQ-2", "h2"), ("H-XSEQ-3", "h3")):
        res[h] = json.loads((OUT / f"{f}.json").read_text(encoding="utf-8"))
    res["gate_S1"] = any(res[h]["verdict"]["llm_in_sample"] == "supports" for h in ("H-XSEQ-1", "H-XSEQ-2", "H-XSEQ-3"))
    (OUT / "stats.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for h in ("H-XSEQ-1", "H-XSEQ-2", "H-XSEQ-3"):
        print(h, res[h]["verdict"], flush=True)
    print("gate S1:", res["gate_S1"])
    return res


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["run"]
    if a[0] == "run":
        run()
    elif a[0] in ("h1", "h2", "h3m", "h3w", "h3"):
        stage(a[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
