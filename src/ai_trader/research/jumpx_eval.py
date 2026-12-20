"""JUMPX stage 1: descriptive overshoot / first-passage / give-back tables and H-JUMPX-1..7 (registered tests).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.jumpx_eval desc | h1 | ... | h7 | all
        -> data/research/jumpx/eval/<name>.json

Operational readings are those of the JUMPX clarification block in research/hypotheses.yaml (written at registration).
Recorded holdout verdicts follow the protocol (D7a: the holdout must pass a one-sided 5 % test); the registered
"same direction" reading is reported next to it.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings

import numpy as np
import polars as pl

from ai_trader.research import jumpx_data as J
from ai_trader.research import jumpx_stats as T

EV = J.OUT / "eval"
SEGS = ("llm_in_sample", "clean_holdout")
QS = (0.10, 0.25, 0.50, 0.75, 0.90)
HS = ("1", "4", "12", "24", "sun")


DEBUG = __import__("os").environ.get("JUMPX_DEBUG") == "1"


def panel(cols: list[str] | None = None) -> pl.DataFrame:
    """The event panel. JUMPX_DEBUG=1: code check on llm_in_sample rows only (pseudo split at 2026-03-01), so the
    clean_holdout is not read before the final run."""
    p = pl.read_parquet(J.OUT / "panel.parquet", columns=cols)
    if DEBUG:
        cut = int(__import__("datetime").datetime(2026, 3, 1, tzinfo=__import__("datetime").UTC).timestamp() * 1000)
        p = p.filter(pl.col("segment") == "llm_in_sample").with_columns(
            segment=pl.when(pl.col("t0") >= cut).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample")))
    return p.with_columns(wk=pl.col("week"))


def save(name: str, obj: dict) -> dict:
    if DEBUG:
        name = "debug_" + name
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    return obj


def _q(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {f"q{int(q * 100)}": None for q in QS}
    return {f"q{int(q * 100)}": float(np.quantile(x, q)) for q in QS}


# ====================================================================== descriptive tables


def cell_stats(g: pl.DataFrame) -> dict:
    wk = g["wk"].to_numpy()
    out: dict = {"n": g.height, "weeks": len(np.unique(wk)), "symbols": int(g["symbol"].n_unique())}
    for h in HS:
        if f"mfe_{h}" not in g.columns or g[f"mfe_{h}"].null_count() == g.height:
            continue
        for kind in ("mfe", "mae"):
            x = g[f"{kind}_{h}"].cast(pl.Float64).to_numpy()
            out[f"{kind}_{h}_pct"] = {k: (100 * (math.exp(v) - 1) if v is not None else None) for k, v in _q(x).items()}
            xs = g[f"{kind}_{h}_s"].cast(pl.Float64).to_numpy() if f"{kind}_{h}_s" in g.columns else np.array([])
            out[f"{kind}_{h}_sig"] = _q(xs)
        r = g[f"r_{h}"].cast(pl.Float64).to_numpy()
        r = r[np.isfinite(r)]
        out[f"r_{h}"] = {"mean_pct": float(100 * np.mean(r)) if len(r) else None, "median_pct": float(100 * np.median(r)) if len(r) else None,
                         "p_pos": float(np.mean(r > 0)) if len(r) else None}
    for k in (3, 5, 10):
        y = g[f"fp_{k}"].cast(pl.Float64).to_numpy()
        cm = T.cluster_mean(y, wk, 0.5)
        out[f"fp_{k}"] = {"p_up": cm["mean"], "se": cm["se"], "z_vs_half": cm["z"], "n_res": cm["n"],
                          "n_unres": int(np.sum(~np.isfinite(y))), "p_up_cons": float(np.nanmean(g[f"fp_{k}_cons"].cast(pl.Float64).to_numpy()))}
        if f"fpsun_{k}" in g.columns:
            ys = g[f"fpsun_{k}"].cast(pl.Float64).to_numpy()
            if np.isfinite(ys).any():
                out[f"fpsun_{k}"] = {"p_up": float(np.nanmean(ys)), "n_res": int(np.isfinite(ys).sum())}
    if "gb" in g.columns:
        gb = g["gb"].cast(pl.Float64).to_numpy()
        gb = gb[np.isfinite(gb)]
        if len(gb):
            out["gb"] = {"median": float(np.median(gb)), "q25": float(np.quantile(gb, 0.25)), "q75": float(np.quantile(gb, 0.75)),
                         "p_gb_gt_1": float(np.mean(gb > 1)), "n": len(gb)}
    return out


def desc() -> dict:
    p = panel()
    cells = []
    for keys, g in p.group_by(["segment", "window", "btc_up", "band"]):
        cells.append({"segment": keys[0], "window": keys[1], "btc_up": bool(keys[2]), "band": keys[3], **cell_stats(g)})
    cells.sort(key=lambda c: (c["segment"], c["window"], not c["btc_up"], c["band"]))
    # user's case, by tier group (descriptive cut)
    uc = p.filter((pl.col("window") == "WKND") & pl.col("btc_up") & (pl.col("band") == "B2"))
    tiers = []
    for keys, g in uc.with_columns(tg=pl.when(pl.col("tier") <= 4).then(pl.lit("T2-T4")).when(pl.col("tier") == 5)
                                   .then(pl.lit("T5")).otherwise(pl.lit("T5i"))).group_by(["segment", "tg"]):
        tiers.append({"segment": keys[0], "tier_group": keys[1], **cell_stats(g)})
    # sensitivity: ambiguous FP bars counted against the long
    out = {"cells": cells, "user_case_by_tier": sorted(tiers, key=lambda c: (c["segment"], c["tier_group"])),
           "coverage": coverage(p)}
    return save("desc", out)


def coverage(p: pl.DataFrame) -> dict:
    def share(col: str, sub: pl.DataFrame) -> float:
        return float(sub[col].is_not_null().mean()) if col in sub.columns and sub.height else 0.0

    w = p.filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3", "B4"]))
    cols = ["sigma1h", "fund", "fund_pct90", "dloi_day15", "dloi_day", "flow_imb", "depth1", "thin", "spread_bp", "mcap", "ovh", "dist_30d_high"]
    return {"n_events": p.height,
            "all": {c: share(c, p) for c in cols},
            "wknd_b2b4": {seg: {c: share(c, w.filter(pl.col("segment") == seg)) for c in cols} | {"n": w.filter(pl.col("segment") == seg).height}
                          for seg in SEGS},
            "oi_src": dict(p.group_by("oi_src").len().iter_rows()),
            "mcap_pit_share": float(p["mcap_pit"].fill_null(False).mean()) if "mcap_pit" in p.columns else 0.0}


# ====================================================================== H-JUMPX-1


def h1() -> dict:
    p = panel().filter((pl.col("window") == "WKND") & pl.col("btc_up") & (pl.col("band") == "B2"))
    res = {}
    for seg in SEGS:
        g = p.filter(pl.col("segment") == seg)
        wk = g["wk"].to_numpy()
        tests = {}
        for k in (3, 5, 10):
            tests[f"FP_{k}"] = T.cluster_mean(g[f"fp_{k}"].cast(pl.Float64).to_numpy(), wk, 0.5)
        tests["R_24h"] = T.cluster_sign(g["r_24"].cast(pl.Float64).to_numpy(), wk)
        names = list(tests)
        hg = T.holm([tests[n]["p_gt"] for n in names])
        hl = T.holm([tests[n]["p_lt"] for n in names])
        for n, a, b in zip(names, hg, hl):
            tests[n]["holm_gt"], tests[n]["holm_lt"] = a, b
        tests["n_pass_up"] = int(sum(a < 0.05 for a in hg))
        tests["n_pass_down"] = int(sum(b < 0.05 for b in hl))
        tests["n_same_up"] = int(sum(tests[n]["mean"] > 0.5 for n in names))
        tests["n_oneside_p05"] = int(sum(tests[n]["p_gt"] < 0.05 for n in names))
        # sensitivity: conservative ambiguous resolution
        tests["sens_cons"] = {f"FP_{k}": T.cluster_mean(g[f"fp_{k}_cons"].cast(pl.Float64).to_numpy(), wk, 0.5)["mean"] for k in (3, 5, 10)}
        res[seg] = tests
    i, h = res["llm_in_sample"], res["clean_holdout"]
    is_v = "supports" if i["n_pass_up"] >= 3 else "contradicts" if i["n_pass_down"] >= 3 else "inconclusive"
    reg_ho = h["n_same_up"] >= 3
    ho_v = ("supports" if is_v == "supports" and h["n_oneside_p05"] >= 3 else
            "contradicts" if h["n_pass_down"] >= 3 else "inconclusive")
    return save("h1", {"tests": res, "verdict": {"llm_in_sample": is_v, "clean_holdout": ho_v},
                       "registered_holdout_same_way": reg_ho})


# ====================================================================== H-JUMPX-2 / -5 (dummy regressions)


def _dummy_test(df: pl.DataFrame, var: str, extra: list[str]) -> dict:
    res = {}
    for seg in SEGS:
        g = df.filter(pl.col("segment") == seg)
        X = g.select([pl.col(c).cast(pl.Float64) for c in [var, *extra]]).to_numpy()
        wk = g["wk"].to_numpy()
        lo = T.clustered_fit(g["fp_5"].cast(pl.Float64).to_numpy(), X, wk, [var, *extra], "logit")
        ols = T.clustered_fit(100 * g["r_24"].cast(pl.Float64).to_numpy(), X, wk, [var, *extra], "ols")
        res[seg] = {"logit_fp5": {k: lo[k] for k in ("n", "G", "coef") if k in lo} | ({"error": lo["error"]} if "error" in lo else {}),
                    "ols_r24_pct": {k: ols[k] for k in ("n", "G", "coef") if k in ols},
                    "raw": {"fp5_on": float(g.filter(pl.col(var) == 1)["fp_5"].mean() or float("nan")),
                            "fp5_off": float(g.filter(pl.col(var) == 0)["fp_5"].mean() or float("nan")),
                            "r24_med_on": float(g.filter(pl.col(var) == 1)["r_24"].median() or float("nan")),
                            "r24_med_off": float(g.filter(pl.col(var) == 0)["r_24"].median() or float("nan")),
                            "n_on": g.filter(pl.col(var) == 1).height, "n_off": g.filter(pl.col(var) == 0).height}}
    def c(seg, m):
        return res[seg][m]["coef"][var]
    i_up = all(c("llm_in_sample", m)["p_gt"] < 0.05 for m in ("logit_fp5", "ols_r24_pct"))
    i_dn = all(c("llm_in_sample", m)["p_lt"] < 0.05 for m in ("logit_fp5", "ols_r24_pct"))
    is_v = "supports" if i_up else "contradicts" if i_dn else "inconclusive"
    h_up = all(c("clean_holdout", m)["p_gt"] < 0.05 for m in ("logit_fp5", "ols_r24_pct"))
    h_dn = all(c("clean_holdout", m)["p_lt"] < 0.05 for m in ("logit_fp5", "ols_r24_pct"))
    ho_v = "supports" if is_v == "supports" and h_up else "contradicts" if h_dn else "inconclusive"
    reg = all(c("clean_holdout", m)["b"] > 0 for m in ("logit_fp5", "ols_r24_pct"))
    return {"tests": res, "verdict": {"llm_in_sample": is_v, "clean_holdout": ho_v}, "registered_holdout_sign_pos": reg}


def h2() -> dict:
    p = panel().filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3"])).with_columns(
        btc_upi=pl.col("btc_up").cast(pl.Int8), b3=(pl.col("band") == "B3").cast(pl.Int8))
    return save("h2", _dummy_test(p, "btc_upi", ["b3"]))


def h5() -> dict:
    p = panel().filter(pl.col("band").is_in(["B2", "B3"])).with_columns(
        wknd=(pl.col("window") == "WKND").cast(pl.Int8), btc_upi=pl.col("btc_up").cast(pl.Int8), b3=(pl.col("band") == "B3").cast(pl.Int8))
    return save("h5", _dummy_test(p, "wknd", ["btc_upi", "b3"]))


# ====================================================================== H-JUMPX-3 (squeeze interactions)

SQ_TERMS = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
SQ_INT = ["AB", "AC", "BC", "ABC"]


def squeeze_cols(df: pl.DataFrame) -> pl.DataFrame:
    a = ((pl.col("fund") < 0) | (pl.col("fund_pct90") < 0.2)).cast(pl.Int8)
    b = (pl.col("dloi_day") < 0).cast(pl.Int8)
    c = (pl.col("flow_imb") > 0).cast(pl.Int8)
    return df.with_columns(A=a, B=b, C=c).with_columns(
        AB=pl.col("A") * pl.col("B"), AC=pl.col("A") * pl.col("C"), BC=pl.col("B") * pl.col("C"),
        ABC=pl.col("A") * pl.col("B") * pl.col("C"))


def h3() -> dict:
    p = panel().filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3", "B4"]))
    p = p.filter(pl.col("fund").is_not_null() & pl.col("dloi_day").is_not_null() & pl.col("flow_imb").is_not_null())
    p = squeeze_cols(p).with_columns(b3=(pl.col("band") == "B3").cast(pl.Int8), b4=(pl.col("band") == "B4").cast(pl.Int8))
    res = {}
    for seg in SEGS:
        g = p.filter(pl.col("segment") == seg)
        if g.height < 30:
            res[seg] = {"error": "too few events", "n": g.height}
            continue
        names = [*SQ_TERMS, "b3", "b4"]
        fit = T.clustered_fit(g["fp_5"].cast(pl.Float64).to_numpy(), g.select([pl.col(c).cast(pl.Float64) for c in names]).to_numpy(),
                              g["wk"].to_numpy(), names, "logit")
        if "error" in fit:
            res[seg] = {"error": fit["error"], "n": g.height}
            continue
        hp = T.holm([fit["coef"][t]["p2"] for t in SQ_INT])
        joint = T.wald_sum(fit, SQ_INT)
        full = T.wald_sum(fit, SQ_TERMS)
        cells = {}
        for keys, cg in g.group_by(["A", "B", "C"]):
            cells[f"A{keys[0]}B{keys[1]}C{keys[2]}"] = {"n": cg.height, "p_up": float(cg["fp_5"].mean() or float("nan"))}
        res[seg] = {"n": fit["n"], "G": fit["G"], "coef": fit["coef"], "holm_int": dict(zip(SQ_INT, hp)),
                    "joint_interaction": joint, "full_cell_vs_none": full, "cells": cells}
    def side(seg, sign):
        r = res[seg]
        if "error" in r:
            return False
        any_holm = any(r["holm_int"][t] < 0.05 and (r["coef"][t]["b"] * sign) > 0 for t in SQ_INT)
        return any_holm and r["joint_interaction"]["p2"] < 0.05 and r["joint_interaction"]["b"] * sign > 0
    is_v = "supports" if side("llm_in_sample", 1) else "contradicts" if side("llm_in_sample", -1) else "inconclusive"
    hj = res["clean_holdout"].get("joint_interaction", {})
    if is_v == "supports":
        ho_v = "supports" if hj.get("p_gt", 1) < 0.05 else "inconclusive"
    elif is_v == "contradicts":
        ho_v = "contradicts" if hj.get("p_lt", 1) < 0.05 else "inconclusive"
    else:
        ho_v = "inconclusive"
    return save("h3", {"tests": res, "verdict": {"llm_in_sample": is_v, "clean_holdout": ho_v},
                       "direction_label": "continuation" if is_v == "supports" else "exhaustion" if is_v == "contradicts" else "none",
                       "registered_holdout_sign": hj.get("b")})


# ====================================================================== H-JUMPX-4 (thinness -> MFE quantiles)


def _qr(y: np.ndarray, X: np.ndarray, tau: float) -> np.ndarray:
    import statsmodels.api as sm

    warnings.filterwarnings("ignore", message="Maximum number of iterations")
    return np.asarray(sm.QuantReg(y, sm.add_constant(X, has_constant="add")).fit(q=tau, max_iter=5000).params)


def h4(reps: int = 499) -> dict:
    p = panel().filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3", "B4"]) & pl.col("thin").is_finite()
                       & pl.col("mfe_24_s").is_finite())
    p = p.with_columns(b3=(pl.col("band") == "B3").cast(pl.Float64), b4=(pl.col("band") == "B4").cast(pl.Float64),
                       t34=(pl.col("tier") <= 4).cast(pl.Float64), t6=(pl.col("tier") == 6).cast(pl.Float64))
    names = ["thin", "b3", "b4", "t34", "t6"]
    res = {}
    for seg in SEGS:
        g = p.filter(pl.col("segment") == seg)
        if g.height < 30:
            res[seg] = {"n": g.height, "error": "too few"}
            continue
        y = g["mfe_24_s"].to_numpy()
        X = g.select([pl.col(c).cast(pl.Float64) for c in names]).to_numpy()
        keep = X.std(0) > 0
        keep[0] = True
        X = X[:, keep]
        wk = g["wk"].to_numpy()
        r = {"n": g.height, "weeks": len(np.unique(wk)), "controls": [n for n, k in zip(names, keep) if k]}
        for tau in (0.5, 0.9):
            b = float(_qr(y, X, tau)[1])
            bs = T.cluster_bootstrap(lambda d, tau=tau: float(_qr(d["y"], d["X"], tau)[1]), {"y": y, "X": X}, wk, reps=reps, seed=11)
            se = float(np.std(bs, ddof=1))
            z = b / se if se > 0 else float("nan")
            from scipy import stats

            r[f"tau{tau}"] = {"b": b, "se_boot": se, "z": z, "p_gt": float(stats.norm.sf(z)), "p_lt": float(stats.norm.cdf(z))}
        hg = T.holm([r["tau0.5"]["p_gt"], r["tau0.9"]["p_gt"]])
        hl = T.holm([r["tau0.5"]["p_lt"], r["tau0.9"]["p_lt"]])
        r["holm_gt"], r["holm_lt"] = hg, hl
        res[seg] = r
    i = res["llm_in_sample"]
    ok_i = "error" not in i
    is_up = ok_i and all(x < 0.05 for x in i["holm_gt"])
    is_dn = ok_i and all(x < 0.05 for x in i["holm_lt"])
    is_v = "supports" if is_up else "contradicts" if is_dn else "inconclusive"
    h = res["clean_holdout"]
    ho_up = "error" not in h and all(h[f"tau{t}"]["p_gt"] < 0.05 for t in (0.5, 0.9))
    ho_dn = "error" not in h and all(h[f"tau{t}"]["p_lt"] < 0.05 for t in (0.5, 0.9))
    ho_v = "supports" if is_v == "supports" and ho_up else "contradicts" if ho_dn else "inconclusive"
    reg = "error" not in h and all(h[f"tau{t}"]["b"] > 0 for t in (0.5, 0.9))
    return save("h4", {"tests": res, "verdict": {"llm_in_sample": is_v, "clean_holdout": ho_v}, "registered_holdout_sign_pos": reg})


# ====================================================================== H-JUMPX-6 (calibrated probabilities, QR)

NUM = ["btc4", "btc24", "eth4", "eth24", "fund", "fund_pct90", "dloi_day", "dloi_4h", "oi_turn", "flow_imb", "max1h",
       "min_from_open", "dist_30d_high", "att", "lmcap", "ovh", "lspread", "thin", "lbreadth"]
BIN = ["fund_negf", "new_30d_highf", "newf", "btc_upf", "wkndf", *[f"tier{t}" for t in (2, 3, 4, 6)],
       *[f"band_{b}" for b in ("B2", "B3", "B4", "B5")], *[f"hb{h}" for h in (1, 2, 3)], "spread_measuredf", *SQ_TERMS]


def design(p: pl.DataFrame) -> pl.DataFrame:
    p = squeeze_cols(p).with_columns(
        lspread=pl.col("spread_use_bp").log(), lbreadth=pl.col("breadth").log1p(),
        fund_negf=pl.col("fund_neg").cast(pl.Float64), new_30d_highf=pl.col("new_30d_high").cast(pl.Float64),
        newf=pl.col("new").cast(pl.Float64), btc_upf=pl.col("btc_up").cast(pl.Float64), wkndf=(pl.col("window") == "WKND").cast(pl.Float64),
        spread_measuredf=pl.col("spread_measured").cast(pl.Float64),
        **{f"tier{t}": (pl.col("tier") == t).cast(pl.Float64) for t in (2, 3, 4, 6)},
        **{f"band_{b}": (pl.col("band") == b).cast(pl.Float64) for b in ("B2", "B3", "B4", "B5")},
        **{f"hb{h}": ((pl.col("hour") // 6) == h).cast(pl.Float64) for h in (1, 2, 3)})
    return p.with_columns([pl.col(c).cast(pl.Float64) for c in SQ_TERMS])


class Prep:
    """Training-fold medians / scales; missing -> median + indicator; squeeze terms missing -> 0 + indicator."""

    def fit(self, D: pl.DataFrame) -> Prep:
        self.med, self.sd, self.miss = {}, {}, []
        for c in NUM:
            x = D[c].cast(pl.Float64).to_numpy()
            x = np.where(np.isfinite(x), x, np.nan)
            m = np.isfinite(x)
            lo, hi = np.nanquantile(x, [0.005, 0.995]) if m.any() else (0.0, 0.0)
            xc = np.clip(x, lo, hi)
            self.med[c] = (float(np.nanmedian(xc)) if m.any() else 0.0, float(lo), float(hi))
            self.sd[c] = float(np.nanstd(xc)) if m.sum() > 1 and np.nanstd(xc) > 0 else 1.0
            if (~m).any() and m.any():
                self.miss.append(c)
        self.sq_miss = bool(D.select(pl.any_horizontal([pl.col(c).is_null() for c in SQ_TERMS])).to_series().any())
        return self

    def transform(self, D: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
        cols, names = [], []
        for c in NUM:
            x = D[c].cast(pl.Float64).to_numpy()
            x = np.where(np.isfinite(x), x, np.nan)
            med, lo, hi = self.med[c]
            m = np.isfinite(x)
            cols.append((np.where(m, np.clip(x, lo, hi), med) - med) / self.sd[c])
            names.append(c)
            if c in self.miss:
                cols.append((~m).astype(float))
                names.append(c + "_na")
        for c in BIN:
            x = D[c].cast(pl.Float64).to_numpy()
            cols.append(np.nan_to_num(x, nan=0.0))
            names.append(c)
        if self.sq_miss:
            cols.append(D.select(pl.any_horizontal([pl.col(c).is_null() for c in SQ_TERMS])).to_series().cast(pl.Float64).to_numpy())
            names.append("squeeze_na")
        return np.column_stack(cols), names


def _base_rate(tr: pl.DataFrame, te: pl.DataFrame, y: str) -> np.ndarray:
    m = tr.group_by("band", "window").agg(pl.col(y).mean().alias("br"))
    j = te.select("band", "window").join(m, on=["band", "window"], how="left")
    glob = float(tr[y].mean())
    return j["br"].fill_null(glob).to_numpy()


def _logit(Xtr, ytr, C):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)


def _choose_C(D: pl.DataFrame, y: str) -> float:
    best, bc = None, 1.0
    folds = T.week_folds(D["wk"].to_numpy(), D["t0"].to_numpy(), k=3)
    for C in (0.01, 0.1, 1.0):
        loss = []
        for tr, te in folds:
            a, b = D[tr.tolist()], D[te.tolist()]
            pr = Prep().fit(a)
            Xa, _ = pr.transform(a)
            Xb, _ = pr.transform(b)
            m = _logit(Xa, a[y].to_numpy(), C)
            loss.append(np.mean((m.predict_proba(Xb)[:, 1] - b[y].to_numpy()) ** 2))
        if best is None or np.mean(loss) < best:
            best, bc = float(np.mean(loss)), C
    return bc


def _qr_fit_pred(Xtr, ytr, Xte, tau):
    b = T.smooth_qr(ytr, Xtr, tau)
    return b[0] + Xte @ b[1:]


H6_COLS = ["symbol", "band", "window", "segment", "week", "t0", "fp_5", "mfe_24", "mfe_sun", "btc4", "btc24", "eth4", "eth24",
           "fund", "fund_pct90", "fund_neg", "dloi_day", "dloi_4h", "oi_turn", "flow_imb", "max1h", "min_from_open", "dist_30d_high",
           "new_30d_high", "att", "lmcap", "ovh", "spread_use_bp", "spread_measured", "thin", "breadth", "new", "btc_up", "tier", "hour",
           "sigma1h"]


def h6() -> dict:
    p = design(panel(H6_COLS)).drop(["fund_neg", "new_30d_high", "new", "spread_measured"])
    IS = p.filter(pl.col("segment") == "llm_in_sample")
    HO = p.filter(pl.col("segment") == "clean_holdout")
    out: dict = {}
    # ---------------- FP_5 logit
    D = IS.filter(pl.col("fp_5").is_not_null())
    oos_p, oos_b, oos_y, oos_w, oos_band = [], [], [], [], []
    Cs = []
    for tr, te in T.week_folds(D["wk"].to_numpy(), D["t0"].to_numpy(), k=5):
        a, b = D[tr.tolist()], D[te.tolist()]
        C = _choose_C(a, "fp_5")
        Cs.append(C)
        pr = Prep().fit(a)
        Xa, names = pr.transform(a)
        Xb, _ = pr.transform(b)
        m = _logit(Xa, a["fp_5"].to_numpy(), C)
        oos_p.append(m.predict_proba(Xb)[:, 1])
        oos_b.append(_base_rate(a, b, "fp_5"))
        oos_y.append(b["fp_5"].to_numpy())
        oos_w.append(b["wk"].to_numpy())
        oos_band.append((b["band"] + "_" + b["window"]).to_numpy())
    P, B, Y, W = map(np.concatenate, (oos_p, oos_b, oos_y, oos_w))
    out["is_fp5"] = _brier_block(P, B, Y, W) | {"C_folds": Cs}
    # holdout: refit on all IS, score once
    C = _choose_C(D, "fp_5")
    pr = Prep().fit(D)
    Xa, names = pr.transform(D)
    m = _logit(Xa, D["fp_5"].to_numpy(), C)
    Hh = HO.filter(pl.col("fp_5").is_not_null())
    Xh, _ = pr.transform(Hh)
    ph = m.predict_proba(Xh)[:, 1]
    out["ho_fp5"] = _brier_block(ph, _base_rate(D, Hh, "fp_5"), Hh["fp_5"].to_numpy(), Hh["wk"].to_numpy()) | {"C": C}
    out["coef_full_is"] = dict(sorted(zip(names, m.coef_[0].tolist()), key=lambda kv: -abs(kv[1]))[:25])
    out["reliability_is"] = _reliability(P, Y)
    out["reliability_ho"] = _reliability(ph, Hh["fp_5"].to_numpy())
    # save holdout / OOS predictions for stage 2
    pl.DataFrame({"symbol": Hh["symbol"], "band": Hh["band"], "t0": Hh["t0"], "p_fp5": ph}).write_parquet(EV / "h6_pred_ho.parquet") if EV.exists() else None
    # ---------------- quantile regressions of MFE_24h (all) and MFE_sun (WKND)
    qr = {}
    for tgt, sub in (("mfe_24", None), ("mfe_sun", "WKND")):
        Di = IS.filter(pl.col(tgt).is_not_null())
        Dh = HO.filter(pl.col(tgt).is_not_null())
        if sub:
            Di, Dh = Di.filter(pl.col("window") == sub), Dh.filter(pl.col("window") == sub)
        for tau in (0.5, 0.9):
            l_m, l_u, l_c, ww = [], [], [], []
            for tr, te in T.week_folds(Di["wk"].to_numpy(), Di["t0"].to_numpy(), k=5):
                a, b = Di[tr.tolist()], Di[te.tolist()]
                pr = Prep().fit(a)
                Xa, _ = pr.transform(a)
                Xb, _ = pr.transform(b)
                ya, yb = a[tgt].to_numpy(), b[tgt].to_numpy()
                qm = _qr_fit_pred(Xa, ya, Xb, tau)
                qu = np.full(len(yb), np.quantile(ya, tau))
                cell = a.group_by("band", "window").agg(pl.col(tgt).quantile(tau).alias("qc"))
                qc = b.select("band", "window").join(cell, on=["band", "window"], how="left")["qc"].fill_null(float(np.quantile(ya, tau))).to_numpy()
                l_m.append(T.pinball(yb, qm, tau))
                l_u.append(T.pinball(yb, qu, tau))
                l_c.append(T.pinball(yb, qc, tau))
                ww.append(b["wk"].to_numpy())
            Lm, Lu, Lc, Wq = map(np.concatenate, (l_m, l_u, l_c, ww))
            pr = Prep().fit(Di)
            Xa, _ = pr.transform(Di)
            Xh, _ = pr.transform(Dh)
            ya, yh = Di[tgt].to_numpy(), Dh[tgt].to_numpy()
            qh = _qr_fit_pred(Xa, ya, Xh, tau)
            Lhm, Lhu = T.pinball(yh, qh, tau), T.pinball(yh, np.full(len(yh), np.quantile(ya, tau)), tau)
            cell = Di.group_by("band", "window").agg(pl.col(tgt).quantile(tau).alias("qc"))
            qch = Dh.select("band", "window").join(cell, on=["band", "window"], how="left")["qc"].fill_null(float(np.quantile(ya, tau))).to_numpy()
            Lhc = T.pinball(yh, qch, tau)
            qr[f"{tgt}_tau{tau}"] = {
                "is": {"loss_model": float(Lm.mean()), "loss_uncond": float(Lu.mean()), "loss_cell": float(Lc.mean()),
                       "dm_vs_uncond": T.cluster_mean(Lu - Lm, Wq), "dm_vs_cell": T.cluster_mean(Lc - Lm, Wq), "n": len(Lm)},
                "ho": {"loss_model": float(Lhm.mean()), "loss_uncond": float(Lhu.mean()), "loss_cell": float(Lhc.mean()),
                       "dm_vs_uncond": T.cluster_mean(Lhu - Lhm, Dh["wk"].to_numpy()), "dm_vs_cell": T.cluster_mean(Lhc - Lhm, Dh["wk"].to_numpy()),
                       "n": len(Lhm)}}
    out["qr"] = qr
    i, h = out["is_fp5"], out["ho_fp5"]
    pin_is = all(v["is"]["loss_model"] < v["is"]["loss_uncond"] for v in qr.values())
    pin_ho = all(v["ho"]["loss_model"] < v["ho"]["loss_uncond"] for v in qr.values())
    is_sup = i["skill"] > 0 and i["dm"]["p_gt"] < 0.05 and pin_is
    is_con = i["skill"] < 0 and i["dm"]["p_lt"] < 0.05
    is_v = "supports" if is_sup else "contradicts" if is_con else "inconclusive"
    ho_v = ("supports" if is_v == "supports" and h["skill"] > 0 and h["dm"]["p_gt"] < 0.05 and pin_ho else
            "contradicts" if h["skill"] < 0 and h["dm"]["p_lt"] < 0.05 else "inconclusive")
    out["pinball_improves"] = {"is": pin_is, "ho": pin_ho}
    out["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    out["registered_holdout"] = bool(h["skill"] > 0 and pin_ho)
    return save("h6", out)


def _brier_block(P, B, Y, W) -> dict:
    bm, bb = float(np.mean((P - Y) ** 2)), float(np.mean((B - Y) ** 2))
    eps = 1e-6
    ll = lambda q: float(-np.mean(Y * np.log(np.clip(q, eps, 1 - eps)) + (1 - Y) * np.log(np.clip(1 - q, eps, 1 - eps))))
    return {"n": len(Y), "brier_model": bm, "brier_base": bb, "skill": 1 - bm / bb if bb > 0 else float("nan"),
            "logloss_model": ll(P), "logloss_base": ll(B), "dm": T.cluster_mean((B - Y) ** 2 - (P - Y) ** 2, W), "base_rate": float(np.mean(Y))}


def _reliability(P, Y, bins: int = 10) -> list[dict]:
    edges = np.quantile(P, np.linspace(0, 1, bins + 1))
    out = []
    for k in range(bins):
        m = (P >= edges[k]) & ((P < edges[k + 1]) if k < bins - 1 else (P <= edges[k + 1]))
        if m.any():
            out.append({"p_mean": float(P[m].mean()), "y_mean": float(Y[m].mean()), "n": int(m.sum())})
    return out


# ====================================================================== H-JUMPX-7 (give-back)


def h7(reps: int = 2000) -> dict:
    p = panel().filter((pl.col("window") == "WKND") & pl.col("band").is_in(["B2", "B3", "B4", "B5"]) & pl.col("gb").is_finite())
    res = {}
    for seg in SEGS:
        g = p.filter(pl.col("segment") == seg)
        gb, wk, up = g["gb"].to_numpy(), g["wk"].to_numpy(), g["btc_up"].to_numpy().astype(bool)
        bs = T.cluster_bootstrap(lambda d: float(np.median(d["gb"])), {"gb": gb}, wk, reps=reps, seed=3)
        def dmed(d):
            a, b = d["gb"][d["up"]], d["gb"][~d["up"]]
            return float(np.median(a) - np.median(b)) if len(a) and len(b) else float("nan")
        bd = T.cluster_bootstrap(dmed, {"gb": gb, "up": up}, wk, reps=reps, seed=5)
        from scipy import stats

        mw = stats.mannwhitneyu(gb[up], gb[~up], alternative="less") if up.any() and (~up).any() else None
        res[seg] = {"n": len(gb), "weeks": len(np.unique(wk)), "median": float(np.median(gb)),
                    "ci95": [float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))],
                    "btc_up": {"median_up": float(np.median(gb[up])) if up.any() else None,
                               "median_not": float(np.median(gb[~up])) if (~up).any() else None,
                               "diff": dmed({"gb": gb, "up": up}), "ci95": [float(np.nanquantile(bd, 0.025)), float(np.nanquantile(bd, 0.975))],
                               "p_lt_boot": float(np.nanmean(bd >= 0)), "mw_p_less_naive": float(mw.pvalue) if mw else None,
                               "n_up": int(up.sum())},
                    "by_band": {b: float(np.median(gb[g["band"].to_numpy() == b])) for b in ("B2", "B3", "B4", "B5")
                                if (g["band"].to_numpy() == b).any()}}
    inside = {s: 0.30 <= res[s]["ci95"][0] and res[s]["ci95"][1] <= 0.55 for s in SEGS}
    outside = {s: res[s]["ci95"][1] < 0.30 or res[s]["ci95"][0] > 0.55 for s in SEGS}
    is_v = "supports" if inside["llm_in_sample"] else "contradicts" if outside["llm_in_sample"] else "inconclusive"
    ho_v = "supports" if inside["clean_holdout"] and is_v == "supports" else "contradicts" if outside["clean_holdout"] else "inconclusive"
    return save("h7", {"tests": res, "verdict": {"llm_in_sample": is_v, "clean_holdout": ho_v}, "inside": inside,
                       "note": "contradicts = CI entirely outside [0.30, 0.55] (operational reading)"})


# ====================================================================== liquidations (collector, clean_holdout subset, descriptive)


def liq() -> dict:
    """Lake liquidations (collector since 2026-11-08; side = liquidated position). Long / short liquidation notional during
    the jump [00:00 UTC, t0] and over [t0, t0 + 24 h]; descriptive only (registered: not used in any test)."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    start = int(datetime(2026, 11, 9, tzinfo=UTC).timestamp() * 1000)
    p = panel(["symbol", "band", "window", "segment", "t0", "btc_up", "fp_5", "r_24", "mfe_24", "week"]).filter(pl.col("t0") >= start)
    lake = Lake()
    syms = sorted(p["symbol"].unique().to_list())
    lq = lake.read_asof("liquidations", datetime.now(UTC), symbols=syms, start=datetime(2026, 11, 8, tzinfo=UTC),
                        columns=["symbol", "event_ts", "side", "price", "size"])
    lq = lq.with_columns(ms=pl.col("event_ts").dt.epoch("ms"), usd=pl.col("price") * pl.col("size"))
    have = set(lq["symbol"].unique().to_list())
    rows = []
    by = {s: g.sort("ms") for (s,), g in lq.group_by("symbol")}
    for r in p.iter_rows(named=True):
        g = by.get(r["symbol"])
        if g is None:
            continue
        ms, usd, side = g["ms"].to_numpy(), g["usd"].to_numpy(), g["side"].to_numpy()
        d0 = (r["t0"] - J.M5) // J.DAY * J.DAY
        def tot(a, b, sd, ms=ms, usd=usd, side=side):
            m = (ms >= a) & (ms < b) & (side == sd)
            return float(usd[m].sum())
        rows.append({**r, "short_jump": tot(d0, r["t0"], "short"), "long_jump": tot(d0, r["t0"], "long"),
                     "short_24": tot(r["t0"], r["t0"] + J.DAY, "short"), "long_24": tot(r["t0"], r["t0"] + J.DAY, "long")})
    d = pl.DataFrame(rows)
    out = {"n_events_since_11_09": p.height, "n_with_collector_symbol": d.height, "symbols_in_collector": len(have & set(syms))}
    if d.height:
        d = d.with_columns(short_share=pl.col("short_jump") / (pl.col("short_jump") + pl.col("long_jump")))
        out["median_usd"] = {c: float(d[c].median()) for c in ("short_jump", "long_jump", "short_24", "long_24")}
        out["share_any_short_liq_in_jump"] = float((d["short_jump"] > 0).mean())
        q = d.filter((pl.col("short_jump") + pl.col("long_jump")) > 0)
        if q.height >= 10:
            med = float(q["short_share"].median())
            hi, lo = q.filter(pl.col("short_share") > med), q.filter(pl.col("short_share") <= med)
            def summ(x: pl.DataFrame) -> dict:
                fp, rm = x["fp_5"].mean(), x["r_24"].median()
                return {"n": x.height, "fp5": None if fp is None else float(fp), "r24_med_pct": None if rm is None else 100 * float(rm)}
            out["split_by_short_share"] = {"median_share": med, "hi": summ(hi), "lo": summ(lo)}
    return save("liq", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["desc", "h1", "h2", "h3", "h4", "h5", "h6", "h7", "liq", "all"])
    a = ap.parse_args()
    fns = {"desc": desc, "h1": h1, "h2": h2, "h3": h3, "h4": h4, "h5": h5, "h6": h6, "h7": h7, "liq": liq}
    todo = list(fns) if a.cmd == "all" else [a.cmd]
    for n in todo:
        r = fns[n]()
        print(n, json.dumps(r.get("verdict", {}), default=float))


if __name__ == "__main__":
    main()
