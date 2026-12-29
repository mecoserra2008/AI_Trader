"""H-FCAP-1: walk-forward onset logits, BASE (own funding state) vs FULL (+ flow / price / age), with the registered
sensitivities. Block FCAP (00a45f7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name fcap_f1 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcap.fcap1
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

from ai_trader.research.fcap import common as C

BASE = ["e1", "abs_e1", "e3", "abs_e3", "de", "pct90", "n_ext", "max30"]
EXTRA = ["dturn", "doi", "doi_na", "r7", "abs_r7", "dd30", "ru30", "lage", "lage_cens"]
FULL = BASE + EXTRA


def frame(P: pl.DataFrame, thr_tag: str = "30", target: str = "y") -> pl.DataFrame:
    """Eligible rows for a threshold: no extreme day at that threshold in D-7 .. D-1."""
    return (P.filter(pl.col(f"ext7_{thr_tag}") == 0)
            .with_columns(pl.col(f"n_ext_{thr_tag}").alias("n_ext"), pl.col(f"{target}_{thr_tag}").alias("y"))
            .select("sym", "D", "lake23", "y", *[c for c in FULL if c != "n_ext"], "n_ext")
            .sort("D", "sym"))


def _prep(X: np.ndarray, tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    mu, sd = Xi[tr].mean(0), Xi[tr].std(0)
    sd[sd == 0] = 1.0
    return Xi, mu, sd


def walk(F: pl.DataFrame, cols_b=BASE, cols_f=FULL) -> dict:
    from sklearn.linear_model import LogisticRegression

    D = F["D"].to_numpy()
    y = F["y"].to_numpy().astype(float)
    seg = C.seg_day(D)
    XB = F.select(cols_b).cast(pl.Float64).to_numpy()
    XF = F.select(cols_f).cast(pl.Float64).to_numpy()
    pb, pf = np.full(len(y), np.nan), np.full(len(y), np.nan)
    coefs = []
    R = C.REFITS_D + [C.HO1_D + 1]
    for r0, r1 in zip(R[:-1], R[1:]):
        tr = D + C.H_D <= r0
        te = (D >= r0) & (D < r1) & (seg != "")
        if te.sum() == 0 or y[tr].sum() < 5:
            continue
        out = []
        for X, p in ((XB, pb), (XF, pf)):
            Xi, mu, sd = _prep(X, tr)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lr = LogisticRegression(C=1.0, max_iter=3000).fit((Xi[tr] - mu) / sd, y[tr])
            p[te] = lr.predict_proba((Xi[te] - mu) / sd)[:, 1]
            out.append([float(c) for c in lr.coef_[0]])
        coefs.append({"R": int(r0), "n_train": int(tr.sum()), "events_train": int(y[tr].sum()), "base": out[0], "full": out[1]})
    ok = np.isfinite(pb) & np.isfinite(pf)
    llb, llf = C.logloss(y, np.where(ok, pb, 0.5)), C.logloss(y, np.where(ok, pf, 0.5))
    res = {"coefs": coefs, "features_base": list(cols_b), "features_full": list(cols_f)}
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = ok & (seg == lab)
        g = pl.DataFrame({"D": D[m], "d": (llb - llf)[m]}).group_by("D").agg(pl.col("d").mean()).sort("D")
        dmr = C.dm(g["d"].to_numpy(), 7)
        o = {"dm": dmr, "origins": int(g.height), "coin_origins": int(m.sum()), "events": int(y[m].sum()), "base_rate": float(y[m].mean()) if m.any() else None,
             "ll_base": float(llb[m].mean()) if m.any() else None, "ll_full": float(llf[m].mean()) if m.any() else None,
             "brier_base": float(np.mean((pb[m] - y[m]) ** 2)) if m.any() else None, "brier_full": float(np.mean((pf[m] - y[m]) ** 2)) if m.any() else None,
             "perps": int(F.filter(pl.Series(m))["sym"].n_unique()) if m.any() else 0}
        if m.any() and 0 < y[m].sum() < m.sum():
            o["delong"] = C.delong(y[m].astype(bool), pf[m], pb[m])
            o["rel_full"] = C.reliability(y[m], pf[m])
            o["rel_base"] = C.reliability(y[m], pb[m])
        res[nm] = o
    return res


VARIANTS = {"primary": ("30", "y", None), "thr_0.15": ("15", "y", None), "thr_0.60": ("60", "y", None), "lake23_only": ("30", "y", True),
            "broad_only": ("30", "y", False), "positive_onsets": ("30", "ypos", None), "negative_onsets": ("30", "yneg", None)}


def run_variant(name: str) -> dict:
    """One variant per process (bounded memory): reads only the columns it needs."""
    tag, target, lake = VARIANTS[name]
    need = ["sym", "D", "lake23", f"ext7_{tag}", f"n_ext_{tag}", f"{target}_{tag}"] + [c for c in FULL if c != "n_ext"]
    P = pl.read_parquet(C.out("panel.parquet"), columns=need)
    F = frame(P, tag, target)
    del P
    if lake is not None:
        F = F.filter(pl.col("lake23") == lake)
    r = walk(F)
    C.save(f"fcap1_{name}.json", r)
    return r


def merge() -> dict:
    res = {"primary": C.load("fcap1_primary.json"), "sensitivities": {k: C.load(f"fcap1_{k}.json") for k in VARIANTS if k != "primary"}}
    C.save("fcap1.json", res)
    return res


def run() -> dict:
    for k in VARIANTS:
        run_variant(k)
    return merge()


if __name__ == "__main__":
    import json

    import sys

    if len(sys.argv) > 1 and sys.argv[1] != "merge":
        run_variant(sys.argv[1])
        raise SystemExit(0)
    r = merge()

    def short(x):
        return {s: {"mean_d": x[s]["dm"]["mean_d"], "t_hln": x[s]["dm"]["t_hln"], "p_gt": x[s]["dm"]["p_gt"], "events": x[s]["events"],
                    "coin_origins": x[s]["coin_origins"], "auc": (x[s].get("delong") or {}).get("auc1"), "auc_b": (x[s].get("delong") or {}).get("auc2")}
                for s in ("llm_in_sample", "clean_holdout")}

    print(json.dumps(C.jsonable({"primary": short(r["primary"]), **{k: short(v) for k, v in r["sensitivities"].items()}}), indent=1))
