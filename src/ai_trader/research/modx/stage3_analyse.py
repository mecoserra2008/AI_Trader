"""MODX stage-3 analysis (H-MODX-71..74): intersection rule vs ridge-same-window and the stage-1/2 incumbents.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3_analyse [--record]
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

import numpy as np
import polars as pl

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage1_analyse as A
from ai_trader.research.modx import stage2_scale as SC
from ai_trader.research.modx import stage3 as S3

OUT = S3.OUT
THMM = {"crypto_4h": "S-THMM3-har", "tradfi_1d": "S-THMM2-har"}
COLS = ["sym", "row", "label_ms", "segment"]


def _cfgs(loss_filter):
    return [c for c in S3.CONFIGS if loss_filter(c[3])]


def load_cells(group: str, ids: list[str], col: str) -> pl.DataFrame:
    parts = []
    for cid in ids:
        for f in ("F1", "HO"):
            p = OUT / group / f / f"{cid}.parquet"
            if p.exists():
                parts.append(pl.read_parquet(p).select(*COLS, "y", pl.col(col).alias("v")).with_columns(pl.lit(cid).alias("model")))
    return pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()


def comparators(group: str, kind: str) -> pl.DataFrame:
    syms, fq = S3.GROUPS[group]
    parts = []
    if kind == "density":
        for s in syms:
            p = SC.OUT / f"{s}_{fq}_rows.parquet"
            x = pl.read_parquet(p).filter(pl.col("model").cast(pl.String).is_in(["HAR-t", THMM[group]]))
            parts.append(x.select(pl.col("sym").cast(pl.String), pl.col("row").cast(pl.Int64), "label_ms", pl.col("segment").cast(pl.String),
                                  pl.col("y").cast(pl.Float64), pl.col("ls").cast(pl.Float64).alias("v"), pl.col("model").cast(pl.String)))
    else:
        e = pl.read_parquet(D.OUT / "stage2" / "econ_cells.parquet").filter(pl.col("cell") == "LINSVM-rz")
        parts.append(e.select("sym", pl.col("row").cast(pl.Int64), "label_ms", "segment", pl.lit(None, dtype=pl.Float64).alias("y"),
                              pl.col("p_cal").cast(pl.Float64).alias("v"), pl.lit("LINSVM-rz").alias("model")))
    return pl.concat(parts, how="vertical_relaxed")


def base_rows(group: str, like: pl.DataFrame) -> pl.DataFrame:
    """BASE = up-share of the stage-3 fold's pooled training rows (W 24 rows), assigned to that fold's test rows."""
    P = S3.panel(group)
    out = []
    for f in ("F1", "HO"):
        R = S3.fold_rows(P, group, f, 24)
        b = float(np.mean(P["y"][R["train"]] > 0))
        seg = "llm_in_sample" if f == "F1" else "clean_holdout"
        x = like.filter(pl.col("segment") == seg).select(COLS).unique()
        out.append(x.with_columns(pl.lit(None, dtype=pl.Float64).alias("y"), pl.lit(b).alias("v"), pl.lit("BASE").alias("model")))
    return pl.concat(out, how="vertical_relaxed")


def analyse_target(group: str, kind: str) -> dict:
    dens = kind == "density"
    cfgs = _cfgs((lambda l: l != "focal") if dens else (lambda l: True))
    ids = [S3.cfg_id(c) for c in cfgs]
    col = "ls" if dens else "pup"
    df = load_cells(group, ids, col)
    ridge_ids = sorted({f"RIDGE-{c[1]}-{c[2]}" for c in cfgs})
    df = pl.concat([df, load_cells(group, ridge_ids, col)], how="vertical_relaxed")
    yref = df.select("sym", "row", "y").unique(["sym", "row"])
    comp = comparators(group, kind)
    if not dens:
        comp = pl.concat([comp, base_rows(group, df)], how="vertical_relaxed")
    comp = comp.drop("y").join(yref, on=["sym", "row"], how="inner").select(df.columns)
    df = pl.concat([df, comp], how="vertical_relaxed")
    if not dens:
        df = df.with_columns(((pl.col("v") - (pl.col("y") > 0).cast(pl.Float64)) ** 2).alias("v"))
    sign = 1.0 if dens else -1.0
    # rows common to every model (so every comparison uses identical rows)
    keys = df.group_by("sym", "row").agg(pl.col("model").n_unique().alias("k"))
    nmod = df["model"].n_unique()
    common = keys.filter(pl.col("k") == nmod).select("sym", "row")
    dropped = keys.height - common.height
    df = df.join(common, on=["sym", "row"], how="inner").rename({"v": "val"})
    inc = ["HAR-t", THMM[group]] if dens else ["BASE", "LINSVM-rz"]
    res = {"cells": {}, "rows_common": int(common.height), "rows_dropped_not_common": int(dropped)}
    for c in cfgs:
        cid = S3.cfg_id(c)
        comps = [f"RIDGE-{c[1]}-{c[2]}"] + inc
        res["cells"][cid] = {"arch": c[0], "vs": {k: A.compare(df, [cid], k, "val", sign)[cid] for k in comps}}
    # Holm within architecture, per comparator
    by_arch = defaultdict(list)
    for cid, r in res["cells"].items():
        by_arch[r["arch"]].append(cid)
    passing, all_worse = [], True
    worse_ref = "HAR-t" if dens else "BASE"
    for arch, cl in by_arch.items():
        # the ridge comparator differs per cell (window / scaling): Holm over the architecture's cells per comparator ROLE
        for role in ["RIDGE"] + inc:
            pv = {}
            for c in cl:
                key = [x for x in res["cells"][c]["vs"] if x.startswith("RIDGE")][0] if role == "RIDGE" else role
                pv[c] = res["cells"][c]["vs"][key]["llm_in_sample"].get("p_gt0", 1.0)
            for c, p in H.holm(pv).items():
                res["cells"][c].setdefault("holm_is", {})[role] = p
            pn = {c: res["cells"][c]["vs"][worse_ref]["llm_in_sample"].get("p_lt0", 1.0) for c in cl} if role == worse_ref else None
            if pn is not None:
                for c, p in H.holm(pn).items():
                    res["cells"][c]["holm_worse_than_" + worse_ref] = p
        for c in cl:
            r = res["cells"][c]
            is_pass = all(p < 0.05 for p in r["holm_is"].values())
            ho = {k: v["clean_holdout"] for k, v in r["vs"].items()}
            ho_pos = all(v.get("n", 0) and v.get("mean", -1) > 0 for v in ho.values())
            # strongest comparator in HO = the one the cell beats by the least (smallest mean differential)
            strongest = min(ho, key=lambda k: ho[k].get("mean", np.inf)) if ho else None
            ho_pass = ho_pos and strongest is not None and ho[strongest].get("p_gt0", 1) < 0.05
            r.update({"is_pass": is_pass, "ho_pass": bool(ho_pass), "ho_strongest": strongest})
            if is_pass and ho_pass:
                passing.append(c)
            worse = r["vs"][worse_ref]["llm_in_sample"].get("mean", 0) < 0 and r.get("holm_worse_than_" + worse_ref, 1) < 0.05
            if not worse:
                all_worse = False
    res["supporting"] = passing
    res["is_pass"] = [c for c, r in res["cells"].items() if r["is_pass"]]
    res["verdict"] = "supports" if passing else ("contradicts" if all_worse else "inconclusive")
    # seed dispersion (per-seed mean score on IS rows)
    disp = {}
    for c in cfgs:
        cid = S3.cfg_id(c)
        p = OUT / group / "F1" / f"{cid}.parquet"
        if p.exists():
            x = pl.read_parquet(p)
            if dens and "ls_s1" in x.columns:
                disp[cid] = [float(x[f"ls_s{k}"].mean()) for k in (1, 2, 3)]
            elif not dens:
                ys = (x["y"] > 0).cast(pl.Float64)
                disp[cid] = [float(((x[f"pup_s{k}"] - ys) ** 2).mean()) for k in (1, 2, 3)]
    res["seed_scores_is"] = disp
    return res


def epochs() -> dict:
    out = {"fits": []}
    for p in OUT.glob("*/*/*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        arch, W, sc, loss = j["cfg"].split("-")
        for f in j["fits"]:
            out["fits"].append({"group": j["group"], "fold": j["fold"], "arch": arch, "W": int(W), "loss": loss, "best_epoch": f["best_epoch"],
                                "epochs": f["epochs"], "n_params": f["n_params"], "secs": f["secs"]})
    fits = out["fits"]
    summ = {}
    for seg, fold in (("llm_in_sample", "F1"), ("clean_holdout", "HO")):
        be = np.array([f["best_epoch"] for f in fits if f["fold"] == fold])
        sh = float(np.mean(be == 1)) if len(be) else None
        summ[seg] = {"n_fits": int(len(be)), "share_best1": sh, "hist": np.bincount(be, minlength=16).tolist() if len(be) else [],
                     "verdict": None if sh is None else ("supports" if sh < 0.5 else ("contradicts" if sh >= 0.8 else "inconclusive"))}
    by = defaultdict(list)
    for f in fits:
        by[f"{f['arch']}|{f['loss']}"].append(f["best_epoch"])
    summ["by_arch_loss"] = {k: {"n": len(v), "median_best": float(np.median(v)), "share_best1": float(np.mean(np.array(v) == 1)),
                                "share_hit_max": float(np.mean(np.array(v) == S3.MAX_EP))} for k, v in sorted(by.items())}
    summ["params"] = {f"{f['arch']}-{f['W']}": f["n_params"] for f in fits}
    summ["secs_total"] = float(sum(f["secs"] for f in fits))
    return summ


def _f(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def tables(o: dict) -> str:
    L = ["# MODX stage 3 tables (generated by ai_trader.research.modx.stage3_analyse)", ""]
    for key, r in o["targets"].items():
        L += [f"## {key} - verdict {r['verdict']}; IS-pass {r['is_pass']}; supporting {r['supporting']}; common rows {r['rows_common']} (dropped {r['rows_dropped_not_common']})", "",
              "| cell | comparator | IS mean | IS t | IS Holm p (arch) | HO mean | HO t | HO p |", "|---|---|---|---|---|---|---|---|"]
        for cid, c in r["cells"].items():
            for k, v in c["vs"].items():
                role = "RIDGE" if k.startswith("RIDGE") else k
                a, b = v["llm_in_sample"], v["clean_holdout"]
                L.append(f"| {cid} | {k} | {_f(a.get('mean'), 5)} | {_f(a.get('t'), 2)} | {_f(c.get('holm_is', {}).get(role), 3)} | {_f(b.get('mean'), 5)} | {_f(b.get('t'), 2)} | {_f(b.get('p_gt0'), 3)} |")
        L += ["", "seed scores (IS mean per seed): " + "; ".join(f"{k}: {[round(x, 4) for x in v]}" for k, v in r["seed_scores_is"].items()), ""]
    e = o["epochs"]
    L += ["## best-epoch diagnostic (H-MODX-74)", "", f"IS fits {e['llm_in_sample']}", "", f"HO fits {e['clean_holdout']}", "",
          "| arch / loss | fits | median best epoch | share best = 1 | share best = max (15) |", "|---|---|---|---|---|"]
    for k, v in e["by_arch_loss"].items():
        L.append(f"| {k} | {v['n']} | {v['median_best']:.1f} | {v['share_best1']:.2f} | {v['share_hit_max']:.2f} |")
    L += ["", f"parameters: {e['params']}", f"total training seconds: {e['secs_total']:.0f}", ""]
    return "\n".join(L)


def analyse(record: bool = False) -> dict:
    o = {"targets": {"crypto_4h:density": analyse_target("crypto_4h", "density"),
                     "tradfi_1d:density": analyse_target("tradfi_1d", "density"),
                     "crypto_4h:sign": analyse_target("crypto_4h", "sign")},
         "epochs": epochs()}
    (OUT / "results.json").write_text(json.dumps(o, indent=1, default=float), encoding="utf-8")
    (D.ROOT / "research" / "reports" / "modx_stage3_tables_2026-12-22.md").write_text(tables(json.loads(json.dumps(o, default=float))), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        data = "data/research/modx/stage3 (predictions per config / fold); comparators stage-2 rows"
        for hid, key in (("H-MODX-71", "crypto_4h:density"), ("H-MODX-72", "tradfi_1d:density"), ("H-MODX-73", "crypto_4h:sign")):
            r = o["targets"][key]
            for seg in ("llm_in_sample", "clean_holdout"):
                if seg == "llm_in_sample":
                    v = "supports" if r["is_pass"] else ("contradicts" if r["verdict"] == "contradicts" else "inconclusive")
                else:
                    v = r["verdict"]
                cells = {cid: {"is_pass": c["is_pass"], "ho_pass": c["ho_pass"], "holm_is": c.get("holm_is"),
                               "vs": {k: {kk: vv[seg].get(kk) for kk in ("n", "mean", "t", "p_gt0")} for k, vv in c["vs"].items()}}
                         for cid, c in r["cells"].items()}
                rec(hid, seg, v, {"target": key, "hypothesis_verdict": r["verdict"], "supporting": r["supporting"], "is_pass": r["is_pass"],
                                  "cells": cells, "rows_common": r["rows_common"]}, data=data, note="intersection rule; 3 seeds averaged per config")
        for seg in ("llm_in_sample", "clean_holdout"):
            e = o["epochs"][seg]
            rec("H-MODX-74", seg, e["verdict"] or "inconclusive", {**e, "by_arch_loss": o["epochs"]["by_arch_loss"]}, data=data,
                note="share of fits whose restored best epoch is 1")
    return o


if __name__ == "__main__":
    r = analyse(record="--record" in sys.argv)
    for k, v in r["targets"].items():
        print(k, v["verdict"], "IS", v["is_pass"], "SUP", v["supporting"])
    print({k: v for k, v in r["epochs"].items() if k in ("llm_in_sample", "clean_holdout")})
