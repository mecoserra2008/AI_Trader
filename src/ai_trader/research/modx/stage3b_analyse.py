"""MODX stage 3b robustness analysis (H-MODX-81..84) + recording of the decision tests (H-MODX-85..87).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3b_analyse [--record]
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
from ai_trader.research.modx import stage2_scale as SC
from ai_trader.research.modx import stage3 as S3
from ai_trader.research.modx import stage3b as B
from ai_trader.research.modx import stage3b_cmp as CMP
from ai_trader.research.modx.stage2_analyse import compare_h

ARCHS = ("LSTM", "GRU", "TCN", "TRF", "DLINEAR", "NLINEAR", "PATCHTST", "NBEATS")
WS = ((96, "gz"), (336, "revin"))
F1_END = int(S3.F1["crypto_4h"][0].timestamp() * 1000)
COLS = ["sym", "row", "label_ms", "segment"]


def _cell(name: str) -> pl.DataFrame | None:
    parts = [pl.read_parquet(B.OUT / f / f"{name}.parquet").select(*COLS, pl.col("ls").alias("val")) for f in ("F1", "HO")
             if (B.OUT / f / f"{name}.parquet").exists()]
    return pl.concat(parts).with_columns(pl.lit(name).alias("model")) if parts else None


def comparators(h: int) -> pl.DataFrame:
    dz = CMP.densities(h, {"F1": F1_END, "HO": H.CUTOFF_MS})
    dz = dz.filter(((pl.col("fold") == "F1") & (pl.col("label_ms") >= F1_END) & (pl.col("label_ms") < H.CUTOFF_MS))
                   | ((pl.col("fold") == "HO") & (pl.col("label_ms") >= H.CUTOFF_MS) & (pl.col("label_ms") < np.iinfo(np.int64).max)))
    out = [dz.select("sym", "row", "label_ms", pl.when(pl.col("label_ms") < H.CUTOFF_MS).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("segment"),
                     pl.col("ls").alias("val"), "model")]
    if h == 1:
        for s in D.CRYPTO:
            x = pl.read_parquet(SC.OUT / f"{s}_4h_rows.parquet").filter(pl.col("model").cast(pl.String).is_in(["HAR-t", "S-THMM3-har"]))
            out.append(x.select(pl.col("sym").cast(pl.String), pl.col("row").cast(pl.Int64), "label_ms", pl.col("segment").cast(pl.String),
                                pl.col("ls").cast(pl.Float64).alias("val"), pl.col("model").cast(pl.String)))
        for W, sc in WS:
            for f in ("F1", "HO"):
                p = S3.OUT / "crypto_4h" / f / f"RIDGE-{W}-{sc}.parquet"
                out.append(pl.read_parquet(p).select(*COLS, pl.col("ls").alias("val")).with_columns(pl.lit(f"RIDGE-{W}-{sc}").alias("model")))
    return pl.concat(out, how="vertical_relaxed")


def intersection(df: pl.DataFrame, cells: dict[str, list[str]], groups: dict[str, list[str]], horizon: int, worse_ref: str) -> dict:
    """cells: cell -> comparators; groups: Holm group -> cells. Comparison rows = rows common to every model used."""
    used = set(cells) | {c for v in cells.values() for c in v}
    df = df.filter(pl.col("model").is_in(list(used)))
    k = df.group_by("sym", "row").agg(pl.col("model").n_unique().alias("k"))
    common = k.filter(pl.col("k") == len(used)).select("sym", "row")
    df = df.join(common, on=["sym", "row"])
    res = {"cells": {}, "rows_common": int(common.height), "models": sorted(used)}
    for c, comps in cells.items():
        res["cells"][c] = {"vs": {k_: compare_h(df, [c], k_, "val", 1.0, horizon)[c] for k_ in comps}}
    passing, all_worse = [], True
    for g, cl in groups.items():
        roles = range(len(cells[cl[0]]))
        for j in roles:
            pv = {c: res["cells"][c]["vs"][cells[c][j]]["llm_in_sample"].get("p_gt0", 1.0) for c in cl}
            for c, p in H.holm(pv).items():
                res["cells"][c].setdefault("holm_is", {})[cells[c][j]] = p
        pn = H.holm({c: res["cells"][c]["vs"][worse_ref]["llm_in_sample"].get("p_lt0", 1.0) for c in cl if worse_ref in res["cells"][c]["vs"]})
        for c in cl:
            r = res["cells"][c]
            r["is_pass"] = all(p < 0.05 for p in r["holm_is"].values())
            ho = {k_: v["clean_holdout"] for k_, v in r["vs"].items()}
            pos = all(v.get("n", 0) and v.get("mean", -1) > 0 for v in ho.values())
            weakest = min(ho, key=lambda k_: ho[k_].get("mean", np.inf))
            r["ho_pass"] = bool(pos and ho[weakest].get("p_gt0", 1) < 0.05)
            r["ho_weakest"] = weakest
            if r["is_pass"] and r["ho_pass"]:
                passing.append(c)
            if worse_ref not in r["vs"] or not (r["vs"][worse_ref]["llm_in_sample"].get("mean", 0) < 0 and pn[c] < 0.05):
                all_worse = False
    res["supporting"], res["is_pass"] = passing, [c for c, r in res["cells"].items() if r["is_pass"]]
    res["verdict"] = "supports" if passing else ("contradicts" if all_worse else "inconclusive")
    return res


def epochs(names: list[str]) -> dict:
    out = {}
    for n in names:
        fits = []
        for f in ("F1", "HO"):
            p = B.OUT / f / f"{n}.json"
            if p.exists():
                fits += json.loads(p.read_text(encoding="utf-8"))["fits"]
        be = [x["best_epoch"] for x in fits if "best_epoch" in x]
        if be:
            out[n] = {"best_epochs": be, "epochs": [x["epochs"] for x in fits], "n_params": fits[0].get("n_params"),
                      "secs": float(sum(x["secs"] for x in fits))}
    return out


def analyse(record: bool = False) -> dict:
    c4 = comparators(1)
    nn4 = {f"{a}-{W}-{sc}-tnll-h1-e40": (W, sc) for a in ARCHS for W, sc in WS}
    lint4 = {f"LINT-{W}-{sc}-h1": (W, sc) for W, sc in WS}
    frames = [c4] + [x for x in (_cell(n) for n in list(nn4) + list(lint4)) if x is not None]
    df4 = pl.concat(frames, how="vertical_relaxed")
    present = set(df4["model"].unique().to_list())
    base = ["HAR-t", "S-THMM3-har", "RVX-M0", "RVX-M2", "ACFR-V2g2"]
    o = {}
    cells81 = {n: [f"RIDGE-{W}-{sc}"] + base for n, (W, sc) in lint4.items() if n in present}
    o["H-MODX-81"] = intersection(df4, cells81, {"LINT": list(cells81)}, 1, "RVX-M0") if cells81 else None
    cells82 = {n: [f"LINT-{W}-{sc}-h1"] for n, (W, sc) in nn4.items() if n.startswith("NLINEAR") and n in present and f"LINT-{W}-{sc}-h1" in present}
    o["H-MODX-82"] = intersection(df4, cells82, {"NLINEAR": list(cells82)}, 1, list(cells82.values())[0][0]) if cells82 else None
    if o["H-MODX-82"]:                                 # its own rule: >= 1 window Holm < 0.05 IS and HO mean > 0, p < 0.05
        r = o["H-MODX-82"]
        sup = [c for c, x in r["cells"].items() if x["is_pass"] and x["ho_pass"]]
        con = all(x["vs"][cells82[c][0]]["llm_in_sample"].get("mean", 0) < 0 and
                  H.holm({cc: r["cells"][cc]["vs"][cells82[cc][0]]["llm_in_sample"].get("p_lt0", 1.0) for cc in r["cells"]})[c] < 0.05
                  for c, x in r["cells"].items())
        r["verdict"] = "supports" if sup else ("contradicts" if con and len(r["cells"]) == 2 else "inconclusive")
    cells83 = {n: [f"RIDGE-{W}-{sc}"] + base + [f"LINT-{W}-{sc}-h1"] for n, (W, sc) in nn4.items() if n in present}
    groups83 = defaultdict(list)
    for n in cells83:
        groups83[n.split("-")[0]].append(n)
    o["H-MODX-83"] = intersection(df4, cells83, dict(groups83), 1, "RVX-M0") if cells83 else None
    del df4
    c24 = comparators(6)
    n24 = ["LINT-96-gz-h6", "NLINEAR-96-gz-tnll-h6-e40"]
    df24 = pl.concat([c24] + [x for x in (_cell(n) for n in n24) if x is not None], how="vertical_relaxed")
    cells84 = {n: ["ACFR-V2g2", "RVX-M0", "RVX-M2"] for n in n24 if n in set(df24["model"].unique().to_list())}
    o["H-MODX-84"] = intersection(df24, cells84, {"H24": list(cells84)}, 6, "ACFR-V2g2") if cells84 else None
    o["epochs"] = epochs(list(nn4) + ["NLINEAR-96-gz-tnll-h6-e40"])
    o["lint_logs"] = {f"{n}:{f}": json.loads((B.OUT / f / f"{n}.json").read_text(encoding="utf-8"))["fits"] for n in list(lint4) + ["LINT-96-gz-h6"]
                      for f in ("F1", "HO") if (B.OUT / f / f"{n}.json").exists()}
    B.OUT.mkdir(parents=True, exist_ok=True)
    (B.OUT / "results.json").write_text(json.dumps(o, indent=1, default=float), encoding="utf-8")
    (D.ROOT / "research" / "reports" / "modx_stage3b_tables_2026-12-22.md").write_text(tables(o), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec
        from ai_trader.research.modx import stage3b_use as U

        data = "data/research/modx/stage3b (cells per fold); comparators RVX pred_4/pred_24, ACFR p3, stage-2 / stage-3 rows"
        for hid in ("H-MODX-81", "H-MODX-82", "H-MODX-83", "H-MODX-84"):
            r = o[hid]
            if r is None:
                continue
            for seg in ("llm_in_sample", "clean_holdout"):
                v = ("supports" if r["is_pass"] else ("contradicts" if r["verdict"] == "contradicts" else "inconclusive")) if seg == "llm_in_sample" else r["verdict"]
                cells = {c: {"is_pass": x["is_pass"], "ho_pass": x["ho_pass"], "holm_is": x.get("holm_is"),
                             "vs": {k: {kk: vv[seg].get(kk) for kk in ("n", "mean", "t", "p_gt0")} for k, vv in x["vs"].items()}} for c, x in r["cells"].items()}
                rec(hid, seg, v, {"hypothesis_verdict": r["verdict"], "supporting": r["supporting"], "is_pass": r["is_pass"], "cells": cells,
                                  "rows_common": r["rows_common"]}, data=data, note="MODX stage 3b intersection rule")
        U.run(record=True)
    return o


def _f(x, nd=5):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def tables(o: dict) -> str:
    L = ["# MODX stage 3b tables (generated by ai_trader.research.modx.stage3b_analyse)", ""]
    for hid in ("H-MODX-81", "H-MODX-82", "H-MODX-83", "H-MODX-84"):
        r = o.get(hid)
        if not r:
            continue
        L += [f"## {hid} - verdict {r['verdict']}; IS-pass {r['is_pass']}; supporting {r['supporting']}; common rows {r['rows_common']}", "",
              "| cell | comparator | IS mean | IS t | IS Holm p | HO mean | HO t | HO p |", "|---|---|---|---|---|---|---|---|"]
        for c, x in r["cells"].items():
            for k, v in x["vs"].items():
                a, b = v["llm_in_sample"], v["clean_holdout"]
                L.append(f"| {c} | {k} | {_f(a.get('mean'))} | {_f(a.get('t'), 2)} | {_f(x.get('holm_is', {}).get(k), 3)} | {_f(b.get('mean'))} | {_f(b.get('t'), 2)} | {_f(b.get('p_gt0'), 3)} |")
        L.append("")
    L += ["## training", "", "| cell | best epochs (F1 s1-3, HO s1-3) | epochs run | params | secs |", "|---|---|---|---|---|"]
    for n, e in o["epochs"].items():
        L.append(f"| {n} | {e['best_epochs']} | {e['epochs']} | {e['n_params']} | {e['secs']:.0f} |")
    L += ["", "LIN-T penalty search: " + json.dumps({k: [(x['lambda'], round(x['val_ll'], 5), x['converged']) for x in v] for k, v in o["lint_logs"].items()}), ""]
    return "\n".join(L)


if __name__ == "__main__":
    r = analyse(record="--record" in sys.argv)
    for k in ("H-MODX-81", "H-MODX-82", "H-MODX-83", "H-MODX-84"):
        if r[k]:
            print(k, r[k]["verdict"], "IS", r[k]["is_pass"], "SUP", r[k]["supporting"], "rows", r[k]["rows_common"])
