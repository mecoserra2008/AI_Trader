"""MODX stage 2 analysis (H-MODX-21..31): scale models vs HAR-t and stage-1 comparators, classifier grid vs BASE /
linear reference, stacking, transforms, gates on the 15 new symbols. Writes data/research/modx/stage2/results.json and
research/reports/modx_stage2_tables_2026-12-22.md; --record appends result rows (registered ids only)."""

from __future__ import annotations

import gc
import json
import math
import pickle
import sys

import numpy as np
import polars as pl

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage1 as S
from ai_trader.research.modx import stage1_analyse as A
from ai_trader.research.modx import stage2_clf as C
from ai_trader.research.modx import stage2_gate as G
from ai_trader.research.modx import stage2_scale as SC

OUT = D.OUT / "stage2"
GROUPS = ("crypto_4h", "crypto_1d", "tradfi_1d")
SCALE_V = [v.vid for v in SC.variants()]
ST1_CMP = ("R-HMM-T2-z", "R-HMM-T3-z", "K-LL-z-mle", "K-TVB2-z-mle")
CELLS = [c[0] for c in C.cells()]
DAY = 86_400_000


def _keys(group):
    fq = "4h" if group == "crypto_4h" else "1d"
    syms = D.TRADFI if group == "tradfi_1d" else D.CRYPTO
    return [(s, fq) for s in syms]


def _scan(p, cols_cast):
    return pl.scan_parquet(p).select(cols_cast).collect()


def compare_h(df: pl.DataFrame, models: list[str], ref: str, col: str, sign: float, horizon: int = 1) -> dict:
    out = {}
    for m in models:
        if m == ref:
            continue
        pdf = A.pooled_diff(df, m, ref, col, sign)
        out[m] = {seg: (H.diebold_mariano(pdf.filter(pl.col("segment") == seg)["d"].to_numpy(), horizon=horizon)
                        if pdf.filter(pl.col("segment") == seg).height else {"n": 0}) for seg in ("llm_in_sample", "clean_holdout")}
    return out


def rule_any(cmp: dict, cells: list[str], families: dict[str, list[str]]) -> dict:
    """Stage-1 rule: Holm within each family on IS p_gt0; supports iff a Holm-passing cell has HO mean > 0, p < 0.05."""
    hp_all, hn_all, sup, all_neg = {}, {}, [], True
    for fam, fc in families.items():
        fc = [c for c in fc if c in cmp]
        hp = H.holm({c: cmp[c]["llm_in_sample"].get("p_gt0", float("nan")) for c in fc})
        hn = H.holm({c: cmp[c]["llm_in_sample"].get("p_lt0", float("nan")) for c in fc})
        hp_all.update(hp)
        hn_all.update(hn)
        for c in fc:
            ho = cmp[c]["clean_holdout"]
            if hp[c] < 0.05 and ho.get("n", 0) and ho.get("mean", -1) > 0 and ho.get("p_gt0", 1) < 0.05:
                sup.append(c)
            if not (cmp[c]["llm_in_sample"].get("mean", 0) < 0 and hn[c] < 0.05):
                all_neg = False
    is_pass = [c for c, p in hp_all.items() if p < 0.05]
    vd = "supports" if sup else ("contradicts" if all_neg and hp_all else "inconclusive")
    return {"verdict": vd, "supporting": sup, "is_pass": is_pass, "holm_p_gt0": hp_all, "holm_p_lt0": hn_all}


def pairs_rule(pairs: dict, need_sup: int, need_con: int, ho_sig_share: float = 0.0) -> dict:
    p_pos = {k: v["llm_in_sample"].get("p_gt0", 1.0) for k, v in pairs.items() if v}
    p_neg = {k: v["llm_in_sample"].get("p_lt0", 1.0) for k, v in pairs.items() if v}
    hp, hn = H.holm(p_pos), H.holm(p_neg)
    win = [k for k in hp if hp[k] < 0.05 and pairs[k]["clean_holdout"].get("mean", -1) > 0]
    lose = [k for k in hn if hn[k] < 0.05]
    vd = "supports" if len(win) >= need_sup else ("contradicts" if len(lose) >= need_con else "inconclusive")
    return {"verdict": vd, "wins": win, "losses": lose, "holm_p_gt0": hp, "holm_p_lt0": hn, "n_pairs": len(p_pos)}


# ====================================================================================================== scale
def load_scale(group):
    cols = [pl.col("sym").cast(pl.String), pl.col("fold").cast(pl.String), pl.col("segment").cast(pl.String),
            pl.col("model").cast(pl.String), pl.col("row").cast(pl.Int32), "label_ms", pl.col("y").cast(pl.Float32),
            pl.col("ys").cast(pl.Float32), pl.col("ls").cast(pl.Float32), pl.col("pup").cast(pl.Float32), pl.col("pit").cast(pl.Float32)]
    parts = []
    for s, fq in _keys(group):
        p2 = SC.OUT / f"{s}_{fq}_rows.parquet"
        p1 = S.OUT / f"{s}_{fq}_rows.parquet"
        if p2.exists():
            parts.append(_scan(p2, cols))
        if p1.exists():
            parts.append(_scan(p1, cols).filter(pl.col("model").is_in(list(ST1_CMP))))
    return pl.concat(parts) if parts else pl.DataFrame()


def scale_res(group):
    res = {}
    for s, fq in _keys(group):
        p = SC.OUT / f"{s}_{fq}.pkl"
        if p.exists():
            with open(p, "rb") as fh:
                res[f"{s}_{fq}"] = pickle.load(fh)
    return res


def analyse_scale() -> dict:
    out = {}
    for g in GROUPS:
        dg = load_scale(g)
        if dg.height == 0:
            continue
        present = [v for v in SCALE_V if dg.filter(pl.col("model") == v).height]
        gr = {"vs_har": compare_h(dg, present + list(ST1_CMP) + ["CLIM-t"], "HAR-t", "ls", 1.0),
              "vs_clim": compare_h(dg, present + ["HAR-t"], "CLIM-t", "ls", 1.0)}
        gr["h21"] = rule_any(gr["vs_har"], present, {"S": present})
        gr["p22"] = {f"{a}>{b}": compare_h(dg, [a], b, "ls", 1.0).get(a) for a, b in (("K-LL-z-t", "K-LL-z-mle"), ("K-TVB2-z-t", "K-TVB2-z-mle"))
                     if a in present}
        gr["p23"] = {f"{a}>{b}": compare_h(dg, [a], b, "ls", 1.0).get(a) for a, b in (("S-THMM2-har", "R-HMM-T2-z"), ("S-THMM3-har", "R-HMM-T3-z"))
                     if a in present}
        gr["p24"] = compare_h(dg, ["S-STICKY-T2-z"], "R-HMM-T2-z", "ls", 1.0).get("S-STICKY-T2-z") if "S-STICKY-T2-z" in present else None
        res = scale_res(g)
        diag = {}
        for key, r in res.items():
            for vid, fits in r["info"]["models"].items():
                for f in fits:
                    dd = diag.setdefault(vid, {"dur_min": [], "errors": [], "nu": [], "restart": [], "conv": []})
                    if "error" in f:
                        dd["errors"].append(f"{key}/{f['fold']}: {f['error'][:100]}")
                        continue
                    if f.get("durations"):
                        dd["dur_min"].append(min(x for x in f["durations"] if x is not None))
                    if f.get("start_llfs"):
                        sl = [x for x in f["start_llfs"] if x is not None]
                        dd["restart"].append(max(sl) - sl[0])
                    if f.get("nu") is not None:
                        dd["nu"].append(f["nu"] if not isinstance(f["nu"], list) else min(x for x in f["nu"] if x is not None))
                    dd["conv"].append(bool(f.get("converged", True)))
        gr["diag"] = {k: {"fits": len(v["conv"]), "errors": len(v["errors"]), "error_examples": v["errors"][:3],
                          "min_duration_median": float(np.median(v["dur_min"])) if v["dur_min"] else None,
                          "restart_gain_gt1_share": float(np.mean(np.array(v["restart"]) > 1)) if v["restart"] else None,
                          "nu_median": float(np.median(v["nu"])) if v["nu"] else None,
                          "conv_share": float(np.mean(v["conv"])) if v["conv"] else None} for k, v in diag.items()}
        gr["calib"] = {m: A.calib(dg, m) for m in present + ["HAR-t", "CLIM-t"]}
        gr["rows"] = {seg: int(dg.filter((pl.col("model") == "HAR-t") & (pl.col("segment") == seg)).height) for seg in ("llm_in_sample", "clean_holdout")}
        out[g] = gr
        del dg
        gc.collect()
    p22 = {f"{g}:{k}": v for g, gr in out.items() for k, v in gr["p22"].items()}
    p23 = {f"{g}:{k}": v for g, gr in out.items() for k, v in gr["p23"].items()}
    h24 = {}
    for g, gr in out.items():
        dur = gr["diag"].get("S-STICKY-T2-z", {}).get("min_duration_median")
        c = gr["p24"] or {}
        a, b = c.get("llm_in_sample", {}), c.get("clean_holdout", {})
        ok = dur is not None and dur >= 20 and a.get("p_lt0", 0) >= 0.05
        h24[g] = {"min_duration_median": dur, "is": a, "ho": b, "ok_is": ok, "ok_ho": b.get("p_lt0", 0) >= 0.05,
                  "worse_is": a.get("p_lt0", 1) < 0.05}
    n_ok = sum(v["ok_is"] and v["ok_ho"] for v in h24.values())
    n_worse = sum(v["worse_is"] for v in h24.values())
    return {"groups": out, "h22": pairs_rule(p22, 5, 4), "h23": pairs_rule(p23, 4, 4),
            "h24": {"groups": h24, "verdict": "supports" if n_ok >= 2 else ("contradicts" if n_worse >= 2 else "inconclusive")}}


# ====================================================================================================== classifiers
AGG = OUT / "clfagg"


def agg_series(sym: str, fq: str) -> None:
    """Per-series aggregation with numpy bincount over record batches (polars group_by on the largest files exceeded
    the 600 MB job cap): for each target, per (model, segment, label_ms) sums of Brier / log loss and counts,
    reliability bins per (model, segment), calibrator counts -> small parquet files."""
    import pyarrow.parquet as pq

    AGG.mkdir(parents=True, exist_ok=True)
    path = C.OUT / f"{sym}_{fq}_rows.parquet"
    pf = pq.ParquetFile(path)
    labels = np.unique(pq.read_table(path, columns=["label_ms"])["label_ms"].to_numpy())
    models = ["BASE"] + CELLS
    tg, sg, cals = list(C.TARGETS), ["llm_in_sample", "clean_holdout"], ["none", "platt", "isotonic", "beta"]
    NT, NM, NS, NL = len(tg), len(models), len(sg), len(labels)
    size = NT * NM * NS * NL
    sb, sl, sn = np.zeros(size), np.zeros(size), np.zeros(size)
    rsp, rsy, rn = (np.zeros(NT * NM * NS * 10) for _ in range(3))
    cn = np.zeros(NT * len(cals))

    def codes(col, vocab):
        col = col.dictionary_encode() if not hasattr(col, "indices") else col
        m = np.array([vocab.index(v) if v in vocab else -1 for v in col.dictionary.to_pylist()])
        return m[col.indices.to_numpy(zero_copy_only=False)]

    for batch in pf.iter_batches(batch_size=100_000, columns=["target", "segment", "cell", "label_ms", "y", "p_cal", "cal"]):
        t = codes(batch.column("target"), tg)
        g_ = codes(batch.column("segment"), sg)
        m = codes(batch.column("cell"), models)
        c = codes(batch.column("cal"), cals)
        li = np.searchsorted(labels, batch.column("label_ms").to_numpy())
        y = batch.column("y").to_numpy().astype(float)
        pp = np.clip(batch.column("p_cal").to_numpy().astype(float), 1e-6, 1 - 1e-6)
        ok = (t >= 0) & (g_ >= 0) & (m >= 0) & np.isfinite(y) & np.isfinite(pp)
        t, g_, m, c, li, y, pp = t[ok], g_[ok], m[ok], c[ok], li[ok], y[ok], pp[ok]
        flat = ((t * NM + m) * NS + g_) * NL + li
        sb += np.bincount(flat, weights=(pp - y) ** 2, minlength=size)
        sl += np.bincount(flat, weights=-(y * np.log(pp) + (1 - y) * np.log(1 - pp)), minlength=size)
        sn += np.bincount(flat, minlength=size)
        bn = np.clip((pp * 10).astype(int), 0, 9)
        rf = ((t * NM + m) * NS + g_) * 10 + bn
        rsp += np.bincount(rf, weights=pp, minlength=rsp.size)
        rsy += np.bincount(rf, weights=y, minlength=rsy.size)
        rn += np.bincount(rf, minlength=rn.size)
        nb = (m > 0) & (c >= 0)
        cn += np.bincount(t[nb] * len(cals) + c[nb], minlength=cn.size)
    for ti, tname in enumerate(tg):
        idx = np.arange(NM * NS * NL) + ti * NM * NS * NL
        k = idx[sn[idx] > 0]
        rem = k - ti * NM * NS * NL
        mi, rest = np.divmod(rem, NS * NL)
        si, lj = np.divmod(rest, NL)
        pl.DataFrame({"model": np.array(models, dtype=object)[mi].astype(str), "segment": np.array(sg, dtype=object)[si].astype(str),
                      "label_ms": labels[lj], "brier": sb[k], "ll": sl[k], "n": sn[k]}).write_parquet(AGG / f"{sym}_{fq}_{tname}_sum.parquet")
        ridx = np.arange(NM * NS * 10) + ti * NM * NS * 10
        kr = ridx[rn[ridx] > 0]
        rr = kr - ti * NM * NS * 10
        mi, rest = np.divmod(rr, NS * 10)
        si, bi = np.divmod(rest, 10)
        pl.DataFrame({"model": np.array(models, dtype=object)[mi].astype(str), "segment": np.array(sg, dtype=object)[si].astype(str),
                      "bin": bi.astype(np.int8), "sp": rsp[kr], "sy": rsy[kr], "n": rn[kr]}).write_parquet(AGG / f"{sym}_{fq}_{tname}_rel.parquet")
        pl.DataFrame({"cal": cals, "len": cn[ti * len(cals):(ti + 1) * len(cals)]}).write_parquet(AGG / f"{sym}_{fq}_{tname}_cal.parquet")


def agg_clf(group, target):
    """Combine the per-series aggregates. Pooled per-label-time mean differences equal the row-matched pooled
    differences whenever all cells share the same rows (checked: counts per label time vs BASE)."""
    sums, rel, cal = None, [], []
    for s_, fq in _keys(group):
        f = AGG / f"{s_}_{fq}_{target}_sum.parquet"
        if not f.exists():
            continue
        x = pl.read_parquet(f)
        sums = x if sums is None else pl.concat([sums, x]).group_by("model", "segment", "label_ms").agg(pl.col("brier").sum(), pl.col("ll").sum(), pl.col("n").sum())
        rel.append(pl.read_parquet(AGG / f"{s_}_{fq}_{target}_rel.parquet"))
        cal.append(pl.read_parquet(AGG / f"{s_}_{fq}_{target}_cal.parquet"))
    if sums is None:
        return None
    S_ = sums.with_columns((pl.col("brier") / pl.col("n")).alias("brier"), (pl.col("ll") / pl.col("n")).alias("ll"))
    R_ = pl.concat(rel).group_by("model", "segment", "bin").agg(pl.col("sp").sum(), pl.col("sy").sum(), pl.col("n").sum())
    K_ = pl.concat(cal).group_by("cal").agg(pl.col("len").sum())
    return S_, R_, K_


def agg_compare(S_: pl.DataFrame, models, ref, col, sign, horizon):
    r = S_.filter(pl.col("model") == ref).select("segment", "label_ms", pl.col(col).alias("b"), pl.col("n").alias("nb"))
    out, mism = {}, {}
    for m in models:
        if m == ref:
            continue
        a = S_.filter(pl.col("model") == m).select("segment", "label_ms", pl.col(col).alias("a"), "n")
        j = a.join(r, on=["segment", "label_ms"], how="inner").sort("label_ms").with_columns((sign * (pl.col("a") - pl.col("b"))).alias("d"))
        mism[m] = int((j["n"] != j["nb"]).sum())
        out[m] = {seg: (H.diebold_mariano(j.filter(pl.col("segment") == seg)["d"].to_numpy(), horizon=horizon)
                        if j.filter(pl.col("segment") == seg).height else {"n": 0}) for seg in ("llm_in_sample", "clean_holdout")}
    return out, mism


def agg_pbo(S_: pl.DataFrame, models, ref, col, sign):
    r = S_.filter((pl.col("model") == ref) & (pl.col("segment") == "llm_in_sample")).select("label_ms", pl.col(col).alias("b"))
    mats = []
    for m in models:
        a = S_.filter((pl.col("model") == m) & (pl.col("segment") == "llm_in_sample")).select("label_ms", pl.col(col).alias("a"))
        j = a.join(r, on="label_ms").with_columns(((sign * (pl.col("a") - pl.col("b")))).alias("d"), (pl.col("label_ms") // DAY).alias("day"))
        mats.append(j.group_by("day").agg(pl.col("d").mean().alias(m)))
    M = mats[0]
    for x in mats[1:]:
        M = M.join(x, on="day", how="inner")
    M = M.sort("day").drop("day").to_numpy()
    return H.pbo_cscv(M[np.isfinite(M).all(1)], 10)


def analyse_clf() -> dict:
    out = {"cells": {}, "h28": {}, "h29": {}}
    lin = [c for c in CELLS if C.family(c) == "linear"]
    non = [c for c in CELLS if C.family(c) == "nonlinear"]
    for g in GROUPS:
        for tname, h in C.TARGETS.items():
            ag = agg_clf(g, tname)
            if ag is None:
                continue
            S_, R_, K_ = ag
            present = [c for c in CELLS if S_.filter(pl.col("model") == c).height]
            key = f"{g}:{tname}"
            vb, mism = agg_compare(S_, present, "BASE", "brier", -1.0, h)
            vr = agg_compare(S_, [c for c in non if c in present], "LOGIT-L2-rg", "brier", -1.0, h)[0] if "LOGIT-L2-rg" in present else {}
            base_n = S_.filter(pl.col("model") == "BASE").group_by("segment").agg(pl.col("n").sum())
            r = {"vs_base": vb, "row_mismatch_label_times": {k: v for k, v in mism.items() if v},
                 "rule_base": rule_any(vb, present, {"linear": lin, "nonlinear": non}),
                 "vs_ref": vr, "rule_ref": rule_any(vr, list(vr), {"nonlinear": list(vr)}) if vr else None,
                 "rows": {seg: int(n) for seg, n in base_n.iter_rows()}}
            if "LOGIT-L2-rg" in present and "LOGIT-L2-rg-nostack" in present:
                out["h28"][key] = agg_compare(S_, ["LOGIT-L2-rg"], "LOGIT-L2-rg-nostack", "brier", -1.0, h)[0]["LOGIT-L2-rg"]
            for m in C.SCALE_MODELS:
                a, b = f"{m}-rg", f"{m}-raw"
                if a in present and b in present:
                    out["h29"][f"{key}:{m}"] = agg_compare(S_, [a], b, "ll", -1.0, h)[0][a]
            r["calibrators"] = {k: int(v) for k, v in K_.iter_rows()}
            rel = {}
            Ri = R_.filter(pl.col("segment") == "llm_in_sample")
            for c in present:
                x = Ri.filter(pl.col("model") == c)
                n = x["n"].to_numpy().astype(float)
                if n.sum() == 0:
                    continue
                pk, ok = x["sp"].to_numpy() / n, x["sy"].to_numpy() / n
                ybar = x["sy"].sum() / n.sum()
                rel[c] = {"ece": float(np.sum(n * np.abs(pk - ok)) / n.sum()), "rel": float(np.sum(n * (pk - ok) ** 2) / n.sum()),
                          "res": float(np.sum(n * (ok - ybar) ** 2) / n.sum()),
                          "brier": float(S_.filter((pl.col("model") == c) & (pl.col("segment") == "llm_in_sample"))
                                         .select((pl.col("brier") * pl.col("n")).sum() / pl.col("n").sum()).item())}
            r["reliability_is"] = rel
            r["pbo"] = agg_pbo(S_, [c for c in present if c != "BASE"], "BASE", "brier", -1.0)
            out["cells"][key] = r
            del S_, R_, K_
            gc.collect()
    out["h25"] = {g: out["cells"].get(f"{g}:sign_next", {}).get("rule_base") for g in GROUPS}
    out["h26"] = {g: out["cells"].get(f"{g}:sign6", {}).get("rule_base") for g in GROUPS}
    out["h27"] = {k: v.get("rule_ref") for k, v in out["cells"].items()}
    p28 = pairs_rule(out["h28"], 1, 4)
    sup28 = [k for k in p28["wins"] if out["h28"][k]["clean_holdout"].get("p_gt0", 1) < 0.05]
    p28["verdict"] = "supports" if sup28 else ("contradicts" if len(p28["losses"]) >= 4 else "inconclusive")
    out["h28_rule"] = p28
    p_pos = {k: v["llm_in_sample"].get("p_gt0", 1.0) for k, v in out["h29"].items()}
    p_neg = {k: v["llm_in_sample"].get("p_lt0", 1.0) for k, v in out["h29"].items()}
    hp, hn = H.holm(p_pos), H.holm(p_neg)
    w, l = sum(p < 0.05 for p in hp.values()), sum(p < 0.05 for p in hn.values())
    out["h29_rule"] = {"n_pairs": len(p_pos), "rg_wins": w, "raw_wins": l,
                       "verdict": "supports" if w >= 36 else ("contradicts" if l >= 36 else "inconclusive"),
                       "holm_p_gt0": hp, "holm_p_lt0": hn}
    return out


# ====================================================================================================== main
def phase(name: str) -> None:
    """Run one analysis phase in its own process (RAM cap) and save its JSON."""
    fn = {"scale": analyse_scale, "clf": analyse_clf, "gate": G.analyse}[name]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"res_{name}.json").write_text(json.dumps(S._jsonable(fn()), indent=1, default=str), encoding="utf-8")


def analyse(record: bool = False) -> dict:
    out = {k: json.loads((OUT / f"res_{k}.json").read_text(encoding="utf-8")) for k in ("scale", "clf", "gate")}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    (D.ROOT / "research" / "reports" / "modx_stage2_tables_2026-12-22.md").write_text(tables(out), encoding="utf-8")
    if record:
        _record(out)
    return out


def _f(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def _cmp_table(title, cmp, holm=None):
    L = [f"### {title}", "", "| model | IS mean | IS t | IS Holm p | HO mean | HO t | HO p |", "|---|---|---|---|---|---|---|"]
    for m, r in cmp.items():
        a, b = r.get("llm_in_sample", {}), r.get("clean_holdout", {})
        L.append(f"| {m} | {_f(a.get('mean'), 5)} | {_f(a.get('t'), 2)} | {_f((holm or {}).get(m), 3)} | {_f(b.get('mean'), 5)} | "
                 f"{_f(b.get('t'), 2)} | {_f(b.get('p_gt0'), 3)} |")
    return L + [""]


def tables(o: dict) -> str:
    L = ["# MODX stage 2 tables (generated by ai_trader.research.modx.stage2_analyse)", ""]
    sc = o["scale"]
    L.append("## A. Scale models (density log score, nats per bar)")
    L.append("")
    for g, gr in sc["groups"].items():
        L.append(f"#### {g} (rows IS {gr['rows']['llm_in_sample']}, HO {gr['rows']['clean_holdout']}) - H-MODX-21 {gr['h21']['verdict']}")
        L.append("")
        L += _cmp_table("vs HAR-t", gr["vs_har"], gr["h21"]["holm_p_gt0"])
        L += _cmp_table("vs CLIM-t", gr["vs_clim"])
        L += ["| variant | fits | errors | converged | restart gain >1 | nu (median, min over states) | min duration (median) |", "|---|---|---|---|---|---|---|"]
        for k, d in gr["diag"].items():
            L.append(f"| {k} | {d['fits']} | {d['errors']} | {_f(d['conv_share'], 2)} | {_f(d['restart_gain_gt1_share'], 2)} | {_f(d['nu_median'], 2)} | {_f(d['min_duration_median'], 1)} |")
        L += ["", "| model | mean LS IS | PIT KS p | Berkowitz p | share ARCH-LM reject |", "|---|---|---|---|---|"]
        for m, c in gr["calib"].items():
            c = c.get("llm_in_sample", {})
            L.append(f"| {m} | {_f(c.get('mean_ls'))} | {_f(c.get('pit', {}).get('ks_p'), 3)} | {_f(c.get('pit', {}).get('berkowitz_p'), 3)} | {_f(c.get('share_arch_reject'), 2)} |")
        L.append("")
    for k in ("h22", "h23"):
        L.append(f"{k.upper()}: {sc[k]['verdict']}; wins {sc[k]['wins']}; losses {sc[k]['losses']}")
    L.append(f"H24: {sc['h24']['verdict']}; " + "; ".join(f"{g}: dur {_f(v['min_duration_median'], 1)}, IS mean {_f(v['is'].get('mean'), 5)} t {_f(v['is'].get('t'), 2)}, HO mean {_f(v['ho'].get('mean'), 5)}" for g, v in sc["h24"]["groups"].items()))
    L += ["", "## B. Classifiers (Brier skill = Brier_ref - Brier_cell, pooled per label time)", ""]
    cl = o["clf"]
    for key, r in cl["cells"].items():
        L.append(f"#### {key} (rows IS {r['rows']['llm_in_sample']}, HO {r['rows']['clean_holdout']}) - vs BASE {r['rule_base']['verdict']}; vs LOGIT-L2-rg {(r['rule_ref'] or {}).get('verdict')}; PBO {_f(r['pbo'].get('pbo'), 3)}")
        L.append("")
        L += _cmp_table("vs BASE", r["vs_base"], r["rule_base"]["holm_p_gt0"])
        if r["vs_ref"]:
            L += _cmp_table("nonlinear vs LOGIT-L2-rg", r["vs_ref"], r["rule_ref"]["holm_p_gt0"])
        L.append(f"calibrators chosen (rows): {r['calibrators']}")
        L.append("")
    L.append(f"H28 (stacking): {cl['h28_rule']['verdict']}; wins {cl['h28_rule']['wins']}; losses {cl['h28_rule']['losses']}")
    L.append(f"H29 (rank-Gauss vs raw, log loss): {cl['h29_rule']['verdict']}; rg wins {cl['h29_rule']['rg_wins']} / raw wins {cl['h29_rule']['raw_wins']} of {cl['h29_rule']['n_pairs']}")
    L += ["", "## C. Gates (spec A trades)", ""]
    for part, gt in o["gate"].items():
        L += [f"### {part}: matched {gt['n_trades_matched']}; skipped {gt['skipped']}", "",
              "| gate | seg | n | kept | mean all | mean kept | mean rej | Delta | p(D<=0) | Holm IS | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for gate, v in gt["gates"].items():
            for seg, s in v.items():
                if seg not in ("llm_in_sample", "clean_holdout"):
                    continue
                L.append(f"| {gate} | {seg} | {s['n']} | {_f(s['share_kept'], 2)} | {_f(s['mean_all'], 3)} | {_f(s['mean_kept'], 3)} | {_f(s['mean_rej'], 3)} | "
                         f"{_f(s['delta'], 3)} | {_f(s['p_le0'], 3)} | {_f(gt['holm_is'].get(gate), 3) if seg == 'llm_in_sample' else '-'} | {gt['verdict'][gate]} |")
            L.append(f"| {gate} | DSR kept IS | {_f((v.get('dsr_kept_is') or {}).get('dsr'), 3)} | | | | | | | | |")
        L.append("")
    return "\n".join(L)


def _record(o: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = "data/research/modx/stage2 (scale / clf / gate); stage-1 rows data/research/modx/stage1; trades data/research/xta/trades_crypto.parquet"
    sc, cl, gt = o["scale"], o["clf"], o["gate"]["primary_15"]

    def seg_v(rule, seg):
        if seg == "llm_in_sample":
            return "supports" if rule["is_pass"] else ("contradicts" if rule["verdict"] == "contradicts" else "inconclusive")
        return "supports" if rule["supporting"] else ("contradicts" if rule["verdict"] == "contradicts" else "inconclusive")

    def summ(cmp, seg):
        return {m: {k: r[seg].get(k) for k in ("n", "mean", "t", "p_gt0")} for m, r in cmp.items() if seg in r}

    for g, gr in sc["groups"].items():
        for seg in ("llm_in_sample", "clean_holdout"):
            record("H-MODX-21", seg, seg_v(gr["h21"], seg), {"group": g, "hypothesis_verdict": gr["h21"]["verdict"], "supporting": gr["h21"]["supporting"],
                   "is_pass_holm": gr["h21"]["is_pass"], "holm": gr["h21"]["holm_p_gt0"], "variants": summ(gr["vs_har"], seg), "rows": gr["rows"]},
                   data=data, note="MODX stage 2A vs HAR-t; Holm over 8 variants")
    for hid, k in (("H-MODX-22", "h22"), ("H-MODX-23", "h23")):
        for seg in ("llm_in_sample", "clean_holdout"):
            record(hid, seg, sc[k]["verdict"], S._jsonable(sc[k]), data=data, note="assumption-fix pairs, Holm over 6")
    for seg in ("llm_in_sample", "clean_holdout"):
        record("H-MODX-24", seg, sc["h24"]["verdict"], S._jsonable(sc["h24"]), data=data, note="sticky t-HMM durations and log score vs R-HMM-T2-z")
    for hid, k in (("H-MODX-25", "h25"), ("H-MODX-26", "h26")):
        tname = "sign_next" if k == "h25" else "sign6"
        for g, rule in cl[k].items():
            if rule is None:
                continue
            for seg in ("llm_in_sample", "clean_holdout"):
                record(hid, seg, seg_v(rule, seg), {"group": g, "target": tname, "hypothesis_verdict": rule["verdict"], "supporting": rule["supporting"],
                       "is_pass_holm": rule["is_pass"], "cells": summ(cl["cells"][f"{g}:{tname}"]["vs_base"], seg),
                       "n_trials_clf": 344, "pbo": cl["cells"][f"{g}:{tname}"]["pbo"]}, data=data, note="Holm within linear (28) / nonlinear (15) family")
    for g in GROUPS:
        rules = {t: cl["h27"].get(f"{g}:{t}") for t in C.TARGETS}
        if not any(rules.values()):
            continue
        rl = [r for r in rules.values() if r]
        hv = "supports" if any(r["supporting"] for r in rl) else ("contradicts" if rl and all(r["verdict"] == "contradicts" for r in rl) else "inconclusive")
        for seg in ("llm_in_sample", "clean_holdout"):
            if seg == "llm_in_sample":
                sv = "supports" if any(r["is_pass"] for r in rl) else ("contradicts" if hv == "contradicts" else "inconclusive")
            else:
                sv = "supports" if hv == "supports" else ("contradicts" if hv == "contradicts" else "inconclusive")
            record("H-MODX-27", seg, sv, {"group": g, "hypothesis_verdict": hv, "rules": S._jsonable(rules)}, data=data, note="nonlinear vs LOGIT-L2-rg")
    for seg in ("llm_in_sample", "clean_holdout"):
        record("H-MODX-28", seg, cl["h28_rule"]["verdict"], S._jsonable({"rule": cl["h28_rule"], "pairs": cl["h28"]}), data=data, note="stacking")
    record("H-MODX-29", "llm_in_sample", cl["h29_rule"]["verdict"], S._jsonable({k: v for k, v in cl["h29_rule"].items()}), data=data, note="rank-Gauss vs raw log loss, Holm over pairs")
    for hid, gates in (("H-MODX-30", ["G-VOL"]), ("H-MODX-31", ["G-PB-K", "G-PB-EMA"])):
        vs = [gt["verdict"][x] for x in gates]
        hv = "supports" if "supports" in vs else ("contradicts" if all(v == "contradicts" for v in vs) else "inconclusive")
        for seg in ("llm_in_sample", "clean_holdout"):
            record(hid, seg, hv, {"gates": {x: S._jsonable(gt["gates"][x].get(seg)) for x in gates}, "per_gate_verdict": {x: gt["verdict"][x] for x in gates},
                   "holm_is": gt["holm_is"], "matched": gt["n_trades_matched"], "skipped": gt["skipped"], "n_trials_dsr": G.N_GATE,
                   "dsr_kept_is": {x: S._jsonable(gt["gates"][x].get("dsr_kept_is")) for x in gates}}, data=data,
                   note="15 universe-L symbols not used in stage 1 (primary); the 8 stage-1 symbols are information only")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "phase":
        phase(sys.argv[2])
    elif len(sys.argv) > 3 and sys.argv[1] == "aggseries":
        agg_series(sys.argv[2], sys.argv[3])
    else:
        analyse(record="--record" in sys.argv)
