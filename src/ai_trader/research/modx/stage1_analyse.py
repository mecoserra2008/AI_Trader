"""MODX stage 1 analysis: pooled DM tests per group, Holm, calibration, assumption contrasts, restarts, PBO and the spec A
gate (H-MODX-1..9). Reads data/research/modx/stage1/*.pkl written by stage1.run_group; writes results.json and the
tables markdown; --record appends result rows (registered ids only)."""

from __future__ import annotations

import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage1 as S

GROUPS = ("crypto_4h", "crypto_1d", "tradfi_1d")
DAY = 86_400_000
N_GATE = 232
BASELINES = ("CLIM-t", "CLIM-g", "HAR-t", "ZOO-logit", "BASE")
ROOT = S.D.ROOT


def load_all() -> tuple[None, dict]:
    res = {}
    for p in sorted(S.OUT.glob("*.pkl")):
        with open(p, "rb") as fh:
            res[p.stem] = pickle.load(fh)
    return None, res


def load_rows(group: str, res: dict) -> pl.DataFrame:
    """Rows of one group, compact dtypes (categorical strings, float32 scores) to stay under the RAM cap."""
    try:
        pl.enable_string_cache()
    except Exception:
        pass
    parts = []
    for key in res:
        if _group_of(key) != group:
            continue
        rp = S.OUT / f"{key}_rows.parquet"
        if rp.exists():
            parts.append(pl.scan_parquet(rp).select(
                pl.col("group").cast(pl.Categorical), pl.col("sym").cast(pl.Categorical), pl.col("fold").cast(pl.Categorical),
                pl.col("segment").cast(pl.Categorical), pl.col("model").cast(pl.Categorical), pl.col("row").cast(pl.Int32),
                "label_ms", *(pl.col(c).cast(pl.Float32) for c in ("y", "ys", "ls", "pup", "pit"))).collect())
    return pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()


def variant_ids() -> list[str]:
    return [v.vid for v in S.variants()]


def family_of(vid: str) -> str:
    return vid.split("-")[0]


# ====================================================================================================== pooled differentials
def pooled_diff(df: pl.DataFrame, model: str, ref: str, col: str, sign: float = 1.0) -> pl.DataFrame:
    """Per label time: mean over series of sign * (col_model - col_ref) (rows matched on sym, row)."""
    a = df.filter(pl.col("model") == model).select("sym", "row", "label_ms", "segment", pl.col(col).alias("a"))
    b = df.filter(pl.col("model") == ref).select("sym", "row", pl.col(col).alias("b"))
    j = a.join(b, on=["sym", "row"], how="inner").filter(pl.col("a").is_finite() & pl.col("b").is_finite())
    return (j.with_columns((sign * (pl.col("a") - pl.col("b"))).alias("d"))
             .group_by("label_ms", "segment").agg(pl.col("d").mean()).sort("label_ms"))


def compare(df: pl.DataFrame, models: list[str], ref: str, col: str, sign: float) -> dict:
    out = {}
    for m in models:
        if m == ref:
            continue
        pdf = pooled_diff(df, m, ref, col, sign)
        r = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            d = pdf.filter(pl.col("segment") == seg)["d"].to_numpy()
            r[seg] = H.diebold_mariano(d) if len(d) else {"n": 0}
        out[m] = r
    return out


def verdict_family(cmp: dict, vids: list[str]) -> dict:
    """H-MODX-1..4 rule within each family (K, R) of a group: Holm on IS p_gt0; HO one-sided same variant."""
    res = {"families": {}}
    sup, all_neg = [], True
    for fam in ("K", "R"):
        fv = [v for v in vids if family_of(v) == fam and v in cmp]
        p_pos = {v: cmp[v]["llm_in_sample"].get("p_gt0", float("nan")) for v in fv}
        p_neg = {v: cmp[v]["llm_in_sample"].get("p_lt0", float("nan")) for v in fv}
        hp, hn = H.holm(p_pos), H.holm(p_neg)
        res["families"][fam] = {"holm_p_gt0": hp, "holm_p_lt0": hn}
        for v in fv:
            ho = cmp[v]["clean_holdout"]
            if hp[v] < 0.05 and ho.get("n", 0) and ho.get("mean", -1) > 0 and ho.get("p_gt0", 1) < 0.05:
                sup.append(v)
            if not (cmp[v]["llm_in_sample"].get("mean", 0) < 0 and hn[v] < 0.05):
                all_neg = False
    vd = "supports" if sup else ("contradicts" if all_neg and vids else "inconclusive")
    is_pass = [v for fam in res["families"].values() for v, p in fam["holm_p_gt0"].items() if p < 0.05]
    res.update({"verdict": vd, "supporting": sup, "is_pass": is_pass})
    return res


# ====================================================================================================== calibration / pit
def calib(df: pl.DataFrame, model: str) -> dict:
    out = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        s = df.filter((pl.col("model") == model) & (pl.col("segment") == seg))
        if s.height == 0:
            continue
        rel = H.reliability(s["pup"].to_numpy(), s["ys"].to_numpy())
        rel.pop("table", None)
        o = {"rel": rel}
        if s["pit"].is_finite().any():
            u = s["pit"].to_numpy()
            o["pit"] = H.pit_hist(u)
            lb, ar = [], []
            for sym in s["sym"].unique().to_list():
                uu = s.filter(pl.col("sym") == sym).sort("row")["pit"].to_numpy()
                e = stats.norm.ppf(np.clip(uu, 1e-6, 1 - 1e-6))
                if len(e) > 60:
                    lb.append(H.ljung_box(e, 10))
                    ar.append(H.arch_lm(e, 10))
            o["median_lb_p"] = float(np.nanmedian(lb)) if lb else None
            o["median_arch_p"] = float(np.nanmedian(ar)) if ar else None
            o["share_arch_reject"] = float(np.mean(np.array(ar) < 0.05)) if ar else None
            o["mean_ls"] = float(s["ls"].mean())
        out[seg] = o
    return out


# ====================================================================================================== diagnostics
def model_diag(res: dict, group: str) -> dict:
    """Per variant: convergence share, restart gains, nu at floor, boundary hits, durations, errors."""
    agg = defaultdict(lambda: defaultdict(list))
    for key, r in res.items():
        if not any(f["name"] for f in r["info"]["folds"]):
            continue
        g = _group_of(key)
        if g != group:
            continue
        for vid, fits in r["info"]["models"].items():
            for f in fits:
                a = agg[vid]
                if "error" in f:
                    a["errors"].append(f"{key}/{f['fold']}: {f['error'][:120]}")
                    continue
                a["converged"].append(bool(f.get("converged", True)))
                if "start_llfs" in f and f["start_llfs"]:
                    sl = [x for x in f["start_llfs"] if x is not None]
                    if sl:
                        a["restart_gain"].append(max(sl) - sl[0])
                        a["seg"].append("clean_holdout" if f["fold"] == "holdout" else "llm_in_sample")
                if f.get("nu_at_floor") is not None:
                    a["nu_floor"].append(bool(f["nu_at_floor"]))
                for bk in ("boundary", "boundary_trend"):
                    if bk in f and f[bk] is not None:
                        a["boundary"].append(bool(f[bk]))
                if f.get("durations"):
                    a["dur_min"].append(min(x for x in f["durations"] if x is not None))
                if f.get("secs") is not None:
                    a["secs"].append(f["secs"])
    out = {}
    for vid, a in agg.items():
        rg = np.array(a["restart_gain"]) if a["restart_gain"] else np.array([])
        out[vid] = {"fits": len(a["converged"]), "errors": len(a["errors"]), "error_examples": a["errors"][:3],
                    "conv_share": float(np.mean(a["converged"])) if a["converged"] else None,
                    "restart_gain_gt1_share": float(np.mean(rg > 1)) if len(rg) else None,
                    "restart_gain_median": float(np.median(rg)) if len(rg) else None,
                    "nu_floor_share": float(np.mean(a["nu_floor"])) if a["nu_floor"] else None,
                    "boundary_share": float(np.mean(a["boundary"])) if a["boundary"] else None,
                    "min_duration_median": float(np.median(a["dur_min"])) if a["dur_min"] else None,
                    "secs_total": float(np.sum(a["secs"])) if a["secs"] else None,
                    "_rg": rg.tolist(), "_seg": a["seg"]}
    return out


def _group_of(key: str) -> str:
    sym, fq = key.rsplit("_", 1)
    if sym in S.D.TRADFI:
        return "tradfi_1d"
    return f"crypto_{fq}"


# ====================================================================================================== gate (H-MODX-5)
def gate(res: dict, df: pl.DataFrame) -> dict:
    tr = pl.read_parquet(ROOT / "data" / "research" / "xta" / "trades_crypto.parquet").filter(pl.col("sym").is_in(S.D.CRYPTO))
    vids = variant_ids()
    vmap = {v.vid: v for v in S.variants()}
    test_rows = df.with_columns(pl.col("sym", "fold", "segment").cast(pl.String)).select("sym", "fold", "row", "segment").unique()
    recs, match = [], {}
    for sym in S.D.CRYPTO:
        key = f"{sym}_4h"
        if key not in res:
            continue
        r = res[key]
        cms = r["close_ms"]
        t = tr.filter(pl.col("sym") == sym)
        idx = np.searchsorted(cms, t["entry_ms"].to_numpy())
        okm = (idx < len(cms)) & (cms[np.minimum(idx, len(cms) - 1)] == t["entry_ms"].to_numpy())
        tr_sym = t.with_columns(pl.Series("row", np.where(okm, idx, -1)), pl.Series("matched", okm))
        match[sym] = [int(okm.sum()), int(len(okm))]
        fold_of = {(rr["row"]): (rr["fold"], rr["segment"]) for rr in test_rows.filter(pl.col("sym") == sym).iter_rows(named=True)}
        fstart = {}
        for fname in {v[0] for v in fold_of.values()}:
            rws = [k for k, v in fold_of.items() if v[0] == fname]
            fstart[fname] = int(cms[min(rws)])
        rows_ = tr_sym.to_dicts()
        for vid in vids:
            v = vmap[vid]
            for fname, t0 in fstart.items():
                fu = r["full"].get((vid, fname))
                if fu is None:
                    continue
                if v.gate == "state" and fu["state"] is not None:
                    st = fu["state"]
                    train = [x for x in rows_ if x["matched"] and x["exit_ms"] < t0 and st[x["row"]] >= 0]
                    keep_states = set(range(int(st.max()) + 1))
                    stat = defaultdict(list)
                    for x in train:
                        stat[int(st[x["row"]])].append(x["R"])
                    big = {k: np.mean(vv) for k, vv in stat.items() if len(vv) >= 20}
                    if big and any(m > 0 for m in big.values()):
                        keep_states = {k for k in keep_states if (k not in big) or big[k] > 0}
                    for x in rows_:
                        if x["matched"] and fold_of.get(x["row"], (None,))[0] == fname:
                            s_ = int(st[x["row"]])
                            recs.append((vid, fname, fold_of[x["row"]][1], sym, x["entry_day"], x["R"], (s_ in keep_states) if s_ >= 0 else True))
                else:
                    dr = fu["drift"]
                    for x in rows_:
                        if x["matched"] and fold_of.get(x["row"], (None,))[0] == fname:
                            dv = float(dr[x["row"]])
                            recs.append((vid, fname, fold_of[x["row"]][1], sym, x["entry_day"], x["R"], bool(np.isfinite(dv) and x["side"] * dv > 0)))
    g = pl.DataFrame(recs, schema=["vid", "fold", "segment", "sym", "day", "R", "keep"], orient="row")
    out = {"n_trades_matched": match, "variants": {}}
    sr_list = []
    for vid in vids:
        gv = g.filter(pl.col("vid") == vid)
        o = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            s = gv.filter(pl.col("segment") == seg)
            if s.height == 0:
                continue
            R, K, day = s["R"].to_numpy(), s["keep"].to_numpy(), s["day"].to_numpy()
            bt = boot_delta(R, K, day)
            o[seg] = {"n": int(len(R)), "share_kept": float(K.mean()), "mean_all": float(R.mean()),
                      "mean_kept": float(R[K].mean()) if K.any() else None, "mean_rej": float(R[~K].mean()) if (~K).any() else None,
                      "sum_all": float(R.sum()), "sum_kept": float(R[K].sum()), **bt,
                      "sharpe_kept": H.sharpe(R[K]) if K.sum() > 2 else None}
            if seg == "llm_in_sample" and K.sum() > 2:
                sr_list.append(H.sharpe(R[K]))
        out["variants"][vid] = o
    sr_var = float(np.nanvar(sr_list)) if len(sr_list) > 1 else 0.01
    for vid in vids:
        gv = g.filter((pl.col("vid") == vid) & (pl.col("segment") == "llm_in_sample") & pl.col("keep"))
        if gv.height > 10:
            out["variants"][vid]["dsr_kept_is"] = H.dsr(gv.sort("day")["R"].to_numpy(), N_GATE, sr_var)
    base = g.filter(pl.col("vid") == vids[0])
    out["base_by_segment"] = {seg: {"n": int(base.filter(pl.col("segment") == seg).height),
                                    "mean": float(base.filter(pl.col("segment") == seg)["R"].mean() or 0)} for seg in ("llm_in_sample", "clean_holdout")}
    p_is = {v: out["variants"][v].get("llm_in_sample", {}).get("p_le0", float("nan")) for v in vids}
    p_neg = {v: 1 - out["variants"][v].get("llm_in_sample", {}).get("p_le0", float("nan")) for v in vids}
    hp, hn = H.holm(p_is), H.holm(p_neg)
    passed = [v for v in vids if hp[v] < 0.05]
    ho_p = {v: out["variants"][v].get("clean_holdout", {}).get("p_le0", 1.0) for v in passed}
    hho = H.holm(ho_p) if ho_p else {}
    sup = [v for v in passed if hho.get(v, 1) < 0.05 and (out["variants"][v]["clean_holdout"].get("delta", -1) > 0)
           and (out["variants"][v]["llm_in_sample"].get("mean_kept") or -1) > 0 and (out["variants"][v]["clean_holdout"].get("mean_kept") or -1) > 0]
    con = [v for v in vids if hn[v] < 0.05 and out["variants"][v].get("llm_in_sample", {}).get("delta", 0) < 0]
    out.update({"holm_is": hp, "holm_is_neg": hn, "holm_ho_passed": hho, "supporting": sup, "contradicting": con,
                "sr_var": sr_var})
    return out


def boot_delta(R: np.ndarray, K: np.ndarray, day: np.ndarray, n_boot: int = 4000, block: int = 5, seed: int = 20261222) -> dict:
    """Delta = mean R(kept) - mean R(all); stationary block bootstrap over ordered entry days (paired)."""
    ud, inv = np.unique(day, return_inverse=True)
    G = len(ud)
    sa = np.bincount(inv, weights=R, minlength=G)
    na = np.bincount(inv, minlength=G).astype(float)
    sk = np.bincount(inv, weights=R * K, minlength=G)
    nk = np.bincount(inv, weights=K.astype(float), minlength=G)
    delta = (sk.sum() / nk.sum() - sa.sum() / na.sum()) if nk.sum() else 0.0
    if G < 10 or nk.sum() == 0 or nk.sum() == na.sum():
        return {"delta": float(delta), "p_le0": 1.0 if delta <= 0 else float("nan"), "ci95": None}
    rng = np.random.default_rng(seed)
    q = 1.0 / block
    ds = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(G, dtype=np.int64)
        i = 0
        while i < G:
            L = rng.geometric(q)
            st = rng.integers(G)
            seg = (st + np.arange(L)) % G
            k = min(L, G - i)
            idx[i:i + k] = seg[:k]
            i += k
        nkb = nk[idx].sum()
        ds[b] = (sk[idx].sum() / nkb - sa[idx].sum() / na[idx].sum()) if nkb else 0.0
    return {"delta": float(delta), "p_le0": float(np.mean(ds <= 0)), "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]}


# ====================================================================================================== pbo
def pbo(df: pl.DataFrame, vids: list[str], ref: str, col: str, sign: float) -> dict:
    mats = {}
    for v in vids:
        pdf = pooled_diff(df, v, ref, col, sign).filter(pl.col("segment") == "llm_in_sample")
        mats[v] = pdf.with_columns((pl.col("label_ms") // DAY).alias("day")).group_by("day").agg(pl.col("d").mean())
    days = sorted(set().union(*[set(m["day"].to_list()) for m in mats.values()])) if mats else []
    if not days:
        return {"pbo": None}
    M = np.full((len(days), len(vids)), np.nan)
    pos = {d: i for i, d in enumerate(days)}
    for j, v in enumerate(vids):
        for d, x in mats[v].iter_rows():
            M[pos[d], j] = x
    keep = np.isfinite(M).all(1)
    return H.pbo_cscv(M[keep], 10)


# ====================================================================================================== main
def analyse(record: bool = False) -> dict:
    _, res = load_all()
    vids = variant_ids()
    out = {"groups": {}, "n_variants": len(vids)}
    gate_rows = None
    for g in GROUPS:
        dg = load_rows(g, res)
        if dg.height == 0:
            continue
        present = [v for v in vids if dg.filter(pl.col("model") == v).height]
        dens_models = present + ["HAR-t", "CLIM-g"]
        gr = {"series": sorted(dg["sym"].unique().to_list()), "rows": {seg: int(dg.filter((pl.col("model") == "CLIM-t") & (pl.col("segment") == seg)).height) for seg in ("llm_in_sample", "clean_holdout")}}
        gr["dens_vs_clim"] = compare(dg, dens_models, "CLIM-t", "ls", 1.0)
        gr["dens_vs_har"] = compare(dg, present + ["CLIM-t"], "HAR-t", "ls", 1.0)
        bri = dg.with_columns(((pl.col("pup") - pl.col("ys")) ** 2).alias("brier"))
        gr["sign_vs_base"] = compare(bri, present + ["ZOO-logit", "CLIM-t", "HAR-t"], "BASE", "brier", -1.0)
        gr["sign_vs_zoo"] = compare(bri, present, "ZOO-logit", "brier", -1.0)
        gr["v1"] = verdict_family(gr["dens_vs_clim"], present)
        gr["v2"] = verdict_family(gr["dens_vs_har"], present)
        gr["v3"] = verdict_family(gr["sign_vs_base"], present)
        gr["v4"] = verdict_family(gr["sign_vs_zoo"], present)
        gr["calib"] = {m: calib(dg, m) for m in present + list(BASELINES)}
        gr["diag"] = model_diag(res, g)
        # assumption contrasts (H-MODX-6 / 7): pairs (a better than b)
        pairs6 = [("R-HMM-T2-z", "R-HMM-G2-z"), ("R-HMM-T3-z", "R-HMM-G3-z")]
        pairs7 = [("K-LL-z-mle", "K-LL-r-mle"), ("R-HMM-G2-z", "R-HMM-G2-r"), ("R-HMM-T2-z", "R-HMM-T2-r"), ("R-KIM-z", "R-KIM-r")]
        gr["c6"] = {f"{a}>{b}": compare(dg, [a], b, "ls", 1.0).get(a) for a, b in pairs6 if a in present and b in present}
        gr["c7"] = {f"{a}>{b}": compare(dg, [a], b, "ls", 1.0).get(a) for a, b in pairs7 if a in present and b in present}
        gr["c_mle_fix"] = {f"{a}>{b}": compare(dg, [a], b, "ls", 1.0).get(a) for a, b in
                           [("K-LL-z-mle", "K-LL-z-fix"), ("K-LL-r-mle", "K-LL-r-fix"), ("K-LLT-p-mle", "K-LLT-p-fix"),
                            ("K-LLT-cz-mle", "K-LLT-cz-fix"), ("K-TVB1-z-mle", "K-TVB1-z-fix"), ("K-TVB2-z-mle", "K-TVB2-z-fix")]
                           if a in present and b in present}
        gr["pbo_density"] = pbo(dg, present, "CLIM-t", "ls", 1.0)
        gr["pbo_sign"] = pbo(bri, present, "BASE", "brier", -1.0)
        gr["inputs"] = {k: r["info"]["inputs"] for k, r in res.items() if _group_of(k) == g}
        out["groups"][g] = gr
        if g == "crypto_4h":
            gate_rows = dg.select("group", "sym", "fold", "row", "segment").unique()
        del dg, bri
        import gc
        gc.collect()
    out["gate"] = gate(res, gate_rows) if gate_rows is not None else None
    out["h6"] = _pairs_verdict([out["groups"][g]["c6"] for g in out["groups"]], need=4)
    out["h7"] = _pairs_verdict([out["groups"][g]["c7"] for g in out["groups"]], need=8)
    out["h8"] = _restarts(out)
    out["h9"] = _pbo_verdict(out)
    out["secs"] = {k: r.get("secs") for k, r in res.items()}
    S.OUT.mkdir(parents=True, exist_ok=True)
    (S.OUT / "results.json").write_text(json.dumps(S._jsonable(_strip(out)), indent=1), encoding="utf-8")
    rep = ROOT / "research" / "reports" / "modx_stage1_tables_2026-12-22.md"
    rep.write_text(tables(S._jsonable(out)), encoding="utf-8")
    if record:
        _record(out)
    return out


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _pairs_verdict(cs: list[dict], need: int) -> dict:
    p_pos, p_neg, ho = {}, {}, {}
    for gi, c in enumerate(cs):
        for k, v in c.items():
            if v is None:
                continue
            key = f"{gi}:{k}"
            p_pos[key] = v["llm_in_sample"].get("p_gt0", 1.0)
            p_neg[key] = v["llm_in_sample"].get("p_lt0", 1.0)
            ho[key] = v["clean_holdout"]
    hp, hn = H.holm(p_pos), H.holm(p_neg)
    win = [k for k in hp if hp[k] < 0.05 and ho[k].get("mean", -1) > 0]
    lose = [k for k in hn if hn[k] < 0.05]
    win_ho_sig = [k for k in win if ho[k].get("p_gt0", 1) < 0.05]
    if len(win) >= need and (need != 4 or len(win_ho_sig) >= len(win) / 2):
        vd = "supports"
    elif len(lose) >= need:
        vd = "contradicts"
    else:
        vd = "inconclusive"
    return {"verdict": vd, "n_pairs": len(p_pos), "wins_is_holm_ho_pos": win, "wins_ho_sig": win_ho_sig, "losses_is_holm": lose,
            "holm_p_gt0": hp, "holm_p_lt0": hn}


def _restarts(out: dict) -> dict:
    rg = {"llm_in_sample": [], "clean_holdout": []}
    for g, gr in out["groups"].items():
        for vid, d in gr["diag"].items():
            if vid.startswith("R-HMM") or vid.startswith("R-KIM"):
                for x, s in zip(d["_rg"], d["_seg"]):
                    rg[s].append(x)
    sh = {s: (float(np.mean(np.array(v) > 1)) if v else None) for s, v in rg.items()}
    n = {s: len(v) for s, v in rg.items()}
    vd = {}
    for s in sh:
        if sh[s] is None:
            vd[s] = "inconclusive"
        else:
            vd[s] = "supports" if sh[s] >= 0.10 else ("contradicts" if sh[s] < 0.05 else "inconclusive")
    both = "supports" if all(v == "supports" for v in vd.values()) else ("contradicts" if all(v == "contradicts" for v in vd.values()) else "inconclusive")
    return {"share_gt1": sh, "n_fits": n, "by_segment": vd, "verdict": both}


def _pbo_verdict(out: dict) -> dict:
    vals = {}
    for g, gr in out["groups"].items():
        vals[f"{g}:density"] = gr["pbo_density"].get("pbo")
        vals[f"{g}:sign"] = gr["pbo_sign"].get("pbo")
    v = [x for x in vals.values() if x is not None]
    lo, hi = sum(x < 0.5 for x in v), sum(x >= 0.5 for x in v)
    vd = "supports" if lo >= 4 else ("contradicts" if hi >= 4 else "inconclusive")
    return {"pbo": vals, "verdict": vd}


def _summ(cmp: dict, seg: str) -> dict:
    return {m: {k: r[seg].get(k) for k in ("n", "mean", "t", "p_gt0")} for m, r in cmp.items() if seg in r}


def _record(out: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = "data/research/modx/stage1 (series cache data/research/modx/series; trades data/research/xta/trades_crypto.parquet)"
    for hid, key, cmpk in (("H-MODX-1", "v1", "dens_vs_clim"), ("H-MODX-2", "v2", "dens_vs_har"), ("H-MODX-3", "v3", "sign_vs_base"),
                           ("H-MODX-4", "v4", "sign_vs_zoo")):
        for g, gr in out["groups"].items():
            v = gr[key]
            hv = v["verdict"]
            for seg in ("llm_in_sample", "clean_holdout"):
                if seg == "llm_in_sample":
                    seg_v = "supports" if v["is_pass"] else ("contradicts" if hv == "contradicts" else "inconclusive")
                else:
                    seg_v = "supports" if v["supporting"] else ("contradicts" if hv == "contradicts" else "inconclusive")
                record(hid, seg, seg_v, {"group": g, "hypothesis_verdict": hv, "supporting": v["supporting"], "is_pass_holm": v["is_pass"],
                                         "holm": v["families"], "variants": _summ(gr[cmpk], seg), "n_variants": out["n_variants"],
                                         "rows": gr["rows"]}, data=data, note="MODX stage 1; pooled DM-HAC per label time; Holm within K / R family")
    gt = out["gate"]
    if gt:
        for seg in ("llm_in_sample", "clean_holdout"):
            vd = "supports" if gt["supporting"] else ("contradicts" if gt["contradicting"] and seg == "llm_in_sample" else "inconclusive")
            record("H-MODX-5", seg, vd, {"supporting": gt["supporting"], "contradicting_is": gt["contradicting"],
                                         "variants": {k: v.get(seg) for k, v in gt["variants"].items()},
                                         "holm_is": gt["holm_is"], "base": gt["base_by_segment"], "n_trials_dsr": N_GATE,
                                         "sr_var": gt["sr_var"]}, data=data, note="spec A gate on the 8 stage-1 symbols")
    for hid, k in (("H-MODX-6", "h6"), ("H-MODX-7", "h7")):
        vd = out[k]["verdict"]
        for seg in ("llm_in_sample", "clean_holdout"):
            record(hid, seg, vd, S._jsonable(out[k]), data=data, note="assumption contrast")
    h8 = out["h8"]
    for seg in ("llm_in_sample", "clean_holdout"):
        record("H-MODX-8", seg, h8["by_segment"][seg], {"share_gt1": h8["share_gt1"], "n_fits": h8["n_fits"], "overall": h8["verdict"]},
               data=data, note="restart gain = best start minus first start training log-likelihood")
    record("H-MODX-9", "llm_in_sample", out["h9"]["verdict"], out["h9"], data=data, note="PBO by CSCV, 10 blocks of label days")


# ====================================================================================================== tables
def _f(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def tables(out: dict) -> str:
    L = ["# MODX stage 1 tables (generated by ai_trader.research.modx.stage1_analyse)", ""]
    for g, gr in out["groups"].items():
        L += [f"## {g}  (series: {', '.join(gr['series'])}; OOS rows IS {gr['rows']['llm_in_sample']}, HO {gr['rows']['clean_holdout']})", ""]
        for title, key, vk in (("density log score vs CLIM-t (mean nats per bar, pooled)", "dens_vs_clim", "v1"),
                               ("density log score vs HAR-t", "dens_vs_har", "v2"),
                               ("sign Brier skill vs BASE (Brier_BASE - Brier_model)", "sign_vs_base", "v3"),
                               ("sign Brier vs ZOO-logit", "sign_vs_zoo", "v4")):
            v = gr.get(vk, {})
            holm = {}
            for fam in v.get("families", {}).values():
                holm.update(fam["holm_p_gt0"])
            L += [f"### {title} - verdict {v.get('verdict', '-')}", "",
                  "| model | IS mean | IS DM t | IS Holm p | HO mean | HO t | HO p |", "|---|---|---|---|---|---|---|"]
            for m, r in gr[key].items():
                a, b = r.get("llm_in_sample", {}), r.get("clean_holdout", {})
                L.append(f"| {m} | {_f(a.get('mean'), 5)} | {_f(a.get('t'), 2)} | {_f(holm.get(m), 3) if m in holm else '-'} | "
                         f"{_f(b.get('mean'), 5)} | {_f(b.get('t'), 2)} | {_f(b.get('p_gt0'), 3)} |")
            L.append("")
        L += ["### calibration and residual diagnostics (llm_in_sample OOS)", "",
              "| model | mean LS | PIT KS p | Berkowitz p | median LB p (Phi^-1 PIT) | share ARCH-LM reject | Brier | ECE | resolution |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, c in gr["calib"].items():
            c = c.get("llm_in_sample", {})
            p, rel = c.get("pit", {}), c.get("rel", {})
            L.append(f"| {m} | {_f(c.get('mean_ls'))} | {_f(p.get('ks_p'), 3)} | {_f(p.get('berkowitz_p'), 3)} | {_f(c.get('median_lb_p'), 3)} | "
                     f"{_f(c.get('share_arch_reject'), 2)} | {_f(rel.get('brier'))} | {_f(rel.get('ece'))} | {_f(rel.get('res'), 5)} |")
        L += ["", "### model diagnostics (all folds)", "",
              "| variant | fits | errors | converged | restart gain >1 nat | nu at floor | boundary | min state duration (median, bars) | secs |",
              "|---|---|---|---|---|---|---|---|---|"]
        for vid, d in gr["diag"].items():
            L.append(f"| {vid} | {d['fits']} | {d['errors']} | {_f(d['conv_share'], 2)} | {_f(d['restart_gain_gt1_share'], 2)} | "
                     f"{_f(d['nu_floor_share'], 2)} | {_f(d['boundary_share'], 2)} | {_f(d['min_duration_median'], 1)} | {_f(d['secs_total'], 0)} |")
        L += ["", f"PBO density {_f(gr['pbo_density'].get('pbo'), 3)}; PBO sign {_f(gr['pbo_sign'].get('pbo'), 3)}", ""]
    gt = out.get("gate")
    if gt:
        L += ["## spec A gate (H-MODX-5; 8 symbols, 4h models)", "", f"base: {gt['base_by_segment']}", "",
              "| variant | IS n | IS kept | IS mean all | IS mean kept | IS mean rej | IS Delta | IS p(D<=0) | IS Holm | HO n | HO kept | HO Delta | HO p | HO mean kept |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for vid, o in gt["variants"].items():
            a, b = o.get("llm_in_sample", {}), o.get("clean_holdout", {})
            L.append(f"| {vid} | {a.get('n', '-')} | {_f(a.get('share_kept'), 2)} | {_f(a.get('mean_all'), 3)} | {_f(a.get('mean_kept'), 3)} | "
                     f"{_f(a.get('mean_rej'), 3)} | {_f(a.get('delta'), 3)} | {_f(a.get('p_le0'), 3)} | {_f(gt['holm_is'].get(vid), 3)} | "
                     f"{b.get('n', '-')} | {_f(b.get('share_kept'), 2)} | {_f(b.get('delta'), 3)} | {_f(b.get('p_le0'), 3)} | {_f(b.get('mean_kept'), 3)} |")
        L.append("")
    L += [f"H-MODX-6 (t > Gaussian): {out['h6']['verdict']}; wins {out['h6']['wins_is_holm_ho_pos']}; losses {out['h6']['losses_is_holm']}",
          f"H-MODX-7 (z > raw): {out['h7']['verdict']}; wins {out['h7']['wins_is_holm_ho_pos']}; losses {out['h7']['losses_is_holm']}",
          f"H-MODX-8 (restarts): {out['h8']}", f"H-MODX-9 (PBO): {out['h9']}", ""]
    return "\n".join(L)
