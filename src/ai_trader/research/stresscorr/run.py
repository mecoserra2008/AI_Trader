"""STRESSCORR tests (block STRESSCORR in research/hypotheses.yaml; code frozen at the premise commit): OSA-CORR-STRESS
(primary), TRT-STRESSCORR, REP-CORRST-BN. RB-1: refuses to start unless data/research/stresscorr/premise.json has all_pass
and the frozen pins (functions, input manifests) still match.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name stresscorr -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.stresscorr.run [osa trt rep]

Segments: llm_in_sample = outcome windows / halves before 2026-07-01, clean_holdout after (common.OSA_IS / OSA_HO,
TRT_HALVES, REP_IS / REP_HO).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.stresscorr import common as C
from ai_trader.research.stresscorr import data as D


def gate() -> dict:
    pr = C.gate()
    from ai_trader.research.stresscorr.premise import frozen_pins

    now = frozen_pins()
    bad = sorted(k for k, v in pr["pins"].items() if now.get(k) != v)
    if bad:
        raise SystemExit(f"STRESSCORR: frozen pins changed since the premise (RB-1): {bad}")
    return pr


def by_inputs() -> tuple[dict, np.ndarray, set[str]]:
    syms, _ = D.by_universe()
    P = D.build_panel("by", syms + [C.BTC], C.ms(2024, 12, 1), C.ms(2026, 12, 18, 21))
    return P, D.stress_for(P), set(syms) - {C.BTC}


def bn_inputs() -> tuple[dict, np.ndarray, set[str]]:
    Q = D.build_panel("bn", D.bn_universe(), C.ms(2021, 1, 1), C.BN_DATA_END)
    return Q, D.stress_for(Q), set(Q["symbols"]) - {C.BTC}


# ============================================================================ OSA-CORR-STRESS
def _per_origin(e: pl.DataFrame, pred: str, base: str = "L", y: str = "Y") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per origin (time order, >= MIN_COINS coins): Spearman(pred, y), Spearman(base, y), and their difference."""
    a, b, o = [], [], []
    for (org,), g in sorted(e.group_by("origin"), key=lambda x: x[0][0]):
        g = g.filter(pl.col(pred).is_not_nan() & pl.col(base).is_not_nan() & pl.col(y).is_not_nan())
        if g.height < C.MIN_COINS:
            continue
        a.append(C.spearman(g[pred].to_numpy(), g[y].to_numpy()))
        b.append(C.spearman(g[base].to_numpy(), g[y].to_numpy()))
        o.append(org)
    a, b = np.array(a), np.array(b)
    return np.array(o), a, b


def _confusion(pred: np.ndarray, y: np.ndarray) -> dict:
    p, t = pred > C.CORR_THR, y > C.CORR_THR
    return {"tp": int((p & t).sum()), "fp": int((p & ~t).sum()), "fn": int((~p & t).sum()), "tn": int((~p & ~t).sum())}


def osa_segment(rows: pl.DataFrame, seed: int, sect: dict | None = None) -> dict:
    e = rows.filter(pl.col("L").is_not_nan() & pl.col("S").is_not_nan() & pl.col("Y").is_not_nan())
    o, rs, rl = _per_origin(e, "S")
    d = rs - rl
    mt = C.mean_test(d, seed=seed)
    keep = e.filter(pl.col("origin").is_in(o.tolist()))
    L, S, Y = (keep[c].to_numpy() for c in ("L", "S", "Y"))
    mL, mS = C.misclass(L, Y), C.misclass(S, Y)
    red = (1.0 - mS / mL) if (mL and mS is not None) else None
    out = {"test": mt, "origins": int(len(o)), "coin_origins": keep.height, "mean_spearman_S": float(rs.mean()) if len(rs) else None,
           "mean_spearman_L": float(rl.mean()) if len(rl) else None, "misclass_L": mL, "misclass_S": mS, "misclass_reduction": red,
           "confusion_L": _confusion(L, Y), "confusion_S": _confusion(S, Y), "per_origin": {"origin": [C.iso(x) for x in o], "d": d.tolist()},
           "breakeven_switch_share": float(np.mean((S > C.CORR_THR) != (L > C.CORR_THR))) if keep.height else None}
    out["pass"] = bool(mt["pass_mean"] and red is not None and red >= C.MISCLASS_CUT)
    out["fail"] = bool(mt["contra"])
    # ---- arms (reported labels, not the verdict)
    arms = {}
    nb = e.filter(pl.col("L") <= C.CORR_THR)
    _o, a1, b1 = _per_origin(nb, "S")
    arms["non_btc_beta_only"] = {"test": C.mean_test(a1 - b1, seed=seed + 1), "origins": int(len(_o))}
    for lab, pred, base in (("S1440_vs_L", "S1440", "L"), ("L2160_vs_L (window length)", "L2160", "L"), ("S_vs_L2160 (stress vs same window)", "S", "L2160")):
        _o, a2, b2 = _per_origin(e, pred, base)
        arms[lab] = {"test": C.mean_test(a2 - b2, seed=seed + 2), "origins": int(len(_o)), "mean_spearman_pred": float(a2.mean()) if len(a2) else None,
                     "mean_spearman_base": float(b2.mean()) if len(b2) else None}
    # Forbes-Rigobon-adjusted 0.7 cut (stress label and truth adjusted with their windows' BTC variance ratio)
    Sa, Ya = C.fr_adjust(S, keep["kS"].to_numpy()), C.fr_adjust(Y, keep["kY"].to_numpy())
    mLa, mSa = C.misclass(L, Ya), C.misclass(Sa, Ya)
    arms["fr_adjusted_cut"] = {"misclass_L": mLa, "misclass_S_fr": mSa, "reduction": (1 - mSa / mLa) if mLa else None,
                               "share_truth_above_0.7_raw": float(np.mean(Y > C.CORR_THR)), "share_truth_above_0.7_fr": float(np.mean(Ya > C.CORR_THR)),
                               "median_kS": float(np.median(keep["kS"].to_numpy())), "median_kY": float(np.median(keep["kY"].to_numpy()))}
    if sect:
        ss = e.with_columns(pl.col("sym").replace_strict(sect, default=None, return_dtype=pl.String).alias("sector")).filter(pl.col("sector").is_not_null())
        ss = ss.with_columns(pl.col("S").median().over(["origin", "sector"]).alias("S_sector"))
        _o, a3, b3 = _per_origin(ss, "S_sector")
        arms["sector_median_S_vs_L"] = {"test": C.mean_test(a3 - b3, seed=seed + 3), "origins": int(len(_o)), "coins": int(ss["sym"].n_unique()),
                                        "note": "config/sectors.yaml labels as of 2026-11-08 (not point in time)"}
    out["arms"] = arms
    return out


def osa() -> dict:
    gate()
    P, st, crypto = by_inputs()
    sect = D.sectors()
    res = {"segments": {}}
    for k, (seg, (lo, hi)) in enumerate((("IS", C.OSA_IS), ("HO", C.OSA_HO))):
        rows = D.osa_rows(P, st, lo, hi, crypto, with_target=True)
        res["segments"][seg] = osa_segment(rows, C.SEED + 10 + 100 * k, sect)
        rows.write_parquet(C.guard(C.OUT / f"osa_rows_{seg}.parquet"))
    del P
    Q, sq, cq = bn_inputs()
    res["binance_arm"] = {}
    for k, (seg, (lo, hi)) in enumerate((("IS", C.REP_IS), ("HO", C.REP_HO))):
        rows = D.osa_rows(Q, sq, lo, hi, cq, with_target=True)
        r = osa_segment(rows, C.SEED + 20 + 100 * k, None)
        r.pop("per_origin", None)
        res["binance_arm"][seg] = r
    a, b = res["segments"]["IS"], res["segments"]["HO"]
    va, vb, ov = C.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
    res["verdicts"] = {"IS": va, "HO": vb, "overall": ov}
    ps = [x["test"]["decisive_p"] for x in (a, b)]
    pa = [x["test"]["p_hac"] for x in (a, b)]
    res["decisive_p"] = max(p if p is not None else 1.0 for p in ps)
    res["decisive_p_analytic"] = max(p if p is not None else 1.0 for p in pa)
    C.save("res_osa.json", res)
    return res


# ============================================================================ TRT-STRESSCORR
CTRL = ("ua", "lsig", "lturn", "lage")


def _prep(u: pl.DataFrame) -> pl.DataFrame:
    u = u.filter(pl.col("bars_ok") & (pl.col("nst") >= C.TRT_MIN_STRESS) & (pl.col("nst_2") >= C.TRT_MIN_STRESS))
    for sfx in ("", "_2"):
        u = u.with_columns(pl.Series(f"us{sfx}", C.u_tr(u[f"s{sfx}"].to_numpy())), pl.Series(f"ua{sfx}", C.u_tr(u[f"a{sfx}"].to_numpy())),
                           pl.Series(f"zs{sfx}", np.arctanh(np.clip(u[f"s{sfx}"].to_numpy(), -0.999999, 0.999999))),
                           pl.Series(f"za{sfx}", np.arctanh(np.clip(u[f"a{sfx}"].to_numpy(), -0.999999, 0.999999))))
        u = u.with_columns((pl.col(f"za{sfx}") ** 2).alias(f"za2{sfx}"))
    need = [f"{c}{s}" for c in ("us",) + CTRL for s in ("", "_2")]
    return u.filter(pl.all_horizontal([pl.col(c).is_not_nan() & pl.col(c).is_not_null() for c in need]))


def _arr(u: pl.DataFrame, cols, sfx: str = "") -> np.ndarray:
    return np.column_stack([u[f"{c}{sfx}"].to_numpy().astype(float) for c in cols])


def _trait(u: pl.DataFrame, y: str, cols, seed: int) -> dict:
    from ai_trader.research.tftrait.common import halves_trait

    if u.height < 10:
        return {"n": u.height, "rho": None, "rule": {"pass": False, "fail": False}}
    t = halves_trait(u[y].to_numpy().astype(float), _arr(u, cols), u[f"{y}_2"].to_numpy().astype(float), _arr(u, cols, "_2"),
                     C.TRT_TARGET, C.TRT_CONTRA, lb_bar=C.TRT_LB, seed=seed)
    return t | {"rule": C.trait_rule(t)}


def _slim(t: dict) -> dict:
    return {k: t.get(k) for k in ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "rule")}


def _sector_dummies(u: pl.DataFrame, sect: dict) -> tuple[pl.DataFrame, list[str]]:
    lab = [sect.get(s) for s in u["sym"].to_list()]
    cnt: dict = {}
    for x in lab:
        cnt[x] = cnt.get(x, 0) + 1
    keep = sorted(k for k, v in cnt.items() if k is not None and v >= 10)
    cols = []
    for k in keep[1:]:
        c = f"sec_{k}"
        v = np.array([1.0 if x == k else 0.0 for x in lab])
        u = u.with_columns(pl.Series(c, v), pl.Series(f"{c}_2", v))
        cols.append(c)
    return u, cols


def trt_segment(P: dict, st: np.ndarray, crypto: set[str], halves, min_bars: int, launch: dict, seed: int, sect: dict | None) -> dict:
    u = _prep(D.trt_units(P, st, halves, min_bars, crypto, launch, with_target=True))
    prim = _trait(u, "us", CTRL, seed)
    out = {"primary": prim, "units": u["sym"].to_list(), "halves": [C.iso(halves[0][0]), C.iso(halves[0][1]), C.iso(halves[1][1])]}
    out |= prim["rule"]
    arms = {"no_allhour_control (u(s) on lsig, lturn, lage)": _slim(_trait(u, "us", CTRL[1:], seed + 1)),
            "fisher_z_quadratic (z(s) on z(a), z(a)^2, lsig, lturn, lage)": _slim(_trait(u, "zs", ("za", "za2") + CTRL[1:], seed + 2))}
    if sect:
        us, cols = _sector_dummies(u, sect)
        arms["sector_dummies"] = _slim(_trait(us, "us", CTRL + tuple(cols), seed + 3)) | {"sectors": cols}
    # size: half-2 stress correlation of the top vs bottom quintile of the half-1 residual (correlation units)
    if u.height >= 25:
        from ai_trader.research.tftrait.common import resid

        r1 = resid(u["us"].to_numpy(), _arr(u, CTRL))
        q20, q80 = np.quantile(r1, [0.2, 0.8])
        s2, a2 = u["s_2"].to_numpy(), u["a_2"].to_numpy()
        arms["size"] = {"top_q_h2_s_minus_a": float((s2 - a2)[r1 >= q80].mean()), "bottom_q_h2_s_minus_a": float((s2 - a2)[r1 <= q20].mean()),
                        "top_q_h2_s": float(s2[r1 >= q80].mean()), "bottom_q_h2_s": float(s2[r1 <= q20].mean()),
                        "share_h2_s_above_0.7_where_a_below_0.7": float(np.mean(s2[a2 <= C.CORR_THR] > C.CORR_THR)) if (a2 <= C.CORR_THR).any() else None}
    arms["pooled"] = {"median_s_h1": float(u["s"].median()), "median_a_h1": float(u["a"].median()), "median_s_h2": float(u["s_2"].median()),
                      "median_a_h2": float(u["a_2"].median()), "median_nst_h1": float(u["nst"].median()), "median_nst_h2": float(u["nst_2"].median())}
    out["arms"] = arms
    return out


def trt() -> dict:
    pr = gate()
    P, st, crypto = by_inputs()
    lm, _ = D.launch_map(sorted(crypto))
    sect = D.sectors()
    res = {"segments": {}}
    for k, seg in enumerate(("IS", "HO")):
        r = trt_segment(P, st, crypto, C.TRT_HALVES[seg], C.TRT_MIN_BARS[seg], lm, C.SEED + 30 + 100 * k, sect)
        if len(r["units"]) > pr["trt_units"][seg]:
            raise SystemExit(f"TRT-STRESSCORR {seg}: more units than the premise counted (RB-1)")
        res["segments"][seg] = r
    del P
    Q, sq, cq = bn_inputs()
    res["binance_arm"] = {}
    for k, seg in enumerate(("IS", "HO")):
        r = trt_segment(Q, sq, cq, C.TRT_HALVES[seg], C.TRT_MIN_BARS[seg], {}, C.SEED + 40 + 100 * k, None)
        res["binance_arm"][seg] = {"primary": _slim(r["primary"]), "n_units": len(r["units"]), "pass": r["pass"], "fail": r["fail"]}
    r = trt_segment(Q, sq, cq, C.BN_IS_HALVES, C.TRT_MIN_BARS["IS"], {}, C.SEED + 47, None)
    res["binance_arm"]["IS_long_halves_2021_2026"] = {"primary": _slim(r["primary"]), "n_units": len(r["units"]), "pass": r["pass"], "fail": r["fail"]}
    a, b = res["segments"]["IS"], res["segments"]["HO"]
    va, vb, ov = C.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
    res["verdicts"] = {"IS": va, "HO": vb, "overall": ov}
    res["decisive_p"] = max(x["decisive_p"] if x["decisive_p"] is not None else 1.0 for x in (a, b))
    res["decisive_p_analytic"] = max(x["decisive_p_analytic"] if x["decisive_p_analytic"] is not None else 1.0 for x in (a, b))
    C.save("res_trt.json", res)
    return res


# ============================================================================ REP-CORRST-BN
def rep_segment(df: pl.DataFrame, lo: int, hi: int, seed: int) -> dict:
    from ai_trader.research.gateaud import corr as G

    s = G.segment_stat(df, lo, hi)
    q = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
    by = q.group_by("origin").agg((pl.col("stress_corr") > C.CORR_THR).sum().alias("c"), pl.len().alias("n")).sort("origin")
    bs = C.ratio_block_boot(by["c"].to_numpy(), by["n"].to_numpy(), seed=seed)
    sh = s["share"]
    p_b = float((1 + np.sum(bs - sh >= sh - C.REP_LB)) / (1 + len(bs))) if (len(bs) and sh >= C.REP_BAR) else 1.0
    lb_b, ub_b = (float(np.percentile(bs, 5)), float(np.percentile(bs, 95))) if len(bs) else (None, None)
    p_an = s["p"]
    out = {"stat": s, "boot": {"n_draws": int(len(bs)), "lb05": lb_b, "ub95": ub_b, "p": p_b, "block": C.block_len(by.height)},
           "decisive_p": max(p_an, p_b), "p_analytic": p_an}
    out["pass"] = bool(s["pass"] and lb_b is not None and lb_b > C.REP_LB)
    out["fail"] = bool(s["fail"] and ub_b is not None and ub_b < C.REP_BAR)
    return out


def _fr_share(P: dict, st: np.ndarray, df: pl.DataFrame, lo: int, hi: int) -> dict:
    """GATEAUD's post hoc Forbes-Rigobon reading (descriptive arm): share of non-btc_beta rows with rho* > 0.7."""
    ts, R = P["ts"], P["R"]
    dl = {}
    for o in df["origin"].unique().to_list():
        i = int(np.searchsorted(ts, o))
        x, s = R[i:i + C.CORR_W, 0], st[i:i + C.CORR_W]
        ok = np.isfinite(x)
        dl[o] = float(np.nanvar(x[s & ok]) / np.nanvar(x[ok]) - 1.0)
    d2 = df.with_columns(pl.col("origin").replace_strict(dl, return_dtype=pl.Float64).alias("delta"))
    d2 = d2.with_columns((pl.col("stress_corr") / (1 + pl.col("delta") * (1 - pl.col("stress_corr") ** 2)).sqrt()).alias("rho_fr"))
    q = d2.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
    return {"share_raw": float((q["stress_corr"] > 0.7).mean()), "share_fr": float((q["rho_fr"] > 0.7).mean()),
            "median_delta": float(np.median([dl[o] for o in q["origin"].unique().to_list()])) if q.height else None}


def rep() -> dict:
    from ai_trader.research.gateaud import corr as G

    gate()
    Q, sq, _cq = bn_inputs()
    P = {"symbols": Q["symbols"], "ts": Q["ts"], "R": Q["R"], "first": Q["first"]}
    cls = G.classify_all(P, C.REP_IS[0], C.REP_HO[1])
    df = G.outcomes(P, cls)
    df.write_parquet(C.guard(C.OUT / "rep_rows.parquet"))
    res = {"segments": {}}
    for k, (seg, (lo, hi)) in enumerate((("IS", C.REP_IS), ("HO", C.REP_HO))):
        r = rep_segment(df, lo, hi, C.SEED + 50 + 100 * k)
        r["arm_fr_posthoc_reading"] = _fr_share(P, sq, df, lo, hi)
        res["segments"][seg] = r
    # arm: the parent's period on Bybit's by1h coins is H-AUD-CORR itself (lake); a Bybit by1h version for scale
    a, b = res["segments"]["IS"], res["segments"]["HO"]
    va, vb, ov = C.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
    res["verdicts"] = {"IS": va, "HO": vb, "overall": ov}
    res["decisive_p"] = max(a["decisive_p"], b["decisive_p"])
    res["decisive_p_analytic"] = max(a["p_analytic"], b["p_analytic"])
    C.save("res_rep.json", res)
    return res


if __name__ == "__main__":
    for a in (sys.argv[1:] or ["osa", "trt", "rep"]):
        r = {"osa": osa, "trt": trt, "rep": rep}[a]()
        print(a, r["verdicts"], "decisive p", r["decisive_p"], flush=True)
