"""POSFAC result rows (block POS, registered 3c35c03): one llm_in_sample and one clean_holdout row per id, failures included,
plus D-POS-0 (descriptive). Verdicts by the block SEGMENT RULE (H-POS-1 unadjusted; the 7 secondaries Holm-adjusted in the IS).
Every row carries top-level `tier3a: false` (measurement ids; META2 rule 3). A copy of every written row goes to
scratchpad/posfac/out/result_rows.jsonl so the commit appends exactly these lines to the HEAD blob.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.posfac.record [--dry]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research import hypotheses as H
from ai_trader.research.posfac import common as C

DATA = "scratchpad/posfac/out/"
SEGS = ("llm_in_sample", "clean_holdout")
NESTED = {"H-POS-1": "pos1", "H-POS-1b": "pos1b", "H-POS-1P": "pos1p", "H-POS-1L": "pos1l", "H-POS-3": "pos3"}


def _r(x, n=6):
    if isinstance(x, float):
        return round(x, n) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    return x


def stats() -> dict:
    """Per id and segment: (mean, p_one, p_neg, metrics) with the registered statistic."""
    fc, vo, ld = C.load("forecast.json"), C.load("vol.json"), C.load("lead.json")
    out = {}
    for hid in NESTED:
        v = fc["tests"][hid]
        out[hid] = {}
        for s in SEGS:
            r = v[s]
            m = {k: r[k] for k in ("n_rows", "n_origins", "brier_base", "brier_aug", "brier_markov", "skill_vs_base", "dm", "cw", "sr_ann_d", "bottom", "top", "per_coin")}
            if hid == "H-POS-1":
                m["context_pooled_L20_F1_72h"] = v["context_pooled_L20_F1_72h"][s]
            out[hid][s] = (r["dm"]["mean"], r["dm"]["p_one"], r["dm"]["p_neg"], m)
        out[hid]["coefs"] = v["coefs"]
        if "pca_loadings" in v:
            out[hid]["pca_loadings"] = v["pca_loadings"]
    out["H-POS-2"] = {}
    for s in SEGS:
        b = vo["arms"]["block"][s]
        m = {**b, "arms_no_verdict": {k: {"dm_t": vo["arms"][k][s]["dm"]["t"], "qlike_aug": vo["arms"][k][s]["qlike_aug"]} for k in vo["arms"] if k != "block"},
             "relead_note": "the funding_only arm partly re-reads H-LEV6's exploratory finding (seen 2026-11-10 in both segments)"}
        if s == "llm_in_sample":
            m["is_ols_dk_descriptive"] = vo["is_ols_dk"]
        out["H-POS-2"][s] = (b["dm"]["mean"], b["dm"]["p_one"], b["dm"]["p_neg"], m)
    out["H-POS-4"] = {s: (ld["H-POS-4"][s]["sum_drr"], ld["H-POS-4"][s]["p_one"], ld["H-POS-4"][s]["p_neg"], ld["H-POS-4"][s]) for s in SEGS}
    out["H-POS-5"] = {s: (ld["H-POS-5"][s]["dm"]["mean"], ld["H-POS-5"][s]["dm"]["p_one"], ld["H-POS-5"][s]["dm"]["p_neg"], ld["H-POS-5"][s]) for s in SEGS}
    return out


def dsr(n_trials: int) -> dict:
    from ai_trader.research.metals import book as MB

    x = pl.read_parquet(C.out("d_pos1.parquet")).filter(pl.col("seg") == "llm_in_sample")["d"].to_numpy()
    srs = []
    for nm in NESTED.values():
        d = pl.read_parquet(C.out(f"d_{nm}.parquet")).filter(pl.col("seg") == "llm_in_sample")["d"].to_numpy()
        srs.append(float(d.mean() / d.std(ddof=1) * np.sqrt(1095)))
    return {**MB.dsr(x, srs, n_trials, 1095.0), "variant_sr_ann": dict(zip(NESTED, srs, strict=True))}


def verdicts(S: dict) -> dict:
    p_is = {h: S[h]["llm_in_sample"][1] for h in C.SECONDARIES}
    adj, q = C.holm(p_is), C.bh(p_is)
    V = {}
    for h in ("H-POS-1", *C.SECONDARIES):
        mi, pi, ni, _ = S[h]["llm_in_sample"]
        mh, ph, nh, _ = S[h]["clean_holdout"]
        vi = C.seg_verdict(mi, pi, ni, None if h == "H-POS-1" else adj[h])
        vh = C.seg_verdict(mh, ph, nh)
        V[h] = {"llm_in_sample": vi, "clean_holdout": vh, "overall": C.overall(vi, vh), "p_is": pi, "p_is_holm": adj.get(h), "q_is_bh": q.get(h), "p_ho": ph}
    return V


def _write(hid: str, seg: str, verdict: str, metrics: dict, note: str, dry: bool) -> dict:
    metrics = {"tier3a": False, **metrics}
    if dry:
        return {"id": hid, "segment": seg, "verdict": verdict}
    row = H.record(hid, seg, verdict, _r(C.jsonable(metrics)), note=note, data=DATA)
    with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


NOTES = {
    "H-POS-1": "Primary. Nested walk-forward logistic (F1 design at 72h, BTC+ETH rows with a finite factor), DM NW lag 9 on per-origin mean regime-class Brier difference; Clark-West reported. Segment verdict = registered DM rule.",
    "H-POS-1b": "Arm at F1's published 24h horizon (NW lag 6). IS verdict uses the Holm-adjusted p over the 7 secondaries.",
    "H-POS-1P": "Arm: walk-forward PC1 of z1..z5 (loadings per refit in metrics). DM negative in nested models partly reflects estimation noise; the Clark-West t is reported alongside.",
    "H-POS-1L": "Arm: BTC/ETH market factor on the 18 other L20 coins. DM negative in nested models partly reflects estimation noise (Clark-West t reported).",
    "H-POS-2": "Crowding block vs log-HAR + DVOL, 7d RV QLIKE, monthly expanding refits. The funding-only arm (no verdict) partly re-reads H-LEV6's exploratory finding (META2 rule 8).",
    "H-POS-3": "Binance 24h taker-buy imbalance added to the F1 design at 72h, L20 pooled.",
    "H-POS-4": "Per-segment pooled OLS, Driscoll-Kraay lag 3, one-sided t on the summed dRR25_30 coefficients (registered sign +).",
    "H-POS-5": "Premium nowcast; implementation note: the 4th 1h bar closes at the origin and is known 2 s later, so the knowledge check allows 60 s (decision at origin + 60 s). Linear OLS ignores Bybit's clamp dead zone (exploratory explanation in the report).",
}


def run(dry: bool = False) -> dict:
    from ai_trader.research import ledger as L

    S = stats()
    V = verdicts(S)
    ids_left = 9                                            # this block's ids not yet recorded at the DSR moment
    n = L.n_trials("FORECAST") + ids_left
    D = dsr(n)
    fc = C.load("forecast.json")
    rows = []
    desc = {"descriptive": True, "reproduce_f1": fc["reproduce"], "factor": fc["descriptives"], "coverage": C.load("data_coverage.json")}
    for s in SEGS:
        rows.append(_write("D-POS-0", s, "inconclusive", desc, "Descriptive (no verdict): FUNDR-F1/F2 reproduced exactly (max |diff| 0.0); f24 PIT recheck exact; factor inputs, correlations, ADF/KPSS (all z and F fail KPSS: persistent, AR(1) ~0.97 at 8h).", dry))
    for h in ("H-POS-1", *C.SECONDARIES):
        for s in SEGS:
            mean, p, pn, m = S[h][s]
            met = {"registered_stat_mean": mean, "p_one": p, "p_neg": pn, "segment_verdict": V[h][s], "overall": V[h]["overall"], **m}
            if s == "llm_in_sample" and h != "H-POS-1":
                met["p_holm_7"] = V[h]["p_is_holm"]
                met["q_bh_7"] = V[h]["q_is_bh"]
            if h == "H-POS-1":
                met["dsr"] = D
                met["coefs"] = S[h]["coefs"]
            if "pca_loadings" in S[h]:
                met["pca_loadings"] = S[h]["pca_loadings"]
            rows.append(_write(h, s, V[h][s], met, NOTES[h] + f" Overall: {V[h]['overall']}.", dry))
    res = {"verdicts": V, "dsr": D, "n_rows": len(rows)}
    C.save("verdicts.json", res)
    return res


if __name__ == "__main__":
    r = run("--dry" in sys.argv)
    print(json.dumps(_r(C.jsonable(r)), indent=1))
