"""READAUD verdicts: Holm over the fixed secondary set per segment, Sidak at the ledger N, analytic cross-checks, result rows
(hypotheses.record) and diary entries. Writes the exact appended lines to data/research/readaud/appended_*.txt so the
results commit can stage origin's blobs plus only these bytes (AC-1).

    .venv/Scripts/python.exe scripts/ops/governor.py lock results -- .venv/Scripts/python.exe -m ai_trader.research.readaud.record
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import diary
from ai_trader.research import ledger as LG
from ai_trader.research.hypotheses import record
from ai_trader.research.readaud import common as C
from ai_trader.research.readaud import fread as F

REG = "a90031d"
S = ["H-AUD-FREAD-24H", "H-AUD-FREAD-7D", "H-AUD-FREAD-PRED", "H-REP-LQ4F", "H-TRT-WKND", "H-MEC-MARK", "H-AUD-RSF", "H-TRT-BASIS"]
CLEAN_ONLY = {"H-AUD-FREAD-PRED", "H-REP-LQ4F", "H-MEC-MARK", "H-TRT-BASIS"}
FAMILY = {"H-AUD-FREAD": "FORECAST", **{k: "FORECAST" for k in S}}


def sign_test_clusters(y: np.ndarray, g: np.ndarray, thr: float) -> dict:
    """Cluster-level sign test: share of clusters whose median y < thr; binomial one-sided p (H0: share <= 1/2)."""
    ug, inv = np.unique(g, return_inverse=True)
    below = 0
    for k in range(len(ug)):
        below += np.median(y[inv == k]) < thr
    return {"clusters": int(len(ug)), "below": int(below), "p_binom": float(stats.binomtest(below, len(ug), 0.5, "greater").pvalue)}


def fread_checks() -> dict:
    df = pl.read_parquet(C.OUT / "fread_origins.parquet")
    el = F.eligible(df)
    out = {}
    for arm in ("7D_LAST", "24H_LAST", "7D_MEAN7"):
        for sg in ("IS", "HO"):
            y, g = F.arm_values(el.filter(pl.col("seg") == sg), arm)
            out[f"{arm}_{sg}"] = sign_test_clusters(y, g, F.THR)
    pr = pl.read_parquet(C.OUT / "fread_pred.parquet")
    for part in ("A", "B"):
        x = pr.filter(pl.col("part") == part)
        y = F.log_ratio(x["real"].to_numpy(), x["implied"].to_numpy())
        out[f"PRED_{part}"] = sign_test_clusters(y, C.day_id(x["t"].to_numpy()), F.THR)
    return out


def main(dry: bool = False) -> dict:
    fr, pr = C.load_json("fread.json"), C.load_json("fread_pred.json")
    wk, mk, rs, bs, lq = (C.load_json(f) for f in ("wknd.json", "mark.json", "rsf.json", "basis.json", "lq4f.json"))
    d0a, d0b = C.load_json("d0.json"), C.load_json("d0_b.json")
    dc, dx = C.load_json("dcell.json"), C.load_json("dxs.json")
    chk = fread_checks()
    N_F = LG.n_trials("FORECAST") + 9          # + the nine READAUD H-ids tested here (FORECAST via DESKAUD / TRAIT / lq2_validation)
    N_P = LG.n_trials("PROGRAM") + 12          # + the nine H-ids and three D-ids recorded here
    thr = F.THR

    # ---------------- per-id segment p (registered direction) and opposite p
    P = {"IS": {}, "HO": {}}
    OPP = {"IS": {}, "HO": {}}
    for hid, arm in (("H-AUD-FREAD", "7D_LAST"), ("H-AUD-FREAD-24H", "24H_LAST"), ("H-AUD-FREAD-7D", "7D_MEAN7")):
        for sg in ("IS", "HO"):
            P[sg][hid], OPP[sg][hid] = fr[arm][sg]["p_reg"], fr[arm][sg]["p_opp"]
    # WKND: IS decisive = 2 x min p_gt over days; HO = p_gt of the day that passed IS (none passed -> doubled min, reported)
    wis = {d: wk[d]["IS"]["dm_vs_live"] for d in ("Sat", "Sun")}
    who = {d: wk[d]["HO"]["dm_vs_live"] for d in ("Sat", "Sun")}
    P["IS"]["H-TRT-WKND"] = min(1.0, 2 * min(wis[d]["p_gt"] for d in wis))
    P["HO"]["H-TRT-WKND"] = min(1.0, 2 * min(who[d]["p_gt"] for d in who))
    OPP["IS"]["H-TRT-WKND"] = min(1.0, 2 * min(wis[d]["p_lt"] for d in wis))
    OPP["HO"]["H-TRT-WKND"] = min(1.0, 2 * min(who[d]["p_lt"] for d in who))
    # RSF: Holm over the two flags in IS; HO = the IS-passing flag and side
    p_is_flags = {k: rs[k]["IS"]["p_outside"] for k in ("24h", "4h")}
    hf = C.holm(p_is_flags)
    best = min(hf, key=hf.get)
    P["IS"]["H-AUD-RSF"] = hf[best]
    P["HO"]["H-AUD-RSF"] = rs[best]["HO"]["p_outside"] if rs[best]["HO"]["side"] == rs[best]["IS"]["side"] else 1.0
    inside_both = all(rs[k]["IS"]["ci90"][0] >= 0.77 and rs[k]["IS"]["ci90"][1] <= 1.3 for k in ("24h", "4h"))
    # clean-only decisive p
    P["HO"]["H-AUD-FREAD-PRED"] = max(pr["A"]["p_reg"], pr["B"]["p_reg"])
    P["HO"]["H-REP-LQ4F"] = lq["p_reg"]
    P["HO"]["H-MEC-MARK"] = max(mk["crypto"]["A"]["p_reg"], mk["crypto"]["B"]["p_reg"])
    P["HO"]["H-TRT-BASIS"] = bs["crypto"]["p_reg"]
    for k in CLEAN_ONLY:
        P["IS"][k] = 1.0
    H = {sg: C.holm({k: P[sg][k] for k in S}) for sg in ("IS", "HO")}

    V: dict[str, dict] = {}

    def two_seg(hid: str, med_ok_is: bool, med_ok_ho: bool, p_is: float, p_ho: float, opp_is: float, opp_ho: float) -> dict:
        vis = C.seg_is(med_ok_is, p_is, opp_is)
        vho = C.seg_ho(vis, med_ok_ho, p_ho, opp_ho)
        return {"IS": vis, "HO": vho, "overall": C.overall(vis, vho)}

    # primary (raw p)
    a = fr["7D_LAST"]
    V["H-AUD-FREAD"] = two_seg("H-AUD-FREAD", a["IS"]["median"] < thr, a["HO"]["median"] < thr, a["IS"]["p_reg"], a["HO"]["p_reg"],
                               a["IS"]["p_opp"], a["HO"]["p_opp"])
    for hid, arm in (("H-AUD-FREAD-24H", "24H_LAST"), ("H-AUD-FREAD-7D", "7D_MEAN7")):
        a = fr[arm]
        V[hid] = two_seg(hid, a["IS"]["median"] < thr, a["HO"]["median"] < thr, H["IS"][hid], H["HO"][hid], a["IS"]["p_opp"], a["HO"]["p_opp"])
    # WKND (contradicts on the doubled opposite p)
    # registered: supports per the STD rule on the decisive p; contradicts iff either day's doubled p_lt < 0.05 in a segment
    d_is = min(wis, key=lambda d: wis[d]["p_gt"])
    w_is = ("supports" if H["IS"]["H-TRT-WKND"] < C.ALPHA and wis[d_is]["mean_d"] > 0
            else ("contradicts" if OPP["IS"]["H-TRT-WKND"] < C.ALPHA else "inconclusive"))
    w_ho = ("supports" if w_is == "supports" and who[d_is]["p_gt"] < C.ALPHA and H["HO"]["H-TRT-WKND"] < C.ALPHA
            else ("contradicts" if OPP["HO"]["H-TRT-WKND"] < C.ALPHA else "inconclusive"))
    V["H-TRT-WKND"] = {"IS": w_is, "HO": w_ho, "overall": C.overall(w_is, w_ho)}
    # RSF
    vis = "supports" if H["IS"]["H-AUD-RSF"] < C.ALPHA else ("contradicts" if inside_both else "inconclusive")
    vho = "supports" if vis == "supports" and H["HO"]["H-AUD-RSF"] < C.ALPHA else "inconclusive"
    V["H-AUD-RSF"] = {"IS": vis, "HO": vho, "overall": C.overall(vis, vho)}
    # clean-only
    ok = pr["A"]["median"] < thr and pr["B"]["median"] < thr and H["HO"]["H-AUD-FREAD-PRED"] < C.ALPHA
    V["H-AUD-FREAD-PRED"] = {"HO": "supports" if ok else ("contradicts" if pr["A"]["p_opp"] < C.ALPHA and pr["B"]["p_opp"] < C.ALPHA else "inconclusive")}
    ok = lq["matched"] >= 30 and lq["mean"] > 0 and lq["halves"]["first"]["mean"] > 0 and lq["halves"]["second"]["mean"] > 0 and H["HO"]["H-REP-LQ4F"] < C.ALPHA
    V["H-REP-LQ4F"] = {"HO": "supports" if ok else ("contradicts" if lq.get("p_opp", 1) < C.ALPHA else "inconclusive")}
    mc = mk["crypto"]
    ok = mc["A"]["share"] >= 0.02 and mc["B"]["share"] >= 0.02 and H["HO"]["H-MEC-MARK"] < C.ALPHA
    V["H-MEC-MARK"] = {"HO": "supports" if ok else ("contradicts" if mc["A"]["p_opp"] < C.ALPHA and mc["B"]["p_opp"] < C.ALPHA else "inconclusive")}
    bc = bs["crypto"]
    ok = bc["rho"] >= 0.5 and bc["q10"] > 0.3 and H["HO"]["H-TRT-BASIS"] < C.ALPHA
    V["H-TRT-BASIS"] = {"HO": "supports" if ok else ("contradicts" if bc["p_opp"] < C.ALPHA and bc["rho"] < 0.3 else "inconclusive")}
    for k in CLEAN_ONLY:
        V[k]["overall"] = V[k]["HO"]

    # ---------------- analytic cross-checks (survive any N) and Sidak
    from ai_trader.research.life.common import cluster_mean

    rows_lq = None
    checks = {"fread": chk}
    mu = pl.read_parquet(C.OUT / "mark_units.parquet").filter(pl.col("cls") == "crypto")
    for part, (lo, hi) in (("A", (C.utc(2026, 10, 8), C.utc(2026, 11, 15))), ("B", (C.utc(2026, 11, 15), C.utc(2026, 12, 26)))):
        x = mu.filter((pl.col("t") >= C.ms(lo)) & (pl.col("t") < C.ms(hi)))
        cm = cluster_mean(x["dis"].to_numpy().astype(float) - 0.01, C.day_id(x["t"].to_numpy()))
        checks[f"mark_{part}"] = {"t_vs_1pct": cm["t"], "p_gt": cm["p_gt"], "G": cm["G"]}
    bsd = bs["crypto"]
    z = (math.atanh(min(bsd["rho"], 0.999)) - math.atanh(0.3)) * math.sqrt(bsd["n"] - 3)
    checks["basis_fisher_z_vs_0.3"] = {"z": z, "p": float(stats.norm.sf(z))}
    for k in ("4h",):
        for sg in ("IS", "HO"):
            r = rs[k][sg]
            sd = (r["ci90"][1] - r["ci90"][0]) / (2 * 1.645)
            zz = (r["ratio"] - 1.3) / sd
            checks[f"rsf_{k}_{sg}_z_vs_1.3"] = {"z": zz, "p": float(stats.norm.sf(zz))}
    checks["lq4f_t"] = {"note": "day-cluster t of the mean difference", **{kk: lq.get(kk) for kk in ("mean", "ci95", "days")}}
    _ = rows_lq

    def sid(p):
        return {"sidak_family": C.sidak(p, N_F), "sidak_program": C.sidak(p, N_P)}

    out = {"N_FORECAST": N_F, "N_PROGRAM": N_P, "P": P, "holm": H, "verdicts": V, "checks": checks}
    C.save("verdicts.json", out)
    if dry:
        return out

    # ---------------- record
    rows: list[dict] = []
    base = {"registered": REG, "tier3a_eligible": False, "tier3a": False, "family_N": N_F, "program_N": N_P}
    dq = {"registered": REG, "tier3a_eligible": False, "tier3a": False, "run": True}
    d0m = {**dq, "repro_funding_stats": f"{d0a['funding_stats']['equal']}/{d0a['funding_stats']['checked']}",
           "repro_vectorised_funding": f"{d0b['vec_funding']['checked'] - d0b['vec_funding']['mismatch']}/{d0b['vec_funding']['checked']}",
           "repro_flags_annualise": f"{d0a['flags']['flags_equal']}/{d0a['flags']['tokens']}",
           "repro_regime_cells": f"{d0a['regime_cells']['equal']}/{d0a['regime_cells']['checked']}",
           "repro_relative_strength": f"{d0a['relative_strength']['equal']}/{d0a['relative_strength']['checked']}",
           "weekday_factors": d0a["weekday"], "pit": d0a["pit"], "counts_fread": d0a["fread"], "counts_mark": d0a["mark"],
           "counts_lq4f": d0a["lq4f"], "counts_wknd": d0a["wknd"], "counts_rsf": d0b["rsf"], "counts_basis": d0b["basis"]}
    rows.append(record("D-READAUD-0", "pooled", "inconclusive", d0m, note="READAUD step 0: reproductions, PIT spot checks, counts; all passed",
                       data="data/research/readaud/d0.json, d0_b.json"))
    rows.append(record("D-CELL-1", "pooled", "inconclusive", {**dq, **{k: dc[k] for k in dc if k != "P_ne_F_by_day"}},
                       note="no mismatch: printed = 200-day recomputation = full-history label on every token-snapshot; the gate's start-of-day cell differs from the current cell at 48 % of 4h decision closes (by design, reported)",
                       data="data/research/readaud/dcell.json, dcell_rows.parquet"))
    rows.append(record("D-XS-1", "pooled", "inconclusive", {**dq, **{k: dx[k] for k in dx if k != "examples_short"}},
                       note="bug: the '90 d' funding percentile is computed on 200 REST settlements for non-lake tokens (56 % of token rows, window median 22 / 33 / 66 days at 1 / 4 / 8 h); ann_pct_7d mis-annualises across interval switches (median 2.5x)",
                       data="data/research/readaud/dxs.json, dxs_rows.parquet"))

    def segrow(hid, seg_key, seg_name, metrics, note):
        m = {**base, "segment_key": seg_key, "overall": V[hid]["overall"], "p_raw_registered": P[seg_key].get(hid),
             "p_holm_secondaries": H[seg_key].get(hid) if hid in S else None, "holm_set": S if hid in S else None, **metrics,
             **sid(H[seg_key].get(hid) if hid in S else P[seg_key].get(hid))}
        rows.append(record(hid, seg_name, V[hid][seg_key], m, note=note, data="data/research/readaud/"))

    for hid, arm in (("H-AUD-FREAD", "7D_LAST"), ("H-AUD-FREAD-24H", "24H_LAST"), ("H-AUD-FREAD-7D", "7D_MEAN7")):
        for sk, sn in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
            m = {"result": fr[arm][sk], "by_decile": {k: v for k, v in fr[arm]["by_decile"].items() if k.startswith(sk)},
                 "cluster_sign_test": chk.get(f"{arm}_{sk}"), "threshold": thr, "counts": fr["counts"]}
            if hid == "H-AUD-FREAD":
                m["decay_adjusted_7d_descriptive"] = fr["7D_DECAY"][sk]
            segrow(hid, sk, sn, m, "realised 7 d / 24 h funding of the paying side vs the desk read-out at decile-extreme origins; week clusters")
    for sk, sn in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        segrow("H-TRT-WKND", sk, sn, {"Sat": wk["Sat"][sk], "Sun": wk["Sun"][sk], "pooled_ratio": wk["pooled_ratio"]},
               "per-coin shrunk weekend ratio vs live R-ML-1 factors; QLIKE DM on origin means; control = trailing pooled ratio")
        segrow("H-AUD-RSF", sk, sn, {"24h": rs["24h"][sk], "4h": rs["4h"][sk], "nominal": rs["nominal"], "band": rs["band"],
                                     "holm_flags_IS": hf if sk == "IS" else None, "z_check": checks.get(f"rsf_4h_{sk}_z_vs_1.3")},
               "rs_sigma flag rates on lake crypto perps; day clusters")
    segrow("H-AUD-FREAD-PRED", "HO", "clean_holdout", {"parts": {"A": pr["A"], "B": pr["B"]}, "rows": pr["rows"], "extreme": pr["extreme"],
                                                        "no_data": pr["no_data"], "cluster_sign_test": {"A": chk["PRED_A"], "B": chk["PRED_B"]}},
           "recorded snapshots of lake perps; split 2026-12-21; Part B has 7 day clusters")
    segrow("H-REP-LQ4F", "HO", "clean_holdout", {"result": lq}, "printed geometry.json map; TEST3 2026-12-09 12:00 .. 12-29; halves split 12-19 06:00")
    segrow("H-MEC-MARK", "HO", "clean_holdout", {"crypto": mk["crypto"], "tradfi_descriptive": mk["tradfi"],
                                                  "cluster_t_check": {"A": checks["mark_A"], "B": checks["mark_B"]}},
           "hour resolution (lower bound); Part A 10-08..11-14 has sparse mark bars")
    segrow("H-TRT-BASIS", "HO", "clean_holdout", {"crypto": bs["crypto"], "tradfi_descriptive": bs["tradfi"],
                                                   "fisher_check": checks["basis_fisher_z_vs_0.3"]},
           "printed basis_bp.mark_index, Part A < 2026-12-21 <= Part B")
    C.OUT.joinpath("appended_results.txt").write_text("".join(json.dumps(r, default=float) + "\n" for r in rows), encoding="utf-8")
    C.save("verdicts.json", out)
    return out


def md_of(row: dict) -> str:
    """The exact Markdown diary.entry appends for a row (same format as ai_trader.research.diary.entry)."""
    ts = datetime.fromisoformat(row["ts"])
    meta = " · ".join(x for x in (", ".join(row["tags"]), ", ".join(row["hypotheses"])) if x)
    s = f"## {ts:%H:%M} UTC [{row['kind']}] {row['title']}\n"
    if meta:
        s += f"_{meta}_\n"
    s += f"\n{row['body'].strip()}\n"
    for link in row["links"]:
        s += f"\n- {link}"
    return s + "\n\n"


def write_diary(entries: list[tuple]) -> None:
    rows = [diary.entry(k, t, b, tags=("READAUD",), hypotheses=h, links=lk) for k, t, b, h, lk in entries]
    C.OUT.joinpath("appended_diary_index.txt").open("a", encoding="utf-8").write("".join(json.dumps(r) + "\n" for r in rows))
    C.OUT.joinpath("appended_diary_md.txt").open("a", encoding="utf-8").write("".join(md_of(r) for r in rows))


if __name__ == "__main__":
    res = main(dry="--dry" in sys.argv)
    print(json.dumps(C.jsonable({"verdicts": res["verdicts"], "holm": res["holm"], "N": [res["N_FORECAST"], res["N_PROGRAM"]]}), default=float))
