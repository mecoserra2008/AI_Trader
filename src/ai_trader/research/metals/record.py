"""Record the METALS verdicts (registered 2c6351b) from data/research/metals/*.json into research/hypotheses_results.jsonl
(one row per hypothesis and segment, failures included). The rows written are also copied to `--copy <path>` so the commit
is the HEAD blob plus exactly these lines. Also computes the family BH (q 0.10) and the D-METALS-R recommendation.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.metals.record [--dry] --copy <scratch>/rows.jsonl
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.metals import common as C

SEGS = ("llm_in_sample", "clean_holdout")
NOTE = "METALS (registered 2c6351b before any METALS statistic); V11 engine on GC/SI/HG/PL/PA, nothing re-fitted; books through the frozen bookv1.spec.compose; "


def _load(name: str) -> dict:
    return json.loads((C.OUT / f"{name}.json").read_text(encoding="utf-8"))


def verdicts() -> dict:
    sl, bk, pl, py, ex = _load("sleeve"), _load("book"), _load("placebo"), _load("payer"), _load("execution")
    v = dict(bk["verdicts"])
    m = sl["MET-SA"]
    i, h = m["llm_in_sample"], m["clean_holdout"]
    rep = i["sharpe"] > 0 and i["p_pos"] < 0.15 and h["sharpe"] > 0
    npos = sum(1 for x in m["subperiods"].values() if x["sharpe"] > 0)
    v["H-METALS-5"] = {"verdict": "supports" if (rep and npos >= 3) else ("contradicts" if npos <= 1 else "inconclusive"),
                       "llm_in_sample": "supports" if (i["sharpe"] > 0 and i["p_pos"] < 0.15 and npos >= 3) else ("contradicts" if npos <= 1 else "inconclusive"),
                       "clean_holdout": "supports" if (h["sharpe"] > 0 and h["p_pos"] < 0.15) else "inconclusive", "subperiods_positive": npos, "replication_passes": rep}
    loo = [x["IS"]["sharpe"] for x in sl["LOO"].values()]
    nneg = sum(1 for x in loo if x <= 0)
    v["H-METALS-6"] = {"verdict": "supports" if (nneg == 0 and h["sharpe"] > 0) else ("contradicts" if nneg >= 2 else "inconclusive"),
                       "llm_in_sample": "supports" if nneg == 0 else ("contradicts" if nneg >= 2 else "inconclusive"),
                       "clean_holdout": "supports" if all(x["HO"]["sharpe"] > 0 for x in sl["LOO"].values()) and h["p_pos"] < 0.15 else "inconclusive",
                       "loo_IS_le0": nneg}
    sh = pl["shift"]
    s7 = "supports" if (sh["p"] < 0.10 and pl["real_HO"] > sh["HO_median"]) else ("contradicts" if sh["p"] > 0.50 else "inconclusive")
    v["H-METALS-7"] = {"verdict": s7, "llm_in_sample": "supports" if sh["p"] < 0.10 else ("contradicts" if sh["p"] > 0.50 else "inconclusive"),
                       "clean_holdout": "supports" if sh["HO_share_ge_real"] < 0.15 else "inconclusive"}
    v["H-METALS-8"] = py["H-METALS-8"]["verdict"]
    v["H-METALS-9"] = py["H-METALS-9"]["verdict"]
    pvals = dict(bk["p_IS"]) | {"H-METALS-7": sh["p"], "H-METALS-8": py["H-METALS-8"]["llm_in_sample"]["p_pos"],
                                "H-METALS-9": py["H-METALS-9"]["llm_in_sample"]["p_pos"]}
    fam = C.bh(pvals, 0.10)
    # D-METALS-R (pre-declared)
    cand = next((k for k in ("H-METALS-1", "H-METALS-3") if v[k]["verdict"] == "supports"), None)
    rec_ = bool(cand and fam[cand]["reject"] and bk["kstar_book"] is not None and (bk["kstar_book"] >= 3) and v["H-METALS-7"]["verdict"] != "contradicts")
    rr = {"candidate": cand, "recommend_forward_read": rec_, "kstar_book": bk["kstar_book"],
          "metals_documented_per_class_candidate": v["H-METALS-5"]["verdict"] == "supports" and v["H-METALS-6"]["verdict"] == "supports",
          "text": ("recommend a registered forward paper read of " + cand) if rec_ else "no change, no forward read (charter 9)"}
    return {"verdicts": v, "bh": fam, "recommendation": rr, "sl": sl, "bk": bk, "pl": pl, "py": py, "ex": ex}


def main(copy: str | None = None, dry: bool = False) -> list[dict]:
    from ai_trader.research.hypotheses import record as rec

    V = verdicts()
    v, fam, rr, sl, bk, pl, py, ex = (V[k] for k in ("verdicts", "bh", "recommendation", "sl", "bk", "pl", "py", "ex"))
    rows = []
    put = (lambda *a, **k: rows.append({"id": a[0], "segment": a[1], "verdict": a[2]})) if dry else (lambda *a, **k: rows.append(rec(*a, **k)))
    DB = "data/research/metals/{book.json, books.parquet, streams.parquet}; research/reports/metals_2026-12-27.md"
    nb = NOTE + "v1c IS 2021-01-01..2026-06-30, HO 2026-07-01..2026-12-22; paired stationary bootstrap (block 20, 4000, seed 20261227), section-3a tier"
    cmpkey = {"H-METALS-1": ("v1c", "A4-WF|BASE", "diff"), "H-METALS-2": ("v1c", "A4-WF|BASE", "es5_diff"), "H-METALS-3": ("v1c", "RW50-WF|BASE", "diff"),
              "H-METALS-3b": ("v1c", "RW50-WF|BASE", "es5_diff"), "H-METALS-4": ("fb", "FB2-WF|FB1", "diff")}
    for hid, (grp, pair, stat) in cmpkey.items():
        for sg in SEGS:
            c = bk[grp][sg][pair]
            m = {"hypothesis_verdict": v[hid]["verdict"], "strict_verdict": v[hid].get("strict"), "pair": pair, "alt": c["alt"], "base": c["base"],
                 "test": c[stat], "sharpe_diff": c["diff"], "es5_diff": c["es5_diff"], "dd_diff": c["dd_diff"], "nw_t_diff": c["nw_t_diff"], "corr": c["corr"],
                 "es1": c["es1"], "worst_week": c["worst_week"], "bh": fam.get(hid), "gate": bk["gate"]}
            if sg == "llm_in_sample" and grp == "v1c":
                m["IS_2022"] = {"sharpe_diff": bk["v1c"]["IS_2022"][pair]["diff"], "es5_diff": bk["v1c"]["IS_2022"][pair]["es5_diff"]}
                m["exposure_IS"] = bk["exposure_IS"]
            if hid == "H-METALS-1" and sg == "llm_in_sample":
                m["kstar_book"] = bk["kstar_book"]
                m["book_cost_grid_IS_delta"] = bk["book_cost_grid_IS_delta"]
            put(hid, sg, v[hid][sg], m, data=DB, note=nb if grp == "v1c" else NOTE + "futures-only compose, IS 2006-01-01..2026-06-30, HO 2026-07-01..2026-12-22")
    DS = "data/research/metals/{sleeve.json, streams.parquet, placebo.json}; research/reports/metals_2026-12-27.md"
    ns = NOTE + "stand-alone trading days, IS 2005-01-01..2026-06-30, HO 2026-07-01..2026-12-22, HAC = trendsr.run.nw_t"
    for sg in SEGS:
        put("H-METALS-5", sg, v["H-METALS-5"][sg], {"hypothesis_verdict": v["H-METALS-5"]["verdict"], "MET-SA": sl["MET-SA"][sg], "subperiods": sl["MET-SA"]["subperiods"],
                                                    "per_year": sl["MET-SA"]["per_year"], "replication_of": "H-TRENDX-7-METALS (seen; no evidential weight)",
                                                    "subperiods_positive": v["H-METALS-5"]["subperiods_positive"], "MET-ATTR": sl["MET-ATTR"][sg]}, data=DS, note=ns)
        put("H-METALS-6", sg, v["H-METALS-6"][sg], {"hypothesis_verdict": v["H-METALS-6"]["verdict"], "LOO": {k: x["IS" if sg == "llm_in_sample" else "HO"] for k, x in sl["LOO"].items()},
                                                    "per_metal": {k: {"stats": x["IS" if sg == "llm_in_sample" else "HO"], "IS_share": x["IS_share"]} for k, x in sl["per_metal"].items()}},
            data=DS, note=ns)
        put("H-METALS-7", sg, v["H-METALS-7"][sg], {"hypothesis_verdict": v["H-METALS-7"]["verdict"], "placebo": pl, "bh": fam["H-METALS-7"]}, data=DS, note=ns + "; 200 shifted-signal and 200 random-sign engine re-simulations")
    DP = "data/research/metals/{payer.json, payer_hedger.parquet, payer_tsmom.parquet}; research/reports/metals_2026-12-27.md"
    for hid in ("H-METALS-8", "H-METALS-9"):
        for sg in SEGS:
            m = {"hypothesis_verdict": v[hid]["verdict"], **py[hid][sg], "bh": fam[hid]}
            if hid == "H-METALS-8":
                m["corr_s_minus_dH4_IS"] = py[hid]["corr_s_minus_dH4_IS"]
            put(hid, sg, v[hid][sg], m, data=DP, note=NOTE + ("COT disaggregated producer/merchant, GC/SI/HG/PL, releases point in time; week-clustered OLS" if hid == "H-METALS-8"
                                                             else "five metals, non-overlapping 21-session periods, period-clustered OLS"))
    nd = NOTE + "descriptive (no verdict; 'inconclusive' is the placeholder)"
    for sg in SEGS:
        k = "llm_in_sample" if sg == "llm_in_sample" else "clean_holdout"
        put("D-METALS-1", sg, "inconclusive", {"descriptive": True, "sensitivities": {p: {"sharpe_diff": bk["v1c"][k][p]["diff"], "es5_diff": bk["v1c"][k][p]["es5_diff"]}
                                                                                      for p in ("A4-ST|BASE", "A3-WF|BASE", "A4-ATTR-WF|BASE", "RW25-WF|BASE", "P|A4-WF|P|BASE", "P|RW50-WF|P|BASE")},
                                               "FB2-ST": bk["fb"][k]["FB2-ST|FB1"]["diff"], "gate": bk["gate"],
                                               **({"cost_grid_IS_sharpe": sl["cost_grid_IS_sharpe"], "kstar": sl["kstar"], "kstar_book": bk["kstar_book"], "costs_IS": sl["costs_IS"],
                                                   "carry_agreement_IS": sl["carry_agreement_IS"], "corr_IS": sl["corr_IS"], "reconcile": {"trendx_metals": sl["reconcile_vs_trendx_metals"],
                                                   "v11_full": sl["reconcile_full_v11_vs_bookx"], "v1c": bk["reconcile_base_vs_book_daily_v1c"], "v1cP": bk["reconcile_v1cP"]}} if k == "llm_in_sample" else {})},
            data=DB, note=nd)
        put("D-METALS-2", sg, "inconclusive", {"descriptive": True, "bad_weeks": bk["bad_weeks"]["IS" if k == "llm_in_sample" else "HO"]}, data=DB, note=nd)
        put("D-METALS-3", sg, "inconclusive", ({"descriptive": True, "dsr": bk["dsr"], "N": C.N_TRIALS_PRIOR + C.N_TRIALS_METALS} if k == "llm_in_sample"
                                               else {"descriptive": True, "note": "DSR is an IS statistic"}), data=DB, note=nd)
        put("D-METALS-4", sg, "inconclusive", ({"descriptive": True, **{a: ex[a] for a in ("per_metal", "min_nav_all_five_full", "min_nav_micro_where_available", "bybit_instruments",
                                                                                         "bybit_funding", "kstar", "venue_feasible")}} if k == "llm_in_sample"
                                               else {"descriptive": True, "note": "report only"}), data="data/research/metals/execution.json", note=nd)
        put("D-METALS-R", sg, "inconclusive", ({"descriptive": True, **rr, "bh": fam, "verdicts": {h: x["verdict"] for h, x in v.items()}} if k == "llm_in_sample"
                                               else {"descriptive": True, "note": "recommendation only; nothing started"}), data=DB, note=nd)
    if copy and not dry:
        with open(copy, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, default=float) + "\n" for r in rows)
    return rows


if __name__ == "__main__":
    cp = sys.argv[sys.argv.index("--copy") + 1] if "--copy" in sys.argv else None
    dry = "--dry" in sys.argv
    out = main(cp, dry)
    if dry:
        V = verdicts()
        print(json.dumps({"verdicts": {k: x["verdict"] for k, x in V["verdicts"].items()}, "bh": V["bh"], "rec": V["recommendation"]}, indent=1, default=float))
    print(len(out))
