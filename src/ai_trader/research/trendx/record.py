"""Record the TRENDX verdicts (registered 4f75458) from data/research/trendx/*.json into research/hypotheses_results.jsonl
(one row per hypothesis and segment, failures included). The rows written are also copied to `--copy <path>` so the commit
can be built from the HEAD blob plus exactly these lines.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendx.record --copy <scratch>/rows.jsonl
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.hypotheses import record as rec
from ai_trader.research.trendx import common as C

SEGS = ("llm_in_sample", "clean_holdout")


def _load(name: str) -> dict:
    return json.loads((C.OUT / f"{name}.json").read_text(encoding="utf-8"))


def _cmp(c: dict, sg: str) -> dict:
    return {"alt": c[sg]["alt"], "base": c[sg]["base"], "diff": c[sg]["diff"]}


def main(copy: str | None = None) -> list[dict]:
    q1, c4, q2, bk, fu = _load("q1_daily"), _load("q1_c4h"), _load("q2"), _load("book"), _load("futures")
    rows = []
    D1 = "data/research/trendx/{q1_daily.json, books_daily.npz, trades_daily.parquet, daily_panel.parquet}"
    note1 = "TRENDX Q1 daily spec A, survivorship-safe WMS/ALTWK/lake panel (614 perps, delisted kept), IS 2022-01-01..2026-06-30, HO 2026-07-01..2026-12-17; section-3a tier"
    for hid, key, extra in (("H-TRENDX-1", "H1", True), ("H-TRENDX-1b", "H1b", False), ("H-TRENDX-1c", "H1c", False), ("H-TRENDX-4", "H4", False)):
        c = q1[key]
        hv = q1["H1_verdict"] if key == "H1" else c["verdict"]
        for sg in SEGS:
            m = {"hypothesis_verdict": hv["verdict"], "strict_verdict": c["strict"], "comparison": _cmp(c, sg), "n_trials_dsr": C.N_TRIALS}
            if extra:
                m.update({"P_SHIFT": q1["P_SHIFT"], "P_RAND6": q1["P_RAND6"], "DSR": q1["DSR"], "neighbourhood": q1["neighbourhood"], "k_star": q1["k_star"],
                          "cost_grid_IS": q1["cost_grid_IS"], "universe": q1["universe"], "trades": {k: q1["trades"][k] for k in ("B-ALL", "COINS6")},
                          "variants_vs_COINS6": q1["variants_vs_COINS6"]})
            if key == "H4":
                m.update({"wf_gate_sets": q1["wf_gate_sets"], "empty_share_IS": q1["wf_gate_empty_share_IS"]})
            if key in ("H1b", "H1c"):
                m["trades"] = {k: q1["trades"][k] for k in ("B-ALL", "B-ALL-B", "TSM8")}
            rows.append(rec(hid, sg, hv[sg], m, data=D1, note=note1))
    h3 = q1["H3"]
    for sg in SEGS:
        m = {k: v for k, v in h3.items() if k != "coins"} | {"hypothesis_verdict": h3["verdict"]}
        rows.append(rec("H-TRENDX-3", sg, h3["seg_is"] if sg == "llm_in_sample" else h3["seg_ho"], m, data=D1, note=note1 + "; per-coin one-sided t of trade R, >= 10 IS trades"))
    for sg in SEGS:
        m = {"hypothesis_verdict": c4["H2"]["verdict"]["verdict"], "strict_verdict": c4["H2"]["strict"], "comparison": _cmp(c4["H2"], sg),
             "stress": _cmp(c4["H2_stress"], sg), "reconcile_min_corr": c4["reconcile_min_corr"], "old_2021_2024_survivors": c4["old_2021_2024_survivors"],
             "members_per_bar": c4["members_per_bar"], "trades": c4["trades"]}
        rows.append(rec("H-TRENDX-2", sg, c4["H2"]["verdict"][sg], m, data="data/research/trendx/{q1_c4h.json, books_c4h.npz, c4h_panel.parquet}",
                        note="TRENDX H-2: 4h spec A on TRX C_4h (DCX PIT tiers 1-3), IS 2025-03-01..2026-06-30, HO 2026-07-01..2026-12-17"))
    D2 = "data/research/trendx/{q2.json, books_q2.npz, trades_q2.parquet}"
    note2 = "TRENDX Q2 slot simulation on DESK10 (4h spec A on 10 coins + spec B on 8), weight 1/K, IS 2022-01-01..2026-06-30, HO 2026-07-01..2026-12-17"
    for hid, key, a, b in (("H-TRENDX-5", "H5", "SIG3", "FC3"), ("H-TRENDX-5b", "H5b", "CORR3", "FC3"), ("H-TRENDX-5c", "H5c", "LIQ3", "FC3"), ("H-TRENDX-9", "H9", "FC3", "FC1")):
        c = q2[key]
        hv = q2.get(f"{key}_verdict", c["verdict"])
        for sg in SEGS:
            m = {"hypothesis_verdict": hv["verdict"], "strict_verdict": c["strict"], "comparison": _cmp(c, sg), "alt_sim": q2["sims"][a], "base_sim": q2["sims"][b],
                 "RND3": q2["RND3"], "rnd_percentile_IS": q2["rnd_percentile_IS"], "DSR": q2["DSR"]}
            if key == "H9":
                m["K_extra"] = q2["K_extra"]
            rows.append(rec(hid, sg, hv[sg], m, data=D2, note=note2))
    for hid, key in (("H-TRENDX-6", "H6"), ("H-TRENDX-11", "H11")):
        c = bk[key]
        for sg in SEGS:
            m = {"hypothesis_verdict": c["v1c"]["verdict"]["verdict"], "strict_verdict": c["v1c"]["strict"], "v1c": _cmp(c["v1c"], sg), "v1cP": _cmp(c["v1cP"], sg),
                 "reconcile_v1c": bk["reconcile_max_abs"], "vs_official": bk["vs_official"]}
            rows.append(rec(hid, sg, c["v1c"]["verdict"][sg], m, data="data/research/trendx/book.json",
                            note="TRENDX section-3a: Book v1c with the six WS16 coin columns replaced by one composite stream (weight 6/7), vol scaling recomputed"))
    DF = "data/research/trendx/{futures.json, futures_streams.parquet}"
    for cname, hid in (("FX", "H-TRENDX-7-FX"), ("RATES", "H-TRENDX-7-RATES"), ("EQUITY", "H-TRENDX-7-EQ"), ("ENERGY", "H-TRENDX-7-ENERGY"),
                       ("METALS", "H-TRENDX-7-METALS"), ("AGS", "H-TRENDX-7-AGS")):
        st = fu["classes"][cname]
        for sg in SEGS:
            m = {"hypothesis_verdict": st["verdict"]["verdict"], "book": st["book"][sg], "markets": st["markets"], "inst_pass": st["inst_pass"], "inst_n": st["inst_n"],
                 "inst_binom_p": st["inst_binom_p"], "attribution_in_full": st["attribution_in_full"][sg]}
            rows.append(rec(hid, sg, st["verdict"][sg], m, data=DF, note="TRENDX futures: V11 trend-only stand-alone class book, cal rolls, base costs, IS 2005-01-01..2026-06-30"))
    h7 = fu["H7"]
    for sg in SEGS:
        m = {"hypothesis_verdict": h7["verdict"], "n_pass": h7["n_pass"], "n_neg_IS": h7["n_neg_IS"], "full": fu["full"][sg], "reconcile": fu["reconcile_full_vs_bookx"],
             "classes": {k: {"book": v["book"][sg], "verdict": v["verdict"]["verdict"]} for k, v in fu["classes"].items()}}
        rows.append(rec("H-TRENDX-7", sg, h7["verdict"] if sg == "llm_in_sample" else "inconclusive", m, data=DF,
                        note="TRENDX futures per-class count (>= 4 of 6 classes pass); the HO row carries the class HO numbers, the verdict is the hypothesis verdict on the IS row"))
    h8 = fu["H8"]
    for sg in SEGS:
        m = {"hypothesis_verdict": h8["verdict"]["verdict"], "strict_verdict": h8["strict"], "comparison": _cmp(h8, sg), "etf16": fu["etf16"][sg], "etf16_corr_IS": fu["etf16_corr_IS"],
             "etf16_starts": fu["etf16_starts"]}
        rows.append(rec("H-TRENDX-8", sg, h8["verdict"][sg], m, data=DF, note="TRENDX futures breadth: V11 on 16 ETF markets with no futures counterpart, 50/50 at equal vol with V11-46"))
    d = {"q1_summaries": {k: q1["summaries"][k] for k in q1["summaries"]}, "q1_trades": q1["trades"], "q1_cost_grid": q1["cost_grid_IS"], "q1_k_star": q1["k_star"],
         "q2_sims": q2["sims"], "q2_K_extra": q2["K_extra"], "q2_L23": {"sims": q2["L23"]["sims"], "RND3_mean_IS": q2["L23"]["RND3_mean_IS"],
                                                                      "RND3_p85_IS": q2["L23"]["RND3_p85_IS"],
                                                                      "SIG3_vs_FC3": {sg: _cmp(q2["L23"]["SIG3_vs_FC3"], sg) for sg in SEGS},
                                                                      "CORR3_vs_FC3": {sg: _cmp(q2["L23"]["CORR3_vs_FC3"], sg) for sg in SEGS},
                                                                      "FC3_vs_FC1": {sg: _cmp(q2["L23"]["FC3_vs_FC1"], sg) for sg in SEGS}},
         "c4h_summaries": c4["summaries"], "reconcile_q2_streams": bk["reconcile_q2_streams"], "futures_instruments": fu["instruments"], "futures_class_corr_IS": fu["class_corr_IS"]}
    rows.append(rec("D-TRENDX-N", "pooled", "inconclusive", d, data="data/research/trendx/*.json", note="TRENDX descriptive: every variant, neighbourhood, placebo, cost grid, L23 slot set and reconciliations"))
    if copy:
        with open(copy, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, default=float) + "\n" for r in rows)
    return rows


if __name__ == "__main__":
    cp = sys.argv[sys.argv.index("--copy") + 1] if "--copy" in sys.argv else None
    out = main(cp)
    print(len(out), "rows recorded")
