"""Record the V11U descriptive rows (registered ae39979) from data/research/v11u/{core,rand,book,odds}.json; the rows are
also written to `--copy <path>` (the commit is built from the HEAD blob + these lines).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.v11u.record --copy <scratch>/rows.jsonl
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.v11u import common as C

DATA = "data/research/v11u/{core,rand,book,odds}.json, streams.parquet, rand.npz, book_rand.npz, books.parquet; research/reports/v11u_2026-12-27.md"
NOTE = ("V11U descriptive (no verdict; 'inconclusive' is the placeholder), registered in block V11U (ae39979) before any statistic; "
        "V11 unchanged on point-in-time universes of the U47 panel (46 V11 markets + YM); sleeve IS 2005-01-04..2026-06-30, HO 2026-07-01..2026-12-22; "
        "book via the V1CH analog, IS 2022-01-01..2026-06-30, HO 2026-07-01..2026-12-17 (information)")


def rows() -> list[dict]:
    from ai_trader.research.hypotheses import record as rec

    core = json.loads((C.OUT / "core.json").read_text(encoding="utf-8"))
    rnd = json.loads((C.OUT / "rand.json").read_text(encoding="utf-8"))
    bk = json.loads((C.OUT / "book.json").read_text(encoding="utf-8"))
    od = json.loads((C.OUT / "odds.json").read_text(encoding="utf-8"))
    out = []

    def put(hid, seg, m):
        out.append(rec(hid, seg, "inconclusive", {"descriptive": True, **m}, note=NOTE, data=DATA))

    rl = core["rules"]
    for sg, k in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        put("D-V11U-1", sg, ({"list_source": "trends-research Live/instrument_mapping.csv (63, today's liquid contracts) mapped to yfinance before registration (d0475f6 / 63e0564)",
                              "official_n": 46, "futures": 39, "proxies": list(C.PROXIES), "gaps_17": "SR3 LEU9 SO3 VX FGBS9 FGBM9 FGBL9 LLG CGB YXT4 SJB EMD GAS EUA CC CT RS",
                              "edited_after_results": False, "n_markets_by_year": core["n_markets_official"]} if k == "IS" else {"note": "documentation"}))
        put("D-V11U-2", sg, {"official": core["official"][k], "rules": {r: {"stats": v["stats"][k], "diff": v[f"diff_{k}"]} for r, v in rl.items()},
                             **({"h_F_primary": core["h_F_primary"], "recon_official": core["recon_official"], "recon_subsets": core["recon_subsets"],
                                 "pit_liq50_2027_vs_official": core["pit_liq50_2027_vs_official"],
                                 "sets_vs_official_PIT_LIQ50": rl["PIT-LIQ50"]["sets_vs_official"]} if k == "IS" else {})})
        put("D-V11U-3", sg, {f: {a: rnd[f][a] for a in (("IS", "IS_mean", "IS_sd", "pct_official_IS", "bias_IS") if k == "IS" else ("HO", "HO_mean", "pct_official_HO"))}
                             for f in ("BOOT", "RAND-T23", "RAND-U23")} | (
            {"pct_LIQ-T23_IS": rnd["RAND-T23"]["pct_LIQ-T23_IS"], "pct_ORACLE_IS": rnd["RAND-T23"]["pct_ORACLE_IS"], "liq_selection_effect_IS": rnd["liq_selection_effect_IS"],
             "oracle_gain_IS": rnd["oracle_gain_IS"], "class_regression": rnd["class_regression"], "loo_class": core["loo_class"],
             "loo_market_IS_range": [min(v["IS"] for v in core["loo_market"].values()), max(v["IS"] for v in core["loo_market"].values())]} if k == "IS"
            else {"oracle_gain_HO": rnd["oracle_gain_HO"], "pct_LIQ-T23_HO": rnd["RAND-T23"]["pct_LIQ-T23_HO"]}))
        put("D-V11U-4", sg, ({"primary": bk["primary"], "by_rule": {r: {a: e[a] for a in ("S_d2", "delta_total", "delta_market", "delta_crypto", "delta_fut_six", "interaction", "ratio", "combined_share")}
                                                                    for r, e in bk["debias"].items()},
                              "S_d2_boot_primary": bk["debias"]["PIT-LIQ50"]["S_d2_boot"], "boot_book": bk["boot_book"], "t23_book": bk["t23_book"],
                              "recon_vs_v1ch": bk["recon_vs_v1ch_books_max_abs"], "S_off": bk["S_off_v1cP_IS2022"], "v1ch_primary_S_d": bk["v1ch_primary"]["S_d"]} if k == "IS"
                             else {"analog_HO": {a: v["HO"] for a, v in bk["analog_sharpes"].items() if a.startswith("LIQ6-H|")}}))
        put("D-V11U-5", sg, ({"scenarios": od["scenarios"], "thresholds": od["thresholds"], "FcP_analog_shape": od["FcP_analog_shape"], "vol_ann_base": od["vol_ann_base"]} if k == "IS"
                             else {"note": "simulation only; the forward reads are the clean_holdout evidence (2027-06-26)"}))
        put("D-V11U-6", sg, ({"dsr": bk["dsr"], "N": C.N_TRIALS} if k == "IS" else {"note": "IS statistic"}))
        put("D-V11U-R", sg, ({"rule": "R1 PIT-LIQ50 shadow iff book Delta_market >= 0.10 AND 2027 set differs by >= 3; R2 data iff bound book gap >= 0.15", **bk["rec"],
                              "restated_expectation_S_d2": bk["primary"]["S_d2"]} if k == "IS" else {"note": "recommendation only; nothing started"}))
    return out


def main(copy: str | None = None) -> list[dict]:
    rs = rows()                       # hypotheses.record appends each row to research/hypotheses_results.jsonl
    if copy:
        with open(copy, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, default=float) + "\n" for r in rs)
    return rs


if __name__ == "__main__":
    cp = sys.argv[sys.argv.index("--copy") + 1] if "--copy" in sys.argv else None
    print(len(main(cp)))
