"""DESC25 bookkeeping: the three descriptive result rows via hypotheses.record and one diary entry (captured appends).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc25.record
"""

from __future__ import annotations

from . import common as C


def record() -> list[dict]:
    ce, cc, sh = C.load("census.json"), C.load("cotcrowd.json"), C.load("stockhist.json")
    w = cc["cells"]["IS"]["1.5"]
    rows = [
        C.record("D-BOOKCAND-CENSUS", "llm_in_sample", "inconclusive",
                 {"n_candidates": ce["n_candidates"], "lacking_clean_oos": ce["lacking"], "n_lacking": len(ce["lacking"]),
                  "tier3a_true_ids": sorted(ce["tier3a_true_ids"]), "frozen_book_families": ce["frozen_book_families"], "tier3a": False},
                 f"DESC25 census: {len(ce['lacking'])} of {ce['n_candidates']} book-tier candidates lack a clean out-of-sample read",
                 data="data/research/desc25/census.json"),
        C.record("D-COTCROWD-WIN", "llm_in_sample", "inconclusive",
                 {"rb1": cc["rb1"], "exclusions": cc["exclusions"], "IS": cc["cells"]["IS"], "HO": cc["cells"]["HO"],
                  "periods": cc["periods"], "classes_IS": cc["classes_IS"], "IS_legs_ge20_sessions": cc["IS_legs_ge20_sessions"],
                  "IS_base_rate_share_sessions_crowded": cc["IS_base_rate_share_sessions_crowded"], "tier3a": False},
                 f"DESC25 COT crowding on V11 winning legs (IS 2005-2026H1, |z156| >= 1.5 on the position's side): "
                 f"{w['win']['crowded']} / {w['win']['n']} = {w['win']['share_crowded']:.3f}, median {w['win']['median_days_first']:.0f} days "
                 f"from entry; losing legs {w['loss']['share_crowded']:.3f}", data="data/research/desc25/cotcrowd.json"),
        C.record("D-STOCKHIST", "llm_in_sample", "inconclusive",
                 {k: sh[k] for k in ("symbols", "rows_needed_total", "rows_full_2010_26_total", "source_first_known",
                                     "source_first_before_2010", "bytes_per_row_yahoo_1d_parquet", "bytes_per_row_big360_json",
                                     "mb_parquet_total", "mb_json_total", "first_on_disk_min", "first_on_disk_median",
                                     "first_on_disk_max", "by_group", "known_start_median_source_years")} | {"tier3a": False},
                 f"DESC25 stock history: {sh['symbols']} perps, first bar on disk {sh['first_on_disk_min']} .. {sh['first_on_disk_max']}; "
                 f"{sh['rows_needed_total']:,} daily rows for 2010-26 (about {sh['mb_parquet_total']:.0f} MB parquet / "
                 f"{sh['mb_json_total']:.0f} MB JSON)", data="data/research/desc25/stockhist.json"),
    ]
    C.log("[record]", [(r["id"], r["segment"], r["verdict"]) for r in rows])
    return rows


if __name__ == "__main__":
    record()
