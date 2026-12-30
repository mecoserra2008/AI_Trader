"""DCHK18 record step (bookkeeping): one pooled descriptive row per exact check through ai_trader.research.hypotheses.record
(origin's registry patched in memory; each written line captured), from data/research/cryup/d_*.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryup.record_dchk [knownts kill5 sect rl8 ...]
"""

from __future__ import annotations

import sys

from . import common as C

BASE = {"charter": "v4", "programme": "DCHK18", "registered_commit": "e6c4b1b", "ledger_commit": "f6aba36", "result": "descriptive", "n_trials_counted": False}
DATA = "research/reports/dchk18_2026-12-30.md"


def knownts(reg: dict) -> dict:
    d = C.load("d_knownts.json")
    s = d["class_summary"]
    m = {**BASE, **{k: d[k] for k in ("rows_since_1115", "rows_reading_lake_or_alt", "rows_measured", "rows_descriptive", "n_ids_above_1pct", "rows_above_1pct",
                                     "share_hist_measured", "verdict_counts_above", "ids_above_1pct", "ids_above_1pct_alt_series",
                                     "ids_above_1pct_alt_series_code_confirmed", "descriptive_ids_above_1pct")},
         "class_summary": s, "feedqa_reproduction": "live keys with a regular write and > 60 min late equal FEEDQA's table (DVOL 230 of 1,558; funding 856 per series; SVI 50 days x 12; F&G 5 of 32; stablecoins 14 of 45)"}
    note = (f"Of {d['rows_since_1115']} result rows since 2026-11-15, {d['rows_reading_lake_or_alt']} read lake bars or alt_series by registry text, row text or "
            f"programme code ({d['rows_measured']} measured, {d['rows_descriptive']} descriptive). Late keys (event_ts >= 2026-11-15, first regular write > 60 min after "
            f"known_ts) per class since 2026-07-01: Bybit last 1h {s['bars:bybit_last_1h']['live_late_gt60']} of {s['bars:bybit_last_1h']['keys_since_0701']}, DVOL "
            f"{s['alt:deribit_dvol']['live_late_gt60']} of {s['alt:deribit_dvol']['keys_since_0701']}, Deribit funding {s['alt:deribit_funding']['live_late_gt60']}, SVI "
            f"{s['alt:svi']['live_late_gt60']}, F&G {s['alt:fear_greed']['live_late_gt60']}, stablecoins {s['alt:stablecoins']['live_late_gt60']}. "
            f"{d['n_ids_above_1pct']} measured ids ({d['rows_above_1pct']} rows; all holdout or pooled) exceed 1 % (share 2.2-13.9 %, median 4.7 %); "
            f"{len(d['ids_above_1pct_alt_series'])} through an alt series by text, {len(d['ids_above_1pct_alt_series_code_confirmed'])} code-confirmed. No statistic recomputed; "
            "bars fetched after an outage carry final exchange values (a timing issue for replays of the live information set, not for event studies).")
    return C.record("D-KNOWNTS-IMPACT", "pooled", "inconclusive", m, note=note, data=f"data/research/cryup/d_knownts.json; {DATA}", registry=reg)


def kill5(reg: dict) -> dict:
    d = C.load("d_kill5.json")
    S = d["sleeves"]
    f = lambda k: S[k]["forward"] if "forward" in S[k] else S[k]
    m = {**BASE, "sleeves": S, "as_of": d["as_of"], "last_day_end": d["last_day_end"]}
    A, B, P = f("trend_zoo_ew"), f("trend_tsmom30"), S["paper_trend_4h"]
    note = (f"KILLSCALE option (5) (calendar-time vol-scaled daily unit; full-sample thresholds) on the WS16 forward sleeves since 2026-11-27 ({A['days']} days): "
            f"spec A trend_zoo_ew CUSUM {A['cusum']:.2f} of h {A['cusum_h']:.1f}, SPRT {A['sprt']:.2f} vs -c {A['sprt_minus_c']:.1f} ({A['closed']} closed, {A['open']} open); "
            f"spec B trend_tsmom30 CUSUM {B['cusum']:.2f} of {B['cusum_h']:.1f}, SPRT {B['sprt']:.2f} vs {B['sprt_minus_c']:.1f}; GS: no look before day 365. "
            f"Paper book trend_4h since 2026-11-07 ({P['days']} days, {P['closed']} closed): CUSUM {P['cusum']:.2f}, SPRT {P['sprt']:.2f} (spec A scale and thresholds). "
            "No rule is near a kill; option (5) cannot decide within a year (KILLSCALE). R and unit values only.")
    return C.record("D-KILL5-NOW", "pooled", "inconclusive", m, note=note, data=f"data/research/cryup/d_kill5.json; {DATA}", registry=reg)


def sect(reg: dict) -> dict:
    d = C.load("d_sect_ai.json")
    m = {**BASE, "post_hoc": True, "ai_coins": d["ai_coins_in_panel"], "eras": {e: {k: v for k, v in x.items()} for e, x in d["eras"].items()}}
    E3, HO = d["eras"]["E3"], d["eras"]["HO"]
    note = (f"Residual-beyond-btc_beta correlation of the {len(d['ai_coins_in_panel'])} 'ai' coins (bn1h, REDATA's design) with each sector: basket nearest E3 "
            f"{E3['nearest_tally']}, HO {HO['nearest_tally']}; pair-mean nearest E3 {E3['pair_nearest_tally']}, HO {HO['pair_nearest_tally']}. The 'ai' basket ranks "
            "6th-11th of 12 for all 9 coins in E3 and 10th-12th for 7 of 9 in HO (AKE 3rd and Q 1st at correlations below 0.04); own-basket mean 0.21 / 0.13 against "
            "0.14-0.70 / 0.12-0.55 for other sectors' members (privacy and exchange are also low); basket margins below 0.04 in 15 of 18 coin-eras. "
            "No single sector absorbs the 'ai' coins in both eras and both measures. Descriptive, post hoc.")
    return C.record("D-SECT-AI", "pooled", "inconclusive", m, note=note, data=f"data/research/cryup/d_sect_ai.json; {DATA}", registry=reg)


def rl8(reg: dict) -> dict:
    d = C.load("d_rl8.json")
    t = d["table"]
    m = {**BASE, "rb1_equal_to_recorded": d["rb1_equal_to_recorded"], "table": t, "bug": d["bug"],
         "frozen_RULE8": d["frozen"]["RULE8"], "daily24_RULE8": d["daily24"]["RULE8"]}
    g = lambda s, k, c, w: t[f"{s}|{k}|{c}"][w]
    note = (f"D-RL-RULE-8 re-run with daily bar_hours 24 (in-memory patched copy of rulelive.frames.bybit_frame; src untouched; frozen run reproduces the recorded "
            f"cross-tabs: {d['rb1_all']}). P(daily R9 | 1h R9) IS / HO {g('IS', 'h1_d', 'R9', 'P(b|a) frozen'):.3f} / {g('HO', 'h1_d', 'R9', 'P(b|a) frozen'):.3f} -> "
            f"{g('IS', 'h1_d', 'R9', 'P(b|a) daily24'):.3f} / {g('HO', 'h1_d', 'R9', 'P(b|a) daily24'):.3f}; P(daily R9 | 4h R9) {g('IS', 'h4_d', 'R9', 'P(b|a) frozen'):.3f} / "
            f"{g('HO', 'h4_d', 'R9', 'P(b|a) frozen'):.3f} -> {g('IS', 'h4_d', 'R9', 'P(b|a) daily24'):.3f} / {g('HO', 'h4_d', 'R9', 'P(b|a) daily24'):.3f}. "
            "R-RB-3's 4h figures are unchanged.")
    return C.record("D-RL8-REREAD", "pooled", "inconclusive", m, note=note, data=f"data/research/cryup/d_rl8.json; {DATA}", registry=reg)


if __name__ == "__main__":
    reg = C.origin_registry()
    for st in sys.argv[1:] or ["knownts", "kill5", "sect", "rl8"]:
        r = {"knownts": knownts, "kill5": kill5, "sect": sect, "rl8": rl8}[st](reg)
        C.log("recorded", r["id"], r["note"][:200])
