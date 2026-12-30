"""Record the IDEATION-13 exact checks (block IDEATION13-D, registered c2bb962): one `pooled` row per D-id, verdict
`inconclusive` (the D-id placeholder, as IDEATION11-D / IDEATION12-D); the outcome is metrics.result / premise / rate /
fix_class. An id whose output is missing is recorded as not run (metrics.run false) with the reason.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ideation13.record_d
"""

from __future__ import annotations

import json

from . import common as C

IDS = ("D-V11-PARAM", "D-SPECA-PCTL", "D-FUT-ROLL", "D-V1C-DEBIAS3", "D-TF-1H-QA", "D-TAILX-W60", "D-DBT-FUND-QA", "D-FUTRV-LIST",
       "D-FUT-OHLC", "D-ALLPERP-PIT", "D-OPT-HASH", "D-V1C-LKCAL", "D-V11-CAP")
FAMILY = {"D-V11-PARAM": "trend", "D-SPECA-PCTL": "trend", "D-FUT-ROLL": "trend", "D-V1C-DEBIAS3": "trend", "D-V1C-LKCAL": "trend",
          "D-V11-CAP": "trend"}
BULKY = ("rows", "per_variant", "sharpe", "markets", "lake_1h", "onc", "spreads", "series_rows", "worst_filler")

# Readings written after reading the outputs (research/reports/ideation13_dchecks_2026-12-30.md); registered fields kept.
OVERRIDE: dict[str, dict] = {
    "D-V11-PARAM": {"reading": "Official V11 IS Sharpe 0.566 ranks 7th of 96 (94th percentile; 89 of 95 neighbours below). Neighbour median 0.466, "
                               "equal-weight ensemble 0.475: h_F = 0.100 (ensemble 0.092, walk-forward 0.054). lb_mult 1 is a local peak (0.75: 0.46, "
                               "1.25: 0.43, 0.5: 0.29; 1.5: 0.54, 2: 0.51); gates, buffer and fill timing move it by < 0.02. CSCV PBO 0.43; DSR 0.87 at "
                               "ledger TREND N 2,034, 0.97 at ONC N_eff 16 (mean rho 0.92), 0.82 at PROGRAM 13,795. Walk-forward re-selection never picks the "
                               "official and loses 0.054 to it over 2010-2026H1 (0.325 vs 0.379, se 0.056): no re-selection overlay. Rolling 3-year Sharpe "
                               "slope -0.35 per decade (NW t -1.67), grid median -0.29 (t -1.13). Reconciled to V11_trendonly and to the engine on 4 "
                               "configurations to 0.0. Ran 367 s under the governor (1,200 MB), well before the 18:00 UTC limit."},
    "D-SPECA-PCTL": {"reading": "As registered (23 coins) zoo_ew ranks last of 7 by IS mean R (0.331 vs neighbour median 0.557; h_C -0.68), but the "
                                "comparison is invalid: the 256 perturbed WS16 variants exist on 8 coins only (zoo_ew and 41 others on 23), which the "
                                "registration did not know. Like for like (post hoc, disclosed): on the 8 common coins zoo_ew ranks 5 of 7 (0.527 vs 0.557, "
                                "h_C -0.06; Sharpe rank 6 of 7, h -0.12), on the four common v1c coins 3 of 7 (h_C +0.07); walk-forward re-selection in "
                                "the neighbourhood picks stop_k@0.8 and ties zoo_ew (+0.003 R, 95 % -0.07 .. +0.09); in all 298 it loses (-0.13 IS). "
                                "No measurable parameter hindsight in spec A; max(h_C, 0) = 0 under the registered and the 8-coin readings."},
    "D-FUT-ROLL": {"reading": "495 of 4,706 expected IS roll windows (10.5 %) hold no accepted roll; no missed window has a candidate gap z > 2 (code "
                              "check passes) and none has two flags. V11 P&L on missed-window candidate sessions is +1.1 % of the sleeve's IS P&L "
                              "(whole windows +0.2 %): premise confirmed, no sleeve-level roll artefact. The per-market rule fires mechanically for 6M, "
                              "6N, BRN and ETH; for 6M, 6N and ETH because their own IS P&L is near zero (ratio artefact); BRN is the one real case "
                              "(+0.96 % of NAV on 47 missed windows vs its own +2.2 %). A roll fix is the user's call (fix_class user-decision by rule)."},
    "D-V1C-DEBIAS3": {"reading": "With h_F 0.100 (sleeve Sharpe, through dsr_shift and the V1CH analog) and h_C 0, S_d3 = 0.90 (80 % 0.35-1.46; 90 % "
                                 "0.19-1.62) against V11U's S_d2 0.98: parameters take 0.086 more (9 % of S_d2). Restated for the 1.40: 0.91. Arms 0.90-0.94 "
                                 "(walk-forward FUT haircut 0.94); the 'signed' arm 1.11 uses the invalid 23-coin h_C and is void. Odds at S_d3: Fc / Fb / "
                                 "FcP 0.34 / 0.62 / 0.04; predictive 0.35 / 0.60 / 0.05 (S_d2 had 0.36 / 0.60 / 0.04). DSR of the official v1cP IS 0.97 "
                                 "(TREND N 2,034) / 0.96 (PROGRAM); of S_d3 0.80 / 0.75 (V[SR] over the 96 FUT books, whose IS book Sharpes have median 0.68). "
                                 "Reconciled to V11U books and S_d2 to 0.0."},
    "D-TF-1H-QA": {"reading": "The panel is clean (no duplicates, no inconsistent OHLC, 2-5 missing hours per symbol, filler runs 2.7 % of bars on 253 "
                              "symbols, worst VRTXSTOCKUSDT 618) but young: 242 of 317 symbols list after June (85 in July), so only 50 have >= 600 valid "
                              "bars in both IS and HO (IS p50 0 bars). Premise WRONG by the rule: REP-TAILX-TF / REP-VOV-TF / TRT-TFGAP cannot use an "
                              "April-June IS on this panel; 293 symbols carry >= 600 HO bars. The lake carries 31 of the 317 at 1h."},
    "D-TAILX-W60": {"reading": "Exact rebuild of tab_P1 and of H-TAILX-1 (+0.0571 IS / +0.0770 HO). With a 60-day own window on the same origins: "
                               "+0.0324 IS (t 2.54) and +0.0772 HO (t 2.06); ratio 0.57 >= 0.5, premise confirmed (own origins: +0.036 / +0.083)."},
    "D-DBT-FUND-QA": {"reading": "perp_funding_8h is an hourly rolling 8h figure, not 8h settlements: it equals the sum of the previous eight 1h prints "
                                 "only approximately (corr 0.9989, median |diff| 7.6e-8 against a median level 2.6e-5; exact on 2.5 % of rows), so the "
                                 "registered identity fails and the premise is MOVED: DBTFUND should build 8h values from the 1h prints. Gaps negligible "
                                 "(2 hours in 66,453), the FCAP pin rule marks nothing, annualised mean about 7 % (BTC), Deribit 1h bars end 2026-10-10, no OI."},
    "D-FUTRV-LIST": {"reading": "18 of 19 declared spreads have >= 2,520 overlapping IS sessions; ES / RTY has 2,259 (RTY from 2017). Premise confirmed."},
    "D-FUT-OHLC": {"reading": "18 of 47 markets fail the pre-set rule on 2005-2026H1, mainly inconsistent bars (h < max(o, c) or l > min(o, c)) in metals, "
                              "grains, softs and livestock (GC 5.5 %, KC 13 %, ZM 8.5 %) and degenerate ranges (h = l) in thin contracts (6M 54 %, NIY 65 %, "
                              "PA 69 %, PL 61 %, SI 23 %). 29 remain (< 35): premise moved; OSA-FUTVOL-RANGE's universe shrinks to 29 before registration."},
    "D-ALLPERP-PIT": {"reading": "Point in time: 674 of 680 perps listed after 2024-12-01 start on the listing day (6 later, none earlier); all 285 closed "
                                 "perps with an end time stop within 1 day of it; no missing days, duplicates or filler bars. 424 coins (99 closed) are "
                                 "eligible in both IS halves (premise confirmed), but 0 in the HO halves: a 3-month half holds only about 26 weekend days, "
                                 "below the 30 the spec requires, so TRT-WKND-COIN's HO rule needs a lower floor before registration."},
    "D-OPT-HASH": {"reading": "1,793 files (options 146, options_eth 27, deribit_ticks 1,538, tardis_deribit 82), 710.2 MB, hashed read-only; every "
                              "(size, mtime) identical before and after. Manifest data/research/ideation13/opt_manifest.jsonl, sha256 ceeae4011563fd69."},
    "D-V1C-LKCAL": {"reading": "Forward 60-day realised vol / 10 %: L_CRYPTO c_CRYPTO median 1.06 (26 % of IS days outside [0.7, 1.4]; L at its cap 4 on 9 % "
                               "of days), L_FUT c_FUT 1.07 (14 %), the uncapped book 1.07 (6 %), v1c 1.02 (4 %); HO 0.87 / 1.10 / 1.01 / 0.96. Not "
                               "grossly miscalibrated: a note only."},
    "D-V11-CAP": {"reading": "Against yfinance displayed-contract volume, V11 positions exceed 1 % of ADV on 30 % (USD 100m) and 60 % (USD 1bn) of IS "
                             "market-days, driven by the volume artefact V11U found (6M, PL, PA, SI, GC, 6C, 6A with p95 far above 100 % of ADV) and by "
                             "thin markets (51 % at USD 1bn even without the flagged ten); ES, CL and NG stay below 0.5 % of ADV at USD 1bn (p95). "
                             "Capacity cannot be read from yfinance volume; CFTC open interest or exchange volume would be needed (information only)."},
}


def _slim(hid: str, r: dict) -> dict:
    r = dict(r)
    for k in BULKY:
        r.pop(k, None)
    if hid == "D-FUT-ROLL":
        r["markets_summary"] = None
    return r


def record() -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        if C.exists(f"{hid}.json"):
            r = _slim(hid, C.load(f"{hid}.json"))
            r.update(OVERRIDE.get(hid, {}))
            m = {"registered": C.REGISTERED, "descriptive": True, "family": FAMILY.get(hid, "DESKAUD"), **r}
            note = f"IDEATION13 {hid}: {r.get('result')} ({r.get('rate_text')}); premise {r.get('premise')}"
        else:
            m = {"registered": C.REGISTERED, "descriptive": True, "family": FAMILY.get(hid, "DESKAUD"), "run": False,
                 "result": None, **OVERRIDE.get(hid, {})}
            note = f"IDEATION13 {hid}: not run ({m.get('reason', 'no output')})"
        rows.append(C.record(hid, "pooled", "inconclusive", m, note=note))
    return rows


if __name__ == "__main__":
    for row in record():
        print(row["id"], row["metrics"].get("result"), row["metrics"].get("premise"), json.dumps(row["metrics"].get("rate")))
