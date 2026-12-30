"""Record the IDEATION-14 exact checks (block IDEATION14-D, registered e2b6aae): one `pooled` row per D-id, verdict
`inconclusive` (the D-id placeholder, as IDEATION11-D .. 13-D); the outcome is metrics.result / premise / rate / fix_class.
An id whose output is missing is recorded as not run (metrics.run false) with the reason.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ideation14.record_d
"""

from __future__ import annotations

import json

from . import common as C

IDS = ("D-V1CP-STRESS", "D-V1CP-DD", "D-DDP95", "D-BOOKX-FAM", "D-BN1H-QA", "D-TF-LAKE30", "D-FPHI-QA")
FAMILY = {"D-V1CP-STRESS": "trend", "D-V1CP-DD": "trend", "D-DDP95": "trend", "D-BOOKX-FAM": "trend"}
BULKY = ("per_symbol", "labels", "merge", "cells", "arm_v1c", "arm_analog_LIQ6H_PITLIQ50", "arm_btc_dd365", "arm_vix25", "arms", "primary_analog_181d",
         "primary_vol_scaled_3y", "primary", "w1_units", "rb_debias3_FcP", "rb_method_A_vs_spec", "primary_v1cP", "decay_identity", "units", "totals")

# Readings written after reading the outputs (research/reports/ideation14_dchecks_2026-12-30.md); registered fields kept.
OVERRIDE: dict[str, dict] = {
    "D-V1CP-STRESS": {"reading": "v1cP IS (2,007 days): the crypto / FUT contribution correlation is zero unconditionally (daily r 0.01 [-0.03, 0.06], weekly 0.04 "
                                 "[-0.08, 0.15]) and on BTC-drawdown days (BTC >= 20 % below its running high, 1,263 days: -0.005 [-0.06, 0.06]). On VIX > 30 "
                                 "days (96; 2022 and April 2025) it is positive but not decisive: 0.21 [-0.05, 0.42] (Spearman 0.13; VIX > 25, 274 days: 0.10 "
                                 "[-0.04, 0.23]; 25 VIX weeks 0.21 [-0.20, 0.74]). On the worst 10 % of book days r is -0.58, negative by construction (the set "
                                 "selects on the sum); against the circular-shift independence null (median -0.66, p95 -0.58) the excess is +0.08, at the null's "
                                 "95th percentile: mild tail dependence. Both clusters lose on 69 % of those days and FUT carries 66 % of their summed loss. No "
                                 "IS conditional set has decisive lb95 > 0.30: no stress flag. The v1c (with TRB) and v1c' analog arms agree (worst-decile "
                                 "excess +0.05 / +0.09, VIX 0.18 / 0.20). HO (175 days, BTC in a > 20 % drawdown on every day, VIX > 30 on 3): r -0.10 [-0.27, 0.08]."},
    "D-V1CP-DD": {"reading": "RB: D-V1C-DEBIAS3's FcP odds reproduced exactly (P_K2 0.00005 / 0.0006 / 0 and P_success 0.3353 / 0.1887 / 0.5231 at S_d3 / p10 / "
                             "p90); the de-biased analog's IS Sharpe 0.4602 matches to 0.0; its IS vol is 10.1 %. Over the 181-day FcP window at S_d3 0.90: max DD "
                             "p50 5.3 %, p90 8.7 %, p95 9.9 %; longest time under water p50 83, p90 159, p95 172 days; drawdown on the read day p50 2.4 %, p90 "
                             "6.7 %. P(max DD > 18.11 %) 0.00005 (1 path in 20,000), > 15.0 % 0.0013, > the frozen p95 9.06 % 0.079. Band: p10 (0.35) p95 DD "
                             "11.4 %, P(> 18.11 %) 0.0005; p90 (1.46) 8.5 %, 0.00005; predictive 10.2 %, 0.0001; S = 0: 12.5 %, 0.0012. Arms (10 % vol, "
                             "official shape, blocks 10 / 40, HO-inclusive sample) move the p95 by at most 0.7 pp; P(> 18.11 %) stays <= 0.0005. The clause is "
                             "close to vacuous at the expected Sharpe (information for the user)."},
    "D-DDP95": {"reading": "6,428 (stream, origin) pairs, 296 streams, 37 semiannual origins 2008-01 .. 2026-01, 55 ONC families (413 pairs excluded for < 60 "
                           "non-zero trailing days). The coded K2 / FcP method (empirical p95 of rolling 182-day windows over the trailing 3 years, vol-scaled) "
                           "UNDER-COVERS: the next 182 days' max DD exceeds it in 11.8 % of pairs (origin-mean 11.2 %, family-weighted 13.0 % [11.3, 14.6]) "
                           "against a nominal 5 %; 32 of 37 origins and 50 of 55 families are above 5 %. A block bootstrap on the same window is closer "
                           "(family-weighted 7.3 % [6.4, 8.5]). 2 x p95 is rarely exceeded: 0.46 % [0.11, 0.96] (bootstrap 0.31 %). Realised / p95: median "
                           "0.54, p95 1.24, p99 1.63. Arms: 5-year window 11.6 % [8.0, 13.1] (2 x: 0.8 %); raw returns 13.0 % [9.7, 16.2] (2 x: 1.2 %; 2,532 "
                           "pairs with a daily return <= -1 excluded); origins from 2018 13.3 % [11.5, 15.3]. A rolling-window p95 behaves like a forward "
                           "p87-p89; 2 x p95 remains a rare-event bar (about 0.5 % per stream-half-year)."},
    "D-BOOKX-FAM": {"reading": "Weekly 2005-01-03 .. 2026-12-20 (1,146 weeks); 1,623 of 52,003 pairs (3 %) had < 104 common weeks and were set to 0. Ward + "
                               "silhouette picks k = 56 of 2 .. 60 (q 0.96). Eigenvalue effective N: participation ratio 51.5, entropy 99.2; average-correlation "
                               "N 34.0 (mean off-diagonal rho 0.026). Largest clusters: a mixed low-correlation group of 22, XTA-ETF 14, crypto trend 13 "
                               "(XTA-CRYPTO 5, WS16-SPEC 5, TRB 2, XSEW 1), COTX 13 / 12 / 12, TRENDSR-FUT 10. Arms: >= 4 years 53, vol-scaled 44, average "
                               "linkage 29, k <= 20 at its bound. The 323 streams hold about 30-55 independent families."},
    "D-BN1H-QA": {"reading": "180 files + 7 refresh files, 3.87 M hourly bars to 2026-12-28 23:00 UTC: 0 duplicate or off-hour ts, 0 OHLC-inconsistent bars, 182 "
                             "missing hours, 105 incomplete hours, 76 consecutive-hour jumps > 50 %. Flat bars 0.33 %, 99.5 % of them in zero-volume runs >= 3 h "
                             "(12,617 bars, 0.326 %), concentrated in LITUSDT 7,815, ICPUSDT 2,486, AIAUSDT 947, PUMPFUNUSDT 639, AERGOUSDT 470, BNXUSDT 260. "
                             "All 7 refresh files equal the old files on every price / volume field of every common hour, differ only in OI on 23 hours, drop "
                             "nothing and add up to 216 hours: the refresh supersedes for price statistics. Units: 98 with >= 2,000 valid bars in both pilot IS "
                             "halves, 41 under equal 2021-2023 / 2023-2026H1 halves, 163 with >= 1,000 in both HO halves. Premise confirmed on the pilot halves."},
    "D-TF-LAKE30": {"reading": "RB: TFLATE premise d's first / last bar and counts reproduced exactly (30 / 30). To 2026-12-30 every symbol trades 24/7 with 0 "
                               "missing hours, 0 duplicates and 0 OHLC-inconsistent bars since its first lake bar (10 from 2026-04-21 .. 06-15, 20 from 2026-11-05); "
                               "every December day holds 24 bars; filler-run removal is 0 for 22 symbols but 13.1 % CORZUSDT, 8.5 % XLEUSDT, 3.9 % TLTUSDT, 3.1 % "
                               "GDXUSDT, 2.9 % IWMUSDT. klines = lake on 99.94 % of 49,358 overlap bars. All 30 are in live.symbols, Trading, last bar 0.8 h old: "
                               "30 / 30 usable; W1 units 30 / 30 / 29 (gap / close / vov). Power at one-sided 5 %: 0.69 (partial 0.41, n 30), 0.42 (0.29, n 29). "
                               "Disk free 31.5 GB vs the 20 GB floor. Premise confirmed; risks are the known ones (collector continuity, disk path)."},
    "D-FPHI-QA": {"reading": "1,127 files, 2.39 M prints: 0 duplicate / off-minute / off-hour ts, 0 prints after a closed perp's end (288 closed; last print "
                             "0-9 h before end). 769 interval switches, 208 gaps; 69 live perps' modal interval differs from their current funding interval. "
                             "Zero runs (>= 3) hold 111,383 prints, almost all on TradFi perps (stock 76 %, ETF 75 %, commodity 56 %, forex 87 % of their "
                             "prints; crypto 0.2 %). Decay identity exact: desk.xs.decay_cost = readaud decay7 on 1,003 origins (max relative difference 0.0; "
                             "24 h form 3.6e-16). Origins IS 239,005 / HO 104,638; decile extremes with fread's mid-rank flag IS 29,379 / HO 12,071, about a "
                             "sixth (IS) to a fifth (HO) of the pilot's 171,549 / 61,934 (a post hoc diagnostic reproduces the pilot's size, 188,887 IS, with an inclusive p10 / p90 "
                             "flag that counts tied baseline prints). HO extreme cells: 4 h 6,432, 8 h 5,436, 1 h 202, 2 h 1. Premise MOVED: totals below the "
                             "100,000 / 40,000 floors, 1 h / 2 h arms underpowered, TradFi perps to be excluded or separated."},
}


def _key(hid: str, r: dict) -> dict:
    """Compact numbers kept in the result row (the full output stays in data/research/ideation14/<id>.json)."""
    if hid == "D-V1CP-STRESS":
        P = r["primary_v1cP"]
        return {f"{seg}_{fr}_{k}": {a: P[seg][fr][k].get(a) for a in ("n", "r", "decisive_lb95", "decisive_ub95", "r_excess")}
                for seg in ("IS", "HO") for fr in ("daily", "weekly") for k in ("all", "worst10", "btc_dd20", "vix")}
    if hid == "D-V1CP-DD":
        P = r["primary_analog_181d"]
        return {"rb_ok": all(v["equal"] for v in r["rb_debias3_FcP"].values()), "analog_IS_vol_ann": r["analog_IS_vol_ann"],
                **{nm: {"maxdd": P[nm]["maxdd"], "tuw_longest_days": P[nm]["tuw_longest_days"], "P_dd_gt_18.11": P[nm]["P_dd_gt_18.11"],
                        "P_dd_gt_15.0": P[nm]["P_dd_gt_15.0"], "P_dd_gt_p95_9.06": P[nm]["P_dd_gt_p95_9.06"]} for nm in P}}
    if hid == "D-DDP95":
        P = r["primary_vol_scaled_3y"]
        out = {c: {a: P[c][a] for a in ("pairs", "pooled", "origin_mean", "family_weighted", "family_weighted_ci95")} for c in ("ex1_A", "ex2_A", "ex1_B", "ex2_B")}
        out["arms"] = {a: {c: [v[c]["family_weighted"], *v[c]["family_weighted_ci95"]] for c in ("ex1_A", "ex2_A", "ex1_B", "ex2_B")} for a, v in r["arms"].items()}
        out["rb_ok"] = r["rb_ok"]
        return out
    if hid == "D-BOOKX-FAM":
        return {"n_eff": r["primary"]["n_eff"], "eig": r["eig"], "arms": r["arms"], "top_clusters": r["primary"]["clusters"][:8]}
    if hid == "D-BN1H-QA":
        return {"totals": r["totals"], "units": r["units"], "refresh_supersedes": {s: m["rule_refresh_supersedes"] for s, m in r["merge"].items()}}
    if hid == "D-TF-LAKE30":
        return {"rb_ok": r["rb_tflate_premise_d"]["ok"], "w1_units_usable": r["w1_units_usable"]}
    if hid == "D-FPHI-QA":
        return {"totals": r["totals"], "cells": r["cells"], "decay_identity_ok": r["decay_identity"]["ok"], "decay_worst_rel": [r["decay_identity"]["worst_rel_7d"], r["decay_identity"]["worst_rel_24h"]]}
    return {}


def _slim(r: dict) -> dict:
    r = dict(r)
    for k in BULKY:
        r.pop(k, None)
    return r


def record() -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        if C.exists(f"{hid}.json"):
            full = C.load(f"{hid}.json")
            r = _slim(full)
            r["key"] = _key(hid, full)
            r.update(OVERRIDE.get(hid, {}))
            m = {"registered": C.REGISTERED, "descriptive": True, "family": FAMILY.get(hid, "DESKAUD"), **r}
            note = f"IDEATION14 {hid}: {r.get('result')} ({r.get('rate_text')}); premise {r.get('premise')}"
        else:
            m = {"registered": C.REGISTERED, "descriptive": True, "family": FAMILY.get(hid, "DESKAUD"), "run": False,
                 "result": None, **OVERRIDE.get(hid, {})}
            note = f"IDEATION14 {hid}: not run ({m.get('reason', 'no output')})"
        rows.append(C.record(hid, "pooled", "inconclusive", m, note=note))
    return rows


if __name__ == "__main__":
    for row in record():
        print(row["id"], row["metrics"].get("result"), row["metrics"].get("premise"), json.dumps(row["metrics"].get("rate")))
