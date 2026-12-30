"""Record the LIQALL + BOOKNET exact checks (block LIQALL-BOOKNET, registered 6cbc6c6): one `pooled` row per D-id,
verdict `inconclusive` (the D-id placeholder, as IDEATION11-D .. 14-D); the outcome is metrics.result / rate / fix_class.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.liqall.record_d
"""

from __future__ import annotations

import json

from . import common as C

IDS = ("D-LIQ-ALL", "D-LIQ-FIX", "D-MM-LIQ", "D-V1CP-NETALL", "D-ER-GATE-NET", "D-V1CP-RISKLIM")
BULKY = ("ws16_live_L", "ws16_paper_L5", "paper_ai_L5", "paper_ai_live_L", "replay_L5", "replay_live_L", "live_14", "live_rows", "paper_ai_rows",
         "ws16_beyond_by_symbol", "ws16_reject_by_symbol", "rule_F_live_L", "rule_C_L9", "configs", "runs", "mm_replay_what_if", "books", "odds",
         "odds_high_arms", "per_trade", "cells", "streams", "rb_live", "rb_replay", "v1cp_book_live_limits", "v1cp_book_paper_limits", "live_rb")

READING = {
    "D-LIQ-ALL": "RB: RISKIN's 14-trade D-LIQ-STOP table reproduced exactly (max abs diff 0). At the live leverage rule L = min(10, max leverage) (10x on every "
                 "universe-L coin), 671 of 4,941 WS16 trend stops (13.6 %) sit at or beyond the isolated-margin liquidation price (d_liq = 1/L - mmr, 8.0-9.67 %), "
                 "91 more are thin (inside by less than the tier stop slip): 762 (15.4 %) fail a fail-closed check. By sleeve A 323 / 2,196, B 348 / 2,745; "
                 "by tier liquid 209 / 1,354, mid 350 / 2,125, illiquid 112 / 1,462; shorts 411 / 2,567, longs 260 / 2,374; IS 649 / 4,597, HO 22 / 344; "
                 "by year 2021 131 / 383 and 2022 166 / 884 highest, 2023 34 / 756. WS16 stop distances: median 5.8 %, p90 10.0 %, max 34.9 %. At the paper "
                 "exec leverage 5: 21 beyond, 1 thin. AI paper book (8 decisions) 0 at 5x and 0 at 10x; replay (591 of 913 decisions with an entry and a "
                 "stop) 0 at 5x and 0 at 10x (largest stop 4.6 %); live 14: 1 beyond (AVAXUSDT 1204001551abb9) and 1 thin (AVAXUSDT 1208001202f620), as "
                 "RISKIN. mmr: 3,583 WS16 trades predate every vintage and take the earliest on disk; 1,346 use the 0.5 / max-leverage proxy (ATOM, BCH, "
                 "DOT, ETC, FIL, TRX). Cross-margin arm: the config threshold (400 USD gross x (10 % + 2 %) = 48 USD) is covered by the latest live "
                 "snapshot's buffer, with and without the user's own positions (flags only). Post hoc (not registered): on the 1h last-price path, 394 of "
                 "the 671 beyond trades reach d_liq before their exit (23 of them winners); liquidating them changes the stream by -30 R of +1,557 R "
                 "(-0.006 R per trade): a safety and process issue more than a P&L one.",
    "D-LIQ-FIX": "Rule F (fail-closed: d_stop + tier slip <= 1/L - mmr) at L = min(10, max) refuses 762 / 4,941 (15.4 %; IS 737, HO 25); the refused trades "
                 "earned -0.037 R (R_fund -0.063) against the stream's +0.315 R, so refusing them RAISES the R-stream Sharpe: A IS 1.10 -> 1.14 (90 % "
                 "-0.08 .. +0.15), B IS 1.17 -> 1.26 (+0.003 .. +0.20), A HO 3.20 -> 3.18, B HO 1.82 -> 2.03. 489 of the 762 have stops above 10 % "
                 "(already refused live by max_stop_distance_pct; their mean R -0.165); the check's own bite on trades the 10 % cap passes is 273 "
                 "(182 beyond + thin; mean R +0.19). Rule C (L <= 9) refuses 477 (mean R -0.12), of which 26 pass the 10 % cap. Rule R (lower the "
                 "per-trade leverage to the largest integer that clears the check) refuses 0 and re-margins 762: L' 9 (285), 8 (206), 7 (133), 6 (74), 5 "
                 "(42), 4 (11), 3 (10), 2 (1); margin factor median 1.25, p90 1.67, max 5; R unchanged (fixed-risk sizing). At 10 -> 9 the required "
                 "margin with buffer 1.5 rises from 15.0 % to 16.7 % of notional (+11.1 %). AI paper book: 0 refused at 5x or 10x.",
    "D-MM-LIQ": "Config level (per-symbol USD-loss exit at the inventory cap plus one lot vs isolated liquidation): mm_illiq20 20 / 20 and mm_multi 49 / 50 "
                "symbols have the exit at or beyond liquidation (20x: d_liq min 2.5 %, median 4.0-4.3 %, against a 1.5 USD exit on a 15-25 USD cap plus "
                "one lot, median about 7.5 %); mm_weekend 16 / 20 and mm_weekend_auto 29 / 30 at 10x (12 USD long cap + lot: about 11.5 % vs d_liq about "
                "9.3 %); mm_nvda and mm_nvda_micro 1 / 1 (5 USD on 35 USD long / 12 USD short including a lot: 14-42 %); mm_mix20 (actually 10x) 0 / 20 and mm_oil_short 0 / 2 (6 USD on "
                "180 USD short: 3.2 %) exit first; mm.yaml (2x) 0 / 3. Pairs of the 20x / 10x configs: 116 / 144. The global 10 USD exit at max_gross "
                "400 is 2.5 %, inside liquidation only when every symbol moves together. Actual MM runs (9 runs with executions and an embedded config, "
                "1,723 states): at 10x, liquidation is closer than the USD exit in 1,054 / 1,709 states (all 492 states with <= 15 USD inventory; 520 "
                "/ 1,172 above 50 USD, mostly the oil run); at 2x 0 / 14. mm_replay what-if (4 symbols x 20 days, all variants, truncated at the 1.5 USD "
                "exit): 69 % of states at 20x and 41 % at 10x, almost all with <= 50 USD inventory. Under isolated margin a liquidation loses about the "
                "position margin (notional / L), which is below the USD limit at these sizes: the exchange pre-empts the bot's exit rather than "
                "breaching the limit. Under cross margin (inferred account mode) liquidation is account-level and far.",
    "D-V1CP-NETALL": "RB: v1c composed = book_daily_v1c.parquet to 0.0; D-V1C-DEBIAS3's odds reproduced exactly; v1cP 2022-01 .. 2026-06 Sharpe 1.379 = S_off. "
                     "Per-trade (spec A, the books' coins; IS / HO mean Delta R): peg -0.0034 / -0.0047, taker +0.0003 / +0.0006 (measured below 2 bp), "
                     "stop slip -0.0021 / -0.0035, funding at mark -0.0185 / -0.0040, 13-min hand-over -0.0026 / -0.0154 (303 trades without Binance "
                     "1m), sweep + peg lag -0.0025 / -0.0033; gap stop fills are in the exit price (0 flagged). Book (v1cP IS, Sharpe change / annual "
                     "drag): peg -0.002 / 0.02 %, taker +0.001, stop -0.000, funding mark -0.015 / 0.15 %, rescale -0.005 / 0.06 %, latency -0.005 / "
                     "0.05 %, sweep -0.003 / 0.03 %, FUT cost x1.5 (a sensitivity: no FUT cost survivor) -0.038 / 0.38 %. Composed: v1cP IS 1.391 -> "
                     "1.324 (-0.067; CAGR -0.76 pp; max DD +0.4 pp), 2022-01..06 -0.058, HO -0.068; v1c IS -0.064; v1c' replica (ZEC slot missing "
                     "from the stored streams) IS 1.242 -> 1.179 (-0.063), HO -0.066. Crypto lines alone (sum of marginals; interaction about 0 by the "
                     "first-order construction) about -0.03; FUT x1.5 is the largest single line. High arms (peg 2.0 / 3.5 / 4.5, FUT x2, adverse-OFI "
                     "bound): v1cP 2022-01..06 -0.105. S_d3 net = 0.896 - 0.058 = 0.838 (80 % 0.29-1.41); FcP odds at S_d3 net: success 0.317, "
                     "inconclusive 0.634, contradicts 0.049 (gross 0.335 / 0.621 / 0.044); predictive 0.330 / 0.612 / 0.058; high arms S_d3 0.79, "
                     "FcP success 0.303.",
    "D-ER-GATE-NET": "RB: arm (a) reproduces PKTAUD (0 blocked at 0.10; all 4,941 at 0.092 and 0.081). (b) measured per-tier costs: the flat-trade cost "
                     "change is +0.0009 R (liquid), -0.0059 (mid), -0.0122 (illiquid), so at 0.10 every mid and illiquid entry is blocked: 3,587 / 4,941 "
                     "(73 %); passed (liquid) trades earned +0.42 R vs blocked +0.28 R; sleeve IS Sharpe A 1.10 -> 0.76, B 1.17 -> 0.88. (c) (b) minus the "
                     "flat per-side funding (longs 0.118, shorts -0.011 R): 2,761 (56 %) blocked, i.e. every long and 387 of 2,567 shorts; the blocked "
                     "trades earned +0.49 R (R_fund +0.39) against +0.10 R for those passed: the gate would remove the best trades (long trend winners), "
                     "IS Sharpe A 1.10 -> 0.06, B 1.17 -> 0.31 (HO A 3.20 -> 3.02, B 1.82 -> 0.64). Arm HO funding (0.038 / -0.002): 4,239 (86 %). At "
                     "PRIOR_NET_R 0.092: arm (c) 4,147 (84 %); at 0.081 every arm blocks all 4,941.",
    "D-V1CP-RISKLIM": "RB passes: the port agrees with every journaled reason code it can reproduce on all 26 live and 591 replay decisions with a side "
                      "(live: 11 codes, 100 %, after treating the 8 learning-gate decisions at the -0.15 threshold in force; replay: 5 codes, 100 %, "
                      "after reading the journaled portfolio as the post-decision state); duplicate_symbol, daily_loss_budget, correlated_hedge, "
                      "insufficient_margin and the replay's equity-sized checks are not reproducible from the journals. Replay: the live set blocks "
                      "1,843 / 2,196 spec A entries on universe L (84 %; first reason max_same_direction 974, max_open_positions 631, correlated_hedge "
                      "125, stop_too_far 82, min_lot_over_max_loss 31) and 2,233 / 2,745 spec B (81 %); spec A on v1c''s coins (BTC ETH SOL XRP HYPE; "
                      "ZEC not in er_trades) 216 / 460 (47 %; same direction 107, min lot 58: BTC 65 and ETH 23 entries cannot meet USD 2 at the "
                      "minimum lot). The paper set blocks 1,744 / 2,196 (cluster cap 3: 1,696) and 92 / 460 on v1c''s coins. R-stream Sharpe with the "
                      "live limits: A IS 1.10 -> 0.55, HO 3.20 -> 2.08; B IS 1.17 -> 0.64; v1c' coins IS 0.95 -> 0.73. The sigma cap never binds by "
                      "construction (stops at min(4.0, 0.99 x cap)). v1c' replica book (blocked trades removed on their exit day, first order): live "
                      "limits IS 1.242 -> 1.217, HO 1.486 -> 1.276; paper limits IS 1.237, HO 1.564.",
}


def _slim(r: dict) -> dict:
    r = dict(r)
    for k in BULKY:
        r.pop(k, None)
    return r


def _key(hid: str, r: dict) -> dict:
    if hid == "D-LIQ-ALL":
        return {k: {x: r[k].get(x) for x in ("n", "beyond", "thin", "reject_F", "beyond_fee_arm", "gap_pct_q", "max_d_stop_pct")}
                for k in ("ws16_live_L", "ws16_paper_L5", "paper_ai_L5", "paper_ai_live_L", "replay_L5", "replay_live_L", "live_14")} | \
            {"ws16_by_tier": r["ws16_live_L"]["by_tier"], "ws16_by_sleeve": r["ws16_live_L"]["by_sleeve"], "ws16_by_seg": r["ws16_live_L"]["by_seg"],
             "ws16_by_year": r["ws16_live_L"]["by_year"], "ws16_by_side": r["ws16_live_L"]["by_side_lab"], "live_rb_ok": r["live_rb"]["ok"]}
    if hid == "D-LIQ-FIX":
        return {k: {x: r[k][x] for x in ("refused", "share", "refused_mean_R", "refused_mean_R_fund", "sleeves")} for k in ("rule_F_live_L", "rule_C_L9")}
    if hid == "D-MM-LIQ":
        return {"configs": {k: {x: v[x] for x in ("leverage", "n_symbols", "n_liq_first", "d_liq_min", "d_liq_median", "d_exit_worst_median", "global_exit_at_max_gross")}
                            for k, v in r["configs"].items()}, "runs_by_leverage": r["runs"]["by_leverage"], "mm_replay": r["mm_replay_what_if"]}
    if hid == "D-V1CP-NETALL":
        return {"composed": {b: r["books"][b]["composed"] for b in r["books"]}, "high_arms": {b: r["books"][b]["composed_high_arms"] for b in r["books"]},
                "marginal_v1cP_IS_d_sharpe": {k: v["IS"]["d_sharpe"] for k, v in r["books"]["v1cP"].items() if k not in ("official", "composed", "composed_high_arms")},
                "S_d3_net": r["odds"]["S_d3_net"], "band80_net": r["odds"]["band80_net"], "odds_net": r["odds"]["net"], "odds_rb_equal": r["odds"]["rb_equal"],
                "high_arms_S_d3_net": r["odds_high_arms"]["S_d3_net"]}
    if hid == "D-ER-GATE-NET":
        return {k: {x: v[x] for x in ("blocked", "share", "mean_R_blocked", "mean_R_passed", "mean_R_fund_blocked", "mean_R_fund_passed", "sleeve_sharpe")}
                for k, v in r["cells"].items()}
    if hid == "D-V1CP-RISKLIM":
        return {"streams": {k: {x: v[x] for x in ("n", "blocked", "blocked_share", "blocked_first", "mean_R_accepted", "mean_R_blocked", "segments")}
                            for k, v in r["streams"].items()},
                "rb_live": {k: v["rate"] for k, v in r["rb_live"]["agreement"].items()}, "rb_replay": {k: v["rate"] for k, v in r["rb_replay"]["agreement"].items()},
                "v1cp_book_live": {sg: [r["v1cp_book_live_limits"][sg]["official"]["sharpe"], r["v1cp_book_live_limits"][sg]["limited"]["sharpe"]] for sg in ("IS", "SOFF", "HO")},
                "v1cp_book_paper": {sg: [r["v1cp_book_paper_limits"][sg]["official"]["sharpe"], r["v1cp_book_paper_limits"][sg]["limited"]["sharpe"]] for sg in ("IS", "SOFF", "HO")}}
    return {}


def record() -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        if C.exists(f"{hid}.json"):
            full = C.load(f"{hid}.json")
            r = _slim(full)
            r["key"] = _key(hid, full)
            r["reading"] = READING[hid]
            if hid == "D-LIQ-ALL" and C.exists("D-LIQ-ALL_posthoc_mae.json"):
                r["posthoc_mae"] = C.load("D-LIQ-ALL_posthoc_mae.json")
            m = {"registered": C.REGISTERED, "descriptive": True, "family": "DESKAUD", **r}
            note = f"{m.get('programme', '')} {hid}: {r.get('result')} ({r.get('rate_text')})"
        else:
            m = {"registered": C.REGISTERED, "descriptive": True, "family": "DESKAUD", "run": False, "result": None}
            note = f"{hid}: not run (no output)"
        rows.append(C.record(hid, "pooled", "inconclusive", m, note=note))
    return rows


if __name__ == "__main__":
    for row in record():
        print(row["id"], row["metrics"].get("result"), row["metrics"].get("fix_class"), json.dumps(row["metrics"].get("rate")))
