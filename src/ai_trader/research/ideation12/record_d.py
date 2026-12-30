"""Record the IDEATION-12 exact checks (block IDEATION12-D): one `pooled` row per D-id, verdict `inconclusive` (the D-id
placeholder, as IDEATION11-D); the outcome is metrics.result / bug / premise / rate / fix_class.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ideation12.record_d <registration commit>
"""

from __future__ import annotations

import sys

from . import common as C

IDS = ("D-V1C-RESCALE", "D-V1C-FUNDMARK", "D-V1C-SWEEP", "D-SWEEP-RULE", "D-LIQ-COV-PEG", "D-XV-COINC", "D-SPOTLEG-BE", "D-XS-CTRFLAG",
       "D-LATE-FEEDS", "D-XSV4-PIN", "D-DERIBIT-REC-RET")
BULKY = ("rows", "per_coin", "slips_bp", "lines_per_day", "by_part_class", "picks", "reproduction", "registry_text")

# Readings written here after reading the outputs (research/reports/ideation12_dchecks_2026-12-30.md); registered fields kept.
OVERRIDE = {
    "D-V1C-RESCALE": {"reading": "Re-sizing open WS16 spec A legs every day costs v1c 0.044 % (IS) / 0.081 % (HO) of capital a year at the measured "
                                 "taker leg and v1c' 0.058 / 0.112 %; Sharpe changes -0.004 / -0.008 (v1c) and -0.006 / -0.009 (v1c'). Far below "
                                 "the 0.5 % bar: no rebalance band. Composed v1c equals book_daily_v1c.parquet to 0; lev x W = V to 0. TRB and FUT "
                                 "re-scale 9-14 x their mean exposure a year (not costed: no stored gross notional)."},
    "D-V1C-FUNDMARK": {"reading": "Mark-pricing the settlements raises spec A funding by +0.018 R per trade IS (longs +0.039, shorts -0.001) and +0.004 R "
                                  "HO. Book effect: v1c -0.135 % (IS) / -0.027 % (HO) a year, v1c' -0.170 / -0.033 %; Sharpe 1.396 -> 1.382 (v1c IS). "
                                  "Below the 0.25 % disclosure bar. 67 settlements sit exactly at a stop exit (AUD-ER-FUND excludes them, the books "
                                  "include them)."},
    "D-V1C-SWEEP": {"reading": "Adding EXECCOST's per-fill sweep cost and AUD-PEGT's lag cost (Part B values) to every WS16 entry costs -0.0026 R (IS) / "
                               "-0.0033 R (HO) per trade, 0.8-1.0 % of the mean net R; v1c -0.026 / -0.044 % a year. No book number moves."},
    "D-SWEEP-RULE": {"reading": "The queue-safe port reproduces peg_flags / pegx exactly on 9 symbol-days (1,616 decision-sides; filled, w, mark60 "
                                "identical). Touch rule: only 8 fills (0.5 %) are new; it mostly moves fills earlier. Pooled per-average-fill sweep "
                                "cost -0.53 bp (share 22.0 %, D -2.39 bp) queue-safe vs -0.35 bp (19.9 %, -1.73 bp) touch: 66 % survives, premise "
                                "confirmed. Liquid holds (-0.95 vs -0.91), mid shrinks (-0.63 vs -0.39), illiquid has no cost on either rule (2 "
                                "clusters). 2026-11-18 has no tiered crypto rows in peg_flags (9 of the 12 registered symbol-days)."},
    "D-LIQ-COV-PEG": {"reading": "All 525,885 fills inside the liquidation window fall in LIQCOST-covered minutes (477 November fills precede LIQ_START). "
                                 "The 335 uncovered hours hold no peg fill: pegs need 3 s candles, and the liquidation and flow streams fail together. "
                                 "INFRAUD's live and up bits are set at 98.1 % of fills. MEC-SWEEP-LIQ can use every fill."},
    "D-XV-COINC": {"reading": "XV7 spikes are frequent: 82.5 % of COSTAUD's taker decision-sides fall within 60 minutes after a spike on the same coin "
                              "and 56.5 % after an adverse one (5-minute arm 5.9 %); the adverse spikes' mean relative Bybit leg is 2.0 bp (about "
                              "0.004 R at a 523 bp stop). WS16 closed entries on the tape window: 2 (open trades are not in er_trades); AI intents: "
                              "8, 3 after an adverse spike. Premise confirmed by the rule; the target is a small cost on most decisions, not a rare "
                              "event."},
    "D-SPOTLEG-BE": {"reading": "At the PUBLIC VIP0 spot fee (0.10 % / 0.10 %, the account's fee is not on record), HO longs on the 13 spot-book coins "
                                "earn a mean margin of +0.031 R (90 % -0.002 .. 0.074; n 86; 38 % of trades individually) by holding spot; break-even "
                                "spot fee 16.6 bp a side. IS +0.103 R (break-even 36.7 bp). The other 10 coins at pooled spot slips: HO -0.020 R. "
                                "Premise confirmed (HO mean > 0), with a band touching 0."},
    "D-XS-CTRFLAG": {"reading": "On 27,462 evaluable crypto prints (789 first-seen snapshots, 2026-12-08 .. 12-29) the flat 25 bp flag fires on 9.6 %, "
                                "and 64 % of its flags come from five coins (BTW, INIT, O, EDEN, BARD). The trailing 7-day centred flag at the same "
                                "share needs k 1.73 and spreads over 68 coins (top-5 20 %); it keeps 19 % of the flat flags. TRT-BASISSD's k 2.01 "
                                "flags 5.8 %."},
    "D-LATE-FEEDS": {"reading": "Seven of eight feeds are live (xvenue, xs archive, flow_3s linear and spot, sessions, deribit_svi daily, 1h bars); the "
                                "January-February MSTAPE extraction does not exist (user, data gap 4). Free disk 29.8 GB at 0.68 GB a day reaches the "
                                "20 GB floor about 2027-01-13, before every LATEREAD2 data end (02-01 .. 07-01): data gap 1 decides all six reads. "
                                "flow_3s older than 14 days is prunable from the lake, but data/archive/flow_3s holds the copies (through 12-27) on "
                                "the same disk."},
    "D-XSV4-PIN": {"reading": "766 shadow lines on 44 days: weights and training time are the pinned ones on every line. 102 lines (2026-11-27 23:00 and "
                              "12-20 21:00 .. 12-25 01:00) report code_sha256_ok false for src/ai_trader/ml/hourly.py, which has no commit since "
                              "11-15, so the running working copy differed from the pinned file in those hours. 7 duplicate ids; 759 of 1,057 hours "
                              "(72 %) have a line, longest gap 66 h (November). Mismatch by the rule; AUD-XSV4-Q90 should exclude the 102 lines (or "
                              "report them as an arm) and state its hour coverage."},
    "D-DERIBIT-REC-RET": {"reading": "The recorder holds 6 days (2026-12-25 .. 12-30, 208 MB, about 42 MB a day). At 60-day retention the first prune is "
                                     "2027-02-24, so nothing is pruned before D-TCAL-3 (a queue item, not a registry id) or AUD-SVIX-INPUT's window "
                                     "(decision days 2026-12-28 .. 2027-01-26). Data gap 3 is not urgent before late February."},
}


def record(registered: str) -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        r = C.load(f"{hid}.json")
        r.update(OVERRIDE.get(hid, {}))
        for k in BULKY:
            r.pop(k, None)                               # kept in data/research/ideation12/<id>.json
        if hid in ("D-V1C-RESCALE", "D-V1C-FUNDMARK"):
            for b in r.get("books", {}).values():
                b.pop("per_coin", None)
        m = {"registered": registered, "descriptive": True, "family": "DESKAUD", **r}
        rows.append(C.record(hid, "pooled", "inconclusive", m,
                             note=f"IDEATION12 {hid}: {r.get('result')} ({r.get('rate_text')}); premise {r.get('premise')}"))
    return rows


if __name__ == "__main__":
    for row in record(sys.argv[1]):
        print(row["id"], row["metrics"]["result"])
