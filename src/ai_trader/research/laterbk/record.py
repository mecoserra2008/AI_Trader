"""LATERBK bookkeeping: D-LATERBK-P via hypotheses.record and one diary entry (captured appends, LF, for the commit on origin's blobs).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.laterbk.record
"""

from __future__ import annotations

from ai_trader.research.bystream import common as BS

from . import common as C

CAP = C.OUT / "append"


def main() -> None:
    pr = C.load("premise.json")
    m = {"checks": pr["checks"], "all_pass": pr["all_pass"], "feeds": pr["feeds"], "power_windows": pr["power_windows"],
         "carryx_power": pr["carryx_power"], "registered": ["LBK-VOLTF-EW4H-L", "LBK-COTX-ENERGY-L", "LBK-CARRYX1-L"],
         "not_registrable": ["BOOKX 15 non-producible streams", "XVB", "H-IN1-02 X4", "H-COTR-5s", "H-OPTMS-2", "H-FIX-4"],
         "descriptive": True, "tier3a_eligible": False, "premise_commit": "10d7c0c", "registered_commit": "a5d6958", "ledger_commit": "f41225f"}
    row = BS.record("D-LATERBK-P", "llm_in_sample", "inconclusive", m,
                    "LATERBK premise: RB-1 8 / 8 exact; 3 of 9 D-BOOKCAND-CENSUS rows registrable (VOLTF stream, COTX energy cell, "
                    "H-CARRYX-1 payer); powers x 0.5 0.155 / 0.10 / 0.50", data="data/research/laterbk/premise.json",
                    programme="LATERBK", version="laterbk.v1", cap_dir=CAP)
    body = (
        "LATERBK registered clean out-of-sample later reads for the book-tier candidates that D-BOOKCAND-CENSUS (ae6b496) found "
        "without one. Premise D-LATERBK-P 10d7c0c (committed alone), registration a5d6958, ledger f41225f; read code "
        "laterbk.later frozen at 10d7c0c.\n\n"
        "RB-1 8 / 8 exact: the 19 non-producible frozen-book streams and the 7 XVB streams rebuilt from persisted outputs equal "
        "BOOKX's stored streams; the VOLTF grid re-run is byte-identical (IS Sharpe 1.138, t 1.42); COTX CHANGE-fade-h5 trades "
        "and the energy stream equal (IS 0.221, t 0.97, p 0.167); H-CARRYX-1's W payer equals (IS 15.28, HO 11.70).\n\n"
        "Registered: LBK-VOLTF-EW4H-L (2027 H1, lake flow_3s passive, read 2027-07-15, power x 0.5 0.155), LBK-COTX-ENERGY-L "
        "(trades in 2027, read 2028-01-31, 0.10; data-failed unless the user refreshes CFTC + yfinance), LBK-CARRYX1-L (2027 H1, "
        "read 2027-07-15, 0.50; data-failed unless the user refreshes altwk/raw). Not registrable: BOOKX's other 15 "
        "non-producible streams (no forward producer), XVB (N1 / S1 sources ended; Q1 end-to-end not reproduced), H-IN1-02 X4 "
        "(N1 source ended 2025-09), H-COTR-5s (engine bound to the frozen panel; 1.5 GB above the 800 MB cap), H-OPTMS-2 "
        "(deribit_ticks + fits, no producer), H-FIX-4 (no statistic of its own; its gate read H-FIX-1L exists).\n\n"
        "Mistakes: one ungoverned `.venv` python `-c 1` probe while locating gitguard (no read, no write); premise.voltf wrote a "
        "29 MB grid copy into data/research/laterbk (over the 10 MB limit), moved to the session scratchpad, not deleted; two "
        "over-strict RB-1 comparisons (6-decimal rounding, tied sort keys) fixed before assembly. Report "
        "research/reports/laterbk_2027-01-02.md.")
    BS.diary("result", "LATERBK: later reads registered for 3 of 9 book-tier candidates lacking a clean OOS read", body,
             hyps=["D-LATERBK-P", "LBK-VOLTF-EW4H-L", "LBK-COTX-ENERGY-L", "LBK-CARRYX1-L"], tags=("LATERBK",), cap_dir=CAP)
    print(row["id"], row["segment"], row["verdict"])


if __name__ == "__main__":
    main()
