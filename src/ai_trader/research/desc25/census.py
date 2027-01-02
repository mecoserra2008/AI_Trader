"""D-BOOKCAND-CENSUS (DESC25, registered db640d4): which book-tier (section 3a, p < 0.15) candidates lack a clean
out-of-sample read?

Candidate rows are curated from the registry, the results file (tier3a-true rows), the ledger, BOOKX's frozen book and
producible set, and the BOOKX / BOOKXR / BOOKV1 / XVB / VOLTF / COTX reports (the mapping from a candidate to its reads is
stated per row in CANDS and in the report). The script fills, from origin's files: the registration commit / date of the
candidate's first id (git log -S on origin/main), the tier3a-true result rows, and for every read id its ledger fields
(registered, read_date, status, feed / loop, post_hoc). 'Clean OOS read' = a registered read whose data accrue after its
registration (ledger status running / running_passive) and that scores the candidate's own stream or book; a holdout used
in selection is in-sample (RESEARCH_PROTOCOL 3b).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc25.census
"""

from __future__ import annotations

import json
import subprocess

import pandas as pd
import yaml

from . import common as C

_L = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# (candidate, first id, holdout used in selection, own reads (score the candidate itself), related reads (other object), waits on, note)
CANDS = [
    ("BOOKX frozen book: producible sub-book (46 of 65 streams, 43.75 % of risk; F1-P) and HRP recipe (F2)", "H-BOOKX-C0",
     "yes (3a screen needs HO same sign; frozen on all data to 2026-12-22)", ["H-BOOKX-F1", "H-BOOKX-F2"], [],
     "bookx_fwd loop re-running TRENDSR / XTA / WS16 producers and the CARRY-F log", "F1 as registered cannot meet its 70 % coverage"),
    ("BOOKX frozen book: the 19 non-producible streams (OPTX 8, carry 3, TRB 2, RVX 2, FUNDX 2, VOLTF 1, COTX 1)", "H-BOOKX-C0",
     "yes (same screen)", [], ["H-OPTX-F", "H-RVX-F", "H-CARRY-1", "H-FUNDX-F1", "H-COTX-F2a"],
     "nothing marks these streams (excluded from bookx_fwd by the pre-reconciliation rule)",
     "related reads score other cells (best OPTX book, RVX-1, gated carry, FUNDX F-cells not started, COTX LE cells)"),
    ("XVB Nasdaq intraday streams (7; 5 pass 3a)", "H-BOOKX-C11", "yes (BOOKX addendum c screen with HO same sign; post hoc)",
     [], ["REP-D3SE-XV-L"], "none registered for the XVB streams", "random-entry null p 0.30, DSR <= 0.36 (BOOKX)"),
    ("VOLTF stream (VOLTF|ew4h|pooled, in the frozen book)", "H-VOLTF-1", "yes (frozen-book selection)", [],
     ["H-VOLTF-F1", "H-VOLTF-F2"], "lake DVOL / bars accrue, but only for the two forecast reads",
     "F1 / F2 are vol-forecast reads, not the trend stream's P&L"),
    ("COTX book (COTX|CHANGE-fade-h5|cls|energy, in the frozen book)", "H-COTX-1", "yes (frozen-book selection)", [],
     ["H-COTX-F2a", "H-COTX-F2b", "H-COTX-F2c", "H-COTX-F2d", "H-COTX-F"], "CFTC weekly reports (passive) for the LE cells only",
     "COTX is the frozen book's worst family (-0.44 Sharpe leave-one-out)"),
    ("Book v1 / v1b (V11 + spec A six coins + carry cell)", "H-BOOKV1-F", "yes (components chosen after the BOOKX / TRENDSR / WS16 results incl. HO)",
     ["H-BOOKV1-F", "H-BOOKV1-Fb"], [], "bookv1_fwd loop", ""),
    ("Book v1c / V1C' (v1c-prime)", "H-BOOKV1-Fc", "yes (as v1)",
     ["H-BOOKV1-Fc", "H-BOOKV1-FcP", "H-V1C-FcP-vs-Fc", "H-V1CH-F1", "BK-FC-L", "AUD-V1CP-VOL-L", "AUD-V1CP-CORR-L", "REP-V1CP-CORR17-L"],
     [], "bookv1_fwd loop (v1c producer rows); v1cfwd", ""),
    ("V1C' component: V11 futures trend (TRENDSR trend-only; DYNT / H-COMPA-22 is its COMPA twin)", "H-COMPA-22",
     "V11 picked best of 13 variants in-sample; HO seen before the forward registration", ["H-TRENDSR-F1"],
     ["OVL-V11-HRP-L", "AUD-V11-VOLCAL-L", "MEC-V11-RESPCURVE-L"], "trendsr_fwd loop (trendsr.forward cache)", ""),
    ("V1C' component: spec A crypto sleeve (BTC ETH AVAX SOL ENA SUI)", "H-BOOKV1-F", "yes (coins passing the BOOKX screen with HO same sign)",
     ["H-BOOKV1-Fc"], ["OVL-TSTOP72-WS16-L", "OVL-CLUSCAP-WS16-L"], "bookv1_fwd; Bybit bars for the -L overlays", "sleeve scored only inside the book"),
    ("V1C' component: funding carry cell (CARRY grid1)", "H-CARRY-1", "yes (frozen-book cell)", ["H-CARRY-1"], ["H-CARRYX-11F"],
     "CARRY-F runner log", ""),
    ("H-IN1-27 MEF (fade MTD IVV-minus-TLT)", "H-IN1-27", "no (INTAKE1 primary; HO read once)", ["H-IN1F-01"], [], "compa / intake forward loop", ""),
    ("H-IN1-02 X4 per-market 3a cells", "H-IN1-02", "n/a (per-market cells, HO only for 5m)", [], ["H-IN1F-03"], "none for X4",
     "IN1F-03 reads X6, a different rule"),
    ("H-CB-CB1 Coinbase-premium combined book", "H-CB-CB1", "no", ["H-CB-F1"], [], "compb_fwd loop", ""),
    ("H-CARRYX-1 XS payer (universe W)", "H-CARRYX-1", "no", [], ["H-CARRYX-11F", "H-CARRYX-10L"], "CARRYX forward paper (derived sleeve)",
     "11F scores the post hoc hedge sleeve, not the XS payer"),
    ("H-COTR-5s crowding-aware cap on the V11 sleeve", "H-COTR-5s", "no (walk-forward gate; HO read once)", [], ["H-COTR-1L"],
     "none registered (D-COTR-R (a) asked for a separate registration)", "COTR-1L re-reads the crowding slope, not the cap"),
    ("H-OPTMS-2 re-costed BTC weekly short straddle", "H-OPTMS-2", "no", [], ["H-OPTMS-6"], "deribit_rec recorder (spread only)",
     "OPTMS-6 replicates the cost input, not the strategy P&L"),
    ("H-FIX-4 receiving side at a funding-interval switch", "H-FIX-4", "no", [], ["H-FIX-1L", "H-REP-FIX5-BN-L"],
     "lake funding switches (passive) for FIX-1 only", "FIX-1L reads H-FIX-1's claim"),
]


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8", "replace")


def reg_commit(hid: str) -> tuple[str, str]:
    out = git("log", "origin/main", "--format=%h %ad", "--date=short", f"-S  {hid}:", "--reverse", "--", "research/hypotheses.yaml")
    ln = out.strip().splitlines()
    return tuple(ln[0].split(" ", 1)) if ln else ("", "")


def run() -> dict:
    reads = {r["id"]: r for r in yaml.load(C.origin_text("research/ledger/forward_reads.yaml"), Loader=_L)["reads"]}
    reg = yaml.load(C.origin_text("research/hypotheses.yaml"), Loader=_L)["hypotheses"]
    t3 = {}
    for ln in C.origin_text("research/hypotheses_results.jsonl").splitlines():
        if '"tier3a": true' in ln:
            r = json.loads(ln)
            t3.setdefault(r["id"], []).append((r["segment"], r["verdict"], r["ts"][:10]))
    fb = json.loads((C.ROOT / "data/research/bookx/forward/frozen_book.json").read_text(encoding="utf-8"))
    rows, missing = [], []
    for cand, first, ho, own, rel, waits, note in CANDS:
        c, d = reg_commit(first)
        if first not in reg:
            missing.append(first)

        def info(i: str) -> str:
            r = reads.get(i)
            if r is None:
                if i not in reg:
                    missing.append(i)
                return f"{i} (not in ledger reads)"
            return f"{i} {r.get('read_date') or 'no date'} {r.get('status')} ({r.get('feed')}{'/' + r['loop'] if r.get('loop') else ''}; reg {r['registered']['date']})"

        live_own = [i for i in own if reads.get(i, {}).get("status") in ("running", "running_passive")]
        dates = sorted(str(reads[i]["read_date"]) for i in live_own if reads[i].get("read_date"))
        rows.append({"candidate": cand, "first_id": first, "registered": d, "commit": c, "tier3a_rows": t3.get(first, []),
                     "holdout_in_selection": ho, "own_reads": [info(i) for i in own], "related_reads": [info(i) for i in rel],
                     "first_own_read_date": dates[0] if dates else None, "waits_on": waits,
                     "clean_oos_read": bool(live_own), "note": note})
    df = pd.DataFrame(rows)
    res = {"version": C.VERSION, "n_candidates": len(rows), "lacking": [r["candidate"] for r in rows if not r["clean_oos_read"]],
           "tier3a_true_ids": t3, "frozen_book_families": fb["families"], "frozen_book_config": fb["config"],
           "frozen_book_as_of": fb["as_of"], "ids_missing_from_registry": sorted(set(missing)), "rows": rows}
    C.save("census.json", res)
    C.save_csv("census.csv", df.assign(own_reads=df["own_reads"].map("; ".join), related_reads=df["related_reads"].map("; ".join),
                                       tier3a_rows=df["tier3a_rows"].map(str)))
    C.log("[census]", len(rows), "lacking", len(res["lacking"]), "missing", res["ids_missing_from_registry"])
    return res


if __name__ == "__main__":
    run()
