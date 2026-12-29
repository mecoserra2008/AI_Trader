"""UNTESTED-1 Part A: list every registered id with no result row and classify it (descriptive; no target statistics).

Inputs are read at git HEAD (research/hypotheses.yaml, research/hypotheses_results.jsonl) plus the forward-read ledger
(research/ledger/forward_reads.yaml). Ids are matched exactly on the results file's `id` field. Classes:
  testable          testable now on data already on disk
  forward           a forward read: read date or sample count in the future (ledger read date where known)
  owned             owned by a running programme (XSPIT, LIQPIT) or a phase-gated sub-project (vecopen)
  data_blocked      needs data not on disk (named, with a rough size); downloads are the user's decision
  superseded        a later id or report already answered the same claim (cited)
  not_operational   too vague to test without inventing a spec (or not a test)

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.triage [--write]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "untested1"

OWNED = {
    "H-PAN3": "XSPIT (operationalised in block XSPIT, 392e71f)",
    "H-LIQ-1": "XSPIT Stage A", "H-LIQ-1a": "XSPIT Stage A", "D-LIQ-1c": "XSPIT Stage A", "D-LIQ-1r": "XSPIT Stage A",
    "H-XSP-0": "XSPIT Stage B", "H-XSP-1": "XSPIT Stage B", "H-XSP-2": "XSPIT Stage B", "H-XSP-3": "XSPIT Stage B",
    "H-XSP-4": "XSPIT Stage B", "H-XSP-5": "XSPIT Stage B", "D-XSP-DS": "XSPIT Stage B", "D-XSP-SV": "XSPIT Stage B",
    "H-XSP-7": "XSPIT monetisation", "H-XSP-B": "XSPIT gated book step",
    "H-MS5b": "LIQPIT (folded in, PIPELINE 2026-12-29)", "H-AS2": "LIQPIT (if cheap)", "H-F2": "LIQPIT (if cheap)",
    "H-VO1": "vecopen sub-project: its G2 gate after phase 4 (vecopen/CLAUDE.md; holdout locked until phase 9); not running",
    "H-VO2": "vecopen sub-project: its G2 gate (as H-VO1); not running",
    "H-GEOM-4": "conditional on the vecopen G2 records H-VO1/H-VO2 (registered text: runs only after they exist)",
}

# Manual classes for ids the ledger does not list as forward reads (each checked against the registry text and disk).
MANUAL: dict[str, tuple[str, str]] = {
    "H-S3": ("testable", "forward-from 2026-11-08 event study; 1h lake bars to 2026-12-29 on disk; count rule (>= 30 events per side); no runner collects it (knowledge_book flags it)"),
    "H-F1": ("testable", "flow_1m (lake, 2026-11-07..12-27, 238 perps) has ofi, mid, depth; post-cutoff only -> internal date split"),
    "H-F3": ("testable", "flow_1m has Bybit spot (20 Tier-A symbols) and linear taker flow, 2026-11-07..12-27"),
    "H-F4": ("testable", "flow_1m depth_25 / ofi / mid by TradFi-weekend flag"),
    "H-F5": ("testable", "paper-execution simulation on flow_3s (>= 30 days collected); heavy; EXEC-V1C measured touch fills but not OBI/OFI-timed delays"),
    "H-X2c": ("forward", "needs >= 90 days from test_from 2026-11-08: earliest read 2027-02-06"),
    "H-VC6": ("testable", "forward-from 2026-11-08 event study on 1h lake bars (vector_study); >= 30 events; not collected by any runner"),
    "H-VC7": ("testable", "forward-from 2026-11-08 event study on 1h lake bars (vector_study); not collected by any runner"),
    "H-AS1": ("testable", "flow_3s 3 s markouts on Tier-A perps (>= 14 days collected; 22 GB table, read per day, Tier-A only)"),
    "H-C1b": ("forward", "needs >= 26 weeks from 2026-11-08: earliest read 2027-05-09 (carry vs cash is exhausted in substance, META2 E2)"),
    "H-MM1": ("data_blocked", "needs >= 4 TradFi weekends / >= 200 mainnet fills at the frozen 2026-11-08 02:30 config; only the 11-08 weekend ran it, later runs used other configs; VIP0 MM is LOW-YIELD (META2 E4)"),
    "H-AN1": ("testable", "scripts/regime_context.py daily state vectors (lake + alt_series); weekly walk-forward from 2022-06; BTC 1h bars for RV"),
    "H-AN2": ("testable", "same machinery as H-AN1 (both feature sets)"),
    "H-PM1": ("data_blocked", "needs >= 60 daily Polymarket snapshots; data/polymarket holds 2 (2026-11-08); a CLOB price-history download would be ~10-50 MB"),
    "H-PM2": ("data_blocked", "needs resolved Polymarket price-level markets' CLOB price histories (download, ~10-50 MB) plus OVX history"),
    "H-PAN6": ("testable", "hourly lake bars of the 23 long-history symbols (2020-2026); sector map in config"),
    "H-MM3": ("data_blocked", "needs >= 10 paired live MM runs on matched symbol halves; never run; MM LOW-YIELD (META2 E4)"),
    "H-NS7": ("testable", "replay on real 3 s paths (sim.replay, H-SIM1 fill model) after 2026-11-11; heavy; MM LOW-YIELD"),
    "H-LIVE1": ("forward", "count-based: >= 300 forward forecasts per horizon; data/journal/live_claude holds 275 lines over both horizons; logging stalled"),
    "H-LIVE2": ("forward", "count-based: >= 100 deviation forecasts from the same log (H-LIVE1); not reached"),
    "H-STOP1": ("forward", "count-based Bayesian update after >= 40 closed winning paper trades (desk sessions); not a historical test"),
    "H-ARB1": ("superseded", "re-specified and tested as H-XT-3 / H-XT-8 (executable and basis-adjusted crossings vs round trip; recorded, research/reports/xt_2026-11-28.md)"),
    "H-ARB2": ("superseded", "re-specified as H-XT-10 (latency-delayed convergence trade), itself data-blocked; the crossing premise failed in H-XT-3/8"),
    "H-LT2": ("forward", "count-based: >= 50 live entries; live entries are capped (delegate 3 / 72 h), far below 50"),
    "H-CONF1": ("forward", "count-based: >= 300 logged confluence cycles; 1 logged (data/journal/confluence); feed not running"),
    "H-XT-9": ("data_blocked", "needs >= 5 pair-sessions of joint Bybit depth + sampled CFD quotes; the XT recorder sample is a data failure (FEEDFIX 2026-12-27)"),
    "H-XT-10": ("data_blocked", "depends on the H-XT-9 episodes (as H-XT-9)"),
    "H-XT-11": ("data_blocked", "needs >= 100 events over >= 3 sessions of synchronous CFD quotes + Bybit flow; XT recorder sample is a data failure"),
    "H-XT-12": ("data_blocked", "as H-XT-11 (Bybit top-5 book + CFD quotes)"),
    "H-XT-13": ("data_blocked", "as H-XT-11"),
    "H-XT-14": ("data_blocked", "needs >= 50 crossing episodes over >= 3 pair-sessions (XT recorder)"),
    "H-XT-15": ("data_blocked", "needs CFD swap rates (cTrader symbol terms); the registration itself says 'not testable (no swap data)' after 2026-12-13"),
    "H-XT-16": ("data_blocked", "needs FIX true ticks with CFD depth (cTrader FIX QUOTE session recordings); none on disk"),
    "H-XT-17": ("data_blocked", "needs FIX true ticks at 100 ms (cTrader FIX QUOTE session recordings); none on disk"),
    "H-NNX-11": ("forward", "registration: evaluate 2027-02-01 (forward from 2026-12-05); missing from the ledger"),
    "H-GX-1": ("forward", "gx recorder forward data; read once at n >= 40 option days or 2027-02-15, whichever is later (gx_design_2026-12-05); missing from the ledger"),
    "H-GX-2": ("forward", "as H-GX-1 (read 2027-02-15 at the earliest)"),
    "H-GX-3": ("forward", "as H-GX-1"),
    "H-GX-4": ("forward", "as H-GX-1"),
    "H-GX-5": ("forward", "as H-GX-1"),
    "H-GX-6": ("forward", "as H-GX-1"),
    "H-GX-9": ("forward", "as H-GX-1 (atx mm-replay on public archives from 2026-12-06; read with the block)"),
    "H-GX-11": ("forward", "n >= 12 Saturdays or 2027-02-15, whichever is later"),
    "H-FPT-7": ("testable", "FPT S3 network stage (CPU torch; purged CV x 3 seeds); heavy; LORD++ stream order in fpt_s3 (gen-2 ids 16..22 were tested first)"),
    "H-FPT-8": ("testable", "frequency test on FPT hourly labels after v0 cell R9 (no fitting); medium"),
    "H-FPT-9": ("testable", "FPT S4 DeepSets level model; heavy"),
    "H-FPT-10": ("testable", "FPT S4 linear: logistic with GLM-H offset; medium"),
    "H-FPT-11": ("testable", "FPT S5 mixture of experts; heavy"),
    "H-FPT-12": ("testable", "FPT S6 distillation; heavy"),
    "H-FPT-13": ("testable", "FPT S7 sparse autoencoder; heavy"),
    "H-FPT-14": ("testable", "FPT S8 JEPA auxiliary; heavy"),
    "H-FPT-15": ("testable", "FPT S9 paper brackets on the best stage-A model; heavy, needs S3-S8 first"),
    "H-FOMC-1": ("forward", "evaluated once >= 8 pressers are logged; first look after 2027-03 (registration); missing from the ledger"),
    "H-FOMC-2": ("forward", "as H-FOMC-1"),
    "H-FOMC-3": ("forward", "as H-FOMC-1"),
    "H-ED-1": ("testable", "COMPUTED BUT NEVER RECORDED: research/reports/ecmdtw_2026-12-09.md (inconclusive) and data/research/ecmdtw/summary.json; reproduce and record"),
    "H-ED-2": ("testable", "COMPUTED BUT NEVER RECORDED: ecmdtw report (contradicts, no lag); reproduce and record"),
    "H-ED-3": ("testable", "COMPUTED BUT NEVER RECORDED: ecmdtw report (contradicts); reproduce and record"),
    "H-ED-4": ("testable", "COMPUTED BUT NEVER RECORDED: ecmdtw report (inconclusive, 8/11); reproduce and record"),
    "H-MODX-S2": ("superseded", "umbrella for stage 2; the stage-2 pending block registered and recorded the cells as H-MODX-21..31"),
    "H-MODX-S3": ("superseded", "umbrella for stage 3; recorded as H-MODX-71..74 and 81..87"),
    "H-MODX-S4": ("superseded", "umbrella for stage 4; recorded as H-MODX-41..56 (forward reads H-MODX-57..59)"),
    "H-OPTW2-E1": ("superseded", "conditional on qualifying OPTW2 greek books; none qualified (OPTW2 report 2026-12-25), so the condition is void"),
    "D-LEDGER-R": ("not_operational", "a process rule (test: n/a), not a hypothesis"),
    "H-FOMCW-H1": ("data_blocked", "needs the 2005-2016 FOMC schedule (~KB download; user approval pending, FOMCW-FWD)"),
}

PASSIVE_NOTE = "count-based, no feed (ledger status not_started): a one-off forward read on lake data is possible once its count is met"

# META2 cells (research/reports/meta2_2026-12-27.md section 3): prior = min(prior / 3, cell rate).
CELL = {
    "vol_measure": 0.199, "rv_standalone": 0.156, "rv_measure": 0.151, "cost_standalone": 0.108, "cost_measure": 0.087,
    "direction_standalone": 0.049, "direction_measure": 0.047, "cost_overlay": 0.038, "vol_trade": 0.038,
}
TESTABLE_CELL = {
    "H-S3": ("direction_standalone", 1.0), "H-F1": ("direction_measure", 1.0), "H-F3": ("direction_measure", 1.0),
    "H-F4": ("cost_measure", 1.0), "H-F5": ("cost_standalone", 0.25), "H-VC6": ("direction_standalone", 1.0),
    "H-VC7": ("direction_standalone", 1.0), "H-AS1": ("cost_measure", 0.5), "H-AN1": ("vol_measure", 0.5),
    "H-AN2": ("direction_measure", 0.5), "H-PAN6": ("direction_measure", 1.0), "H-NS7": ("cost_overlay", 0.25),
    "H-FPT-7": ("direction_measure", 0.1), "H-FPT-8": ("direction_measure", 0.5), "H-FPT-9": ("direction_measure", 0.1),
    "H-FPT-10": ("direction_measure", 0.5), "H-FPT-11": ("direction_measure", 0.1), "H-FPT-12": ("direction_measure", 0.1),
    "H-FPT-13": ("direction_measure", 0.1), "H-FPT-14": ("direction_measure", 0.1), "H-FPT-15": ("direction_standalone", 0.05),
    "H-ED-1": ("rv_standalone", 1.0), "H-ED-2": ("rv_standalone", 1.0), "H-ED-3": ("rv_standalone", 1.0), "H-ED-4": ("rv_measure", 1.0),
}

ORDER = ["testable", "forward", "owned", "data_blocked", "superseded", "not_operational", "UNCLASSIFIED"]


def _git(path: str) -> str:
    return subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True).stdout


def untested() -> list[dict]:
    reg = yaml.safe_load(_git("research/hypotheses.yaml"))["hypotheses"]
    done = {json.loads(x)["id"] for x in _git("research/hypotheses_results.jsonl").splitlines() if x.strip()}
    ledger = {r["id"]: r for r in yaml.safe_load((ROOT / "research/ledger/forward_reads.yaml").read_text(encoding="utf-8"))["reads"]}
    rows = []
    for hid, v in reg.items():
        if hid in done:
            continue
        v = v if isinstance(v, dict) else {}
        row = {"id": hid, "family": v.get("family"), "prior": v.get("prior"), "title": v.get("title")}
        if hid in OWNED:
            row.update(cls="owned", reason=OWNED[hid])
        elif hid in MANUAL:
            row.update(cls=MANUAL[hid][0], reason=MANUAL[hid][1])
        elif hid in ledger:
            L = ledger[hid]
            why = f"ledger read {L.get('read_date') or 'at count'} ({L.get('read_basis')}); status {L.get('status')}; feed {L.get('feed')}"
            if L.get("status") == "not_started" and L.get("feed") in (None, "none"):
                why += "; " + PASSIVE_NOTE
            row.update(cls="forward", reason=why)
        else:
            row.update(cls="UNCLASSIFIED", reason="")
        if row["cls"] == "testable":
            cell, feas = TESTABLE_CELL[hid]
            p = min(float(v.get("prior") or 0) / 3, CELL[cell])
            row.update(cell=cell, meta2_prior=round(p, 3), feasibility=feas, score=round(p * feas, 4))
        rows.append(row)
    return rows


def markdown(rows: list[dict], date: str) -> str:
    c = Counter(r["cls"] for r in rows)
    out = [f"# UNTESTED-1 triage ({date})", "",
           "Registered ids in research/hypotheses.yaml (at git HEAD) with no row in research/hypotheses_results.jsonl, matched "
           "exactly on `id`. Descriptive only: no statistic on any target was computed for this table. Script: "
           "`src/ai_trader/research/untested1/triage.py`; machine copy `data/research/untested1/triage.json`.", "",
           f"**{len(rows)} untested ids.** " + ", ".join(f"{k}: {c.get(k, 0)}" for k in ORDER if c.get(k)), "",
           "Classes: *testable* = testable now on data on disk; *forward* = a forward read whose date or count lies ahead "
           "(ledger date where known); *owned* = a running programme (XSPIT, LIQPIT) or a phase-gated sub-project; "
           "*data_blocked* = needs data not on disk (downloads are the user's call); *superseded* = answered by a later id or "
           "report; *not_operational* = not testable without inventing a spec.", "",
           "Testable ids are ranked by the META2 rule, prior = min(registered prior / 3, target x stage cell rate), times a "
           "feasibility weight (1 cheap, 0.5 medium, 0.25 heavy, 0.1 neural-network stage).", "",
           "Findings while triaging:", "",
           "- **H-ED-1..4 were computed on 2026-12-09 (research/reports/ecmdtw_2026-12-09.md) but never recorded.** They are "
           "the cheapest items: reproduce the published numbers from data/research/ecmdtw/summary.json and record them.",
           "- **Forward reads missing from the ledger:** H-NNX-11 (2027-02-01), H-GX-1..6, 9, 11 (2027-02-15 at the earliest), "
           "H-FOMC-1..3 (>= 8 pressers), H-LIVE1/2, H-CONF1, H-STOP1, H-LT2 (count-based). Listed here as forward; the ledger "
           "itself is not changed by this triage.",
           "- **Forward-from-2026-11-08 ids no runner collects:** H-S3, H-VC6, H-VC7 (testable now on lake bars), H-X2c "
           "(needs 90 days, 2027-02-06), H-C1b (26 weeks, 2027-05-09).",
           "- **Ledger forward reads with no feed (status not_started, count-based):** H-OPT4, H-RV4, H-PAN4, H-PAN5, H-SEC4, "
           "H-MINE2a, H-MINE2b, H-VBOS5, H-FLD4, H-BR1, H-SENT1, H-XV1, H-XV2, H-ICE1, H-MAC9, H-PART9, H-OFX-9, H-GX-10. "
           "Several only need lake data that has accrued since registration; each can be read once when its count is met.", ""]
    tst = sorted([r for r in rows if r["cls"] == "testable"], key=lambda r: -r["score"])
    out += ["## Testable now, ranked", "", "| rank | id | family | prior | META2 cell | META2 prior | feasibility | score | reason |",
            "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(tst, 1):
        out.append(f"| {i} | {r['id']} | {r['family']} | {r['prior']} | {r['cell']} | {r['meta2_prior']} | {r['feasibility']} | {r['score']} | {r['reason']} |")
    out += ["", "## All untested ids", "", "| id | family | prior | class | reason |", "|---|---|---|---|---|"]
    for k in ORDER:
        for r in rows:
            if r["cls"] == k:
                out.append(f"| {r['id']} | {r['family']} | {r['prior']} | {k} | {r['reason'].replace('|', '/')} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--date", default="2026-12-29")
    a = ap.parse_args()
    rows = untested()
    print(len(rows), Counter(r["cls"] for r in rows))
    print([r["id"] for r in rows if r["cls"] == "UNCLASSIFIED"])
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "triage.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
        (ROOT / "research" / "reports" / f"untested_triage_{a.date}.md").write_text(markdown(rows, a.date), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
