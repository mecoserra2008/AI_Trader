"""Record the IDEATION-11 exact checks (block IDEATION11-D): one `pooled` row per D-id, verdict `inconclusive` (the D-id
placeholder, as TFRISK-D); the outcome is metrics.result / bug / premise / rate / fix_class.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ideation11.record_d <registration commit>
"""

from __future__ import annotations

import re
import sys

from . import common as C

IDS = ("D-AS1-BE", "D-AS1-FREQ", "D-FUND-BASE", "D-V1C-FWDFUND", "D-TF-4HBUILD", "D-TF-IDXWKND", "D-TF-FEE", "D-LIVE-FILLDUP",
       "D-XS-BASISPRINT", "D-XV-TICK", "D-JAN-FEEDS")
BULKY = ("cells", "keys_top", "actions_in_window", "rows", "table", "per_symbol", "pairs", "tsla_fills", "code_facts", "readers", "replay")

# Readings and fix classes written here after reading the outputs (see research/reports/ideation11_dchecks_2026-12-29.md);
# the registered result fields are kept.
OVERRIDE = {
    "D-LIVE-FILLDUP": {
        "fix_class": "needs-new-version",
        "reading": "108,143 / 108,172 fill lines repeat one of 29 exec_ids with identical fields. Two writers: (1) the mainnet "
                   "watchdog restart loop, 2026-12-13 12:12 .. 12-19 09:24 UTC: SOL 12101211208bcf's time stop (12-13 12:11) fell due "
                   "after the venue had already closed SOL and DOGE (CreateByClosing, 12-11 09:49); each watchdog start called close(), "
                   "whose reconcile() journaled the gone positions' exit fills and a 'closed' position_update, then bailed with 'no "
                   "active bot trade' BEFORE st.save(), so the state kept both trades open; the then-running bin/atx-live.exe copy "
                   "also died on 'unknown journal event type time_stop' and the desk_start.sh loop restarted it (35,747 starts, about "
                   "every 11.5 s; 'restart in 30s' printed but the cycle was ~11 s); (2) read-only `atx live status` calls (30-min desk "
                   "cycle; no save without the two-key guard) re-journaled closed trades until a write-mode run saved the state (LINK / "
                   "AVAX 40 lines, BTC 8, TSLA 5, and DOGE / SOL 12-11 10:08 .. 12-13 12:12). No order and no manual_action line acts on "
                   "any affected symbol inside its duplicate window; close() never reached its cancel / reduce-only steps, so no live "
                   "position or order was affected. The state file now records all 7 trades closed (12-19 09:24 the loop ended). Side "
                   "effect: keep-awake stayed ON for six days (a phantom pending time stop). Readers: live_scorecard (unique_fills), "
                   "dchk5.costs, dchk6.exe and micro_ws10_fit de-duplicate by exec_id; mm_replay_study reads an MM journal file, not "
                   "this one; no known reader over-counts. Still latent in origin's source: close() saves nothing when reconcile() "
                   "closes the trade it was asked to close, so a venue-closed trade with a pending time stop repeats every watchdog "
                   "interval (60 s with the current binary, which journals time_stop as a position_update)."},
    "D-V1C-FWDFUND": {
        "reading": "The ideation's premise is wrong: the forward v1c' WS16 legs come from compare_build.spec_symbol (bookx.forward.a_ws16 "
                   "and forward_prime.ledger_series), the same re-walk as the backtest streams; stress.annotate adds the funding column "
                   "and stress.r_net subtracts it by default. Replay of the latest closed spec A leg of BTC, ETH and SOL in the bookx_fwd "
                   "cache: booked r_exit equals the with-funding value to 0 (no-funding would differ by +0.13 / +0.05 / +0.09 R). Both "
                   "price settlements at the entry (stress.funding_paid), not at the mark as AUD-ER-FUND does."},
    "D-XS-BASISPRINT": {
        "reading": "Literal result mismatch (71 % of 6,304 pairs within 1 bp, median |d| 0.40 bp; the rule needed 90 % and 0.25 bp). Same "
                   "formula on both sides (xs.basis_bp = 1e4 ln(mark / index) from Bybit tickers, rounded to 0.1; the tape's by.basis_bp "
                   "the same at another second of the minute); the gap is sampling time and rounding: XRP / DOGE (coarse ticks) median "
                   "0.04 bp, BTC / ETH 0.26, SOL / HYPE / SUI 0.5, ZEC 0.72; p95 1.6-3.5 bp. TRT-BASISSD / TRT-BASISCTR measure the market "
                   "basis plus about 0.5 bp of sampling noise, not a printer artefact; premise label by the rule 'wrong'."},
    "D-FUND-BASE": {
        "reading": "HO longs: baseline-rate settlements are 2,418 / 6,570 (37 %) but carry 91 % of the mean F_R (0.0347 of 0.0381 R): the "
                   "other settlements nearly cancel. An all-baseline path would cost 0.108 R, so the realised drag is not the constant "
                   "interest leg; a constant per-side term would overstate it about 3x. Premise label 'moved' by the registered rule "
                   "(settlement share < 50 %). Reproduction: HO mean F_R 0.018526 (published 0.0185)."},
    "D-TF-IDXWKND": {
        "reading": "Neither index nor mark is frozen off-hours: stock / ETF weekend 1h ranges median 9.6 bp (index), 22.8 bp (mark), 23.0 bp "
                   "(last); zero-range mark bars 2.7 % on weekends; on weekend / holiday hours the mark's range is 0.94x the last's. A "
                   "MarkPrice stop can trigger on a weekend."},
    "D-TF-4HBUILD": {
        "reading": "0 / 17,020 compared 4h bars differ (OHLC at 1e-9) over 36 TradFi perps; 10,931 complete 1h quartets have no lake 4h bar "
                   "(TradFi 4h bars start 11-04 / 11-05 while 1h goes back to 03-09 for 14 symbols): an exact backfill from 1h is possible."},
    "D-XV-TICK": {
        "reading": "7 / 11 coins have a Bybit tick above 1 bp of price at Nov-Dec prices (DOGE 2.05, KAVA 3.81, RARE 1.05, SOL 1.67, SOPH 11.7, "
                   "SUI 1.72, XRP 1.27 bp), but the spike rule's 5 bp floor makes sub-2-tick spikes possible only on KAVA (0-49 %) and SOPH "
                   "(14-92 %). The frozen arm list for TRT-RV4HL-L is the 7 tick-bound coins; KAVA and SOPH are the ones where tick "
                   "mechanics can carry closure."},
    "D-JAN-FEEDS": {
        "reading": "All JANREP feeds are being written (xs.json archive, xvenue journal, TradFi 1h bars, funding; flow_1m rolls up daily). Free "
                   "disk 30.5 GB; at the measured 0.68 GB / day the 20 GB floor arrives about 2027-01-14, before every read's data end: "
                   "data gap 1 (disk) must be decided before mid-January or all four later reads (and the IP-1 reads) can lose data."},
}


def record(registered: str) -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        r = C.load(f"{hid}.json")
        r.update(OVERRIDE.get(hid, {}))
        for k in BULKY:
            r.pop(k, None)                               # kept in data/research/ideation11/<id>.json
        if isinstance(r.get("posts"), dict):
            r["posts"].pop("rows", None)
        if r.get("status_callers_origin"):                # no local paths in the public record
            r["status_callers_origin"] = [re.sub(r"cd \"?[A-Za-z]:/[^\"]*\"? && ", "cd <repo> && ", x) for x in r["status_callers_origin"]]
        m = {"registered": registered, "descriptive": True, "family": "DESKAUD", **r}
        rows.append(C.record(hid, "pooled", "inconclusive", m,
                             note=f"IDEATION11 {hid}: {r.get('result')} ({r.get('rate_text')}); premise {r.get('premise')}"))
    return rows


if __name__ == "__main__":
    for row in record(sys.argv[1]):
        print(row["id"], row["metrics"]["result"])
