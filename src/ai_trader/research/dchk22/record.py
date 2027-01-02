"""DCHK22 record step (bookkeeping): one pooled descriptive row per exact check through ai_trader.research.hypotheses.record
(origin's registry patched in memory; each written line captured), from data/research/dchk22/*.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk22.record [notional holgate ethopt nullcal later]
"""

from __future__ import annotations

import statistics
import sys

from . import common as C

DATA = C.REPORT

# Hand-read summary of D-NULLCAL-CENSUS (labelled; every row cites the extracted unit's source; the machine table is the
# recorded result). rate = the largest false rate the source quotes for the naive rule on real-noise / placebo worlds.
HAND_TABLE = [
    {"family": "bootstrap (day / entry-day / month-block / percentile lb90-ub90 / CBB)", "programmes": {
        "TSTOP": "entry-day bootstrap, false pass up to 26 % -> design-null thresholds",
        "RELFUT": "month-block bootstrap, false contradiction 10-32 % -> FOMCX's calibrated design-null rule",
        "D2SCOPE": "percentile bootstrap 28 % false contradiction at the boundary (era clause 45 %) -> calibrated lines",
        "TFFBTC": "bare circular-block bootstrap, false pass 8-16 % -> studentized lines",
        "CRYUP": "day bootstrap, false pass 6.5-11.9 % (null centred above 0) -> parent's calibrated rule",
        "EDGE19": "day-block percentile bootstrap, false pass 5.8-8.8 % per era -> 30-day block label-swap",
        "XCOUP": "ub90 < 0 clause, false contradiction 2.6-8.2 % (null centred below 0) -> measured against the null median",
        "USHOL": "bare lb90 contradiction 5.5 % (3-holiday HO literal 23 % pass / 18 % contra) -> design-null q95",
        "AIREC": "percentile bootstrap size 0.065 at 0.5 mentions / session -> minimum 120 mentions"}, "range_pct": [5.5, 32.0]},
    {"family": "label-swap / permutation / replay-spread", "programmes": {
        "OIEXH": "within-trade 30-day-block permutation, false pass 23-30 %, contradiction 10-32 % -> calibrated t lines with raw placebo worlds as a family",
        "EDGE20": "block label-swap (EDGE19's), false pass 10.6-20.2 %, contradiction 10.6-19.0 % (studentized bootstrap still 12 % in E3) -> real-noise calibrated lines",
        "BYBOOK": "non-inferiority line from the replay spread, false pass 10.9-12.6 % -> studentized t lines, widest over permutation and replay worlds",
        "TSTOPBY": "ideation-era block label-swap, false pass 8.0 % IS / 6.7 % HO -> single-proxy lines fixed"}, "range_pct": [6.7, 32.0]},
    {"family": "bare HAC / Newey-West t", "programmes": {
        "TFFNQ": "HAC t > 1.645 on overlapping 13-week changes, false pass 7.8-10.8 % pooled, up to 25.5 % per period (28.5 % contradiction) -> most conservative over four surrogate families",
        "TFFBTC": "HAC t for the crowding claim, false pass 12-27 % -> studentized lines"}, "range_pct": [7.8, 28.5]},
    {"family": "bare DM", "programmes": {
        "MACROPC": "nested-model DM t centred near -1: pass < 1 %, false contradiction 21-32 % -> null 5 % quantiles (0.552 / -2.137)"}, "range_pct": [21.0, 32.0]},
    {"family": "single-family design / shift / placebo null", "programmes": {
        "HOLMM": "design-null pass line alone, false pass 12.6 % of cluster-shift placebo worlds -> more conservative of both families",
        "HOLOPT": "design-null lines too narrow on real-design placebo worlds (13.3 %) -> widened",
        "BTCNQ2": "shift-only lines, size up to 10 % (t > 1.645 up to 12 %) -> most conservative over four families",
        "TFFNQ": "one family's q95 applied to another family's worlds, false pass up to 7.5 % -> most conservative over four families"}, "range_pct": [7.5, 13.3]},
    {"family": "naive z / binomial (independence assumed)", "programmes": {
        "TSTOPBY": "two-proportion z, false pass 23.5 %, contradiction 31 % on shift worlds -> calibrated lines",
        "TSTOPX": "binomial / two-proportion z, false pass up to 12.5 % -> circular-shift rank worlds"}, "range_pct": [12.5, 31.0]},
    {"family": "day-cluster t", "programmes": {
        "BTCEQ": "bare day-cluster rule 7-8 % (intervals cover 84-88 %); an absolute-line fix killed power (0.21) -> studentized lines"}, "range_pct": [7.0, 8.0]},
]
# ideation power vs premise power (hand-read pairs where both numbers are quoted in one unit; ratio = premise / ideation)
POWER_PAIRS = [("DISCX", 0.70, 0.07), ("DISCX", 0.45, 0.05), ("CAPTRUE", 0.45, 0.00), ("COSTOPX", 0.35, 0.04), ("CLUSTR", 0.65, 0.45), ("CLUSTR", 0.45, 0.29),
               ("COSTLATE", 0.90, 0.74), ("DESKXR", 0.40, 0.22), ("USHOL", 0.50, 0.195), ("FCROWD", 0.30, 0.00), ("D2GATE", 0.60, 0.21), ("JANREP", 0.50, 0.30),
               ("ETHOPT-CPI", 0.45, 0.62), ("ETHOPT-NFP", 0.30, 0.50), ("ETHOPT-FOMC", 0.45, 0.57), ("WKIEV", 0.45, 0.85), ("D2SCOPE", 0.35, 0.56),
               ("AIREC", 0.80, 1.00), ("V1CCOST", 0.60, 0.99), ("HOLMM", 0.75, 0.75), ("OIEXH", 0.50, 0.50)]


def notional(reg: dict) -> dict:
    d = C.load("d_speca_notional.json")

    def sh(x, k):
        a = x["by_era"]["all"]
        return a[k] / a["n"]
    m = {"risk_per_trade_pct": d["risk_per_trade_pct"]}
    for w in ("bn", "by"):
        x = d[w]
        m[w] = {k: x[k] for k in ("trades", "used", "excluded_no_qv", "qv_how", "capacity_line", "capacity_line_HO", "stop_frac_q", "by_seg", "arm_med24")}
        m[w]["by_era"] = x["by_era"]
        m[w]["info"] = {k: v for k, v in x["info"].items() if k != "symbols"}
    b, y = d["bn"], d["by"]
    ab, ay = b["by_era"]["all"], y["by_era"]["all"]
    note = (f"bn (STOPBN / TSTOP walk, {len(b['info']['symbols'])} universe-L perps; TRX, ATOM, ETC absent): {b['used']} entries 2021-26, entry-hour quote volume median "
            f"{ab['qv_q']['0.5'] / 1e6:.1f}M USD (10 % quantile {ab['qv_q']['0.1'] / 1e6:.1f}M; HO median {b['by_seg']['HO']['qv_q']['0.5'] / 1e6:.1f}M). Fixed notional: 10k "
            f"exceeds 0.5 % of the hour on {sh(b, 'fixed_10000_gt_0.005'):.1%} of entries (2 %: {ab['fixed_10000_gt_0.02']}), 100k on {sh(b, 'fixed_100000_gt_0.005'):.0%} "
            f"(2 %: {sh(b, 'fixed_100000_gt_0.02'):.0%}), 1M on {sh(b, 'fixed_1000000_gt_0.005'):.0%} (2 %: {sh(b, 'fixed_1000000_gt_0.02'):.0%}). Capacity line (notional at which "
            f"10 % / 50 % of entries exceed 0.5 % of the hour): {b['capacity_line']['10pct_exceed_0.005'] / 1e3:.0f}k / {b['capacity_line']['50pct_exceed_0.005'] / 1e3:.0f}k "
            f"(HO {b['capacity_line_HO']['10pct_exceed_0.005'] / 1e3:.0f}k / {b['capacity_line_HO']['50pct_exceed_0.005'] / 1e3:.0f}k); at 2 %: "
            f"{b['capacity_line']['10pct_exceed_0.02'] / 1e3:.0f}k / {b['capacity_line']['50pct_exceed_0.02'] / 1e3:.0f}k. Risk-sized (0.5 % per trade, median stop "
            f"{b['stop_frac_q']['0.5']:.1%}): equity 100k -> median notional {ab['risk_100000_notional_median'] / 1e3:.1f}k, {ab['risk_100000_gt_0.005']} entries > 0.5 %; equity 1M -> "
            f"{ab['risk_1000000_gt_0.005'] / ab['n']:.0%} > 0.5 %, {ab['risk_1000000_gt_0.02'] / ab['n']:.0%} > 2 %. by (BYSTREAM's frozen stream, sha256[:16] "
            f"{y['info']['stream_sha256']}): {y['used']} entries 2025-26 on Bybit-only coins, entry-hour volume median {ay['qv_q']['0.5'] / 1e3:.0f}k USD (10 % quantile "
            f"{ay['qv_q']['0.1'] / 1e3:.1f}k; 2026 median {y['by_era']['2026']['qv_q']['0.5'] / 1e3:.0f}k): 10k exceeds 0.5 % on {sh(y, 'fixed_10000_gt_0.005'):.0%} and 2 % on "
            f"{sh(y, 'fixed_10000_gt_0.02'):.0%} of entries; capacity line {y['capacity_line']['10pct_exceed_0.005']:.0f} / {y['capacity_line']['50pct_exceed_0.005']:.0f} USD at 0.5 %, "
            f"{y['capacity_line']['10pct_exceed_0.02']:.0f} / {y['capacity_line']['50pct_exceed_0.02']:.0f} USD at 2 %; risk-sized at equity 10k already {ay['risk_10000_gt_0.005'] / ay['n']:.0%} "
            "> 0.5 %. Entry hour = the 1h bar opening at entry_ms (exact for every entry). Hypothetical notionals; no R or P&L read out. Descriptive.")
    return C.record("D-SPECA-NOTIONAL", m, note=note, data=f"data/research/dchk22/d_speca_notional.json; {DATA}", registry=reg)


def holgate(reg: dict) -> dict:
    d = C.load("d_holgate.json")
    p, bk = d["pooled"], d["book"]
    m = {k: d[k] for k in ("symbols", "missing_by1h", "n_symbols", "window", "day_counts", "pooled", "book", "holidays", "config_has_day_gate", "config_intraday_rules")}

    def s(g, ty):
        x = p[g][ty]
        return f"{x['share']:.1%} ({x['admitted']} / {x['judged']})"
    note = ("config/mm_weekend_auto.yaml (working copy = HOLMM's frozen copy, sha256[:16] " + d["symbols"]["sha_working_raw"] + ") has no day-level calm gate, only "
            "intraday pauses; the two registered proxies on the 30 MM symbols' by1h bars (all present), UTC days 2025-01-01 .. 2026-12-27 "
            f"({d['day_counts']['holiday']} NYSE holidays, {d['day_counts']['saturday']} Saturdays, {d['day_counts']['sunday']} Sundays, {d['day_counts']['weekday']} weekdays). "
            f"G1 (trailing 168 h RV <= its 90-day median) admits symbol-days: holidays {s('g1', 'holiday')}, Saturdays {s('g1', 'saturday')}, Sundays {s('g1', 'sunday')}, "
            f"weekdays {s('g1', 'weekday')}; G1-fri (Friday decision) weekend {s('g1fri', 'saturday')}. G2 (no 3-sigma 1h shock in the day): holidays {s('g2', 'holiday')}, "
            f"Saturdays {s('g2', 'saturday')}, Sundays {s('g2', 'sunday')}, weekdays {s('g2', 'weekday')}. Both: holidays {s('g1_and_g2', 'holiday')}, Saturdays "
            f"{s('g1_and_g2', 'saturday')}, Sundays {s('g1_and_g2', 'sunday')}, weekdays {s('g1_and_g2', 'weekday')}. Book level (>= 50 % of judged symbols admitted by G1): "
            f"holidays {bk['g1']['holiday']['ge50']} of {bk['g1']['holiday']['judged_days']} judged ({bk['g1']['holiday']['days']} days; early-2025 holidays lack 90 prior days), "
            f"Saturdays {bk['g1']['saturday']['ge50']} of {bk['g1']['saturday']['judged_days']}, Sundays {bk['g1']['sunday']['ge50']} of {bk['g1']['sunday']['judged_days']}, "
            f"weekdays {bk['g1']['weekday']['ge50']} of {bk['g1']['weekday']['judged_days']}; >= 75 %: {bk['g1']['holiday']['ge75']} / {bk['g1']['saturday']['ge75']} / "
            f"{bk['g1']['sunday']['ge75']} / {bk['g1']['weekday']['ge75']}. A trailing-vol gate admits about half of all days of every type (by construction near its "
            "median); holidays about 0.6-0.7. Counts only, no P&L. Descriptive.")
    return C.record("D-HOLGATE", m, note=note, data=f"data/research/dchk22/d_holgate.json; {DATA}", registry=reg)


def ethopt(reg: dict) -> dict:
    d = C.load("d_ethopt_months.json")
    r = d["retention"]
    sch = {x["month"]: x for x in d["schedule"]}
    m = {k: d[k] for k in ("today", "files", "n_files", "manifest_months", "retention", "next_drop_month", "past_months_not_complete", "complete_months")}
    m["schedule"] = d["schedule"]
    m["eth_reads"] = [{k: x[k] for k in ("id", "program", "status", "start", "read_date", "feed", "need", "match")} for x in d["eth_reads"]]
    m["partial_start_2024_11"] = {"first_hour": sch["2024-11"]["min_hour"], "lost_days": "2024-11-01 .. 2024-11-20 (before the boundary at fetch)"}
    nx = d["next_drop_month"]
    note = (f"{d['n_files']} files eth_2024-11 .. eth_2026-12; manifest 25 months 2024-11 .. 2026-11, all complete, fetched 2026-12-24; eth_2026-12 has no manifest entry "
            f"and ends {sch['2026-12']['max_hour'][:16]} (partial). Retention: the oldest file starts {r['boundary_at_fetch'][:10]} (2024-11-01 .. 11-20 were never retrievable), "
            f"window {r['window_days']:.1f} days (about 25.1 months). Next month to drop off Deribit: {nx['month']} from {nx['drop_starts']} (on disk, complete); every month "
            f"2024-11 .. 2026-11 is on disk complete, so nothing on disk is at risk. Not on disk but retrievable: 2026-12-24 .. 12-31 (pull by {sch['2026-12'].get('pull_by')}), "
            f"2027-01 (by {sch['2027-01'].get('pull_by')}), and each later month until about 25 months after it ends. ETH option reads in the ledger: "
            + "; ".join(f"{x['id']} ({x['status']}, window {x['need'].get('window')}, read {x['read_date']})" for x in d["eth_reads"])
            + "; they need 2027-01 .. 2028-01 ETH option trades (their notes: recorded live by the Deribit recorder, else a pull before the read). "
            "Data gap 1 is not urgent for retention (no month is about to be lost); it matters only for having 2027 months before 2028-01-10. Read only: names, "
            "manifest and parquet footers; options_eth untouched. Descriptive.")
    return C.record("D-ETHOPT-MONTHS", m, note=note, data=f"data/research/dchk22/d_ethopt_months.json; {DATA}", registry=reg)


def nullcal(reg: dict) -> dict:
    d = C.load("d_nullcal_census.json")
    ratios = sorted(b / a for _, a, b in POWER_PAIRS)
    low = sum(x < 0.9 for x in ratios)
    m = {k: d[k] for k in ("window", "n_sources", "programmes_with_premise", "n_units", "n_naive_units_gt5", "role_counts", "family_table", "per_programme",
                           "programmes_with_naive_gt5", "replacement_by_programme")}
    m["n_premise_reports"] = len(d["premise_reports"])
    m["n_power_units"] = len(d["power_units"])
    m["hand_table_labelled"] = HAND_TABLE
    m["power_pairs_hand_read"] = [{"prog": p, "ideation": a, "premise": b, "ratio": (b / a)} for p, a, b in POWER_PAIRS]
    m["power_ratio_median"] = statistics.median(ratios)
    m["power_ratio_below_0.9"] = [low, len(ratios)]
    ft = d["family_table"]
    note = (f"Sources (origin, 2026-12-26 .. 2027-01-02): {len(d['premise_reports'])} premise reports, {d['n_sources'].get('registry', 0)} registry block comments, "
            f"{d['n_sources'].get('diary', 0)} diary entries; {d['n_units']} text units quote a false rate / size, {d['n_naive_units_gt5']} of them for a naive (ideation / bare / "
            f"literal) rule above 5 %, in {len(d['per_programme'])} programmes. Machine table (family: programmes, quoted max rates): "
            + "; ".join(f"{k} {v['n_programmes']} ({v['false_rate_min_pct']:.1f}-{v['false_rate_max_pct']:.1f} %)" for k, v in ft.items())
            + " (the machine 'other' and two bootstrap maxima include non-rate units: coverage 88 %, interval width 90 %, a count 34; see the report). Hand-read "
            "(labelled): bootstrap rules 5.5-32 % (TSTOP 26, RELFUT 32, D2SCOPE 28 / 45), label-swap / permutation 6.7-32 % (OIEXH 23-32, EDGE20 10.6-20.2, BYBOOK 12.6), "
            "bare HAC 7.8-28.5 % (TFFNQ, TFFBTC), bare DM 21-32 % false contradiction (MACROPC), single-family nulls 7.5-13.3 % (HOLMM, HOLOPT, BTCNQ2, TFFNQ), naive z / "
            "binomial 12.5-31 % (TSTOPBY, TSTOPX), day-cluster 7-8 % (BTCEQ). Replacements: most conservative across null families (AAFT / shift / placebo / design), "
            "studentized lines, design-null quantiles, rank worlds. Power: premise / ideation on "
            f"{len(ratios)} hand-read pairs, median {statistics.median(ratios):.2f}, {low} below 0.9 (DISCX 0.70 -> 0.07, CAPTRUE 0.45 -> 0.00, COSTOPX 0.35 -> 0.04, "
            "FCROWD 0.30 -> 0.00); the collapses are joint-cell rules and dependence ignored; single-cell measurement designs came out higher (WKIEV 0.45 -> 0.85, ETHOPT, "
            "D2SCOPE). Descriptive.")
    return C.record("D-NULLCAL-CENSUS", m, note=note, data=f"data/research/dchk22/d_nullcal_census.json; {DATA}", registry=reg)


def later(reg: dict) -> dict:
    d = C.load("d_later22_census.json")
    keep = ("ledger_as_of", "n_reads_total", "n_in_scope", "status_counts", "feed_counts", "quarter_counts", "by_class_quarter", "class_counts",
            "needs_any_user_decision", "data_decisions", "narrow_arm")
    m = {k: d[k] for k in keep}
    m["blocked"] = [{k: x[k] for k in ("id", "program", "read_date", "classes_narrow", "note")} for x in d["blocked"]]
    na = d["narrow_arm"]
    note = (f"{d['n_in_scope']} of {d['n_reads_total']} ledger reads in scope (running {d['status_counts']['running']}, running_passive {d['status_counts']['running_passive']}, "
            f"blocked {d['status_counts']['blocked']}); read dates by quarter: " + ", ".join(f"{q} {d['quarter_counts'].get(q, 0)}" for q in d["quarters"] if d["quarter_counts"].get(q))
            + f". Registered classes (with block comments): {d['needs_any_user_decision']} reads need a user data decision; the block comments' 'nothing touched' boilerplate "
            f"inflates lake / bn1h / flow_3s, so the narrow arm (ledger entry + registry fields, disclosed) is the decision list: {na['needs_any_user_decision']} reads: "
            + "; ".join(f"{x['class']} {x['reads']} (blocked {x['blocked']}, first read {x['earliest_read']})" for x in na["data_decisions"])
            + ". Other blockers named in blocked notes: cTrader FIX QUOTE recorder restart (2 reads), LQ3 map refresh (1), SENT tuple extraction / LLM key (4), "
            "XT / XG recorders ended (6), H-TRT-JMP-L re-specification (1). Desk loops must keep running for "
            f"{d['class_counts'].get('desk loop process', 0)} reads, desk sessions {d['class_counts'].get('desk sessions', 0)}, weekend MM runner "
            f"{d['class_counts'].get('weekend MM runner', 0)}. Keyword classes; ledger not edited. Descriptive.")
    return C.record("D-LATER22-CENSUS", m, note=note, data=f"data/research/dchk22/d_later22_census.json; {DATA}", registry=reg)


def main() -> None:
    reg = C.origin_registry()
    fns = {"notional": notional, "holgate": holgate, "ethopt": ethopt, "nullcal": nullcal, "later": later}
    for st in sys.argv[1:] or list(fns):
        row = fns[st](reg)
        C.log("recorded", row.get("id"), row.get("segment"), row.get("verdict"))
        print(row.get("note", "")[:3000])


if __name__ == "__main__":
    main()
