"""FEEDQA record step (bookkeeping only; the statistics are run.py's, frozen at the premise commit 7e0b648, and the exact
checks are dchecks.py's).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.feedqa.record

Writes 10 rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each written line captured for
the commit): D-FEEDQA-P, the five exact checks (pooled, descriptive) and llm_in_sample / clean_holdout rows of AUD-DVOL-LABEL
and MEC-FNG-PRICE. AUD-DVOL-LABEL-L gets no row until its read (2027-07-06).
"""

from __future__ import annotations

from . import common as C

DATA = "data/research/feedqa/res_feedqa.json; data/research/feedqa/premise.json; data/research/feedqa/d_*.json; research/reports/feedqa_2026-12-30.md"
BASE = {"charter": "v4", "programme": C.PROGRAMME, "premise_commit": "7e0b648", "registered_commit": "2acde3c", "ledger_commit": "97cbb46"}


def _cell(v: dict) -> dict:
    return {k: v[k] for k in ("agreement", "n_either", "days", "lb95", "ub95", "pass", "fail", "kappa")}


def _era(v: dict) -> dict:
    return {k: v[k] for k in ("n", "r2", "lb90", "ub90", "thr_null_q95", "pass", "fail", "r2_first_differences", "r2_single", "std_coef")}


def main() -> list[dict]:
    pr = C.load("premise.json")
    res = C.load("res_feedqa.json")
    op, al, cx, ct, lf = (C.load(f"d_{k}.json") for k in ("opthist", "altseries", "cotx", "cot", "later_feeds"))
    reg = C.origin_registry()
    n = res["n_trials"]
    rows = []
    desc = {**BASE, "result": "descriptive", "n_trials_counted": False}
    rows.append(C.record("D-FEEDQA-P", "pooled", "inconclusive", {
        **desc, "bug": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]), "thresholds": pr["thresholds"], "ip1": pr["ip1"],
        "repro": {"players_dvol": [pr["repro_players"]["dvol_equal_live"], pr["repro_players"]["n"]],
                  "printed_word": [pr["repro_printed_dvol"]["word_equal"], pr["repro_printed_dvol"]["with_pattern"]],
                  "printed_values": [pr["repro_printed_dvol"]["level_equal"], pr["repro_printed_dvol"]["status_ok"]],
                  "printed_fng": [pr["repro_printed_fng"]["equal"], pr["repro_printed_fng"]["printed"]]},
        "counts_fng": pr["counts_fng"]},
        "FEEDQA premise (commit 7e0b648): 16 / 16 checks; frozen read_asof extracts; printed DVOL word 1,642 / 1,642, values 1,628 / 1,642 "
        "(stale-feed episodes), F&G 820 / 821; PS-1(d) F&G AR(1)-null thresholds 0.167 / 0.189 / 0.209 / 0.689; IP-1 later read AUD-DVOL-LABEL-L.",
        DATA, reg))

    d = res["AUD-DVOL-LABEL"]
    cells = {k: _cell(v) for k, v in d["cells"].items()}
    arms = {s: {k: v["agreement"] for k, v in c.items()} for s, c in d["arms"].items()}
    opp = sum(v["confusion_dvol_svi"]["high|low"] + v["confusion_dvol_svi"]["low|high"] for v in d["cells"].values())
    m = {**BASE, "cells": cells, "arms_agreement": arms, "opposite_word_days": opp, "rule": "cell pass iff agreement >= 0.85 and lb95 > 0.80; fail iff ub95 < 0.85",
         "n_trials": n, "multiplicity": "interval rule; Holm / Sidak not applied", "prior": C.PRIOR["AUD-DVOL-LABEL"]}
    is_cells = {k: v for k, v in cells.items() if not k.endswith("HO")}
    rows.append(C.record("AUD-DVOL-LABEL", "llm_in_sample", d["verdict"]["IS"], {**m, "segment_cells": is_cells},
                         _dvol_note(cells, "IS", opp), DATA, reg))
    rows.append(C.record("AUD-DVOL-LABEL", "clean_holdout", d["verdict"]["HO"], {**m, "segment_cells": {k: v for k, v in cells.items() if k.endswith("HO")}},
                         _dvol_note(cells, "HO", opp), DATA, reg))

    f = res["MEC-FNG-PRICE"]
    eras = {k: _era(v) for k, v in f["eras"].items()}
    mf = {**BASE, "eras": eras, "arm_same_day_features_r2": f["arm_same_day_features_r2"], "n_trials": n,
          "rule": "era pass iff R^2 >= 0.60 and lb90 > 0.50 and R^2 > the AR(1)-null q95; fail iff ub90 < 0.60",
          "multiplicity": "interval rule; Holm / Sidak not applied", "prior": C.PRIOR["MEC-FNG-PRICE"]}
    rows.append(C.record("MEC-FNG-PRICE", "llm_in_sample", f["verdict"]["IS"], mf, _fng_note(eras, "IS"), DATA, reg))
    rows.append(C.record("MEC-FNG-PRICE", "clean_holdout", f["verdict"]["HO"], mf, _fng_note(eras, "HO"), DATA, reg))

    t = op["totals"]
    rows.append(C.record("D-OPTHIST-QA", "pooled", "inconclusive", {
        **desc, "bug": False, "match": op["match"], "stat_unchanged": op["stat_unchanged"], "manifest_files": op["manifest_files"],
        "hash_mismatch": len(op["hash_mismatch"]), "missing": len(op["missing"]), "extra_on_disk": op["extra_on_disk"], "totals": t,
        "hours_per_year": op["hours_per_year"]}, _opt_note(op), DATA, reg))

    rp, rd = al["read_asof_replay"]["totals"], al["readers_replay"]
    rows.append(C.record("D-ALTSERIES-PIT", "pooled", "inconclusive", {
        **desc, "bug": al["bug"], "read_asof_replay": rp, "readers_replay": {k: {kk: v[kk] for kk in v if kk != "examples"} for k, v in rd.items()},
        "duplicates": {s: {k: v[k] for k in ("rows", "keys", "duplicate_key_rows", "exact_duplicate_rows", "key_known_ties_other_content")} for s, v in al["stats"].items()},
        "late_arrivals": {s: v["series"] for s, v in al["late_arrivals"]["per_source"].items()},
        "fred": {k: al["fred"][k] for k in ("single_vintage_series", "backfilled_total")},
        "projection_rows": {r["series_id"]: [r["event_after_run"], r["event_after_run_known_at_run"]] for r in al["stats"]["fred"]["series"] if r["event_after_run"]}},
        _alt_note(al), DATA, reg))

    rows.append(C.record("D-COTX-QA", "pooled", "inconclusive", {**desc, "bug": False, "summary": cx["summary"]}, _cotx_note(cx), DATA, reg))
    rows.append(C.record("D-COT-ASOF", "pooled", "inconclusive", {
        **desc, "bug": False, **{k: ct[k] for k in ("distinct_reports", "release_minus_report_days", "holiday_shifted", "shutdown_reports",
                                                   "report_plus_3_before_release_or_shutdown", "v11u_cot_oi_table_pick_changes", "flagged_readers")},
        "readers": ct["readers"]}, _cot_note(ct), DATA, reg))
    rows.append(C.record("D-LATER-FEEDS", "pooled", "inconclusive", {
        **desc, "bug": False, "census": lf["census"], "needs_count": lf["needs_count"], "producers": lf["producers"],
        "blocked": [(x["id"], x["needs"]) for x in lf["blocked"]], "feed_none": [(x["id"], x["status"], x["needs"]) for x in lf["feed_none"]]},
        _lf_note(lf), DATA, reg))
    return rows


def _dvol_note(c: dict, seg: str, opp: int) -> str:
    keys = [k for k in c if (k.endswith("HO") if seg == "HO" else not k.endswith("HO"))]
    txt = "; ".join(f"{k} {c[k]['agreement']:.3f} [{c[k]['lb95']:.3f}, {c[k]['ub95']:.3f}] n {c[k]['n_either']}" for k in keys)
    return (f"AUD-DVOL-LABEL {seg}: agreement of the DVOL word with the same rule on SVI iv_atm_30 (word days): {txt}. "
            f"Opposite words (high vs low) on {opp} days in all cells: every disagreement is one word against none (near a cut).")


def _fng_note(e: dict, seg: str) -> str:
    keys = ["E1", "E2", "E3"] if seg == "IS" else ["HO"]
    txt = "; ".join(f"{k} R^2 {e[k]['r2']:.3f} [{e[k]['lb90']:.3f}, {e[k]['ub90']:.3f}] (null q95 {e[k]['thr_null_q95']:.3f}, first differences {e[k]['r2_first_differences']:.3f})" for k in keys)
    return f"MEC-FNG-PRICE {seg}: OLS R^2 of the F&G level on BTC r30 / ln rv30 / r7 / dd90 (closes through D-1): {txt}."


def _opt_note(o: dict) -> str:
    t = o["totals"]
    return (f"D-OPTHIST-QA: manifest re-hash {o['manifest_files'] - len(o['hash_mismatch']) - len(o['missing'])} / {o['manifest_files']} match "
            f"(mismatch {len(o['hash_mismatch'])}, missing {len(o['missing'])}); {len(o['extra_on_disk'])} files on disk not in the manifest; stat unchanged "
            f"{o['stat_unchanged']}. Per-month: duplicates {t['duplicate_instrument_hour']}, last_ts outside hour {t['last_ts_outside_hour']}, name / column "
            f"mismatch {t['name_vs_columns_mismatch']}, trades after expiry {t['trade_at_or_after_expiry_0800']}, price-order {t['price_order_inconsistent']}, "
            f"iv outside (0, 500] {t['iv_outside_0_500']}, rows != manifest {t['rows_ne_manifest']}, trades != manifest {t['trades_ne_manifest']}.")


def _alt_note(a: dict) -> str:
    rp = a["read_asof_replay"]["totals"]
    return (f"D-ALTSERIES-PIT: bug {a['bug']}. Lake.read_asof replayed {rp['as_of']} times: rows known after as_of {rp['known_after']}, stamped after "
            f"{rp['event_after']}, duplicated keys {rp['dup_keys']}, reference key / value mismatches {rp['ref_key_mismatch']} / {rp['ref_value_mismatch']}. "
            "Duplicate lake rows are exact copies (removed by read_asof); FRED projection rows carry known_ts = event + 1 day (invisible until then). "
            "Late arrivals behind synthetic known_ts in the live phase: see metrics.late_arrivals.")


def _cotx_note(c: dict) -> str:
    s = c["summary"]
    return (f"D-COTX-QA: 57 markets; OHLC inconsistencies in {len(s['with_ohlc_inconsistent'])} markets; decimal errors {s['with_decimal_errors']}; "
            f"non-positive {s['with_nonpositive']}; longest stale run {s['longest_stale_run']}; CC_F holds one row.")


def _cot_note(c: dict) -> str:
    return (f"D-COT-ASOF: {c['distinct_reports']} report dates; no reader uses the report date as known (flagged {len(c['flagged_readers'])}); the rule "
            f"report + 3 days (scripts/cftc_positioning.py 'known', v11u.common.cot_oi_table) is earlier than cotx_data.release_date or inside a shutdown "
            f"for {c['report_plus_3_before_release_or_shutdown']} reports; cot_oi_table's yearly pick changes in {len(c['v11u_cot_oi_table_pick_changes'])} years.")


def _lf_note(lf: dict) -> str:
    return (f"D-LATER-FEEDS: {lf['census']['reads']} reads ({lf['census']['by_read_year']}); blocked {len(lf['blocked'])}, feed none {len(lf['feed_none'])}; "
            f"needs {lf['needs_count']}.")


if __name__ == "__main__":
    main()
