"""DCHK20 record step (bookkeeping): one pooled descriptive row per exact check through ai_trader.research.hypotheses.record
(origin's registry patched in memory; each written line captured), from data/research/dchk20/*.json.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk20.record [optfit tstop harsplit]
"""

from __future__ import annotations

import sys

from . import common as C

DATA = C.REPORT


def ho_nonhist(d: dict) -> list[dict]:
    out = []
    for hid, evs in d["ho_events"].items():
        for e in evs:
            ns = {k: v for k, v in e["sources"].items() if "history" not in v}
            if ns:
                out.append({"id": hid, "event": e["event"], "lev": e["lev"], "non_history_days": ns, "n_days": len(e["sources"])})
    return out


def raw_identical(d: dict) -> tuple[int, int]:
    same = tot = 0
    for v in d["raw_h07"].values():
        if v.get("opx") and v.get("ticks"):
            tot += 1
            same += int(v["opx"]["h07_prints"] == v["ticks"]["h07_prints"] and v["opx"].get("h07_prints_e1") == v["ticks"].get("h07_prints_e1"))
    return same, tot


def optfit(reg: dict) -> dict:
    d = C.load("d_optfit_src.json")
    f, a = d["dec04"], d["dec04_arms"]
    cmp_ = f["compare"]
    nh = ho_nonhist(d)
    same, tot = raw_identical(d)
    m = {"post_rows": d["post_rows"], "by_source": d["by_source"], "unconfirmed": len(d["unconfirmed"]),
         "o6f_vs_optrel": d["o6f_vs_optrel"], "opx_post_days": d["opx_post_days"], "deribit_rec_first_day": d["deribit_rec_first_day"],
         "ho_events_with_non_history_days": nh, "raw_h07_opx_equals_ticks": [same, tot],
         "dec04": {"row": f["row"], "matched": f["matched"], "lev": f["lev"], "compare": cmp_, "artefact_candidate_by_registered_rule": f["artefact_candidate"]},
         "dec04_arms": a, "dec04_raw": d["raw_h07"].get("2026-12-04"), "inputs_sha256": d["inputs_sha256"],
         "reading": "level corroborated (not a fit artefact); wing fit poor (RMSE 7x the HO max)"}
    r = f["row"]
    note = (f"OPTREL's {d['post_rows']} BTC rows after 2026-11-13 (end of the option history): {d['by_source'].get('optw2_panel<-opx_raw', 0)} (11-14 .. 12-04) use OPTW2 smiles "
            f"fitted on the OPX every-print files data/research/opx/raw/opt, {d['by_source'].get('svix_ext<-deribit_ticks', 0)} (12-05 .. 12-17) SVIX's tick-built ext smiles "
            f"(deribit_ticks); every label confirmed in its panel; the deribit recorder starts {d['deribit_rec_first_day']} (no role). Raw hour-07 prints of the OPX "
            f"and deribit_ticks files are identical on {same} of {tot} post-11-13 HO days. HO events with non-history days: "
            + "; ".join(f"{x['id']} {x['event']} ({len(x['non_history_days'])} of {x['n_days']} days)" for x in nh)
            + f". 2026-12-04 (MEC-IEV-NFP HO, lev {f['lev']:+.3f}): OPTW2 hour-07 fit from opx/raw/opt/2026-12-04.parquet (no .done marker; last print 23:54, "
            f"hour 07 complete), svi, {r['n_strikes']} strikes, {r.get('snap_trades_e1')} trades on the D+1 expiry, RMSE {r['rmse']:.4f}, ATM sigma {r['sig1']:.3f}; "
            f"matched days 11-13 / 11-20 / 11-27: 11-14 strikes, 48-86 trades, RMSE 0.0026-0.0073, sigma 0.47-0.54; outside every matched and HO range on strikes, "
            f"trades, RMSE and sigma (artefact candidate by the registered rule). Cross-checks: model-free near-ATM mark IV median {a['2026-12-04']['optw2_rows_atm_iv_median']:.3f} "
            f"(4 rows) vs fitted {r['sig1']:.3f}; SVIX's independent fit of the same snapshot sigma {a['2026-12-04']['ext_fit_sig_k0']:.3f}; realised 08:00 -> 08:00 vol "
            f"{a['2026-12-04']['rv1_ann_vol']:.2f} annualised (rv lev {a['rv_lev']:+.3f}); so the ATM level is real (a high-vol day), the poor RMSE is in the wings. "
            "Descriptive; OPTREL's rows not edited.")
    return C.record("D-OPTFIT-SRC", m, note=note, data=f"data/research/dchk20/d_optfit_src.json; {DATA}", registry=reg)


def tstop(reg: dict) -> dict:
    d = C.load("d_tstop_census.json")
    keep = ("intent_id", "day", "symbol", "environment", "time_stop_h", "kind", "accepted", "filled", "end", "hold_h", "hold_over_tstop", "r_net")
    rows = [{k: x[k] for k in keep} for x in d["rows"] if x["time_stop_h"] is not None]
    holds = sorted(x["hold_h"] for x in rows if x["end"] == "CreateByClosing" and x["hold_h"] is not None and x["filled"])
    m = {"intents": d["intents"], "with_time_stop": d["with_time_stop"], "without_time_stop": d["without_time_stop"], "value_counts": d["value_counts"],
         "by_value_kind_env": d["by_value_kind_env"], "filled": d["filled"], "filled_with_tstop": d["filled_with_tstop"],
         "filled_ends": d["filled_ends"], "binding_time_stops": d["binding_time_stops"], "time_stop_events": len(d["time_stop_events"]),
         "sessions_files_with_time_stop_h": d["sessions_files_with_time_stop_h"], "exec_files_with_time_stop_h": d["exec_files_with_time_stop_h"],
         "time_stop_rows": rows, "pilot_text_count": {"72": 14, "24": 2, "120": 1}}
    note = (f"{d['intents']} distinct live intents in data/journal/live* risk decisions (2026-11-15 .. 12-30); {d['with_time_stop']} carry context.time_stop_h "
            f"(72 h x {d['value_counts'].get('72', 0)}, 24 h x {d['value_counts'].get('24', 0)}, 120 h x {d['value_counts'].get('120', 0)}; the pilot's 72 h x 14 counted risk-decision "
            f"lines: one 12-10 intent has two), all mainnet; 72 h on trend intents (zoo s1-s3 12-03 .. 12-10, tsm mirrors 12-27), 24 h on two xs-momentum intents (12-19, both rejected), 120 h on "
            f"one range-break intent (11-24, not filled). None in data/sessions or data/exec. Of {d['filled_with_tstop']} filled trades with a time stop: "
            f"{d['binding_time_stops']} ended by the watchdog's time stop (the 12-27 XRP / ETH mirrors, at 72.0 h, journalled 12-30), {sum(1 for x in rows if x['end'] == 'CreateByClosing')} by closing orders before it "
            f"(hold {holds[0]:.1f}-{holds[-1]:.1f} h; CreateByClosing) and 1 by its stop-loss at 75.0 h, past its 72 h time stop (12-04 TSLA; no watchdog time-stop "
            f"event then). {d['filled'] - d['filled_with_tstop']} filled trades had no time stop (demo 11-15 tests, 11-15 / 11-20 mainnet). Descriptive; R only.")
    return C.record("D-TSTOP-CENSUS", m, note=note, data=f"data/research/dchk20/d_tstop_census.json; {DATA}", registry=reg)


def harsplit(reg: dict) -> dict:
    d = C.load("d_harsplit_census.json")
    now = {k: {b: v["n"] for b, v in d["now"][k].items()} for k in ("lake", "desk")}
    m = {"reference_last_bar": d["reference_last_bar"], "lake_symbols": d["lake_symbols"], "desk_slot": d["desk_slot"], "desk_tokens": d["desk_tokens"],
         "desk_in_lake": d["desk_in_lake"], "now": now, "now_har_symbols_desk": d["now"]["desk"].get("HAR (>=365 d)", {}).get("symbols"),
         "projection_month_start": d["projection_month_start"], "read_window": d["read_window"], "availability_by_branch": d["availability_by_branch"],
         "lake_symbols_last_bar_older_48h": d["lake_symbols_last_bar_older_48h"]}
    p6 = d["projection_month_start"]["2027-06-01"]
    rw = d["read_window"]
    note = (f"Lake Bybit last 1h: {d['lake_symbols']} symbols (last bar {d['reference_last_bar'][:16]}): HAR branch (>= 365 d) {now['lake'].get('HAR (>=365 d)', 0)}, house "
            f"180-364 d {now['lake'].get('house (180-364 d)', 0)}, short fit 0, < 60 d {now['lake'].get('house (<60 d)', 0)}. Desk xs tokens ({d['desk_slot']}): {d['desk_tokens']}, "
            f"HAR {now['desk'].get('HAR (>=365 d)', 0)}, house 180-364 d {now['desk'].get('house (180-364 d)', 0)}, < 60 d {now['desk'].get('house (<60 d)', 0)}, no lake 1h bars "
            f"{now['desk'].get('no lake 1h bars', 0)}. Projected 2027-06-01 (no new listings): lake HAR {p6['lake'].get('HAR (>=365 d)', 0)}, desk HAR {p6['desk'].get('HAR (>=365 d)', 0)}. "
            f"Read window 2027-01-04 .. 06-30: HAR coin-days lake {rw['har_coin_days']['lake']} (mean {rw['har_coins_mean']['lake']:.1f} coins/day), desk {rw['har_coin_days']['desk']} "
            f"({rw['har_coins_mean']['desk']:.1f}). The short-fit branch is empty now and holds the 53 young lake coins (3 desk) from 2027-02 to 05 only; on the HAR branch "
            "the packet's _daily_har and market_state's har_sigma_day are both available (default fit), so the split rule's two HAR paths coincide there. Descriptive "
            "(history lengths; no HAR fitted).")
    return C.record("D-HARSPLIT-CENSUS", m, note=note, data=f"data/research/dchk20/d_harsplit_census.json; {DATA}", registry=reg)


def main() -> None:
    reg = C.origin_registry()
    for st in sys.argv[1:] or ["optfit", "tstop", "harsplit"]:
        row = {"optfit": optfit, "tstop": tstop, "harsplit": harsplit}[st](reg)
        C.log("recorded", row.get("id"), row.get("segment"), row.get("verdict"))


if __name__ == "__main__":
    main()
