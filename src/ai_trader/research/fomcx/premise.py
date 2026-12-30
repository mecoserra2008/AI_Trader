"""FOMCX premise D-FOMCX-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1; before registration; no event-day value is read).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fomcx.premise [a] [b] [c] [assemble]

a  RB-1 reproductions: D2GATE's AUD-D2-TAIL-FOMC (13.9 IS / 8.0 HO) from bins.parquet through the frozen d2gate.stats.rule;
   D2GATE's matching (d2gate.common.baseline_days == common.prev_same_weekday on the crypto UTC-day basis); O6F's H-O6F-1a
   (IS n 50 mean 0.4931, HO n 4 mean 0.5572) through o6fomc.analyse.pricing / field / seg_stats on days_{BTC,ETH}; O6F's
   matched days (o6fomc.events.matched_days == common.o6f_matched with no extra exclusion); TFSESSX's D-EXT1H-QA counts
   (premise_b.json) through tfsessx.data.futures_flags; TFLONG's used-row counts per era and kind (premise_c.json).
b  calendar QA and counts per era / variant (event days usable, baselines, CPI days in O6F's rows); no event-day value.
c  PS-1(d) null simulations (pseudo-events drawn from each event's own baseline / matched days) and IP-1 power at injected
   effects, on the real designs.
assemble  checks, sha256 pins of inputs and registered functions, constants hash -> premise.json (RB-1 gate of run.py).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import design as DE
from . import stats as ST

REPS = 1000
NB_SIM = 1000
TOL = 0.05 + 2 * (0.05 * 0.95 / REPS) ** 0.5     # nominal 5 % plus two Monte Carlo SEs


# =========================================================================================================== (a) RB-1
def _utc_day(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).date().isoformat()


def rb1_d2gate() -> dict:
    from ai_trader.research.d2gate import common as DC
    from ai_trader.research.d2gate import stats as DS
    from ai_trader.research.d2gate.premise import verdict_coins

    res = json.loads((DC.OUT / "res_d2gate.json").read_text(encoding="utf-8"))
    vc = verdict_coins()
    B = (pl.scan_parquet(DC.OUT / "bins.parquet").select("symbol", "release_ms", "kind", "k", "off_min", "ok", "y")
         .filter((pl.col("kind") == "fomc") & pl.col("symbol").is_in(vc)).collect())
    base = DS.pair_sums(B, *DC.TARGET)
    P = base.filter((pl.col("N") >= DC.MIN_N_REL) & (pl.col("M") >= DC.MIN_N_BASE))
    out: dict = {"checks": {}}
    for s in ("IS", "HO"):
        a, b = DC.SEG[s]
        r = DS.rule(P.filter((pl.col("release_ms") >= a) & (pl.col("release_ms") < b)))
        ref = res["segments"][s]["fomc"]
        diff = {k: (None if r[k] is None or ref[k] is None else abs(r[k] - ref[k])) for k in ("rr", "lb95", "ub95", "p")}
        out[s] = {"rr": r["rr"], "lb95": r["lb95"], "ub95": r["ub95"], "p": r["p"], "releases": r["releases"], "pairs": r["pairs"],
                  "ref": {k: ref[k] for k in ("rr", "lb95", "ub95", "p", "releases", "pairs")}, "absdiff": diff}
        out["checks"][f"d2gate_fomc_{s}_exact"] = all(v is not None and v < 1e-9 for v in diff.values()) and r["releases"] == ref["releases"]
    # D2GATE's matching == this programme's prev_same_weekday on the crypto basis (UTC days, every calendar kind excluded)
    evd = DC.event_days()
    rel = DC.events()
    ex_ds = {_utc_day(d) for d in evd}
    n, bad = 0, []
    for t in rel.filter(pl.col("release_ms") >= DC.SEG["IS"][0])["release_ms"].to_list():
        ks = DC.baseline_days(int(t), evd)
        ds = _utc_day(int(t))
        mine = C.prev_same_weekday(ds, lambda x: True, ex_ds, DC.N_BASE, DC.MAX_BACK_WEEKS)
        theirs = [_utc_day(int(t) - k * DC.WEEK) for k in ks]
        n += 1
        if mine != theirs:
            bad.append({"release": ds, "mine": mine, "theirs": theirs})
    out["matching"] = {"releases_compared": n, "mismatches": bad[:5], "n_mismatch": len(bad)}
    out["checks"]["d2gate_matching_equal"] = n > 0 and not bad
    return out


def rb1_o6f() -> dict:
    from ai_trader.research.o6fomc import analyse as OA
    from ai_trader.research.o6fomc import events as OE

    days = {c: pl.read_parquet(C.check_read(C.O6F / f"days_{c}.parquet")) for c in OA.COINS}
    sched, every = OE.schedule()
    st = OA.seg_stats(OA.field(OA.pricing(days, every), "iev"))
    ref = {r["segment"]: r["metrics"] for r in map(json.loads, (C.ROOT / "research" / "hypotheses_results.jsonl").read_text(encoding="utf-8").splitlines())
           if r.get("id") == "H-O6F-1a"}
    out: dict = {"checks": {}}
    for s, lab in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        out[s] = {"n": st[s]["n"], "mean": st[s]["mean"], "ref_n": ref[lab]["n"], "ref_mean": ref[lab]["mean"]}
        out["checks"][f"o6f_1a_{s}_exact"] = st[s]["n"] == ref[lab]["n"] and abs(st[s]["mean"] - ref[lab]["mean"]) < 1e-9
    every_fomc = C.calendar()[2]
    bad = [str(D) for D, _ in sched if OE.matched_days(D, every) != C.o6f_matched(D, every_fomc, set())]
    out["matched"] = {"events": len(sched), "mismatch": bad}
    out["checks"]["o6f_matched_equal"] = not bad
    return out


def rb1_tfsessx() -> dict:
    ref = json.loads((C.ROOT / "data" / "research" / "tfsessx" / "premise_b.json").read_text(encoding="utf-8"))["futures"]
    out: dict = {"checks": {}}
    for name in C.FUT:
        d, f = DA.fut_flags(name)
        r = ref[name]
        mine = {"rows_kept_raw": d.height, "bars_17h_removed": int(f["h17"].sum()), "bars_offgrid_removed": int(f["offgrid"].sum()),
                "defect_dates": sorted(set(f["td"][f["defect"]].tolist())), "bars_removed": int(f["remove"].sum()),
                "bars_kept": int((~f["remove"]).sum())}
        eq = {k: mine[k] == r[k] for k in mine}
        prim = DA.remove_mask(f, "primary")
        diff_dates = sorted(set(f["td"][f["remove"] & ~prim].tolist()))
        expw = set(f["td"][f["expiry"]].tolist())
        defect = set(mine["defect_dates"])
        out[name] = {"mine": {k: v for k, v in mine.items() if k != "defect_dates"}, "equal": eq,
                     "primary_bars_removed": int(prim.sum()), "primary_extra_dates_kept": diff_dates}
        out["checks"][f"tfsessx_{name}_counts_equal"] = all(eq.values())
        out["checks"][f"{name}_primary_subset_of_strict"] = bool(np.all(~prim | f["remove"]))
        out["checks"][f"{name}_kept_extra_dates_are_clean_expiry_dates"] = all((x in expw) and (x not in defect) and (x not in
                                                                                ("2024-12-24", "2025-12-24")) for x in diff_dates)
    return out


def rb1_tflong() -> dict:
    from ai_trader.research.tflong import data as LD

    ref = json.loads((C.ROOT / "data" / "research" / "tflong" / "premise_c.json").read_text(encoding="utf-8"))["counts"]
    out: dict = {"checks": {}}
    for s in C.ETFS:
        u = LD.used(LD.rows(s, "cotx")).filter(pl.col("kind").is_in(["weekday", "monday", "post_holiday"]))
        c = {f"{a}:{b}": n for a, b, n in u.group_by("seg", "kind").len().iter_rows()}
        out["checks"][f"tflong_{s}_used_counts_equal"] = c == ref[s]
    return out


def part_a() -> dict:
    out = {"d2gate": rb1_d2gate(), "o6f": rb1_o6f(), "tfsessx": rb1_tfsessx(), "tflong": rb1_tflong()}
    out["checks"] = {k: v for part in out.values() for k, v in part.get("checks", {}).items()}
    C.save("premise_a.json", out)
    C.log("a", out["checks"])
    return out


# =========================================================================================================== (b) counts
def _count_pairs(pp: list[dict], key: str = "seg") -> dict:
    out: dict = {}
    for p in pp:
        o = out.setdefault(p[key], {"events": set(), "pairs": 0, "n_base": []})
        o["events"].add(p["event"])
        o["pairs"] += 1
        o["n_base"].append(len(p["b"]))
    return {k: {"events": len(v["events"]), "pairs": v["pairs"], "n_base_mean": float(np.mean(v["n_base"])), "n_base_min": int(min(v["n_base"]))}
            for k, v in sorted(out.items())}


def part_b() -> dict:
    fomc, _every_et, _every_fomc, cpi = C.calendar()
    ev = pl.read_parquet(C.EVENTS)
    f = ev.filter(pl.col("kind") == "fomc")
    from ai_trader.research.tflong import common as LC

    et = [(t.astimezone(C.NY).hour, t.astimezone(C.NY).minute) for t in f["scheduled_ts"].to_list()]
    out: dict = {"checks": {}}
    out["calendar"] = {"fomc_rows": f.height, "fomc_pit": len(fomc), "all_14_00_et": all(x == (14, 0) for x in et),
                       "fomc_on_non_nyse": [d for d, _ in fomc if not LC.nyse_day(d)]}
    etf_counts = {e: sum(1 for d, _ in fomc if C.era_etf(d) == e and LC.nyse_day(d)) for e in ("E1", "E2", "GAP", "HO")}
    es_counts = {s: sum(1 for d, _ in fomc if C.seg_es(d) == s) for s in ("IS", "HO")}
    out["calendar"]["etf_fomc_nyse_days"] = etf_counts
    out["calendar"]["es_span_fomc"] = es_counts
    out["checks"]["fomc_all_at_14_00_et"] = out["calendar"]["all_14_00_et"]
    out["checks"]["fomc_schedule_known_before"] = len(fomc) == f.height
    out["checks"]["fomc_on_nyse_days"] = not out["calendar"]["fomc_on_non_nyse"]
    out["checks"]["etf_fomc_counts_eq_ideation_39_28_8_4"] = [etf_counts[e] for e in ("E1", "E2", "GAP", "HO")] == [39, 28, 8, 4]
    out["checks"]["es_fomc_counts_eq_ideation_15_4"] = [es_counts["IS"], es_counts["HO"]] == [15, 4]
    # ES / NQ designs, no event-day value
    exp_wk = {}
    for name in C.FUT:
        _, fl = DA.fut_flags(name)
        exp_wk[name] = set(fl["td"][fl["expiry"]].tolist())
    out["es_fomc_in_expiry_weeks"] = {s: sorted(d for d, _ in fomc if C.seg_es(d) == s and d in exp_wk["ES_F"]) for s in ("IS", "HO")}
    des = {}
    for v in ("primary", "strict"):
        r = DE.es_pairs(v, with_event=False)
        des[v] = {"counts": _count_pairs(r["pairs"]), "missing": r["missing"]}
    r = DE.es_pairs("primary", names=C.ETF1H, with_event=False)
    des["etf1h_arm"] = {"counts": _count_pairs(r["pairs"]), "missing": r["missing"]}
    out["es"] = des
    pp = DE.es_pairs("primary", with_event=False)
    used_ev = {p["event"] for p in pp["pairs"]}
    lost = sorted({m["event"] for m in pp["missing"]} - used_ev)
    out["es_events_lost_entirely"] = lost
    out["checks"]["es_primary_span_fomc_used_or_listed"] = len(used_ev) + len(lost) == sum(es_counts.values())
    # ETF designs
    e = {}
    for val in ("oc", "c2c", "next"):
        r = DE.etf_pairs(value=val, with_event=False)
        e[val] = {"counts": _count_pairs(r["pairs"]), "missing": r["missing"][:20], "n_missing": len(r["missing"])}
    r = DE.etf_pairs(syms=C.ETF_ARM, with_event=False)
    e["tlt"] = {"counts": _count_pairs(r["pairs"]), "n_missing": len(r["missing"])}
    out["etf"] = e
    # CPI days in O6F's rows (presence only; no w1 of a CPI day is read)
    cov = {}
    for coin in C.COINS:
        rows = DA.o6f_days(coin)
        r = DE.iev_events(coin, with_event=False, rows=rows)
        per = {}
        for x in r["events"]:
            per.setdefault(x["seg"] or "none", []).append(str(x["event"]))
        cov[coin] = {"cpi_total_calendar": len(cpi), "cpi_with_ok_row": sum(1 for d in cpi if d in rows),
                     "events_per_era": {k: len(v) for k, v in per.items()}, "events": per, "missing": r["missing"],
                     "matched_mean": float(np.mean([len(x["wm"]) for x in r["events"]])) if r["events"] else None}
    out["iev_coverage"] = cov
    # the registered later read's reader equals the primary reader on the 2024-2026 data (implementation equality only)
    from . import later as LA

    def same(a: dict, b: dict) -> bool:
        return a.keys() == b.keys() and all(np.allclose(a[k], b[k], equal_nan=True, rtol=0, atol=0) for k in a)

    out["checks"]["later_reader_equals_primary_2024_2026"] = all(same(LA.fut_days_later(n), DA.fut_days(n, "primary")) for n in C.FUT)
    out["ledger_family"] = {lab: C.ledger_family(lab) for lab in ("DESKAUD", "O6FOMC")}
    out["checks"]["ledger_family_DESKAUD_FORECAST_O6FOMC_OPTIONS"] = out["ledger_family"] == {"DESKAUD": "FORECAST", "O6FOMC": "OPTIONS"}
    out["checks"]["iev_btc_events_in_both_is_eras"] = all(cov["BTC"]["events_per_era"].get(k, 0) >= 5 for k in ("E1", "E2"))
    C.save("premise_b.json", out)
    C.log("b", out["checks"])
    return out


# =========================================================================================================== (c) nulls, power
REPS_CAL = 20_000


def _cal_ratio(q: list[dict], h0_inj: float, h1_inj: float, point: float | None, effects, seed: int) -> dict:
    """Calibrated thresholds from the design null and the calibrated rule's operating characteristic at injected effects."""
    thr = ST.thresholds(ST.pseudo_ratio(q, h0_inj, REPS_CAL, seed), ST.pseudo_ratio(q, h1_inj, REPS_CAL, seed + 1))
    oc = {}
    for k in effects:
        d = ST.pseudo_ratio(q, k, REPS_CAL, seed + 10 + int(100 * k))
        oc[f"x{k}"] = {"pass": ST.power_of(d, thr, point), "fail": float(np.mean(d < thr["fail_q05"])), "median": float(np.median(d)),
                       "mean": float(np.mean(d))}
    return {"thr": thr, "oc": oc}


def _cal_mean(q: list[dict], effects, seed: int) -> dict:
    thr = ST.thresholds(ST.pseudo_mean(q, 0.0, REPS_CAL, seed), ST.pseudo_mean(q, 0.0, REPS_CAL, seed + 1))
    oc = {}
    for k in effects:
        d = ST.pseudo_mean(q, k, REPS_CAL, seed + 10 + int(100 * k))
        oc[f"d{k}"] = {"pass": ST.power_of(d, thr, 0.0), "fail": float(np.mean(d < thr["fail_q05"])), "mean": float(np.mean(d))}
    return {"thr": thr, "oc": oc}


def part_c() -> dict:
    out: dict = {"checks": {}, "reps_bootstrap_rule": REPS, "n_boot_sim": NB_SIM, "reps_cal": REPS_CAL, "tol": TOL}
    seed = C.SEED + 700
    # --- (1) the ideation's bootstrap rules on design-null pseudo-events (reported; the reason for the amendment)
    boot: dict = {"es": {}, "etf": {}, "iev": {}}
    pp_es = {v: DE.es_pairs(v, with_event=False)["pairs"] for v in ("primary", "strict")}
    for v in ("primary", "strict"):
        boot["es"][v] = {s: {f"x{k}": ST.null_ratio(DE.by_seg(pp_es[v], s), C.RR_H0, C.RR_H1, REPS, k, NB_SIM, seed + int(10 * k))
                             for k in (1.0, 1.5, 3.0)} for s in ("IS", "HO")}
    pp_etf = DE.etf_pairs(with_event=False)["pairs"]
    boot["etf"] = {e: {f"x{k}": ST.null_ratio(DE.by_seg(pp_etf, e), C.Q_H0, None, REPS, k, NB_SIM, seed + 100 + int(10 * k))
                       for k in (1.0, 1.4)} for e in ("E1", "E2", "HO")}
    ev_iev = {c: DE.iev_events(c, with_event=False)["events"] for c in C.COINS}
    for e in ("E1", "E2", "HO"):
        q = [x for x in ev_iev["BTC"] if x["seg"] == e]
        boot["iev"][e] = {m: ST.null_mean(q, REPS, 0.0, NB_SIM, seed + 290, m) for m in ("lev", "iev")}
    out["bootstrap_rule_on_null"] = boot
    C.log("c boot", {s: (boot["es"]["primary"][s]["x1.0"]["pass_rate"], boot["es"]["primary"][s]["x1.5"]["fail_rate"]) for s in ("IS", "HO")},
          {e: (boot["etf"][e]["x1.0"]["pass_rate"], boot["etf"][e]["x1.0"]["fail_rate"]) for e in boot["etf"]},
          {e: boot["iev"][e]["lev"]["pass_rate"] for e in boot["iev"]})
    # --- (2) calibrated thresholds (registered) and their operating characteristic
    cal: dict = {"es": {}, "etf": {}, "iev": {}}
    for v in ("primary", "strict"):
        cal["es"][v] = {s: _cal_ratio(DE.by_seg(pp_es[v], s), C.RR_H0, C.RR_H1, C.RR_H1, (1.0, 1.5, 2.0, 3.0, 6.0), seed + 1000 + 50 * i)
                        for i, s in enumerate(("IS", "HO"))}
    for i, e in enumerate(("E1", "E2", "GAP", "HO")):
        cal["etf"][e] = _cal_ratio(DE.by_seg(pp_etf, e), C.Q_H0, C.Q_H0, C.Q_H0, (1.0, 1.4, 1.6, 2.0), seed + 2000 + 50 * i)
    for c in C.COINS:
        cal["iev"][c] = {}
        for i, e in enumerate(("E1", "E2", "A2020", "HO")):
            q = [x for x in ev_iev[c] if x["seg"] == e]
            cal["iev"][c][e] = (_cal_mean(q, (0.0, 0.15, 0.3, 0.5), seed + 3000 + 50 * i + (0 if c == "BTC" else 500))
                                if len(q) >= 2 else {"n": len(q)})
    out["calibrated"] = cal
    for s in ("IS", "HO"):
        o = cal["es"]["primary"][s]["oc"]
        out["checks"][f"es_cal_null_pass_le_5pct_{s}"] = o["x1.0"]["pass"] <= TOL
        out["checks"][f"es_cal_false_contradiction_at_1.5_le_5pct_{s}"] = o["x1.5"]["fail"] <= TOL
        out["checks"][f"es_cal_power_increases_{s}"] = o["x6.0"]["pass"] > o["x3.0"]["pass"] > o["x1.5"]["pass"]
    for e in ("E1", "E2", "HO"):
        o = cal["etf"][e]["oc"]
        out["checks"][f"etf_cal_null_pass_le_5pct_{e}"] = o["x1.0"]["pass"] <= TOL
        out["checks"][f"etf_cal_null_fail_le_5pct_{e}"] = o["x1.0"]["fail"] <= TOL
    for e in ("E1", "E2", "HO"):
        o = cal["iev"]["BTC"][e]["oc"]
        out["checks"][f"iev_cal_null_pass_le_5pct_{e}"] = o["d0.0"]["pass"] <= TOL
        out["checks"][f"iev_cal_null_fail_le_5pct_{e}"] = o["d0.0"]["fail"] <= TOL
        out["checks"][f"iev_lev_null_centred_{e}"] = abs(o["d0.0"]["mean"]) < 0.02
    out["checks"]["es_inject_recovered_IS"] = 0.8 <= cal["es"]["primary"]["IS"]["oc"]["x3.0"]["mean"] / 3.0 <= 1.25
    out["checks"]["etf_inject_recovered_E1_E2"] = all(0.8 <= cal["etf"][e]["oc"]["x1.6"]["mean"] / 1.6 <= 1.25 for e in ("E1", "E2"))
    # --- IP-1 power (calibrated rule) at the reference effects
    es_o = {s: cal["es"]["primary"][s]["oc"] for s in ("IS", "HO")}
    et_o = {e: cal["etf"][e]["oc"] for e in ("E1", "E2", "GAP", "HO")}
    iv_o = {e: cal["iev"]["BTC"][e]["oc"] for e in ("E1", "E2", "HO")}
    pw = {"REP-D2FOMC-ES": {"ref_effect": 3.0, **{f"{s}_x{k}": es_o[s][f"x{k}"]["pass"] for s in ("IS", "HO") for k in (1.5, 2.0, 3.0, 6.0)}},
          "MEC-FOMCDAY-ETF": {"ref_effect": C.Q_EFFECT, **{f"{e}_x{k}": et_o[e][f"x{k}"]["pass"] for e in ("E1", "E2", "HO") for k in (1.4, 1.6, 2.0)}},
          "REP-IEV-CPI": {"ref_effect": C.IEV_EFFECT, **{f"{e}_d{k}": iv_o[e][f"d{k}"]["pass"] for e in ("E1", "E2", "HO") for k in (0.15, 0.3, 0.5)}}}
    pw["REP-D2FOMC-ES"]["joint_x3.0"] = es_o["IS"]["x3.0"]["pass"] * es_o["HO"]["x3.0"]["pass"]
    pw["MEC-FOMCDAY-ETF"]["IS_joint_x1.4"] = et_o["E1"]["x1.4"]["pass"] * et_o["E2"]["x1.4"]["pass"]
    pw["REP-IEV-CPI"]["IS_joint_d0.15"] = iv_o["E1"]["d0.15"]["pass"] * iv_o["E2"]["d0.15"]["pass"]
    pw["later_read_REP-D2FOMC-ES-L"] = bool(es_o["HO"]["x3.0"]["pass"] < 0.5)
    out["power"] = pw
    out["registered_thresholds"] = {"REP-D2FOMC-ES": {s: cal["es"]["primary"][s]["thr"] for s in ("IS", "HO")},
                                    "MEC-FOMCDAY-ETF": {e: cal["etf"][e]["thr"] for e in ("E1", "E2", "GAP", "HO")},
                                    "REP-IEV-CPI": {e: cal["iev"]["BTC"][e]["thr"] for e in ("E1", "E2", "HO")}}
    C.save("premise_c.json", out)
    C.log("c", out["checks"])
    C.log("power", pw)
    C.log("thresholds", out["registered_thresholds"])
    return out


# =========================================================================================================== assemble
def pins() -> dict:
    from ai_trader.research.tflong import data as LD
    from ai_trader.research.tfsessx import data as TD

    from . import later as LA

    fns = {"data.fut_flags": DA.fut_flags, "data.remove_mask": DA.remove_mask, "data.fut_days": DA.fut_days, "data.etf1h_days": DA.etf1h_days,
           "data.etf_rows": DA.etf_rows, "data.o6f_days": DA.o6f_days, "design.es_pairs": DE.es_pairs, "design.etf_pairs": DE.etf_pairs,
           "design.iev_events": DE.iev_events, "stats.boot_ratio": ST.boot_ratio, "stats.glm": ST.glm, "stats.ratio_rule": ST.ratio_rule,
           "stats.boot_mean": ST.boot_mean, "stats.mean_rule": ST.mean_rule, "stats.two_part": ST.two_part, "stats.eras_is": ST.eras_is,
           "stats.pseudo_options": ST.pseudo_options, "stats.pseudo_ratio": ST.pseudo_ratio, "stats.pseudo_mean": ST.pseudo_mean,
           "stats.thresholds": ST.thresholds, "stats.cal_flags": ST.cal_flags, "data.day_table": DA.day_table,
           "common.calendar": C.calendar, "common.prev_same_weekday": C.prev_same_weekday, "common.o6f_matched": C.o6f_matched,
           "tfsessx.data.raw": TD.raw, "tfsessx.data.futures_flags": TD.futures_flags, "tflong.data.rows": LD.rows, "tflong.data.used": LD.used,
           "later.fut_days_later": LA.fut_days_later, "later.read": LA.read}
    consts = {k: getattr(C, k) for k in dir(C) if k.isupper() and k not in ("ROOT", "OUT", "CAP", "EXT", "COTX", "O6F", "EVENTS", "NY")}
    return {"functions": {k: C.src_sha(f) for k, f in fns.items()},
            "constants": hashlib.sha256(json.dumps(C.jsonable(consts), sort_keys=True, default=str).encode()).hexdigest()}


INPUTS = ("data/raw/ext/ES_F_1h.parquet", "data/raw/ext/NQ_F_1h.parquet", "data/raw/ext/IVV_1h.parquet", "data/raw/ext/QQQ_1h.parquet",
          "data/research/cotx/raw/IVV.parquet", "data/research/cotx/raw/QQQ.parquet", "data/research/cotx/raw/DIA.parquet",
          "data/research/cotx/raw/IWM.parquet", "data/research/cotx/raw/TLT.parquet", "data/research/news/events/events.parquet",
          "data/research/o6fomc/days_BTC.parquet", "data/research/o6fomc/days_ETH.parquet")


def assemble() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in ("a", "b", "c")}
    checks = {f"{k}.{c}": v for k, p in parts.items() for c, v in p["checks"].items()}
    out = {"id": "D-FOMCX-P", "version": C.VERSION, "checks": checks, "all_pass": all(checks.values()),
           "sha256": {p: C.sha_file(C.ROOT / p) for p in INPUTS}, "pins": pins(), "power": parts["c"]["power"],
           "thresholds": parts["c"]["registered_thresholds"],
           "counts": {"es": {v: parts["b"]["es"][v]["counts"] for v in ("primary", "strict", "etf1h_arm")},
                      "etf": parts["b"]["etf"]["oc"]["counts"], "iev": {c: parts["b"]["iev_coverage"][c]["events_per_era"] for c in C.COINS}}}
    C.save("premise.json", out)
    C.log("assemble all_pass", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


if __name__ == "__main__":
    steps = sys.argv[1:] or ["a", "b", "c", "assemble"]
    for s in steps:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[s]()
