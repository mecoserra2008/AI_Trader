"""RELFUT premise D-RELFUT-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1; before registration; no event-day value is read).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relfut.premise [a] [b] [c] [assemble]

a  RB-1: FOMCX's MEC-FOMCDAY-ETF era ratios re-run through the frozen fomcx.design.etf_pairs / fomcx.stats.ratio_rule equal
   res_fomcx.json (pooled IVV / QQQ / DIA / IWM and the only_IVV / only_QQQ arms; RR and bounds); the IVV + QQQ pooled era ratios
   with FOMCX's matching (new rows of a seen metric, reported); this programme's matching (common.prev_same_weekday) reproduces
   FOMCX's baseline lists on those pairs; this programme's estimator reproduces fomcx's RR; this calendar equals FOMCX's.
b  calendar QA and counts per era (CPI / NFP / FOMC on NYSE days, Good Friday releases, early closes, coincidences), per-file QA
   (validity rule), design counts per id and era, roll-confirmed days on event dates (dates only), the settle-time check of the
   daily close (ES_F daily close vs ext 1h bar closes), zero-return counts, the ledger family; no event-day value.
c  PS-1(d) design-null simulations of the calibrated rule and of the ideation's month-block bootstrap rule, IP-1 power at injected
   RR 1.3 / 1.5 / 2 / 3, the later read's proxy design (2026 H1 releases).
assemble  checks, sha256 pins of inputs and registered functions, constants hash -> premise.json (RB-1 gate of run.py).
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from . import common as C
from . import data as DA
from . import design as DE
from . import stats as ST

TOL = 0.05 + 2 * (2 * 0.05 * 0.95 / C.REPS_CAL) ** 0.5  # nominal 5 % plus two Monte Carlo SEs of a difference of two independent
#                                                        20,000-draw samples (threshold draw and evaluation draw; amended in the
#                                                        premise: the one-sample tolerance 0.0531 ignored the threshold's own noise)
REPS_BOOT_RULE = 300
NB_SIM = 500
EFFECTS = (1.0, 1.3, 1.5, 2.0, 3.0)
IDEATION_COUNTS = {"cpi": {"E1": 35, "E2": 30, "GAP": 11, "HO": 6}, "nfp": {"E1": 35, "E2": 29, "GAP": 10, "HO": 6},
                   "fomc": {"F1": 25, "F2": 24, "F3": 20, "GAP": 8, "HO": 4}}
S0 = C.SEED + 700
SEEDS = {(h, e): S0 + 1000 * i + 50 * j for i, h in enumerate(C.IDS) for j, e in enumerate((*C.SPEC[h]["eras"], "GAP", "HO"))}
LATER_PROXY = {"L": ("2026-01-01", "2026-07-01")}     # 2026 H1 releases: the later read's proxy design (6 CPI + 6 NFP)


def tables(syms=C.FUTURES) -> dict:
    return {s: DA.table(s) for s in syms}


# =========================================================================================================== (a) RB-1
def part_a() -> dict:
    from ai_trader.research.fomcx import common as FC
    from ai_trader.research.fomcx import data as FD
    from ai_trader.research.fomcx import design as FDE
    from ai_trader.research.fomcx import stats as FS
    from ai_trader.research.tflong import common as LC

    res = json.loads((FC.OUT / "res_fomcx.json").read_text(encoding="utf-8"))["MEC-FOMCDAY-ETF"]
    out: dict = {"checks": {}, "fomcx": {}}
    rows = {s: FD.etf_rows(s) for s in FC.ETFS}
    pp = FDE.etf_pairs(rows_cache=rows)["pairs"]
    for e in ("E1", "E2", "GAP", "HO"):
        q = FDE.by_seg(pp, e)
        r = FS.ratio_rule(q, FC.Q_H0, None, FC.N_BOOT, FC.SEED + 11, with_glm=False)
        ref = res["primary"][e]
        diff = max(abs(r[k] - ref[k]) for k in ("rr", "lb95", "ub95"))
        out["fomcx"][f"pooled_{e}"] = {"rr": r["rr"], "lb95": r["lb95"], "ub95": r["ub95"], "events": r["events"], "ref_rr": ref["rr"],
                                       "ref_events": ref["events"], "absdiff": diff}
        out["checks"][f"fomcx_etf_pooled_{e}_exact"] = diff < 1e-12 and r["events"] == ref["events"]
        for s in ("IVV", "QQQ"):
            qs = [p for p in q if p["inst"] == s]
            rs = FS.ratio_rule(qs, FC.Q_H0, None, 2000, FC.SEED + 14, with_glm=False)
            refs = res["arms"][f"only_{s}"][e]
            d = max(abs(rs[k] - refs[k]) for k in ("rr", "lb95", "ub95"))
            out["fomcx"][f"only_{s}_{e}"] = {"rr": rs["rr"], "ref_rr": refs["rr"], "absdiff": d}
            out["checks"][f"fomcx_etf_only_{s}_{e}_exact"] = d < 1e-12
        # the IVV + QQQ pooled era ratio with FOMCX's matching (new rows of a seen metric), and this programme's estimator on them
        q2 = [p for p in q if p["inst"] in ("IVV", "QQQ")]
        r2 = FS.ratio_rule(q2, FC.Q_H0, None, FC.N_BOOT, FC.SEED + 11, with_glm=False)
        A, B, _ = ST.blocks(q2, key=lambda x: x)
        mine = float(A.sum() / B.sum())
        out["fomcx"][f"ivv_qqq_{e}"] = {"rr": r2["rr"], "lb95": r2["lb95"], "ub95": r2["ub95"], "events": r2["events"], "pairs": r2["pairs"],
                                        "relfut_estimator_rr": mine}
        out["checks"][f"relfut_estimator_equals_fomcx_ivv_qqq_{e}"] = abs(mine - r2["rr"]) < 1e-12
    # this programme's matching reproduces FOMCX's baseline lists on the IVV / QQQ pairs
    fomc, every_et, _, _ = FC.calendar()
    fdates = {d for d, _ in fomc}
    bad, n = [], 0
    for s in ("IVV", "QQQ"):
        rec = {r["ds"]: r for r in rows[s].iter_rows(named=True)}

        def usable(x: str, rec=rec) -> bool:
            r = rec.get(x)
            return (r is not None and not r["early"] and r["oc"] is not None and r["sc_oc"] is not None and np.isfinite(r["oc"])
                    and np.isfinite(r["sc_oc"]) and r["sc_oc"] > 0)

        for p in pp:
            if p["inst"] != s:
                continue
            n += 1
            mine = C.prev_same_weekday(p["event"], usable, every_et | fdates, FC.ETF_NBASE, FC.ETF_MAX_BACK)
            if mine != p["base"]:
                bad.append({"event": p["event"], "inst": s})
    out["matching"] = {"pairs_compared": n, "mismatch": bad[:10], "n_mismatch": len(bad)}
    out["checks"]["relfut_matching_equals_fomcx"] = n > 0 and not bad
    # this calendar equals FOMCX's (FOMC dates, every_et)
    by_kind, every = C.calendar()
    out["checks"]["calendar_fomc_equals_fomcx"] = by_kind["fomc"] == sorted(fdates)
    out["checks"]["calendar_every_et_equals_fomcx"] = every == every_et
    out["nyse_calendar_last_year"] = max(LC.HOLIDAYS)[:4]
    C.save("premise_a.json", out)
    C.log("a", {k: v for k, v in out["checks"].items() if not v} or "all pass")
    C.log("a ivv_qqq", {e: round(out["fomcx"][f"ivv_qqq_{e}"]["rr"], 4) for e in ("E1", "E2", "GAP", "HO")},
          "pooled", {e: round(out["fomcx"][f"pooled_{e}"]["rr"], 4) for e in ("E1", "E2", "GAP", "HO")})
    return out


# =========================================================================================================== (b) counts
def settle_check() -> dict:
    """ES_F daily close (cotx/raw) vs the closes of the ext 1h bars opening 12:00 .. 16:00 ET on the same ET date (2024-08 ..):
    median |difference| in ticks (0.25) and the share within 2 ticks. The bar opening 15:00 ET closes at 16:00 ET, the CME equity
    settlement time (15:00 CT)."""
    from ai_trader.research.tfsessx import common as TC
    from ai_trader.research.tfsessx import data as TD

    d = TD.raw("ES_F")
    t = d["t"].to_numpy().astype(np.int64)
    hr, mi, _, ds = TC.ny_parts(t)
    cl = d["close"].to_numpy()
    bar = {}
    for i in range(len(t)):
        if mi[i] == 0 and 12 <= hr[i] <= 16:
            bar[(str(ds[i]), int(hr[i]))] = float(cl[i])
    f = DA.read_file("ES_F")
    daily = {k: float(v) for k, v in zip(f["ds"].to_list(), f["close"].to_numpy(), strict=True)}
    out = {}
    for h in (12, 13, 14, 15, 16):
        ks = [k for (k, hh) in bar if hh == h and k in daily and k < C.FILE_END]
        dif = np.array([abs(daily[k] - bar[(k, h)]) / 0.25 for k in ks])
        out[f"bar_{h}00_ET"] = {"days": len(ks), "median_ticks": float(np.median(dif)) if len(ks) else None,
                                "share_within_2_ticks": float(np.mean(dif <= 2 + 1e-9)) if len(ks) else None}
    return out


def part_b() -> dict:
    by_kind, every = C.calendar()
    import polars as pl

    from ai_trader.research.tflong import common as LC

    out: dict = {"checks": {}}
    ev = pl.read_parquet(C.EVENTS)
    times = {}
    for k in ("cpi", "nfp", "fomc"):
        f = ev.filter(pl.col("kind") == k)
        times[k] = sorted({t.astimezone(C.NY).strftime("%H:%M") for t in f["scheduled_ts"].to_list()})
        out["checks"][f"{k}_schedule_known_before_release"] = len(by_kind[k]) == f.height
    out["release_times_et"] = times
    out["checks"]["cpi_nfp_at_08_30_fomc_at_14_00"] = times == {"cpi": ["08:30"], "nfp": ["08:30"], "fomc": ["14:00"]}
    eras_k = {"cpi": C.REL_ERAS, "nfp": C.REL_ERAS, "fomc": C.FOMC_ERAS}
    cal_counts, non_nyse, early = {}, {}, {}
    for k in ("cpi", "nfp", "fomc"):
        cc: dict = {}
        for d in by_kind[k]:
            e = C.era_of(d, eras_k[k])
            if e is not None and LC.nyse_day(d):
                cc[e] = cc.get(e, 0) + 1
        cal_counts[k] = cc
        non_nyse[k] = [d for d in by_kind[k] if d < "2027-01-01" and not LC.nyse_day(d)]
        early[k] = [d for d in by_kind[k] if d in LC.EARLY]
    out["calendar"] = {"counts_nyse_days": cal_counts, "ideation_counts": IDEATION_COUNTS, "non_nyse_release_days": non_nyse,
                       "early_close_release_days": early,
                       "cpi_and_fomc_same_day": sorted(set(by_kind["cpi"]) & set(by_kind["fomc"])),
                       "nfp_and_fomc_same_day": sorted(set(by_kind["nfp"]) & set(by_kind["fomc"])),
                       "cpi_and_nfp_same_day": sorted(set(by_kind["cpi"]) & set(by_kind["nfp"])),
                       "fomc_first": by_kind["fomc"][0], "cpi_first": by_kind["cpi"][0], "nfp_first": by_kind["nfp"][0],
                       "releases_2025_09_2026_01": {k: [d for d in by_kind[k] if "2025-09" <= d < "2026-02"] for k in ("cpi", "nfp")}}
    # the ideation's FOMC counts (25 / 24 / 20 / 8 / 4) include the unscheduled statements whose ET date is an NYSE day
    # (2019-10-04 17:00 ET, after that day's bar; 2020-03-03 10:00 ET); the registered primary uses scheduled statements only
    ue = pl.read_parquet(C.EVENTS).filter(pl.col("kind") == "fomc_unscheduled")
    uns = sorted(C.et_date(t) for t in ue["scheduled_ts"].to_list())
    fomc_plus = dict(cal_counts["fomc"])
    for d in uns:
        e = C.era_of(d, C.FOMC_ERAS)
        if e is not None and LC.nyse_day(d):
            fomc_plus[e] = fomc_plus.get(e, 0) + 1
    out["calendar"]["unscheduled_et"] = uns
    out["calendar"]["unscheduled_bars_arm"] = C.unscheduled_bars()
    out["calendar"]["fomc_counts_with_unscheduled_on_nyse_days"] = fomc_plus
    out["checks"]["cpi_nfp_counts_eq_ideation"] = all(cal_counts[k].get(e, 0) == n for k in ("cpi", "nfp") for e, n in IDEATION_COUNTS[k].items())
    out["checks"]["fomc_counts_eq_ideation_with_unscheduled"] = all(fomc_plus.get(e, 0) == n for e, n in IDEATION_COUNTS["fomc"].items())
    # per-file QA and zero returns
    tabs = tables()
    tabs.update({s: DA.table(s) for s in C.CASH_BONDS})
    q = {s: DA.qa(s) for s in (*C.FUTURES, *C.CASH_BONDS)}
    for s in q:
        q[s]["zero_returns_since_2016"] = sum(1 for k, (r, _) in tabs[s].items() if k >= "2016-01-01" and r == 0.0)
    out["files"] = q
    out["checks"]["futures_last_row_is_2026_12_22"] = all(q[s]["last"] == C.FILE_END for s in C.FUTURES)
    out["checks"]["futures_last_valid_2026_12_21"] = all(q[s]["last_valid"] == "2026-12-21" for s in C.FUTURES)
    out["checks"]["futures_valid_before_2018"] = all(q[s]["first_valid"] < "2018-01-01" for s in C.FUTURES)
    # design counts per id and era (no event-day value)
    des: dict = {}
    for h in C.IDS:
        sp = C.SPEC[h]
        r = DE.pairs(sp["insts"], sp["kinds"], sp["eras"], with_event=False, tables=tabs)
        des[h] = {"counts": DE.counts(r["pairs"]), "missing": r["missing"]}
        for k in sp["kinds"]:
            evk = set(by_kind[k])
            rk = [p for p in r["pairs"] if p["event"] in evk]
            des[h][f"counts_{k}"] = DE.counts(rk)
    r = DE.pairs(C.CASH_BONDS, ("cpi", "nfp"), C.REL_ERAS, with_event=False, tables=tabs)
    des["arm_TLT_IEF"] = {"counts": DE.counts(r["pairs"]), "missing": r["missing"]}
    r = DE.pairs(C.ENERGY, ("cpi", "nfp"), C.REL_ERAS, with_event=False, tables=tabs)
    des["arm_CL"] = {"counts": DE.counts(r["pairs"]), "missing": r["missing"]}
    out["design"] = des
    zn = des["MEC-RELDAY-ZN"]["counts"]
    out["checks"]["zn_events_eq_ideation_70_59"] = [zn["E1"]["events"], zn["E2"]["events"]] == [70, 59]
    out["checks"]["every_id_has_events_in_every_is_era"] = all(des[h]["counts"].get(e, {}).get("events", 0) >= 15
                                                               for h in C.IDS for e in C.SPEC[h]["eras"])
    out["checks"]["every_id_has_ho_events"] = all(des[h]["counts"].get("HO", {}).get("events", 0) >= 4 for h in C.IDS)
    # roll-confirmed days (cotx_data.clean_returns) and which fall on event dates (dates only)
    rolls = {s: DA.roll_dates(s) for s in C.FUTURES}
    rel = set(by_kind["cpi"]) | set(by_kind["nfp"])
    fo = set(by_kind["fomc"])
    out["roll"] = {s: {"since_2016": sum(1 for d in v if d >= "2016-01-01"), "on_cpi_nfp": sorted(d for d in v if d in rel),
                       "on_fomc": sorted(d for d in v if d in fo and d >= "2017-01-01")} for s, v in rolls.items()}
    # settle-time check and documented settlement times
    out["settle_check_es"] = settle_check()
    out["settle_et_documented"] = C.SETTLE_ET
    sc = out["settle_check_es"]
    best = min(sc, key=lambda k: sc[k]["median_ticks"])
    out["checks"]["es_daily_close_is_the_16_00_et_settlement"] = best == "bar_1500_ET" and sc[best]["median_ticks"] <= 8
    # ledger family
    out["ledger_family"] = {"DESKAUD": C.ledger_family("DESKAUD")}
    out["checks"]["ledger_family_DESKAUD_FORECAST"] = out["ledger_family"]["DESKAUD"] == "FORECAST"
    reg = C.origin_registry()
    new = ("D-RELFUT-P", *C.IDS, "MEC-RELDAY-ZN-L")
    out["checks"]["ids_not_in_origin_registry"] = not [h for h in new if h in reg]
    # the later read's reader uses the registered table builder unchanged (implementation equality on today's files)
    from . import later as LA

    out["checks"]["later_tables_equal_primary"] = all(LA.tables_later((s,))[s] == tabs[s] for s in C.RATES)
    C.save("premise_b.json", out)
    C.log("b", {k: v for k, v in out["checks"].items() if not v} or "all pass")
    C.log("b counts", cal_counts)
    return out


# =========================================================================================================== (c) nulls, power
def part_c() -> dict:
    tabs = tables()
    out: dict = {"checks": {}, "reps_cal": C.REPS_CAL, "tol": TOL, "reps_boot_rule": REPS_BOOT_RULE, "n_boot_sim": NB_SIM}
    cal: dict = {}
    boot: dict = {}
    for h in C.IDS:
        sp = C.SPEC[h]
        pp = DE.pairs(sp["insts"], sp["kinds"], sp["eras"], with_event=False, tables=tabs)["pairs"]
        cal[h] = {}
        boot[h] = {}
        for e in (*sp["eras"], "GAP", "HO"):
            q = DE.by_seg(pp, e)
            thr = ST.thresholds(q, SEEDS[(h, e)])
            cal[h][e] = {"thr": thr, "oc": ST.oc(q, thr, EFFECTS, SEEDS[(h, e)])}
            if e != "GAP":
                boot[h][e] = {f"x{k}": ST.null_boot_rule(q, REPS_BOOT_RULE, k, NB_SIM, SEEDS[(h, e)] + 500 + int(10 * k)) for k in (1.0, 1.5)}
        C.log("c", h, {e: (round(cal[h][e]["thr"]["pass_q95"], 3), round(cal[h][e]["oc"]["x1.5"]["pass"], 3), round(cal[h][e]["oc"]["x2.0"]["pass"], 3))
                       for e in cal[h]})
    out["calibrated"] = cal
    out["bootstrap_rule_on_null"] = boot
    for h in C.IDS:
        for e in (*C.SPEC[h]["eras"], "HO"):
            o = cal[h][e]["oc"]
            out["checks"][f"{h}_{e}_cal_null_pass_le_5pct"] = o["x1.0"]["pass"] <= TOL
            out["checks"][f"{h}_{e}_cal_null_fail_le_5pct"] = o["x1.0"]["fail"] <= TOL
            out["checks"][f"{h}_{e}_power_increases"] = o["x3.0"]["pass"] > o["x2.0"]["pass"] > o["x1.3"]["pass"]
        out["checks"][f"{h}_inject_2_recovered_is"] = all(0.8 <= cal[h][e]["oc"]["x2.0"]["mean"] / 2.0 <= 1.25 for e in C.SPEC[h]["eras"])
        out["checks"][f"{h}_null_centred_is"] = all(0.8 <= cal[h][e]["oc"]["x1.0"]["mean"] <= 1.25 for e in C.SPEC[h]["eras"])
    # IP-1 power at the pre-stated effects and at RR 2
    pw: dict = {}
    for h in C.IDS:
        eff = C.EFFECT[h]
        er = C.SPEC[h]["eras"]
        o = cal[h]
        p = {"pre_stated_effect": eff}
        for e in (*er, "HO"):
            for k in (1.3, 1.5, 2.0, 3.0):
                p[f"{e}_x{k}"] = o[e]["oc"][f"x{k}"]["pass"]
        for k in (1.3, 1.5, 2.0, 3.0):
            p[f"IS_joint_x{k}"] = float(np.prod([o[e]["oc"][f"x{k}"]["pass"] for e in er]))
        pw[h] = p
    # the later read's proxy design: 2026 H1 CPI / NFP on rates (12 releases)
    lp = DE.pairs(C.RATES, ("cpi", "nfp"), C.REL_ERAS, with_event=False, tables=tabs, extra_era=LATER_PROXY)["pairs"]
    thr_l = ST.thresholds(lp, S0 + 9000)
    oc_l = ST.oc(lp, thr_l, EFFECTS, S0 + 9000)
    out["later_proxy"] = {"counts": DE.counts(lp), "thr": thr_l, "oc": oc_l}
    out["checks"]["later_proxy_null_pass_le_5pct"] = oc_l["x1.0"]["pass"] <= TOL
    pw["MEC-RELDAY-ZN-L"] = {"proxy": "2026 H1 releases on rates", **{f"x{k}": oc_l[f"x{k}"]["pass"] for k in (1.3, 1.5, 2.0, 3.0)}}
    pw["later_read_needed_IP1"] = bool(pw["MEC-RELDAY-ZN"]["HO_x1.5"] < 0.5)
    out["power"] = pw
    out["registered_thresholds"] = {h: {e: cal[h][e]["thr"] for e in cal[h]} for h in C.IDS}
    C.save("premise_c.json", out)
    C.log("c", {k: v for k, v in out["checks"].items() if not v} or "all pass")
    C.log("power", pw)
    return out


# =========================================================================================================== assemble
def pins() -> dict:
    from ai_trader.research import cotx_data as CD
    from ai_trader.research.fomcx import stats as FS
    from ai_trader.research.tflong import common as LC

    from . import later as LA
    from . import run as RU

    fns = {"data.day_table": DA.day_table, "data.read_file": DA.read_file, "data.table": DA.table, "data.values": DA.values,
           "data.roll_dates": DA.roll_dates, "data.prev_nyse": DA.prev_nyse, "data.next_nyse": DA.next_nyse, "design.pairs": DE.pairs,
           "stats.blocks": ST.blocks, "stats.ratio_rule": ST.ratio_rule, "stats.thresholds": ST.thresholds, "stats.calibrated": ST.calibrated,
           "stats.oc": ST.oc, "common.calendar": C.calendar, "common.prev_same_weekday": C.prev_same_weekday, "common.era_of": C.era_of,
           "fomcx.stats.boot_ratio": FS.boot_ratio, "fomcx.stats.glm": FS.glm, "fomcx.stats.pseudo_options": FS.pseudo_options,
           "fomcx.stats.pseudo_ratio": FS.pseudo_ratio, "fomcx.stats.thresholds": FS.thresholds, "fomcx.stats.cal_flags": FS.cal_flags,
           "fomcx.stats.two_part": FS.two_part, "fomcx.stats.eras_is": FS.eras_is, "tflong.common.nyse_day": LC.nyse_day,
           "cotx_data.clean_returns": CD.clean_returns, "later.read": LA.read, "later.tables_later": LA.tables_later, "run.stats": RU.stats,
           "run.one": RU.one}
    consts = {k: getattr(C, k) for k in dir(C) if k.isupper() and k not in ("ROOT", "OUT", "CAP", "COTX", "EXT", "EVENTS", "NY")}
    return {"functions": {k: C.src_sha(f) for k, f in fns.items()},
            "constants": hashlib.sha256(json.dumps(C.jsonable(consts), sort_keys=True, default=str).encode()).hexdigest()}


def inputs() -> list[str]:
    syms = [*C.FUTURES, *C.CASH_BONDS, *sorted(set(C.PROXY.values()) - set(C.CASH_BONDS)), "IVV", "QQQ", "DIA", "IWM"]
    out = sorted({f"data/research/cotx/raw/{s}.parquet" for s in syms})
    return [*out, "data/research/news/events/events.parquet", "data/raw/ext/ES_F_1h.parquet", "data/research/fomcx/res_fomcx.json"]


def assemble() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in ("a", "b", "c")}
    checks = {f"{k}.{c}": v for k, p in parts.items() for c, v in p["checks"].items()}
    out = {"id": "D-RELFUT-P", "version": C.VERSION, "checks": checks, "all_pass": all(checks.values()),
           "sha256": {p: C.sha_file(C.ROOT / p) for p in inputs()}, "pins": pins(), "power": parts["c"]["power"],
           "thresholds": parts["c"]["registered_thresholds"], "seeds": {f"{h}|{e}": s for (h, e), s in SEEDS.items()},
           "counts": {h: parts["b"]["design"][h]["counts"] for h in C.IDS}}
    C.save("premise.json", out)
    C.log("assemble all_pass", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


if __name__ == "__main__":
    steps = sys.argv[1:] or ["a", "b", "c", "assemble"]
    for s in steps:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[s]()
