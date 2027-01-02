"""EUHOL premise D-EUHOL-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No European holiday's RV24, w1 or x is
read: coverage counts only value presence and matched counts; the null families read ordinary weekdays only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.euhol.premise [a b c e]
      -> data/research/euhol/premise.json (+ premise_a / _b / _c / _e.json)

a  calendar: the England-and-Wales rules (+ proclamations) reproduce the typed gov.uk list 2018-2027; the ideation's hand list
   reproduced (its pilot counts) and compared day by day with the registered union calendar (TARGET2 / UK / German, NYSE
   open); per segment the registered days with a usable RV24 (bn1h, >= 2 matched) and a usable w1; European days sitting in
   USHOL's and HOLOPT's matched sets (counts); days right after a NYSE holiday (counts).
b  RB-1: USHOL's stored era lr (E1, E2, E3) and HOLOPT's stored pooled IS lev and period means rebuilt from frozen code;
   ledger families TRAIT -> FORECAST and O6FOMC -> OPTIONS on origin's trials.yaml.
c  PS-1(d): per id the three null families (D, U, P), each single family's rule size on the other families' independent
   worlds, the most conservative lines and their sizes, power at injected effects, HO lines / power (1 day), the 2027 later
   reads' power from the 2026 ordinary days.
e  pins (sha256[:16] of inputs and code, LF bytes) and the later reads' pins.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, timedelta

import numpy as np

from . import common as C
from . import stats as S

EFF = {"MEC-EUHOL-CRY": (-0.10, -0.20, -0.30), "MEC-IEV-EUHOL": (-0.05, -0.10, -0.20)}
IDEATION_HAND = {"total": 54, "2018-20": 20, "E1": 10, "E2": 10, "E3": 13, "HO": 1}


def sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def sha_raw(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def hseg(d: date) -> str | None:
    if date(2018, 1, 1) <= d < date(2021, 1, 1):
        return "2018-20"
    return C.seg_of(d) if d < date(2026, 12, 22) else None


def values() -> dict:
    """{id: {date: value}} (European-day values are present but never read here)."""
    return {"MEC-EUHOL-CRY": C.rv24("BTCUSDT"), "MEC-IEV-EUHOL": C.rows(C.ROWS_BTC, "w1")}


def sets() -> tuple[dict, set, set, dict]:
    eu = C.eu_holidays()
    nyse = set(C.nyse_holidays())
    return eu, nyse, nyse | set(eu), C.release_calendar()


# ============================================================================ a
def part_a() -> dict:
    out: dict = {"checks": {}}
    # UK rules vs the typed published list
    uk = {}
    for y in range(2018, 2028):
        r, p, s = set(C.uk_rule_days(y)), set(C.uk_published(y)), set(C.uk_statutory(y))
        uk[y] = {"rules_eq_published": r == p, "statutory_only_missing": sorted(str(d) for d in p - s),
                 "statutory_only_extra": sorted(str(d) for d in s - p)}
    out["uk"] = uk
    out["checks"]["uk_rules_plus_proclamations_equal_published_2018_2027"] = all(v["rules_eq_published"] for v in uk.values())
    # TARGET2 / German sanity: six / nine days a year
    out["checks"]["target2_six_days_a_year"] = all(len(C.target2_days(y)) == 6 for y in range(2018, 2028))
    out["checks"]["germany_nine_days_a_year"] = all(len(C.de_days(y)) == 9 for y in range(2018, 2028))
    # the ideation's hand list and its pilot counts
    have = set(C.nyse_dates())
    hand = {d: n for d, n in C.hand_days(2018, 2026).items() if d <= C.QQQ_LAST}
    hand_open = {d: n for d, n in hand.items() if d in have}
    hand_closed = {d: n for d, n in hand.items() if d not in have}
    cnt = {k: sum(1 for d in hand_open if hseg(d) == k) for k in ("2018-20", "E1", "E2", "E3", "HO")}
    cnt["total"] = len(hand_open)
    out["hand"] = {"counts": cnt, "by_name": {n: sum(1 for v in hand_open.values() if v == n) for n in sorted(set(hand_open.values()))},
                   "on_nyse_closures": {str(d): n for d, n in hand_closed.items()}}
    out["checks"]["hand_list_reproduces_ideation_pilot_counts"] = all(cnt[k] == v for k, v in IDEATION_HAND.items())
    # the registered calendar vs the hand list
    eu, nyse, hol, cal = sets()
    reg = {d: v for d, v in eu.items()}
    added = {str(d): {"names": v["names"], "sources": v["sources"]} for d, v in reg.items() if d not in hand_open}
    removed = {str(d): hand_open[d] for d in hand_open if d not in reg}
    out["registered_vs_hand"] = {"added": added, "removed": removed}
    # every hand day that the published calendars do not hold must be explained (2020-05-04: the VE-day move)
    out["checks"]["hand_days_missing_from_published_only_2020_05_04"] = sorted(removed) == ["2020-05-04"]
    out["registered"] = {str(d): {"names": v["names"], "sources": v["sources"], "category": C.category(v), "seg": hseg(d),
                                  "after_nyse_holiday": _after_nyse(d, nyse)} for d, v in reg.items()}
    rc = {k: sum(1 for d in reg if hseg(d) == k) for k in ("2018-20", "E1", "E2", "E3", "HO")}
    out["registered_counts"] = rc
    out["registered_by_category_IS"] = {c: sum(1 for d, v in reg.items() if hseg(d) in ("E1", "E2", "E3") and C.category(v) == c)
                                        for c in ("both", "uk_only", "continental_only")}
    out["registered_after_nyse_holiday_IS"] = sum(1 for d in reg if hseg(d) in ("E1", "E2", "E3") and _after_nyse(d, nyse))
    out["checks"]["no_registered_day_is_a_nyse_holiday"] = not (set(reg) & nyse)
    out["checks"]["no_registered_day_after_qqq_last_row"] = max(reg) <= C.QQQ_LAST
    # coverage (value presence and matched counts only)
    V = values()
    cov = {}
    for hid, val in V.items():
        ev = S.diffs(sorted(reg), val, hol, cal, read_event=False)
        cov[hid] = {"usable": {s: sum(1 for e in ev if e["seg"] == s) for s in ("P2020", "E1", "E2", "E3", "HO")},
                    "mean_matched": float(np.mean([e["n_matched"] for e in ev])) if ev else None,
                    "present_not_usable": sorted(str(d) for d in reg if d in val and d not in {e["date"] for e in ev} and C.seg_of(d)),
                    "usable_days": [str(e["date"]) for e in ev]}
    out["coverage"] = cov
    out["checks"]["cry_every_IS_era_ge_3"] = all(cov["MEC-EUHOL-CRY"]["usable"][s] >= C.MIN_CELL for s in C.IS_SEGS_ID["MEC-EUHOL-CRY"])
    out["checks"]["iev_every_IS_period_ge_3"] = all(cov["MEC-IEV-EUHOL"]["usable"][s] >= C.MIN_CELL for s in C.IS_SEGS_ID["MEC-IEV-EUHOL"])
    # bn1h: every registered day since 2021 has a gap-free 24-bar UTC day (RV24 present)
    since = [d for d in reg if date(2021, 1, 1) <= d]
    out["bn1h_rv24_present"] = {"days": len(since), "present": sum(1 for d in since if d in V["MEC-EUHOL-CRY"])}
    out["checks"]["bn1h_rv24_on_every_registered_day_since_2021"] = out["bn1h_rv24_present"]["present"] == len(since)
    # European days inside USHOL's and HOLOPT's matched sets (the parents excluded NYSE holidays only)
    from ai_trader.research.ushol import data as UD

    def in_matched(val, days):
        slots = eu_slots = affected = 0
        for h in days:
            if h not in val:
                continue
            m = [x for x in UD.matched(h, nyse, cal, C.RULE) if x in val]
            if len(m) < 2:
                continue
            k = sum(1 for x in m if x in eu)
            slots += len(m)
            eu_slots += k
            affected += k > 0
        return {"matched_slots": slots, "european_slots": eu_slots, "holidays_with_a_european_matched_day": affected}

    ushol_days = [d for d in nyse if date(2021, 1, 1) <= d < date(2026, 12, 22)]
    holopt_days = [d for d in nyse if date(2020, 1, 1) <= d <= C.LAST_W1]
    out["european_days_in_parent_matched_sets"] = {"USHOL_rv24": in_matched(V["MEC-EUHOL-CRY"], ushol_days),
                                                  "HOLOPT_w1": in_matched(V["MEC-IEV-EUHOL"], holopt_days)}
    return out


def _after_nyse(d: date, nyse: set) -> bool:
    b = d - timedelta(days=1)
    while b.weekday() >= 5:
        b -= timedelta(days=1)
    return b in nyse


# ============================================================================ b
def part_b() -> dict:
    out: dict = {"checks": {}}
    from ai_trader.research.ushol import common as UC
    from ai_trader.research.ushol import data as UD
    from ai_trader.research.ushol import run as UR

    ur = json.loads(C.USHOL_RES.read_text(encoding="utf-8"))
    rule = ur["rule"]
    cal = UD.calendar()
    hol = set(UD.gap_holidays(date(2015, 1, 1)))
    rvb, _ = UD.rv_daily("BTCUSDT")
    by = {s: [d for d in hol if UC.era_of(d) == s] for s in UC.IS_ERAS}
    segs, _ = UR._segs(rvb, by, hol, cal, rule)
    got = {s: float(segs[s][0].mean()) for s in segs}
    want = {s: ur["MEC-USHOL-CRY"]["is"]["segments"][s]["lr"] for s in UC.IS_ERAS}
    out["ushol_era_lr"] = {s: {"got": got[s], "stored": want[s], "n": int(len(segs[s][0]))} for s in UC.IS_ERAS}
    out["checks"]["ushol_E1_E2_E3_lr_equal_1e-12"] = all(abs(got[s] - want[s]) < 1e-12 for s in UC.IS_ERAS)
    out["checks"]["ushol_rule_is_frozen"] = rule == C.RULE
    # HOLOPT pooled IS lev and period means (holopt.stats.diffs on OPTREL's rows, NYSE holidays only, as registered)
    from ai_trader.research.holopt import common as HC
    from ai_trader.research.holopt import stats as HS

    hr = json.loads(C.HOLOPT_RES.read_text(encoding="utf-8"))["MEC-IEV-USHOL"]["IS"]
    hl = HC.holidays()
    w1 = HC.rows(HC.ROWS_BTC, "w1")
    ev = HS.diffs([d for d in hl if HC.seg_of(d) in HC.IS_SEGS], w1, set(hl), HC.calendar())
    m = float(np.mean([e["x"] for e in ev]))
    cm = {s: float(np.mean([e["x"] for e in ev if e["seg"] == s])) for s in HC.IS_SEGS}
    out["holopt_pooled_lev"] = {"got": m, "stored": hr["mean"], "n": len(ev), "cells_got": cm, "cells_stored": hr["cell_means"]}
    out["checks"]["holopt_pooled_lev_equal_1e-12"] = abs(m - hr["mean"]) < 1e-12 and len(ev) == hr["n"]
    out["checks"]["holopt_period_means_equal_1e-12"] = all(abs(cm[s] - hr["cell_means"][s]) < 1e-12 for s in HC.IS_SEGS)
    # ledger families
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fams = {lab: family_of(lab, root=root) for lab in ("TRAIT", "O6FOMC")}
    out["ledger"] = {lab: {"family": f, "n_trials": n_trials(f, root=root)} for lab, f in fams.items()}
    out["ledger"]["PROGRAM"] = n_trials("PROGRAM", root=root)
    out["checks"]["ledger_TRAIT_is_FORECAST"] = fams["TRAIT"] == "FORECAST"
    out["checks"]["ledger_O6FOMC_is_OPTIONS"] = fams["O6FOMC"] == "OPTIONS"
    return out


# ============================================================================ c
def design(hid: str, val: dict, eu: dict, hol: set, cal: dict, seed: int) -> dict:
    start = date(2021, 1, 1) if hid == "MEC-EUHOL-CRY" else date(2020, 1, 1)
    end = date(2026, 12, 22) if hid == "MEC-EUHOL-CRY" else C.LAST_W1 + timedelta(days=1)
    xmap = S.ordinary_x(val, hol, cal, start, end)
    iss = C.IS_SEGS_ID[hid]
    out: dict = {"ordinary_days": len(xmap)}
    for part, segs in (("IS", iss), ("HO", ("HO",))):
        ev = S.diffs([d for d in sorted(eu) if C.seg_of(d) in segs], val, hol, cal, read_event=False)
        days = [e["date"] for e in ev]
        keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
        cnt = {s: sum(1 for k in keys if k[0] == s) for s in segs}
        fam, thr = S.family_lines(days, keys, segs, xmap, seed + (0 if part == "IS" else 50))
        r: dict = {"n": len(days), "cnt": cnt, "families": fam, "thr": thr}
        if part == "IS":
            W = S.eval_worlds(days, keys, segs, xmap, seed)
            r["single_family_sizes"] = {f"{lf}_lines_on_{wf}_worlds": S.rates(W[wf], fam[lf]["thr"], segs)
                                        for lf in ("D", "U", "P") for wf in ("D", "U", "P") if lf != wf}
            r["liberal_single_families"] = sorted({k.split("_")[0] for k, v in r["single_family_sizes"].items()
                                                   if v["pass_rate"] > 0.05 or v["contra_rate"] > 0.05})
            r["final_sizes"] = {wf: S.rates(W[wf], thr, segs) for wf in ("D", "U", "P")}
            r["power"] = {}
            for eff in EFF[hid]:
                We = S.eval_worlds(days, keys, segs, xmap, seed, delta=eff)
                r["power"][str(eff)] = {wf: S.rates(We[wf], thr, segs)["pass_rate"] for wf in ("D", "U", "P")}
        else:
            r["rule"] = "HO needs >= 3 days (holopt.stats.ho_rule); with fewer the clean_holdout verdict is inconclusive by construction"
            r["power"] = {str(eff): 0.0 for eff in EFF[hid]} if len(days) < C.MIN_CELL else None
        out[part] = r
    out["later_2027"] = later_power(hid, xmap)
    return out


def later_power(hid: str, xmap: dict) -> dict:
    """IP-1 for the 2027 read: the 2027 days' (weekday, month) keys drawn from 2026 ordinary days (D family; months m-1 .. m+1,
    then the weekday, where 2026 lacks the month), pass line q05 of the same draws."""
    from .later import days_2027

    d27 = days_2027()
    x26 = {d: x for d, x in xmap.items() if d.year == 2026}
    pool: dict = {}
    for d, x in x26.items():
        pool.setdefault((d.weekday(), d.month), []).append(x)

    def vals(wd, mo):
        v = list(pool.get((wd, mo), []))
        if len(v) < 4:
            for dm in (-1, 1):
                v += pool.get((wd, (mo - 1 + dm) % 12 + 1), [])
        if len(v) < 4:
            v = [x for (w, _), xs in pool.items() if w == wd for x in xs]
        return np.asarray(v, float)

    rng = np.random.default_rng((C.SEED, 777, len(hid)))
    tot = np.zeros(C.N_NULL)
    for d in d27:
        a = vals(d.weekday(), d.month)
        tot += a[rng.integers(0, len(a), size=C.N_NULL)]
    m = tot / len(d27)
    q05 = float(np.quantile(m, 0.05))
    return {"days": [str(d) for d in d27], "n": len(d27), "ordinary_2026": len(x26), "sd": float(np.std(m)), "q05": q05,
            "power": {str(e): float(np.mean((m + e < 0) & (m + e < q05))) for e in EFF[hid]}}


def part_c() -> dict:
    out: dict = {"checks": {}}
    eu, nyse, hol, cal = sets()
    V = values()
    for i, (hid, val) in enumerate(V.items()):
        C.log("design", hid)
        out[hid] = design(hid, val, eu, hol, cal, C.SEED + 100 * i)
    for hid in V:
        r = out[hid]["IS"]
        iss = C.IS_SEGS_ID[hid]
        for wf in ("D", "U", "P"):
            out["checks"][f"{hid}.final_size_pass_le_{C.SIZE_TOL}_on_{wf}"] = r["final_sizes"][wf]["pass_rate"] <= C.SIZE_TOL
            out["checks"][f"{hid}.final_size_contra_le_{C.SIZE_TOL}_on_{wf}"] = r["final_sizes"][wf]["contra_rate"] <= C.SIZE_TOL
        out["checks"][f"{hid}.every_IS_cell_ge_3"] = all(r["cnt"].get(s, 0) >= C.MIN_CELL for s in iss)
        out["checks"][f"{hid}.power_at_largest_effect_gt_0.5_on_P"] = r["power"][str(EFF[hid][-1])]["P"] > 0.5
    return out


# ============================================================================ e
def part_e() -> dict:
    from .later import pins_now

    C.save("pins_later.json", pins_now())
    files = ["src/ai_trader/research/euhol/common.py", "src/ai_trader/research/euhol/stats.py", "src/ai_trader/research/euhol/premise.py",
             "src/ai_trader/research/euhol/run.py", "src/ai_trader/research/euhol/later.py",
             "src/ai_trader/research/holopt/stats.py", "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/ushol/data.py",
             "src/ai_trader/research/deskxr/data.py", "src/ai_trader/research/signat/data.py", "src/ai_trader/research/holmm/data.py"]
    pins = {f: sha(C.ROOT / f) for f in files}
    pins |= {"optrel/days_BTC.parquet": sha_raw(C.ROWS_BTC), "cotx/raw/QQQ.parquet": sha_raw(C.ROOT / "data/research/cotx/raw/QQQ.parquet"),
             "news/events/events.parquet": sha_raw(C.ROOT / "data/research/news/events/events.parquet"),
             "ushol/res.json": sha_raw(C.USHOL_RES), "holopt/res.json": sha_raw(C.HOLOPT_RES)}
    return {"pins": pins, "checks": {"qqq_pin_matches_ideation": pins["cotx/raw/QQQ.parquet"] == "1283d21a4a8a2cf8",
                                     "optrel_rows_pin_matches_ideation": pins["optrel/days_BTC.parquet"] == "724e9f248ba41f96"}}


def assemble() -> dict:
    checks = {}
    for k in "abce":
        p = C.OUT / f"premise_{k}.json"
        if p.exists():
            checks |= {f"{k}.{n}": v for n, v in C.load(f"premise_{k}.json")["checks"].items()}
    pr = {"checks": checks, "all_pass": bool(checks) and all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values())}
    C.save("premise.json", pr)
    return pr


if __name__ == "__main__":
    parts = sys.argv[1:] or list("abce")
    for k in parts:
        if k == "assemble":
            continue
        C.log("part", k)
        C.save(f"premise_{k}.json", {"a": part_a, "b": part_b, "c": part_c, "e": part_e}[k]())
    print(json.dumps(assemble(), indent=1))
