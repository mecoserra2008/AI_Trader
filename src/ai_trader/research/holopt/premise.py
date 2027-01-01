"""HOLOPT premise D-HOLOPT-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No holiday's w1, lev, RV_08 or g is
read: coverage counts only `day`, `ok` and value presence; the null and the placebo worlds read ordinary weekdays only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holopt.premise [a b c e]
      -> data/research/holopt/premise.json (+ premise_a / _b / _c / _e.json)

a  coverage: the holiday list (QQQ gap vs USHOL's rule-based list since 2020; 12-22 artefact), per segment the holidays with an
   ok BTC w1 row, with >= 2 matched ok rows (w1; w2 with a D+2 expiry; RV_08 / w1; ETH w1), mean matched counts, fit source per
   holiday row (DCHK20 labels), fit on S(D, 07) share and RMSE of the holiday rows vs ordinary rows (descriptive).
b  RB-1: OPTREL's five BTC days re-priced from scratch (event + matched days with o6fomc.build.price_day on a fresh
   optw3.common.Ctx3("BTC") + fix_ext, stopping at O6F's LAST) equal OPTREL's lev; the priced w1 equal the stored rows; USHOL's
   stored era lr (E1, E2, E3) reproduced from frozen ushol code; ledger family O6FOMC -> OPTIONS on origin's trials.yaml.
c  PS-1(d): per id the spec's design null (weekday x month pseudo-holiday sets on real ordinary-day values) and the cluster-shift
   placebo worlds on the real design; the registered rule's size on the placebo worlds with the design-null lines; if it
   exceeds SIZE_TOL the lines become the more conservative of the two (decided here, before registration); power at injected
   effects (IP-1); HO lines and HO power.
e  pins (sha256[:16] of inputs and code, LF bytes).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date

import numpy as np
import polars as pl

from . import common as C
from . import stats as S

RB1_DAYS = ("2021-06-04", "2023-03-14", "2025-06-11", "2026-12-04", "2026-12-10")   # ETHOPT's five (NFP E1, CPI E2, CPI E3, NFP HO OPX, CPI HO SVIX)
EFF = {"MEC-IEV-USHOL": (-0.07, -0.10, -0.20), "MEC-HOLVRP-BTC": (-0.10, -0.30, -0.50)}


def sha(p) -> str:
    """Code files: sha256[:16] of the LF bytes."""
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def sha_raw(p) -> str:
    """Data files: sha256[:16] of the raw bytes."""
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def values() -> dict:
    """{id: {date: value}} for the ordinary-day / coverage reads (the holiday values are present but never read here)."""
    w1 = C.rows(C.ROWS_BTC, "w1")
    rv = C.rv08("BTCUSDT")
    ratio = {d: rv[d] / w1[d] for d in w1 if d in rv}
    return {"MEC-IEV-USHOL": w1, "MEC-HOLVRP-BTC": ratio}


def w2_rows(path=C.ROWS_BTC) -> dict:
    """w2 where the second expiry is D+2 (the D+2 arm)."""
    from datetime import timedelta

    out = {}
    for d, r in C.row_table(path).items():
        if r.get("ok") and d <= C.LAST and r.get("e2") == d + timedelta(days=2) and C.finite(r.get("w2")) and r["w2"] > 0:
            out[d] = float(r["w2"])
    return out


# ============================================================================ a
def part_a() -> dict:
    from ai_trader.research.ushol import data as UD

    out: dict = {"checks": {}}
    hol = C.holidays()
    hs = set(hol)
    hand = UD.hand_holidays(2020, 2026)
    gap20 = [d for d in hol if date(2020, 1, 1) <= d <= date(2026, 12, 21)]
    hand20 = [d for d in hand if date(2020, 1, 1) <= d <= date(2026, 12, 21) and d.weekday() < 5]
    out["gap_vs_hand_2020_2026"] = {"gap": len(gap20), "hand": len(hand20), "gap_not_hand": sorted(str(d) for d in set(gap20) - set(hand20)),
                                    "hand_not_gap": sorted(str(d) for d in set(hand20) - set(gap20))}
    out["artefact_2026_12_22_in_list"] = C.ARTEFACT in hs
    cal = C.calendar()
    tab = C.row_table(C.ROWS_BTC)
    w1 = C.rows(C.ROWS_BTC, "w1")
    rv = C.rv08("BTCUSDT")
    ratio = {d: rv[d] / w1[d] for d in w1 if d in rv}
    w2 = w2_rows()
    eth = C.rows(C.ROWS_ETH, "w1")
    series = {"w1": w1, "w2_d2": w2, "rv08_over_w1": ratio, "eth_w1": eth}
    cov: dict = {}
    for s in C.SEGS:
        hd = [d for d in hol if C.seg_of(d) == s]
        c = {"holidays": len(hd), "ok_w1_row": sum(1 for d in hd if d in w1)}
        for nm, val in series.items():
            ev = S.diffs(hd, val, hs, cal, read_event=False)
            c[f"usable_{nm}"] = len(ev)
            c[f"matched_mean_{nm}"] = float(np.mean([e["n_matched"] for e in ev])) if ev else None
        c["src"] = {}
        for d in hd:
            if d in w1:
                c["src"][C.src_label(d)] = c["src"].get(C.src_label(d), 0) + 1
        hr = [tab[d] for d in hd if d in w1]
        c["holiday_rows_fit_same_day_hh7"] = float(np.mean([(r["fit_day"] == r["day"]) and r["fit_hh"] == 7 for r in hr])) if hr else None
        c["holiday_rows_rmse_median"] = float(np.median([r["rmse"] for r in hr])) if hr else None
        c["holiday_rows_n_strikes_median"] = float(np.median([r["n_strikes"] for r in hr])) if hr else None
        od = [r for d, r in tab.items() if C.seg_of(d) == s and d in w1 and d not in hs and d.weekday() < 5]
        c["ordinary_rows_rmse_median"] = float(np.median([r["rmse"] for r in od])) if od else None
        c["ordinary_rows_fit_same_day_hh7"] = float(np.mean([(r["fit_day"] == r["day"]) and r["fit_hh"] == 7 for r in od])) if od else None
        c["ordinary_weekdays_ok"] = len(od)
        cov[s] = c
    out["coverage"] = cov
    out["usable_days"] = {nm: {s: [str(e["date"]) for e in S.diffs([d for d in hol if C.seg_of(d) == s], val, hs, cal, read_event=False)]
                               for s in C.SEGS} for nm, val in series.items()}
    out["rv08_first"] = str(min(rv)) if rv else None
    # the RMSE-filter arm's cut (fixed here): IS q90 of every ok row's RMSE, n_strikes >= 5
    ok = [r for d, r in tab.items() if d in w1 and d < C.CUT]
    out["rmse_cut_IS_q90"] = float(np.quantile([r["rmse"] for r in ok], 0.9))
    u = cov
    out["checks"]["holiday_list_equals_rule_based_2020_2026"] = not out["gap_vs_hand_2020_2026"]["gap_not_hand"] and not out["gap_vs_hand_2020_2026"]["hand_not_gap"]
    out["checks"]["artefact_excluded"] = not out["artefact_2026_12_22_in_list"]
    out["checks"]["usable_w1_ge_3_every_IS_period_and_HO"] = all(u[s]["usable_w1"] >= C.MIN_CELL for s in C.SEGS)
    out["checks"]["usable_w1_IS_total_ge_55"] = sum(u[s]["usable_w1"] for s in C.IS_SEGS) >= 55
    out["checks"]["usable_ratio_ge_3_E1_E2_E3_HO"] = all(u[s]["usable_rv08_over_w1"] >= C.MIN_CELL for s in ("E1", "E2", "E3", "HO"))
    return out


# ============================================================================ b
def part_b() -> dict:
    from datetime import timedelta  # noqa: F401

    from ai_trader.research.o6fomc import build as OB
    from ai_trader.research.optrel import common as OC
    from ai_trader.research.optw3 import common as CM

    out: dict = {"checks": {}}
    res = json.loads(C.OPTREL_RES.read_text(encoding="utf-8"))
    ref = {(k, x["event"]): x["lev"] for hid, k in OC.KINDS.items() for x in res[hid]["per_event"]}
    ocal = OC.calendar()
    stored = C.row_table(C.ROWS_BTC)
    ctx = CM.Ctx3("BTC")
    OB.fix_ext(ctx)
    five, wdiff = {}, []
    for ds in RB1_DAYS:
        D = date.fromisoformat(ds)
        kind = "nfp" if D in ocal["nfp"] else "cpi"
        days = [x for x in [D] + OC.matched(D, ocal) if x <= OB.LAST]
        fresh = {}
        for x in days:
            pr = OB.price_day(ctx, x)
            if pr is not None and pr.get("ok") and C.finite(pr.get("w1")) and pr["w1"] > 0:
                fresh[x] = pr
                sw = stored.get(x, {}).get("w1")
                if C.finite(sw) and sw > 0:
                    wdiff.append(abs(np.log(pr["w1"]) - np.log(sw)))
        cal1 = dict(ocal)
        cal1[kind] = [D]
        ev = OC.events(kind, fresh, cal1)["events"]
        lev = ev[0]["lev"] if ev else None
        r = ref.get((kind, ds))
        five[ds] = {"kind": kind, "lev_fresh": lev, "lev_optrel": r, "abs_diff": abs(lev - r) if lev is not None and r is not None else None,
                    "n_matched": len(ev[0]["wm"]) if ev else 0, "src_dchk20": C.src_label(D)}
    del ctx
    out["optrel_five_days"] = five
    out["priced_w1_vs_stored_max_abs_log_diff"] = float(max(wdiff)) if wdiff else None
    out["priced_w1_n"] = len(wdiff)
    out["checks"]["optrel_five_days_lev_equal_1e-9"] = all(v["abs_diff"] is not None and v["abs_diff"] < 1e-9 for v in five.values())
    out["checks"]["priced_w1_equal_stored_1e-9"] = bool(wdiff) and max(wdiff) < 1e-9
    # USHOL era lr from frozen code (ushol.run._segs on ushol.data.rv_daily, USHOL's holiday list and registered rule)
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
    out["ushol_rule"] = rule
    out["checks"]["ushol_E1_E2_E3_lr_equal_1e-12"] = all(abs(got[s] - want[s]) < 1e-12 for s in UC.IS_ERAS)
    out["checks"]["registered_matched_rule_is_frozen"] = rule == C.RULE
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    out["ledger"] = {"label": C.FAMILY, "family": fam, "n_trials_family": n_trials(fam, root=root), "n_trials_program": n_trials("PROGRAM", root=root)}
    out["checks"]["ledger_family_O6FOMC_is_OPTIONS"] = fam == "OPTIONS"
    return out


# ============================================================================ c
def design(hid: str, val: dict, hol: list, cal: dict, seed: int) -> dict:
    hs = set(hol)
    xmap = C_ORD[hid] if hid in C_ORD else None
    if xmap is None:
        xmap = S.ordinary_x(val, hs, cal, date(2020, 1, 1), C.LAST)
        C_ORD[hid] = xmap
    pool = S.null_pool(xmap)
    out: dict = {"ordinary_days": len(xmap)}
    iss = C.IS_SEGS_ID[hid]
    for part, segs in (("IS", iss), ("HO", ("HO",))):
        ev = S.diffs([d for d in hol if C.seg_of(d) in segs], val, hs, cal, read_event=False)
        days = [e["date"] for e in ev]
        keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
        cnt = {s: sum(1 for e in ev if e["seg"] == s) for s in segs}
        nd = S.null_draws(keys, pool, C.N_NULL, (seed, 1))
        nd2 = S.null_draws(keys, pool, C.N_NULL, (seed, 2))     # independent stream: size of the iid rule on iid worlds
        per = {s: S.null_draws([k for k in keys if k[0] == s], pool, C.N_NULL, (seed, 3, i)) for i, s in enumerate(segs) if cnt[s]}
        thr_iid = S.thresholds(nd, per)
        pw = S.placebo_worlds(days, xmap, C.N_PLACEBO, (seed, 4))
        thr_pl = S.thresholds(pw["pooled"], pw["per"])
        r: dict = {"n": len(days), "cnt": cnt, "thr_iid": thr_iid, "thr_placebo": thr_pl,
                   "placebo_meta": {k: pw[k] for k in ("n", "clusters", "clusters_used", "dropped_days")},
                   "sd_iid": float(np.std(nd)), "sd_placebo": float(np.std(pw["pooled"])),
                   "key_sizes_min": int(min(len(S.key_values(k, pool)) for k in keys)) if keys else 0}
        if part == "IS":
            iid_w = {"pooled": nd2, "per": {s: S.null_draws([k for k in keys if k[0] == s], pool, C.N_NULL, (seed, 5, i)) for i, s in enumerate(segs) if cnt[s]}, "cnt": cnt}
            r["size_iid_on_iid"] = S.rule_rates(iid_w, thr_iid, iss)
            r["size_iid_on_placebo"] = S.rule_rates(pw, thr_iid, iss)
            liberal = r["size_iid_on_placebo"]["pass_rate"] > C.SIZE_TOL or r["size_iid_on_placebo"]["contra_rate"] > C.SIZE_TOL
            thr = S.widen(thr_iid, thr_pl) if liberal else thr_iid
            r["liberal_iid"] = bool(liberal)
            r["thr"] = thr
            r["size_final_on_placebo"] = S.rule_rates(pw, thr, iss)
            r["size_final_on_iid"] = S.rule_rates(iid_w, thr, iss)
            r["power"] = {}
            for eff in EFF[hid]:
                pe = S.placebo_worlds(days, xmap, C.N_PLACEBO, (seed, 4), delta=eff)
                ie = {"pooled": nd2 + eff, "per": {s: v + eff for s, v in iid_w["per"].items()}, "cnt": cnt}
                r["power"][str(eff)] = {"placebo": S.rule_rates(pe, thr, iss)["pass_rate"], "iid": S.rule_rates(ie, thr, iss)["pass_rate"]}
        else:
            q05 = min(thr_iid["pass_q05"], thr_pl["pass_q05"])
            q95 = max(thr_iid["contra_q95"], thr_pl["contra_q95"])
            r["thr"] = {"q05": q05, "q95": q95, "rule": "the more conservative of the design null and the placebo (3 holidays)"}
            r["size_on_placebo"] = float(np.mean((pw["pooled"] < 0) & (pw["pooled"] < q05)))
            r["power"] = {str(eff): float(np.mean((pw["pooled"] + eff < 0) & (pw["pooled"] + eff < q05))) for eff in EFF[hid]}
        out[part] = r
    return out


C_ORD: dict = {}


def part_c() -> dict:
    out: dict = {"checks": {}}
    hol = C.holidays()
    cal = C.calendar()
    V = values()
    for i, (hid, val) in enumerate(V.items()):
        C.log("design", hid)
        out[hid] = design(hid, val, hol, cal, C.SEED + 100 * i)
    # arms' ordinary pools are computed in the run (no verdict weight)
    for hid in V:
        r = out[hid]["IS"]
        out["checks"][f"{hid}.final_size_pass_le_{C.SIZE_TOL}_placebo"] = r["size_final_on_placebo"]["pass_rate"] <= C.SIZE_TOL
        out["checks"][f"{hid}.final_size_contra_le_{C.SIZE_TOL}_placebo"] = r["size_final_on_placebo"]["contra_rate"] <= C.SIZE_TOL
        out["checks"][f"{hid}.every_IS_cell_ge_3"] = all(r["cnt"].get(s, 0) >= C.MIN_CELL for s in C.IS_SEGS_ID[hid])
        out["checks"][f"{hid}.power_at_largest_effect_gt_0.5"] = r["power"][str(EFF[hid][-1])]["placebo"] > 0.5   # catches a rule that cannot pass
    return out


# ============================================================================ e
def part_e() -> dict:
    from .later import pins_now

    C.save("pins_later.json", pins_now())
    files = ["src/ai_trader/research/holopt/later.py", "src/ai_trader/research/holopt/run.py", "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/holopt/stats.py", "src/ai_trader/research/holopt/premise.py",
             "src/ai_trader/research/ushol/data.py", "src/ai_trader/research/optrel/common.py", "src/ai_trader/research/o6fomc/build.py"]
    pins = {f: sha(C.ROOT / f) for f in files}
    pins |= {"optrel/days_BTC.parquet": sha_raw(C.ROWS_BTC), "ethopt/days_ETH.parquet": sha_raw(C.ROWS_ETH),
             "cotx/raw/QQQ.parquet": sha_raw(C.ROOT / "data/research/cotx/raw/QQQ.parquet"),
             "news/events/events.parquet": sha_raw(C.ROOT / "data/research/news/events/events.parquet"),
             "optrel/res.json": sha_raw(C.OPTREL_RES), "ushol/res.json": sha_raw(C.USHOL_RES)}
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
