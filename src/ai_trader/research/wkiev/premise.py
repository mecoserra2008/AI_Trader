"""WKIEV premise D-WKIEV-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No Saturday, Sunday or Friday lev and no
holiday lev is computed: coverage counts only `day`, `ok`, value presence and matched counts; the null and size checks run on
relabelled ordinary Tuesdays (and Thursdays) and on HOLOPT's cluster-shift placebo worlds of ordinary weekdays.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkiev.premise [a b c e]
      -> data/research/wkiev/premise.json (+ premise_a / _b / _c / _e.json)

a  coverage: per segment the Saturdays (and Sunday / Friday arms, relabel Tuesdays / Thursdays) with an ok BTC w1 row and
   >= 2 matched ok rows, mean matched counts, fit source per Saturday row (DCHK20 labels), RMSE of Saturday vs weekday rows,
   ETH Saturdays, holidays usable by HOLOPT's rule, Saturdays with bn1h RV_08.
b  RB-1: HOLOPT's pooled IS lev -0.160 and its four period means rebuilt from frozen holopt code on OPTREL's rows; OPTREL's stored
   per-event lev for every NFP and CPI day rebuilt from OPTREL's frozen events() on the stored rows (one day named); ledger family
   O6FOMC -> OPTIONS on origin's trials.yaml.
c  PS-1(d) / IP-1 on relabelled-Tuesday panels (ordinary Tuesdays as pseudo-Saturdays, same matched machinery): the level lines
   (families A, S, W, B = Thursday relabel), the trend lines (P, T, W) and the holiday-vs-Saturday lines (PL, S, W), each with
   the size of every single family and of the registered most-conservative rule on independent 26-week-block worlds, power at
   injected effects, HO lines' power.
e  pins (sha256[:16] of inputs and code, LF bytes).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date

import numpy as np

from . import common as C
from . import stats as S

EFF_LEVEL = (-0.05, -0.10, -0.20)
EFF_TREND = (-0.015, -0.03, -0.05)            # per year (the spec names -0.03)
EFF_HOLWK = (0.05, 0.10, 0.20)
BLOCK_CHECK = 26                              # size-check worlds: 26-week blocks (not one of the line families)


def sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def sha_raw(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def base():
    hol = set(C.holidays())
    cal = C.calendar()
    near = C.near_rel(cal)
    w1 = C.rows(C.ROWS_BTC, "w1")
    return hol, cal, near, w1


# ============================================================================ a
def part_a() -> dict:
    hol, cal, near, w1 = base()
    tab = C.row_table(C.ROWS_BTC)
    eth = C.rows(C.ROWS_ETH, "w1")
    rv = C.rv08("BTCUSDT")
    out: dict = {"checks": {}, "coverage": {}}
    sats = S.saturdays()
    for kind in ("sat", "sun", "fri", "tue", "thu"):
        ev = S.lev(S.anchors(kind, hol=hol, excl=C.rel_days(cal)), w1, hol, near, read_event=False)
        c = {}
        for s in C.SEGS:
            e = [x for x in ev if x["seg"] == s]
            c[s] = {"usable": len(e), "matched_mean": float(np.mean([x["n_matched"] for x in e])) if e else None}
        out["coverage"][kind] = c
    c = {}
    for s in C.SEGS:
        sd = [d for d in sats if C.seg_of(d) == s]
        okd = [d for d in sd if d in w1]
        src: dict = {}
        for d in okd:
            src[C.src_label(d)] = src.get(C.src_label(d), 0) + 1
        wk = [r for d, r in tab.items() if C.seg_of(d) == s and d in w1 and d.weekday() in (1, 2, 3)]
        c[s] = {"saturdays": len(sd), "ok_w1_row": len(okd), "src": src,
                "sat_rmse_median": float(np.median([tab[d]["rmse"] for d in okd])) if okd else None,
                "midweek_rmse_median": float(np.median([r["rmse"] for r in wk])) if wk else None,
                "sat_fit_same_day_hh7": float(np.mean([(tab[d]["fit_day"] == d) and tab[d]["fit_hh"] == 7 for d in okd])) if okd else None,
                "sat_with_rv08": sum(1 for d in okd if d in rv)}
    out["saturday_rows"] = c
    ev_eth = S.lev(S.anchors("sat", start=date(2024, 11, 21)), eth, hol, near, read_event=False)
    out["eth_usable"] = {s: sum(1 for x in ev_eth if x["seg"] == s) for s in ("E3", "HO")}
    from ai_trader.research.holopt import stats as HS

    hd = sorted(hol)
    out["holidays_usable"] = {s: len(HS.diffs([d for d in hd if C.seg_of(d) == s], w1, hol, cal, read_event=False)) for s in C.SEGS}
    # the RMSE-filter arm's cut (fixed here as HOLOPT's): IS q90 of every ok row's RMSE, n_strikes >= 5
    ok = [r for d, r in tab.items() if d in w1 and d < C.CUT]
    out["rmse_cut_IS_q90"] = float(np.quantile([r["rmse"] for r in ok], 0.9))
    sat = out["coverage"]["sat"]
    out["checks"]["sat_usable_ge_40_every_IS_period"] = all(sat[s]["usable"] >= 40 for s in C.IS_SEGS)
    out["checks"]["sat_usable_HO_ge_15"] = sat["HO"]["usable"] >= 15
    out["checks"]["holidays_usable_ge_3_every_IS_period"] = all(out["holidays_usable"][s] >= C.MIN_CELL for s in C.IS_SEGS)
    out["checks"]["tue_usable_ge_30_every_IS_period"] = all(out["coverage"]["tue"][s]["usable"] >= 30 for s in C.IS_SEGS)
    return out


# ============================================================================ b
def part_b() -> dict:
    from ai_trader.research.holopt import common as HC
    from ai_trader.research.holopt import stats as HS
    from ai_trader.research.optrel import common as OC

    out: dict = {"checks": {}}
    hres = json.loads(C.HOLOPT_RES.read_text(encoding="utf-8"))["MEC-IEV-USHOL"]["IS"]
    hol_l = HC.holidays()
    ev = HS.diffs([d for d in hol_l if HC.seg_of(d) in HC.IS_SEGS], HC.rows(HC.ROWS_BTC, "w1"), set(hol_l), HC.calendar())
    m = float(np.mean([e["x"] for e in ev]))
    cm = {s: float(np.mean([e["x"] for e in ev if e["seg"] == s])) for s in HC.IS_SEGS}
    out["holopt_pooled"] = {"got": m, "stored": hres["mean"], "n": len(ev), "cells_got": cm, "cells_stored": hres["cell_means"]}
    out["checks"]["holopt_pooled_lev_equal_1e-12"] = abs(m - hres["mean"]) < 1e-12 and len(ev) == hres["n"]
    out["checks"]["holopt_cells_equal_1e-12"] = all(abs(cm[s] - hres["cell_means"][s]) < 1e-12 for s in HC.IS_SEGS)
    out["checks"]["holopt_pooled_rounds_to_-0.160"] = round(m, 3) == -0.160
    ores = json.loads(C.OPTREL_RES.read_text(encoding="utf-8"))
    rows = OC.ok_rows(C.ROWS_BTC)
    ocal = OC.calendar()
    diffs, named = [], None
    for hid, kind in OC.KINDS.items():
        got = {str(e["event"]): e["lev"] for e in OC.events(kind, rows, ocal)["events"]}
        for x in ores[hid]["per_event"]:
            if x["event"] in got:
                diffs.append(abs(got[x["event"]] - x["lev"]))
                if x["event"] == "2025-06-11":
                    named = {"event": x["event"], "kind": kind, "got": got[x["event"]], "stored": x["lev"]}
        out[f"optrel_{kind}_n_stored"] = len(ores[hid]["per_event"])
        out[f"optrel_{kind}_n_rebuilt_matching"] = sum(1 for x in ores[hid]["per_event"] if x["event"] in got)
    out["optrel_named_day"] = named
    out["optrel_max_abs_diff"] = float(max(diffs)) if diffs else None
    out["checks"]["optrel_named_day_equal_1e-12"] = named is not None and abs(named["got"] - named["stored"]) < 1e-12
    out["checks"]["optrel_every_event_equal_1e-12"] = bool(diffs) and max(diffs) < 1e-12 and all(
        out[f"optrel_{k}_n_rebuilt_matching"] == out[f"optrel_{k}_n_stored"] for k in OC.KINDS.values())
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    out["ledger"] = {"label": C.FAMILY, "family": fam, "n_trials_family": n_trials(fam, root=root), "n_trials_program": n_trials("PROGRAM", root=root)}
    out["checks"]["ledger_family_O6FOMC_is_OPTIONS"] = fam == "OPTIONS"
    return out


# ============================================================================ c
def _panel(kind: str, val: dict, hol: set, near: set, segs, rel: set) -> dict:
    ev = S.lev(S.anchors(kind, hol=hol, excl=rel), val, hol, near)
    return S.cells(ev, segs)


def _demean(cm: dict) -> dict:
    return {s: {**v, "x": v["x"] - v["x"].mean()} for s, v in cm.items()}


def part_c() -> dict:
    hol, cal, near, w1 = base()
    rng = np.random.default_rng(C.SEED)
    out: dict = {"checks": {}}
    segs_all = C.IS_SEGS + ("HO",)
    tue = _demean(_panel("tue", w1, hol, near, segs_all, C.rel_days(cal)))      # planted zero: each cell's own mean removed
    thu = _demean(_panel("thu", w1, hol, near, segs_all, C.rel_days(cal)))
    n = {s: len(tue[s]["x"]) for s in segs_all}
    # ---------------------------------------------------------------- level (MEC-IEV-WKND) on the Tuesday panel
    lines = {s: S.level_lines(tue[s]["x"], rng, tue=thu[s]["x"]) for s in segs_all}
    pooled = S.pooled_lines({s: lines[s] for s in C.IS_SEGS}, {s: n[s] for s in C.IS_SEGS})
    # HO has ~20 rows: a 26-week block would cover the whole cell (every world the same mean); HO worlds use 4-week blocks
    worlds = {s: tue[s]["x"][S.mbb_idx(n[s], BLOCK_CHECK if s != "HO" else C.BLOCK_LEVEL, C.N_WORLD, rng)].mean(1) for s in segs_all}
    NW = sum(n[s] for s in C.IS_SEGS)
    pooled_w = sum(n[s] / NW * worlds[s] for s in C.IS_SEGS)
    lev_out: dict = {"n": n, "lines": S.strip(lines), "pooled": pooled, "single_family_size_lo": {}, "final_size": {}}
    for s in segs_all:
        lev_out["single_family_size_lo"][s] = {f: float(np.mean(worlds[s] < v[0])) for f, v in lines[s]["families"].items()}
        lev_out["final_size"][s] = float(np.mean((worlds[s] < 0) & (worlds[s] < lines[s]["lo"])))
    joint = np.ones(C.N_WORLD, bool)
    for s in C.IS_SEGS:
        joint &= (worlds[s] < 0) & (worlds[s] < lines[s]["lo"])
    lev_out["joint_pass_size"] = float(joint.mean())
    lev_out["pooled_contra_size"] = float(np.mean(pooled_w > pooled["hi"]))
    lev_out["pooled_single_family_contra"] = {f: float(np.mean(pooled_w > v[1])) for f, v in pooled["families"].items()}
    lev_out["power_joint"] = {}
    for eff in EFF_LEVEL:
        j = np.ones(C.N_WORLD, bool)
        for s in C.IS_SEGS:
            j &= (worlds[s] + eff < 0) & (worlds[s] + eff < lines[s]["lo"])
        lev_out["power_joint"][str(eff)] = float(j.mean())
    lev_out["power_ho"] = {str(eff): float(np.mean((worlds["HO"] + eff < 0) & (worlds["HO"] + eff < lines["HO"]["lo"]))) for eff in EFF_LEVEL}
    out["level"] = lev_out
    # ---------------------------------------------------------------- trend (MEC-IEV-WKTREND) on the Tuesday panel
    t = np.concatenate([tue[s]["t"] for s in C.IS_SEGS])
    x = np.concatenate([tue[s]["x"] for s in C.IS_SEGS])
    dates = [d for s in C.IS_SEGS for d in tue[s]["dates"]]
    tl = S.trend_lines(t, x, dates, {s: tue[s] for s in C.IS_SEGS}, rng)
    XW = S.trend_worlds({s: tue[s] for s in C.IS_SEGS}, C.N_WORLD, rng, block=BLOCK_CHECK)
    off = np.cumsum([0] + [n[s] for s in C.IS_SEGS])
    e1 = np.arange(off[1], off[2])
    e3 = np.arange(off[3], off[4])
    tr: dict = {"n": len(x), "lines": S.strip(tl), "size_final": S.trend_rates(t, XW, tl, (e1, e3)),
                "single_family_sizes": S.single_family_sizes(t, XW, tl), "power": {}}
    for beta in EFF_TREND:
        tr["power"][str(beta)] = S.trend_rates(t, XW, tl, (e1, e3), beta=beta)["pass_rate"]
    # HO: HO mean - E1 mean (families A, S, W on the difference)
    ho_l = S.level_lines(tue["HO"]["x"], rng)
    e1_l = S.level_lines(tue["E1"]["x"], rng)
    dA = ho_l["_draws"]["A"] - e1_l["_draws"]["A"]
    dW = ho_l["_draws"]["W"] - e1_l["_draws"]["W"]
    se = float(np.sqrt(ho_l["se_block"] ** 2 + e1_l["se_block"] ** 2))
    fam = {"A": (float(np.quantile(dA, 0.05)), float(np.quantile(dA, 0.95))), "W": (float(np.quantile(dW, 0.05)), float(np.quantile(dW, 0.95))),
           "S": (-ho_l["t_q95"] * se, ho_l["t_q95"] * se)}
    lo, hi = min(v[0] for v in fam.values()), max(v[1] for v in fam.values())
    dworld = worlds["HO"] - worlds["E1"]
    tr["ho_diff"] = {"families": fam, "lo": lo, "hi": hi, "size": float(np.mean(dworld < lo)),
                     "power": {str(e): float(np.mean(dworld + e < lo)) for e in EFF_LEVEL}}
    out["trend"] = tr
    # ---------------------------------------------------------------- holiday vs Saturday (MEC-IEV-HOLWK): placebo holidays vs Tuesday panel
    from ai_trader.research.holopt import stats as HS

    hd = sorted(hol)
    xmap = HS.ordinary_x(w1, hol, cal, date(2020, 1, 1), C.LAST)
    ev_h = HS.diffs([d for d in hd if C.seg_of(d) in segs_all], w1, hol, cal, read_event=False)
    hdays = {s: [e["date"] for e in ev_h if e["seg"] == s] for s in segs_all}
    nh = {s: len(hdays[s]) for s in segs_all}
    reps = C.N_BOOT
    pw = HS.placebo_worlds([d for s in C.IS_SEGS for d in hdays[s]], xmap, reps, (C.SEED, 7))
    pw2 = HS.placebo_worlds([d for s in C.IS_SEGS for d in hdays[s]], xmap, C.N_WORLD, (C.SEED, 8))
    hol_pl = {s: pw["per"][s] - pw["per"][s].mean() for s in C.IS_SEGS}
    sat_A = {s: lines[s]["_draws"]["A"] for s in C.IS_SEGS}
    sat_W = {s: lines[s]["_draws"]["W"] for s in C.IS_SEGS}
    ncl = len(HS.clusters([d for s in C.IS_SEGS for d in hdays[s]]))
    hl = S.holwk_lines(hol_pl, hol_pl, sat_A, sat_W, {s: nh[s] for s in C.IS_SEGS}, ncl)   # A's holiday side = the placebo here (no holiday value read)
    Wh = sum(nh[s] for s in C.IS_SEGS)
    dw = sum(nh[s] / Wh * ((pw2["per"][s] - pw2["per"][s].mean()) - worlds[s]) for s in C.IS_SEGS)
    hw: dict = {"n_hol": nh, "clusters": ncl, "lines": S.strip(hl), "size_pass": float(np.mean((dw > 0) & (dw > hl["hi"]))),
                "size_contra": float(np.mean(dw < hl["lo"])), "single_family_size_hi": {f: float(np.mean(dw > v[1])) for f, v in hl["families"].items()},
                "power": {str(e): float(np.mean((dw + e > 0) & (dw + e > hl["hi"]))) for e in EFF_HOLWK}}
    # HO: 3 holidays vs the HO Tuesday panel
    ph = HS.placebo_worlds(hdays["HO"], xmap, reps, (C.SEED, 9))
    ph2 = HS.placebo_worlds(hdays["HO"], xmap, C.N_WORLD, (C.SEED, 10))
    hoA = ph["pooled"] - ph["pooled"].mean()
    dho = hoA - lines["HO"]["_draws"]["A"]
    dhoW = hoA - lines["HO"]["_draws"]["W"]
    fam = {"PL": (float(np.quantile(dho, 0.05)), float(np.quantile(dho, 0.95))), "W": (float(np.quantile(dhoW, 0.05)), float(np.quantile(dhoW, 0.95)))}
    lo, hi = min(v[0] for v in fam.values()), max(v[1] for v in fam.values())
    dwo = (ph2["pooled"] - ph2["pooled"].mean()) - worlds["HO"]
    hw["ho"] = {"families": fam, "lo": lo, "hi": hi, "n_hol": nh["HO"], "size_pass": float(np.mean((dwo > 0) & (dwo > hi))),
                "power": {str(e): float(np.mean((dwo + e > 0) & (dwo + e > hi))) for e in EFF_HOLWK}}
    out["holwk"] = hw
    # ---------------------------------------------------------------- checks
    out["checks"]["level_joint_size_le_tol"] = lev_out["joint_pass_size"] <= C.SIZE_TOL
    out["checks"]["level_pooled_contra_size_le_tol"] = lev_out["pooled_contra_size"] <= C.SIZE_TOL
    out["checks"]["level_every_cell_final_size_le_tol"] = all(v <= C.SIZE_TOL for v in lev_out["final_size"].values())
    out["checks"]["trend_size_pass_le_tol"] = tr["size_final"]["pass_rate"] <= C.SIZE_TOL
    out["checks"]["trend_size_contra_le_tol"] = tr["size_final"]["contra_rate"] <= C.SIZE_TOL
    out["checks"]["holwk_size_pass_le_tol"] = hw["size_pass"] <= C.SIZE_TOL
    out["checks"]["holwk_size_contra_le_tol"] = hw["size_contra"] <= C.SIZE_TOL
    out["checks"]["trend_power_at_largest_gt_0.5"] = tr["power"][str(EFF_TREND[-1])] > 0.5        # catches a rule that cannot pass
    out["checks"]["level_power_at_largest_gt_0.5"] = lev_out["power_joint"][str(EFF_LEVEL[-1])] > 0.5
    out["checks"]["holwk_power_at_largest_gt_0.5"] = hw["power"][str(EFF_HOLWK[-1])] > 0.5
    return out


# ============================================================================ e
def part_e() -> dict:
    from .later import pins_now

    C.save("pins_later.json", pins_now())
    files = ["src/ai_trader/research/wkiev/common.py", "src/ai_trader/research/wkiev/stats.py", "src/ai_trader/research/wkiev/premise.py",
             "src/ai_trader/research/wkiev/run.py", "src/ai_trader/research/wkiev/later.py",
             "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/holopt/stats.py", "src/ai_trader/research/ushol/data.py",
             "src/ai_trader/research/optrel/common.py"]
    pins = {f: sha(C.ROOT / f) for f in files}
    pins |= {"optrel/days_BTC.parquet": sha_raw(C.ROWS_BTC), "ethopt/days_ETH.parquet": sha_raw(C.ROWS_ETH),
             "cotx/raw/QQQ.parquet": sha_raw(C.ROOT / "data/research/cotx/raw/QQQ.parquet"),
             "news/events/events.parquet": sha_raw(C.ROOT / "data/research/news/events/events.parquet"),
             "optrel/res.json": sha_raw(C.OPTREL_RES), "holopt/res.json": sha_raw(C.HOLOPT_RES)}
    return {"pins": pins, "checks": {"qqq_pin_matches_ideation": pins["cotx/raw/QQQ.parquet"] == "1283d21a4a8a2cf8",
                                     "optrel_rows_pin_matches_ideation": pins["optrel/days_BTC.parquet"] == "724e9f248ba41f96",
                                     "eth_rows_pin_matches_ideation": pins["ethopt/days_ETH.parquet"] == "c7e714b351dbdc65"}}


def assemble() -> dict:
    checks = {}
    for k in "abce":
        p = C.OUT / f"premise_{k}.json"
        if p.exists():
            checks |= {f"{k}.{n}": v for n, v in C.load(f"premise_{k}.json")["checks"].items()}
    pr = {"checks": checks, "all_pass": bool(checks) and all(checks.values()) and len([k for k in "abce" if (C.OUT / f"premise_{k}.json").exists()]) == 4,
          "n_checks": len(checks), "n_pass": sum(checks.values())}
    C.save("premise.json", pr)
    return pr


if __name__ == "__main__":
    parts = sys.argv[1:] or list("abce")
    for k in parts:
        C.log("part", k)
        C.save(f"premise_{k}.json", {"a": part_a, "b": part_b, "c": part_c, "e": part_e}[k]())
    print(json.dumps(assemble(), indent=1))
