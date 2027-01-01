"""HOLMM premise D-HOLMM-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No holiday value of v = RV24 / QV24,
of QV24, N24 or of any arm is read: coverage counts day presence only; the nulls read ordinary weekdays only. USHOL's holiday
RV lr (seen, lr -0.68) is reproduced from frozen code as RB-1.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holmm.premise [a b c d e]
      -> data/research/holmm/premise.json (+ premise_a .. _e.json)

a  coverage: the holiday list (QQQ gap vs USHOL's rule-based list 2021-26; 12-22 artefact), per segment the holidays with an
   RV24, with 24 valid bn1h hours carrying quote volume and trade count, usable for v (>= 2 matched days), ETH, and the mean
   matched counts; the flow_1m / flow_3s partitions of the 2026 holidays; the MM replay census (which replay reads what);
   config/mm_weekend_auto.yaml hashes (working copy and origin) and a frozen copy in data/research/holmm/.
b  RB-1: USHOL's stored era lr (E1, E2, E3) reproduced from frozen ushol code; own RV (data.bn_day) vs USHOL's frozen RV24
   on BTC (descriptive); ledger families TRAIT -> FORECAST and WKMM -> MM on origin's trials.yaml; MEC-IEV-USHOL-L already
   registered (HOLOPT; not duplicated).
c  PS-1(d) for MEC-USHOL-VOLU: the design null and the cluster-shift placebo on real ordinary-day x of ln(RV24 / QV24); the
   registered lines are the more conservative of both (always); sizes of each rule on each family; power at injected effects
   (IP-1); HO lines and power.
d  MEC-TFPERP-HOL-L at registration: the frozen TradFi name list (>= 180 days) and the 2027 design's null stated from 2026
   ordinary weekdays (no 2026 holiday value read): sd, q05 / q95 and power at lr -0.20 / -0.40.
e  pins (sha256[:16] of code LF bytes and data raw bytes); pins_later.json.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import UTC, date, datetime

import numpy as np

from ai_trader.research.holopt import common as HC

from . import common as C
from . import data as D
from . import later as LT
from . import stats as S

FLOW_DAYS = (date(2026, 11, 26), date(2026, 12, 25), date(2027, 1, 1))
CFG = C.ROOT / "config" / "mm_weekend_auto.yaml"
FROZEN_CFG = C.OUT / "mm_weekend_auto.frozen.yaml"
REG_AS_OF = datetime(2027, 1, 1, 22, 0, tzinfo=UTC)


def sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def sha_raw(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def _ctx():
    hol_l = [d for d in HC.holidays() if d >= date(2021, 1, 1)]
    return hol_l, set(HC.holidays()), HC.calendar()


# ============================================================================ a
def part_a() -> dict:
    from ai_trader.research.ushol import data as UD

    out: dict = {"checks": {}}
    hol_l, hs, cal = _ctx()
    hand = [d for d in UD.hand_holidays(2021, 2026) if d <= date(2026, 12, 21) and d.weekday() < 5]
    out["gap_vs_hand_2021_2026"] = {"gap": len(hol_l), "hand": len(hand), "gap_not_hand": sorted(str(d) for d in set(hol_l) - set(hand)),
                                    "hand_not_gap": sorted(str(d) for d in set(hand) - set(hol_l))}
    out["artefact_in_list"] = HC.ARTEFACT in hs
    sb = D.series("BTCUSDT")
    se = D.series("ETHUSDT")
    bd = D.bn_day("BTCUSDT")
    cov = {}
    for s in ("E1", "E2", "E3", "HO"):
        hd = [d for d in hol_l if C.seg_of(d) == s]
        c = {"holidays": len(hd), "rv24": sum(1 for d in hd if d in sb["rv"]),
             "bn1h_24_valid_hours_with_qv_n": sum(1 for d in hd if bd.get(d, {}).get("qv") is not None),
             "bn1h_hours_present": int(sum(bd.get(d, {}).get("nb", 0) for d in hd))}
        for nm, val in (("ratio", sb["ratio"]), ("per_trade", sb["per_trade"]), ("eth_ratio", se["ratio"])):
            ev = S.events(hd, val, hs, cal, read_event=False)
            c[f"usable_{nm}"] = len(ev)
            c[f"matched_mean_{nm}"] = float(np.mean([e["n_matched"] for e in ev])) if ev else None
        cov[s] = c
    out["coverage"] = cov
    out["usable_days_ratio"] = {s: [str(e["date"]) for e in S.events([d for d in hol_l if C.seg_of(d) == s], sb["ratio"], hs, cal, read_event=False)]
                                for s in ("E1", "E2", "E3", "HO")}
    all_h = [d for d in hol_l if C.seg_of(d) is not None]
    out["holiday_hours_with_qv"] = int(sum(24 for d in all_h if bd.get(d, {}).get("qv") is not None))
    out["holidays_since_2021_in_segments"] = len(all_h)
    # flow tiers for the 2026 / 2027 holidays present in the lake (partition listing only; nothing opened)
    fl = {}
    for t in ("flow_3s", "flow_1m"):
        base = C.ROOT / "data" / "lake" / t / "venue=bybit" / "category=linear"
        days = sorted(p.name[5:] for p in base.glob("date=*")) if base.exists() else []
        fl[t] = {"first": days[0] if days else None, "last": days[-1] if days else None, "n_days": len(days),
                 "holidays_present": [str(d) for d in FLOW_DAYS if str(d) in days],
                 "holiday_mb": {str(d): round(sum(f.stat().st_size for f in (base / f"date={d}").glob("*.parquet")) / 1e6, 1) for d in FLOW_DAYS if (base / f"date={d}").exists()}}
    out["flow"] = fl
    out["mm_replay_census"] = {
        "atx_mm_replay": "crates/atx/src/mm_replay.rs (the live atx mm quoter incl. mm_weekend_auto.yaml rules): reads the public ob200 book archive and public trade tape per symbol-day (downloads; mm_replay_study / mm_weekend_study); does not read flow_3s or c3",
        "wkmm_replay.simulate": "WKMM's frozen 1 m bar fill model (trade-through by one tick, one lot per side per minute, mid-centred quotes with inventory skew): needs 1 m OHLC per symbol -> reads flow_1m (the permanent exact rollup of flow_3s) or flow_3s rolled to 1 m; no c3",
        "costaud_c3": "costaud.build's 3 s cache (mid, trade low / high, spread, depth bands) from flow_3s: used by the taker-walk / stop / peg simulations, not by an MM quoter; deleted 12-31, regenerable only while the flow_3s days exist (heavy slot, --mb 1600, outside 21:00-01:30 UTC)",
        "decision": "MNT-HOLMM-L's primary replay = wkmm_replay.simulate on flow_1m books (no c3, survives the flow_3s prune); a 3 s arm needs the 2027 holiday and matched days of flow_3s kept or archived before the ~02-10 prune and c3 rebuilt before the read"}
    out["config"] = {"working_sha256_16": sha_raw(CFG), "origin_sha256_16": hashlib.sha256(C.origin_text("config/mm_weekend_auto.yaml")).hexdigest()[:16]}
    shutil.copyfile(CFG, C.guard(FROZEN_CFG))
    out["config"]["frozen_copy"] = "data/research/holmm/mm_weekend_auto.frozen.yaml"
    out["config"]["frozen_sha256_16"] = sha_raw(FROZEN_CFG)
    out["holidays_2027_L"] = [str(d) for d in LT.holidays_2027()]
    u = cov
    out["checks"]["holiday_list_equals_rule_based_2021_2026"] = not out["gap_vs_hand_2021_2026"]["gap_not_hand"] and not out["gap_vs_hand_2021_2026"]["hand_not_gap"]
    out["checks"]["artefact_excluded"] = not out["artefact_in_list"]
    out["checks"]["usable_ratio_ge_3_every_IS_era_and_HO"] = all(u[s]["usable_ratio"] >= C.MIN_CELL for s in ("E1", "E2", "E3", "HO"))
    out["checks"]["usable_ratio_IS_total_ge_50"] = sum(u[s]["usable_ratio"] for s in C.IS_SEGS) >= 50
    out["checks"]["every_holiday_with_rv24_has_24_qv_hours"] = all(u[s]["bn1h_24_valid_hours_with_qv_n"] >= u[s]["rv24"] for s in u)
    out["checks"]["nine_2027_holidays_from_01_18"] = len(out["holidays_2027_L"]) == 9
    out["checks"]["frozen_config_copy_equals_working"] = out["config"]["frozen_sha256_16"] == out["config"]["working_sha256_16"]
    return out


# ============================================================================ b
def part_b() -> dict:
    from ai_trader.research.ushol import common as UC
    from ai_trader.research.ushol import data as UD
    from ai_trader.research.ushol import run as UR

    out: dict = {"checks": {}}
    ur = json.loads((C.ROOT / "data" / "research" / "ushol" / "res.json").read_text(encoding="utf-8"))
    rule = ur["rule"]
    cal = UD.calendar()
    hol = set(UD.gap_holidays(date(2015, 1, 1)))
    rvb, _ = UD.rv_daily("BTCUSDT")
    by = {s: [d for d in hol if UC.era_of(d) == s] for s in UC.IS_ERAS}
    segs, _ = UR._segs(rvb, by, hol, cal, rule)
    got = {s: float(segs[s][0].mean()) for s in segs}
    want = {s: ur["MEC-USHOL-CRY"]["is"]["segments"][s]["lr"] for s in UC.IS_ERAS}
    out["ushol_era_lr"] = {s: {"got": got[s], "stored": want[s], "n": len(segs[s][0])} for s in UC.IS_ERAS}
    out["ushol_rule"] = rule
    out["checks"]["ushol_E1_E2_E3_lr_equal_1e-12"] = all(abs(got[s] - want[s]) < 1e-12 for s in UC.IS_ERAS)
    out["checks"]["registered_matched_rule_is_frozen"] = rule == HC.RULE
    # own RV (basket arm) vs USHOL's frozen RV24 on BTC (ordinary and holiday days alike; RV only, no volume read)
    bd = D.bn_day("BTCUSDT")
    dif = [abs(np.log(bd[d]["rv_own"]) - np.log(v)) for d, v in rvb.items() if d in bd and C.finite(bd[d]["rv_own"]) and bd[d]["rv_own"] > 0]
    out["own_rv_vs_ushol"] = {"n": len(dif), "share_equal_1e-9": float(np.mean(np.array(dif) < 1e-9)) if dif else None,
                              "max_abs_log_diff": float(max(dif)) if dif else None, "ushol_days": len(rvb)}
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fams = {lab: family_of(lab, root=root) for lab in ("TRAIT", "WKMM")}
    out["ledger"] = {"families": fams, "n_trials": {f: n_trials(f, root=root) for f in set(fams.values()) | {"PROGRAM"}}}
    out["checks"]["ledger_TRAIT_is_FORECAST"] = fams["TRAIT"] == "FORECAST"
    out["checks"]["ledger_WKMM_is_MM"] = fams["WKMM"] == "MM"
    reg = C.origin_registry()
    out["registry"] = {k: (k in reg) for k in ("MEC-IEV-USHOL-L", "MEC-HOLVRP-BTC-L", "MEC-USHOL-CRY-L", "MEC-USHOL-VOLU", "MEC-TFPERP-HOL-L", "MNT-HOLMM-L", "D-HOLMM-P")}
    out["checks"]["MEC-IEV-USHOL-L_already_registered_not_duplicated"] = out["registry"]["MEC-IEV-USHOL-L"]
    out["checks"]["holmm_ids_not_yet_registered"] = not any(out["registry"][k] for k in ("MEC-USHOL-VOLU", "MEC-TFPERP-HOL-L", "MNT-HOLMM-L", "D-HOLMM-P"))
    return out


# ============================================================================ c
def part_c() -> dict:
    out: dict = {"checks": {}}
    hol_l, hs, cal = _ctx()
    val = D.series("BTCUSDT")["ratio"]
    xmap = S.ordinary(val, hs, cal)
    out["ordinary_days"] = len(xmap)
    for part, segs in (("IS", C.IS_SEGS), ("HO", ("HO",))):
        ev = S.events([d for d in hol_l if C.seg_of(d) in segs], val, hs, cal, read_event=False)
        keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
        cnt = {s: sum(1 for e in ev if e["seg"] == s) for s in segs}
        L = S.lines(keys, [e["date"] for e in ev], cnt, xmap, segs, C.SEED if part == "IS" else C.SEED + 9)
        r = {"n": len(ev), "cnt": cnt} | S.public(L)
        if part == "IS":
            r["power"] = S.power(L, segs)
        else:
            q05, q95 = S.ho_lines(L)
            r["thr_ho"] = {"q05": q05, "q95": q95}
            r["size_on_placebo"] = float(np.mean((L["_pw"]["pooled"] < 0) & (L["_pw"]["pooled"] < q05)))
            r["power"] = S.ho_power(L, q05)
        out[part] = r
    r = out["IS"]
    out["checks"]["final_size_pass_le_0.06_placebo"] = r["size_final_on_placebo"]["pass_rate"] <= 0.06
    out["checks"]["final_size_contra_le_0.06_placebo"] = r["size_final_on_placebo"]["contra_rate"] <= 0.06
    out["checks"]["final_size_pass_le_0.06_iid"] = r["size_final_on_iid"]["pass_rate"] <= 0.06
    out["checks"]["final_size_contra_le_0.06_iid"] = r["size_final_on_iid"]["contra_rate"] <= 0.06
    out["checks"]["every_IS_cell_ge_3"] = all(r["cnt"].get(s, 0) >= C.MIN_CELL for s in C.IS_SEGS)
    out["checks"]["power_at_-0.30_gt_0.5"] = r["power"]["-0.3"]["placebo"] > 0.5
    return out


# ============================================================================ d
def part_d() -> dict:
    from ai_trader.research.holopt import stats as HS
    from ai_trader.research.ushol import data as UD

    out: dict = {"checks": {}}
    cand = LT.tf_candidates(REG_AS_OF)
    names = sorted(s for s, n in cand.items() if n >= LT.MIN_DAYS)
    out["candidates_days"] = dict(sorted(cand.items()))
    out["tf_names"] = names
    cal = UD.calendar()
    hol_all = set(UD.hand_holidays(2026, 2028))
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    start, end = datetime(2026, 3, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)
    wd = [d for d in D.weekdays(date(2026, 3, 1), date(2027, 1, 1)) if d not in hol_all and d not in rel]   # ordinary only
    X, nn, _ = LT.panel_x(names, wd, hol_all, cal, REG_AS_OF, start, end)
    xmap = {d: x for d, x in X.items() if d < date(2026, 12, 1)}       # the +4-week matched window must exist
    pool = HS.null_pool({d: x for d, x in xmap.items()})
    pool = {(None, k[1], k[2]): v for k, v in pool.items()}
    hd = LT.holidays_2027()
    keys = [(None, d.weekday(), d.month) for d in hd]
    nd = HS.null_draws(keys, pool, C.N_NULL, (C.SEED, 20))
    q05, q95 = float(np.quantile(nd, 0.05)), float(np.quantile(nd, 0.95))
    out["null_2026"] = {"ordinary_days": len(xmap), "names_per_day_median": float(np.median([nn[d] for d in xmap])) if xmap else None,
                        "sd": float(np.std(nd)), "q05": q05, "q95": q95, "mean": float(np.mean(nd)),
                        "power": {str(e): float(np.mean((nd + e < 0) & (nd + e < q05))) for e in (-0.2, -0.4, -0.6)},
                        "note": "design null only (weekday x month keys of the 9 2027 holidays drawn from 2026 ordinary weekdays, fallback months m-1 .. m+1 then weekday); the 2027 read adds the placebo worlds and takes the more conservative lines"}
    out["checks"]["tf_names_ge_10"] = len(names) >= 10
    out["checks"]["null_2026_has_days"] = len(xmap) >= 60
    C.save("pins_later.json", {"pins": LT.pins_now(), "tf_names": names, "registered_as_of": REG_AS_OF.isoformat()})
    return out


# ============================================================================ e
def part_e() -> dict:
    files = ["src/ai_trader/research/holmm/common.py", "src/ai_trader/research/holmm/data.py", "src/ai_trader/research/holmm/stats.py",
             "src/ai_trader/research/holmm/premise.py", "src/ai_trader/research/holmm/run.py", "src/ai_trader/research/holmm/later.py",
             "src/ai_trader/research/holopt/stats.py", "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/ushol/data.py",
             "src/ai_trader/research/wkmm_replay.py"]
    pins = {f: sha(C.ROOT / f) for f in files if (C.ROOT / f).exists()}
    pins |= {"cotx/raw/QQQ.parquet": sha_raw(C.ROOT / "data/research/cotx/raw/QQQ.parquet"),
             "news/events/events.parquet": sha_raw(C.ROOT / "data/research/news/events/events.parquet"),
             "casclong/bn1h/BTCUSDT.parquet": sha_raw(C.ROOT / "data/research/casclong/bn1h/BTCUSDT.parquet"),
             "casclong/bn1h/ETHUSDT.parquet": sha_raw(C.ROOT / "data/research/casclong/bn1h/ETHUSDT.parquet"),
             "ushol/res.json": sha_raw(C.ROOT / "data/research/ushol/res.json"), "mm_weekend_auto.frozen.yaml": sha_raw(FROZEN_CFG)}
    return {"pins": pins, "checks": {"qqq_pin_matches_ideation": pins["cotx/raw/QQQ.parquet"] == "1283d21a4a8a2cf8"}}


def assemble() -> dict:
    checks = {}
    for k in "abcde":
        p = C.OUT / f"premise_{k}.json"
        if p.exists():
            checks |= {f"{k}.{n}": v for n, v in C.load(f"premise_{k}.json")["checks"].items()}
    pr = {"checks": checks, "all_pass": bool(checks) and all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values())}
    C.save("premise.json", pr)
    return pr


if __name__ == "__main__":
    parts = sys.argv[1:] or list("abcde")
    for k in parts:
        if k == "assemble":
            continue
        C.log("part", k)
        C.save(f"premise_{k}.json", {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e}[k]())
    print(json.dumps(assemble(), indent=1))
