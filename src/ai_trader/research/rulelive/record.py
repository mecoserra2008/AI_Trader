"""RULELIVE statistics, verdicts and result rows (block RULELIVE, research/hypotheses_pending/RULELIVE.yaml).

Registered rules (summary; the block is the authority):
- RL-RB1-1H (primary, raw). Per arm (Binance = primary universe, Bybit L = re-measurement arm) and segment: mean net R of the
  1h-R9 entry longs (H1 < 0) and the paired difference vs symbol-month controls (H1 < 0); arm p = max of the two
  week-cluster bootstrap p. Holm over the two arms. A segment PASSES iff Binance's Holm-adjusted p < 0.05 and both Bybit
  point estimates are < 0; it FAILS iff Binance's mean or difference is > 0 with one-sided bootstrap p < 0.05.
- RL-RB2-1H: Binance; median mdd < ln(0.97) and median hours-to-low >= 24 (p = max of the two bootstrap p). Fails iff
  either median is significantly on the other side (p < 0.05). Bybit, R-RB-5 and flush-path arms are descriptive.
- REP-RB1-BN: Binance 4h flush rb1 trades; mean net R < 0 (bootstrap p); fails iff significantly > 0. The difference vs
  matched R9 random longs is descriptive.
- RL-PX2-TREND: zoo_ew blocked candidates; mean D = R_imm - R_del < 0; Binance primary, Bybit arm, Holm over the two; passes
  iff Binance's Holm-adjusted p < 0.05 and Bybit's mean D < 0; fails iff Binance's mean D > 0 with p < 0.05.
- Secondaries (RL-RB2-1H, REP-RB1-BN, RL-PX2-TREND): Holm over their decisive p (the larger of the two segments' p); a
  secondary's segment supports only if it passes and its Holm-adjusted decisive p < 0.05.
- IS supports iff it passes, contradicts iff it fails; HO supports iff IS supports and HO passes, contradicts iff HO fails;
  overall supports iff both, contradicts iff either, else inconclusive.
- Harsh readings: Sidak at ledger.n_trials(family) and n_trials('PROGRAM') from origin's ledger (RULELIVE_LEDGER_ROOT), on
  the bootstrap p (floor 1 / 2001) and on the analytic companion (week-clustered CR1 z, normal p; not floored).

    RULELIVE_LEDGER_ROOT=<copy of origin> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.rulelive.record stats|verdicts|record <reg> <premise>
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from ai_trader.research.rulelive import common as C

THR_MDD = math.log(0.97)
THR_TTL = 24
SECONDARY = ("RL-RB2-1H", "REP-RB1-BN", "RL-PX2-TREND")
FAMILY = {"RL-RB1-1H": "post_cascade", "RL-RB2-1H": "post_cascade", "REP-RB1-BN": "post_cascade", "RL-PX2-TREND": "regime"}
ORIG = {"RL-RB1-1H": "H-RB1 (4h flush, universe L): net R -0.19 [-0.36, -0.00] IS n 614 / -0.34 [-0.67, -0.15] HO n 22; vs matched R9 random longs -0.35 / -0.25",
        "RL-RB2-1H": "R-RB-2 (4h flush paths, n 636): further drop median -8.7 %, low after median 54 h; HO n 22: -6.8 %, 127 h",
        "REP-RB1-BN": "H-RB1 as above (Bybit universe L)",
        "RL-PX2-TREND": "R-PX-2: H-T1 zscore_reversion gross -3.16 x100 per active bar (HO); stress zscore_reversion -0.094 R; forward blocks 41, counterfactual -0.16 R"}


def windows(venue: str) -> dict:
    from ai_trader.research.rulelive.premise import win

    return win(venue)


def load_units(venue: str) -> list[dict]:
    d = C.OUT / f"units_{venue}"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


def _w(t: int) -> str:
    return C.week_of_ms(t)


def mean_test(x: np.ndarray, weeks: np.ndarray, seed: int) -> dict:
    if len(x) < 3:
        return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else None, "p_lt": None, "p_gt": None}
    dr = C.cluster_boot_means(x, weeks, seed=seed)
    an = C.cluster_mean_t(x, weeks)
    lo, hi = C.ci(dr)
    return {"n": int(len(x)), "weeks": an["clusters"], "mean": float(np.mean(x)), "lo": lo, "hi": hi, "p_lt": C.p_lt0(dr), "p_gt": C.p_gt0(dr),
            "an_se": an["se"], "an_z": an["z"], "an_p_lt": an["p_lt"], "an_p_gt": an["p_gt"], "median": float(np.median(x)), "hit": float(np.mean(x > 0))}


def paired_test(ev: list[dict], ctl: list[dict], seed: int, min_match: int = 5, key=("symbol", "month")) -> dict:
    """mean_i (R_i - control mean of i's key); key symbol|month, falling back to symbol|segment with < min_match controls.
    Bootstrap: event weeks and control weeks resampled independently (post_cascade_study.boot_paired's scheme)."""
    if not ev or not ctl:
        return {"n": len(ev)}

    def k_of(r: dict, fallback: bool) -> str:
        if fallback:
            return f"{r['symbol']}|{C.seg_of_ms(r['entry_ms'])}"
        return f"{r['symbol']}|{C.month_of_ms(r['entry_ms'])}"

    cnt: dict[str, int] = {}
    for r in ctl:
        cnt[k_of(r, False)] = cnt.get(k_of(r, False), 0) + 1
    ek = [k_of(r, False) if cnt.get(k_of(r, False), 0) >= min_match else k_of(r, True) for r in ev]
    ckeys = sorted(set(ek))
    kix = {k: i for i, k in enumerate(ckeys)}
    cw = sorted({_w(r["entry_ms"]) for r in ctl})
    wix = {w: i for i, w in enumerate(cw)}
    S = np.zeros((len(cw), len(ckeys)))
    N = np.zeros((len(cw), len(ckeys)))
    for r in ctl:
        for fb in (False, True):
            k = k_of(r, fb)
            if k in kix:
                S[wix[_w(r["entry_ms"])], kix[k]] += r["R"]
                N[wix[_w(r["entry_ms"])], kix[k]] += 1
    full_n = N.sum(0)
    full = S.sum(0) / np.maximum(full_n, 1)
    e_idx = np.array([kix[k] for k in ek])
    keep = full_n[e_idx] > 0
    ex = np.array([r["R"] for r in ev])[keep]
    e_idx = e_idx[keep]
    eweeks = np.array([_w(r["entry_ms"]) for r in ev])[keep]
    if not len(ex):
        return {"n": 0}
    d = ex - full[e_idx]
    an = C.cluster_mean_t(d, eweeks)
    eu, einv = np.unique(eweeks, return_inverse=True)
    rng = np.random.default_rng(seed)
    B = C.N_BOOT
    wc = rng.multinomial(len(cw), np.full(len(cw), 1 / len(cw)), size=B).astype(float)
    sb, nb = wc @ S, wc @ N
    bmat = np.where(nb > 0, sb / np.maximum(nb, 1e-12), full[None, :])
    we = rng.multinomial(len(eu), np.full(len(eu), 1 / len(eu)), size=B).astype(float)[:, einv]
    draws = np.sum(we * (ex[None, :] - bmat[:, e_idx]), axis=1) / np.sum(we, axis=1)
    lo, hi = C.ci(draws)
    return {"n": int(len(d)), "weeks": int(len(eu)), "mean": float(d.mean()), "lo": lo, "hi": hi, "p_lt": C.p_lt0(draws), "p_gt": C.p_gt0(draws),
            "an_se": an["se"], "an_p_lt": an["p_lt"], "an_p_gt": an["p_gt"], "control_mean": float(full[e_idx].mean()), "n_controls": len(ctl),
            "fallback_share": float(np.mean([("|" in k and k.split("|")[1] in ("IS", "HO")) for k in np.array(ek)[keep]]))}


def median_test(mdd: np.ndarray, ttl: np.ndarray, weeks: np.ndarray, seed: int) -> dict:
    if len(mdd) < 3:
        return {"n": int(len(mdd))}
    bm = C.cluster_boot_quantile(mdd, weeks, 0.5, seed=seed)
    bt = C.cluster_boot_quantile(ttl, weeks, 0.5, seed=seed + 1)
    B = np.isfinite(bm).sum()
    p_drop = float((1 + np.sum(bm >= THR_MDD)) / (1 + B))
    p_time = float((1 + np.sum(bt < THR_TTL)) / (1 + B))
    p_drop_rev = float((1 + np.sum(bm < THR_MDD)) / (1 + B))
    p_time_rev = float((1 + np.sum(bt >= THR_TTL)) / (1 + B))
    a1 = C.cluster_prop_z((mdd < THR_MDD).astype(float), weeks)
    a2 = C.cluster_prop_z((ttl >= THR_TTL).astype(float), weeks)
    return {"n": int(len(mdd)), "weeks": int(len(np.unique(weeks))), "median_mdd": float(np.median(mdd)), "median_drop_pct": 100 * (math.exp(float(np.median(mdd))) - 1),
            "ci_median_mdd": C.ci(bm), "median_ttl": float(np.median(ttl)), "ci_median_ttl": C.ci(bt), "p_drop": p_drop, "p_time": p_time,
            "p": max(p_drop, p_time), "p_drop_rev": p_drop_rev, "p_time_rev": p_time_rev, "share_drop_lt_3pct": a1["share"], "share_ttl_ge_24": a2["share"],
            "an_p_drop": a1["p_gt"], "an_p_time": a2["p_gt"], "an_p": max(x for x in (a1["p_gt"], a2["p_gt"]) if x is not None) if a1["p_gt"] is not None and a2["p_gt"] is not None else None,
            "share_low_in_24h": float(np.mean(ttl <= 24))}


def stats() -> dict:
    out: dict = {}
    U = {v: load_units(v) for v in ("bn", "by")}
    for v in ("bn", "by"):
        W = windows(v)
        rows = [u for u in U[v] if not u.get("empty")]
        for s, w in W.items():
            inw = lambda t, w=w: w[0] <= t < w[1]  # noqa: E731
            seed = C.SEED + (0 if v == "bn" else 100) + (0 if s == "IS" else 10)
            ev = [x for u in rows for x in u["r9"] if x["status"] == "traded" and inw(x["entry_ms"])]
            ctl = [x for u in rows for x in u["controls"] if inw(x["entry_ms"])]
            R = np.array([x["R"] for x in ev])
            wk = np.array([_w(x["entry_ms"]) for x in ev])
            stt = {}
            for x in (u2 for u in rows for u2 in u["r9"] if inw(u2["entry_ms"])):
                stt[x["status"]] = stt.get(x["status"], 0) + 1
            out.setdefault("RB1", {}).setdefault(v, {})[s] = {"mean": mean_test(R, wk, seed), "diff": paired_test(ev, ctl, seed + 1), "status": stt,
                                                               "control_mean": float(np.mean([c["R"] for c in ctl])) if ctl else None}
            pth = [x for u in rows for x in u["r9"] if x["path"] and inw(x["entry_ms"])]
            out.setdefault("RB2", {}).setdefault(v, {})[s] = median_test(np.array([x["path"]["mdd"] for x in pth]), np.array([x["path"]["hours_to_low"] for x in pth], float),
                                                                         np.array([_w(x["entry_ms"]) for x in pth]), seed + 2)
            r5 = [x["rb5"]["R"] for u in rows for x in u["r9"] if inw(x["entry_ms"]) and x.get("rb5") and x["rb5"].get("R") is not None]
            r5w = [_w(x["entry_ms"]) for u in rows for x in u["r9"] if inw(x["entry_ms"]) and x.get("rb5") and x["rb5"].get("R") is not None]
            out.setdefault("RB5_arm", {}).setdefault(v, {})[s] = mean_test(np.array(r5), np.array(r5w), seed + 3)
            for sig in ("zoo", "tsm"):
                px = [x for u in rows for x in u[f"px2_{sig}"] if inw(x["entry_ms"])]
                Dv = np.array([x["D"] for x in px])
                pw = np.array([_w(x["entry_ms"]) for x in px])
                o = {"D": mean_test(Dv, pw, seed + 4), "R_imm": mean_test(np.array([x["R_imm"] for x in px]), pw, seed + 5),
                     "R_del": mean_test(np.array([x["R_del"] for x in px]), pw, seed + 6), "share_delayed": float(np.mean([x["delayed"] for x in px])) if px else None,
                     "median_delay_bars": float(np.median([x["delay_bars"] for x in px if x["delay_bars"]])) if any(x["delay_bars"] for x in px) else None}
                we = [x for x in px if x["walk_entry"]]
                o["walk_entry_subset"] = mean_test(np.array([x["D"] for x in we]), np.array([_w(x["entry_ms"]) for x in we]), seed + 7)
                out.setdefault(f"PX2_{sig}", {}).setdefault(v, {})[s] = o
            if v == "bn":
                fl = [x for u in rows for x in u["flush"] if x["status"] == "traded" and x["entry_ms"] and inw(x["entry_ms"])]
                bl = [x for u in rows for x in u["baseline"] if x["side"] == 1 and inw(x["entry_ms"])]
                Rf = np.array([x["R"] for x in fl])
                fw = np.array([_w(x["entry_ms"]) for x in fl])
                blr9 = [b for b in bl if b["cell"] == "R9"]
                fst = {}
                for x in (e for u in rows for e in u["flush"] if e["entry_ms"] and inw(e["entry_ms"])):
                    fst[x["status"]] = fst.get(x["status"], 0) + 1
                out.setdefault("REP", {})[s] = {"mean": mean_test(Rf, fw, seed + 8), "status": fst,
                                                "diff_vs_R9_random_longs": paired_test(fl, blr9, seed + 9, key=("symbol", "seg")),
                                                "n_baseline_R9_longs": len(blr9)}
                fp = [x for u in rows for x in u["flush"] if x["path"] and x["entry_ms"] and inw(x["entry_ms"])]
                out.setdefault("RB2_flush_arm", {})[s] = median_test(np.array([x["path"]["mdd"] for x in fp]), np.array([x["path"]["hours_to_low"] for x in fp], float),
                                                                     np.array([_w(x["entry_ms"]) for x in fp]), seed + 11)
    C.save("res_rulelive.json", out)
    return out


# ============================================================================ verdicts
def seg_rules(R: dict) -> dict:
    out = {h: {} for h in ("RL-RB1-1H", *SECONDARY)}
    for s in ("IS", "HO"):
        # RL-RB1-1H
        arms = {}
        for v in ("bn", "by"):
            m, d = R["RB1"][v][s]["mean"], R["RB1"][v][s]["diff"]
            arms[v] = {"p": max(m.get("p_lt") or 1.0, d.get("p_lt") or 1.0), "p_an": max(m.get("an_p_lt") or 1.0, d.get("an_p_lt") or 1.0),
                       "neg": (m.get("mean") or 0) < 0 and (d.get("mean") or 0) < 0}
        hp = C.holm({v: arms[v]["p"] for v in arms})
        hpa = C.holm({v: arms[v]["p_an"] for v in arms})
        mb, db = R["RB1"]["bn"][s]["mean"], R["RB1"]["bn"][s]["diff"]
        out["RL-RB1-1H"][s] = {"pass": hp["bn"] < 0.05 and arms["bn"]["neg"] and arms["by"]["neg"],
                               "fail": (mb.get("p_gt") or 1) < 0.05 or (db.get("p_gt") or 1) < 0.05, "p": hp["bn"], "p_an": hpa["bn"], "arms": arms, "holm_arms": hp,
                               "holm_arms_an": hpa}
        # RL-RB2-1H
        b = R["RB2"]["bn"][s]
        out["RL-RB2-1H"][s] = {"pass": (b.get("p") or 1) < 0.05, "fail": (b.get("p_drop_rev") or 1) < 0.05 or (b.get("p_time_rev") or 1) < 0.05,
                               "p": b.get("p"), "p_an": b.get("an_p")}
        # REP-RB1-BN
        m = R["REP"][s]["mean"]
        out["REP-RB1-BN"][s] = {"pass": (m.get("p_lt") or 1) < 0.05, "fail": (m.get("p_gt") or 1) < 0.05, "p": m.get("p_lt"), "p_an": m.get("an_p_lt")}
        # RL-PX2-TREND
        pa = {v: R["PX2_zoo"][v][s]["D"] for v in ("bn", "by")}
        hp2 = C.holm({v: pa[v].get("p_lt") or 1.0 for v in pa})
        hp2a = C.holm({v: pa[v].get("an_p_lt") or 1.0 for v in pa})
        out["RL-PX2-TREND"][s] = {"pass": hp2["bn"] < 0.05 and (pa["by"].get("mean") or 0) < 0, "fail": (pa["bn"].get("p_gt") or 1) < 0.05,
                                  "p": hp2["bn"], "p_an": hp2a["bn"], "holm_arms": hp2, "holm_arms_an": hp2a}
    return out


def decide(R: dict) -> dict:
    sr = seg_rules(R)
    dec = {h: max(v["p"] if v["p"] is not None else 1.0 for v in d.values()) for h, d in sr.items()}
    an = {h: max((v["p_an"] if v["p_an"] is not None else 1.0) for v in d.values()) for h, d in sr.items()}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    hpa = C.holm({h: an[h] for h in SECONDARY})
    out = {}
    for h, d in sr.items():
        g = True if h == "RL-RB1-1H" else (hp[h] is not None and hp[h] < 0.05)
        va, vb, ov = C.two_seg(d["IS"]["pass"] and g, d["IS"]["fail"], d["HO"]["pass"] and g, d["HO"]["fail"])
        out[h] = {"IS": va, "HO": vb, "overall": ov}
    return {"segments": sr, "decisive": dec, "analytic": an, "holm": hp, "holm_analytic": hpa, "verdicts": out}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide(C.load("res_rulelive.json"))
    env = os.environ.get("RULELIVE_LEDGER_ROOT")
    root = Path(env) if env else None
    n_p = n_trials("PROGRAM", root=root)
    D["n_trials"] = {"PROGRAM": n_p}
    D["sidak"], D["analytic_sidak"] = {}, {}
    for h, p in D["decisive"].items():
        fam = family_of(FAMILY[h], root=root)
        n_f = n_trials(fam, root=root)
        D["n_trials"][fam] = n_f
        D["sidak"][h] = {"family": fam, "n_family": n_f, "p": p, "sidak_family": C.sidak(p, n_f), "sidak_program": C.sidak(p, n_p)}
        pa = D["analytic"][h]
        D["analytic_sidak"][h] = {"p": pa, "sidak_family": C.sidak(pa, n_f), "sidak_program": C.sidak(pa, n_p)}
    C.save("verdicts.json", D)
    return D


def _slim(R: dict, h: str, s: str) -> dict:
    if h == "RL-RB1-1H":
        return {"bn": R["RB1"]["bn"][s], "by": R["RB1"]["by"][s]}
    if h == "RL-RB2-1H":
        return {"bn": R["RB2"]["bn"][s], "by_arm": R["RB2"]["by"][s], "rb5_arm": R["RB5_arm"], "flush_path_arm": R["RB2_flush_arm"][s]}
    if h == "REP-RB1-BN":
        return R["REP"][s]
    return {"zoo": {v: R["PX2_zoo"][v][s] for v in ("bn", "by")}, "tsm_descriptive": {v: R["PX2_tsm"][v][s] for v in ("bn", "by")}}


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    R = C.load("res_rulelive.json")
    common = {"programme": "RULELIVE", "registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"],
              "holm_secondaries": V["holm"], "holm_secondaries_analytic": V["holm_analytic"]}
    rows = []
    pr = {p: C.load(f"premise_{p}.json") for p in ("rules", "labels", "repro", "counts_bn", "counts_by", "pilot", "pit")}
    rows.append(C.record("D-RULELIVE-0", "pooled", "inconclusive", {**common, "descriptive": True, "checks": {p: r.get("checks") for p, r in pr.items()},
                                                                     "repro": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in pr["repro"].items() if isinstance(v, dict)}},
                         note="RULELIVE step 0: reproductions, comparators, PIT checks (descriptive)"))
    rl, lb = pr["rules"], pr["labels"]
    pf = C.load("premise_parsefix.json") if (C.OUT / "premise_parsefix.json").exists() else {}
    dmap = {"D-RL-PKT-1": {**rl["PKT"]["PKT1"], "parse_fix": {k: pf.get(k) for k in ("changed_cell_sets", "R-PX-10_simulated_states_old_new", "real")}},
            "D-RL-PKT-2": {**rl["PKT"]["PKT2"], "parse_fix_changed_cell_sets": pf.get("changed_cell_sets")},
            "D-RL-PKT-3": rl["PKT"]["PKT3"], "D-RL-PKT-4": rl["PKT"]["PKT4"], "D-RL-PKT-5": rl["PKT"]["PKT5"],
            "D-RL-RULE-1": {k: v for k, v in rl["RULE1"].items() if k != "rows"}, "D-RL-RULE-2": rl["RULE2"], "D-RL-RULE-3": rl["RULE3"],
            "D-RL-RULE-4": rl["RULE456"]["RULE4"], "D-RL-RULE-5": rl["RULE456"]["RULE5"], "D-RL-RULE-6": rl["RULE456"]["RULE6"],
            "D-RL-RULE-7": lb["RULE7"], "D-RL-RULE-8": {**{s: lb["RULE8"][s] for s in ("IS", "HO")},
                                                         "flush_lag": {k: v for k, v in lb["RULE8"]["flush_lag"].items() if k != "rows"}}}
    for hid, met in dmap.items():
        rows.append(C.record(hid, "pooled", "inconclusive", {**common, "descriptive": True, **met}, note=f"RULELIVE exact check {hid} (descriptive; premise 1c68197)"))
    for h in ("RL-RB1-1H", *SECONDARY):
        v = V["verdicts"][h]
        for s in ("IS", "HO"):
            m = {**common, "source_numbers": ORIG[h], "family": FAMILY[h], "overall": v["overall"], "decisive_p": V["decisive"][h], "holm_p": V["holm"].get(h),
                 "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "segment_rule": V["segments"][h][s], **_slim(R, h, s)}
            rows.append(C.record(h, C.SEG_NAMES[s], v[s], m, note=f"RULELIVE {h} {s}: {v[s]} (overall {v['overall']})"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "stats":
        r = stats()
        print("stats saved")
    elif cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1)[:6000])
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
