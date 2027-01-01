"""D-EDGE20-P (EDGE20 premise; descriptive): RB-1 reproductions, counts (incl. D-CLUSBLOCK's outcome-free entry counts), PS-1(d)
real-noise nulls and IP-1 power for both EDGE20 ids, committed alone before registration and before any EDGE20 statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge20.premise a | b | assemble

a  OVL-TSTOP72-WS16. RB-1: (i) TSTOP's stored bn cells (winners incl. the censoring rule's additions, closed winners, losers and
   the share of winners' net R earned after 72 h) rebuilt from the frozen tstop.core functions on this module's walk and compared
   with data/research/tstop/res_bn.json; (ii) EDGE19's stored OVL-STOP44-WS16 cells (D, p_hi, p_lo, n0, n1, mean R at k 4.0 and
   4.4) rebuilt by the frozen edge19.stop.walk_arm / seg_matrix / flip_test with EDGE19's seeds and compared with
   data/research/edge19/res.json; (iii) spec A's signal-exit R: EDGE19's k 4.0 arm (trend_sleeves.walk) and the Stepper walk give
   the same trades (entry time, net R) per era; (iv) the time-stop exit reproduces TSTOP's r72 on the winners (TSTOP-seen values).
   Counts: closed trades per era, trades whose time stop would fire (hold > 72 h: hold times only), open trades.
   PS-1(d): the registered reading (block label-swap test at 30-day blocks, one-sided 0.05) on REAL-NOISE null worlds that keep
   the real skew: per trade x = -(R - era mean R) of the signal-exit arm (left-skewed like a truncation difference; the mirror
   +(R - mean) is checked too), 30-day block sums resampled as whole blocks (1,000 worlds, 2,000 swaps each); false pass and false
   contra rates per era. EDGE19's outer label-swap check is not used: swapped data are sign-symmetric by construction.
   IP-1 power: the same worlds shifted by -0.10 R per trade (contra side) and +0.02 R (H1 side). D itself is never computed.
b  OVL-CLUSCAP-WS16 and D-CLUSBLOCK. The book's candidates, the same-bet classes per origin and the four books (no clause, sector
   labels, clusters 'lab', clusters 'all'); D-CLUSBLOCK's counts per era (no R): admitted, blocked by slots, blocked by the clause;
   the static footprint on the no-clause book (entries each clause would have refused, overlap); the admitted-set overlap between
   the sector and cluster books. PS-1(d): PLACEBO PAIRS (two independent size-preserving permutations of the cluster ids among the
   coins carrying one, per origin; btc_beta unchanged; 500 pairs), the registered reading applied to their per-day net R
   difference; a second null from the sector structure (250 pairs). IP-1 power: placebo pairs with +0.02 R per book trade added
   to the second book's own trades. S_clus - S_lab is never computed.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import book as B
from . import common as C

N_WORLD = 1000
N_FLIP_SIM = 2000
N_BOOT_SIM = 999
N_PAIR = 500
N_PAIR_SECTOR = 250
N_POWER = 300


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


# ============================================================================ a
def part_a() -> dict:
    import json

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.edge19 import common as E19
    from ai_trader.research.edge19 import stop as E19S
    from ai_trader.research.tstop import core as TK

    st, closed, opened = _load()
    # ---- RB-1 (i): TSTOP's stored cells
    ec = [TK.enrich(t, st["data"][t["symbol"]]) for t in closed]
    eo = [TK.enrich_open({k: v for k, v in o.items() if k not in ("exit_ms", "why", "net_r")}, st["data"][o["symbol"]]) for o in opened]
    ref_t = json.loads((C.ROOT / "data" / "research" / "tstop" / "res_bn.json").read_text(encoding="utf-8"))
    rb_t = {}
    for e in C.SEGS:
        s = TK.cell_sample(ec, eo, *C.ERAS[e])
        r = ref_t["cells"][e]
        sh = TK.share_after_72(s["winners"])
        rb_t[e] = {"n": int(len(s["hold_h"])), "n_stored": r["n"], "closed_winners": s["n_closed_winners"], "closed_winners_stored": r["closed_winners"],
                   "losers": s["n_losers"], "losers_stored": r["losers"], "r_after_72_share": sh, "r_after_72_share_stored": r["r_after_72_share"],
                   "share_diff": abs((sh or 0) - (r["r_after_72_share"] or 0))}
    C.log("[a] RB-1 TSTOP", rb_t)
    # ---- RB-1 (ii), (iii): EDGE19's stored stop cells and spec A's signal-exit R
    costs = TS._costs()
    a0 = E19S.walk_arm(st, 4.0, costs)
    a1 = E19S.walk_arm(st, 4.4, costs)
    ref_e = json.loads((C.ROOT / "data" / "research" / "edge19" / "res.json").read_text(encoding="utf-8"))["stop"]["cells"]
    rb_e = {}
    for k, e in enumerate(C.SEGS):
        M = E19S.seg_matrix(a0, a1, e, 30)
        c = E19.flip_test(M, np.random.default_rng(E19.SEED + 1000 + k))
        s = M.sum(0)
        r = ref_e[e]
        lo, hi = C.ERAS[e]
        mine = sorted((int(t["entry_ms"]), round(float(t["net_r"]), 12)) for t in closed if lo <= t["entry_ms"] < hi)
        m0 = (a0["entry_ms"] >= lo) & (a0["entry_ms"] < hi)
        theirs = sorted(zip(a0["entry_ms"][m0].tolist(), np.round(a0["R"][m0], 12).tolist(), strict=True))
        rb_e[e] = {"D": c["D"], "D_stored": r["D"], "p_hi": c["p_hi"], "p_hi_stored": r["p_hi"], "p_lo": c["p_lo"], "p_lo_stored": r["p_lo"],
                   "n0": int(s[1]), "n0_stored": r["n0"], "n1": int(s[3]), "n1_stored": r["n1"], "meanR0": float(s[0] / s[1]), "meanR0_stored": r["meanR0"],
                   "meanR1": float(s[2] / s[3]), "meanR1_stored": r["meanR1"],
                   "max_diff": max(abs(c["D"] - r["D"]), abs(c["p_hi"] - r["p_hi"]), abs(c["p_lo"] - r["p_lo"]), abs(s[0] / s[1] - r["meanR0"]), abs(s[2] / s[3] - r["meanR1"])),
                   "stepper_equals_walk": bool(mine == [(int(a), float(b)) for a, b in theirs]), "n_stepper": len(mine)}
    C.log("[a] RB-1 EDGE19", rb_e)
    # ---- RB-1 (iv): the time-stop exit reproduces TSTOP's r72 on the winners (values TSTOP already used)
    diffs, n_cmp = [], 0
    for t, x in zip(closed, ec, strict=True):
        if x["net_r"] > 0 and x.get("r72") is not None:
            r, fired = B.time_stop_r(t, st["data"][t["symbol"]]["path"], C.TS_H)
            n_cmp += 1
            diffs.append(abs(r - x["r72"]) if fired else np.inf)
    rb_r72 = {"n": n_cmp, "max_abs_diff": float(max(diffs)) if diffs else None}
    C.log("[a] RB-1 r72", rb_r72)
    # ---- counts (hold times only)
    cnt = {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        tt = [t for t in closed if lo <= t["entry_ms"] < hi]
        fire = {str(int(h)): sum(B.time_stop_exit(st["data"][t["symbol"]]["path"]["ts"], t["entry_ms"], t["exit_ms"], h) is not None for t in tt)
                for h in (C.TS_H, *C.ARM_H, *C.ARM_H_POSTHOC)}
        cnt[e] = {"closed": len(tt), "open": sum(lo <= o["entry_ms"] < hi for o in opened), "fires": fire,
                  "entry_days": int(len({t["entry_ms"] // C.DAY for t in tt})), "blocks": int(len({(t["entry_ms"] // C.DAY - lo // C.DAY) // C.BLOCK_D for t in tt}))}
    C.log("[a] counts", cnt)
    # ---- PS-1(d) real-noise nulls and IP-1 power
    null, power, nulls = {}, {}, {}
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        tt = [t for t in closed if lo <= t["entry_ms"] < hi]
        R = np.asarray([t["net_r"] for t in tt], float)
        blk = C.block_ids(np.asarray([t["entry_ms"] for t in tt], np.int64), lo)
        u, inv = np.unique(blk, return_inverse=True)
        n_b = np.bincount(inv).astype(float)
        null[e], power[e], Ps = {}, {}, []
        for sgn, name in ((-1.0, "left"), (1.0, "right")):
            x = sgn * (R - R.mean())
            d_b = np.bincount(inv, weights=x)
            rng = np.random.default_rng(C.SEED + 100 + 10 * k + (sgn > 0))
            W, Wn = C.boot_worlds(d_b, n_b, N_WORLD, rng)
            Pf = C.calib_p(W, Wn, rng, "flip", N_FLIP_SIM)
            Pb = C.calib_p(W, Wn, rng, "boot_t", N_BOOT_SIM)
            Ps.append(Pb)
            if name == "left":
                Wl, Wln = W, Wn
            else:
                Wr, Wrn = W, Wn
            null[e][name] = {"flip_0.05": C.rates(Pf, 0.05), "boot_t_0.05": C.rates(Pb, 0.05), "boot_t_grid": {str(a): C.rates(Pb, a) for a in C.ALPHA_GRID},
                             "blocks": int(len(u))}
        a_e = C.calibrated_alpha(Ps)
        null[e]["boot_t_calibrated_alpha"] = a_e
        # amendment 1: design-null thresholds on the studentized statistic t (scale-free) from the real-noise worlds (both skews);
        # thresholds on D itself (scale of the proxy) are a companion
        (Dl, tl), (Dr, tr_) = C.t_stat(Wl, Wln), C.t_stat(Wr, Wrn)
        thr = C.design_thresholds([tl, tr_])
        thr_D = C.design_thresholds([Dl, Dr])
        nulls[e] = {"t_left": tl, "t_right": tr_, "D_left": Dl, "D_right": Dr}
        null[e]["design_t"] = {**thr, "false_pass": {"left": float(np.mean(tl > thr["hi"])), "right": float(np.mean(tr_ > thr["hi"]))},
                               "false_contra": {"left": float(np.mean(tl < thr["lo"])), "right": float(np.mean(tr_ < thr["lo"]))}}
        null[e]["design_D_companion"] = thr_D
        # IP-1 power: the left (realistic) worlds shifted by the pre-stated effect per trade, t recomputed, against the t thresholds
        _, tc = C.t_stat(Wl + C.TS_EFFECT_CONTRA * Wln, Wln)
        _, tp = C.t_stat(Wl + C.TS_EFFECT_PASS * Wln, Wln)
        _, tcr = C.t_stat(Wr + C.TS_EFFECT_CONTRA * Wrn, Wrn)
        _, t5 = C.t_stat(Wl + C.TS_EFFECT_SEEN * Wln, Wln)
        power[e] = {"contra_at_-0.10": float(np.mean(tc < thr["lo"])), "pass_at_+0.02": float(np.mean(tp > thr["hi"])), "contra_at_-0.10_right": float(np.mean(tcr < thr["lo"])),
                    "contra_at_-0.50_seen_informed": float(np.mean(t5 < thr["lo"]))}
        C.log(f"[a] {e}: flip@.05 L {null[e]['left']['flip_0.05']} R {null[e]['right']['flip_0.05']}; boot_t@.05 L {null[e]['left']['boot_t_0.05']} "
              f"R {null[e]['right']['boot_t_0.05']}; boot_t alpha {a_e}; design_t {null[e]['design_t']}; D thr {thr_D['lo']:.3f}/{thr_D['hi']:.3f}; power {power[e]}")
    power["joint_IS_contra_any"] = float(1 - np.prod([1 - power[e]["contra_at_-0.10"] for e in C.TS_IS]))
    power["joint_IS_pass"] = float(np.prod([power[e]["pass_at_+0.02"] for e in C.TS_IS]))
    out = {"symbols": st["symbols"], "rb1_tstop": rb_t, "rb1_edge19": rb_e, "rb1_r72": rb_r72, "counts": cnt, "null": null, "power": power,
           "costs": costs, "n_closed": len(closed), "n_open": len(opened)}
    C.save("premise_a.json", out)
    C.save("premise_nulls_a.json", nulls)
    return out


# ============================================================================ b
def books_for(cd: dict, oidx: np.ndarray, K: B.Classes, keep_open: bool = False) -> dict:
    return {arm: B.run_book(cd, oidx, K.table(arm), keep_open=keep_open) for arm in ("none", "sector", C.PART, C.PART_ARM)}


def clusblock_counts(cd: dict, oidx: np.ndarray, K: B.Classes, bk: dict) -> dict:
    """D-CLUSBLOCK (no R): per era, per book: candidates, admitted, blocked by slots / clause; the static footprint on the
    no-clause book; the sector-vs-cluster admitted overlap."""
    tabs = {arm: K.table(arm) for arm in ("sector", C.PART, C.PART_ARM)}
    out = {}
    for e in C.SEGS:
        m = B.era_mask(cd, e)
        row = {"candidates": int(m.sum())}
        for arm, r in bk.items():
            row[arm] = {"admitted": int((r["admitted"] & m).sum()), "blocked_slots": int(((r["why"] == 1) & m).sum()),
                        "blocked_clause": int(((r["why"] == 2) & m).sum())}
        ref = bk["none"]
        fp = {}
        idx = np.flatnonzero(ref["admitted"] & m)
        flags = {arm: np.array([B.conflict(tabs[arm], int(oidx[i]), cd["sym"][i], ref["open"][i]) for i in idx], bool) for arm in tabs}
        for cl in (C.PART, C.PART_ARM):
            a, b = flags["sector"], flags[cl]
            fp[cl] = {"sector_refuses": int(a.sum()), "cluster_refuses": int(b.sum()), "both": int((a & b).sum()), "sector_only": int((a & ~b).sum()),
                      "cluster_only": int((~a & b).sum()), "either": int((a | b).sum()), "no_clause_admitted": int(len(idx))}
        row["static_footprint_on_no_clause_book"] = fp
        for cl in (C.PART, C.PART_ARM):
            a, b = bk["sector"]["admitted"] & m, bk[cl]["admitted"] & m
            row[f"overlap_sector_vs_{cl}"] = {"both": int((a & b).sum()), "sector_only": int((a & ~b).sum()), "cluster_only": int((~a & b).sum())}
        out[e] = row
    return out


def pair_cells(cd: dict, oidx: np.ndarray, t0: list, t1: list, rng, shift: float = 0.0, flip: bool = True) -> dict:
    """One pair of books (tables t0, t1): per era D = S_1 - S_0 (net R per day), its studentized t over every 30-day block of the
    era, the ideation's flip test, the count of differing admissions; shift: +shift R per arm-1 book trade added to arm 1's own
    trades (power)."""
    a0 = B.run_book(cd, oidx, t0)["admitted"]
    a1 = B.run_book(cd, oidx, t1)["admitted"]
    out = {}
    for e in C.SEGS:
        R = cd["R"]
        m = B.era_mask(cd, e) & np.isfinite(R)
        if shift:
            own = m & a1 & ~a0
            n1 = int((m & a1).sum())
            if own.sum() > 0:
                R = R.copy()
                R[own] = R[own] + shift * n1 / own.sum()
        ev = B.era_block_vec(cd, a0, a1, e, R)
        D, t = C.t_stat(ev["d_all"], ev["w_all"])
        out[e] = {"D": float(D[0]), "t": float(t[0]), "n_diff": int(((a0 ^ a1) & m).sum()), "n1": ev["n1"], "days": float(ev["w_all"].sum())}
        if flip:
            f = C.flip_test(ev["d_all"], float(ev["w_all"].sum()), rng, N_FLIP_SIM)
            out[e]["flip_pass"], out[e]["flip_contra"] = f["pass"], f["contra"]
    return out


def part_b() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.redata import sect as RS

    st, closed, opened = _load()
    labels = RS.effective_labels()
    K = B.Classes(st["symbols"], labels)
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L))
    oidx = K.origin_index(cd["entry_ms"])
    bk = books_for(cd, oidx, K, keep_open=True)
    cnt = clusblock_counts(cd, oidx, K, bk)
    C.log("[b] D-CLUSBLOCK counts", cnt)
    cls_stats = {"origins": int(len(K.origin_ms)), "labelled_symbols": sorted(K.labels), "unlabelled_symbols": sorted(set(st["symbols"]) - set(K.labels)),
                 "btc_beta_per_origin": {C.iso(int(o))[:7]: len(K.bb[q]) for q, o in enumerate(K.origin_ms)},
                 "lab_members_per_origin": {C.iso(int(o))[:7]: len(K.parts[C.PART][q]) for q, o in enumerate(K.origin_ms)}}
    # ---- PS-1(d): placebo pairs (exchangeable arms with the real footprint); registered reading = t thresholds (amendment 1)
    null, tnull, dnull = {}, {}, {}
    for name, arm, n_pair, off in (("cluster_structure", C.PART, N_PAIR, 0), ("sector_structure", "sector", N_PAIR_SECTOR, 1)):
        rng = np.random.default_rng(C.SEED + 300 + off)
        rows = []
        for _ in range(n_pair):
            rows.append(pair_cells(cd, oidx, K.table(arm, K.permuted(arm, rng)), K.table(arm, K.permuted(arm, rng)), rng))
        tnull[name] = {e: np.asarray([r[e]["t"] for r in rows]) for e in C.SEGS}
        dnull[name] = {e: np.asarray([r[e]["D"] for r in rows]) for e in C.SEGS}
        null[name] = {e: {"flip_false_pass": float(np.mean([r[e]["flip_pass"] for r in rows])), "flip_false_contra": float(np.mean([r[e]["flip_contra"] for r in rows])),
                          "n_diff_median": float(np.median([r[e]["n_diff"] for r in rows])), "n_diff_zero_share": float(np.mean([r[e]["n_diff"] == 0 for r in rows])),
                          "t_q05": float(np.nanpercentile(tnull[name][e], 5)), "t_q95": float(np.nanpercentile(tnull[name][e], 95)),
                          "D_sd": float(np.nanstd(dnull[name][e], ddof=1))} for e in C.SEGS}
        null[name]["n_pair"] = n_pair
        C.log(f"[b] null {name}", null[name])
    design = {}
    for e in C.SEGS:
        ns = [tnull["cluster_structure"][e], tnull["sector_structure"][e]]
        thr = C.design_thresholds(ns)
        design[e] = {**thr, "false_pass": {k: float(np.mean(tnull[k][e] > thr["hi"])) for k in tnull},
                     "false_contra": {k: float(np.mean(tnull[k][e] < thr["lo"])) for k in tnull}}
    C.log("[b] design t thresholds", design)
    # ---- IP-1 power: placebo pairs + 0.02 R per book trade on arm 1's own trades, against the t thresholds
    rng = np.random.default_rng(C.SEED + 400)
    tp = {e: [] for e in C.SEGS}
    for _ in range(N_POWER):
        pc = pair_cells(cd, oidx, K.table(C.PART, K.permuted(C.PART, rng)), K.table(C.PART, K.permuted(C.PART, rng)), rng, shift=C.CC_EFFECT, flip=False)
        for e in C.SEGS:
            tp[e].append(pc[e]["t"])
    power = {e: float(np.mean(np.asarray(tp[e]) > design[e]["hi"])) for e in C.SEGS}
    power["joint_IS"] = float(np.mean(np.all([np.asarray(tp[e]) > design[e]["hi"] for e in C.CC_IS], axis=0)))
    power["n"] = N_POWER
    C.log("[b] power", power)
    C.save("premise_nulls_b.json", {"t": tnull, "D": dnull})
    out = {"counts_clusblock": cnt, "classes": cls_stats, "null": null, "design_t": design, "power": power, "n_candidates": int(len(cd["sym"])),
           "labels_used": {s: labels.get(s) for s in st["symbols"]}}
    C.save("premise_b.json", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_tstop_counts_exact": all(pa["rb1_tstop"][e][k] == pa["rb1_tstop"][e][k + "_stored"] for e in C.SEGS for k in ("n", "closed_winners", "losers")),
        "rb1_tstop_r_after_72_exact": all(pa["rb1_tstop"][e]["share_diff"] < 1e-9 for e in C.SEGS),
        "rb1_tstop_winner_counts_match_report": all(pa["rb1_tstop"][e]["n"] == C.RB1_TSTOP[e] for e in C.SEGS),
        "rb1_edge19_exact": all(pa["rb1_edge19"][e]["max_diff"] < 1e-9 and pa["rb1_edge19"][e]["n0"] == pa["rb1_edge19"][e]["n0_stored"]
                                and pa["rb1_edge19"][e]["n1"] == pa["rb1_edge19"][e]["n1_stored"] for e in C.SEGS),
        "rb1_signal_exit_stepper_equals_walk": all(pa["rb1_edge19"][e]["stepper_equals_walk"] for e in C.SEGS),
        "rb1_r72_exact": pa["rb1_r72"]["n"] > 0 and pa["rb1_r72"]["max_abs_diff"] is not None and pa["rb1_r72"]["max_abs_diff"] < 1e-9,
        "ts_trades_ge_100": all(pa["counts"][e]["closed"] >= 100 for e in C.SEGS),
        # real-noise calibration (both skews): nominal 5 %; Monte Carlo SE about 0.7 pp at 1,000 worlds
        # amendment 1: the registered reading is the studentized block bootstrap at the calibrated alpha (both skews <= 5 %)
        "ts_design_null_calibrated": all(max(pa["null"][e]["design_t"]["false_pass"].values()) <= 0.05 and max(pa["null"][e]["design_t"]["false_contra"].values()) <= 0.05
                                         for e in C.SEGS),
        "cc_candidates_ge_500": pb["n_candidates"] >= 500,
        "cc_clause_binds_IS": all(pb["counts_clusblock"][e][C.PART]["blocked_clause"] > 0 and pb["counts_clusblock"][e]["sector"]["blocked_clause"] > 0 for e in C.CC_IS),
        # placebo samples of 500 / 250: a threshold at one null's q95 can leave 5.2 % above it in the other (Monte Carlo SE 1.4 pp)
        "cc_design_null_calibrated": all(max(pb["design_t"][e]["false_pass"].values()) <= 0.06 and max(pb["design_t"][e]["false_contra"].values()) <= 0.06 for e in C.SEGS),
    }
    rel = ["data/research/tstop/res_bn.json", "data/research/edge19/res.json", "data/research/clusx/clusters_bn1h.json", "config/sectors.yaml"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    rel += [p.relative_to(C.ROOT).as_posix() for s in pa["symbols"] for p in [C.ROOT / "data" / "research" / "casclong" / "bn1h_refresh" / f"{s}.parquet"] if p.is_file()]
    out = {"id": "D-EDGE20-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"block_days": C.BLOCK_D, "reading": "block label-swap randomisation test, 10,000 swaps, one-sided 0.05", "slots": C.SLOTS,
                          "partition": C.PART, "partition_arm": C.PART_ARM, "book_start": C.iso(C.BOOK_START)},
           "power": {"tstop72": pa["power"], "cluscap": pb["power"]}, "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"OVL-TSTOP72-WS16-L": pa["power"]["HO"]["contra_at_-0.10"] < 0.5, "OVL-CLUSCAP-WS16-L": pb["power"]["HO"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["power"], out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "b", "assemble"]:
        {"a": part_a, "b": part_b, "assemble": assemble}[part]()
