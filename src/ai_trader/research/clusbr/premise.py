"""D-CLUSBR-P (CLUSBR premise; descriptive): point-in-time breadth, RB-1 reproductions, the breadth census, PS-1(d) real-design
nulls and IP-1 power for MEC-CLUSBR-BY and OVL-CLUSBR-BOOK-BY, committed alone before registration and before any CLUSBR
statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusbr.premise features | rb1 | nulls | book | assemble

features  the sign table (each universe coin's trailing 30-day return sign at every stream entry instant, casclong/by1h read only),
          the real breadth under the 'unlab' partition (registered) and the 'all' partition (arm), the mates' open-signal breadth
          (arm), SPECLIQ's hedged R (features.npz, sha-gated) -> features.npz and features.json (COUNTS ONLY: no R is summarised).
rb1       BYSTREAM's 14,222 / 3,032 same-cluster same-direction pairs and BYBOOK's joint stops among them (p_same 15.4 %; pbar 7.7 %
          as stored), BYBOOK's admitted counts, and SPECLIQ's registered cells (specliq.run.liq_side / book, frozen) against
          data/research/specliq/res.json.
nulls     MEC: null t* per family (CLUSRISK's three structures uncentred; perm30 centred, dayshift, whole-block bootstrap +-;
          1,000 worlds each) for net R (registered) and hedged R (arm); lines; sizes; the ideation's structure-only rule and the
          bare CR1 t on the other families; IP-1 power. The real D is NOT computed.
book      OVL: null t* per family (placebo breadth from renamed / persistent-random partitions, breadth permuted within 30-day blocks,
          day-shifted breadth, the within-day arrival replay centred, whole-block bootstrap +-; 400 worlds each), lines, power,
          admitted / differing counts (counts only). The real book D is NOT computed.
assemble  checks, registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C


def _stream():
    from ai_trader.research.bystream import common as BS

    BS.gate()
    return BS.read_stream(), BS.load("premise.json")


def _feat() -> dict:
    f = np.load(C.OUT / "features.npz", allow_pickle=True)
    return {k: f[k] for k in f.files}


def _open_side_table(S: dict, usyms: list[str], times: np.ndarray) -> np.ndarray:
    """OS[time, coin] = side of a stream trade open on the coin at the instant (entry <= t < exit; entries at t are known at the
    same 4h close); 0 when none."""
    ux = {s: i for i, s in enumerate(usyms)}
    OS = np.zeros((len(times), len(usyms)), np.int8)
    for i in range(len(S["entry_ms"])):
        k = ux.get(S["symbol"][i], -1)
        if k < 0:
            continue
        a = np.searchsorted(times, S["entry_ms"][i], side="left")
        b = np.searchsorted(times, S["exit_i"][i], side="left")
        OS[a:b, k] = S["side"][i]
    return OS


# ============================================================================ features
def features() -> dict:
    from ai_trader.research.specliq import common as SQ

    S, _ = _stream()
    SQ.gate()
    rows = C.load_rows()
    usyms = C.universe(rows, S)
    times = np.unique(S["entry_ms"].astype(np.int64))
    SG, missing = C.sign_table(usyms, times)
    Fr = C.frame(S, rows, SG, times, usyms)
    side = S["side"].astype(np.int64)
    br = C.breadth(Fr["T"][C.PART], Fr["q"], Fr["j"], Fr["tau"], side, SG)
    br_all = C.breadth(Fr["T"][C.PART_ARM], Fr["q"], Fr["j"], Fr["tau"], side, SG)
    OS = _open_side_table(S, usyms, times)
    # signal breadth (arm): mates of the same 'unlab' cluster with an open same-side stream trade at t (all mates counted)
    sg_br = C.breadth(Fr["T"][C.PART], Fr["q"], Fr["j"], Fr["tau"], side, np.where(OS == 0, 0, OS).astype(np.int8), min_valid=0)
    sq = np.load(SQ.OUT / "features.npz", allow_pickle=False)
    hR = sq["hR"]
    C.guard(C.OUT / "features.npz")
    np.savez_compressed(C.OUT / "features.npz", SG=SG, times=times, usyms=np.asarray(usyms), B=br["B"], qual=br["qual"], size=br["size"],
                        nval=br["nval"], nmatch=br["nmatch"], B_all=br_all["B"], qual_all=br_all["qual"], SB=sg_br["B"], SB_qual=sg_br["qual"],
                        hR=hR, q=Fr["q"], j=Fr["j"], tau=Fr["tau"])
    dz = C.design(S)
    f, a = C.groups(br)
    cen = {}
    for sg in C.SEG_LIST:
        m = dz["seg"] == sg
        mc = m & dz["closed"]
        cen[sg] = {"trades": int(m.sum()), "closed": int(mc.sum()), "before_first_origin": int((m & (Fr["q"] < 0)).sum()),
                   "in_partition": int((m & (br["size"] > 0)).sum()), "cluster_ge3": int((m & (br["size"] >= 3)).sum()),
                   "qualified": int((m & br["qual"]).sum()), "qualified_closed": int((mc & br["qual"]).sum()),
                   "F_closed": int((mc & f).sum()), "A_closed": int((mc & a).sum()),
                   "F_short": int((mc & f & (side < 0)).sum()), "A_short": int((mc & a & (side < 0)).sum()),
                   "F_long": int((mc & f & (side > 0)).sum()), "A_long": int((mc & a & (side > 0)).sum()),
                   "giant_ge20_closed": int((mc & br["qual"] & (br["size"] >= 20)).sum()),
                   "small_3_19_closed": int((mc & br["qual"] & (br["size"] < 20)).sum()),
                   "B_quantiles": [float(x) for x in np.nanpercentile(br["B"][mc & br["qual"]], [5, 25, 50, 75, 95])] if (mc & br["qual"]).any() else None,
                   "B_exact_half": int((mc & br["qual"] & (br["B"] == 0.5)).sum()),
                   "nval_median": float(np.median(br["nval"][mc & br["qual"]])) if (mc & br["qual"]).any() else None,
                   "coins_qualified": int(len(set(S["symbol"][mc & br["qual"]].tolist()))),
                   "blocks_qualified": int(len(np.unique(dz["blk"][mc & br["qual"]]))),
                   "all_partition_qualified_closed": int((mc & br_all["qual"]).sum()),
                   "all_F_closed": int((mc & br_all["qual"] & (br_all["B"] >= 0.5)).sum()),
                   "signal_breadth_qual_closed": int((mc & sg_br["qual"]).sum()),
                   "signal_any_mate_closed": int((mc & sg_br["qual"] & (sg_br["B"] > 0)).sum()),
                   "hR_finite_qualified_closed": int((mc & br["qual"] & np.isfinite(hR)).sum())}
    inval = float(np.mean(SG == C.INVALID))
    out = {"census": cen, "universe": len(usyms), "times": int(len(times)), "missing_by1h": missing, "sign_invalid_share": inval,
           "partition": C.PART, "origins": len(rows)}
    C.save("features.json", out)
    C.log("[features]", cen, inval, len(missing))
    return out


# ============================================================================ rb1
def rb1() -> dict:
    import json

    from ai_trader.research.bybook import common as BB
    from ai_trader.research.clusrisk import common as CR
    from ai_trader.research.specliq import common as SQ
    from ai_trader.research.specliq import premise as SP
    from ai_trader.research.specliq import run as SR

    S, bp = _stream()
    rows = C.load_rows()
    PF = BB.pair_frame(S, rows)
    J = CR.joint_stop(S["why"], S["exit_i"], PF["a"], PF["b"], BB.WIN_H)
    bres = json.loads((C.ROOT / "data" / "research" / "bybook" / "res.json").read_text(encoding="utf-8"))
    pairs = {}
    for sg in C.SEG_LIST:
        base = np.flatnonzero((PF["seg"] == sg) & PF["same"])
        el, s = BB.same_in(PF["T"][BB.PART], PF, base)
        idx, s = base[el], s[el]
        x, n = int((J[idx] & s).sum()), int(s.sum())
        ref = bres["MEC-CLUS-JOINTSTOP-BY"]["cells"][sg]
        pairs[sg] = {"same_cluster_same_dir": n, "bystream_stored": bp["counts"][sg]["unlab"]["same_cluster_same_dir"],
                     "joint_stops": x, "bybook_joint_stops": ref["joint_stops_same"], "p_same": x / n, "bybook_p_same": ref["p_same"],
                     "pbar_stored": ref["pbar"]}
    pairs_ok = all(pairs[s]["same_cluster_same_dir"] == pairs[s]["bystream_stored"] and pairs[s]["joint_stops"] == pairs[s]["bybook_joint_stops"]
                   and abs(pairs[s]["p_same"] - pairs[s]["bybook_p_same"]) < 1e-12 for s in C.SEG_LIST)
    cd = BB.candidates(S)
    adm = BB.run_book(cd, C.SLOTS)["admitted"]
    fin = np.isfinite(cd["R"])
    adm_n = {sg: {"admitted": int((BB.seg_mask(cd, S, sg) & adm).sum()), "admitted_closed": int((BB.seg_mask(cd, S, sg) & adm & fin).sum())}
             for sg in C.SEG_LIST}
    # BYBOOK's stored nA counts CLOSED admitted trades (finite R); the first version of this check compared all admitted (fixed)
    adm_ok = all(adm_n[sg]["admitted_closed"] == bres["MEC-REFUSED-BY"]["cells"][sg]["nA"] for sg in C.SEG_LIST)
    spr = SQ.gate()
    F = SP._feat()
    liq, side = SR.liq_side(S, F, spr)
    bk = SR.book(S, F, spr)
    sres = SQ.load("res.json")
    sq = {}
    for hid, mine in (("MEC-SPECA-LIQ-BY", liq), ("MEC-SPECA-SIDE-BY", side), ("OVL-SPECA-LIQBOOK-BY", bk)):
        sq[hid] = {sg: float(max(abs(mine["cells"][sg][k] - sres[hid]["cells"][sg][k]) for k in ("D", "se", "t"))) for sg in C.SEG_LIST}
        sq[hid]["verdicts_equal"] = mine["verdicts"] == sres[hid]["verdicts"]
    sq_ok = all(sq[h][s] < 1e-12 for h in sq for s in C.SEG_LIST) and all(sq[h]["verdicts_equal"] for h in sq)
    out = {"pairs": pairs, "pairs_ok": bool(pairs_ok), "bybook_admitted": adm_n, "bybook_admitted_ok": bool(adm_ok), "specliq": sq, "specliq_ok": bool(sq_ok)}
    C.save("premise_rb1.json", out)
    C.log("[rb1]", pairs, adm_n, sq)
    return out


# ============================================================================ nulls (MEC)
def struct_worlds(S: dict, Fe: dict, dz: dict, T: np.ndarray, ys: dict, fam: str, n_world: int, rng) -> dict:
    """Null (D, se, t) per segment and outcome under placebo partitions: breadth recomputed from the placebo mates' real returns."""
    side = S["side"].astype(np.int64)
    res = {sg: {k: {"D": [], "se": [], "t": []} for k in ys} for sg in C.SEG_LIST}
    for _ in range(n_world):
        Cw = C.placebo(T, rng, fam)
        br = C.breadth(Cw, Fe["q"], Fe["j"], Fe["tau"], side, Fe["SG"])
        f, a = C.groups(br)
        for sg in C.SEG_LIST:
            for k, y in ys.items():
                u = (dz["seg"] == sg) & dz["closed"] & np.isfinite(y)
                st = C.diff(y, f & u, a & u, dz["blk"])
                for kk in ("D", "se", "t"):
                    res[sg][k][kk].append(st[kk])
    return {sg: {k: {kk: np.asarray(v, float) for kk, v in d.items()} for k, d in res[sg].items()} for sg in C.SEG_LIST}


def _size(v: dict, thr: dict) -> dict:
    t = v["t"]
    return {"false_pass": float(np.nanmean(t > thr["hi"])), "false_contra": float(np.nanmean(t < thr["lo"])),
            "bare_t_false_pass": float(np.nanmean(t > 1.645)), "bare_t_false_contra": float(np.nanmean(t < -1.645)),
            "t_q05": float(np.nanpercentile(t, 5)), "t_q95": float(np.nanpercentile(t, 95)), "se_median": float(np.nanmedian(v["se"]))}


def nulls() -> dict:
    from ai_trader.research.specliq import common as SQ

    S, _ = _stream()
    Fe = _feat()
    rows = C.load_rows()
    Fr = C.frame(S, rows, Fe["SG"], Fe["times"], list(Fe["usyms"]))
    dz = C.design(S)
    ys = {"R": S["R"], "hR": Fe["hR"]}
    br = {"B": Fe["B"], "qual": Fe["qual"]}
    f0, a0 = C.groups(br)
    coin = Fr["symcode"]
    rng = np.random.default_rng(C.SEED)
    W = {fam: struct_worlds(S, Fe, dz, Fr["T"][C.PART], ys, fam, C.N_WORLD, rng) for fam in C.STRUCT_FAMS}
    C.log("[nulls] structure worlds done")
    out, store = {}, {}
    for sg in C.SEG_LIST:
        out[sg], store[sg] = {}, {}
        for k, y in ys.items():
            u = (dz["seg"] == sg) & dz["closed"] & np.isfinite(y)
            ix = np.flatnonzero(u & (f0 | a0))
            lab = np.where(f0[ix], 1, 0).astype(np.int64)
            T = {fam: W[fam][sg][k] for fam in C.STRUCT_FAMS}
            for fam in C.CENTRED_FAMS:
                T[fam] = SQ.t_worlds(fam, y[ix], lab, 1, 0, dz["blk"][ix], dz["wk"][ix], dz["day"][ix], coin[ix], dz["nd"][sg], rng, C.N_WORLD)
            thr = SQ.lines({f: v["t"] for f, v in T.items()})
            size = {f: _size(v, thr) for f, v in T.items()}
            # the ideation's rule alone: the widest of the three structure lines, read on the centred families
            ths = SQ.lines({f: T[f]["t"] for f in C.STRUCT_FAMS})
            ide = {f: {"false_pass": float(np.nanmean(T[f]["t"] > ths["hi"])), "false_contra": float(np.nanmean(T[f]["t"] < ths["lo"]))} for f in C.CENTRED_FAMS}
            # and the centred families' widest line read on the structure worlds
            thc = SQ.lines({f: T[f]["t"] for f in C.CENTRED_FAMS})
            cen_rule = {f: {"false_pass": float(np.nanmean(T[f]["t"] > thc["hi"])), "false_contra": float(np.nanmean(T[f]["t"] < thc["lo"]))} for f in C.STRUCT_FAMS}
            struct_centre = {f: float(np.nanmean(T[f]["t"])) for f in C.STRUCT_FAMS}
            pw = {str(e): {f: SQ.power(v, thr["hi"], e) for f, v in T.items()} for e in C.EFFECTS}
            for e in C.EFFECTS:
                pw[str(e)]["min"] = min(pw[str(e)][f] for f in C.MEC_FAMS)
                pw[str(e)]["min_haircut"] = C.HAIRCUT * pw[str(e)]["min"]
            out[sg][k] = {"n_used": int(len(ix)), "nF": int(lab.sum()), "nA": int((lab == 0).sum()), "G": int(len(np.unique(dz["blk"][ix]))),
                          "lines": thr, "structure_only_lines": ths, "centred_only_lines": thc, "size": size,
                          "ideation_rule_on_centred": ide, "centred_rule_on_structure": cen_rule, "structure_centre_t": struct_centre, "power": pw}
            store[sg][k] = {f: v["t"] for f, v in T.items()}
            C.log(f"[nulls] {sg} {k}: n {len(ix)} lines {thr} struct-only {ths} centred-only {thc} ide {ide} cen_rule {cen_rule} power {pw}")
    C.save("premise_nulls.json", out)
    C.save("premise_nulls_t.json", store)
    return out


# ============================================================================ book (OVL)
def _bfill(Fe: dict) -> np.ndarray:
    return np.where(Fe["qual"], Fe["B"], 0.5)


def book_worlds(S: dict, Fe: dict, slots: int, fams, n_world: int, rng) -> tuple[dict, dict]:
    from ai_trader.research.specliq import common as SQ

    SQ.book_setup(S)
    rs = C.rsig(S)
    rows = C.load_rows()
    Fr = C.frame(S, rows, Fe["SG"], Fe["times"], list(Fe["usyms"]))
    grids = {sg: SQ.seg_days(S, sg) for sg in C.SEG_LIST}
    base = C.real_base(S, slots, rs, grids)
    sym = Fr["symcode"]
    side = S["side"].astype(np.int64)
    Bf = _bfill(Fe)
    e = S["entry_ms"].astype(np.int64)
    blk = (e // C.DAY - C.BS.BY_START // C.DAY) // C.BLOCK_D
    day = e // C.DAY - (e // C.DAY).min()
    nd = int(day.max() + 1)
    allq = np.ones(len(e), bool)
    res = {f: {sg: {"D": [], "se": [], "t": []} for sg in C.SEG_LIST} for f in fams}
    for f in fams:
        if f.startswith("blockboot"):
            real = C.book_diff(S, C.breadth_rank(Fe["B"], Fe["qual"], sym), slots, rs, grids, base)
            for sg in C.SEG_LIST:
                w = SQ.book_blockboot(real[sg]["dd"], rng, n_world, 1.0 if f.endswith("+") else -1.0)
                for k in ("D", "se", "t"):
                    res[f][sg][k] = list(w[k])
            continue
        for _ in range(n_world):
            if f == "replay":
                ne, nx, tie = C.replay_entries(S, rng)
                rb = np.empty(len(e), np.int64)
                rb[np.lexsort((tie, -Bf))] = np.arange(len(e))
                bd = C.book_diff(S, rb, slots, rs, grids, None, ne, nx, tie)
            else:
                if f in ("rename", "relabel_p"):
                    br = C.breadth(C.placebo(Fr["T"][C.PART], rng, f), Fr["q"], Fr["j"], Fr["tau"], side, Fe["SG"])
                    rk = C.breadth_rank(br["B"], br["qual"], sym)
                elif f == "perm30":
                    rk = C.breadth_rank(SQ.perm_within(Bf, blk, rng), allq, sym)
                elif f == "dayshift":
                    rk = C.breadth_rank(SQ.shift_labels(Bf, day, nd, int(rng.integers(C.SHIFT_MIN_D, nd - C.SHIFT_MIN_D)), rng), allq, sym)
                else:
                    raise ValueError(f)
                bd = C.book_diff(S, rk, slots, rs, grids, base)
            for sg in C.SEG_LIST:
                st = SQ.book_t(bd[sg]["dd"])
                for k in ("D", "se", "t"):
                    res[f][sg][k].append(st[k])
    for f in fams:
        for sg in C.SEG_LIST:
            for k in ("D", "se", "t"):
                res[f][sg][k] = np.asarray(res[f][sg][k], float)
        if f == "replay":
            for sg in C.SEG_LIST:
                res[f][sg]["D"] = res[f][sg]["D"] - np.nanmean(res[f][sg]["D"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    res[f][sg]["t"] = res[f][sg]["D"] / res[f][sg]["se"]
    real = C.book_diff(S, C.breadth_rank(Fe["B"], Fe["qual"], sym), slots, rs, grids, base)
    cnt = {}
    for sg in C.SEG_LIST:
        lo, hi = C.SEGS[sg]
        ins = lambda s: {i for i in s if lo <= e[i] < hi}  # noqa: E731
        a1, a0 = ins(real["adm1"]), ins(real["adm0"])
        cnt[sg] = {"breadth_admitted": len(a1), "firstcome_admitted": len(a0), "admitted_only_breadth": len(a1 - a0),
                   "admitted_only_firstcome": len(a0 - a1), "days": grids[sg][1], "days_differ": int((np.abs(real[sg]["dd"]) > 1e-12).sum())}
    return res, cnt


def book() -> dict:
    from ai_trader.research.specliq import common as SQ

    S, _ = _stream()
    Fe = _feat()
    rng = np.random.default_rng(C.SEED + 500)
    res, cnt = book_worlds(S, Fe, C.SLOTS, C.BOOK_FAMS, C.N_WORLD_BOOK, rng)
    out, store = {"slots": C.SLOTS, "counts": cnt}, {}
    for sg in C.SEG_LIST:
        tn = {f: res[f][sg]["t"] for f in C.BOOK_FAMS}
        thr = SQ.lines(tn)
        size = {f: _size(res[f][sg], thr) for f in C.BOOK_FAMS}
        rq = float(np.nanpercentile(res["replay"][sg]["D"], 95))
        ide = {f: float(np.nanmean(res[f][sg]["D"] > rq)) for f in C.BOOK_FAMS if f != "replay"}
        nchg = cnt[sg]["admitted_only_breadth"] + cnt[sg]["admitted_only_firstcome"]
        per_day = max(cnt[sg]["admitted_only_breadth"], 1) / max(cnt[sg]["days"], 1)
        pw = {str(eff): {f: SQ.power(res[f][sg], thr["hi"], eff * per_day) for f in C.BOOK_FAMS} for eff in C.BOOK_EFFECTS}
        for eff in C.BOOK_EFFECTS:
            pw[str(eff)]["min"] = min(pw[str(eff)][f] for f in C.BOOK_FAMS)
            pw[str(eff)]["min_haircut"] = C.HAIRCUT * pw[str(eff)]["min"]
        out[sg] = {"lines": thr, "size": size, "ideation_rule_false_pass_vs_replay_q95": ide, "power": pw, "changed_admissions": nchg}
        store[sg] = tn
        C.log(f"[book] {sg}: counts {cnt[sg]} lines {thr} ideation {ide} power {pw}")
    arms = {}
    for k in C.SLOT_ARMS:
        r2, c2 = book_worlds(S, Fe, k, ("rename", "perm30"), 200, rng)
        arms[str(k)] = {"counts": c2, "lines": {sg: SQ.lines({f: r2[f][sg]["t"] for f in ("rename", "perm30")}) for sg in C.SEG_LIST}}
        C.log(f"[book] arm {k} slots: {arms[str(k)]}")
    out["arms"] = arms
    C.save("premise_book.json", out)
    C.save("premise_book_t.json", store)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    from ai_trader.research.bystream import common as BS

    ft, rb, nl, bk = C.load("features.json"), C.load("premise_rb1.json"), C.load("premise_nulls.json"), C.load("premise_book.json")
    cal = lambda sz: max(max(v["false_pass"], v["false_contra"]) for v in sz.values()) <= 0.055  # noqa: E731
    checks = {
        "bystream_gate": True,
        "rb1_bystream_same_cluster_pairs": rb["pairs_ok"],
        "rb1_bybook_admitted": rb["bybook_admitted_ok"],
        "rb1_specliq_cells": rb["specliq_ok"],
        "no_by1h_file_missing": len(ft["missing_by1h"]) == 0,
        "every_qualified_closed_trade_has_hR": all(ft["census"][s]["hR_finite_qualified_closed"] == ft["census"][s]["qualified_closed"] for s in C.SEG_LIST),
        "groups_ge_100_IS": ft["census"]["IS"]["F_closed"] >= 100 and ft["census"]["IS"]["A_closed"] >= 100,
        "mec_lines_calibrated": all(cal(nl[s][k]["size"]) for s in C.SEG_LIST for k in ("R", "hR")),
        "book_lines_calibrated": all(cal(bk[s]["size"]) for s in C.SEG_LIST),
        "book_changes_ge_10_IS": bk["IS"]["changed_admissions"] >= 10,
    }
    rel = ["data/research/bystream/stream.parquet", "data/research/bystream/premise.json", "data/research/clusx/clusters_by1h.json",
           "data/research/specliq/features.npz", "data/research/clusbr/features.npz", "data/research/bybook/res.json",
           "data/research/specliq/res.json"]
    out = {"id": "D-CLUSBR-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec_lines": {s: nl[s]["R"]["lines"] for s in C.SEG_LIST}, "mec_lines_hR_arm": {s: nl[s]["hR"]["lines"] for s in C.SEG_LIST},
                          "book_lines": {s: bk[s]["lines"] for s in C.SEG_LIST}, "mec_fams": C.MEC_FAMS, "book_fams": C.BOOK_FAMS,
                          "partition": C.PART, "min_size": C.MIN_SIZE, "min_valid": C.MIN_VALID, "ret_d": C.RET_D, "b_cut": C.B_CUT,
                          "block_d": C.BLOCK_D, "slots": C.SLOTS},
           "power": {"MEC": {s: nl[s]["R"]["power"] for s in C.SEG_LIST}, "MEC_hR": {s: nl[s]["hR"]["power"] for s in C.SEG_LIST},
                     "BOOK": {s: bk[s]["power"] for s in C.SEG_LIST}},
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}, "stream_sha256": BS.load("premise.json")["stream_sha256"]}
    out["ip1"] = {"MEC-CLUSBR-BY-L": nl["HO"]["R"]["power"]["0.4"]["min"] < 0.5, "OVL-CLUSBR-BOOK-BY-L": bk["HO"]["power"]["1.0"]["min"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["features", "rb1", "nulls", "book", "assemble"]:
        {"features": features, "rb1": rb1, "nulls": nulls, "book": book, "assemble": assemble}[part]()
