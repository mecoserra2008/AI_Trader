"""D-CHML-P (CHML premise; descriptive): RB-1 reproductions, feature coverage, runtime / RAM of the pipeline, the no-signal families
the whole walk-forward (model selection included) is re-run in, PS-1(d) false rates of naive rules, lines and IP-1 power; committed
alone before registration and before any CHML statistic (no real-label pipeline is fitted here: every fit below is on a
no-signal world).

    CHML_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chml.premise rb1 time nulls assemble

rb1  EDGE20's frozen stream and walk; chmom.panel.build (frozen). RB-1: EDGE20's closed / open trades per era (560 / 469 / 790 / 131),
     OIEXH's open-state counts per era (states, trades, finite R72, OI classes) from its premise file, CHMOM's stored cells (D_M and t of
     MEC-CHMOM-R72, D_v1, per era; data/research/chmom/res.json) and CHREST's stored cells (D_Z and t of MEC-LZONE-R72 per era;
     data/research/chrest/res.json) recomputed from the frozen code on this panel (these are published statistics, not CHML's).
     Coverage of each feature per origin's training and test rows; VIF; the label base rate per era (counts only). The random-walk
     stop-geometry worlds (chmom.common.rw_world, real side / stop distance / R72 unit) are generated here and cached in scratch.
time one no-signal world (N1) through the full pipeline with every family refitted (timing and peak RSS).
nulls the three no-signal families, each world the whole pipeline (baseline and family choice refitted):
     N1 'shifted labels' (the ideation's null): the target circularly re-paired within symbol, >= 90 days between re-paired states;
     N2 'equal-accuracy pairs': the six non-M features (fund_side, dln_oi, fav24, drv_gap, zone_d, side) re-paired jointly within symbol
        (>= 90 days), labels and the M inputs real: the candidate and the baseline hold the same true information;
     N3 'random-walk stop geometry': labels 1[R72 < 0] from a random-walk world with each state's real stop distance, side and R72 unit;
        its median is the mechanical centre (continuous stop_sig predicts stop-floored losses with no direction information).
     Arms (nominal lines, no verdict weight): the fixed-horizon target (stop ignored) in N1 / N2 / N3, BTC-hedged in N1 / N2.
assemble  lines (chmom.common.lines: widest q05 / q95 over N1-N3, centred on N3's median), PS-1(d) false rates, power, checks,
     sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from . import common as C

RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
OIEXH_STATES = {"E1": 40282, "E2": 33692, "E3": 49130, "HO": 13050}
K_RW = 60                                        # RW worlds generated and cached
K_WORLDS = {"N1": 40, "N2": 40, "N3": 40}        # primary worlds per family (set from the timing; see assemble)
K_ARM = 10                                       # arms' worlds per family


def _peak_mb() -> float | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def _stored_cells(P: dict, F: dict) -> dict:
    """CHMOM's MEC cells (D_M, t; D_v1) and CHREST's MEC cells (D_Z, t) recomputed with the frozen contrast code, vs the stored res."""
    from ai_trader.research.chmom import common as CM

    rc = json.loads((C.ROOT / "data" / "research" / "chmom" / "res.json").read_text(encoding="utf-8"))
    rz = json.loads((C.ROOT / "data" / "research" / "chrest" / "res.json").read_text(encoding="utf-8"))
    y = P["R72"]
    out = {}
    for e in ("E1", "E2", "E3", "HO"):
        m = P["era"] == e
        blk, Gb = CM.era_blocks(P["t"][m], e)
        D, t = CM.contrast_t(*CM.cb(blk, P["F_M"][m], y[m], Gb))
        Dv, tv = CM.contrast_t(*CM.cb(blk, P["F_v1"][m], y[m], Gb))
        Dz, tz = CM.contrast_t(*CM.cb(blk, F["Z"][m], y[m], Gb))
        s_m = rc["mec"][e]
        s_v = rc["ni"][e]
        s_z = rz["mec"][e]
        mine = {"D_M": float(D[0]), "t_M": float(t[0]), "D_v1": float(Dv[0]), "D_Z": float(Dz[0]), "t_Z": float(tz[0])}
        stored = {"D_M": s_m["D"], "t_M": s_m["t"], "D_v1": s_v["D_v1"], "D_Z": s_z["D"], "t_Z": s_z["t"]}
        out[e] = {"mine": mine, "stored": stored, "equal": all(abs(mine[k] - stored[k]) < 1e-9 for k in mine),
                  "n_on_M": int(((P["F_M"][m] == CM.ON) & np.isfinite(y[m])).sum()), "n_on_M_stored": s_m["n_on"],
                  "n_on_Z": int(((F["Z"][m] == CM.ON) & np.isfinite(y[m])).sum()), "n_on_Z_stored": s_z["n_on"]}
    return out


def part_rb1() -> dict:
    from ai_trader.research.chmom import common as CM
    from ai_trader.research.oiexh import common as O

    t0 = time.time()
    st, closed, opened = C.load_stream()
    trades = closed + opened
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"],
                "open": sum(C.ERAS[e][0] <= o["entry_ms"] < C.ERAS[e][1] for o in opened), "open_stored": pa20["counts"][e]["open"]} for e in RB1_E20}
    P, F = C.build_panel(st, trades)
    t_panel = time.time() - t0
    pao = json.loads((C.ROOT / "data" / "research" / "oiexh" / "premise_a.json").read_text(encoding="utf-8"))
    rb_o = {}
    lab = O.klass(P["fav"], P["dln"])
    for e in RB1_E20:
        m = P["era"] == e
        mine = {"states": int(m.sum()), "trades": int(len(np.unique(P["trade"][m]))), "R72_finite": int(np.isfinite(P["R72_oiexh"][m]).sum()),
                "by_class": {O.LABELS[k]: int(((lab == k) & m).sum()) for k in O.LABELS}}
        ref = {k: pao["counts"][e][k] for k in ("states", "trades", "R72_finite", "by_class")}
        rb_o[e] = {"mine": mine, "stored": ref, "equal": mine == ref, "ideation_states": OIEXH_STATES[e]}
    cells = _stored_cells(P, F)
    C.log("[rb1] edge20", rb_e, "oiexh", {e: v["equal"] for e, v in rb_o.items()}, "cells", {e: v["equal"] for e, v in cells.items()})
    # ---- coverage, VIF, base rates (counts only)
    X, y, t = F["X"], F["y"], P["t"]
    fin = np.isfinite(y)
    cov = {}
    for o, o1 in C.all_origins():
        tr = fin & C.thin_mask(t) & C.train_mask(t, o)
        te = fin & (t >= o) & (t < o1)
        itr, va = C.inner_split(t, tr, o)
        cov[C.iso(o)[:10]] = {"train_rows_thinned": int(tr.sum()), "inner_train": int(itr.sum()), "inner_val": int(va.sum()), "test_states": int(te.sum()),
                              "train_cov": {f: round(float(np.isfinite(X[tr, j]).mean()), 3) if tr.any() else None for j, f in enumerate(C.FEATS)},
                              "test_cov": {f: round(float(np.isfinite(X[te, j]).mean()), 3) if te.any() else None for j, f in enumerate(C.FEATS)}}
    ism = fin & (t >= C.IS_START) & (t < C.IS_END)
    Xi = X[ism]
    med = np.nanmedian(Xi, axis=0)
    Xf = np.where(np.isfinite(Xi), Xi, med)
    vif = dict(zip(C.FEATS, C.vif(Xf), strict=True))
    base = {e: {"states": int((fin & (P["era"] == e)).sum()), "share_y1": round(float(np.nanmean(y[fin & (P["era"] == e)])), 4)} for e in RB1_E20}
    base_side = {e: {sd: round(float(np.nanmean(y[fin & (P["era"] == e) & (P["side"] == v)])), 4) for sd, v in (("long", 1), ("short", -1))} for e in RB1_E20}
    sm_dist = {e: {str(int(k)): int(((F["S_M"] == k) & fin & (P["era"] == e)).sum()) for k in range(6)} for e in RB1_E20}
    # ---- cache the panel and the RW worlds (scratch)
    C.save_panel(P, F)
    rng = np.random.default_rng(C.SEED + 7)
    t1 = time.time()
    Yrw = np.full((K_RW, len(y)), np.nan, np.float32)
    Yrw_fh = np.full((K_RW, len(y)), np.nan, np.float32)
    pstop = []
    for k in range(K_RW):
        w = CM.rw_world(P, trades, st, rng)
        Yrw[k] = np.where(np.isfinite(w["R72"]), (w["R72"] < 0).astype(float), np.nan)
        Yrw_fh[k] = np.where(np.isfinite(w["R72_fh"]), (w["R72_fh"] < 0).astype(float), np.nan)
        ok = np.isfinite(w["R72"])
        pstop.append(float(w["stop72"][ok].mean()))
        if k % 10 == 0:
            C.log(f"[rb1] RW world {k + 1} / {K_RW}")
    np.savez_compressed(C.SCRATCH / "rw.npz", y=Yrw, y_fh=Yrw_fh)
    t_rw = (time.time() - t1) / K_RW
    rw_cov = float(np.isfinite(Yrw).mean(1).mean() / max(fin.mean(), 1e-9))
    out = {"rb1_edge20": rb_e, "rb1_oiexh": rb_o, "rb1_cells": cells, "coverage": cov, "vif_is": vif, "base_rate": base, "base_rate_side": base_side,
           "S_M_dist": sm_dist, "n_states": int(len(y)), "n_finite": int(fin.sum()), "drv_order_equal": bool(P["drv_order_equal"]),
           "seconds_panel": round(t_panel, 1), "seconds_rw_world": round(t_rw, 2), "rw_coverage_vs_real": round(rw_cov, 4),
           "rw_p_stop72_mean": round(float(np.mean(pstop)), 4), "real_p_stop72": round(float(P["stop72"][fin].mean()), 4), "peak_mb": _peak_mb()}
    C.save("premise_rb1.json", out)
    C.log("[rb1] done", {k: v for k, v in out.items() if k in ("n_states", "n_finite", "seconds_panel", "seconds_rw_world", "peak_mb", "vif_is")})
    return out


# ============================================================================ worlds
def world(fam: str, k: int, P: dict, F: dict, target: str = "y") -> tuple[np.ndarray, np.ndarray]:
    """(X, y) of world k of family fam for the given target ('y', 'y_fh', 'y_hed')."""
    rng = np.random.default_rng(C.SEED + {"N1": 1, "N2": 2, "N3": 3}[fam] * 100_003 + {"y": 0, "y_fh": 7, "y_hed": 13}[target] * 1009 + k)
    X, y = F["X"], F[target]
    if fam == "N1":
        fin = np.isfinite(y)
        perm = C.shift_perm(P["sym"], P["t"], rng, valid=fin)
        return X, y[perm]
    if fam == "N2":
        perm = C.shift_perm(P["sym"], P["t"], rng)
        Xw = X.copy()
        cols = [C.FEATS.index(f) for f in C.NONM]
        Xw[:, cols] = X[perm][:, cols]
        return Xw, y
    if fam == "N3":
        with np.load(C.SCRATCH / "rw.npz") as f:
            Y = f["y" if target == "y" else "y_fh"]
            yw = Y[k % len(Y)].astype(float)
        return X, yw
    raise ValueError(fam)


def run_world(fam: str, k: int, P: dict, F: dict, target: str = "y", all_families: bool = False) -> dict:
    X, y = world(fam, k, P, F, target)
    t0 = time.time()
    r = C.pipeline(X, y, F["S_M"], P["t"], C.all_origins(), all_families=all_families)
    s = C.seg_stats(y, r["p_base"], r["p_model"], P["t"])
    side = P["side"]
    by_side = {nm: C.seg_stats(y, r["p_base"], r["p_model"], P["t"], mask=(side == v)) for nm, v in (("long", 1), ("short", -1))}
    return {"fam": fam, "k": k, "target": target, "stats": s, "by_side": {nm: {g: v[g] for g in ("IS", "HO")} for nm, v in by_side.items()},
            "chosen": r["chosen"], "seconds": round(time.time() - t0, 2)}


def part_time() -> dict:
    P, F = C.load_panel()
    t0 = time.time()
    r = run_world("N1", 999, P, F, all_families=True)
    t_all = time.time() - t0
    t0 = time.time()
    r2 = run_world("N1", 998, P, F)
    t_one = time.time() - t0
    out = {"seconds_world_all_families": round(t_all, 1), "seconds_world_pipeline": round(t_one, 1), "peak_mb": _peak_mb(), "chosen": [r["chosen"], r2["chosen"]]}
    C.save("premise_time.json", out)
    C.log("[time]", out)
    return out


def _done(path) -> set:
    if not path.exists():
        return set()
    return {(j["fam"], j["k"], j["target"]) for j in (json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())}


def part_nulls(plan: dict | None = None) -> None:
    P, F = C.load_panel()
    path = C.SCRATCH / "nulls.jsonl"
    done = _done(path)
    plan = plan or {**{(f, "y"): K_WORLDS[f] for f in ("N1", "N2", "N3")}, ("N1", "y_fh"): K_ARM, ("N2", "y_fh"): K_ARM, ("N3", "y_fh"): K_ARM,
                    ("N1", "y_hed"): K_ARM, ("N2", "y_hed"): K_ARM}
    # interleave families so a cut run leaves balanced families
    todo = []
    kmax = max(plan.values())
    for k in range(kmax):
        for (f, tg), K in plan.items():
            if k < K and (f, k, tg) not in done:
                todo.append((f, k, tg))
    C.log(f"[nulls] {len(todo)} worlds to run ({len(done)} done)")
    for n, (f, k, tg) in enumerate(todo):
        r = run_world(f, k, P, F, tg)
        with path.open("a", encoding="utf-8", newline="\n") as g:
            g.write(json.dumps(C.jsonable(r)) + "\n")
        if n % 10 == 0:
            C.log(f"[nulls] {n + 1} / {len(todo)} {f} {tg} k {k}: IS t {r['stats']['IS']['t']:.2f}, HO t {r['stats']['HO']['t']:.2f}, {r['seconds']} s, peak {_peak_mb()} MB")


# ============================================================================ assemble
def _worlds(target: str = "y") -> dict:
    rows = [json.loads(ln) for ln in (C.SCRATCH / "nulls.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: dict = {}
    for r in rows:
        if r["target"] != target:
            continue
        out.setdefault(r["fam"], []).append(r)
    return out


def _arr(rows, seg, key, side=None):
    if side:
        return np.asarray([r["by_side"][side][seg][key] for r in rows], float)
    return np.asarray([r["stats"][seg][key] for r in rows], float)


def seg_lines(W: dict, seg: str, rw_key: str | None = "N3", side: str | None = None) -> dict:
    fams = {f: _arr(rows, seg, "t", side) for f, rows in W.items()}
    return C.lines(fams, rw_key if rw_key in fams else None)


def assemble() -> dict:
    rb = C.load("premise_rb1.json")
    tm = C.load("premise_time.json")
    W = _worlds("y")
    nulls, ps1, pw = {}, {}, {}
    for seg in ("IS", "HO"):
        ln = seg_lines(W, seg)
        nulls[seg] = {"lines": ln, "n_worlds": {f: len(v) for f, v in W.items()},
                      "d_q05_q50_q95": {f: [float(np.nanpercentile(_arr(v, seg, "d"), q)) for q in (5, 50, 95)] for f, v in W.items()},
                      "se_median": {f: float(np.nanmedian(_arr(v, seg, "se"))) for f, v in W.items()}}
        q95_n1 = float(np.nanpercentile(_arr(W["N1"], seg, "t"), 95))
        ps1[seg] = {f: {"bare_t_gt_1.645": float(np.nanmean(_arr(v, seg, "t") > 1.645)), "bare_t_gt_1.96": float(np.nanmean(_arr(v, seg, "t") > 1.96)),
                        "N1_only_q95_rule": float(np.nanmean(_arr(v, seg, "t") > q95_n1)),
                        "final_hi": float(np.nanmean(_arr(v, seg, "t") > ln["hi"])), "final_lo": float(np.nanmean(_arr(v, seg, "t") < ln["lo"]))}
                    for f, v in W.items()}
        ps1[seg]["N1_q95_t"] = q95_n1
        # headline power on N2 (the equal-accuracy worlds keep the baseline's real information: the realistic null for the real
        # data); every family's power reported beside (N1's centre carries the extra overfitting penalty of a baseline without signal)
        pw[seg] = {str(dl): C.power(_arr(W["N2"], seg, "d"), _arr(W["N2"], seg, "se"), ln["hi"], dl) for dl in C.EFFECTS}
        pw[seg + "_by_family"] = {f: {str(dl): C.power(_arr(v, seg, "d"), _arr(v, seg, "se"), ln["hi"], dl) for dl in C.EFFECTS} for f, v in W.items()}
        # side-split lines (reported beside; no verdict weight)
        nulls[seg]["lines_side"] = {sd: seg_lines(W, seg, side=sd) for sd in ("long", "short")}
    chosen = {}
    for f, v in W.items():
        c: dict = {}
        for r in v:
            for x in r["chosen"]:
                c[str(x)] = c.get(str(x), 0) + 1
        chosen[f] = c
    arms = {}
    for tg in ("y_fh", "y_hed"):
        Wa = _worlds(tg)
        if Wa:
            arms[tg] = {seg: seg_lines(Wa, seg, "N3" if "N3" in Wa else None) for seg in ("IS", "HO")}
            arms[tg]["n_worlds"] = {f: len(v) for f, v in Wa.items()}
    # miscalibration of the ideation's single-family rule (N1 q95) in the other families
    miscal = {seg: max(ps1[seg][f]["N1_only_q95_rule"] for f in W if f != "N1") for seg in ("IS", "HO")}
    joint_is = pw["IS"][str(C.EFFECT)]
    ho = pw["HO"][str(C.EFFECT)]
    checks = {
        "rb1_edge20_counts_exact": all(v["closed"] == v["closed_stored"] == RB1_E20[e] and v["open"] == v["open_stored"] for e, v in rb["rb1_edge20"].items()),
        "rb1_oiexh_state_counts_exact": all(v["equal"] and v["mine"]["states"] == OIEXH_STATES[e] for e, v in rb["rb1_oiexh"].items()),
        "rb1_chmom_chrest_cells_exact": all(v["equal"] and v["n_on_M"] == v["n_on_M_stored"] and v["n_on_Z"] == v["n_on_Z_stored"] for v in rb["rb1_cells"].values()),
        "drv_panel_aligned": rb["drv_order_equal"],
        "features_covered": all(min(x for x in o["test_cov"].values() if x is not None) >= 0.5 for o in rb["coverage"].values()
                                if o["test_states"] > 0 and o["train_rows_thinned"] > 0),
        "every_origin_trains": all(o["train_rows_thinned"] >= 1000 and o["inner_train"] >= 200 and o["inner_val"] >= 50 for o in rb["coverage"].values()),
        "vif_below_10": max(rb["vif_is"].values()) < 10,
        "rw_worlds_cover": rb["rw_coverage_vs_real"] >= 0.95,
        "fits_light_slot": (tm["peak_mb"] or 0) < 1200,
        "null_worlds_enough": all(len(v) >= 30 for v in W.values()) and set(W) == {"N1", "N2", "N3"},
        "final_lines_calibrated": all(ps1[seg][f]["final_hi"] <= 0.075 and ps1[seg][f]["final_lo"] <= 0.075 for seg in ("IS", "HO") for f in W),
    }
    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    sha = {rel: C.sha_file(C.ROOT / rel) for rel in ("data/research/chmom/res.json", "data/research/chrest/res.json", "data/research/edge20/premise_a.json",
                                                      "data/research/oiexh/premise_a.json", "data/research/chmom/premise.json", "data/research/chrest/premise.json")}
    pr = {"version": C.VERSION, "programme": C.PROGRAMME, "head_at_premise": head, "checks": checks, "all_pass": all(checks.values()),
          "nulls": nulls, "ps1d": ps1, "power": pw, "power_haircut": {seg: {k: v * C.HAIRCUT for k, v in pw[seg].items()} for seg in ("IS", "HO")},
          "joint_is_power_at_effect": joint_is, "ho_power_at_effect": ho, "ip1_later": bool(ho < 0.5),
          "miscalibration_N1_only_rule": miscal, "chosen_in_null": chosen, "arms": arms, "timing": tm,
          "rb1_summary": {k: rb[k] for k in ("n_states", "n_finite", "seconds_panel", "seconds_rw_world", "rw_p_stop72_mean", "real_p_stop72", "vif_is", "peak_mb")},
          "sha256": sha, "effects": C.EFFECTS, "effect": C.EFFECT, "haircut": C.HAIRCUT, "seed": C.SEED}
    C.save("premise.json", pr)
    C.log("[assemble]", checks, "lines IS", nulls["IS"]["lines"]["lo"], nulls["IS"]["lines"]["hi"], "HO", nulls["HO"]["lines"]["lo"], nulls["HO"]["lines"]["hi"],
          "power", pw, "miscal", miscal)
    return pr


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for part in sys.argv[1:]:
        {"rb1": part_rb1, "time": part_time, "nulls": part_nulls, "assemble": assemble}[part]()
