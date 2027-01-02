"""D-V11HRP-P (V11HRP premise; descriptive; committed alone before registration and before any HRP outcome).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name v11hrp --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11hrp.premise build
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11hrp.premise nulls

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.566 from the frozen fast engine; the engine copy with 1/n weights equals it exactly;
  this module's HRP equals trb_core.w_hrp), the asynchronous-close check that fixes the correlation input (rule stated below
  before it is computed), coverage per origin, cluster stability (size-matched cuts; adjusted Rand index between consecutive
  monthly origins and against the asset classes) and the HRP budgets' shape (effective number, max weight, monthly turnover,
  class budget shares). Weights and clusters only: no HRP stream, no HRP return, no HRP Sharpe.
nulls: PS-1(d) placebo families (no clustering information, budget matched): PERM (the origin's HRP budget vector randomly
  permuted across the origin's markets) and RTREE (recursive bisection on a random leaf order with the real cluster variances);
  each world is a full engine run scored against V11 (D per cell, raw and centred on the family median); the bootstrap family's
  expected size from placebo pairs (the registered bootstrap lines are computed at the run on the real pair by frozen code);
  bare-rule false rates; power at planted Sharpe gaps with DCHK22's 0.5 haircut; IP-1.

Asynchronous-close rule (fixed before computing it): for the cross-time-zone equity pairs (NIY, HSI, YAP4, FESX9, FDAX9, LFT9) x
(ES, NQ), gap = trailing-252 correlation of W-FRI week sums minus that of daily returns at each IS origin; if the median gap over
IS origins and pairs exceeds 0.10 the registered correlation input is the week sums (FUTCARRY / D-FUT-NEFF's unit; daily an
arm), otherwise daily returns (the ideation's) with week sums an arm.
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research import trb_core as TB
from ai_trader.research.v11u import fastv11 as F

from . import common as C

ASYNC = ("NIY", "HSI", "YAP4", "FESX9", "FDAX9", "LFT9")
US_EQ = ("ES", "NQ")
ASYNC_GAP = 0.10
N_PERM = 300
N_RTREE = 300
N_BOOT_PAIRS = 30
EFFECTS = (0.05, 0.10, 0.15, 0.20)


def ari(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def size_matched_labels(R: np.ndarray, cls: np.ndarray, method: str) -> tuple[np.ndarray, int]:
    """CLUSTR's budget-matched cut: the k whose number of within-cluster pairs is closest to the classes' (ties -> larger k)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    D = np.sqrt(np.clip((1 - R) / 2, 0.0, None))
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method=method)
    target = sum(int(c * (c - 1) / 2) for c in pd.Series(cls).value_counts())
    best = None
    for k in range(2, len(R)):
        lab = fcluster(Z, k, criterion="maxclust")
        w = sum(int(c * (c - 1) / 2) for c in pd.Series(lab).value_counts())
        score = (abs(w - target), -k)
        if best is None or score < best[0]:
            best = (score, lab, k)
    return best[1], best[2]


def sha_stream(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def base():
    pre, M = C.setup()
    SIG = F.signals(pre, M)
    uni = C.universe(pre, M, SIG)
    return pre, M, SIG, uni


def build() -> dict:
    t0 = time.time()
    pre, M, SIG, uni = base()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    # ---------------------------------------------------------------- RB-1
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    from ai_trader.research.v11u import common as VC

    st = VC.stats(off)
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_HO_sharpe": st["HO"]["sharpe"], "stored": C.RB1_IS_SHARPE}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    core = C.ROOT / "data" / "research" / "v11u" / "core.json"
    if core.is_file():
        import json

        cj = json.loads(core.read_text(encoding="utf-8"))
        res["rb1"]["core_json_IS_sharpe"] = cj["official"]["IS"]["sharpe"]
        ck["rb1_core_json_equal"] = abs(cj["official"]["IS"]["sharpe"] - st["IS"]["sharpe"]) < 1e-9
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet")["V11_trendonly"].dropna()
    j = pd.concat([off, ref], axis=1, join="inner")
    res["rb1"]["trendsr_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
    ck["rb1_trendsr_equal"] = res["rb1"]["trendsr_max_abs_diff"] < 1e-9 and len(j) == len(ref)
    s_none = C.simulate_w(pre, M, SIG)
    n = uni.sum(axis=1)
    W1n = np.where(uni, 1.0 / np.maximum(n, 1)[:, None], 0.0)
    s_1n = C.simulate_w(pre, M, SIG, W=W1n)
    res["rb1"]["copy_max_abs_diff"] = float(max((off - s_none).abs().max(), (off - s_1n).abs().max()))
    ck["rb1_engine_copy_equal"] = res["rb1"]["copy_max_abs_diff"] < 1e-12
    res["rb1"]["official_sha16"] = sha_stream(off)
    res["rb1"]["official_IS_sharpe_2010"] = C.sharpe(off.loc[C.IS0:C.IS1])
    res["rb1"]["official_cells"] = {c: C.sharpe(off[C.cell_rows(off.index, c)]) for c in C.CELLS}
    res["panel_end"] = str(pre.dates[-1].date())
    # ---------------------------------------------------------------- async-close check (decides the correlation input)
    og = C.origins(pre, uni)
    col = {nm: k for k, nm in enumerate(pre.names)}
    pairs = [(a, b) for a in ASYNC for b in US_EQ if a in col and b in col]
    gaps, dly, wky = [], [], []
    for t in og:
        if pre.dates[t] < C.IS0 or pre.dates[t] > C.IS1:
            continue
        cols = np.flatnonzero(uni[t])
        pos = {int(c): i for i, c in enumerate(cols)}
        Rd = C.trailing_corr(pre, int(t), cols, "daily")
        Rw = C.trailing_corr(pre, int(t), cols, "weekly")
        for a, b in pairs:
            ia, ib = col[a], col[b]
            if ia in pos and ib in pos:
                dly.append(Rd[pos[ia], pos[ib]])
                wky.append(Rw[pos[ia], pos[ib]])
                gaps.append(Rw[pos[ia], pos[ib]] - Rd[pos[ia], pos[ib]])
    # same-zone control pairs (US-US): the gap there is sampling noise of the week sums
    ctrl = [("ES", "NQ"), ("ZN", "ZB"), ("GC", "SI"), ("CL", "BRN")]
    cg = []
    for t in og:
        if pre.dates[t] < C.IS0 or pre.dates[t] > C.IS1:
            continue
        cols = np.flatnonzero(uni[t])
        pos = {int(c): i for i, c in enumerate(cols)}
        Rd = C.trailing_corr(pre, int(t), cols, "daily")
        Rw = C.trailing_corr(pre, int(t), cols, "weekly")
        for a, b in ctrl:
            if a in col and b in col and col[a] in pos and col[b] in pos:
                cg.append(Rw[pos[col[a]], pos[col[b]]] - Rd[pos[col[a]], pos[col[b]]])
    med = float(np.median(gaps))
    res["async"] = {"pairs": [f"{a}-{b}" for a, b in pairs], "n": len(gaps), "median_gap": med, "q25_gap": C.q(gaps, 0.25),
                    "q75_gap": C.q(gaps, 0.75), "median_daily": float(np.median(dly)), "median_weekly": float(np.median(wky)),
                    "control_pairs": [f"{a}-{b}" for a, b in ctrl], "control_median_gap": float(np.median(cg)), "rule_gap": ASYNC_GAP,
                    "decided": "weekly" if med > ASYNC_GAP else "daily"}
    kind = res["async"]["decided"]
    ck["corr_kind_matches_common"] = kind == C.CORR_KIND
    C.log("async", res["async"])
    # ---------------------------------------------------------------- coverage, clusters, budgets
    mats = C.origin_mats(pre, uni, kind)
    res["coverage"] = {"origins": len(mats), "first": str(pre.dates[mats[0][0]].date()), "last": str(pre.dates[mats[-1][0]].date()),
                       "n_is": int(sum(C.IS0 <= pre.dates[t] <= C.IS1 for t, _, _ in mats)),
                       "n_ho": int(sum(pre.dates[t] >= C.CUT for t, _, _ in mats)),
                       "markets": {"min": int(min(len(c) for _, c, _ in mats)), "median": float(np.median([len(c) for _, c, _ in mats])),
                                   "max": int(max(len(c) for _, c, _ in mats))},
                       "markets_2010": int(len(next(c for t, c, _ in mats if pre.dates[t] >= C.IS0)))}
    eq = []
    for t, cols, R in mats[:: max(1, len(mats) // 25)]:
        eq.append(float(np.max(np.abs(TB.w_hrp(R) - C.w_hrp(R, "single")))))
    ck["hrp_equals_trb"] = max(eq) < 1e-12
    desc = {}
    for method in ("single", "ward"):
        labs, ks, big, ar_prev, ar_cls, neff, wmax, wmin, turn, shares = [], [], [], [], [], [], [], [], [], []
        prev = None
        for t, cols, R in mats:
            cl = pre.cls[cols]
            lab, k = size_matched_labels(R, cl, method)
            w = C.w_hrp(R, method)
            ks.append(k)
            big.append(int(pd.Series(lab).value_counts().max()))
            ar_cls.append(ari(lab, cl))
            if prev is not None:
                pc, pl, pw = prev
                common, ia, ib = np.intersect1d(pc, cols, return_indices=True)
                if len(common) > 3:
                    ar_prev.append(ari(pl[ia], lab[ib]))
                    wa = np.zeros(len(pre.names))
                    wb = np.zeros(len(pre.names))
                    wa[pc] = pw
                    wb[cols] = w
                    turn.append(0.5 * float(np.abs(wa - wb).sum()))
            prev = (cols, lab, w)
            neff.append(float(1.0 / np.sum(w ** 2)) / len(cols))
            wmax.append(float(w.max() * len(cols)))
            wmin.append(float(w.min() * len(cols)))
            sh = pd.Series(w, index=cl).groupby(level=0).sum()
            sh1 = pd.Series(np.full(len(cols), 1.0 / len(cols)), index=cl).groupby(level=0).sum()
            shares.append((sh - sh1).to_dict())
        fk = []
        for t, cols, R in mats[::12]:
            from scipy.cluster.hierarchy import fcluster, linkage
            from scipy.spatial.distance import squareform

            D = np.sqrt(np.clip((1 - R) / 2, 0.0, None))
            np.fill_diagonal(D, 0.0)
            fk.append(int(pd.Series(fcluster(linkage(squareform(D, checks=False), method=method), 7, criterion="maxclust")).value_counts().max()))
        sdf = pd.DataFrame(shares).fillna(0.0)
        desc[method] = {"k_sizematched": {"median": float(np.median(ks)), "min": int(min(ks)), "max": int(max(ks))},
                        "largest_cluster": {"median": float(np.median(big)), "max": int(max(big))},
                        "fixed_k7_largest_cluster": {"median": float(np.median(fk)), "max": int(max(fk))},
                        "ari_consecutive": {"median": float(np.median(ar_prev)), "q10": C.q(ar_prev, 0.10), "q90": C.q(ar_prev, 0.90)},
                        "ari_vs_classes": {"median": float(np.median(ar_cls)), "q10": C.q(ar_cls, 0.10), "q90": C.q(ar_cls, 0.90)},
                        "neff_over_n": {"median": float(np.median(neff)), "q10": C.q(neff, 0.10), "q90": C.q(neff, 0.90)},
                        "wmax_x_n": {"median": float(np.median(wmax)), "max": float(max(wmax))},
                        "wmin_x_n": {"median": float(np.median(wmin)), "min": float(min(wmin))},
                        "monthly_budget_turnover": {"median": float(np.median(turn)), "q90": C.q(turn, 0.90)},
                        "class_budget_minus_1n_mean": {k: float(v) for k, v in sdf.mean().items()}}
        C.log(method, desc[method])
    res["clusters"] = desc
    # daily weight schedule sanity
    vecs = [(t, cols, C.w_hrp(R)) for t, cols, R in mats]
    W = C.daily_weights(pre, uni, vecs)
    rs = W.sum(axis=1)
    ck["daily_weights_sum_1"] = bool(np.all(np.abs(rs[uni.any(axis=1)] - 1.0) < 1e-9))
    ck["weights_zero_outside_universe"] = bool(np.all(W[~uni] == 0.0))
    # point-in-time: the origin fit uses rows <= t only (a perturbation after t leaves it unchanged)
    t, cols, R = mats[len(mats) // 2]
    keep = pre.ret[t + 1:].copy()
    pre.ret[t + 1:] = np.nan
    R2 = C.trailing_corr(pre, t, cols, kind)
    pre.ret[t + 1:] = keep
    ck["fit_point_in_time"] = bool(np.allclose(R, R2, equal_nan=True))
    res["elapsed_s"] = round(time.time() - t0)
    C.save("premise_build.json", res)
    C.log("build", res["checks"], res["elapsed_s"])
    return res


def nulls() -> dict:
    t0 = time.time()
    pre, M, SIG, uni = base()
    b = C.load("premise_build.json")
    kind = b["async"]["decided"]
    assert kind == C.CORR_KIND
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    mats = C.origin_mats(pre, uni, kind)
    hrp = [(t, cols, C.w_hrp(R)) for t, cols, R in mats]
    rng = np.random.default_rng(C.SEED)
    fam = {"perm": [], "rtree": []}
    streams = {"perm": [], "rtree": []}
    for name, N in (("perm", N_PERM), ("rtree", N_RTREE)):
        for i in range(N):
            if name == "perm":
                vecs = [(t, cols, w[rng.permutation(len(w))]) for t, cols, w in hrp]
            else:
                vecs = [(t, cols, C.bisect(R, rng.permutation(len(cols)))) for t, cols, R in mats]
            s = C.simulate_w(pre, M, SIG, W=C.daily_weights(pre, uni, vecs))
            dc = C.d_cells(s, off)
            fam[name].append([dc[c]["D"] for c in C.CELLS])
            if i < N_BOOT_PAIRS:
                streams[name].append(s)
            if i % 50 == 0:
                C.log(name, i, round(time.time() - t0))
    A = {k: np.array(v) for k, v in fam.items()}
    bq = {c: {"q05": [], "q95": []} for c in C.CELLS}
    corr_pairs = []
    for name in ("perm", "rtree"):
        for i, s in enumerate(streams[name]):
            bf = C.boot_family(s, off, seed=C.SEED + 17 * i + (0 if name == "perm" else 7))
            j = C.pair_frame(s, off)
            corr_pairs.append(float(np.corrcoef(j.a.loc[C.IS0:C.IS1], j.b.loc[C.IS0:C.IS1])[0, 1]))
            for c in C.CELLS:
                v = np.r_[bf[c]["plus"], bf[c]["minus"]]
                bq[c]["q05"].append(C.q(v, 0.05))
                bq[c]["q95"].append(C.q(v, 0.95))
    arr = {"perm": A["perm"], "rtree": A["rtree"], "corr_pairs": np.array(corr_pairs)}
    for c in C.CELLS:
        arr[f"boot_q05_{c}"] = np.array(bq[c]["q05"])
        arr[f"boot_q95_{c}"] = np.array(bq[c]["q95"])
    np.savez_compressed(C.guard(C.OUT / "premise_worlds.npz"), **arr)
    C.log("worlds saved", round(time.time() - t0))
    return assemble()


def feed_check() -> dict:
    """The later read's feed: the trendsr.forward producer's merged cache builds in the engine (46 markets) and its last session
    (counts only; no stream is simulated)."""
    from . import later as LT

    pre, M = LT.setup_forward()
    out = {"n_markets": len(pre.names), "panel_end": str(pre.dates[-1].date()),
           "ok": len(pre.names) == 46 and pre.dates[-1] >= pd.Timestamp("2026-12-28")}
    C.save("premise_feed.json", out)
    C.log("feed", out)
    return out


def assemble() -> dict:
    """Lines, PS-1(d) false rates, power and IP-1 from the saved worlds; premise.json."""
    b = C.load("premise_build.json")
    f = np.load(C.OUT / "premise_worlds.npz")
    A = {"perm": f["perm"], "rtree": f["rtree"]}
    med = {k: np.median(v, axis=0) for k, v in A.items()}
    ix = {c: i for i, c in enumerate(C.CELLS)}

    def fams_of(c, which=("perm", "rtree")):
        out = {}
        for k in which:
            out[f"{k}_raw"] = A[k][:, ix[c]]
            out[f"{k}_c"] = A[k][:, ix[c]] - med[k][ix[c]]
        return out

    placebo_lines = {c: C.lines_of(fams_of(c)) for c in C.CELLS}
    boot_size = {c: {"q05_median": float(np.median(f[f"boot_q05_{c}"])), "q95_median": float(np.median(f[f"boot_q95_{c}"])),
                     "q95_max": float(np.max(f[f"boot_q95_{c}"])), "q05_min": float(np.min(f[f"boot_q05_{c}"]))} for c in C.CELLS}
    expected = {c: {"lo": min(placebo_lines[c]["lo"], boot_size[c]["q05_median"]), "hi": max(placebo_lines[c]["hi"], boot_size[c]["q95_median"])}
                for c in C.CELLS}

    def fires(X, hi, los):
        return np.array([(x[ix["IS"]] > 0) and (x[ix["IS"]] > hi) and all(x[ix[p]] >= los[p] for p in C.PERIODS) for x in X])

    # PS-1(d): false 'supports' rates on no-information worlds centred on their family median (true gap 0)
    ps = {}
    for name in ("perm", "rtree"):
        other = "rtree" if name == "perm" else "perm"
        X = A[name] - med[name]
        reg = fires(X, expected["IS"]["hi"], {p: expected[p]["lo"] for p in C.PERIODS})
        own = {c: C.lines_of(fams_of(c, (other,))) for c in C.CELLS}
        cross = fires(X, max(own["IS"]["hi"], boot_size["IS"]["q95_median"]), {p: min(own[p]["lo"], boot_size[p]["q05_median"]) for p in C.PERIODS})
        cross_nb = fires(X, own["IS"]["hi"], {p: own[p]["lo"] for p in C.PERIODS})
        se = boot_size["IS"]["q95_median"] / 1.645
        ps[name] = {"registered_rule": float(reg.mean()),
                    "other_family_plus_boot": float(cross.mean()),
                    "other_family_alone": float(cross_nb.mean()),
                    "bootstrap_line_alone": float(np.mean(X[:, ix["IS"]] > boot_size["IS"]["q95_median"])),
                    "bare_z_at_boot_se": float(np.mean(X[:, ix["IS"]] / se > 1.645)),
                    "bare_positive_D_centred": float(np.mean(X[:, ix["IS"]] > 0)),
                    "raw_positive_D": float(np.mean(A[name][:, ix["IS"]] > 0)),
                    "raw_D_above_boot_line": float(np.mean(A[name][:, ix["IS"]] > boot_size["IS"]["q95_median"]))}
    # power at planted Sharpe gaps: (a) joint cells from the centred placebo worlds (both families), (b) normal noise at the
    # bootstrap scale; the smaller is reported; DCHK22's 0.5 haircut on top
    Xall = np.vstack([A["perm"] - med["perm"], A["rtree"] - med["rtree"]])
    z = np.random.default_rng(C.SEED + 1).standard_normal(20000)
    pw = {}
    for d in EFFECTS:
        ok_is = d + Xall[:, ix["IS"]] > expected["IS"]["hi"]
        ok_p = np.all([d + Xall[:, ix[p]] >= expected[p]["lo"] for p in C.PERIODS], axis=0)
        se_is = max(boot_size["IS"]["q95_median"], -boot_size["IS"]["q05_median"]) / 1.645
        se_ho = max(boot_size["HO"]["q95_median"], -boot_size["HO"]["q05_median"]) / 1.645
        p_pl = float(np.mean(ok_is & ok_p))
        p_bt = float(np.mean(d + z * se_is > expected["IS"]["hi"]))
        ho_pl = float(np.mean(d + Xall[:, ix["HO"]] > expected["HO"]["hi"]))
        ho_bt = float(np.mean(d + z * se_ho > expected["HO"]["hi"]))
        pw[str(d)] = {"IS_placebo_joint": p_pl, "IS_boot_normal": p_bt, "IS": min(p_pl, p_bt), "IS_haircut": C.HAIRCUT * min(p_pl, p_bt),
                      "HO_placebo": ho_pl, "HO_boot_normal": ho_bt, "HO": min(ho_pl, ho_bt)}
    res = {"version": C.VERSION, "corr_kind": b["async"]["decided"],
           "n": {"perm": int(len(A["perm"])), "rtree": int(len(A["rtree"])), "boot_pairs": int(len(f["corr_pairs"])), "boot_B": C.N_BOOT},
           "placebo_raw_median": {k: dict(zip(C.CELLS, v.tolist())) for k, v in med.items()},
           "placebo_lines": placebo_lines, "boot_size": boot_size, "expected_lines": expected, "ps1d": ps, "power": pw,
           "pair_corr_IS": {"median": float(np.median(f["corr_pairs"])), "min": float(np.min(f["corr_pairs"]))}}
    res["ip1"] = {"HO_power_at_0.10": pw["0.1"]["HO"], "HO_power_at_0.20": pw["0.2"]["HO"], "later_read": pw["0.2"]["HO"] < 0.5}
    C.save("premise_nulls.json", res)
    checks = dict(b["checks"])
    checks["null_families_sized"] = bool(all(np.isfinite(A[k]).all() and len(A[k]) >= 300 for k in A))
    checks["placebo_lines_straddle_zero"] = all(placebo_lines[c]["lo"] < 0 < placebo_lines[c]["hi"] for c in C.CELLS)
    checks["registered_rule_false_rate_le_5pct"] = all(ps[k]["registered_rule"] <= 0.05 for k in ps)
    fc = C.load("premise_feed.json") if (C.OUT / "premise_feed.json").is_file() else {"ok": False}
    checks["later_feed_builds"] = bool(fc["ok"])
    out = {"version": C.VERSION, "checks": checks, "n_checks": len(checks), "n_pass": int(sum(bool(v) for v in checks.values())),
           "all_pass": all(bool(v) for v in checks.values()), "build": b, "nulls": res,
           "registered": {"corr_kind": res["corr_kind"],
                          "placebo_lines": {c: {"lo": placebo_lines[c]["lo"], "hi": placebo_lines[c]["hi"]} for c in C.CELLS},
                          "official_sha16": b["rb1"]["official_sha16"]}}
    C.save("premise.json", out)
    C.log("lines", {c: (round(expected[c]["lo"], 3), round(expected[c]["hi"], 3)) for c in C.CELLS})
    C.log("ps1d", ps)
    C.log("power", pw)
    C.log("checks", checks, out["all_pass"])
    return out


if __name__ == "__main__":
    {"build": build, "nulls": nulls, "assemble": assemble, "feed": feed_check}[sys.argv[1]]()
