"""SHMM stage 2 (H-SHMM-S1): tier-A drift-skewed Bollinger grid on DCX tier 4-6 perps, bar engine (crates/at-shmm),
selection by O3 on CPCV splits of llm_in_sample, frozen before a single clean_holdout evaluation.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_s1 is       -> runs/s1_is.* (402 configs, IS days)
    ... select   -> data/research/shmm/eval/s1_selection.json (frozen before any HO replay)
    ... ho       -> runs/s1_full.* (chosen + baselines + 1.5x costs + 4 / 10 lots, IS and HO days)
    ... eval     -> data/research/shmm/eval/s1.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

import numpy as np
from scipy import stats

from ai_trader.research import shmm_data as D
from ai_trader.research import shmm_engine as E
from ai_trader.research import shmm_stats as St

EV = D.OUT / "eval"
KS = (0.75, 1.0, 1.5, 2.0, 2.5)
GS = (0.5, 0.75, 1.0, 1.5)
JS = (1, 2, 3, 4)
WS = (0.0, 0.25, 0.5, 0.75, 1.0)
BOOK = 10.0
CVAR_MAX, DD_MAX, DAY_MIN = 5.0, 30.0, -10.0
NW_L = 5


def grid_configs() -> list[dict]:
    out = []
    for k, g, J, w in itertools.product(KS, GS, JS, WS):
        out.append(E.cfg(len(out), mode="grid", k=k, g=g, J=J, w_mu=w))
    out.append(E.cfg(len(out), mode="peg", k=1.5, J=1, q_long=1.0, q_short=1.0, omega=0.0, drift_centre=False))   # D_m1.5
    out.append(E.cfg(len(out), mode="peg", k=1.0, J=1, q_long=1.0, q_short=1.0, omega=0.0, drift_centre=False))   # D_xstar
    return out


def label(c: dict) -> str:
    if c["mode"] == "peg":
        return "D_m1.5" if c["k"] == 1.5 else "D_xstar"
    return f"grid_k{c['k']}_g{c['g']}_J{c['J']}_w{c['w_mu']}"


# ------------------------------------------------------------------ objectives


def o3(net: np.ndarray, n: np.ndarray) -> float:
    """Mean net per symbol-day subject to the 10-name-book constraints; infeasible ranks below every feasible config."""
    tot_n = n.sum()
    if tot_n <= 0:
        return -1e9
    mean = net.sum() / tot_n
    with np.errstate(invalid="ignore", divide="ignore"):
        B = np.where(n > 0, BOOK * net / np.maximum(n, 1), 0.0)
    feas = St.cvar(-B, 0.95) <= CVAR_MAX and St.max_dd(B) <= DD_MAX and B.min() >= DAY_MIN
    return float(mean if feas else mean - 10.0)


def o3_vec(net: np.ndarray, n: np.ndarray) -> np.ndarray:
    """o3 for every config at once: net (C, T) symbol-day sums, n (T,) symbol-day counts."""
    tot = n.sum()
    mean = net.sum(1) / max(tot, 1)
    B = BOOK * net / np.maximum(n, 1)[None, :]
    B = np.where(n[None, :] > 0, B, 0.0)
    k = max(1, int(math.ceil(0.05 * B.shape[1] - 1e-9)))
    cv = np.sort(-B, axis=1)[:, ::-1][:, :k].mean(1)
    c = np.cumsum(B, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((B.shape[0], 1)), c], axis=1), axis=1)[:, 1:]
    dd = (peak - c).max(1)
    feas = (cv <= CVAR_MAX) & (dd <= DD_MAX) & (B.min(1) >= DAY_MIN)
    return np.where(feas, mean, mean - 10.0)


def o3_detail(net: np.ndarray, n: np.ndarray) -> dict:
    B = np.where(n > 0, BOOK * net / np.maximum(n, 1), 0.0)
    return {"mean_per_symday": float(net.sum() / max(n.sum(), 1)), "cvar95_book": St.cvar(-B, 0.95), "maxdd_book": St.max_dd(B),
            "worst_day_book": float(B.min()), "feasible": bool(St.cvar(-B, 0.95) <= CVAR_MAX and St.max_dd(B) <= DD_MAX and B.min() >= DAY_MIN)}


def o1(daily: np.ndarray) -> float:
    n = daily[:, E.COLS.index("n")].sum()
    return float((daily[:, E.COLS.index("net")].sum() - 0.05 * daily[:, E.COLS.index("invpen")].sum()) / max(n, 1))


def o2(net: np.ndarray, n: np.ndarray, cap: float = 100.0) -> dict:
    B = np.where(n > 0, BOOK * net / np.maximum(n, 1), 0.0)
    R = B / cap
    lam = math.log(0.05) / math.log(0.9)
    g = float(np.mean(np.log1p(np.maximum(R, -0.99))))
    c = float(np.mean((1 + np.maximum(R, -0.99)) ** (-lam)))
    return {"growth": g, "dd_constraint": c, "feasible": c <= 1.0}


# ------------------------------------------------------------------ IS replay and selection


def run_is() -> dict:
    return E.run("s1_is", grid_configs(), E.STAGE2_IS_START, D.CUT_DAY - 1, threads=2)


def _groups(days: np.ndarray, n_groups: int = 10) -> list[np.ndarray]:
    weeks = (days - 1) // 7
    uw = np.unique(weeks)
    return [days[np.isin(weeks, w)] for w in np.array_split(uw, n_groups)]


def select() -> dict:
    L = E.load("s1_is")
    cfgs = grid_configs()
    daily = L["daily"]
    days = np.arange(E.STAGE2_IS_START, D.CUT_DAY)
    n = daily[0, days, 0]
    keep = n > 0
    days = days[keep]
    NET = daily[:, days, E.COLS.index("net")]          # (C, T)
    N = daily[0, days, 0]
    C = NET.shape[0]
    grp = _groups(days)
    gidx = [np.flatnonzero(np.isin(days, g)) for g in grp]
    splits = list(itertools.combinations(range(len(grp)), 2))
    test_scores = np.zeros((len(splits), C))
    train_best = []
    for si, (a, b) in enumerate(splits):
        te = np.concatenate([gidx[a], gidx[b]])
        emb = set()
        for g in (a, b):
            lo, hi = days[gidx[g]].min() - 7, days[gidx[g]].max() + 7
            emb |= set(np.flatnonzero((days >= lo) & (days <= hi)).tolist())
        tr = np.setdiff1d(np.arange(len(days)), np.array(sorted(emb)))
        sc_tr = o3_vec(NET[:, tr], N[tr])
        test_scores[si] = o3_vec(NET[:, te], N[te])
        train_best.append(int(np.argmax(sc_tr[: C - 2])))
    med = np.median(test_scores, axis=0)
    chosen = int(np.argmax(med[: len(cfgs) - 2]))                  # baselines are not candidates
    # procedure paths (phi = 9): group g's k-th occurrence as a test group goes to path k
    occ = {g: 0 for g in range(len(grp))}
    paths = [dict() for _ in range(len(grp) - 1)]
    for si, (a, b) in enumerate(splits):
        for g in (a, b):
            paths[occ[g]][g] = train_best[si]
            occ[g] += 1
    path_scores = []
    for pth in paths:
        net = np.concatenate([NET[pth[g], gidx[g]] for g in range(len(grp))])
        nn = np.concatenate([N[gidx[g]] for g in range(len(grp))])
        path_scores.append(o3(net, nn))
    # PBO (CSCV, 16 blocks) on O3 over the 400 grid candidates
    cand = np.arange(len(cfgs) - 2)
    blocks = np.array_split(np.arange(len(days)), 16)
    lam = []
    for comb in itertools.combinations(range(16), 8):
        tr = np.concatenate([blocks[i] for i in comb])
        te = np.concatenate([blocks[i] for i in range(16) if i not in comb])
        s_tr = o3_vec(NET[cand][:, tr], N[tr])
        s_te = o3_vec(NET[cand][:, te], N[te])
        best = int(np.argmax(s_tr))
        rk = stats.rankdata(s_te)[best] / (len(cand) + 1)
        lam.append(math.log(rk / (1 - rk)))
    lam = np.array(lam)
    # DSR on the chosen config's daily book returns vs every config's daily Sharpe
    Bk = BOOK * NET / N[None, :]
    sr_all = Bk.mean(1) / Bk.std(1, ddof=1)
    dsr = St.deflated_sharpe(Bk[chosen], sr_all[np.isfinite(sr_all)])
    m = NET[chosen] / N
    nw = St.nw_mean(m, NW_L)
    res = {"chosen": chosen, "label": label(cfgs[chosen]), "config": cfgs[chosen], "median_split_o3": float(med[chosen]),
           "top10": [{"label": label(cfgs[i]), "median_split_o3": float(med[i]), "is_mean": float(NET[i].sum() / N.sum())}
                     for i in np.argsort(-med[: len(cfgs) - 2])[:10]],
           "procedure_paths_o3": [float(x) for x in path_scores], "procedure_median": float(np.median(path_scores)),
           "procedure_p05": float(np.quantile(path_scores, 0.05)),
           "train_best_counts": {label(cfgs[i]): int(c) for i, c in zip(*np.unique(train_best, return_counts=True))},
           "pbo": float((lam <= 0).mean()), "pbo_lambda_median": float(np.median(lam)), "n_comb": len(lam), "dsr": dsr,
           "is_mean_per_symday": float(NET[chosen].sum() / N.sum()), "is_nw_daily": nw, "is_o3": o3_detail(NET[chosen], N),
           "n_days": int(len(days)), "symbol_days": float(N.sum()), "n_trials": C,
           "share_configs_is_mean_gt0": float((NET[: len(cfgs) - 2].sum(1) > 0).mean()),
           "best_is_mean": float((NET[: len(cfgs) - 2].sum(1) / N.sum()).max()),
           "frozen_before_holdout": True}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "s1_selection.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# ------------------------------------------------------------------ holdout + variants (one pass over IS and HO days)


def full_configs(sel: dict) -> list[dict]:
    c = dict(sel["config"])
    base = {k: c[k] for k in ("mode", "k", "g", "J", "w_mu", "q_long", "q_short", "omega", "k_stop", "drift_centre")}
    out = [E.cfg(0, **base, emit=True),                                                   # chosen, 1 lot
           E.cfg(1, **{**base, "w_mu": 0.0}),                                              # same grid, w_mu = 0
           E.cfg(2, mode="peg", k=1.5, J=1, q_long=1.0, q_short=1.0, omega=0.0, drift_centre=False),
           E.cfg(3, mode="peg", k=1.0, J=1, q_long=1.0, q_short=1.0, omega=0.0, drift_centre=False),
           E.cfg(4, **base, cost_mult=1.5),
           E.cfg(5, **base, lots=4.0),
           E.cfg(6, **base, lots=10.0),
           E.cfg(7, **{**base, "w_mu": 0.0}, cost_mult=1.5)]
    return out


def run_full() -> dict:
    sel = json.loads((EV / "s1_selection.json").read_text(encoding="utf-8"))
    return E.run("s1_full", full_configs(sel), E.STAGE2_IS_START, E.LAST_FULL_DAY, threads=2)


def eval_() -> dict:
    sel = json.loads((EV / "s1_selection.json").read_text(encoding="utf-8"))
    L = E.load("s1_full")
    daily = L["daily"]
    names = ["chosen", "chosen_wmu0", "D_m1.5", "D_xstar", "chosen_1.5x", "chosen_4lots", "chosen_10lots", "chosen_wmu0_1.5x"]
    res = {"selection": sel, "variants": {}}
    segs = {"llm_in_sample": np.arange(E.STAGE2_IS_START, D.CUT_DAY), "clean_holdout": np.arange(D.CUT_DAY, E.LAST_FULL_DAY + 1)}
    for seg, dd in segs.items():
        n = daily[0, dd, 0]
        dd = dd[n > 0]
        N = daily[0, dd, 0]
        for ci, nm in enumerate(names):
            A = daily[ci, dd]
            net = A[:, E.COLS.index("net")]
            m = net / N
            row = {"mean_per_symday": float(net.sum() / N.sum()), "nw": St.nw_mean(m, NW_L), "o1": o1(A), "o2": o2(net, N), "o3": o3_detail(net, N),
                   "symbol_days": float(N.sum()), "days": int(len(dd)), "fills_per_symday": float(A[:, E.COLS.index("fills")].sum() / N.sum()),
                   "stops_per_100symday": float(100 * A[:, E.COLS.index("stops")].sum() / N.sum()),
                   "worst_symbol_day": float(A[:, E.COLS.index("min_net")].min()),
                   "decomp_per_symday": {c: float(A[:, E.COLS.index(c)].sum() / N.sum()) for c in ("markout", "inventory", "fees", "funding", "exitcost")},
                   "mean_inv_usd_end": float(A[:, E.COLS.index("inv_usd_end")].sum() / N.sum())}
            res["variants"].setdefault(nm, {})[seg] = row
        # paired vs baselines (daily mean per symbol-day differences)
        for bi, bn in ((2, "D_m1.5"), (3, "D_xstar"), (1, "chosen_wmu0")):
            d = (daily[0, dd, E.COLS.index("net")] - daily[bi, dd, E.COLS.index("net")]) / N
            res.setdefault("paired", {}).setdefault(bn, {})[seg] = St.nw_mean(d, NW_L)
    # symbol-day distribution of the chosen config (1 lot)
    sd = L["symday"]
    if len(sd):
        for seg, dd in segs.items():
            x = sd[np.isin(sd[:, 2], dd), 3]
            res.setdefault("symday_dist", {})[seg] = {"n": int(len(x)), "q01": float(np.quantile(x, 0.01)), "q05": float(np.quantile(x, 0.05)),
                                                       "median": float(np.median(x)), "q95": float(np.quantile(x, 0.95)), "min": float(x.min()),
                                                       "max": float(x.max()), "share_pos": float((x > 0).mean()), "cvar95": St.cvar(-x, 0.95)}
    v = res["variants"]["chosen"]
    is_p = v["llm_in_sample"]["nw"]["p_gt"]
    holm_p = St.holm([is_p])[0]                         # Holm over the tiers tested: tier A only (B-D gated)
    ho_t = v["clean_holdout"]["nw"]["t"]
    beats = all(res["paired"][b]["llm_in_sample"]["p_gt"] < 0.05 and res["paired"][b]["clean_holdout"]["mean"] > 0
                for b in ("D_m1.5", "D_xstar", "chosen_wmu0"))
    crit = {"is_mean_gt0_holm": bool(v["llm_in_sample"]["mean_per_symday"] > 0 and holm_p < 0.05),
            "ho_same_sign_t_ge1": bool(v["clean_holdout"]["mean_per_symday"] > 0 and ho_t >= 1),
            "dsr_ge_095": bool(sel["dsr"]["dsr"] >= 0.95), "pbo_lt_02": bool(sel["pbo"] < 0.2), "beats_baselines": bool(beats)}
    res["criteria"] = crit
    res["holm_p_is"] = holm_p
    passed = all(crit.values())
    # "std" has no contradicts clause; as in INTX's stage 2: IS contradicts iff the IS net is significantly negative (Holm),
    # HO contradicts only if IS contradicts and the HO net is negative too
    is_v = "supports" if passed else ("contradicts" if holm_p_lt(v) < 0.05 else "inconclusive")
    ho_v = "supports" if passed else ("contradicts" if is_v == "contradicts" and v["clean_holdout"]["mean_per_symday"] < 0 else "inconclusive")
    res["ho_one_sided_p_negative"] = v["clean_holdout"]["nw"]["p_lt"]
    res["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    res["tiers"] = {"A": "tested", "B": "not run (tier A did not pass)" if not passed else "pending",
                    "C": "not run (tier gate: needs tier B pass and H-SHMM-4 supports)", "D": "not run (tier gate: needs tier C pass and H-SHMM-5 supports)"}
    (EV / "s1.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def holm_p_lt(v: dict) -> float:
    return St.holm([v["llm_in_sample"]["nw"]["p_lt"]])[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["is", "select", "ho", "eval"])
    a = ap.parse_args()
    if a.cmd == "is":
        r = run_is()
        print(r["hdr"])
    elif a.cmd == "select":
        print(json.dumps(select(), default=float, indent=1)[:3000])
    elif a.cmd == "ho":
        print(run_full()["hdr"])
    else:
        print(json.dumps(eval_(), default=float)[:3000])


if __name__ == "__main__":
    main()
