"""SHMM-B (H-SHMMB-1, H-SHMMB-2, H-SHMMB-S1): tier B of the drift-skewed Bollinger grid on DCX tier 4-6 perps (re-centre
mode, centre EMA half-life, band horizon, inventory slope, caps, stop geometry), bar engine crates/at-shmm (atx-shmm-b),
selection by O3 on the same 45 CPCV splits of llm_in_sample as SHMM, frozen before a single clean_holdout replay.
Registration: research/hypotheses.yaml block SHMM-B (6ba7084) with its operational clarifications.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_b is [--batch b]  -> runs/b_is_<b>.* (4,320 configs, IS days)
    ... select   -> data/research/shmm/eval_b/selection.json (frozen before any HO replay)
    ... ho       -> runs/b_full.* (selected, tier-A chosen, baselines, omega variants, lots, costs; IS and HO days)
    ... eval     -> data/research/shmm/eval_b/eval.json
    ... record   -> research/hypotheses_results.jsonl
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
from ai_trader.research import shmm_s1 as S1
from ai_trader.research import shmm_stats as St

EV = D.OUT / "eval_b"
RCS = ("daily", "4h", "1h", "band")
HCS = (1.0, 4.0, 12.0)
TAUS = (1.0, 4.0, 24.0)
OMS = (0.0, 0.2, 0.5)
CAPS = ((0.0, 3.0), (1.0, 5.0))                                  # (Q_long, Q_short)
STOPS = (("kstop", 0.0), ("sigma1d", 1.0), ("sigma1d", 1.5), ("sigma1d", 2.0), ("capexit", 0.0))
GEOMS = ((1.5, 1.0), (1.5, 1.5), (2.5, 1.0), (2.5, 1.5))         # (k, g); tier-A chosen = (2.5, 1.5)
J, W_MU, K_STOP = 2, 1.0, 2.0
N_BATCH = 4                                                      # IS replay in 4 batches (one per geometry), run one at a time
N_TIER_A = 400
NW_L = S1.NW_L
SEED = 20261220
REPS = 2000
BLOCK = 7.0
NI_MARGIN = 0.001


def grid_configs() -> list[dict]:
    out = []
    for (k, g), rc, hc, tau, om, (ql, qs), (st, m) in itertools.product(GEOMS, RCS, HCS, TAUS, OMS, CAPS, STOPS):
        out.append(E.cfg(len(out), mode="grid", k=k, g=g, J=J, w_mu=W_MU, q_long=ql, q_short=qs, omega=om, k_stop=K_STOP, rc=rc, hc_h=hc,
                         tau_h=tau, stop=st, m_stop=m))
    return out


def tier_a_chosen(id_: int, **kw) -> dict:
    base = dict(mode="grid", k=2.5, g=1.5, J=2, w_mu=1.0, q_long=1.0, q_short=3.0, omega=0.25, k_stop=2.0, rc="daily", hc_h=4.0, tau_h=1.0,
                stop="kstop", m_stop=0.0)
    base.update(kw)
    return E.cfg(id_, **base)


def peg(id_: int, k: float, **kw) -> dict:
    return E.cfg(id_, mode="peg", k=k, J=1, q_long=1.0, q_short=1.0, omega=0.0, drift_centre=False, **kw)


def label(c: dict) -> str:
    if c["mode"] == "peg":
        return "D_m1.5" if c["k"] == 1.5 else "D_xstar"
    st = c["stop"] if c["stop"] != "sigma1d" else f"{c['m_stop']}s1d"
    return (f"k{c['k']}_g{c['g']}_{c['rc']}_hc{c['hc_h']:g}_tau{c['tau_h']:g}_om{c['omega']}_cap{c['q_long']:g}/{c['q_short']:g}_{st}")


KEYS = ("k", "g", "rc", "hc_h", "tau_h", "omega", "q_long", "q_short", "stop", "m_stop")


def same_but(cfgs: list[dict], ref: dict, **kw) -> int:
    want = {k: ref[k] for k in KEYS}
    want.update(kw)
    for i, c in enumerate(cfgs):
        if all(c[k] == want[k] for k in KEYS):
            return i
    raise KeyError(want)


# ------------------------------------------------------------------ IS replay (batches) and selection


def batch_range(b: int) -> tuple[int, int]:
    n = len(grid_configs())
    per = n // N_BATCH
    return b * per, (b + 1) * per if b < N_BATCH - 1 else n


def run_is(b: int, threads: int = 1) -> dict:
    lo, hi = batch_range(b)
    cfgs = grid_configs()[lo:hi]
    return E.run(f"b_is_{b}", cfgs, E.STAGE2_IS_START, D.CUT_DAY - 1, threads=threads, bin_=E.BIN_B)


def is_matrix(col: str = "net") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(C, T) IS sums of `col` over symbols for the 4,320 configs, the symbol-day counts (T,) and the day indices."""
    days = np.arange(E.STAGE2_IS_START, D.CUT_DAY)
    parts = []
    N = None
    for b in range(N_BATCH):
        L = E.load(f"b_is_{b}", mmap=True)
        dly = L["daily"]
        if N is None:
            N = np.asarray(dly[0, days, 0])
        parts.append(np.asarray(dly[:, days, E.COLS.index(col)]))
    X = np.concatenate(parts, axis=0)
    keep = N > 0
    return X[:, keep], N[keep], days[keep]


def o3_fast(net: np.ndarray, n: np.ndarray) -> np.ndarray:
    """S1.o3_vec with the CVaR tail by partition (same values)."""
    tot = n.sum()
    mean = net.sum(1) / max(tot, 1)
    B = np.where(n[None, :] > 0, S1.BOOK * net / np.maximum(n, 1)[None, :], 0.0)
    k = max(1, int(math.ceil(0.05 * B.shape[1] - 1e-9)))
    L = -B
    cv = np.partition(L, L.shape[1] - k, axis=1)[:, L.shape[1] - k:].mean(1)
    c = np.cumsum(B, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((B.shape[0], 1)), c], axis=1), axis=1)[:, 1:]
    dd = (peak - c).max(1)
    feas = (cv <= S1.CVAR_MAX) & (dd <= S1.DD_MAX) & (B.min(1) >= S1.DAY_MIN)
    return np.where(feas, mean, mean - 10.0)


def select() -> dict:
    cfgs = grid_configs()
    NET, N, days = is_matrix("net")
    STOPS_ = is_matrix("stops")[0]
    EXIT = is_matrix("exitcost")[0]
    C = NET.shape[0]
    grp = S1._groups(days)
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
        test_scores[si] = o3_fast(NET[:, te], N[te])
        train_best.append(int(np.argmax(o3_fast(NET[:, tr], N[tr]))))
    med = np.median(test_scores, axis=0)
    chosen = int(np.argmax(med))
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
        path_scores.append(S1.o3(net, nn))
    # PBO (CSCV, 16 day blocks) on O3 over the 4,320 tier-B configs
    blocks = np.array_split(np.arange(len(days)), 16)
    lam = []
    for comb in itertools.combinations(range(16), 8):
        tr = np.concatenate([blocks[i] for i in comb])
        te = np.concatenate([blocks[i] for i in range(16) if i not in comb])
        best = int(np.argmax(o3_fast(NET[:, tr], N[tr])))
        rk = stats.rankdata(o3_fast(NET[:, te], N[te]))[best] / (C + 1)
        lam.append(math.log(rk / (1 - rk)))
    lam = np.array(lam)
    # DSR: chosen IS daily book vs the 400 tier-A + 4,320 tier-B trial Sharpes (same IS days)
    Bk = S1.BOOK * NET / N[None, :]
    sr_b = Bk.mean(1) / Bk.std(1, ddof=1)
    LA = E.load("s1_is", mmap=True)
    A_net = np.asarray(LA["daily"][:N_TIER_A, days, E.COLS.index("net")])
    A_n = np.asarray(LA["daily"][0, days, 0])
    assert np.allclose(A_n, N), "tier-A and tier-B IS symbol-day counts differ"
    BkA = S1.BOOK * A_net / N[None, :]
    sr_a = BkA.mean(1) / BkA.std(1, ddof=1)
    sr_all = np.concatenate([sr_a, sr_b])
    dsr = St.deflated_sharpe(Bk[chosen], sr_all[np.isfinite(sr_all)])
    ref = cfgs[chosen]
    # H-SHMMB-2: omega* in {0.2, 0.5} by median test-split O3 at the selected config's other values
    om_idx = {om: same_but(cfgs, ref, omega=om) for om in OMS}
    om_star = max((0.2, 0.5), key=lambda om: med[om_idx[om]])
    is_mean = NET.sum(1) / N.sum()
    stops_sd = STOPS_.sum(1) / N.sum()
    exit_sd = EXIT.sum(1) / N.sum()

    def marg(key: str, vals) -> dict:
        out = {}
        for v in vals:
            m = np.array([c[key] == v for c in cfgs])
            out[str(v)] = {"is_mean": float(is_mean[m].mean()), "stops_per_symday": float(stops_sd[m].mean()), "exit_per_symday": float(exit_sd[m].mean()),
                           "best_median_o3": float(med[m].max())}
        return out

    cells = {}
    for rc in RCS:
        for st, mm in STOPS:
            m = np.array([c["rc"] == rc and c["stop"] == st and c["m_stop"] == mm for c in cfgs])
            ii = np.flatnonzero(m)
            bi = ii[np.argmax(med[ii])]
            cells[f"{rc}|{st}{mm if st == 'sigma1d' else ''}"] = {"best": label(cfgs[bi]), "best_median_o3": float(med[bi]), "best_is_mean": float(is_mean[bi]),
                                                                  "best_stops_per_symday": float(stops_sd[bi]), "mean_is_mean": float(is_mean[ii].mean()),
                                                                  "mean_stops_per_symday": float(stops_sd[ii].mean())}
    res = {"chosen": chosen, "label": label(ref), "config": ref, "median_split_o3": float(med[chosen]),
           "top15": [{"label": label(cfgs[i]), "median_split_o3": float(med[i]), "is_mean": float(is_mean[i]), "stops_per_symday": float(stops_sd[i])}
                     for i in np.argsort(-med)[:15]],
           "procedure_paths_o3": [float(x) for x in path_scores], "procedure_median": float(np.median(path_scores)),
           "procedure_p05": float(np.quantile(path_scores, 0.05)),
           "train_best_counts": {label(cfgs[i]): int(c) for i, c in zip(*np.unique(train_best, return_counts=True))},
           "pbo": float((lam <= 0).mean()), "pbo_lambda_median": float(np.median(lam)), "n_comb": len(lam), "dsr": dsr,
           "is_mean_per_symday": float(is_mean[chosen]), "is_nw_daily": St.nw_mean(NET[chosen] / N, NW_L), "is_o3": S1.o3_detail(NET[chosen], N),
           "n_days": int(len(days)), "symbol_days": float(N.sum()), "n_trials_dsr": int(len(sr_all)), "n_configs": C,
           "share_configs_is_mean_gt0": float((is_mean > 0).mean()), "best_is_mean": float(is_mean.max()),
           "best_is_mean_label": label(cfgs[int(np.argmax(is_mean))]),
           "omega_star": om_star, "omega_median_o3": {str(om): float(med[om_idx[om]]) for om in OMS},
           "omega_is_mean": {str(om): float(is_mean[om_idx[om]]) for om in OMS},
           "marginals": {k: marg(k, v) for k, v in (("rc", RCS), ("hc_h", HCS), ("tau_h", TAUS), ("omega", OMS), ("q_short", (3.0, 5.0)),
                                                       ("stop", ("kstop", "sigma1d", "capexit")), ("m_stop", (0.0, 1.0, 1.5, 2.0)), ("k", (1.5, 2.5)),
                                                       ("g", (1.0, 1.5)))},
           "cells_stop_x_recentre": cells, "frozen_before_holdout": True}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "selection.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# ------------------------------------------------------------------ holdout + variants (one pass over IS and HO days)

FULL_NAMES = ["selected", "tierA", "selected_wmu0", "D_m1.5", "D_xstar", "h2_omega_star", "h2_omega0",
              "selected_4lots", "selected_10lots", "tierA_4lots", "tierA_10lots", "selected_wmu0_4lots", "selected_wmu0_10lots",
              "D_m1.5_4lots", "D_m1.5_10lots", "D_xstar_4lots", "D_xstar_10lots", "selected_1.5x", "tierA_1.5x"]


def full_configs(sel: dict) -> list[dict]:
    c = dict(sel["config"])
    base = {k: c[k] for k in ("mode", "k", "g", "J", "w_mu", "q_long", "q_short", "omega", "k_stop", "drift_centre", "rc", "hc_h", "tau_h", "stop",
                              "m_stop")}
    w0 = {**base, "w_mu": 0.0}
    out = [E.cfg(0, **base, emit=True), tier_a_chosen(1, emit=True), E.cfg(2, **w0), peg(3, 1.5), peg(4, 1.0),
           E.cfg(5, **{**base, "omega": sel["omega_star"]}), E.cfg(6, **{**base, "omega": 0.0}),
           E.cfg(7, **base, lots=4.0), E.cfg(8, **base, lots=10.0), tier_a_chosen(9, lots=4.0), tier_a_chosen(10, lots=10.0),
           E.cfg(11, **w0, lots=4.0), E.cfg(12, **w0, lots=10.0), peg(13, 1.5, lots=4.0), peg(14, 1.5, lots=10.0), peg(15, 1.0, lots=4.0),
           peg(16, 1.0, lots=10.0), E.cfg(17, **base, cost_mult=1.5), tier_a_chosen(18, cost_mult=1.5)]
    assert [o["id"] for o in out] == list(range(19)) and len(out) == len(FULL_NAMES)
    return out


def run_full(threads: int = 1) -> dict:
    sel = json.loads((EV / "selection.json").read_text(encoding="utf-8"))
    return E.run("b_full", full_configs(sel), E.STAGE2_IS_START, E.LAST_FULL_DAY, threads=threads, bin_=E.BIN_B)


def stationary_idx(T: int, rng: np.random.Generator, mean_block: float = BLOCK) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (geometric blocks, wrap-around)."""
    p = 1.0 / mean_block
    out = np.empty(T, dtype=int)
    i = rng.integers(T)
    for t in range(T):
        if t > 0 and rng.random() < p:
            i = rng.integers(T)
        out[t] = i
        i = (i + 1) % T
    return out


def boot_draws(T: int, reps: int = REPS, seed: int = SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [stationary_idx(T, rng) for _ in range(reps)]


def _var(s1: np.ndarray, s2: np.ndarray, n: np.ndarray) -> float:
    N = n.sum()
    m = s1.sum() / N
    return float(s2.sum() / N - m * m)


def eval_() -> dict:
    sel = json.loads((EV / "selection.json").read_text(encoding="utf-8"))
    L = E.load("b_full")
    daily = L["daily"]
    ci = {nm: i for i, nm in enumerate(FULL_NAMES)}
    col = E.COLS.index
    res: dict = {"selection": {k: sel[k] for k in sel if k not in ("marginals", "cells_stop_x_recentre")}, "variants": {}, "paired": {}, "h1": {}, "h2": {}}
    segs = {"llm_in_sample": np.arange(E.STAGE2_IS_START, D.CUT_DAY), "clean_holdout": np.arange(D.CUT_DAY, E.LAST_FULL_DAY + 1)}
    for seg, dd in segs.items():
        n = daily[0, dd, 0]
        dd = dd[n > 0]
        N = daily[0, dd, 0]
        for nm, i in ci.items():
            A = daily[i, dd]
            net = A[:, col("net")]
            row = {"mean_per_symday": float(net.sum() / N.sum()), "nw": St.nw_mean(net / N, NW_L), "o1": S1.o1(A), "o2": S1.o2(net, N),
                   "o3": S1.o3_detail(net, N), "symbol_days": float(N.sum()), "days": int(len(dd)),
                   "fills_per_symday": float(A[:, col("fills")].sum() / N.sum()), "stops_per_symday": float(A[:, col("stops")].sum() / N.sum()),
                   "worst_symbol_day": float(A[:, col("min_net")].min()),
                   "decomp_per_symday": {c: float(A[:, col(c)].sum() / N.sum()) for c in ("spread", "markout", "inventory", "fees", "funding", "exitcost")},
                   "inventory_sd_symday": math.sqrt(max(_var(A[:, col("inventory")], A[:, col("inv2")], N), 0.0)),
                   "mean_inv_usd_end": float(A[:, col("inv_usd_end")].sum() / N.sum())}
            res["variants"].setdefault(nm, {})[seg] = row
        for bn in ("tierA", "selected_wmu0", "D_m1.5", "D_xstar"):
            d = (daily[ci["selected"], dd, col("net")] - daily[ci[bn], dd, col("net")]) / N
            res["paired"].setdefault(bn, {})[seg] = St.nw_mean(d, NW_L)
        draws = boot_draws(len(dd))
        # H-SHMMB-1: stop frequency and stop + exit cost, selected vs tier-A chosen
        ea, es = daily[ci["tierA"], dd, col("exitcost")], daily[ci["selected"], dd, col("exitcost")]
        ca, cs = ea.sum() / N.sum(), es.sum() / N.sum()
        diff_b = np.array([(ea[ix].sum() - es[ix].sum()) / N[ix].sum() for ix in draws])
        imp_b = np.array([1 - es[ix].sum() / ea[ix].sum() for ix in draws])
        res["h1"][seg] = {"stops_per_symday_selected": res["variants"]["selected"][seg]["stops_per_symday"],
                          "stops_per_symday_tierA": res["variants"]["tierA"][seg]["stops_per_symday"],
                          "exit_cost_selected": float(cs), "exit_cost_tierA": float(ca), "improvement_usd": float(ca - cs),
                          "improvement_rel": float(1 - cs / ca), "p_boot_improvement_le0": float((diff_b <= 0).mean()),
                          "p_boot_rel_le_half": float((imp_b <= 0.5).mean()), "ci95_improvement_usd": [float(np.quantile(diff_b, 0.025)), float(np.quantile(diff_b, 0.975))],
                          "nw_daily_improvement": St.nw_mean((ea - es) / N, NW_L)}
        # H-SHMMB-2: inventory-drift variance and net non-inferiority, omega* vs omega 0
        ip, i0 = ci["h2_omega_star"], ci["h2_omega0"]
        s1p, s2p = daily[ip, dd, col("inventory")], daily[ip, dd, col("inv2")]
        s10, s20 = daily[i0, dd, col("inventory")], daily[i0, dd, col("inv2")]
        npo, n0 = daily[ip, dd, col("net")], daily[i0, dd, col("net")]
        R = _var(s1p, s2p, N) / _var(s10, s20, N)
        R_b = np.array([_var(s1p[ix], s2p[ix], N[ix]) / _var(s10[ix], s20[ix], N[ix]) for ix in draws])
        dn = (npo.sum() - n0.sum()) / N.sum()
        dn_b = np.array([(npo[ix].sum() - n0[ix].sum()) / N[ix].sum() for ix in draws])
        res["h2"][seg] = {"omega_star": sel["omega_star"], "var_ratio": float(R), "p_boot_ratio_ge1": float((R_b >= 1).mean()),
                          "ci95_ratio": [float(np.quantile(R_b, 0.025)), float(np.quantile(R_b, 0.975))],
                          "var_omega_star": _var(s1p, s2p, N), "var_omega0": _var(s10, s20, N), "net_diff": float(dn),
                          "p_boot_net_diff_le_margin": float((dn_b <= -NI_MARGIN).mean()),
                          "ci90_net_diff": [float(np.quantile(dn_b, 0.05)), float(np.quantile(dn_b, 0.95))],
                          "nw_daily_net_diff": St.nw_mean((npo - n0) / N, NW_L),
                          "inventory_mean_omega_star": float(s1p.sum() / N.sum()), "inventory_mean_omega0": float(s10.sum() / N.sum())}
    # stop frequency per symbol-day from the emitted symbol-days (selected = cfg 0, tier A = cfg 1)
    sd = L["symday"]
    sdc = {c: i for i, c in enumerate(L["hdr"]["sd_cols"])}
    for seg, dd in segs.items():
        for cid, nm in ((0, "selected"), (1, "tierA")):
            m = (sd[:, sdc["cfg"]] == cid) & np.isin(sd[:, sdc["day"]], dd)
            x = sd[m]
            st = x[:, sdc["stops"]]
            per_sym = {}
            for s_, v in zip(x[:, sdc["sym"]].astype(int), st):
                a = per_sym.setdefault(s_, [0.0, 0])
                a[0] += v
                a[1] += 1
            ps = np.array([a[0] / a[1] for a in per_sym.values() if a[1] >= 20])
            net = x[:, sdc["net"]]
            res.setdefault("stopfreq", {}).setdefault(nm, {})[seg] = {
                "symbol_days": int(len(x)), "mean": float(st.mean()), "share_ge1": float((st >= 1).mean()), "share_ge2": float((st >= 2).mean()),
                "max": float(st.max()), "per_symbol_q": {q: float(np.quantile(ps, float(q))) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")} if len(ps) else {},
                "n_symbols_ge20d": int(len(ps)), "net_on_stop_days": float(net[st >= 1].mean()) if (st >= 1).any() else float("nan"),
                "net_on_nostop_days": float(net[st == 0].mean())}
            res.setdefault("symday_dist", {}).setdefault(nm, {})[seg] = {
                "n": int(len(net)), "q01": float(np.quantile(net, 0.01)), "q05": float(np.quantile(net, 0.05)), "median": float(np.median(net)),
                "q95": float(np.quantile(net, 0.95)), "min": float(net.min()), "max": float(net.max()), "share_pos": float((net > 0).mean()),
                "cvar95": St.cvar(-net, 0.95)}
    # ---------------- verdicts
    h1 = res["h1"]
    i1 = h1["llm_in_sample"]
    v1_is = ("supports" if (i1["stops_per_symday_selected"] < 0.2 and i1["improvement_rel"] > 0.5 and i1["p_boot_improvement_le0"] < 0.05)
             else "contradicts" if i1["p_boot_improvement_le0"] > 0.5 else "inconclusive")
    h1o = h1["clean_holdout"]
    v1_ho = ("supports" if (h1o["improvement_usd"] > 0 and h1o["p_boot_improvement_le0"] < 0.05)
             else "contradicts" if h1o["p_boot_improvement_le0"] > 0.5 else "inconclusive")
    res["h1"]["registered_holdout_improvement_gt0"] = bool(h1o["improvement_usd"] > 0)
    res["h1"]["criteria_is"] = {"stops_lt_0.2": bool(i1["stops_per_symday_selected"] < 0.2), "improvement_gt_half": bool(i1["improvement_rel"] > 0.5),
                                "p_lt_0.05": bool(i1["p_boot_improvement_le0"] < 0.05)}
    res["h1"]["verdict"] = {"llm_in_sample": v1_is, "clean_holdout": v1_ho}
    h2 = res["h2"]
    i2, o2_ = h2["llm_in_sample"], h2["clean_holdout"]
    v2_is = ("supports" if (i2["var_ratio"] < 0.75 and i2["p_boot_ratio_ge1"] < 0.05 and i2["p_boot_net_diff_le_margin"] < 0.05)
             else "contradicts" if i2["p_boot_ratio_ge1"] > 0.5 else "inconclusive")
    v2_ho = ("supports" if (o2_["var_ratio"] < 1 and o2_["p_boot_ratio_ge1"] < 0.05)
             else "contradicts" if o2_["p_boot_ratio_ge1"] > 0.5 else "inconclusive")
    res["h2"]["registered_holdout_ratio_lt1"] = bool(o2_["var_ratio"] < 1)
    res["h2"]["criteria_is"] = {"ratio_lt_0.75": bool(i2["var_ratio"] < 0.75), "p_ratio_lt_0.05": bool(i2["p_boot_ratio_ge1"] < 0.05),
                                "non_inferior": bool(i2["p_boot_net_diff_le_margin"] < 0.05)}
    res["h2"]["verdict"] = {"llm_in_sample": v2_is, "clean_holdout": v2_ho}
    # H-SHMMB-S1: std with PBO < 0.2; Holm over tiers A and B
    v = res["variants"]["selected"]
    s1a = json.loads((S1.EV / "s1.json").read_text(encoding="utf-8"))
    pA = s1a["variants"]["chosen"]["llm_in_sample"]["nw"]["p_gt"]
    pB = v["llm_in_sample"]["nw"]["p_gt"]
    holm_gt = St.holm([pA, pB])[1]
    holm_lt = St.holm([s1a["variants"]["chosen"]["llm_in_sample"]["nw"]["p_lt"], v["llm_in_sample"]["nw"]["p_lt"]])[1]
    beats = {b: bool(res["paired"][b]["llm_in_sample"]["mean"] > 0 and res["paired"][b]["llm_in_sample"]["p_gt"] < 0.05
                     and res["paired"][b]["clean_holdout"]["mean"] > 0) for b in ("tierA", "selected_wmu0", "D_m1.5", "D_xstar")}
    crit = {"is_mean_gt0_holm": bool(v["llm_in_sample"]["mean_per_symday"] > 0 and holm_gt < 0.05),
            "ho_same_sign_t_ge1": bool(v["clean_holdout"]["mean_per_symday"] > 0 and v["clean_holdout"]["nw"]["t"] >= 1),
            "dsr_ge_095": bool(sel["dsr"]["dsr"] >= 0.95), "pbo_lt_02": bool(sel["pbo"] < 0.2), "beats_baselines": bool(all(beats.values()))}
    passed = all(crit.values())
    is_v = "supports" if passed else ("contradicts" if (v["llm_in_sample"]["mean_per_symday"] < 0 and holm_lt < 0.05) else "inconclusive")
    ho_v = "supports" if passed else ("contradicts" if is_v == "contradicts" and v["clean_holdout"]["mean_per_symday"] < 0 else "inconclusive")
    res["s1"] = {"criteria": crit, "beats": beats, "holm_p_gt_is": holm_gt, "holm_p_lt_is": holm_lt, "p_gt_tierA_is": pA,
                 "ho_one_sided_p_negative": v["clean_holdout"]["nw"]["p_lt"], "verdict": {"llm_in_sample": is_v, "clean_holdout": ho_v},
                 "tiers": {"A": "tested (SHMM)", "B": "tested (this)", "C": "closed (H-SHMM-4 inconclusive)", "D": "closed (H-SHMM-5 inconclusive)"}}
    (EV / "eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# ------------------------------------------------------------------ record

REPORT = "research/reports/shmm_b_2026-12-20.md"


def _r(x, nd=5):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, nd) for v in x[:12]]
    return x


def record_rows(dry: bool = False) -> list[tuple]:
    from ai_trader.research.hypotheses import record

    r = json.loads((EV / "eval.json").read_text(encoding="utf-8"))
    sel = r["selection"]
    rows = []
    for seg in ("llm_in_sample", "clean_holdout"):
        m1 = {"selected": sel["label"], **_r(r["h1"][seg]), "criteria_is": r["h1"]["criteria_is"],
              "registered_holdout_improvement_gt0": r["h1"]["registered_holdout_improvement_gt0"]}
        rows.append(("H-SHMMB-1", seg, r["h1"]["verdict"][seg], m1,
                     f"SHMM-B ({REPORT}); O3-selected tier-B config vs tier-A chosen re-run in the extended bar engine; stop + exit cost per symbol-day, stationary bootstrap (mean block 7 d, 2,000 reps)",
                     "data/research/shmm/eval_b/eval.json"))
        m2 = {"selected": sel["label"], **_r(r["h2"][seg]), "criteria_is": r["h2"]["criteria_is"],
              "registered_holdout_ratio_lt1": r["h2"]["registered_holdout_ratio_lt1"]}
        rows.append(("H-SHMMB-2", seg, r["h2"]["verdict"][seg], m2,
                     f"SHMM-B ({REPORT}); omega* (IS CPCV median O3) vs omega 0 at the selected values; inventory-drift variance ratio and net non-inferiority (0.001 USD), stationary bootstrap",
                     "data/research/shmm/eval_b/eval.json"))
        v = r["variants"]
        m3 = {"selected": sel["label"], "criteria": r["s1"]["criteria"], "beats": r["s1"]["beats"], "holm_p_gt_is": _r(r["s1"]["holm_p_gt_is"]),
              "net": {k: _r(v[k][seg]["mean_per_symday"]) for k in v}, "nw_selected": _r(v["selected"][seg]["nw"]),
              "decomp_selected": _r(v["selected"][seg]["decomp_per_symday"]), "stops_selected": _r(v["selected"][seg]["stops_per_symday"]),
              "paired": {b: _r(r["paired"][b][seg]) for b in r["paired"]}, "dsr": _r(sel["dsr"]), "pbo": _r(sel["pbo"]),
              "procedure_median_o3": _r(sel["procedure_median"]), "n_trials_dsr": sel["n_trials_dsr"], "tiers": r["s1"]["tiers"]}
        rows.append(("H-SHMMB-S1", seg, r["s1"]["verdict"][seg], m3,
                     f"SHMM-B ({REPORT}); tier-B grid (4,320 configs) in the bar engine, pessimistic trade-through fills, O3 on CPCV splits (IS), frozen, single HO replay; paper / research only (short bias)",
                     "data/research/shmm/eval_b/eval.json"))
    for hid, seg, verdict, m, note, data in rows:
        print(hid, seg, verdict)
        if not dry:
            record(hid, seg, verdict, m, note=note, data=data)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["is", "select", "ho", "eval", "record"])
    ap.add_argument("--batch", type=int, default=-1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.cmd == "is":
        for b in ([a.batch] if a.batch >= 0 else range(N_BATCH)):
            print(run_is(b)["hdr"])
    elif a.cmd == "select":
        print(json.dumps(select(), default=float, indent=1)[:4000])
    elif a.cmd == "ho":
        print(run_full()["hdr"])
    elif a.cmd == "eval":
        print(json.dumps(eval_(), default=float)[:4000])
    else:
        record_rows(dry=a.dry)


if __name__ == "__main__":
    main()
