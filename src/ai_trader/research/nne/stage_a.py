"""NNE generation 1, stage A evaluation (llm_in_sample only) and result recording.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.nne.stage_a <family> [--record]

Per hypothesis (registration header): the config with the lowest CV mean pooled QS is chosen from its declared grid; its
daily paired pooled QS difference vs NNX-Q and vs LinQ (identical rows, Newey-West lag 5, one-sided) gives the IUT p; the
deflated p (validity.deflated_t on the improvement t = min(-t_vs_NNXQ, -t_vs_LinQ), N = all generation-1 trial rows in the
registry at evaluation time) applies to the hypotheses whose candidate is selected from a grid on that statistic (H-1, 4, 5,
6, 7, 8, 10, 12, 13, 17); single-p hypotheses (H-2, 3, 9, 11, 14, 15, 16) have no grid on that statistic and use their p.
Stage-A pass = Holm-adjusted p (within family) < 0.05 AND (where applicable) deflated p < 0.05.
llm_in_sample verdict: supports iff stage A passes; contradicts iff the candidate is worse than its comparator at one-sided
5% after Holm; else inconclusive. Hypotheses that do not pass stage A get a clean_holdout row 'inconclusive' with
read = False (the holdout is not read; LORD++ p = 1).
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.ml import nnx as nx
from ai_trader.research.nne import gen1 as G
from ai_trader.research.nne import validity as V
from ai_trader.research.nne.registry import Registry

FAMILIES = {"nne_disc": ["H-NNE-1", "H-NNE-2", "H-NNE-3", "H-NNE-4", "H-NNE-5"],
            "nne_fuse": ["H-NNE-6", "H-NNE-7", "H-NNE-8", "H-NNE-9"],
            "nne_jepa": ["H-NNE-10", "H-NNE-11"],
            "nne_arch": ["H-NNE-12", "H-NNE-13", "H-NNE-14"],
            "nne_mi": ["H-NNE-15", "H-NNE-16"],
            "nne_alt": ["H-NNE-17"]}
GRID_HYPS = {"H-NNE-1", "H-NNE-4", "H-NNE-5", "H-NNE-6", "H-NNE-7", "H-NNE-8", "H-NNE-10", "H-NNE-12", "H-NNE-13", "H-NNE-17"}


def _jobs(prefix: str) -> list[str]:
    return [j for j in G.JOBS if j.startswith(prefix)]


def deflation(t_best: float) -> dict:
    ts = Registry().t_stats(G.GEN, key="t_improve")
    return V.deflated_t(t_best, ts)


def grid_vs_refs(jobs: list[str], rowset: str = "main", variant: str | None = None, which: str = "p",
                 iut_horizons: bool = False) -> dict:
    refs = G.REFS[rowset]
    Rn = G.load_job(refs["nnxq"])[0]["q"]
    Rl = G.load_job(refs["linq"])[0]["q"]
    grid = {}
    for j in jobs:
        S, metas = G.load_job(j)
        v = variant or G.JOBS[j].get("main_variant", "q")
        grid[j] = {"qs": G.mean_qs(S[v], which), "S": S[v], "metas": metas}
    best = min(grid, key=lambda j: grid[j]["qs"])
    c = grid[best]["S"]
    pn, pl_ = G.paired(c, Rn, which), G.paired(c, Rl, which)
    by_h = {f"h{h}": {"vs_nnxq": G.paired(c, Rn, str(k)), "vs_linq": G.paired(c, Rl, str(k))} for k, h in enumerate(V.H)}
    if iut_horizons:  # IUT over 3 horizons x 2 references (H-NNE-10)
        ps = [by_h[h][r]["p_lt"] for h in by_h for r in ("vs_nnxq", "vs_linq")]
        ts = [-by_h[h][r]["t"] for h in by_h for r in ("vs_nnxq", "vs_linq")]
        p, t_imp = float(max(ps)), float(min(ts))
        pc = float(min(1.0, 3 * min(by_h[h]["vs_nnxq"]["p_gt"] for h in by_h)))
    else:
        p, t_imp, pc = V.budget_iut(pn["p_lt"], pl_["p_lt"]), float(min(-pn["t"], -pl_["t"])), pn["p_gt"]
    return {"chosen": best, "grid_qs": {j: g["qs"] for j, g in grid.items()}, "qs_nnxq": G.mean_qs(Rn, which),
            "qs_linq": G.mean_qs(Rl, which), "which": which, "vs_nnxq": pn, "vs_linq": pl_, "by_h": by_h, "p": p,
            "p_contra": pc, "t_improve": t_imp, "deflation": deflation(t_imp),
            "fold_meta_chosen": [{k: m.get(k) for k in ("latent_rank", "latent_sd", "jepa_epochs", "chosen_round", "sparsity")
                                  if k in m} for m in grid[best]["metas"]]}


def h2_h3(h1: dict) -> tuple[dict, dict]:
    """H-2: round 5 (83% sparsity) of the H-1 schedule if it uses frac 0.3, else the frac-0.3 schedule with the same rewind;
    non-inferiority (r5 - 1.001 x r0). H-3: r5 vs the same mask re-initialised (reinit5)."""
    ch = h1["chosen"]
    cfg = G.JOBS[ch]["config"]
    job = ch if cfg["frac"] == 0.3 else f"imp_f0.3_rw{cfg['rewind']}"
    S, metas = G.load_job(job)
    ni = G.paired(S["r5"], S["r0"], scale_r=1.001)
    worse = G.paired(S["r5"], S["r0"], scale_r=1.001)
    sp = [m["sparsity"][-1] for m in metas]
    h2 = {"job": job, "sparsity_r5": sp, "qs_r5": G.mean_qs(S["r5"]), "qs_r0": G.mean_qs(S["r0"]),
          "noninf": ni, "p": ni["p_lt"], "p_contra": worse["p_gt"],
          "rel_r5_vs_r0_pct": 100 * (G.mean_qs(S["r5"]) / G.mean_qs(S["r0"]) - 1),
          "curve_qs": {r: G.mean_qs(S[f"r{r}"]) for r in range(6)}, "chosen_rounds": [m["chosen_round"] for m in metas]}
    d = G.paired(S["r5"], S["reinit5"])
    h3 = {"job": job, "qs_ticket": G.mean_qs(S["r5"]), "qs_reinit": G.mean_qs(S["reinit5"]), "ticket_vs_reinit": d,
          "p": d["p_lt"], "p_contra": d["p_gt"]}
    return h2, h3


def verdicts(family: str, res: dict) -> dict:
    ids = [h for h in FAMILIES[family] if h in res]
    # family members not evaluated yet enter Holm at p = 1 (conservative: their later p can only lower the adjustment)
    hp = nx.holm({h: (res[h]["p"] if h in res else 1.0) for h in FAMILIES[family]})
    hc = nx.holm({h: (res[h].get("p_contra", 1.0) if h in res else 1.0) for h in FAMILIES[family]})
    out = {}
    for h in ids:
        r = res[h]
        dp = r.get("deflation", {}).get("p_deflated") if h in GRID_HYPS else None
        passed = hp[h] < 0.05 and (dp is None or dp < 0.05)
        v = "supports" if passed else ("contradicts" if hc[h] < 0.05 else "inconclusive")
        out[h] = {"verdict": v, "stage_a_pass": bool(passed), "p": r["p"], "holm_p": hp[h], "p_deflated": dp,
                  "p_contra": r.get("p_contra"), "holm_p_contra": hc[h]}
    return out


def record(family: str, res: dict, V_: dict, notes: dict) -> None:
    from ai_trader.research.hypotheses import record as rec

    for h, v in V_.items():
        m = {**{k: v[k] for k in ("p", "holm_p", "p_deflated", "p_contra", "holm_p_contra", "stage_a_pass")},
             "estimates": _slim(res[h])}
        rec(h, "llm_in_sample", v["verdict"], m, note=notes.get(h, "") + " | NNE gen 1 stage A: purged blocked 5-fold CV on "
            "llm_in_sample (t + 24 h <= 2026-07-01), 3 seeds, identical rows for candidate / NNX-Q / LinQ, NW lag 5 daily paired",
            data="NNE in-sample panel (nnx_data snapshot 2026-12-04 22:40), universe L 23 perps, data_hash in trials.jsonl")
        if not v["stage_a_pass"]:
            extra_note = "; Kronos dropped from the program by the user (2026-12-06)" if h == "H-NNE-6" else ""
            rec(h, "clean_holdout", "inconclusive", {"read": False, "lord_pp_p": 1.0},
                note="NNE gen 1: stage A did not pass, so clean_holdout was not read (registered rule); enters LORD++ with "
                     "p = 1" + extra_note)


def _slim(r: dict) -> dict:
    drop = {"S", "metas"}
    return json.loads(json.dumps({k: v for k, v in r.items() if k not in drop}, default=G._js))


def h9() -> dict:
    S, metas = G.load_job("graft_r9")
    g, rec, rm = S["graft"], S["recipient"], S["rand_mean"]
    i_ = G.paired(g, rm, cells=[9])
    ii = G.paired(g, rec, cells=[9])
    draws = np.array([m["rand_r9_sum_cnt"] for m in metas])  # (folds, draws, 2)
    rq = draws[..., 0].sum(0) / draws[..., 1].sum(0)
    gq = G.mean_qs(g, cells=[9])
    pct = float(np.mean(rq > gq))
    p = V.budget_iut(i_["p_lt"], ii["p_lt"]) if pct >= 0.95 else 1.0
    return {"qs_r9": {"graft": gq, "recipient": G.mean_qs(rec, cells=[9]), "rand_mean": G.mean_qs(rm, cells=[9])},
            "qs_all": {"graft": G.mean_qs(g), "recipient": G.mean_qs(rec), "rand_mean": G.mean_qs(rm)},
            "vs_random_r9": i_, "vs_recipient_r9": ii, "share_random_worse": pct, "p": float(p), "p_contra": ii["p_gt"],
            "selected_units": [m["selected"] for m in metas], "spec": [m["spec"] for m in metas]}


def h11(job: str, B: int = 2000, block: float = 10.0) -> dict:
    """Selectivity of the JEPA latent probes over max(random-init encoder, raw-window PCA); day-block stationary bootstrap."""
    parts = [np.load(G.ck_dir(job) / f"h11_fold{k}.npz") for k in range(G.K)]
    ctx_days = None
    cell = np.concatenate([p["cell"] for p in parts]).astype(int)
    rv = np.concatenate([p["rv"] for p in parts]).astype(float)
    te = np.concatenate([p["te_idx"] for p in parts])
    from ai_trader.research.nne.data import load_insample, rows

    P = load_insample()
    ti, _ = rows(P, sub=None)
    day = (P["ts"][ti][te] // V.DAY).astype(np.int64)
    del P, ctx_days
    names = ("trained", "random", "pca")
    ud, dinv = np.unique(day, return_inverse=True)
    nd = len(ud)
    # per-day sufficient statistics
    okc = cell > 0
    stats = {}
    for nm in names:
        pc = np.concatenate([p[f"{nm}_cell"] for p in parts]).astype(int)
        pr = np.concatenate([p[f"{nm}_rv"] for p in parts]).astype(float)
        corr = np.zeros((nd, 10))
        tot = np.zeros((nd, 10))
        np.add.at(tot, (dinv[okc], cell[okc]), 1)
        np.add.at(corr, (dinv[okc], cell[okc]), (pc[okc] == cell[okc]).astype(float))
        okr = np.isfinite(rv) & np.isfinite(pr)
        sy = np.bincount(dinv[okr], weights=rv[okr], minlength=nd)
        syy = np.bincount(dinv[okr], weights=rv[okr] ** 2, minlength=nd)
        see = np.bincount(dinv[okr], weights=(rv[okr] - pr[okr]) ** 2, minlength=nd)
        n = np.bincount(dinv[okr], minlength=nd).astype(float)
        stats[nm] = (corr, tot, sy, syy, see, n)

    def metrics(w):
        out = {}
        for nm, (corr, tot, sy, syy, see, n) in stats.items():
            c, t = (w[:, None] * corr).sum(0)[1:], (w[:, None] * tot).sum(0)[1:]
            ba = float(np.mean(c[t > 0] / t[t > 0]))
            N, Sy, Syy, See = (w * n).sum(), (w * sy).sum(), (w * syy).sum(), (w * see).sum()
            r2 = float(1 - See / (Syy - Sy * Sy / N))
            out[nm] = (ba, r2)
        sel_a = out["trained"][0] - max(out["random"][0], out["pca"][0])
        sel_b = out["trained"][1] - max(out["random"][1], out["pca"][1])
        return out, sel_a, sel_b

    obs, sa, sb = metrics(np.ones(nd))
    rng = np.random.default_rng(20261205)
    cnt_a = cnt_b = 0
    for _ in range(B):
        idx = np.empty(nd, dtype=int)
        idx[0] = rng.integers(nd)
        jumps = rng.random(nd) < 1 / block
        starts = rng.integers(nd, size=nd)
        for i in range(1, nd):
            idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % nd
        w = np.bincount(idx, minlength=nd).astype(float)
        _, a, b = metrics(w)
        cnt_a += a <= 0.05
        cnt_b += b <= 0.05
    pa, pb = (cnt_a + 1) / (B + 1), (cnt_b + 1) / (B + 1)
    return {"job": job, "bal_acc": {k: v[0] for k, v in obs.items()}, "r2": {k: v[1] for k, v in obs.items()},
            "selectivity_cell": sa, "selectivity_rv": sb, "p_cell": float(pa), "p_rv": float(pb), "p": float(max(pa, pb)),
            "p_contra": 1.0, "n_test_rows": int(len(cell)), "days": int(nd)}


def _extra_parts(best: str) -> list:
    d = G.ck_dir(f"best_extra_{best.replace(':', '_')}")
    return [np.load(d / f"extra_fold{k}.npz") for k in range(G.K)]


def h14(best: str) -> dict:
    """Brier skill of the isotonic-calibrated P(z_h > 0) of the best gen-1 model over the training base rate; per horizon
    daily mean (Brier_base - Brier_model), NW lag 5, one-sided (> 0); Bonferroni x3 on the best horizon."""
    parts = _extra_parts(best)
    out = {}
    for k, h in enumerate(V.H):
        dd, bm, bb = [], [], []
        days = []
        for p_ in parts:
            y = p_["y_up"][:, k].astype(float)
            ok = y >= 0
            pm = (p_["pu"][ok, k] - y[ok]) ** 2
            pb = (p_["base"][k] - y[ok]) ** 2
            dd.append(pb - pm)
            bm.append(pm)
            bb.append(pb)
            days.append(p_["day"][ok])
        d, dy = np.concatenate(dd), np.concatenate(days)
        _, dm = nx.per_day(d, dy)
        r = nx.nw(dm, lag=5)
        bmc, bbc = np.concatenate(bm), np.concatenate(bb)
        out[f"h{h}"] = {"brier_model": float(bmc.mean()), "brier_base": float(bbc.mean()),
                        "skill": float(1 - bmc.mean() / bbc.mean()), "t": r["t"], "p_gt": r["p_gt"], "p_lt": r["p_lt"],
                        "days": r["n"]}
    p = float(min(1.0, 3 * min(v["p_gt"] for v in out.values())))
    pc = float(max(v["p_lt"] for v in out.values()))  # contradicts: skill < 0 at every horizon (IUT)
    return {"best": best, "by_h": out, "p": p, "p_contra": pc}


def h16(best: str, k: int = 9, B: int = 1000, block: float = 10.0) -> dict:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import adjusted_mutual_info_score as ami

    parts = _extra_parts(best)
    cell = np.concatenate([p_["cell"] for p_ in parts]).astype(int)
    day = np.concatenate([p_["sday"] for p_ in parts]).astype(np.int64)
    Ztr = np.concatenate([p_["z_tr"] for p_ in parts]).astype(np.float32)
    Zr = np.concatenate([p_["z_rand"] for p_ in parts], axis=1).astype(np.float32)  # (5, n, d)
    ok = cell >= 1
    cell, day, Ztr, Zr = cell[ok], day[ok], Ztr[ok], Zr[:, ok]

    def labels(Z):
        Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        return MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit_predict(Zs)

    lt = labels(Ztr)
    lr = [labels(Zr[i]) for i in range(Zr.shape[0])]
    a_tr = float(ami(cell, lt))
    a_r = [float(ami(cell, x)) for x in lr]
    sel = a_tr - max(a_r)
    ud, inv = np.unique(day, return_inverse=True)
    nd = len(ud)
    rows_by_day = [np.nonzero(inv == i)[0] for i in range(nd)]
    rng = np.random.default_rng(20261205)
    cnt = 0
    for _ in range(B):
        idx = np.empty(nd, dtype=int)
        idx[0] = rng.integers(nd)
        jumps = rng.random(nd) < 1 / block
        starts = rng.integers(nd, size=nd)
        for i in range(1, nd):
            idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % nd
        rr = np.concatenate([rows_by_day[i] for i in idx])
        s_tr = ami(cell[rr], lt[rr])
        s_r = max(ami(cell[rr], x[rr]) for x in lr)
        cnt += (s_tr - s_r) <= 0.02
    p = (cnt + 1) / (B + 1)
    tab = np.zeros((k, 10), dtype=int)
    np.add.at(tab, (lt, cell), 1)
    return {"best": best, "ami_trained": a_tr, "ami_random": a_r, "selectivity": sel, "p": float(p), "p_contra": 1.0,
            "n_rows": int(len(cell)), "days": int(nd), "cluster_by_cell": tab.tolist()}


def h15() -> dict:
    """NNX-Q (ref_nnxq) CV residuals by v0 cell: chosen cell (max share x excess) on days < 2024-07-01, its rank on
    2024-07-01 .. 2026-06-30, within-day cell permutation p of rank <= observed (2000 draws)."""
    S = G.load_job("ref_nnxq")[0]["q"]
    day, cell = S["key"] // 10, S["key"] % 10
    split = np.datetime64("2024-07-01").astype("datetime64[D]").astype(np.int64)

    def stats(sum_, cnt):
        tot_s, tot_n = sum_.sum(), cnt.sum()
        mean_all = tot_s / tot_n
        with np.errstate(all="ignore"):
            share = sum_ / tot_s
            excess = sum_ / cnt - mean_all
        return share * excess

    def by_cell(m):
        s_ = np.array([S["sp"][m & (cell == c)].sum() for c in range(1, 10)])
        n_ = np.array([S["np"][m & (cell == c)].sum() for c in range(1, 10)])
        return s_, n_

    m1, m2 = day < split, day >= split
    s1, n1 = by_cell(m1)
    st1 = stats(s1, n1)
    chosen = int(np.nanargmax(st1)) + 1
    s2, n2 = by_cell(m2 & (cell >= 1))
    st2 = stats(s2, n2)
    rank_obs = int(1 + np.sum(st2 > st2[chosen - 1]))
    # permutation within days (period 2)
    d2 = np.unique(day[m2])
    Sm = np.zeros((len(d2), 9))
    Nm = np.zeros((len(d2), 9))
    di = np.searchsorted(d2, day)
    for i in np.nonzero(m2 & (cell >= 1))[0]:
        Sm[di[i], cell[i] - 1] += S["sp"][i]
        Nm[di[i], cell[i] - 1] += S["np"][i]
    pres = Nm > 0
    rng = np.random.default_rng(20261205)
    cnt = 0
    B = 2000
    rows = np.arange(len(d2))[:, None]
    pos_sorted = np.argsort(np.where(pres, np.arange(9)[None, :], 99), axis=1, kind="stable")
    for _ in range(B):
        keys = np.where(pres, rng.random(pres.shape), np.inf)
        order = np.argsort(keys, axis=1)
        Sp, Np_ = np.zeros_like(Sm), np.zeros_like(Nm)
        Sp[rows, pos_sorted] = Sm[rows, order]
        Np_[rows, pos_sorted] = Nm[rows, order]
        st = stats(Sp.sum(0), Np_.sum(0))
        r = 1 + np.sum(st > st[chosen - 1])
        cnt += r <= rank_obs
    p = (cnt + 1) / (B + 1)
    return {"chosen_cell": f"R{chosen}", "stat_p1": st1.tolist(), "stat_p2": st2.tolist(), "rank_p2": rank_obs,
            "share_p2": (s2 / s2.sum()).tolist(), "mean_qs_p2": (s2 / n2).tolist(),
            "p": float(p) if rank_obs <= 2 else 1.0, "p_perm_rank": float(p), "p_contra": 1.0,
            "note": "within-day permutation of cells makes every cell's rank roughly uniform, so p(rank 1) >= ~1/9: "
                    "this registered test cannot reach 5% (registration flaw, see diary)"}


def run_family(family: str, record_: bool = False) -> dict:
    res: dict = {}
    notes: dict = {}
    if family == "nne_disc":
        res["H-NNE-1"] = grid_vs_refs(_jobs("imp_"), variant="chosen")
        res["H-NNE-2"], res["H-NNE-3"] = h2_h3(res["H-NNE-1"])
        res["H-NNE-4"] = grid_vs_refs(_jobs("vib_"))
        from ai_trader.research.nne import gen1_cont

        res["H-NNE-5"] = gen1_cont.stage_a()
    elif family == "nne_arch_tabm":
        res["H-NNE-12"] = grid_vs_refs(_jobs("tabm_"))
        family = "nne_arch"
    elif family == "nne_mi_15":
        res["H-NNE-15"] = h15()
        family = "nne_mi"
    elif family == "nne_fuse_moe":
        res["H-NNE-7"] = grid_vs_refs(_jobs("moe_"))
        family = "nne_fuse"
    elif family == "nne_fuse_kr":
        res["H-NNE-6"] = grid_vs_refs(_jobs("fuse_"), rowset="kronos", which="01")
        family = "nne_fuse"
    elif family == "nne_fuse_graft":
        res["H-NNE-9"] = h9()
        family = "nne_fuse"
    elif family == "nne_jepa":
        res["H-NNE-10"] = grid_vs_refs(_jobs("jepa_"), iut_horizons=True)
        res["H-NNE-11"] = h11(res["H-NNE-10"]["chosen"])
    elif family == "nne_arch_seq":
        res["H-NNE-13"] = grid_vs_refs(_jobs("seq_"))
        family = "nne_arch"
    elif family.startswith("best:"):  # H-14 / H-16 on the best gen-1 model (family keys filled by the caller)
        best = family.split(":", 1)[1]
        res["H-NNE-14"] = h14(best)
        res["H-NNE-16"] = h16(best)
        family = "nne_arch_mi"
    elif family == "nne_alt":
        res["H-NNE-17"] = grid_vs_refs(["alt_nnxq_block"], rowset="alt")
    else:
        raise ValueError(family)
    V_ = verdicts(family, res)
    out = {"family": family, "results": {h: _slim(r) for h, r in res.items()}, "verdicts": V_}
    (G.out_dir() / f"stageA_{family}_{'_'.join(sorted(res))}.json").write_text(json.dumps(out, indent=1, default=G._js),
                                                                                 encoding="utf-8")
    if record_:
        record(family, res, V_, notes)
    print(json.dumps(V_, indent=1, default=G._js))
    return out


def final(best: str, record_: bool = False) -> dict:
    """Families completed last (nne_fuse, nne_jepa, nne_arch, nne_mi): every member evaluated now; Holm per family;
    H-15 (recorded earlier) enters nne_mi's Holm with its recorded p; nne_disc / nne_alt were recorded earlier."""
    res = {"H-NNE-6": grid_vs_refs(_jobs("fuse_"), rowset="kronos", which="01"),
           "H-NNE-7": grid_vs_refs(_jobs("moe_")),
           "H-NNE-9": h9(),
           "H-NNE-12": grid_vs_refs(_jobs("tabm_")),
           "H-NNE-13": grid_vs_refs(_jobs("seq_"))}
    if G.folds_done("distill") == G.K:
        res["H-NNE-8"] = grid_vs_refs(["distill"])
    res["H-NNE-10"] = grid_vs_refs([j for j in _jobs("jepa_") if G.folds_done(j) == G.K], iut_horizons=True)
    res["H-NNE-11"] = h11(res["H-NNE-10"]["chosen"])
    res["H-NNE-14"] = h14(best)
    res["H-NNE-16"] = h16(best)
    h15r = [r for r in __import__("ai_trader.research.hypotheses", fromlist=["results"]).results("H-NNE-15")
            if r["segment"] == "llm_in_sample"][0]
    res["H-NNE-15"] = {"p": h15r["metrics"]["p"], "p_contra": 1.0, "recorded_earlier": True}
    Vall = {}
    for fam in ("nne_fuse", "nne_jepa", "nne_arch", "nne_mi"):
        Vall.update(verdicts(fam, {h: res[h] for h in FAMILIES[fam] if h in res}))
    out = {"best": best, "results": {h: _slim(r) for h, r in res.items()}, "verdicts": Vall}
    (G.out_dir() / "stageA_final.json").write_text(json.dumps(out, indent=1, default=G._js), encoding="utf-8")
    if record_:
        todo = {h: v for h, v in Vall.items() if h != "H-NNE-15"}
        for fam in ("nne_fuse", "nne_jepa", "nne_arch", "nne_mi"):
            sub = {h: v for h, v in todo.items() if h in FAMILIES[fam]}
            if sub:
                record(fam, res, sub, {})
    print(json.dumps(Vall, indent=1, default=G._js))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "final":
        final(sys.argv[2], "--record" in sys.argv)
    else:
        run_family(sys.argv[1], "--record" in sys.argv)
