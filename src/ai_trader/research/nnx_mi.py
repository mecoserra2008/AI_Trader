"""NNX interpretability (H-NNX-16..20). Research only.

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.nnx_mi run [--record]

Subject M25: the NNX-Q refit whose training ends 2025-06-29 (quarter 2025-07-01), seed 0; seeds 1 / 2 for replication.
Search period S = 2025-07-01 .. 2026-06-30 (4 quarterly folds, labels complete before the cutoff); held-out H =
clean_holdout (t >= 2026-07-01, labels by 2026-12-05). Nothing about H is used for any choice.
Ablation: post-ReLU unit activations set to 0 (zero) or to their mean over M25's training rows (mean). Objective = mean
over the 4 S folds of the fold-mean QS (averaged over the 3 horizons).
Probes: L2 logistic (balanced accuracy) on the last hidden layer, C by 4-fold blocked CV on S, fitted on S (subsample),
scored on H. Null 1: 200 circular day-shifts of the S labels (refit each); null 2: 5 randomly initialised networks of the
same architecture. Amnesic: INLP (Ravfogel et al. 2020) on S until the H probe is at the null-1 95th percentile (max 10
iterations), the removed subspace projected out of the centred activations, head re-applied; null = 200 random
orthonormal subspaces of equal rank.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime

import numpy as np

from ai_trader.ml import nnx as nx
from ai_trader.research import nnx_data as D
from ai_trader.research import nnx_study as ns

S_START = datetime(2025, 7, 1, tzinfo=UTC)
FOLDS = [datetime(2025, 7, 1, tzinfo=UTC), datetime(2025, 10, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC),
         datetime(2026, 4, 1, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC)]
N_RANDOM_SUBSETS = 500
N_SHIFT = 200
N_RAND_DIR = 200
MAX_GREEDY = 32
TOL = 1e-3
PROBE_N = 60_000


def load_m25(seed: int = 0) -> tuple:
    import torch

    ck = torch.load(ns.mdir() / "nnxq_2025-07-01.pt", weights_only=False)
    fit = nx.Fit("qnet", ck["states"][seed], {"n_in": ck["n_in"], "hidden": tuple(ck["cfg"]["hidden"])}, 0.0, 0)
    st = ns.Std.__new__(ns.Std)
    st.mu, st.sd = ck["mu"], ck["sd"]
    return fit, st, ck


def rows(P: dict, lo_us: int, hi_us: int, sub: float | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    ti, ni = ns.all_rows(P)
    ts = P["ts"][ti]
    m = (ts >= lo_us) & (ts < hi_us)
    if sub is not None:
        m &= np.random.default_rng(seed).random(len(ti)) < sub
    return ti[m], ni[m]


def acts_and_q(fit, Xs: np.ndarray, ablate: dict | None = None):
    torch = nx._torch()
    m = nx.model_of(fit)
    with torch.no_grad():
        x = torch.as_tensor(Xs)
        a = m.hidden_acts(x, ablate)
        q = m.head_from(a[-1]).numpy().astype(float)
    return [t.numpy() for t in a], q


def head_q(fit, H: np.ndarray) -> np.ndarray:
    torch = nx._torch()
    m = nx.model_of(fit)
    with torch.no_grad():
        return m.head_from(torch.as_tensor(H.astype(np.float32))).numpy().astype(float)


def qs_rows(Y: np.ndarray, q: np.ndarray, hmask: np.ndarray) -> np.ndarray:
    """Per-row QS averaged over the horizons whose label is valid (hmask (n, 3))."""
    out = np.zeros(len(Y))
    cnt = np.zeros(len(Y))
    for k in range(3):
        ok = hmask[:, k]
        out[ok] += nx.qs(Y[ok, k], q[ok, k])
        cnt[ok] += 1
    with np.errstate(all="ignore"):
        return out / cnt


class Base:
    """Seed-independent arrays (M25's three seeds share the standardiser and the training window)."""

    def __init__(self, P: dict) -> None:
        _, st, ck = load_m25(0)
        self.st, self.ck = st, ck
        t_lo, t_cut = ns.us(S_START), ns.CUT
        self.S = rows(P, t_lo, t_cut)
        self.H = rows(P, t_cut, ns.LABEL_END)
        tr = rows(P, 0, ck["train_end_us"] + 1, sub=0.1, seed=1)
        self.XS = st(ns.design(P, *self.S))
        self.XH = st(ns.design(P, *self.H))
        self.Xtr = st(ns.design(P, *tr))
        self.YS, self.YH = P["Z"][self.S].astype(float), P["Z"][self.H].astype(float)
        self.tsS, self.tsH = P["ts"][self.S[0]], P["ts"][self.H[0]]
        self.mS = np.stack([np.isfinite(self.YS[:, k]) & ns.seg_mask(self.tsS, h, "llm_in_sample") for k, h in enumerate(D.H)], 1)
        self.mH = np.stack([np.isfinite(self.YH[:, k]) & ns.seg_mask(self.tsH, h, "clean_holdout") for k, h in enumerate(D.H)], 1)
        self.fold = np.searchsorted([ns.us(f) for f in FOLDS[1:-1]], self.tsS, side="right")


class Ctx:
    def __init__(self, B: Base, seed: int = 0) -> None:
        self.fit, _, _ = load_m25(seed)
        for k in ("S", "H", "XS", "XH", "YS", "YH", "tsS", "tsH", "mS", "mH", "fold"):
            setattr(self, k, getattr(B, k))
        atr, _ = acts_and_q(self.fit, B.Xtr)
        self.means = [a.mean(0) for a in atr]
        del atr
        self.aS, self.qS = acts_and_q(self.fit, self.XS)
        self.aH, self.qH = acts_and_q(self.fit, self.XH)
        self.sizes = [a.shape[1] for a in self.aS]
        self.units = [(L, j) for L, n in enumerate(self.sizes) for j in range(n)]

    def ablate_dict(self, subset, mode: str = "mean") -> dict:
        d: dict = {}
        for L, j in subset:
            d.setdefault(L, []).append(j)
        return {L: (np.array(js), (np.zeros(len(js)) if mode == "zero" else self.means[L][js]).astype(np.float32)) for L, js in d.items()}

    def q_ablated(self, X, subset, mode="mean"):
        if not subset:
            return None
        torch = nx._torch()
        return nx.predict(self.fit, X, ablate={L: (torch.as_tensor(i), torch.as_tensor(v)) for L, (i, v) in self.ablate_dict(subset, mode).items()})

    def s_objective(self, q) -> float:
        r = qs_rows(self.YS, q, self.mS)
        return float(np.mean([np.nanmean(r[self.fold == f]) for f in range(4)]))

    def h_rows(self, q) -> np.ndarray:
        return qs_rows(self.YH, q, self.mH)


# ------------------------------------------------------------------ H-NNX-16


def greedy(c: Ctx, mode: str = "mean") -> dict:
    cur: list = []
    base = c.s_objective(c.qS)
    best_val = base
    path = [{"k": 0, "s_obj": base}]
    while len(cur) < MAX_GREEDY:
        cand = None
        for u in c.units:
            if u in cur:
                continue
            v = c.s_objective(c.q_ablated(c.XS, [*cur, u], mode))
            if cand is None or v < cand[1]:
                cand = (u, v)
        if cand is None or (best_val - cand[1]) / best_val < TOL:
            break
        cur.append(cand[0])
        best_val = cand[1]
        path.append({"k": len(cur), "unit": list(cand[0]), "s_obj": cand[1]})
    return {"subset": [list(u) for u in cur], "s_base": base, "s_best": best_val, "path": path}


def h16(c: Ctx, mode: str = "mean") -> dict:
    g = greedy(c, mode)
    sub = [tuple(u) for u in g["subset"]]
    rH0 = c.h_rows(c.qH)
    out = {"greedy": g, "k": len(sub)}
    if not sub:
        out.update({"h_diff": None, "percentile": None, "p": 1.0})
        return out
    rH = c.h_rows(c.q_ablated(c.XH, sub, mode))
    d = ns.paired(rH - rH0, c.tsH)
    rng = np.random.default_rng(20261204)
    null = []
    for _ in range(N_RANDOM_SUBSETS):
        idx = rng.choice(len(c.units), len(sub), replace=False)
        null.append(float(np.nanmean(c.h_rows(c.q_ablated(c.XH, [c.units[i] for i in idx], mode)))))
    hq = float(np.nanmean(rH))
    out.update({"h_qs_intact": float(np.nanmean(rH0)), "h_qs_ablated": hq, "h_diff": d,
                "percentile": float(np.mean(np.array(null) <= hq)), "null_q05": float(np.quantile(null, 0.05)),
                "null_mean": float(np.mean(null)), "null": null[:100]})
    # curve on H along the greedy path (plot data; descriptive)
    curve = []
    for i in range(1, len(sub) + 1):
        curve.append({"k": i, "s_obj": g["path"][i]["s_obj"], "h_qs": float(np.nanmean(c.h_rows(c.q_ablated(c.XH, sub[:i], mode))))})
    out["curve"] = curve
    return out


# ------------------------------------------------------------------ probes (H-NNX-17/18)


def labels(P: dict, ti: np.ndarray, ni: np.ndarray) -> dict:
    import polars as pl

    from ai_trader.research.calendar import add_calendar

    names = P["features"].tolist()
    X = P["X"]
    vol = X[ti, ni, names.index("v0_vol")]
    dr = X[ti, ni, names.index("v0_dir")]
    ts = P["ts"][ti]
    cal = add_calendar(pl.DataFrame({"event_ts": pl.Series(ts).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")}))
    wk = cal["tradfi_weekend"].cast(pl.Float64).to_numpy()
    return {"vol_state": vol, "weekend": wk, "v0_dir": dr + 1, "cell": P["cell"][ti, ni].astype(float)}


def _logit(C: float):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=300, class_weight="balanced")


def bal_acc(y, p) -> float:
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(y, p))


def probe_fit(A: np.ndarray, y: np.ndarray, days: np.ndarray, Cs=(0.01, 0.1, 1.0, 10.0)):
    """C by 4-fold blocked CV on S, then refit on all S rows given."""
    mu, sd = A.mean(0), A.std(0) + 1e-6
    Z = (A - mu) / sd
    ud = np.unique(days)
    blocks = np.array_split(ud, 4)
    best = None
    for C in Cs:
        sc = []
        for b in blocks:
            te = np.isin(days, b)
            if len(np.unique(y[~te])) < 2 or te.sum() == 0:
                continue
            m = _logit(C).fit(Z[~te], y[~te])
            sc.append(bal_acc(y[te], m.predict(Z[te])))
        v = float(np.mean(sc)) if sc else -1
        if best is None or v > best[1]:
            best = (C, v)
    m = _logit(best[0]).fit(Z, y)
    return m, mu, sd, best[0]


def probe_score(model, mu, sd, A, y) -> float:
    return bal_acc(y, model.predict((A - mu) / sd))


def shift_null(A_S, y_S, days_S, A_H, y_H, C: float, n: int = N_SHIFT, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    o = np.argsort(days_S, kind="stable")
    A_S, y_S, days_S = A_S[o], y_S[o], days_S[o]
    ud, first = np.unique(days_S, return_index=True)
    mu, sd = A_S.mean(0), A_S.std(0) + 1e-6
    out = []
    for _ in range(n):
        k = int(rng.integers(len(ud) // 10, len(ud) - len(ud) // 10))
        ys = np.roll(y_S, -first[k])
        m = _logit(C).fit((A_S - mu) / sd, ys)
        out.append(bal_acc(y_H, m.predict((A_H - mu) / sd)))
    return np.array(out)


def random_net_score(c: Ctx, idxS, idxH, y_S, y_H, days_S, n: int = 5) -> list:
    torch = nx._torch()
    QNet, *_ = nx.classes()
    out = []
    for r in range(n):
        torch.manual_seed(100 + r)
        m = QNet(c.fit.meta["n_in"], c.fit.meta["hidden"]).eval()
        with torch.no_grad():
            aS = m.hidden_acts(torch.as_tensor(c.XS[idxS]))[-1].numpy()
            aH = m.hidden_acts(torch.as_tensor(c.XH[idxH]))[-1].numpy()
        pm, mu, sd, _ = probe_fit(aS, y_S, days_S)
        out.append(probe_score(pm, mu, sd, aH, y_H))
    return out


def inlp(A_S, y_S, A_H, y_H, thr: float, C: float, max_iter: int = 10) -> tuple[np.ndarray, list]:
    """Rows of an orthonormal basis W (r, d) of the removed subspace; history of H scores."""
    d = A_S.shape[1]
    W = np.zeros((0, d))
    hist = []
    mu = A_S.mean(0)
    for _ in range(max_iter):
        Pp = np.eye(d) - W.T @ W
        aS, aH = (A_S - mu) @ Pp, (A_H - mu) @ Pp
        m = _logit(C).fit(aS, y_S)
        sc = bal_acc(y_H, m.predict(aH))
        hist.append(sc)
        if sc <= thr:
            break
        coef = m.coef_
        Q, _ = np.linalg.qr(np.vstack([W, coef]).T)
        W = Q.T[: min(d, W.shape[0] + coef.shape[0])]
    return W, hist


def remove(A: np.ndarray, W: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return A - (A - mu) @ W.T @ W


def state_probe(c: Ctx, name: str, labS: dict, labH: dict, idxS, idxH, rng) -> dict:
    yS, yH = labS[name][idxS], labH[name][idxH]
    okS, okH = np.isfinite(yS), np.isfinite(yH)
    iS, iH = idxS[okS], idxH[okH]
    yS, yH = yS[okS].astype(int), yH[okH].astype(int)
    daysS = c.tsS[iS] // ns.DAY
    AS, AH = c.aS[-1][iS], c.aH[-1][iH]
    pm, mu, sd, C = probe_fit(AS, yS, daysS)
    sc_H = probe_score(pm, mu, sd, AH, yH)
    sc_S = probe_score(pm, mu, sd, AS, yS)
    null = shift_null(AS, yS, daysS, AH, yH, C)
    rnd = random_net_score(c, iS, iH, yS, yH, daysS)
    thr = float(np.quantile(null, 0.95))
    A_S_all, A_H_all = c.aS[-1], c.aH[-1]
    W, hist = inlp((AS - mu) / sd, yS, (AH - mu) / sd, yH, thr, C)
    # amnesic effect on the full H set: work in standardised activation space, map back
    muA = A_S_all.mean(0)

    zc = ((AS - mu) / sd).mean(0)

    def removed_q(A_full, W_):
        out = []
        for i in range(0, len(A_full), 40_000):  # chunks (memory cap)
            Zs = (A_full[i:i + 40_000].astype(np.float64) - mu) / sd
            Zr = remove(Zs, W_, zc)
            out.append(head_q(c.fit, np.maximum(Zr * sd + mu, 0.0)).astype(np.float32))
        return np.concatenate(out).astype(np.float64)

    rH0 = c.h_rows(c.qH)
    if W.shape[0] == 0:
        return {"bal_acc_H": sc_H, "bal_acc_S": sc_S, "null95": thr, "random_net": rnd, "rank": 0, "note": "not decodable"}
    qR = removed_q(A_H_all, W)
    dq = float(np.nanmean(c.h_rows(qR) - rH0))
    q50_shift = float(np.mean(np.abs(qR[:, :, 3] - c.qH[:, :, 3])))
    rnull_q, rnull_m = [], []
    d = W.shape[1]
    for _ in range(N_RAND_DIR):
        G = rng.standard_normal((d, W.shape[0]))
        Q, _ = np.linalg.qr(G)
        qr = removed_q(A_H_all, Q.T)
        rnull_q.append(float(np.nanmean(c.h_rows(qr) - rH0)))
        rnull_m.append(float(np.mean(np.abs(qr[:, :, 3] - c.qH[:, :, 3]))))
    # S-side estimate (same subspace)
    qRS = removed_q(A_S_all, W)
    dqS = float(np.nanmean(qs_rows(c.YS, qRS, c.mS) - qs_rows(c.YS, c.qS, c.mS)))
    _ = muA
    return {"bal_acc_H": sc_H, "bal_acc_S": sc_S, "C": C, "null_mean": float(null.mean()), "null95": thr,
            "p_null": float((np.sum(null >= sc_H) + 1) / (len(null) + 1)), "random_net": rnd, "selectivity": sc_H - float(np.mean(rnd)),
            "inlp_rank": int(W.shape[0]), "inlp_hist": hist, "amnesic_dQS_H": dq, "amnesic_dQS_S": dqS, "rand_dQS_q95": float(np.quantile(rnull_q, 0.95)),
            "p_amnesic": float((np.sum(np.array(rnull_q) >= dq) + 1) / (len(rnull_q) + 1)),
            "p_amnesic_lower": float((np.sum(np.array(rnull_q) <= dq) + 1) / (len(rnull_q) + 1)),
            "q50_shift_H": q50_shift, "rand_q50_q95": float(np.quantile(rnull_m, 0.95)),
            "p_q50": float((np.sum(np.array(rnull_m) >= q50_shift) + 1) / (len(rnull_m) + 1)), "n_S": int(len(iS)), "n_H": int(len(iH))}


# ------------------------------------------------------------------ H-NNX-19


def h19(c: Ctx, labS: dict, labH: dict) -> dict:
    rS0, rH0 = qs_rows(c.YS, c.qS, c.mS), c.h_rows(c.qH)
    regimes = {"v0_high_vol": (labS["vol_state"] == 2, labH["vol_state"] == 2), "R9": (labS["cell"] == 9, labH["cell"] == 9),
               "weekend": (labS["weekend"] == 1, labH["weekend"] == 1)}
    cand = []
    for u in c.units:  # one unit at a time (memory)
        d_u = (qs_rows(c.YS, c.q_ablated(c.XS, [u]), c.mS) - rS0).astype(np.float32)
        for g, (inS, _) in regimes.items():
            r = in_out(d_u, inS, c.tsS)
            if np.isfinite(r.get("t", np.nan)):
                cand.append((r["t"], u, g, r["mean"]))
        del d_u
    cand.sort(key=lambda x: -x[0])
    top = cand[:5]
    tests = []
    for t_s, u, g, m_s in top:
        dH = c.h_rows(c.q_ablated(c.XH, [u])) - rH0
        r = in_out(dH, regimes[g][1], c.tsH)
        tests.append({"unit": list(u), "regime": g, "S_mean": m_s, "S_t": t_s, "H": r})
    hp = nx.holm({i: t["H"].get("p_gt", np.nan) for i, t in enumerate(tests)})
    for i, t in enumerate(tests):
        t["holm_p"] = hp[i]
    # plot data: per unit and regime, S interaction
    table = [{"layer": u[0], "unit": u[1], "regime": g, "S_t": t_, "S_mean": m_} for t_, u, g, m_ in cand]
    return {"tests": tests, "min_holm": float(np.nanmin([t["holm_p"] for t in tests])) if tests else 1.0,
            "all_le0": bool(all(t["H"].get("mean", 0) <= 0 for t in tests)), "table": table}


def in_out(d: np.ndarray, inm: np.ndarray, ts: np.ndarray) -> dict:
    days = ts // ns.DAY
    ok = np.isfinite(d)
    di, mi = nx.per_day(np.where(inm & ok, d, np.nan), days)
    do, mo = nx.per_day(np.where(~inm & ok, d, np.nan), days)
    common, ia, ib = np.intersect1d(di, do, return_indices=True)
    if len(common) < 10:
        return {"n_days": int(len(common))}
    r = nx.nw(mi[ia] - mo[ib], 5)
    r["n_days"] = int(len(common))
    return r


# ------------------------------------------------------------------ driver


def run(record: bool = False) -> dict:
    t0 = time.time()
    P = D.load_panel()
    base = Base(P)
    labS, labH = labels(P, *base.S), labels(P, *base.H)
    for k in ("X", "B", "M"):
        P.pop(k)  # memory: everything below works on the Base arrays
    import gc

    gc.collect()
    res: dict = {"seeds": {}}
    c0 = None
    ckdir = D.cache() / "mi"
    ckdir.mkdir(parents=True, exist_ok=True)
    for seed in (1, 2, 0):  # seed 0 last: its context is kept for the probes (memory)
        ck = ckdir / f"h16_seed{seed}.json"
        c = Ctx(base, seed) if (seed == 0 or not ck.is_file()) else None
        if ck.is_file():  # checkpoint per seed (resumable after a standby or a crash)
            r16 = json.loads(ck.read_text(encoding="utf-8"))
        else:
            r16 = ns._clean(h16(c, "mean"))
            ck.write_text(json.dumps(r16), encoding="utf-8")
        res["seeds"][seed] = {"h16_mean": r16}
        if seed == 0:
            sub = [tuple(u) for u in r16["greedy"]["subset"]]
            if sub:  # zero ablation of the same (mean-searched) subset, reported next to it (no second search)
                rH0 = c.h_rows(c.qH)
                rz = c.h_rows(c.q_ablated(c.XH, sub, "zero"))
                res["seeds"][seed]["h16_zero"] = {"h_qs_intact": float(np.nanmean(rH0)), "h_qs_ablated": float(np.nanmean(rz)),
                                                  "h_diff": ns.paired(rz - rH0, c.tsH)}
            c0 = c
        else:
            c = None
        import gc

        gc.collect()
        print(json.dumps({"seed": seed, "k": r16["k"], "pct": r16.get("percentile"), "sec": round(time.time() - t0)}), flush=True)
    c = c0
    rng = np.random.default_rng(20261204)
    idxS = np.sort(rng.choice(len(c.tsS), min(PROBE_N, len(c.tsS)), replace=False))
    idxH = np.arange(len(c.tsH))
    probes = {}
    for name in ("vol_state", "weekend", "v0_dir"):
        ck = ckdir / f"probe_{name}.json"
        if ck.is_file():
            probes[name] = json.loads(ck.read_text(encoding="utf-8"))
        else:
            probes[name] = ns._clean(state_probe(c, name, labS, labH, idxS, idxH, np.random.default_rng({"vol_state": 1, "weekend": 2, "v0_dir": 3}[name])))
            ck.write_text(json.dumps(probes[name]), encoding="utf-8")
        gc.collect()
    res["probes"] = probes
    print(json.dumps({"probes": {k: {kk: v[kk] for kk in ("bal_acc_H", "null95") if kk in v} for k, v in probes.items()}, "sec": round(time.time() - t0)}), flush=True)
    ck19 = ckdir / "h19.json"
    if ck19.is_file():
        res["h19"] = json.loads(ck19.read_text(encoding="utf-8"))
    else:
        res["h19"] = ns._clean(h19(c, labS, labH))
        ck19.write_text(json.dumps(res["h19"]), encoding="utf-8")
    # p-values and verdicts
    s0 = res["seeds"][0]["h16_mean"]
    res["seeds"] = {k: res["seeds"][k] for k in sorted(res["seeds"])}
    rep = any((res["seeds"][s]["h16_mean"].get("h_diff") or {}).get("p_lt", 1) < 0.05 and (res["seeds"][s]["h16_mean"].get("percentile") or 1) < 0.05
              for s in (1, 2))
    p16 = max((s0.get("h_diff") or {}).get("p_lt", 1.0), (s0.get("percentile") if s0.get("percentile") is not None else 1.0))
    c16 = (s0.get("h_diff") or {}).get("p_gt", 1.0)
    pv = {}
    pv["H-NNX-16"] = {"hp": p16 if rep else max(p16, 0.5), "cp": c16, "replicated": rep}
    pr = probes
    sel_ok = all(pr[s].get("selectivity", -1) >= 0.05 for s in ("vol_state", "weekend"))
    p17 = max(max(pr[s].get("p_null", 1.0), pr[s].get("p_amnesic", 1.0)) for s in ("vol_state", "weekend"))
    not_dec = any(pr[s].get("bal_acc_H", 0) <= pr[s].get("null95", 1) for s in ("vol_state", "weekend"))
    pv["H-NNX-17"] = {"hp": p17 if sel_ok else max(p17, 0.5), "cp": 0.0 if not_dec else 1.0, "selectivity_ok": sel_ok}
    p18 = max(pr["v0_dir"].get("p_q50", 1.0), pr["v0_dir"].get("p_amnesic", 1.0))
    pv["H-NNX-18"] = {"hp": p18, "cp": 1.0, "S_side": pr["v0_dir"].get("amnesic_dQS_S", 0) > 0}
    pv["H-NNX-19"] = {"hp": res["h19"]["min_holm"], "cp": 0.0 if res["h19"]["all_le0"] else 1.0}
    res["pvals"] = pv
    (ns.outdir() / "mi_results.json").write_text(json.dumps(ns._clean(res), indent=1), encoding="utf-8")
    write_plots(res)
    print(json.dumps(ns._clean(pv), indent=1), flush=True)
    return res


def write_plots(res: dict) -> None:
    import polars as pl

    rows = []
    for seed, v in res["seeds"].items():
        for mode in ("h16_mean", "h16_zero"):
            if mode in v:
                for r in v[mode].get("curve", []):
                    rows.append({"seed": int(seed), "mode": mode[4:], **r, "null_q05_H": v[mode].get("null_q05"), "h_qs_intact": v[mode].get("h_qs_intact")})
    if rows:
        pl.DataFrame(rows).write_parquet(ns.outdir() / "mi_ablation_curve.parquet")
    pr = [{"state": k, "bal_acc_H": v.get("bal_acc_H"), "bal_acc_S": v.get("bal_acc_S"), "null_mean": v.get("null_mean"), "null95": v.get("null95"),
           "random_net_mean": float(np.mean(v["random_net"])) if v.get("random_net") else None, "selectivity": v.get("selectivity"),
           "amnesic_dQS_H": v.get("amnesic_dQS_H"), "rand_dQS_q95": v.get("rand_dQS_q95")} for k, v in res["probes"].items()]
    pl.DataFrame(pr).write_parquet(ns.outdir() / "mi_probe_selectivity.parquet")
    pl.DataFrame(res["h19"]["table"]).write_parquet(ns.outdir() / "mi_unit_regime_S.parquet")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run("--record" in sys.argv)
