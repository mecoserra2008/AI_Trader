"""H-NNX-20: probes of Kronos-mini's residual stream and an amnesic test on its sampled 1h spread. Research only.

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.nnx_h20 random    random-init embeddings (subset)
    ... amnesic                                                                             runs the causal test chunks
    ... evaluate                                                                            writes out/h20_results.json

Origins: the H-NNX-14 embedding grid (every 4 h, 8 symbols). S = 2025-09-10 .. 2026-06-30, H = clean_holdout.
Probes on the last-token residual stream after each of the 4 blocks; the layer is chosen on S (4-fold blocked CV balanced
accuracy for the vol state). vol state = v0_vol of the panel row (3 classes); hour of week = sin / cos of the origin's
hour of week (ridge R^2, mean of the two). Null = 200 circular day-shifts of the S labels. Random-init baseline = 3
randomly initialised Kronos-mini transformers with the pre-trained tokenizer, on 2,000 S + 2,000 H origins.
Amnesic (deviation, CPU): up to 100 H origins (not 300; the first n that fit 2 CPU-hours by a one-origin timing) and 20 random removals (not 100); INLP directions of the vol-state probe
on the chosen layer's (S-centred) residual; removal x <- x - x W^T W on that block's output at all positions; 32 sampled
1h closes per run with fixed seeds; effect = mean |log IQR_removed - log IQR_intact| of the 1h log returns.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ai_trader.research import nnx_data as D
from ai_trader.research import nnx_mi as mi
from ai_trader.research import nnx_pt as pt
from ai_trader.research import nnx_study as ns

N_RAND_SUB = 2000
N_AMN = 100
N_AMN_RAND = 20


def _gov(kind: str, inp: Path, out: Path, timeout: int) -> bool:
    root = Path(__file__).resolve().parents[3]
    cmd = [sys.executable, str(root / "scripts" / "ops" / "governor.py"), "run", "--mb", "1000", "--slots", "light", "--threads", "2",
           "--name", "nnx", "--", str(pt.VENV_PY), str(root / "scripts" / "nnx_kronos_runner.py"), kind, str(inp), str(out)]
    for _ in (1, 2):
        try:
            r = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
            if r.returncode == 0 and out.is_file():
                return True
            print((r.stderr or "")[-500:], flush=True)
        except subprocess.TimeoutExpired:
            print("timeout, restart", flush=True)
    return False


def data() -> dict:
    P = D.load_panel()
    E = pt._load_chunks("embed")
    ti, ni = pt.panel_lookup(P, E["sym"], E["origin"])
    ok = ti >= 0
    ok[ok] &= P["present"][ti[ok], ni[ok]]
    names = P["features"].tolist()
    vol = np.full(len(ti), np.nan)
    vol[ok] = P["X"][ti[ok], ni[ok], names.index("v0_vol")]
    o = E["origin"]
    how = ((o // ns.DAY + 3) % 7) * 24 + (o // ns.HOUR) % 24
    seg = np.where(ns.seg_mask(o, 1, "llm_in_sample"), 0, np.where(ns.seg_mask(o, 1, "clean_holdout"), 1, -1))
    return {"P": P, "E": E, "ok": ok & np.isfinite(vol), "vol": vol, "how": how, "seg": seg, "origin": o}


def random_embeddings() -> None:
    d = data()
    rng = np.random.default_rng(20261204)
    iS = rng.choice(np.nonzero(d["ok"] & (d["seg"] == 0))[0], N_RAND_SUB, replace=False)
    iH = rng.choice(np.nonzero(d["ok"] & (d["seg"] == 1))[0], N_RAND_SUB, replace=False)
    sel = np.sort(np.r_[iS, iH])
    np.save(pt.kdir() / "h20_rand_sel.npy", sel)
    E = d["E"]
    for seed in (0, 1, 2):
        out = pt.kdir() / f"h20_rand{seed}_out.npz"
        if out.is_file():
            continue
        inp = pt.kdir() / f"h20_rand{seed}_in.npz"
        Xs, Ts = [], []
        for i in sel:
            ts, X = pt._bars_cached(pt.SYMS[int(E["sym"][i])])
            k, xw, tw = pt.windows(ts, X, np.array([E["origin"][i]]))
            Xs.append(xw[0])
            Ts.append(tw[0])
        np.savez(inp, X=np.stack(Xs).astype(np.float32), ts=np.stack(Ts), rand_seed=seed)
        print(seed, _gov("embed", inp, out, 7200), flush=True)
        inp.unlink(missing_ok=True)


def _ridge_r2(A_S, y_S, A_H, y_H, lam=1.0) -> float:
    mu, sd = A_S.mean(0), A_S.std(0) + 1e-6
    Zs, Zh = (A_S - mu) / sd, (A_H - mu) / sd
    w = np.linalg.solve(Zs.T @ Zs + lam * len(Zs) * np.eye(Zs.shape[1]), Zs.T @ (y_S - y_S.mean()))
    pred = Zh @ w + y_S.mean()
    return float(1 - np.sum((y_H - pred) ** 2) / np.sum((y_H - y_H.mean()) ** 2))


def _how_r2(A_S, h_S, A_H, h_H) -> float:
    ang_S, ang_H = 2 * np.pi * h_S / 168, 2 * np.pi * h_H / 168
    return float(np.mean([_ridge_r2(A_S, f(ang_S), A_H, f(ang_H)) for f in (np.sin, np.cos)]))


def _shift_r2(A_S, h_S, days_S, A_H, h_H, n=mi.N_SHIFT, seed=11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    o = np.argsort(days_S, kind="stable")
    A_S, h_S, days_S = A_S[o], h_S[o], days_S[o]
    ud, first = np.unique(days_S, return_index=True)
    out = []
    for _ in range(n):
        k = int(rng.integers(len(ud) // 10, len(ud) - len(ud) // 10))
        out.append(_how_r2(A_S, np.roll(h_S, -first[k]), A_H, h_H))
    return np.array(out)


def probes() -> dict:
    d = data()
    A = d["E"]["acts"].astype(np.float64)
    okS = np.nonzero(d["ok"] & (d["seg"] == 0))[0]
    okH = np.nonzero(d["ok"] & (d["seg"] == 1))[0]
    rng = np.random.default_rng(5)
    fitS = np.sort(rng.choice(okS, min(len(okS), 8000), replace=False))
    days = d["origin"] // ns.DAY
    yS, yH = d["vol"][fitS].astype(int), d["vol"][okH].astype(int)
    layer_cv = {}
    for L in range(4):
        _, _, _, _ = None, None, None, None
        m, mu, sd, C = mi.probe_fit(A[fitS, L], yS, days[fitS])
        # CV score: refit with the chosen C on blocks (probe_fit already chose C by blocked CV; recompute its CV value)
        ud = np.unique(days[fitS])
        sc = []
        for b in np.array_split(ud, 4):
            te = np.isin(days[fitS], b)
            mm = mi._logit(C).fit(((A[fitS, L] - mu) / sd)[~te], yS[~te])
            sc.append(mi.bal_acc(yS[te], mm.predict(((A[fitS, L] - mu) / sd)[te])))
        layer_cv[L] = float(np.mean(sc))
    L = max(layer_cv, key=layer_cv.get)
    m, mu, sd, C = mi.probe_fit(A[fitS, L], yS, days[fitS])
    acc_H = mi.probe_score(m, mu, sd, A[okH, L], yH)
    null = mi.shift_null(A[fitS, L], yS, days[fitS], A[okH, L], yH, C, n=mi.N_SHIFT)
    r2_H = _how_r2(A[fitS, L], d["how"][fitS], A[okH, L], d["how"][okH])
    r2_null = _shift_r2(A[fitS, L], d["how"][fitS], days[fitS], A[okH, L], d["how"][okH])
    # random-init baseline on the subset
    sel = np.load(pt.kdir() / "h20_rand_sel.npy")
    pos = {int(i): j for j, i in enumerate(sel)}
    rnd_acc, rnd_r2 = [], []
    sS = np.array([i for i in sel if d["seg"][i] == 0 and d["ok"][i]])
    sH = np.array([i for i in sel if d["seg"][i] == 1 and d["ok"][i]])
    for seed in (0, 1, 2):
        R = np.load(pt.kdir() / f"h20_rand{seed}_out.npz")["acts"].astype(np.float64)
        RS, RH = R[[pos[int(i)] for i in sS], L], R[[pos[int(i)] for i in sH], L]
        mm, mu2, sd2, _ = mi.probe_fit(RS, d["vol"][sS].astype(int), days[sS])
        rnd_acc.append(mi.probe_score(mm, mu2, sd2, RH, d["vol"][sH].astype(int)))
        rnd_r2.append(_how_r2(RS, d["how"][sS], RH, d["how"][sH]))
    # the trained model on the same subset (like-for-like selectivity)
    mm, mu2, sd2, _ = mi.probe_fit(A[sS, L], d["vol"][sS].astype(int), days[sS])
    acc_sub = mi.probe_score(mm, mu2, sd2, A[sH, L], d["vol"][sH].astype(int))
    r2_sub = _how_r2(A[sS, L], d["how"][sS], A[sH, L], d["how"][sH])
    res = {"layer_cv": layer_cv, "layer": L, "C": C, "vol_bal_acc_H": acc_H, "vol_null_mean": float(null.mean()), "vol_null95": float(np.quantile(null, 0.95)),
           "vol_p_null": float((np.sum(null >= acc_H) + 1) / (len(null) + 1)), "how_r2_H": r2_H, "how_null95": float(np.quantile(r2_null, 0.95)),
           "how_p_null": float((np.sum(r2_null >= r2_H) + 1) / (len(r2_null) + 1)),
           "subset": {"vol_acc_trained": acc_sub, "vol_acc_random": rnd_acc, "how_r2_trained": r2_sub, "how_r2_random": rnd_r2},
           "vol_selectivity": acc_sub - float(np.mean(rnd_acc)), "how_selectivity": r2_sub - float(np.mean(rnd_r2)),
           "n_S_fit": int(len(fitS)), "n_H": int(len(okH))}
    # INLP directions for the amnesic test (vol state, chosen layer, S-centred)
    W, hist = mi.inlp((A[fitS, L] - mu) / sd, yS, (A[okH, L] - mu) / sd, yH, res["vol_null95"], C)
    res["inlp_rank"], res["inlp_hist"] = int(W.shape[0]), hist
    # back to raw residual coordinates: removal in standardised space z = (x - mu)/sd -> x' = x - ((x - mu)/sd) W^T W * sd
    np.savez(pt.kdir() / "h20_inlp.npz", W=W, mu=mu, sd=sd, layer=L)
    return res


def amnesic_prepare() -> None:
    """Pick the H origins and write the runner input (needs the panel; run inside the probes step)."""
    d = data()
    Z = np.load(pt.kdir() / "h20_inlp.npz")
    W, sd, L = Z["W"], Z["sd"], int(Z["layer"])
    r, dim = W.shape[0], W.shape[1]
    rng = np.random.default_rng(20261205)
    okH = np.nonzero(d["ok"] & (d["seg"] == 1))[0]
    pick = np.sort(rng.choice(okH, N_AMN, replace=False))
    Dg, Di = np.diag(sd), np.diag(1 / sd)

    def proj(Wr):  # removal in standardised residual coordinates, expressed in raw coordinates (no centring; stated)
        return (Di @ Wr.T @ Wr @ Dg).astype(np.float32)

    mats = [np.zeros((dim, dim), np.float32), proj(W)]
    for _ in range(N_AMN_RAND):
        Q, _ = np.linalg.qr(rng.standard_normal((dim, r)))
        mats.append(proj(Q.T))
    E = d["E"]
    Xs, Ts = [], []
    for i in pick:
        ts, X = pt._bars_cached(pt.SYMS[int(E["sym"][i])])
        _, xw, tw = pt.windows(ts, X, np.array([E["origin"][i]]))
        Xs.append(xw[0])
        Ts.append(tw[0])
    np.savez(pt.kdir() / "h20_amn_in.npz", X=np.stack(Xs).astype(np.float32), ts=np.stack(Ts), yts=(E["origin"][pick][:, None]).astype(np.int64),
             seed=(np.arange(len(pick)) + 77).astype(np.int64), n_samples=32, layer=L, proj=np.stack(mats))
    np.savez(pt.kdir() / "h20_amn_meta.npz", last=E["last_close"][pick], rank=r, layer=L)


def amnesic() -> dict:
    """Causal half (no panel in memory: the runner gets the whole 1,000 MB): 100 H origins x (intact, removal, 20 random
    removals), 32 one-step samples each."""
    import time

    out = pt.kdir() / "h20_amn_out.npz"
    full = dict(np.load(pt.kdir() / "h20_amn_in.npz"))
    n_use = len(full["X"])
    if not out.is_file():
        # timing rule (outcome-free): time one origin (22 runs), then use the first n origins that fit in 2 CPU-hours
        t_in, t_out = pt.kdir() / "h20_amn_t_in.npz", pt.kdir() / "h20_amn_t_out.npz"
        np.savez(t_in, **{k: (v[:1] if k in ("X", "ts", "yts", "seed") else v) for k, v in full.items()})
        t0 = time.time()
        _gov("amnesic", t_in, t_out, 3 * 3600)
        per = time.time() - t0
        n_use = int(max(20, min(len(full["X"]), 2 * 3600 // max(per, 1))))
        print(json.dumps({"sec_per_origin": round(per, 1), "n_use": n_use}), flush=True)
        np.savez(pt.kdir() / "h20_amn_in_n.npz", **{k: (v[:n_use] if k in ("X", "ts", "yts", "seed") else v) for k, v in full.items()})
        print("amnesic", _gov("amnesic", pt.kdir() / "h20_amn_in_n.npz", out, 8 * 3600), flush=True)
    meta = np.load(pt.kdir() / "h20_amn_meta.npz")
    cl = np.load(out)["closes"].astype(np.float64)  # (W, R, S)
    n_use = cl.shape[0]
    with np.errstate(all="ignore"):
        rr = np.log(cl / meta["last"][:n_use, None, None])
    iqr = np.subtract(*np.percentile(rr, [75, 25], axis=2))
    li = np.log(np.maximum(iqr, 1e-9))
    eff = np.abs(li[:, 1] - li[:, 0]).mean()
    rnd = np.abs(li[:, 2:] - li[:, :1]).mean(0)
    return {"n_origins": int(len(li)), "effect": float(eff), "rand_mean": float(rnd.mean()), "rand_q95": float(np.quantile(rnd, 0.95)),
            "p_amnesic": float((np.sum(rnd >= eff) + 1) / (len(rnd) + 1)), "rank": int(meta["rank"]), "layer": int(meta["layer"]),
            "mean_log_iqr_intact": float(li[:, 0].mean()), "mean_log_iqr_removed": float(li[:, 1].mean())}


def evaluate_probes() -> dict:
    res = probes()
    probe_pass = (res["vol_bal_acc_H"] > res["vol_null95"] and res["how_r2_H"] > res["how_null95"]
                  and res["vol_selectivity"] >= 0.05 and res["how_selectivity"] >= 0.05)
    res["probe_pass"] = bool(probe_pass)
    if res["inlp_rank"] > 0 and probe_pass:
        amnesic_prepare()
    (ns.outdir() / "h20_probes.json").write_text(json.dumps(ns._clean(res), indent=1), encoding="utf-8")
    print(json.dumps(ns._clean(res), indent=1)[:2500])
    return res


def evaluate_amnesic() -> dict:
    res = json.loads((ns.outdir() / "h20_probes.json").read_text(encoding="utf-8"))
    if res["inlp_rank"] == 0:
        res["amnesic"] = {"note": "vol state not decodable: no directions to remove"}
    elif not res["probe_pass"]:
        # the verdict needs both halves; with the probe half failed the causal half cannot change it (CPU saved)
        res["amnesic"] = {"note": "not run: probe half failed, so H-NNX-20 cannot support whatever the causal half shows"}
    else:
        res["amnesic"] = amnesic()
    (ns.outdir() / "h20_results.json").write_text(json.dumps(ns._clean(res), indent=1), encoding="utf-8")
    print(json.dumps(ns._clean(res), indent=1)[:2500])
    return res


if __name__ == "__main__":
    {"random": random_embeddings, "probes": evaluate_probes, "amnesic": evaluate_amnesic}[sys.argv[1]]()
