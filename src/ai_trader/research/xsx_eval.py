"""XSX multiverse evaluation: H-XSX-1 (specification-curve inference vs the date-wise permutation null), H-XSX-2 (robust
region: deviation-coded regression of per-spec net Sharpe with permutation p-values), CSCV PBO and DSR over 5,184 trials.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsx_eval run   -> data/research/xsx/eval.json + tables/*.csv

Inputs: data/research/xsx/engine/{actual.bin, actual.json, stats_*.bin} written by atx-xsx (crates/at-xsx).
Null variants in stats: 0 net_matched (primary: permuted gross + funding - the actual spec's cost), 1 net_matched at 1.5x
cost, 2 net_literal (permuted book with its own churn cost; sensitivity), 3 gross.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ai_trader.research import shmm_stats as St
from ai_trader.research import xsx_data as D
from ai_trader.research import xsx_features as F

ENG = F.ENG
TAB = D.OUT / "tables"
DIMS = (("rank", F.RANKS), ("look", tuple(f"{x}d" for x in F.LOOKS)), ("skip", ("0", "1bar")), ("book", F.BOOKS), ("wt", F.WTS),
        ("reb", F.REBS), ("neut", F.NEUTS), ("sign", F.SIGNS))
SEGS = ("llm_in_sample", "clean_holdout")


def nw_lag(T: int) -> int:
    return math.floor(4 * (T / 100) ** (2 / 9))


def load_stats() -> np.ndarray:
    """(perms incl. 0, n_spec, 2, 4) float32 from every stats_<a>_<b>.bin chunk, ordered and de-duplicated."""
    ns = len(F.spec_table())
    chunks = []
    for p in sorted(ENG.glob("stats_*_*.bin"), key=lambda x: int(x.stem.split("_")[1])):
        a = int(p.stem.split("_")[1])
        arr = np.fromfile(p, dtype=np.float32)
        n = arr.size // (ns * 8)
        chunks.append((max(a, 1) if a > 0 else 0, arr[: n * ns * 8].reshape(n, ns, 2, 4)))
    out, have = [], set()
    for a, arr in chunks:
        for i in range(arr.shape[0]):
            p = a + i
            if p not in have:
                have.add(p)
                out.append((p, arr[i]))
    out.sort(key=lambda x: x[0])
    if not out or out[0][0] != 0:
        raise SystemExit("perm 0 missing")
    return np.stack([x[1] for x in out])


def actual() -> tuple[np.ndarray, dict]:
    js = json.loads((ENG / "actual.json").read_text(encoding="utf-8"))
    a = np.fromfile(ENG / "actual.bin", dtype=np.float32).reshape(js["n_spec"], js["D"], 3).astype(np.float64)
    return a, js


def sharpe(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.mean(axis)
    sd = x.std(axis, ddof=1)
    with np.errstate(all="ignore"):
        return np.where(sd > 1e-15, m / sd * math.sqrt(365), 0.0)


def per_spec(a: np.ndarray, seg: np.ndarray) -> dict:
    net = a[..., 0] + a[..., 1] - a[..., 2]
    out = {}
    for s, name in enumerate(SEGS):
        m = seg == s
        x = net[:, m]
        lag = nw_lag(int(m.sum()))
        t = np.array([St.nw_mean(r, lag)["t"] if r.std() > 0 else 0.0 for r in x])
        out[name] = {"sharpe": sharpe(x), "t": np.nan_to_num(t), "gross_sharpe": sharpe(a[:, m, 0]),
                     "sharpe_x1_5": sharpe(a[:, m, 0] + a[:, m, 1] - 1.5 * a[:, m, 2]),
                     "mean_net_bp_day": x.mean(1) * 1e4, "cost_bp_day": a[:, m, 2].mean(1) * 1e4, "fund_bp_day": a[:, m, 1].mean(1) * 1e4,
                     "gross_bp_day": a[:, m, 0].mean(1) * 1e4}
    return out


def pval_ge(actual_v: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= actual_v - 1e-12)) / (1 + len(null)))


# ------------------------------------------------------------------ H-XSX-1


def h1(st: np.ndarray, ps: dict, specs: np.ndarray) -> dict:
    res = {"n_perm": int(st.shape[0] - 1)}
    sign = specs[:, 7]
    for var, vname in ((0, "matched"), (1, "matched_x1_5"), (2, "literal")):
        r = {}
        for sg, sname in enumerate(F.SIGNS):
            m = sign == sg
            cell = {}
            for s, seg in enumerate(SEGS):
                act = ps[seg]["sharpe_x1_5"][m] if var == 1 else ps[seg]["sharpe"][m]
                nul = st[1:, m, s, var]
                med_a, share_a = float(np.median(act)), float((act > 0).mean())
                med_n, share_n = np.median(nul, axis=1), (nul > 0).mean(1)
                cell[seg] = {"median": med_a, "share_pos": share_a, "share_sig": float((ps[seg]["t"][m] > 1.96).mean()),
                             "null_median_p5_p50_p95": np.percentile(med_n, [5, 50, 95]).tolist(),
                             "null_share_p5_p50_p95": np.percentile(share_n, [5, 50, 95]).tolist(),
                             "p_median": pval_ge(med_a, med_n), "p_share": pval_ge(share_a, share_n),
                             "below_p5": bool(med_a < np.percentile(med_n, 5) and share_a < np.percentile(share_n, 5))}
            r[sname] = cell
        ps_sign = [max(r[s]["llm_in_sample"]["p_median"], r[s]["llm_in_sample"]["p_share"]) for s in F.SIGNS]
        adj = St.holm(ps_sign)
        for s, a in zip(F.SIGNS, adj, strict=True):
            r[s]["p_sign_holm"] = a
            ho = r[s]["clean_holdout"]
            r[s]["pass_is"] = bool(a < 0.05)
            r[s]["pass_full"] = bool(a < 0.05 and ho["median"] > 0 and ho["p_median"] < 0.05)
        sup = any(r[s]["pass_full"] for s in F.SIGNS)
        contra = all(r[s]["llm_in_sample"]["below_p5"] for s in F.SIGNS)
        r["verdict"] = "supports" if sup else ("contradicts" if contra else "inconclusive")
        res[vname] = r
    res["verdict"] = res["matched"]["verdict"]
    return res


# ------------------------------------------------------------------ H-XSX-2


def design(specs: np.ndarray) -> tuple[np.ndarray, list[tuple[str, str]], list]:
    """Deviation (sum-to-zero) coding of the 8 dimensions + reb x look interactions. Returns X, the level list, and the
    map from columns to level effects."""
    cols = [np.ones(len(specs))]
    levels = []
    main_cols = []
    dev = {}
    for d, (name, labs) in enumerate(DIMS):
        L = len(labs)
        idx = []
        for j in range(L - 1):
            x = (specs[:, d] == j).astype(float) - (specs[:, d] == L - 1).astype(float)
            cols.append(x)
            idx.append(len(cols) - 1)
        dev[d] = [((specs[:, d] == j).astype(float) - (specs[:, d] == L - 1).astype(float)) for j in range(L - 1)]
        main_cols.append(idx)
        levels += [(name, lab) for lab in labs]
    i_reb, i_look = 5, 1
    for xr in dev[i_reb]:
        for xl in dev[i_look]:
            cols.append(xr * xl)
    X = np.column_stack(cols)
    return X, levels, main_cols


def level_effects(beta: np.ndarray, main_cols: list) -> np.ndarray:
    """(…, n_cols) coefficients -> (…, 25) level deviations (last level = minus the sum of the others)."""
    out = []
    for idx in main_cols:
        b = beta[..., idx]
        out.append(b)
        out.append(-b.sum(-1, keepdims=True))
    return np.concatenate(out, axis=-1)


def h2(st: np.ndarray, ps: dict, specs: np.ndarray) -> dict:
    X, levels, main_cols = design(specs)
    P = np.linalg.pinv(X)
    res = {"levels": [f"{a}={b}" for a, b in levels]}
    for s, seg in enumerate(SEGS):
        y = ps[seg]["sharpe"]
        b_act = P @ y
        b_null = st[1:, :, s, 0].astype(np.float64) @ P.T
        e_act = level_effects(b_act, main_cols)
        e_null = level_effects(b_null, main_cols)
        p = [(1 + np.sum(e_null[:, i] >= e_act[i] - 1e-12)) / (1 + e_null.shape[0]) for i in range(len(levels))]
        inter = b_act[1 + sum(len(c) for c in main_cols):]
        r2 = 1 - np.sum((y - X @ b_act) ** 2) / np.sum((y - y.mean()) ** 2)
        res[seg] = {"effect": e_act.tolist(), "p_gt": [float(x) for x in p], "null_p95": np.percentile(e_null, 95, axis=0).tolist(),
                    "intercept": float(b_act[0]), "r2": float(r2), "interactions_reb_x_look": inter.tolist()}
    adj = St.holm(res["llm_in_sample"]["p_gt"])
    res["llm_in_sample"]["p_holm"] = adj
    passed = []
    for i, lv in enumerate(res["levels"]):
        is_ok = adj[i] < 0.05 and res["llm_in_sample"]["effect"][i] > 0
        ho_ok = res["clean_holdout"]["effect"][i] > 0 and res["clean_holdout"]["p_gt"][i] < 0.05
        if is_ok:
            passed.append({"level": lv, "effect_is": res["llm_in_sample"]["effect"][i], "p_holm": adj[i],
                           "effect_ho": res["clean_holdout"]["effect"][i], "p_ho": res["clean_holdout"]["p_gt"][i], "ho_ok": bool(ho_ok)})
    res["is_significant"] = passed
    # "significant IS" (the contradiction clause) = Holm p < 0.05 in the one-sided permutation test, whatever the sign of
    # the deviation; "passes IS" (the success clause) additionally needs a positive deviation (decision logged 2026-12-20).
    res["significant_any_sign"] = [lv for i, lv in enumerate(res["levels"]) if adj[i] < 0.05]
    if any(x["ho_ok"] for x in passed):
        res["verdict"] = "supports"
    elif not res["significant_any_sign"]:
        res["verdict"] = "contradicts"
    else:
        res["verdict"] = "inconclusive"
    res["verdict_strict_positive_only"] = "supports" if any(x["ho_ok"] for x in passed) else ("contradicts" if not passed else "inconclusive")
    return res


# ------------------------------------------------------------------ PBO / DSR


def pbo_blocks(R: np.ndarray, S: int = 16) -> dict:
    """CSCV PBO with block sums (R: T x N daily net returns), Sharpe as the score; all C(S, S/2) splits."""
    import itertools

    from scipy import stats

    T, N = R.shape
    blocks = np.array_split(np.arange(T), S)
    n = np.array([len(b) for b in blocks], dtype=float)
    s1 = np.stack([R[b].sum(0) for b in blocks])
    s2 = np.stack([(R[b] ** 2).sum(0) for b in blocks])

    def sh(idx: list[int]) -> np.ndarray:
        nn, a, q = n[idx].sum(), s1[idx].sum(0), s2[idx].sum(0)
        m = a / nn
        v = (q - nn * m * m) / (nn - 1)
        with np.errstate(all="ignore"):
            return np.where(v > 1e-20, m / np.sqrt(np.maximum(v, 1e-30)), 0.0)

    lam = []
    for comb in itertools.combinations(range(S), S // 2):
        tr = list(comb)
        te = [i for i in range(S) if i not in comb]
        a, b = sh(tr), sh(te)
        best = int(np.argmax(a))
        rk = stats.rankdata(b)[best] / (N + 1)
        lam.append(math.log(rk / (1 - rk)))
    lam = np.array(lam)
    return {"pbo": float((lam <= 0).mean()), "n_comb": len(lam), "lambda_median": float(np.median(lam))}


# ------------------------------------------------------------------ run


def run() -> dict:
    specs = F.spec_table()
    z = np.load(D.OUT / "features.npz")
    seg = z["seg"]
    a, js = actual()
    st = load_stats()
    ps = per_spec(a, seg)
    # perm 0 of the engine stats must equal the Python-side Sharpe of actual.bin
    chk = float(np.nanmax(np.abs(st[0, :, 0, 2] - ps["llm_in_sample"]["sharpe"])))
    res = {"n_spec": len(specs), "n_perm": int(st.shape[0] - 1), "perm0_check_maxabs": chk}
    res["h1"] = h1(st, ps, specs)
    res["h2"] = h2(st, ps, specs)
    net = a[..., 0] + a[..., 1] - a[..., 2]
    R_is = net[:, seg == 0].T
    res["pbo"] = pbo_blocks(R_is)
    best = int(np.argmax(ps["llm_in_sample"]["sharpe"]))
    res["best_is"] = {"spec": specs[best].tolist(), "label": label(specs[best]), "sharpe_is": float(ps["llm_in_sample"]["sharpe"][best]),
                      "sharpe_ho": float(ps["clean_holdout"]["sharpe"][best]),
                      "dsr": St.deflated_sharpe(R_is[:, best], ps["llm_in_sample"]["sharpe"] / math.sqrt(365))}
    xs30 = spec_index(specs, rank=0, look=4, skip=0, book=0, wt=0, reb=1, neut=0, sign=0)
    res["xsmom30"] = {"label": label(specs[xs30]), **{seg_: {k: float(ps[seg_][k][xs30]) for k in ("sharpe", "t", "gross_sharpe", "sharpe_x1_5")} for seg_ in SEGS}}
    # per-level descriptive means
    lv = {}
    for d, (name, labs) in enumerate(DIMS):
        for j, lab in enumerate(labs):
            m = specs[:, d] == j
            lv[f"{name}={lab}"] = {seg_: {"mean": float(ps[seg_]["sharpe"][m].mean()), "median": float(np.median(ps[seg_]["sharpe"][m])),
                                          "share_pos": float((ps[seg_]["sharpe"][m] > 0).mean()),
                                          "gross_mean": float(ps[seg_]["gross_sharpe"][m].mean())} for seg_ in SEGS}
    res["by_level"] = lv
    summ = np.array(js["summary"])
    res["flat_share_by_neut"] = {F.NEUTS[k]: float(summ[specs[:, 6] == k, 2].mean()) for k in range(3)}
    write_tables(specs, ps, st, summ)
    (D.OUT / "eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"n_perm": res["n_perm"], "h1": res["h1"]["verdict"], "h2": res["h2"]["verdict"], "pbo": res["pbo"]["pbo"], "chk": chk}))
    return res


def label(row: np.ndarray) -> str:
    return " ".join(f"{name}={labs[int(row[d])]}" for d, (name, labs) in enumerate(DIMS))


def spec_index(specs: np.ndarray, **kw) -> int:
    m = np.ones(len(specs), bool)
    for d, (name, _) in enumerate(DIMS):
        if name in kw:
            m &= specs[:, d] == kw[name]
    idx = np.flatnonzero(m)
    if len(idx) != 1:
        raise ValueError(f"{len(idx)} specs match {kw}")
    return int(idx[0])


def write_tables(specs: np.ndarray, ps: dict, st: np.ndarray, summ: np.ndarray) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    hdr = [n for n, _ in DIMS] + [f"{k}_{s}" for s in ("is", "ho") for k in ("net_sharpe", "nw_t", "gross_sharpe", "sharpe_x1_5", "gross_bp_day", "cost_bp_day", "fund_bp_day")] \
        + ["mean_positions", "turnover_per_rebalance", "flat_share"]
    with (TAB / "xsx_specs.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(hdr) + "\n")
        for i, row in enumerate(specs):
            vals = [DIMS[d][1][int(row[d])] for d in range(8)]
            for seg in SEGS:
                p = ps[seg]
                vals += [f"{p['sharpe'][i]:.4f}", f"{p['t'][i]:.3f}", f"{p['gross_sharpe'][i]:.4f}", f"{p['sharpe_x1_5'][i]:.4f}",
                         f"{p['gross_bp_day'][i]:.3f}", f"{p['cost_bp_day'][i]:.3f}", f"{p['fund_bp_day'][i]:.3f}"]
            vals += [f"{x:.4f}" for x in summ[i]]
            f.write(",".join(vals) + "\n")
    # specification curve: sorted actual net Sharpe per sign half and segment with the null's rank-wise 5 / 50 / 95 bands
    with (TAB / "xsx_spec_curve.csv").open("w", encoding="utf-8") as f:
        f.write("sign,segment,rank,actual_net_sharpe,null_p5,null_p50,null_p95,literal_null_p50\n")
        for sg, sname in enumerate(F.SIGNS):
            m = specs[:, 7] == sg
            for s, seg in enumerate(SEGS):
                act = np.sort(ps[seg]["sharpe"][m])
                nul = np.sort(st[1:, m, s, 0], axis=1)
                lit = np.sort(st[1:, m, s, 2], axis=1)
                q = np.percentile(nul, [5, 50, 95], axis=0)
                ql = np.median(lit, axis=0)
                for r in range(len(act)):
                    f.write(f"{sname},{seg},{r},{act[r]:.4f},{q[0, r]:.4f},{q[1, r]:.4f},{q[2, r]:.4f},{ql[r]:.4f}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--eng", default="", help="engine output directory (default data/research/xsx/engine)")
    a = ap.parse_args()
    if a.eng:
        global ENG
        ENG = Path(a.eng)
    run()


if __name__ == "__main__":
    main()
