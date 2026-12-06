"""NNE generation 1: stage A (purged 5-fold CV on llm_in_sample), per-fold checkpoints, trial logging, stage-A evaluation.

    PYTHONIOENCODING=utf-8 uv run python scripts/ops/governor.py run --mb 1000 --slots light --threads 2 --name nne -- \
        uv run python -m ai_trader.research.nne.gen1 run <job>          # one job = one config, all folds x 3 seeds
    ... gen1 list                                                       # jobs and their fold status
    ... gen1 stageA <family>                                            # evaluate a finished family (no holdout)

Registration: research/hypotheses_pending/NNE_g1.yaml (header = the rules). Every job is resumable per fold: each finished
fold writes data/research/nne/cache/gen1/<job>/fold<k>.npz holding, per prediction variant, the per-(UTC day, v0 cell)
sums and counts of the pooled per-row QS and of the per-horizon QS on the fold's test rows (all complete rows of the test
block; training uses the deterministic 1/3 subsample). Paired daily statistics are exact from these sums because every model
of a comparison is scored on identical rows. When all folds exist the trial is logged once to research/programs/nne/
trials.jsonl (kind 'trial'; references kind 'reference').
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from ai_trader.ml import nnx as nx
from ai_trader.research.nne import data as ND
from ai_trader.research.nne import models as M
from ai_trader.research.nne import train as T
from ai_trader.research.nne import validity as V
from ai_trader.research.nne.registry import Registry

GEN = 1
SEEDS = (0, 1, 2)
K = 5
TRAIN = {"lr": 1e-3, "weight_decay": 1e-2, "batch": 512, "max_epochs": 50, "patience": 5}
SUB_SEED = 20261112


def ck_dir(job: str) -> Path:
    p = ND.root() / "cache" / "gen1" / job
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_dir() -> Path:
    p = ND.root() / "out"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sealed_dir() -> Path:
    p = ND.root() / "sealed"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ context (rows, design, folds)


class Ctx:
    """In-sample rows of a row set. 'main': all complete in-sample rows; others restrict (alt, kronos)."""

    def __init__(self, rowset: str = "main", P: dict | None = None, keep_X: bool = True) -> None:
        from ai_trader.research import nnx_study as ns

        self.P = P if P is not None else ND.load_insample()
        for k_ in ("B", "lfac", "spec"):  # not used by NNE generation 1 (memory)
            self.P.pop(k_, None)
        gc.collect()
        ti, ni = ND.rows(self.P, sub=None)
        self.rowset = rowset
        self.extra = None
        if rowset == "alt":
            from ai_trader.research.nne import alt

            A, ok = alt.block_for_rows(self.P, ti, ni)
            ti, ni, self.extra = ti[ok], ni[ok], A[ok]
        self.ext_acts = None
        if rowset == "kronos":
            from ai_trader.research import nnx_pt as PT
            from ai_trader.research.nne import kronos as KR

            E = np.load(KR.kdir() / "emb_is.npz")
            syms = self.P["symbols"].tolist()
            e_ni = np.array([syms.index(PT.SYMS[int(j)]) for j in E["sym"]])
            e_ti = np.searchsorted(self.P["ts"], E["origin"])
            okk = (e_ti < len(self.P["ts"])) & (self.P["ts"][np.minimum(e_ti, len(self.P["ts"]) - 1)] == E["origin"])
            key_rows = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ti, ni, strict=True))}
            pos = np.array([key_rows.get((int(a), int(b)), -1) if o else -1 for a, b, o in zip(e_ti, e_ni, okk, strict=True)])
            keep = pos >= 0
            ti, ni = ti[pos[keep]], ni[pos[keep]]
            self.ext_acts = E["acts"][keep]
        self.ti, self.ni = ti, ni
        self.sub = np.random.default_rng(SUB_SEED).random(len(ti)) < 1 / 3
        if rowset == "kronos":
            self.sub = np.ones(len(ti), bool)  # Kronos rows are already 1-in-4-hour origins (decided before outcomes)
        self.ts = self.P["ts"][ti]
        self.day = (self.ts // V.DAY).astype(np.int64)
        self.cell = self.P["cell"][ti, ni].astype(np.int64)
        self.Y = self.P["Z"][ti, ni].astype(np.float32)
        n_in = ns.design(self.P, ti[:1], ni[:1]).shape[1]
        D = np.empty((len(ti), n_in), dtype=np.float16)
        for i in range(0, len(ti), 50_000):
            D[i:i + 50_000] = ns.design(self.P, ti[i:i + 50_000], ni[i:i + 50_000])
        self.design = D
        names = self.P["features"].tolist()
        self.v0vol = self.P["X"][ti, ni, names.index("v0_vol")].astype(np.float32)
        # sequence windows / H-11 labels only need the 10 window features: a compact (T, N, 10) copy; the full panel X is
        # dropped for every job (memory)
        cx, cm = ND.seq_cols(self.P)
        self.SX = np.ascontiguousarray(self.P["X"][..., cx]) if keep_X else None
        self.SM = np.ascontiguousarray(self.P["M"][:, cm]) if keep_X else None
        self.P.pop("X")
        gc.collect()
        # CV folds only on the sealed in-sample panel; a full panel is used only by the stage-B confirm read
        self.folds = V.blocked_kfold(self.ts, k=K) if self.P.get("sealed") else []
        self.hash = V.data_hash(self.ts, ni, meta={"rowset": rowset, "n": len(ti)})

    def fold_sets(self, f: V.Fold) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tr = f.train & self.sub
        fit, val = V.inner_val(self.ts, tr, f.test_lo)
        return np.nonzero(fit)[0], np.nonzero(val)[0], np.nonzero(f.test)[0]

    def batcher(self, fit_idx: np.ndarray, **kw) -> ND.Batcher:
        if self.extra is not None and "extra" not in kw and kw.pop("with_alt", False):
            kw["extra"] = self.extra
        kw.pop("with_alt", None)
        return ND.Batcher(self.P, self.ti, self.ni, fit_idx, design=self.design, v0vol=self.v0vol, SX=self.SX, SM=self.SM,
                          **kw)


# ------------------------------------------------------------------ scoring sums


def day_cell_sums(q: np.ndarray, Y: np.ndarray, day: np.ndarray, cell: np.ndarray, mask: np.ndarray | None = None) -> dict:
    qs = T.qs_rows(Y.astype(float), q.astype(float))
    if mask is not None:
        qs = np.where(mask[:, None], qs, np.nan)
    pooled = np.nanmean(np.where(np.isfinite(qs), qs, np.nan), 1)
    key = day * 10 + np.clip(cell, 0, 9)
    u, inv = np.unique(key, return_inverse=True)
    okp = np.isfinite(pooled)
    out = {"key": u, "sp": np.bincount(inv, weights=np.where(okp, pooled, 0), minlength=len(u)),
           "np": np.bincount(inv, weights=okp.astype(float), minlength=len(u))}
    for k in range(3):
        okk = np.isfinite(qs[:, k])
        out[f"s{k}"] = np.bincount(inv, weights=np.where(okk, qs[:, k], 0), minlength=len(u))
        out[f"n{k}"] = np.bincount(inv, weights=okk.astype(float), minlength=len(u))
    return out


def sums_from_rowqs(qs: np.ndarray, day: np.ndarray, cell: np.ndarray) -> dict:
    """Same sums from per-row, per-horizon QS (n, 3) (e.g. a mean of QS over many random grafts)."""
    pooled = np.nanmean(np.where(np.isfinite(qs), qs, np.nan), 1)
    key = day * 10 + np.clip(cell, 0, 9)
    u, inv = np.unique(key, return_inverse=True)
    okp = np.isfinite(pooled)
    out = {"key": u, "sp": np.bincount(inv, weights=np.where(okp, pooled, 0), minlength=len(u)),
           "np": np.bincount(inv, weights=okp.astype(float), minlength=len(u))}
    for k in range(3):
        okk = np.isfinite(qs[:, k])
        out[f"s{k}"] = np.bincount(inv, weights=np.where(okk, qs[:, k], 0), minlength=len(u))
        out[f"n{k}"] = np.bincount(inv, weights=okk.astype(float), minlength=len(u))
    return out


def save_fold(job: str, k: int, variants: dict, meta: dict) -> None:
    arr = {}
    for v, d in variants.items():
        for key, a in d.items():
            arr[f"{v}|{key}"] = a
    arr["meta"] = np.array(json.dumps(meta, default=_js))
    tmp = ck_dir(job) / f"fold{k}.tmp.npz"
    np.savez(tmp, **arr)
    tmp.replace(ck_dir(job) / f"fold{k}.npz")


def load_job(job: str) -> tuple[dict, list[dict]]:
    """variant -> concatenated sums over folds; per-fold meta."""
    out: dict = {}
    metas = []
    for k in range(K):
        p = ck_dir(job) / f"fold{k}.npz"
        if not p.is_file():
            raise FileNotFoundError(p)
        d = np.load(p)
        metas.append(json.loads(str(d["meta"])))
        for name in d.files:
            if name == "meta":
                continue
            v, key = name.split("|")
            out.setdefault(v, {}).setdefault(key, []).append(d[name])
    return {v: {k_: np.concatenate(a) for k_, a in dd.items()} for v, dd in out.items()}, metas


def folds_done(job: str) -> int:
    return sum((ck_dir(job) / f"fold{k}.npz").is_file() for k in range(K))


def daily(s: dict, which: str = "p", cells=None, days_sel=None) -> tuple[np.ndarray, np.ndarray]:
    """(days, daily mean) of the pooled ('p') or horizon ('0', '1', '2') QS, optionally restricted to cells / days."""
    day, cell = s["key"] // 10, s["key"] % 10
    m = np.ones(len(day), bool)
    if cells is not None:
        m &= np.isin(cell, cells)
    if days_sel is not None:
        m &= days_sel(day)
    S, N = _sn(s, which)
    u, inv = np.unique(day[m], return_inverse=True)
    ss = np.bincount(inv, weights=S[m], minlength=len(u))
    nn = np.bincount(inv, weights=N[m], minlength=len(u))
    ok = nn > 0
    return u[ok], ss[ok] / nn[ok]


def _sn(s: dict, which: str):
    if which == "p":
        return s["sp"], s["np"]
    if which == "01":  # pooled over 1 h and 4 h (row-weighted)
        return s["s0"] + s["s1"], s["n0"] + s["n1"]
    return s[f"s{which}"], s[f"n{which}"]


def mean_qs(s: dict, which: str = "p", cells=None) -> float:
    cell = s["key"] % 10
    m = np.ones(len(cell), bool) if cells is None else np.isin(cell, cells)
    S, N = _sn(s, which)
    return float(S[m].sum() / max(N[m].sum(), 1))


def paired(c: dict, r: dict, which: str = "p", cells=None, scale_r: float = 1.0, days_sel=None) -> dict:
    """Daily paired difference c - scale_r * r (identical rows), NW lag 5; rel_pct of the reference's mean."""
    dc, mc = daily(c, which, cells, days_sel)
    dr, mr = daily(r, which, cells, days_sel)
    common, ia, ib = np.intersect1d(dc, dr, return_indices=True)
    d = mc[ia] - scale_r * mr[ib]
    res = nx.nw(d, lag=5)
    res["rel_pct"] = 100 * float(np.mean(d) / np.mean(mr[ib])) if len(d) else float("nan")
    res["days"] = int(len(common))
    return res


# ------------------------------------------------------------------ generic job runner


def fit_seeds(ctx: Ctx, make, fit_idx, val_idx, te_idx, *, bkw: dict | None = None, cfg: dict | None = None,
              seeds=None, keys=("q",), init: bool = True, post_step=None) -> tuple[dict, list]:
    seeds = SEEDS if seeds is None else seeds  # read at call time (nested teachers run with one seed)
    bt = ctx.batcher(fit_idx, **(bkw or {}))
    preds, info = [], []
    qsum = None
    for s in seeds:
        import torch

        torch.manual_seed(s)
        m = make(bt)
        r = T.fit(m, bt, fit_idx, val_idx, seed=s, cfg={**TRAIN, **(cfg or {})}, init=init, post_step=post_step)
        pr = T.predict(m, bt, te_idx, keys=keys)
        qsum = pr["q"] / len(seeds) if qsum is None else qsum + pr["q"] / len(seeds)
        if keys != ("q",):
            pr.pop("q")
            preds.append(pr)  # extra outputs only (memory)
        info.append({"seed": s, "epochs": r.epochs, "best_epoch": r.best_epoch, "val": r.best_val, "wall_s": round(r.wall_s, 1)})
        del m, pr
        gc.collect()
    return {"q": qsum, "preds": preds}, info


def run_job(job: str) -> dict:
    spec = JOBS[job]
    ctx = CTX_CACHE.get(spec["rowset"]) or Ctx(spec["rowset"], keep_X=bool(spec.get("needs_X")))
    CTX_CACHE[spec["rowset"]] = ctx
    t_job = time.time()
    for f in ctx.folds:
        if (ck_dir(job) / f"fold{f.k}.npz").is_file():
            continue
        t0 = time.time()
        fit_idx, val_idx, te_idx = ctx.fold_sets(f)
        variants, meta = spec["fold"](ctx, f, fit_idx, val_idx, te_idx)
        sums = {v: (sums_from_rowqs(q[1], ctx.day[te_idx], ctx.cell[te_idx]) if isinstance(q, tuple)
                    else day_cell_sums(q, ctx.Y[te_idx], ctx.day[te_idx], ctx.cell[te_idx])) for v, q in variants.items()}
        meta.update({"fold": f.k, "n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)), "n_test": int(len(te_idx)),
                     "wall_s": round(time.time() - t0, 1), "data_hash": ctx.hash})
        save_fold(job, f.k, sums, meta)
        print(json.dumps({"job": job, "fold": f.k, "wall_s": meta["wall_s"]}), flush=True)
        gc.collect()
    log_trial(job, ctx)
    return {"job": job, "wall_s": round(time.time() - t_job, 1)}


CTX_CACHE: dict = {}


def log_trial(job: str, ctx: Ctx | None = None) -> dict | None:
    """Log the finished job once (trial or reference) with its CV summary vs the references of its row set."""
    spec = JOBS[job]
    reg = Registry()
    for r in reg.rows():
        if r["generation"] == GEN and r.get("config", {}).get("job") == job:
            return None
    S, metas = load_job(job)
    main = S[spec.get("main_variant", "q")]
    cv = {"qs": mean_qs(main), "qs_h": [mean_qs(main, str(k)) for k in range(3)]}
    refs = REFS.get(spec["rowset"])
    if spec["kind"] == "trial" and refs and all(folds_done(x) == K for x in refs.values()):
        Rn, _ = load_job(refs["nnxq"])
        Rl, _ = load_job(refs["linq"])
        pn, pl_ = paired(main, Rn["q"]), paired(main, Rl["q"])
        cv.update({"vs_nnxq": pn, "vs_linq": pl_, "t_nnxq": pn["t"], "t_linq": pl_["t"],
                   "t_improve": float(min(-pn["t"], -pl_["t"])), "p_iut": V.budget_iut(pn["p_lt"], pl_["p_lt"])})
    folds = [{"segment": "llm_in_sample", **{k: v for k, v in m.items() if k not in ("seeds",)}} for m in metas]
    return reg.log(generation=GEN, kind=spec["kind"], arch=spec["arch"], config={"job": job, **spec["config"]},
                   data_hash=metas[0]["data_hash"], seed=0, folds=folds, cv=cv,
                   wall_s=round(sum(m["wall_s"] for m in metas), 1), note=spec.get("hyp", ""))


# ------------------------------------------------------------------ fold functions


def fold_model(make, bkw: dict | None = None, cfg: dict | None = None):
    def fn(ctx, f, fit_idx, val_idx, te_idx):
        r, info = fit_seeds(ctx, make, fit_idx, val_idx, te_idx, bkw=bkw, cfg=cfg)
        return {"q": r["q"]}, {"seeds": info}
    fn.make, fn.bkw, fn.cfg = make, bkw, cfg
    return fn


def fold_imp(frac: float, rewind: int, rounds: int = 5, reinit: bool = False):
    """IMP with rewinding per seed; variants r0..r5 (seed-averaged per round), 'chosen' (round with the lowest inner-val
    loss of the seed-averaged quantiles) and, with reinit, 'reinit5' (round-5 mask, fresh random initialisation)."""
    from ai_trader.research.nne import prune as PR

    def fn(ctx, f, fit_idx, val_idx, te_idx):
        import copy

        import torch

        bt = ctx.batcher(fit_idx)
        cfg = dict(TRAIN)
        # running seed sums in float32 (memory: 6 rounds x 3 seeds of test predictions do not fit the 1 GB cap)
        per_round_te = [np.zeros((len(te_idx), 3, 7), np.float32) for _ in range(rounds + 1)]
        per_round_val = [np.zeros((len(val_idx), 3, 7), np.float32) for _ in range(rounds + 1)]
        reinit_te = np.zeros((len(te_idx), 3, 7), np.float32)
        ns_ = len(SEEDS)
        info = []
        for s in SEEDS:
            torch.manual_seed(s)
            m = M.MLPQ(bt.n_in, (64, 32))
            T.init_bias(m, bt.Y[fit_idx])
            init_state = copy.deepcopy(m.state_dict())
            T.fit(m, bt, fit_idx, val_idx, seed=s, cfg={**cfg, "max_epochs": 10_000, "patience": 10_000}, max_batches=rewind,
                  init=False, restore_best=False)
            rewind_state = copy.deepcopy(m.state_dict())
            m.load_state_dict(init_state)
            masks = PR.init_masks(m)
            sp = []
            for r in range(rounds + 1):
                if r > 0:
                    masks = PR.global_magnitude(m, masks, frac)
                    m.load_state_dict(rewind_state)
                    PR.apply_masks(m, masks)
                post = (lambda mm, mk=masks: PR.apply_masks(mm, mk)) if r > 0 else None
                res = T.fit(m, bt, fit_idx, val_idx, seed=s, cfg=cfg, post_step=post, init=False)
                if r > 0:
                    PR.apply_masks(m, masks)
                per_round_te[r] += T.predict(m, bt, te_idx)["q"].astype(np.float32) / ns_
                per_round_val[r] += T.predict(m, bt, val_idx)["q"].astype(np.float32) / ns_
                sp.append(round(PR.sparsity(masks), 4) if r > 0 else 0.0)
                info.append({"seed": s, "round": r, "epochs": res.epochs, "val": res.best_val})
            if reinit:
                torch.manual_seed(s + 100)
                m2 = M.MLPQ(bt.n_in, (64, 32))
                T.init_bias(m2, bt.Y[fit_idx])
                PR.apply_masks(m2, masks)
                T.fit(m2, bt, fit_idx, val_idx, seed=s + 100, cfg=cfg, post_step=lambda mm, mk=masks: PR.apply_masks(mm, mk),
                      init=False)
                PR.apply_masks(m2, masks)
                reinit_te += T.predict(m2, bt, te_idx)["q"].astype(np.float32) / ns_
            gc.collect()
        Yv = bt.Y[val_idx].astype(float)
        vq = [float(np.nanmean(T.qs_rows(Yv, per_round_val[r]))) for r in range(rounds + 1)]
        ch = int(np.argmin(vq))
        out = {f"r{r}": per_round_te[r] for r in range(rounds + 1)}
        out["chosen"] = out[f"r{ch}"]
        if reinit:
            out["reinit5"] = reinit_te
        return out, {"chosen_round": ch, "val_by_round": vq, "sparsity": sp, "seeds": info}
    return fn


# ------------------------------------------------------------------ job table


def _make_tabm(k):
    return lambda bt: M.TabMQ(bt.n_in, (64, 32), k)


def _make_vib(dz, beta):
    return lambda bt: M.VIBQ(bt.n_in, (64, 32), dz, beta)


def _make_moe(Kx, lb):
    return lambda bt: M.RegimeMoE(M.MLPQ(bt.n_in, (64, 32)), 32, ND.N_CELLS + 2, K=Kx, lb=lb)


JOBS: dict = {
    "ref_nnxq": {"rowset": "main", "kind": "reference", "arch": "mlpq_64_32", "config": {"hidden": [64, 32]},
                 "fold": fold_model(lambda bt: M.MLPQ(bt.n_in, (64, 32)))},
    "ref_linq": {"rowset": "main", "kind": "reference", "arch": "linq", "config": {},
                 "fold": fold_model(lambda bt: M.LinQ(bt.n_in))},
}
REFS = {"main": {"nnxq": "ref_nnxq", "linq": "ref_linq"}, "alt": {"nnxq": "alt_ref_nnxq", "linq": "alt_ref_linq_block"}}

# H-NNE-17: alt-data block (rows complete in the core alt series); references: NNX-Q without the block, LinQ WITH it
JOBS["alt_ref_nnxq"] = {"rowset": "alt", "kind": "reference", "arch": "mlpq_64_32", "config": {"alt": False},
                        "fold": fold_model(lambda bt: M.MLPQ(bt.n_in, (64, 32)))}
JOBS["alt_ref_linq_block"] = {"rowset": "alt", "kind": "reference", "arch": "linq", "config": {"alt": True},
                              "fold": fold_model(lambda bt: M.LinQ(bt.n_in), bkw={"with_alt": True})}
JOBS["alt_nnxq_block"] = {"rowset": "alt", "kind": "trial", "arch": "mlpq_64_32_alt", "hyp": "H-NNE-17", "config": {"alt": True},
                          "fold": fold_model(lambda bt: M.MLPQ(bt.n_in, (64, 32)), bkw={"with_alt": True})}

for _k in (8, 16, 32):
    for _wd in (1e-3, 1e-2):
        JOBS[f"tabm_k{_k}_wd{_wd:g}"] = {"rowset": "main", "kind": "trial", "arch": "tabm", "hyp": "H-NNE-12",
                                         "config": {"k": _k, "weight_decay": _wd},
                                         "fold": fold_model(_make_tabm(_k), cfg={"weight_decay": _wd})}
for _dz in (8, 16):
    for _b in (1e-4, 1e-3, 1e-2):
        JOBS[f"vib_dz{_dz}_b{_b:g}"] = {"rowset": "main", "kind": "trial", "arch": "vib", "hyp": "H-NNE-4",
                                        "config": {"d_z": _dz, "beta": _b}, "fold": fold_model(_make_vib(_dz, _b))}
for _fr in (0.2, 0.3):
    for _rw in (200, 1000):
        JOBS[f"imp_f{_fr:g}_rw{_rw}"] = {"rowset": "main", "kind": "trial", "arch": "imp_mlpq", "hyp": "H-NNE-1",
                                         "config": {"frac": _fr, "rewind": _rw, "rounds": 5}, "main_variant": "chosen",
                                         "fold": fold_imp(_fr, _rw, reinit=(_fr == 0.3))}
for _K in (2, 4, 8):
    for _lb in (1e-2, 1e-1):
        JOBS[f"moe_K{_K}_lb{_lb:g}"] = {"rowset": "main", "kind": "trial", "arch": "regime_moe", "hyp": "H-NNE-7",
                                        "config": {"K": _K, "lb": _lb},
                                        "fold": fold_model(_make_moe(_K, _lb), bkw={"regime": True})}



# ------------------------------------------------------------------ H-NNE-6: Kronos-mini x NNX-Q fusion (Kronos rows)


KR_BLOCK = {"2": 1, "4": 3, "final": 4}  # acts index: 0..3 = after blocks 1..4, 4 = final normed state


def _pca_tokens(A3: np.ndarray, fit_idx: np.ndarray, blocks: list[int], d: int = 32) -> np.ndarray:
    toks = []
    for b in blocks:
        A = A3[:, b, :].astype(np.float32)
        mu = A[fit_idx].mean(0)
        _, _, Vt = np.linalg.svd(A[fit_idx] - mu, full_matrices=False)
        Z = (A - mu) @ Vt[:d].T
        Z /= Z[fit_idx].std(0) + 1e-6
        toks.append(Z.astype(np.float32))
    return np.stack(toks, 1)


def fold_fusion(kind: str, block: str):
    """gated: PCA-32 of the chosen block's state; xattn: PCA-32 tokens of every block up to the chosen one (2 -> blocks
    1-2, 4 -> 1-4, final -> all 5), each PCA fitted on the fold's fit rows. Brain A (NNX-Q 64-32) trainable."""
    def fn(ctx, f, fit_idx, val_idx, te_idx):
        bi = KR_BLOCK[block]
        if kind == "gated":
            ext = _pca_tokens(ctx.ext_acts, fit_idx, [bi])[:, 0]
            make = lambda bt: M.GatedFusion(M.MLPQ(bt.n_in, (64, 32)), 32, freeze_a=False)  # noqa: E731
        else:
            ext = _pca_tokens(ctx.ext_acts, fit_idx, list(range(bi + 1)))
            make = lambda bt: M.CrossAttnFusion(M.MLPQ(bt.n_in, (64, 32)), 32, freeze_a=False)  # noqa: E731
        r, info = fit_seeds(ctx, make, fit_idx, val_idx, te_idx, bkw={"ext": ext})
        return {"q": r["q"]}, {"seeds": info}
    return fn


JOBS["kr_ref_nnxq"] = {"rowset": "kronos", "kind": "reference", "arch": "mlpq_64_32", "config": {"rows": "kronos"},
                       "fold": fold_model(lambda bt: M.MLPQ(bt.n_in, (64, 32)))}
JOBS["kr_ref_linq"] = {"rowset": "kronos", "kind": "reference", "arch": "linq", "config": {"rows": "kronos"},
                       "fold": fold_model(lambda bt: M.LinQ(bt.n_in))}
REFS["kronos"] = {"nnxq": "kr_ref_nnxq", "linq": "kr_ref_linq"}
for _kind in ("gated", "xattn"):
    for _b in ("2", "4", "final"):
        JOBS[f"fuse_{_kind}_b{_b}"] = {"rowset": "kronos", "kind": "trial", "arch": f"fusion_{_kind}", "hyp": "H-NNE-6",
                                       "config": {"fusion": _kind, "block": _b}, "fold": fold_fusion(_kind, _b),
                                       "pool": "01"}


# ------------------------------------------------------------------ H-NNE-9: grafting R9 units


def _graft_finetune(A_tr, U_tr, Y_tr, A_v, U_v, Y_v, A_te, U_te, head_state, seed: int = 0, max_epochs: int = 30,
                    patience: int = 3, batch: int = 2048) -> np.ndarray:
    """h1 = relu(A + U W_new^T) with A = W1_old h0 + b1 fixed (recipient), U = grafted unit activations; trainable: W_new
    (zero init) and the head (recipient's head init). Early stopping on the validation rows. Returns test quantiles."""
    import copy

    import torch

    torch.manual_seed(seed)
    k = U_tr.shape[1]
    W = torch.nn.Parameter(torch.zeros(A_tr.shape[1], max(k, 1)))
    head = M.QHead(A_tr.shape[1])
    head.load_state_dict(head_state)
    params = [head.lin.weight, head.lin.bias] + ([W] if k else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    taus = torch.as_tensor(np.asarray(nx.TAUS, dtype=np.float32))
    tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
    Atr, Utr, Ytr, Av, Uv, Yv = tt(A_tr), tt(U_tr), tt(Y_tr), tt(A_v), tt(U_v), tt(Y_v)

    def fwd(A, U):
        z = A + (U @ W[:, :k].T if k else 0)
        return head(torch.relu(z))

    with torch.no_grad():
        best = float(nx.pinball_t(Yv, fwd(Av, Uv), taus))
    best_state, bad = (copy.deepcopy(head.state_dict()), W.detach().clone()), 0
    g = np.random.default_rng(seed)
    for _ in range(max_epochs):
        perm = g.permutation(len(Atr))
        for i in range(0, len(perm), batch):
            j = torch.as_tensor(perm[i:i + batch])
            opt.zero_grad()
            nx.pinball_t(Ytr[j], fwd(Atr[j], Utr[j]), taus).backward()
            opt.step()
        with torch.no_grad():
            v = float(nx.pinball_t(Yv, fwd(Av, Uv), taus))
        if v < best - 1e-7:
            best, best_state, bad = v, (copy.deepcopy(head.state_dict()), W.detach().clone()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state[0])
    with torch.no_grad():
        W.copy_(best_state[1])
        return fwd(tt(A_te), tt(U_te)).numpy().astype(np.float32)


def fold_graft(n_random: int = 200, k: int = 2):
    def fn(ctx, f, fit_idx, val_idx, te_idx):
        import torch

        from ai_trader.research.nne import interp as I

        bt = ctx.batcher(fit_idx)
        cfg = dict(TRAIN)
        donors = []
        for s in (10, 11, 12, 13, 14):
            torch.manual_seed(s)
            m = M.MLPQ(bt.n_in, (64, 32))
            T.fit(m, bt, fit_idx, val_idx, seed=s, cfg=cfg)
            donors.append(m)
        torch.manual_seed(0)
        rec = M.MLPQ(bt.n_in, (64, 32))
        T.fit(rec, bt, fit_idx, val_idx, seed=0, cfg=cfg)
        # selection on the training side (inner validation rows): R9 in-minus-out mean-ablation cost + activation check
        Xv, Yv = bt.xs(val_idx), bt.Y[val_idx].astype(float)
        r9v = ctx.cell[val_idx] == 9
        cand = []
        for di, m in enumerate(donors):
            acts = I.mlp_acts(m, Xv)[0]
            with torch.no_grad():
                base = np.nanmean(T.qs_rows(Yv, m({"x": torch.as_tensor(Xv)})["q"].numpy().astype(float)), 1)
                for u in range(acts.shape[1]):
                    val = torch.as_tensor(np.array([acts[:, u].mean()], dtype=np.float32))
                    q = m({"x": torch.as_tensor(Xv)}, ablate={0: (torch.as_tensor([u]), val)})["q"].numpy().astype(float)
                    d = np.nanmean(T.qs_rows(Yv, q), 1) - base
                    spec = float(np.nanmean(d[r9v]) - np.nanmean(d[~r9v]))
                    check = bool(acts[r9v, u].mean() > acts[~r9v, u].mean())
                    cand.append((spec, di, u, check))
        ok = sorted([c for c in cand if c[3]], reverse=True)[:k]
        sel = [(di, u) for _, di, u, _ in ok]

        W0 = np.stack([dm.layers[0].weight.detach().numpy() for dm in donors])  # (5, 64, n_in)
        b0 = np.stack([dm.layers[0].bias.detach().numpy() for dm in donors])  # (5, 64)

        def pre(idx, chunk: int = 50_000):
            Xs, As = [], []
            for i in range(0, len(idx), chunk):
                X = bt.xs(idx[i:i + chunk])
                with torch.no_grad():
                    h0 = torch.relu(rec.layers[0](torch.as_tensor(X)))
                    As.append(rec.layers[1](h0).numpy())  # W1 h0 + b1: layer-2 pre-activation of the recipient
                Xs.append(X.astype(np.float16))  # kept in float16 (memory); units are recomputed in float32 chunks
            return np.concatenate(Xs), np.concatenate(As)

        X_tr, A_tr = pre(fit_idx)
        X_v, A_v = pre(val_idx)
        X_te, A_te = pre(te_idx)
        hs = rec.head.state_dict()
        Ytr, Yv32 = bt.Y[fit_idx], bt.Y[val_idx]

        def U(X, units, chunk: int = 50_000):
            if not units:
                return np.zeros((len(X), 0), dtype=np.float32)
            W = np.stack([W0[di, u] for di, u in units], 1).astype(np.float32)
            b = np.array([b0[di, u] for di, u in units], dtype=np.float32)
            out = np.empty((len(X), len(units)), dtype=np.float32)
            for i in range(0, len(X), chunk):
                out[i:i + chunk] = np.maximum(X[i:i + chunk].astype(np.float32) @ W + b, 0)
            return out

        q_graft = _graft_finetune(A_tr, U(X_tr, sel), Ytr, A_v, U(X_v, sel), Yv32, A_te, U(X_te, sel), hs)
        q_rec = _graft_finetune(A_tr, U(X_tr, []), Ytr, A_v, U(X_v, []), Yv32, A_te, U(X_te, []), hs)
        rng = np.random.default_rng(1000 + f.k)
        Yte = ctx.Y[te_idx].astype(float)
        r9t = ctx.cell[te_idx] == 9
        rand_qs = np.zeros((len(te_idx), 3), dtype=np.float32)
        rand_r9 = []
        del bt, Xv
        gc.collect()
        for d_ in range(n_random):
            units = [(int(rng.integers(5)), int(rng.integers(64))) for _ in range(k)]
            q = _graft_finetune(A_tr, U(X_tr, units), Ytr, A_v, U(X_v, units), Yv32, A_te, U(X_te, units), hs)
            r = T.qs_rows(Yte, q.astype(np.float32)).astype(np.float32)
            del q
            rand_qs += r / n_random
            pr = np.nanmean(r, 1)[r9t]
            rand_r9.append([float(np.nansum(pr)), float(np.isfinite(pr).sum())])
            if d_ % 20 == 0:
                gc.collect()
        return ({"graft": q_graft, "recipient": q_rec, "rand_mean": ("rowqs", rand_qs)},
                {"selected": sel, "spec": [c[0] for c in ok], "rand_r9_sum_cnt": rand_r9})
    return fn


JOBS["graft_r9"] = {"rowset": "main", "kind": "trial", "arch": "graft_r9_units", "hyp": "H-NNE-9",
                    "config": {"k": 2, "donors": [10, 11, 12, 13, 14], "n_random": 200}, "fold": fold_graft(),
                    "main_variant": "graft"}


# ------------------------------------------------------------------ H-NNE-13: sequence branch


def _make_seq(enc: str, L: int):
    return lambda bt: M.SeqResidualQ(bt.n_in, M.make_seq_encoder(enc, L, bt.fs, d=32))


for _enc, _L in (("linseq", 64), ("linseq", 168), ("tsmixer", 64), ("tsmixer", 168), ("patchtst", 64), ("cfc", 64)):
    JOBS[f"seq_{_enc}_L{_L}"] = {"rowset": "main", "kind": "trial", "arch": f"seqres_{_enc}", "hyp": "H-NNE-13",
                                 "config": {"encoder": _enc, "L": _L}, "fold": fold_model(_make_seq(_enc, _L), bkw={"L": _L}),
                                 "needs_X": True}


# ------------------------------------------------------------------ H-NNE-10 / 11: market JEPA


def _encode(enc, bt, idx, chunk: int = 1024) -> np.ndarray:
    """Latents of the rows idx, written into one preallocated float16 array (memory: no list + concatenate)."""
    import torch

    enc.eval()
    out = None
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            z = enc(bt.batch(idx[i:i + chunk])["seq"]).numpy()
            if out is None:
                out = np.empty((len(idx), z.shape[1]), dtype=np.float16)
            out[i:i + len(z)] = z
            del z
    return out


def _eff_rank(A: np.ndarray) -> float:
    s = np.linalg.svd(A - A.mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def _window_pca(bt, idx_fit, idx_all, d: int, chunk: int = 4096) -> np.ndarray:
    """PCA (dimension d) of the flattened raw past window, covariance accumulated in chunks over the fit rows."""
    L = bt.L
    p = L * bt.fs
    C = np.zeros((p, p))
    mu = np.zeros(p)
    n = 0
    for i in range(0, len(idx_fit), chunk):
        w = bt.batch(idx_fit[i:i + chunk])["seq"].numpy().reshape(-1, p).astype(np.float64)
        C += w.T @ w
        mu += w.sum(0)
        n += len(w)
    mu /= n
    C = C / n - np.outer(mu, mu)
    ev, evec = np.linalg.eigh(C)
    W = evec[:, ::-1][:, :d]
    out = np.empty((len(idx_all), d), dtype=np.float16)
    for i in range(0, len(idx_all), chunk):
        w = bt.batch(idx_all[i:i + chunk])["seq"].numpy().reshape(-1, p)
        out[i:i + len(w)] = (w - mu) @ W
    return out


def h11_labels(ctx, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a) v0 cell of bar t+23 (row t+24), 0 = unknown; (b) log mean of ret1_z^2 over rows t+1..t+24 (bars t..t+23)."""
    P = ctx.P
    t, n = ctx.ti[idx], ctx.ni[idx]
    Tn = len(P["ts"])
    t24 = np.minimum(t + 24, Tn - 1)
    cell = np.where(t + 24 < Tn, P["cell"][t24, n], 0).astype(np.int64)
    c = ND.SEQ_X.index("ret1_z")  # column of the compact window-feature copy ctx.SX
    rr = np.full(len(idx), np.nan)
    acc = np.zeros(len(idx))
    cnt = np.zeros(len(idx))
    for j in range(1, 25):
        tj = np.minimum(t + j, Tn - 1)
        v = ctx.SX[tj, n, c].astype(float)
        ok = (t + j < Tn) & np.isfinite(v)
        acc += np.where(ok, v * v, 0)
        cnt += ok
    rr = np.where(cnt >= 20, np.log(acc / np.maximum(cnt, 1) + 1e-6), np.nan)
    return cell, rr


def _probe_scores(Z_fit, Z_val, Z_te, lab_fit, lab_val, lab_te) -> dict:
    """(a) multinomial logistic (C chosen on val from {0.01, 0.1, 1}) -> test predictions; (b) ridge (lambda chosen on val
    from {1, 10, 100}) -> test predictions."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import balanced_accuracy_score

    (ca, ra), (cv_, rv), (ct, rt) = lab_fit, lab_val, lab_te
    zf = Z_fit.astype(np.float32)
    mu, sd = zf.mean(0), zf.std(0) + 1e-6
    zf -= mu
    zf /= sd
    zv = (Z_val.astype(np.float32) - mu) / sd
    zt = (Z_te.astype(np.float32) - mu) / sd
    out = {}
    fa, va, ta = ca > 0, cv_ > 0, ct > 0
    rng = np.random.default_rng(0)
    sub = np.nonzero(fa)[0]
    sub = rng.choice(sub, size=min(60_000, len(sub)), replace=False)
    best = None
    for C in (0.01, 0.1, 1.0):
        m = LogisticRegression(C=C, max_iter=300).fit(zf[sub], ca[sub])
        s = balanced_accuracy_score(cv_[va], m.predict(zv[va]))
        if best is None or s > best[0]:
            best = (s, m)
    out["cell_pred"] = np.where(ta, best[1].predict(zt), 0).astype(np.int8)
    fb, vb = np.isfinite(ra), np.isfinite(rv)
    bestr = None
    for lam in (1.0, 10.0, 100.0):
        m = Ridge(alpha=lam).fit(zf[fb], ra[fb])
        e = np.mean((m.predict(zv[vb]) - rv[vb]) ** 2)
        if bestr is None or e < bestr[0]:
            bestr = (e, m)
    out["rv_pred"] = bestr[1].predict(zt).astype(np.float32)
    return out


def fold_jepa(enc_name: str, d: int, L: int = 64, max_epochs: int = 8):
    """JEPA pre-training on the fold's fit rows (seed 0; early stopping on the inner block's JEPA loss), frozen; H-10: LinQ
    probes (3 seeds) on [row inputs, latent]; H-11: per-row probe predictions for the trained latent, a random-init encoder
    and a raw-window PCA, saved next to the fold for the bootstrap."""
    def fn(ctx, f, fit_idx, val_idx, te_idx):
        import torch

        bt = ctx.batcher(fit_idx, L=L, future=True)
        torch.manual_seed(0)
        enc = M.make_seq_encoder(enc_name, L, bt.fs, d=d)
        j = M.JEPA(enc)
        r = T.fit(j, bt, fit_idx, val_idx, seed=0, cfg={**TRAIN, "max_epochs": max_epochs, "patience": 2},
                  post_step=lambda mm: mm.ema_update(), init=False)
        allidx = np.concatenate([fit_idx, val_idx, te_idx])
        enc_trained = j.ctx
        del bt, j
        gc.collect()
        bt2 = ctx.batcher(fit_idx, L=L)
        Z = _encode(enc_trained, bt2, allidx)
        nf, nv = len(fit_idx), len(val_idx)
        rank = _eff_rank(Z[:nf][:50_000].astype(np.float32))
        lat_sd = float(Z[:nf].astype(np.float32).std(0).mean())
        if rank < 4:
            raise RuntimeError(f"JEPA latent collapsed (effective rank {rank:.2f} < 4): failed trial")
        extra = np.zeros((len(ctx.ti), d), dtype=np.float16)
        extra[allidx] = Z
        del Z  # the trained latent is re-read from `extra` for the H-11 probes (memory)
        gc.collect()
        r_l, info = fit_seeds(ctx, lambda b: M.LinQ(b.n_in), fit_idx, val_idx, te_idx, bkw={"extra": extra})
        # H-11 controls; one latent at a time (memory): trained, random-init encoder, raw-window PCA
        labs = [h11_labels(ctx, ix) for ix in (fit_idx, val_idx, te_idx)]
        pr = {}
        for nm in ("trained", "random", "pca"):
            if nm == "random":
                torch.manual_seed(99)
                ZZ = _encode(M.make_seq_encoder(enc_name, L, bt2.fs, d=d), bt2, allidx)
            elif nm == "pca":
                ZZ = _window_pca(bt2, fit_idx, allidx, d)
            else:
                ZZ = extra[allidx]
                del extra
            o = _probe_scores(ZZ[:nf], ZZ[nf:nf + nv], ZZ[nf + nv:], *labs)
            pr[f"{nm}_cell"], pr[f"{nm}_rv"] = o["cell_pred"], o["rv_pred"]
            del ZZ, o
            gc.collect()
        np.savez_compressed(ck_dir(f"jepa_{enc_name}_d{d}") / f"h11_fold{f.k}.npz", te_idx=te_idx.astype(np.int32),
                            cell=labs[2][0].astype(np.int8), rv=labs[2][1].astype(np.float32), **pr)
        return {"q": r_l["q"]}, {"seeds": info, "jepa_epochs": r.epochs, "jepa_val": r.best_val, "latent_rank": rank,
                                 "latent_sd": lat_sd}
    return fn


for _enc in ("patchtst", "cfc"):
    for _d in (16, 32):
        JOBS[f"jepa_{_enc}_d{_d}"] = {"rowset": "main", "kind": "trial", "arch": f"jepa_{_enc}_linprobe", "hyp": "H-NNE-10",
                                      "config": {"encoder": _enc, "d": _d, "L": 64, "jepa_seed": 0},
                                      "fold": fold_jepa(_enc, _d), "needs_X": True}



# ------------------------------------------------------------------ H-NNE-14 / 16: extras of the best generation-1 model


def _imp_round_models(ctx, fit_idx, val_idx, frac: float, rewind: int, round_r: int, seeds=SEEDS):
    """The IMP procedure of fold_imp up to round `round_r` per seed; returns (batcher, [(model, masks)] per seed)."""
    import copy

    import torch

    from ai_trader.research.nne import prune as PR

    bt = ctx.batcher(fit_idx)
    cfg = dict(TRAIN)
    out = []
    for s_ in seeds:
        torch.manual_seed(s_)
        m = M.MLPQ(bt.n_in, (64, 32))
        T.init_bias(m, bt.Y[fit_idx])
        init_state = copy.deepcopy(m.state_dict())
        T.fit(m, bt, fit_idx, val_idx, seed=s_, cfg={**cfg, "max_epochs": 10_000, "patience": 10_000}, max_batches=rewind,
              init=False, restore_best=False)
        rewind_state = copy.deepcopy(m.state_dict())
        m.load_state_dict(init_state)
        masks = PR.init_masks(m)
        for r in range(round_r + 1):
            if r > 0:
                masks = PR.global_magnitude(m, masks, frac)
                m.load_state_dict(rewind_state)
                PR.apply_masks(m, masks)
            post = (lambda mm, mk=masks: PR.apply_masks(mm, mk)) if r > 0 else None
            T.fit(m, bt, fit_idx, val_idx, seed=s_, cfg=cfg, post_step=post, init=False)
            if r > 0:
                PR.apply_masks(m, masks)
        out.append((m, masks))
    return bt, out


def fold_best_extra(job: str, n_sample: int = 10_000, n_random: int = 5):
    """Retrain the job's config (3 seeds) on the fold; P(z_h > 0) from the seed-averaged quantiles, isotonic-calibrated on
    the inner validation block (H-14); seed-0 last-hidden-layer activations on a fixed sample of test rows plus those of
    5 random-init networks of the same architecture (H-16). Per-row arrays are saved next to the fold."""
    jn, _, var = job.partition(":")
    base = JOBS[jn]["fold"]

    def fn(ctx, f, fit_idx, val_idx, te_idx):
        import torch

        from ai_trader.research import nnx_study as ns
        from ai_trader.research.nne import prune as PR

        idx = np.concatenate([val_idx, te_idx])
        nv = len(val_idx)
        if jn.startswith("imp_"):  # an IMP round (e.g. imp_f0.3_rw200:r5): retrain the schedule up to that round
            cfgj = JOBS[jn]["config"]
            bt, ms = _imp_round_models(ctx, fit_idx, val_idx, cfgj["frac"], cfgj["rewind"], int(var[1:]))
            preds = [T.predict(m, bt, idx, keys=("q", "z")) for m, _ in ms]
            r = {"q": np.mean([p_["q"] for p_ in preds], 0), "preds": preds}
            info = []

            def make_random(bt_, i):
                torch.manual_seed(101 + i)
                m_ = M.MLPQ(bt_.n_in, (64, 32))
                PR.apply_masks(m_, ms[0][1])  # same (sparse) architecture as the seed-0 model
                return m_
        else:
            r, info = fit_seeds(ctx, base.make, fit_idx, val_idx, idx, bkw=base.bkw, cfg=base.cfg, keys=("q", "z"))
            bt = None

            def make_random(bt_, i):
                torch.manual_seed(101 + i)
                return base.make(bt_)
        q = r["q"]
        pu, _ = ns._probs(q.astype(float))
        Yv, Yt = ctx.Y[val_idx].astype(float), ctx.Y[te_idx].astype(float)
        pu_c = np.full((len(te_idx), 3), np.nan)
        base_rate = np.zeros(3)
        Yf = ctx.Y[fit_idx].astype(float)
        for k in range(3):
            okv = np.isfinite(Yv[:, k])
            iso = nx.Iso(pu[:nv][okv, k], (Yv[okv, k] > 0).astype(float))
            pu_c[:, k] = iso(pu[nv:, k])
            okf = np.isfinite(Yf[:, k])
            base_rate[k] = float(np.mean(Yf[okf, k] > 0))
        rng = np.random.default_rng(500 + f.k)
        samp = np.sort(rng.choice(len(te_idx), size=min(n_sample, len(te_idx)), replace=False))
        z_tr = r["preds"][0]["z"][nv:][samp]
        bt = bt or ctx.batcher(fit_idx, **(getattr(base, "bkw", None) or {}))
        z_rand = []
        for i in range(n_random):
            m = make_random(bt, i)
            z_rand.append(T.predict(m, bt, te_idx[samp], keys=("z",))["z"])
        y_up = np.where(np.isfinite(Yt), (Yt > 0).astype(np.int8), -1).astype(np.int8)
        np.savez_compressed(ck_dir(f"best_extra_{job.replace(':', '_')}") / f"extra_fold{f.k}.npz", pu=pu_c.astype(np.float32), y_up=y_up,
                            base=base_rate, day=ctx.day[te_idx], samp=samp, z_tr=z_tr.astype(np.float16),
                            z_rand=np.stack(z_rand).astype(np.float16), cell=ctx.cell[te_idx][samp].astype(np.int8),
                            sday=ctx.day[te_idx][samp])
        return {"q": q[nv:]}, {"seeds": info}
    return fn


def add_best_extra(job: str) -> str:
    jn = job.partition(":")[0]
    name = f"best_extra_{job.replace(':', '_')}"
    JOBS[name] = {"rowset": JOBS[jn]["rowset"], "kind": "reference", "arch": JOBS[jn]["arch"],
                  "config": {"of": job, "purpose": "H-NNE-14/16"}, "fold": fold_best_extra(job),
                  "needs_X": bool(JOBS[jn].get("needs_X"))}
    return name


# ------------------------------------------------------------------ H-NNE-8: distillation with nested teachers


class Student(M.nn.Module):
    """MLP 32-16 quantile student; with teacher quantiles in b['ext'] (n, 21) its loss is
    0.5 x pinball(y) + 0.5 x mean |q_student - q_teacher| (models.distill_loss)."""

    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.net = M.MLPQ(n_in, (32, 16))

    def forward(self, b: dict) -> dict:
        out = self.net(b)
        if "ext" in b and self.training is not None:
            taus = M.torch.as_tensor(np.asarray(nx.TAUS, dtype=np.float32))
            out["loss"] = M.distill_loss(out["q"], b["ext"].view(-1, 3, 7), b["y"], taus, alpha=0.5)
        return out


def fold_distill(teachers: list[str]):
    """Teacher = equal-weight quantile average of the teacher jobs. For the outer fold f, teacher targets on the student's
    fit / val rows (inside the other folds g) come from teachers trained without fold g and without fold f (purged around
    both), one seed each (compute; decided before outcomes). Student: 3 seeds, early stopping on the same loss."""
    def fn(ctx, f, fit_idx, val_idx, te_idx):
        global SEEDS
        need = np.concatenate([fit_idx, val_idx])
        qt = np.full((len(ctx.ti), 21), np.nan, dtype=np.float32)
        old = SEEDS
        SEEDS = (0,)
        try:
            for g in ctx.folds:
                if g.k == f.k:
                    continue
                tgt = need[g.test[need]]
                if not len(tgt):
                    continue
                tr = ctx.sub & f.train & ~g.test & V.purge_embargo(ctx.ts, g.test_lo, g.test_hi)
                fit_g, val_g = V.inner_val(ctx.ts, tr, g.test_lo)
                fi, vi = np.nonzero(fit_g)[0], np.nonzero(val_g)[0]
                qs_ = []
                for tj in teachers:  # "job" or "job:variant" (e.g. the 83%-sparse round 'r5' of an IMP schedule)
                    jn, _, var = tj.partition(":")
                    sp = JOBS[jn]
                    v, _ = sp["fold"](ctx, g, fi, vi, tgt)
                    q = v[var or sp.get("main_variant", "q")]
                    qs_.append(np.asarray(q, dtype=np.float32))
                qt[tgt] = np.mean(qs_, 0).reshape(len(tgt), 21)
                gc.collect()
        finally:
            SEEDS = old
        ok = np.isfinite(qt[need]).all(1)
        fit2 = fit_idx[ok[:len(fit_idx)]]
        val2 = val_idx[ok[len(fit_idx):]]
        qt = np.nan_to_num(qt)
        r, info = fit_seeds(ctx, lambda bt: Student(bt.n_in), fit2, val2, te_idx, bkw={"ext": qt})
        return {"q": r["q"]}, {"seeds": info, "teachers": teachers, "n_fit_with_teacher": int(len(fit2))}
    return fn


def add_distill(teachers: list[str]) -> str:
    JOBS["distill"] = {"rowset": "main", "kind": "trial", "arch": "distill_student_32_16", "hyp": "H-NNE-8",
                       "config": {"teachers": teachers, "alpha": 0.5}, "fold": fold_distill(teachers),
                       "needs_X": any(JOBS[t.partition(":")[0]].get("needs_X") for t in teachers)}
    return "distill"


def _late_jobs_from_file() -> None:
    """Late jobs (their definition depends on stage-A choices) are declared in data/research/nne/late_jobs.json."""
    p = ND.root() / "late_jobs.json"
    if not p.is_file():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("best"):
        add_best_extra(d["best"])
    if d.get("teachers"):
        add_distill(d["teachers"])


_late_jobs_from_file()


def _js(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def status() -> None:
    for j in JOBS:
        print(f"{j:28s} {folds_done(j)}/{K}")


if __name__ == "__main__":
    from ai_trader.research.nne.proc import no_power_throttling

    no_power_throttling()
    cmd = sys.argv[1]
    if cmd == "run":
        for j in sys.argv[2:]:
            print(json.dumps(run_job(j)), flush=True)
    elif cmd == "list":
        status()
    elif cmd == "log":
        for j in sys.argv[2:]:
            print(log_trial(j) is not None)
