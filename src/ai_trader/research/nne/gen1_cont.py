"""H-NNE-5: continual training across half-year blocks vs the expanding-window refit (NNE generation 1, stage A).

    PYTHONIOENCODING=utf-8 uv run python scripts/ops/governor.py run --mb 1000 --slots light --threads 2 --name nne -- \
        uv run python -m ai_trader.research.nne.gen1_cont run

Blocks: 2021-05-25 .. 2021-12-31 (2021H2 incl. the first weeks), 2022H1, ..., 2026H1 (10 blocks, llm_in_sample only).
Test block b (2022H1 .. 2026H1): every complete row of the block. Training rows: the 1/3 subsample, purged + embargoed
(t + 48 h <= start of the next / test block). Inner validation: the last 15% of the training days before the test block.
Candidates (3 seeds each, quantiles averaged): continual NNX-Q (warm start block by block) in mode 'replay' (reservoir buffer
of past blocks' fit rows, 30% of the block's rows added each block) or 'ewc' (lambda 10); after training on blocks <= b-1
it predicts block b. References: NNX-Q and LinQ refitted from scratch on all training rows before b (expanding).
Mode chosen on test blocks 2022H1 .. 2023H2 by mean QS; the IUT test uses the test days of 2024H1 .. 2026H1.
Description: forgetting matrix R[i, j] (seed 0, both modes) = mean QS on block j's rows after training stage i.
Checkpoint per (stage) under data/research/nne/cache/gen1/cont/.
"""

from __future__ import annotations

import copy
import gc
import json
import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.nne import continual as CO
from ai_trader.research.nne import gen1 as G
from ai_trader.research.nne import models as M
from ai_trader.research.nne import train as T
from ai_trader.research.nne import validity as V
from ai_trader.research.nne.registry import Registry

MODES = ("replay", "ewc")
SEL_TEST = 4  # test blocks 1..4 (2022H1..2023H2) choose the mode; 5..9 are the test


def edges() -> list[int]:
    e = [datetime(2021, 1, 1, tzinfo=UTC)] + [datetime(y, m, 1, tzinfo=UTC) for y in range(2022, 2027) for m in (1, 7)]
    return [int(x.timestamp() * 1e6) for x in e[:-1]] + [V.CUT]  # last edge = cutoff (2026-07-01)


def blocks(ctx) -> list[dict]:
    E = edges()
    out = []
    for j in range(len(E) - 1):
        lo, hi = E[j], E[j + 1]
        rows = (ctx.ts >= lo) & (ctx.ts < hi)
        tr = rows & ctx.sub & (ctx.ts + 2 * V.MAX_H * V.HOUR <= hi)
        fit, val = V.inner_val(ctx.ts, tr, hi)
        out.append({"lo": lo, "hi": hi, "all": np.nonzero(rows)[0], "fit": np.nonzero(fit)[0], "val": np.nonzero(val)[0]})
    return out


def _pred(m, bt, idx):
    return T.predict(m, bt, idx)["q"]


def run() -> None:
    ctx = G.Ctx("main", keep_X=False)
    B = blocks(ctx)
    nb = len(B)
    ck = G.ck_dir("cont")
    # one Batcher for everything: standardisation from block 1's fit rows (continual models never see later statistics
    # before training on them is the honest variant, but the standardiser must be fixed for warm starts; block-1 stats)
    bt = ctx.batcher(B[0]["fit"])
    cfg = dict(G.TRAIN)
    # ---- continual runs
    for mode in MODES:
        for s in G.SEEDS:
            p = ck / f"{mode}_s{s}.npz"
            if p.is_file():
                continue
            import torch

            torch.manual_seed(s)
            m = M.MLPQ(bt.n_in, (64, 32))
            rep = CO.Replay(200_000, s) if mode == "replay" else None
            ewc = CO.EWC(10.0) if mode == "ewc" else None
            preds = {}
            R = np.full((nb, nb), np.nan)
            for i in range(nb - 1):
                fit = B[i]["fit"]
                if rep is not None and i > 0:
                    fit = np.concatenate([fit, rep.sample(int(0.3 * len(B[i]["fit"])))])
                T.fit(m, bt, fit, B[i]["val"], seed=s * 100 + i, cfg=cfg, penalty=ewc.penalty if ewc else None, init=(i == 0))
                if rep is not None:
                    rep.add(B[i]["fit"])
                if ewc is not None:
                    ewc.consolidate(m, bt, B[i]["fit"], seed=s)
                preds[i + 1] = _pred(m, bt, B[i + 1]["all"]).astype(np.float32)
                if s == 0:
                    for j in range(nb):
                        q = _pred(m, bt, B[j]["all"])
                        R[i, j] = float(np.nanmean(T.qs_rows(ctx.Y[B[j]["all"]].astype(float), q)))
                gc.collect()
            np.savez(p, R=R, **{f"b{b}": q for b, q in preds.items()})
            print(json.dumps({"mode": mode, "seed": s}), flush=True)
    # ---- expanding references
    for b in range(1, nb):
        p = ck / f"exp_b{b}.npz"
        if p.is_file():
            continue
        lo = B[b]["lo"]
        tr = ctx.sub & (ctx.ts + 2 * V.MAX_H * V.HOUR <= lo)
        fit, val = V.inner_val(ctx.ts, tr, lo)
        fit_idx, val_idx = np.nonzero(fit)[0], np.nonzero(val)[0]
        out = {}
        for name, mk in (("nnxq", lambda b_: M.MLPQ(b_.n_in, (64, 32))), ("linq", lambda b_: M.LinQ(b_.n_in))):
            r, _ = G.fit_seeds(ctx, mk, fit_idx, val_idx, B[b]["all"])
            out[name] = r["q"].astype(np.float32)
        np.savez(p, **out)
        print(json.dumps({"exp_block": b}), flush=True)
        gc.collect()
    # ---- sums per variant (fold = test block)
    sums = {}
    for b in range(1, nb):
        idx = B[b]["all"]
        e = np.load(ck / f"exp_b{b}.npz")
        var = {"ref_nnxq": e["nnxq"], "ref_linq": e["linq"]}
        for mode in MODES:
            var[mode] = np.mean([np.load(ck / f"{mode}_s{s}.npz")[f"b{b}"] for s in G.SEEDS], 0)
        sums[b] = {v: G.day_cell_sums(q, ctx.Y[idx], ctx.day[idx], ctx.cell[idx]) for v, q in var.items()}
    R = {mode: np.load(ck / f"{mode}_s0.npz")["R"].tolist() for mode in MODES}
    np.savez(ck / "sums.npz", **{f"{b}|{v}|{k}": a for b, d in sums.items() for v, dd in d.items() for k, a in dd.items()})
    (ck / "R.json").write_text(json.dumps(R), encoding="utf-8")
    _log(ctx)


def load_sums() -> dict:
    d = np.load(G.ck_dir("cont") / "sums.npz")
    out: dict = {}
    for name in d.files:
        b, v, k = name.split("|")
        out.setdefault(v, {}).setdefault(k, []).append((int(b), d[name]))
    return {v: {k: np.concatenate([a for _, a in sorted(lst, key=lambda x: x[0])]) for k, lst in dd.items()}
            for v, dd in out.items()}


def _sel_days(lo_block: int, hi_block: int):
    E = edges()
    lo, hi = E[lo_block] // V.DAY, E[hi_block + 1] // V.DAY
    return lambda day: (day >= lo) & (day < hi)


def _log(ctx) -> None:
    reg = Registry()
    if any(r.get("config", {}).get("job", "").startswith("cont_") for r in reg.rows() if r["generation"] == G.GEN):
        return
    S = load_sums()
    test = _sel_days(5, 9)
    for mode in MODES:
        pn = G.paired(S[mode], S["ref_nnxq"], days_sel=test)
        pl_ = G.paired(S[mode], S["ref_linq"], days_sel=test)
        cv = {"qs_sel": _mq(S[mode], _sel_days(1, 4)), "qs_test": _mq(S[mode], test), "vs_nnxq": pn, "vs_linq": pl_,
              "t_nnxq": pn["t"], "t_linq": pl_["t"], "t_improve": float(min(-pn["t"], -pl_["t"])),
              "p_iut": V.budget_iut(pn["p_lt"], pl_["p_lt"])}
        reg.log(generation=G.GEN, kind="trial", arch="continual_mlpq", config={"job": f"cont_{mode}", "mode": mode},
                data_hash=ctx.hash, seed=0, folds=[{"segment": "llm_in_sample", "test_blocks": "2022H1..2026H1"}], cv=cv,
                note="H-NNE-5")


def _mq(s: dict, sel) -> float:
    day = s["key"] // 10
    m = sel(day)
    return float(s["sp"][m].sum() / s["np"][m].sum())


def stage_a() -> dict:
    S = load_sums()
    sel, test = _sel_days(1, 4), _sel_days(5, 9)
    qs_sel = {m: _mq(S[m], sel) for m in MODES}
    mode = min(qs_sel, key=qs_sel.get)
    pn = G.paired(S[mode], S["ref_nnxq"], days_sel=test)
    pl_ = G.paired(S[mode], S["ref_linq"], days_sel=test)
    t_imp = float(min(-pn["t"], -pl_["t"]))
    from ai_trader.research.nne.stage_a import deflation

    R = json.loads((G.ck_dir("cont") / "R.json").read_text(encoding="utf-8"))
    forg = {m: CO.forgetting(np.array(R[m], dtype=float)[:-1]) for m in MODES}
    return {"chosen": mode, "qs_sel": qs_sel, "qs_test": {v: _mq(S[v], test) for v in S}, "vs_nnxq": pn, "vs_linq": pl_,
            "p": V.budget_iut(pn["p_lt"], pl_["p_lt"]), "p_contra": pn["p_gt"], "t_improve": t_imp,
            "deflation": deflation(t_imp), "forgetting_seed0": forg, "R_seed0": R}


if __name__ == "__main__":
    from ai_trader.research.nne.proc import no_power_throttling

    no_power_throttling()
    if sys.argv[1] == "run":
        run()
