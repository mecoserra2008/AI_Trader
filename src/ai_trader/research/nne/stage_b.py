"""NNE generation 1, stage B: the one registered clean_holdout read per hypothesis that passed stage A.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.nne.stage_b build            # full panel (resumable passes)
    ... stage_b confirm <hyp> <job> [<ref_nnxq_job> <ref_linq_job>]                           # one read, sealed result
    ... stage_b stream                                                                        # LORD++ in registration order

Confirm: the chosen config and both references are refitted ONCE on all llm_in_sample training rows (the 1/3 subsample,
t + 24 h <= 2026-07-01; early stopping on the last 15% of training days, purged), frozen, and scored on every complete
clean_holdout row (t >= 2026-07-01, label of horizon h closed by the 2026-12-04 22:40 snapshot). No holdout row is used for
training. The daily paired statistic and its one-sided p are written to data/research/nne/sealed/confirm_<hyp>.json, which
is refused if it already exists (one read). Hypotheses that did not pass stage A enter the LORD++ stream with p = 1.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.research.nne import data as ND
from ai_trader.research.nne import gen1 as G
from ai_trader.research.nne import validity as V


def build() -> None:
    from ai_trader.research import nnx_data as D

    with ND.nne_cache():
        D.build()


def load_full() -> dict:
    """Full panel (in-sample + clean_holdout) with X cast to float16 like the stage-1 in-sample file (memory)."""
    d = np.load(ND.cache() / "panel.npz", allow_pickle=False)
    P = {}
    for k in d.files:
        if k in ("B", "lfac", "spec"):
            continue
        P[k] = d[k].astype(np.float16) if k == "X" else d[k]
    return P


def _confirm_ctx(rowset: str, keep_X: bool):
    P = load_full()
    ctx = G.Ctx(rowset, P=P, keep_X=keep_X)
    ins = V.insample_mask(ctx.ts, V.MAX_H)
    ho = ctx.ts >= V.CUT
    tr = ins & ctx.sub
    fit, val = V.inner_val(ctx.ts, tr, V.CUT)
    f = V.Fold(99, tr, ho, int(ctx.ts[ho].min()), int(ctx.ts[ho].max()))
    return ctx, f, np.nonzero(fit)[0], np.nonzero(val)[0], np.nonzero(ho)[0]


def confirm_h2(job: str = "imp_f0.3_rw200") -> dict:
    """H-NNE-2 one read: the IMP schedule refitted on all in-sample training rows (3 seeds); round 5 (83% sparse) vs the
    dense round 0 on clean_holdout, non-inferiority (r5 - 1.001 x r0) < 0, NW lag 5 one-sided. H-NNE-3 is not read (stage A
    failed), so its re-initialised control is not used."""
    out_p = G.sealed_dir() / "confirm_H-NNE-2.json"
    if out_p.exists():
        raise V.HoldoutSealed("H-NNE-2 was already read once")
    ctx, f, fit_idx, val_idx, te_idx = _confirm_ctx("main", keep_X=False)
    v, meta = G.JOBS[job]["fold"](ctx, f, fit_idx, val_idx, te_idx)
    S = {k: G.day_cell_sums(np.asarray(v[k]), ctx.Y[te_idx], ctx.day[te_idx], ctx.cell[te_idx]) for k in ("r0", "r5")}
    ni = G.paired(S["r5"], S["r0"], scale_r=1.001)
    res = {"hyp": "H-NNE-2", "job": job, "qs_r5": G.mean_qs(S["r5"]), "qs_r0": G.mean_qs(S["r0"]),
           "rel_r5_vs_r0_pct": 100 * (G.mean_qs(S["r5"]) / G.mean_qs(S["r0"]) - 1), "noninf": ni, "p": ni["p_lt"],
           "p_contra": ni["p_gt"], "sparsity": meta["sparsity"], "n_fit": int(len(fit_idx)), "n_holdout_rows": int(len(te_idx)),
           "by_h": {f"h{h}": G.paired(S["r5"], S["r0"], str(k), scale_r=1.001) for k, h in enumerate(V.H)}}
    out_p.write_text(json.dumps(res, indent=1, default=G._js), encoding="utf-8")
    return res


def confirm(hyp: str, job: str, refs: tuple[str, str] | None = None) -> dict:
    out_p = G.sealed_dir() / f"confirm_{hyp}.json"
    if out_p.exists():
        raise V.HoldoutSealed(f"{hyp} was already read once ({out_p})")
    spec = G.JOBS[job]
    rowset = spec["rowset"]
    refs = refs or (G.REFS[rowset]["nnxq"], G.REFS[rowset]["linq"])
    ctx, f, fit_idx, val_idx, te_idx = _confirm_ctx(rowset, keep_X=bool(spec.get("needs_X")))
    sums = {}
    for name, j in (("cand", job), ("nnxq", refs[0]), ("linq", refs[1])):
        v, _ = G.JOBS[j]["fold"](ctx, f, fit_idx, val_idx, te_idx)
        q = v[G.JOBS[j].get("main_variant", "q")]
        sums[name] = G.day_cell_sums(np.asarray(q), ctx.Y[te_idx], ctx.day[te_idx], ctx.cell[te_idx])
    which = spec.get("pool", "p")
    pn, pl_ = G.paired(sums["cand"], sums["nnxq"], which), G.paired(sums["cand"], sums["linq"], which)
    res = {"hyp": hyp, "job": job, "refs": refs, "which": which, "qs": {k: G.mean_qs(s, which) for k, s in sums.items()},
           "vs_nnxq": pn, "vs_linq": pl_, "p": V.budget_iut(pn["p_lt"], pl_["p_lt"]), "p_contra": pn["p_gt"],
           "n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)), "n_holdout_rows": int(len(te_idx)),
           "by_h": {f"h{h}": {"vs_nnxq": G.paired(sums["cand"], sums["nnxq"], str(k)),
                              "vs_linq": G.paired(sums["cand"], sums["linq"], str(k))} for k, h in enumerate(V.H)}}
    out_p.write_text(json.dumps(res, indent=1, default=G._js), encoding="utf-8")
    return res


def confirm_best(best: str = "imp_f0.3_rw200:r5") -> dict:
    """H-NNE-14 and H-NNE-16 one read each: the best gen-1 model (stage-A CV) refitted on all in-sample training rows (the
    same procedure as its stage-A fold, 3 seeds), P(z_h > 0) isotonic-calibrated on the last 15% of in-sample training days,
    training base rate; activations of the seed-0 model and of 5 random-init networks of the same (masked) architecture on
    10,000 sampled clean_holdout rows. Statistics exactly as in stage A (stage_a.h14 / h16) on the holdout rows."""
    from ai_trader.research.nne import stage_a as A

    outs = {h: G.sealed_dir() / f"confirm_{h}.json" for h in ("H-NNE-14", "H-NNE-16")}
    if any(p_.exists() for p_ in outs.values()):
        raise V.HoldoutSealed("H-NNE-14 / H-NNE-16 were already read once")
    ctx, f, fit_idx, val_idx, te_idx = _confirm_ctx("main", keep_X=False)
    name = G.add_best_extra(best)
    G.JOBS[name]["fold"](ctx, f, fit_idx, val_idx, te_idx)  # writes extra_fold99.npz (sealed use only)
    src = G.ck_dir(name) / "extra_fold99.npz"
    hold = G.sealed_dir() / "extra_holdout.npz"
    src.replace(hold)
    orig = A._extra_parts
    A._extra_parts = lambda b: [np.load(hold)]
    try:
        r14, r16 = A.h14(best), A.h16(best)
    finally:
        A._extra_parts = orig
    for h, r in (("H-NNE-14", r14), ("H-NNE-16", r16)):
        r.update({"n_fit": int(len(fit_idx)), "n_holdout_rows": int(len(te_idx))})
        outs[h].write_text(json.dumps(r, indent=1, default=G._js), encoding="utf-8")
    hold.unlink()
    return {"H-NNE-14": r14, "H-NNE-16": r16}


def stream(stage_a_pass: dict[str, bool]) -> list[dict]:
    """Feed the LORD++ stream in registration order: confirm p where read, else p = 1."""
    s = V.FDRStream(G.sealed_dir() / "fdr_stream.jsonl", q=0.05)
    evs = []
    while (h := s.next_untested()) is not None:
        p_ = G.sealed_dir() / f"confirm_{h}.json"
        p = json.loads(p_.read_text(encoding="utf-8"))["p"] if (stage_a_pass.get(h) and p_.is_file()) else 1.0
        evs.append(s.test(h, float(p)))
    return evs


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "confirm_best":
        from ai_trader.research.nne.proc import no_power_throttling

        no_power_throttling()
        print(json.dumps(confirm_best(), indent=1, default=G._js)[:4000])
    elif sys.argv[1] == "confirm_h2":
        from ai_trader.research.nne.proc import no_power_throttling

        no_power_throttling()
        print(json.dumps(confirm_h2(), indent=1, default=G._js)[:3000])
    elif sys.argv[1] == "confirm":
        refs = tuple(sys.argv[4:6]) if len(sys.argv) >= 6 else None
        print(json.dumps(confirm(sys.argv[2], sys.argv[3], refs), indent=1, default=G._js)[:3000])
