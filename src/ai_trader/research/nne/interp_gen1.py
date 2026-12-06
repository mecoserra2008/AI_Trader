"""NNE generation 1, interpretability of the best model (in-sample only): the 83%-sparse IMP network (imp_f0.3_rw200,
round 5), retrained on fold 4's training rows (seed 0), ablated unit by unit on 60,000 sampled rows of fold 4's test block.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.nne.interp_gen1

Outputs (data/research/nne/out/): unit_ablation.csv (layer, unit, surviving in-degree, overall cost, in-minus-out cost and
NW t per group, mean activation in / out), unit_ablation_summary.json (per group: the units with the largest specific
cost, with the activation check), sae_last_layer.json (SAE on the last hidden layer: FVU, L0, top lifts by group).
"""

from __future__ import annotations

import csv
import json

import numpy as np

from ai_trader.research.nne import data as ND
from ai_trader.research.nne import gen1 as G
from ai_trader.research.nne import interp as I


def main(fold: int = 4, n: int = 60_000) -> None:
    from ai_trader.research.nne.proc import no_power_throttling

    no_power_throttling()
    P = ND.load_insample()
    ctx_rows = ND.rows(P, sub=None)
    ti_all, ni_all = ctx_rows
    # groups need the full X: compute them for the sampled test rows before the context drops X
    folds_ts = P["ts"][ti_all]
    from ai_trader.research.nne import validity as V

    f = V.blocked_kfold(folds_ts, k=G.K)[fold]
    te = np.nonzero(f.test)[0]
    rng = np.random.default_rng(7)
    samp = np.sort(rng.choice(te, size=min(n, len(te)), replace=False))
    groups_all, keys = I.groups_from_panel(P, ti_all[samp], ni_all[samp])
    P_names = {"features": P["features"], "sector": P["sector"]}
    ctx = G.Ctx("main", P=P)
    assert np.array_equal(ctx.ti, ti_all)
    fit_idx, val_idx, _ = ctx.fold_sets(ctx.folds[fold])
    bt, ms = G._imp_round_models(ctx, fit_idx, val_idx, 0.3, 200, 5, seeds=(0,))
    m, masks = ms[0]
    X, Y, ts = bt.xs(samp), ctx.Y[samp].astype(float), ctx.ts[samp]
    deg = {0: masks["layers.0.weight"].sum(1).numpy(), 1: masks["layers.1.weight"].sum(1).numpy()}
    rows = []
    for layer in (0, 1):
        alive = [int(u) for u in np.nonzero(deg[layer] > 0)[0]]
        for r in I.unit_ablation(m, X, Y, ts, groups_all, layer=layer, units=alive):
            flat = {"layer": layer, "unit": r["unit"], "in_degree": int(deg[layer][r["unit"]]), "cost_all": r["cost_all"]}
            for g, v in r.items():
                if isinstance(v, dict):
                    flat.update({f"{g}_cost_in_minus_out": v["cost_in"] - v["cost_out"], f"{g}_t": v["t"],
                                 f"{g}_act_in": v["act_in"], f"{g}_act_out": v["act_out"]})
            rows.append(flat)
    out = G.out_dir()
    keys_ = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "unit_ablation.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys_)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    summ = {"dead_units": {str(L): int((deg[L] == 0).sum()) for L in (0, 1)},
            "alive_units": {str(L): int((deg[L] > 0).sum()) for L in (0, 1)}, "groups": {}}
    for g in groups_all:
        cand = [r for r in rows if f"{g}_t" in r and r[f"{g}_act_in"] > r[f"{g}_act_out"]]  # activation check
        top = sorted(cand, key=lambda r: -r[f"{g}_cost_in_minus_out"])[:3]
        summ["groups"][g] = [{"layer": r["layer"], "unit": r["unit"], "cost_in_minus_out": r[f"{g}_cost_in_minus_out"],
                              "t": r[f"{g}_t"], "act_in": r[f"{g}_act_in"], "act_out": r[f"{g}_act_out"]} for r in top]
    summ["top_overall"] = sorted(({"layer": r["layer"], "unit": r["unit"], "cost_all": r["cost_all"]} for r in rows),
                                 key=lambda r: -r["cost_all"])[:5]
    (out / "unit_ablation_summary.json").write_text(json.dumps(summ, indent=1, default=G._js), encoding="utf-8")
    acts = I.mlp_acts(m, X)[1]
    _, st, z = I.train_sae(acts, m=32, epochs=5)
    lift = I.feature_lift(z, groups_all)
    best = {g: sorted(((L.get(g, 0), L["feature"], L["freq"]) for L in lift if L["freq"] > 0.01), reverse=True)[:2]
            for g in groups_all}
    (out / "sae_last_layer.json").write_text(json.dumps({"sae": st, "top_lift_by_group": best}, indent=1, default=G._js),
                                             encoding="utf-8")
    from ai_trader.research import nnx_study as ns

    names = ns.input_names(P_names)
    m0 = masks["layers.0.weight"].numpy()  # (64 units, n_in)
    W0 = m.layers[0].weight.detach().numpy() * m0
    surv = [{"input": nm, "units_connected": int(m0[:, i].sum()), "abs_weight_sum": float(np.abs(W0[:, i]).sum())}
            for i, nm in enumerate(names)]
    surv.sort(key=lambda r: -r["abs_weight_sum"])
    with (out / "input_survival.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(surv[0]))
        w.writeheader()
        w.writerows(surv)
    print(json.dumps(summ["dead_units"]), json.dumps(summ["alive_units"]), flush=True)


if __name__ == "__main__":
    main()
