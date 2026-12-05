"""Train-and-discard, mechanism (a): iterative magnitude pruning with weight rewinding (lottery tickets).

Frankle & Carbin 2019 (arXiv 1803.03635); rewinding to an early iterate, Frankle, Dziugaite, Roy & Carbin 2020
(arXiv 1912.05671). Round r: train to convergence -> prune the fraction `frac` of the surviving hidden weights with the
smallest |w| (global, across layers; quantile heads and biases are never pruned) -> rewind the survivors to their values
after `rewind_batches` optimiser steps of the first run -> retrain with the mask enforced after every step. Each round is
scored by a callback (purged k-fold on llm_in_sample in generation 1), so the curve "sparsity -> CV score" is the result.
"""

from __future__ import annotations

import copy

import numpy as np

from ai_trader.research.nne.models import torch


def prunable(model) -> dict:
    """name -> weight parameter of every Linear-like 2-D weight outside the quantile heads."""
    out = {}
    for name, p in model.named_parameters():
        if p.dim() == 2 and p.requires_grad and "head" not in name and "experts" not in name and "heads" not in name:
            out[name] = p
    return out


def init_masks(model) -> dict:
    return {n: torch.ones_like(p, dtype=torch.bool) for n, p in prunable(model).items()}


def apply_masks(model, masks: dict) -> None:
    with torch.no_grad():
        params = dict(model.named_parameters())
        for n, m in masks.items():
            params[n].mul_(m)


def global_magnitude(model, masks: dict, frac: float) -> dict:
    """Prune `frac` of the currently surviving weights with the smallest magnitude (one global threshold)."""
    params = dict(model.named_parameters())
    alive = torch.cat([params[n].detach().abs()[m].flatten() for n, m in masks.items()])
    k = int(round(frac * alive.numel()))
    if k < 1:
        return masks
    thr = torch.kthvalue(alive, k).values
    return {n: m & (params[n].detach().abs() > thr) for n, m in masks.items()}


def sparsity(masks: dict) -> float:
    tot = sum(m.numel() for m in masks.values())
    return 1.0 - sum(int(m.sum()) for m in masks.values()) / max(tot, 1)


def imp_rewind(make_model, train_fn, score_fn, *, rounds: int = 5, frac: float = 0.3, rewind_batches: int = 200,
               seed: int = 0) -> list[dict]:
    """Iterative magnitude pruning with rewinding.

    make_model() -> fresh model; train_fn(model, post_step, max_batches) -> FitResult (trains in place, keeps the best
    iterate); score_fn(model) -> dict of scores (in-sample CV only). Returns one row per round (round 0 = dense)."""
    torch.manual_seed(seed)
    model = make_model()
    init_state = copy.deepcopy(model.state_dict())
    masks = init_masks(model)
    # early iterate for rewinding
    train_fn(model, None, rewind_batches)
    rewind_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(init_state)
    hist = []
    for r in range(rounds + 1):
        if r > 0:
            masks = global_magnitude(model, masks, frac)
            model.load_state_dict(rewind_state)
            apply_masks(model, masks)
        res = train_fn(model, (lambda m, mk=masks: apply_masks(m, mk)) if r > 0 else None, None)
        if r > 0:
            apply_masks(model, masks)
        row = {"round": r, "sparsity": sparsity(masks) if r > 0 else 0.0, "epochs": res.epochs, "val": res.best_val,
               **score_fn(model)}
        row["alive_per_layer"] = {n: int(m.sum()) for n, m in masks.items()}
        hist.append(row)
    return hist


def random_reinit_control(make_model, masks: dict, train_fn, score_fn, seed: int = 1) -> dict:
    """Control for a ticket: same mask, fresh random initialisation (Frankle & Carbin's random-reinit baseline)."""
    torch.manual_seed(seed)
    m = make_model()
    apply_masks(m, masks)
    res = train_fn(m, lambda mm: apply_masks(mm, masks), None)
    return {"val": res.best_val, **score_fn(m), "sparsity": sparsity(masks)}


def unit_survival(masks: dict) -> dict:
    """Surviving in-degree per unit (rows of each weight): units with zero in-degree are discarded neurons."""
    return {n: np.asarray(m.sum(1)).tolist() for n, m in masks.items()}
