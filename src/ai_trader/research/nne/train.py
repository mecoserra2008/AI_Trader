"""NNE training loop and the purged k-fold driver.

fit(): AdamW on trainable parameters, mean pinball over the valid (horizon, tau) targets (NaN masked; NNX's pinball_t),
plus the model's auxiliary loss (KL, VICReg, load balance), per-member pinball for ensembles, or the model's own loss (JEPA).
Early stopping on the inner validation block (validity.inner_val), best iterate kept. Hooks: post_step(model) after each
optimiser step (pruning masks, EMA target update), penalty(model) added to the loss (EWC). Optional time and batch caps
(pilots only).

kfold(): for each purged blocked fold of the in-sample rows, fits the candidate and the two references on identical rows
(NNX-Q MLP 64-32 and the linear quantile model, the complexity budget), scores the test block, and logs the trial with
per-fold scores to the registry. Summary: relative QS difference in percent of the reference, and a Newey-West t (lag 5
days) on the daily mean differences over all test days (each day belongs to exactly one test fold).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from ai_trader.ml import nnx as nx
from ai_trader.research.nne import validity as V
from ai_trader.research.nne.models import LinQ, MLPQ, n_params, torch

CFG = {"lr": 1e-3, "weight_decay": 1e-2, "batch": 512, "max_epochs": 50, "patience": 5, "val_chunk": 8192}


@dataclass
class FitResult:
    state: dict
    best_val: float
    epochs: int
    best_epoch: int
    wall_s: float
    history: list = field(default_factory=list)
    batches: int = 0


def _taus():
    return torch.as_tensor(np.asarray(nx.TAUS, dtype=np.float32))


def loss_of(out: dict, b: dict, taus_t, train: bool = True):
    if "loss" in out:
        return out["loss"]
    if "q_members" in out and train:
        qm = out["q_members"]
        loss = sum(nx.pinball_t(b["y"], qm[:, k], taus_t) for k in range(qm.shape[1])) / qm.shape[1]
    else:
        loss = nx.pinball_t(b["y"], out["q"], taus_t)
    if train and "aux" in out and torch.is_tensor(out["aux"]) and out["aux"].requires_grad:
        loss = loss + out["aux"]
    return loss


def init_bias(model, Y: np.ndarray) -> None:
    """Set every quantile head's bias to the training quantiles (skip for pre-trained / frozen bases: fit(init=False))."""
    for m in model.modules():
        if hasattr(m, "init_bias"):
            m.init_bias(Y)


def _chunk(batcher, chunk: int) -> int:
    """Sequence batches are (n, L, Fs) plus per-step states: keep evaluation chunks small (memory cap)."""
    return min(chunk, 1024) if getattr(batcher, "L", 0) or getattr(batcher, "future", False) else min(chunk, 2048)


def evaluate_loss(model, batcher, idx: np.ndarray, chunk: int = 8192) -> float:
    taus_t = _taus()
    chunk = _chunk(batcher, chunk)
    if getattr(model, "k", 0) > 8:  # TabM with many members: (chunk, k, width) activations (memory)
        chunk = min(chunk, 512)
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            j = idx[i:i + chunk]
            b = batcher.batch(j)
            out = model(b)
            tot += float(loss_of(out, b, taus_t, train=False)) * len(j)
            cnt += len(j)
    return tot / max(cnt, 1)


def fit(model, batcher, fit_idx: np.ndarray, val_idx: np.ndarray, *, seed: int = 0, cfg: dict | None = None, post_step=None,
        penalty=None, time_budget_s: float | None = None, max_batches: int | None = None, init: bool = True,
        restore_best: bool = True) -> FitResult:
    c = {**CFG, **(cfg or {})}
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    if init:
        init_bias(model, batcher.Y[fit_idx])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["weight_decay"])
    taus_t = _taus()
    t0 = time.time()
    best = evaluate_loss(model, batcher, val_idx, c["val_chunk"])
    best_state, best_ep, bad, hist, nb = copy.deepcopy(model.state_dict()), 0, 0, [best], 0
    ep = 0
    for ep in range(1, c["max_epochs"] + 1):
        model.train()
        perm = g.permutation(fit_idx)
        stop = False
        for i in range(0, len(perm), c["batch"]):
            b = batcher.batch(perm[i:i + c["batch"]])
            opt.zero_grad()
            loss = loss_of(model(b), b, taus_t)
            if penalty is not None:
                loss = loss + penalty(model)
            loss.backward()
            opt.step()
            if post_step is not None:
                post_step(model)
            nb += 1
            if (max_batches and nb >= max_batches) or (time_budget_s and time.time() - t0 > time_budget_s):
                stop = True
                break
        v = evaluate_loss(model, batcher, val_idx, c["val_chunk"])
        hist.append(v)
        if v < best - 1e-7:
            best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
        if stop or bad >= c["patience"]:
            break
    if restore_best:
        model.load_state_dict(best_state)
    else:
        best_state = copy.deepcopy(model.state_dict())
    return FitResult({k: v.clone() for k, v in best_state.items()}, best, ep, best_ep, time.time() - t0, hist, nb)


def predict(model, batcher, idx: np.ndarray, chunk: int = 8192, keys=("q",)) -> dict:
    chunk = _chunk(batcher, chunk)
    if getattr(model, "k", 0) > 8:
        chunk = min(chunk, 512)
    model.eval()
    out = {k: [] for k in keys}
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            o = model(batcher.batch(idx[i:i + chunk]))
            for k in keys:
                out[k].append(o[k].numpy().astype(np.float32))
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in out.items()}


def qs_rows(Y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(n, 3) per-row, per-horizon QS (NaN where the label is missing)."""
    out = np.full(Y.shape, np.nan)
    for k in range(Y.shape[1]):
        ok = np.isfinite(Y[:, k])
        out[ok, k] = nx.qs(Y[ok, k], q[ok, k])
    return out


def daily_diff(ts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-UTC-day means of a - b over rows where both are finite (clusters by time)."""
    ok = np.isfinite(a) & np.isfinite(b)
    return nx.per_day(a[ok] - b[ok], (ts[ok] // V.DAY))


def summarize(ts: np.ndarray, q_c: np.ndarray, refs: dict, Y: np.ndarray) -> dict:
    """Relative QS differences (percent of the reference) and NW t per horizon and pooled over horizons."""
    qc = qs_rows(Y, q_c)
    out = {"qs": {f"h{h}": float(np.nanmean(qc[:, k])) for k, h in enumerate(V.H)}}
    for name, qr in refs.items():
        qrr = qs_rows(Y, qr)
        d = {}
        for k, h in enumerate(V.H):
            _, dd = daily_diff(ts, qc[:, k], qrr[:, k])
            r = nx.nw(dd, lag=5)
            d[f"h{h}"] = {"rel_pct": 100 * float(np.nanmean(qc[:, k] - qrr[:, k]) / np.nanmean(qrr[:, k])), "t": r["t"],
                          "p_lt": r["p_lt"], "days": r["n"]}
        pooled_c, pooled_r = np.nanmean(qc, 1), np.nanmean(qrr, 1)
        _, dd = daily_diff(ts, pooled_c, pooled_r)
        r = nx.nw(dd, lag=5)
        d["pooled"] = {"rel_pct": 100 * float(np.nanmean(pooled_c - pooled_r) / np.nanmean(pooled_r)), "t": r["t"],
                       "p_lt": r["p_lt"], "days": r["n"]}
        out[name] = d
    return out


def kfold(make_model, P: dict, ti: np.ndarray, ni: np.ndarray, *, arch: str, config: dict, registry=None, generation: int = 0,
          kind: str = "pilot", k: int = 5, seed: int = 0, cfg: dict | None = None, batcher_kw: dict | None = None,
          ref_hidden=(64, 32), refs: bool = True, time_budget_s: float | None = None, max_batches: int | None = None,
          note: str = "") -> dict:
    """Purged blocked k-fold of a candidate vs NNX-Q and the linear quantile model on identical in-sample rows."""
    from ai_trader.research.nne.data import Batcher

    ts = P["ts"][ti]
    V.assert_insample(ts, V.MAX_H)
    folds = V.blocked_kfold(ts, k=k)
    allq = {"cand": np.full((len(ti), 3, 7), np.nan), "nnxq": np.full((len(ti), 3, 7), np.nan), "linq": np.full((len(ti), 3, 7), np.nan)}
    frows, t0, npar = [], time.time(), None
    status = "ok"
    try:
        for f in folds:
            fit_m, val_m = V.inner_val(ts, f.train, f.test_lo)
            fit_idx, val_idx, te_idx = np.nonzero(fit_m)[0], np.nonzero(val_m)[0], np.nonzero(f.test)[0]
            bt = Batcher(P, ti, ni, fit_idx, **(batcher_kw or {}))
            m = make_model(bt)
            npar = n_params(m)
            r = fit(m, bt, fit_idx, val_idx, seed=seed, cfg=cfg, time_budget_s=time_budget_s, max_batches=max_batches)
            allq["cand"][te_idx] = predict(m, bt, te_idx)["q"]
            row = {"fold": f.k, "segment": "llm_in_sample", "n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)),
                   "n_test": int(len(te_idx)), "epochs": r.epochs, "best_epoch": r.best_epoch, "val": r.best_val,
                   "wall_s": round(r.wall_s, 1)}
            if refs:
                for name, mk in (("nnxq", lambda: MLPQ(bt.n_in, ref_hidden)), ("linq", lambda: LinQ(bt.n_in))):
                    mr = mk()
                    fit(mr, bt, fit_idx, val_idx, seed=seed, cfg=cfg, time_budget_s=time_budget_s, max_batches=max_batches)
                    allq[name][te_idx] = predict(mr, bt, te_idx)["q"]
            Y = bt.Y[te_idx].astype(float)
            row["qs_cand"] = float(np.nanmean(qs_rows(Y, allq["cand"][te_idx])))
            for name in ("nnxq", "linq") if refs else ():
                row[f"qs_{name}"] = float(np.nanmean(qs_rows(Y, allq[name][te_idx])))
            frows.append(row)
            del bt
    except Exception as e:  # failures are trials too
        status = "failed"
        note = f"{note} | {type(e).__name__}: {e}"[:500]
    Y = P["Z"][ti, ni].astype(float)
    cv = summarize(ts, allq["cand"], {k_: allq[k_] for k_ in ("nnxq", "linq")} if refs else {}, Y) if status == "ok" else {}
    if status == "ok" and refs:
        cv["t"] = cv["nnxq"]["pooled"]["t"]
        cv["p_budget_iut"] = V.budget_iut(cv["nnxq"]["pooled"]["p_lt"], cv["linq"]["pooled"]["p_lt"])
    dh = V.data_hash(ts, ni, meta={"n": len(ti)})
    row = None
    if registry is not None:
        row = registry.log(generation=generation, kind=kind, arch=arch, config=config, data_hash=dh, seed=seed, folds=frows,
                           status=status, params=npar, wall_s=round(time.time() - t0, 1), cv=cv, note=note)
    return {"folds": frows, "cv": cv, "status": status, "note": note, "params": npar, "registry_row": row}
