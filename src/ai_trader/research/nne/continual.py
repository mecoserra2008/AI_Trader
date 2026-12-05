"""Train-and-discard, mechanism (c): continual training across time blocks with measured forgetting.

Blocks are consecutive in-sample time blocks (e.g. half-years 2021H2 .. 2026H1), each with its own purged fit / val / test
rows. The model trains on block 1, then block 2, ... (warm start), and after each stage is scored on every block's test
rows. R[i, j] = QS on block j's test rows after stage i. Forgetting of block j at stage i (j < i) = R[i, j] - min_{l<i}
R[l, j] (loss up = forgot); backward transfer = mean_j (R[last, j] - R[j, j]). Options: 'naive' (fine-tune only),
'replay' (reservoir buffer of past rows mixed into every epoch, Rolnick et al. 2019), 'ewc' (diagonal Fisher penalty,
Kirkpatrick et al. 2017). The comparison of interest is against the expanding-window refit (what NNX does), which never
forgets but weighs old data equally.
"""

from __future__ import annotations

import numpy as np

from ai_trader.ml import nnx as nx
from ai_trader.research.nne import train as T
from ai_trader.research.nne.models import torch


class Replay:
    """Reservoir sample (Vitter's algorithm R) of row indices seen so far."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.cap, self.n, self.seen = capacity, 0, 0
        self._buf = np.zeros(capacity, dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    @property
    def buf(self) -> np.ndarray:
        return self._buf[: self.n]

    def add(self, idx: np.ndarray) -> None:
        idx = np.asarray(idx, dtype=np.int64)
        k = min(self.cap - self.n, len(idx))
        self._buf[self.n:self.n + k] = idx[:k]
        self.n += k
        self.seen += k
        rest = idx[k:]
        if len(rest):
            seen = self.seen + np.arange(1, len(rest) + 1)
            j = (self.rng.random(len(rest)) * seen).astype(np.int64)
            for i, jj in zip(rest[j < self.cap], j[j < self.cap], strict=True):
                self._buf[jj] = i
            self.seen += len(rest)

    def sample(self, m: int) -> np.ndarray:
        if not self.n:
            return self.buf
        return self.rng.choice(self.buf, size=min(m, self.n), replace=False)


class EWC:
    """Elastic weight consolidation: lam / 2 * sum_i F_i (theta_i - theta*_i)^2, F = mean squared gradient of the pinball
    loss over `n_batches` batches of the finished block (diagonal empirical Fisher)."""

    def __init__(self, lam: float = 10.0) -> None:
        self.lam, self.terms = lam, []

    def consolidate(self, model, batcher, idx: np.ndarray, n_batches: int = 20, batch: int = 512, seed: int = 0) -> None:
        taus_t = torch.as_tensor(np.asarray(nx.TAUS, dtype=np.float32))
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        fis = {n: torch.zeros_like(p) for n, p in params.items()}
        rng = np.random.default_rng(seed)
        model.eval()
        for _ in range(n_batches):
            b = batcher.batch(rng.choice(idx, size=min(batch, len(idx)), replace=False))
            model.zero_grad()
            T.loss_of(model(b), b, taus_t, train=False).backward()
            for n, p in params.items():
                if p.grad is not None:
                    fis[n] += p.grad.detach() ** 2 / n_batches
        self.terms.append(({n: p.detach().clone() for n, p in params.items()}, fis))

    def penalty(self, model):
        if not self.terms:
            return 0.0
        params = dict(model.named_parameters())
        tot = 0.0
        for anchor, fis in self.terms:
            for n, a in anchor.items():
                tot = tot + (fis[n] * (params[n] - a) ** 2).sum()
        return self.lam / 2 * tot


def run(model, batcher, blocks: list[dict], *, mode: str = "naive", cfg: dict | None = None, replay_frac: float = 0.3,
        replay_cap: int = 50_000, ewc_lam: float = 10.0, seed: int = 0, max_batches: int | None = None) -> dict:
    """blocks: [{'fit': idx, 'val': idx, 'test': idx}, ...] in time order (purged by the caller)."""
    if mode not in ("naive", "replay", "ewc"):
        raise ValueError(mode)
    nb = len(blocks)
    R = np.full((nb, nb), np.nan)
    rep = Replay(replay_cap, seed) if mode == "replay" else None
    ewc = EWC(ewc_lam) if mode == "ewc" else None
    for i, blk in enumerate(blocks):
        fit_idx = blk["fit"]
        if rep is not None and i > 0:
            extra = rep.sample(int(replay_frac * len(fit_idx)))
            fit_idx = np.concatenate([fit_idx, extra])
        T.fit(model, batcher, fit_idx, blk["val"], seed=seed + i, cfg=cfg, penalty=ewc.penalty if ewc else None,
              max_batches=max_batches, init=(i == 0))
        if rep is not None:
            rep.add(blk["fit"])
        if ewc is not None:
            ewc.consolidate(model, batcher, blk["fit"], seed=seed + i)
        for j, bj in enumerate(blocks):
            q = T.predict(model, batcher, bj["test"])["q"]
            R[i, j] = float(np.nanmean(T.qs_rows(batcher.Y[bj["test"]].astype(float), q)))
    return {"R": R.tolist(), **forgetting(R)}


def forgetting(R: np.ndarray) -> dict:
    R = np.asarray(R, dtype=float)
    n = len(R)
    f = [R[-1, j] - np.nanmin(R[:n - 1, j]) for j in range(n - 1)] if n > 1 else []
    bwt = float(np.nanmean([R[-1, j] - R[j, j] for j in range(n - 1)])) if n > 1 else float("nan")
    return {"forgetting": float(np.nanmean(f)) if f else float("nan"), "bwt": bwt,
            "fwd_diag": [float(R[i, i]) for i in range(n)]}
