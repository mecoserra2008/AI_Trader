"""Monotone discrete-time first-passage (hazard) head: touch probabilities monotone in distance and in time BY CONSTRUCTION.

Representation. Time after the origin is cut into disjoint intervals I_j = (t_{j-1}, t_j], j = 1..J (hourly tier:
t = 1, 2, 4, 8, 12, 24 h; fine tier adds t_0' = 15 min). For a level at distance d >= 0 (log units divided by the desk's
1-hour sigma, so the scale is common to every interval) on side s (up / down), the integrated hazard of interval j is

    lambda_{s,j}(d) = Delta_j * exp(alpha_{s,j}) * exp(- sum_m softplus(beta_{s,j,m}) * phi_m(d)),     phi_m increasing in d

and the touch probability by t_J is  P_s(d, t_J) = 1 - exp(- sum_{j <= J} lambda_{s,j}(d)).
 - monotone in t: the cumulative hazard only adds non-negative terms, so nested windows (t, t + 15m] in (t, t + 1h] in
   (t, t + 4h] in (t, t + 24h] are consistent; each interval's hazard is counted once, which is the "accounting for the
   intersection" of the overlapping windows;
 - monotone in d: every softplus weight is >= 0 and every phi_m is increasing, so each lambda_{s,j} decreases in d;
 - continuous paths: the first-passage time of a farther level is >= that of a nearer one; the construction never asks
   for anything inconsistent with that.
alpha and beta are outputs of a trunk (one linear map for the linear benchmark, a network for S2). Interval-censored
likelihood: an observation "first passage in interval e" contributes log(S_{e-1} - S_e), "not by t_J" contributes log S_J,
with S_j = exp(-Lambda_j); a plain "touched by t_h" label contributes the Bernoulli log likelihood of 1 - S_h.
The structural-level step (S4) multiplies lambda by exp(g(level features)) -- a "magnet" term that may deliberately break
monotonicity across level types while keeping it in time.
"""

from __future__ import annotations

import numpy as np

KNOTS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0)  # in 1-hour-sigma units
WIDTH = 0.35


def basis_np(d: np.ndarray) -> np.ndarray:
    """phi(d): [d, softplus((d - knot) / w) * w ...], all increasing in d. Shape (..., M)."""
    d = np.asarray(d, dtype=float)[..., None]
    kn = np.asarray(KNOTS)
    sp = np.logaddexp(0.0, (d - kn) / WIDTH) * WIDTH
    return np.concatenate([d, sp], axis=-1)


def softplus_np(x):
    return np.logaddexp(0.0, x)


def touch_prob_np(alpha: np.ndarray, beta: np.ndarray, d: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """alpha (..., J), beta (..., J, M), d (..., L) -> P (..., L, J) cumulative touch probability by each interval end."""
    phi = basis_np(d)  # (..., L, M)
    w = softplus_np(beta)  # (..., J, M)
    lam = np.exp(alpha[..., None, :] - np.einsum("...lm,...jm->...lj", phi, w)) * dt  # (..., L, J)
    return 1.0 - np.exp(-np.cumsum(lam, axis=-1))


def torch_head():
    """Torch module factory (imported lazily: the project venv has torch, the tests import it only when available)."""
    import torch
    from torch import nn

    class MonotoneHazardHead(nn.Module):
        """(B, F) trunk output -> alpha (B, S, J), beta (B, S, J, M); probs(d) -> (B, S, L, J)."""

        def __init__(self, in_dim: int, dt_hours, n_sides: int = 2):
            super().__init__()
            self.register_buffer("dt", torch.tensor(np.asarray(dt_hours, dtype=np.float32)))
            self.register_buffer("knots", torch.tensor(np.asarray(KNOTS, dtype=np.float32)))
            self.S, self.J, self.M = n_sides, len(dt_hours), 1 + len(KNOTS)
            self.a = nn.Linear(in_dim, self.S * self.J)
            self.b = nn.Linear(in_dim, self.S * self.J * self.M)

        def params(self, h):
            B = h.shape[0]
            return self.a(h).view(B, self.S, self.J), self.b(h).view(B, self.S, self.J, self.M)

        def basis(self, d):
            sp = torch.nn.functional.softplus((d[..., None] - self.knots) / WIDTH) * WIDTH
            return torch.cat([d[..., None], sp], dim=-1)

        def cum_hazard(self, h, d):
            """d: (B, S, L) distances >= 0 -> Lambda (B, S, L, J) cumulative over intervals."""
            alpha, beta = self.params(h)
            phi = self.basis(d)  # (B, S, L, M)
            w = torch.nn.functional.softplus(beta)  # (B, S, J, M)
            lam = torch.exp(alpha[:, :, None, :] - torch.einsum("bslm,bsjm->bslj", phi, w)) * self.dt
            return torch.cumsum(lam, dim=-1)

        def forward(self, h, d):
            return 1.0 - torch.exp(-self.cum_hazard(h, d))

    return MonotoneHazardHead


def interval_nll_torch(Lam, e, J: int):
    """Interval-censored NLL. Lam (..., J) cumulative hazards; e (...) int first-passage interval in 0..J-1 or J (not by
    t_J); NaN-free inputs; mask rows outside before calling."""
    import torch

    S = torch.exp(-Lam)
    S_prev = torch.cat([torch.ones_like(S[..., :1]), S[..., :-1]], dim=-1)
    ec = e.clamp(max=J - 1)
    p_int = (S_prev.gather(-1, ec[..., None]) - S.gather(-1, ec[..., None]))[..., 0]
    p_cens = S[..., -1]
    p = torch.where(e >= J, p_cens, p_int)
    return -torch.log(p.clamp_min(1e-9))
