"""FPT linear benchmarks (linear-first, ARCHITECTURE section 1.6) and the stage-A cross-validation driver.

GLM-L  one L2-regularised logistic regression per touch target (k, side, h) on the 60 NNX row inputs (standardised in the
       fold), with the analytic t-mixture probability as an OFFSET: logit P = logit p_t(k; nu_h, c_h) + x'w + b. The penalty
       is chosen per fold on the purged inner validation block from L2_GRID. Flexible but not coherent (monotonicity in k
       and h is not imposed; violations are counted).
GLM-H  the linear version of the monotone hazard head: a time-changed Brownian motion with a Student-t variance mixture,
       whose interval variances are log-linear in the inputs, per side:
           V_s(x, t_J) = sum_{j <= J} v_j * exp(b_{s,j} + x' w_{s,j}),   v_j = desk variance of interval j (targets.baseline_var_profile)
           P_s(touch d by t_J | x) = 2 * mean_m Phi_bar(d / sqrt(W_m V_s(x, t_J)))        (W_m = InvGamma(nu/2, nu/2) quantiles)
       Monotone in d and in t by construction, coherent across k, h and the nested windows; nu fixed per fold from the
       in-fold Student-t fit of z_4. Loss: mean Bernoulli log loss over the 30 targets.
Folds: nne.validity.blocked_kfold (purged, embargoed, blocked by UTC day, in-sample only) and inner_val for early stopping
and penalty choice. Every fit is a row in research/programs/fpt/trials.jsonl (kind 'pilot' or 'trial').
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize, special

from ai_trader.research.fpt import analytic as A
from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import targets as TG

L2_GRID = (1e-4, 1e-3, 1e-2)


def trials_path() -> Path:
    from ai_trader.core.config import load

    p = load().root / "research" / "programs" / "fpt" / "trials.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def log_trial(row: dict) -> None:
    row = {"ts": C.utc_now(), **row}
    if row.get("kind") not in ("pilot", "trial", "reference"):
        raise ValueError("kind must be pilot / trial / reference")
    with trials_path().open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=C._js) + "\n")


# ------------------------------------------------------------------ GLM-L


def fit_logit_offset(X: np.ndarray, y: np.ndarray, off: np.ndarray, l2: float, w0=None, maxiter: int = 200) -> np.ndarray:
    """argmin mean logloss(sigmoid(off + X w + b), y) + l2/2 |w|^2 (intercept unpenalised). Returns [w, b]."""
    n, p = X.shape

    def f(theta):
        w, b = theta[:p], theta[p]
        z = off + X @ w + b
        pr = special.expit(z)
        ll = np.logaddexp(0, z) - y * z
        g = pr - y
        return ll.mean() + 0.5 * l2 * (w @ w), np.concatenate([X.T @ g / n + l2 * w, [g.mean()]])

    th0 = np.zeros(p + 1) if w0 is None else w0
    r = optimize.minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x


def predict_logit_offset(theta: np.ndarray, X: np.ndarray, off: np.ndarray) -> np.ndarray:
    return special.expit(off + X @ theta[:-1] + theta[-1])


def t_offsets(tfits: dict, n: int) -> np.ndarray:
    """(n, 30) logit of the analytic t-mixture touch probability per target (constant per target)."""
    cols = []
    for h in C.H_HOURS:
        for k in C.K:
            for _side in C.SIDES:
                p = float(A.p_touch_t(k, tfits[h]["nu"], tfits[h]["c"]))
                cols.append(np.full(n, special.logit(np.clip(p, 1e-6, 1 - 1e-6))))
    return np.stack(cols, 1)


def glm_l_fold(Xs: np.ndarray, Y: np.ndarray, OFF: np.ndarray, fit: np.ndarray, val: np.ndarray, test: np.ndarray,
               l2_grid=L2_GRID) -> tuple[np.ndarray, list[float]]:
    """Per target: choose l2 on the inner validation block, refit on fit+val, predict test rows. Returns (P_test, l2s)."""
    P = np.full((int(test.sum()), Y.shape[1]), np.nan)
    chosen = []
    for c in range(Y.shape[1]):
        y = Y[:, c]
        okf, okv = fit & np.isfinite(y), val & np.isfinite(y)
        best, bl = None, np.inf
        for l2 in l2_grid:
            th = fit_logit_offset(Xs[okf], y[okf], OFF[okf, c], l2)
            ll = C.logloss(predict_logit_offset(th, Xs[okv], OFF[okv, c]), y[okv]).mean()
            if ll < bl:
                best, bl = l2, ll
        okfv = (fit | val) & np.isfinite(y)
        th = fit_logit_offset(Xs[okfv], y[okfv], OFF[okfv, c], best)
        P[:, c] = predict_logit_offset(th, Xs[test], OFF[test, c])
        chosen.append(best)
    return P, chosen


# ------------------------------------------------------------------ GLM-H (torch)


def glm_h_model(n_in: int, nu: float, n_nodes: int = 32):
    import torch
    from torch import nn

    class GLMH(nn.Module):
        def __init__(self):
            super().__init__()
            J = len(C.GRID_H)
            self.lin = nn.Linear(n_in, 2 * J)
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.lin.bias)
            self.J = J
            self.register_buffer("w", torch.tensor(A.w_nodes(nu, n_nodes), dtype=torch.float32))
            self.hidx = [C.GRID_H.index(h) for h in C.H_HOURS]

        def forward(self, x, vprof, dist):
            """x (B, F); vprof (B, J) cumulative desk variance; dist (B, 3, K) distances per h (sig_1 units) ->
            P (B, 3 h, K, 2 sides) in target_names() order after reshape."""
            B = x.shape[0]
            eta = self.lin(x).view(B, 2, self.J)
            v = torch.diff(vprof, prepend=torch.zeros_like(vprof[:, :1]), dim=1).clamp_min(1e-6)  # interval variances
            V = torch.cumsum(v[:, None, :] * torch.exp(eta), dim=-1)  # (B, 2, J)
            Vh = V[:, :, self.hidx]  # (B, 2, 3)
            # P = 2 mean_m Phi_bar(d / sqrt(W_m V))
            z = dist[:, None, :, :, None] / torch.sqrt(Vh[:, :, :, None, None] * self.w)  # (B, 2, 3, K, M)
            p = torch.special.erfc(z / np.sqrt(2.0)).mean(-1)  # 2 Phi_bar(z) = erfc(z / sqrt 2)
            return p.clamp(1e-6, 1 - 1e-6).permute(0, 2, 3, 1)  # (B, 3, K, 2)

    return GLMH()


def glm_h_inputs(df, sig) -> tuple[np.ndarray, np.ndarray]:
    vprof = TG.baseline_var_profile(df)
    s1 = sig[1]
    dist = np.stack([np.stack([k * sig[h] / s1 for k in C.K], 1) for h in C.H_HOURS], 1)  # (n, 3, K)
    return vprof.astype(np.float32), dist.astype(np.float32)


def glm_h_fold(Xs, vprof, dist, Y, fit, val, test, nu: float, l2: float = 1e-4, epochs: int = 30, batch: int = 4096,
               lr: float = 3e-3, seed: int = 0, patience: int = 4) -> np.ndarray:
    import torch

    torch.manual_seed(seed)
    m = glm_h_model(Xs.shape[1], nu)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    T = lambda a: torch.tensor(a)  # noqa: E731
    Yt = Y.reshape(len(Y), len(C.H_HOURS), len(C.K), 2)
    fi, vi = np.flatnonzero(fit), np.flatnonzero(val)
    rng = np.random.default_rng(seed)

    def loss_on(idx, train: bool):
        x, vp, d, y = T(Xs[idx]), T(vprof[idx]), T(dist[idx]), T(Yt[idx].astype(np.float32))
        p = m(x, vp, d)
        ok = torch.isfinite(y)
        yy = torch.where(ok, y, torch.zeros_like(y))
        ll = -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p))
        out = (ll * ok).sum() / ok.sum().clamp_min(1)
        if train:
            out = out + l2 * (m.lin.weight ** 2).sum()
        return out

    best, best_state, bad = np.inf, None, 0
    for _ep in range(epochs):
        m.train()
        rng.shuffle(fi)
        for a in range(0, len(fi), batch):
            opt.zero_grad()
            loss_on(fi[a:a + batch], True).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_on(vi[a:a + 20000], False).item() for a in range(0, len(vi), 20000)]))
        if vl < best - 1e-6:
            best, best_state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    ti = np.flatnonzero(test)
    out = []
    with torch.no_grad():
        for a in range(0, len(ti), 20000):
            i = ti[a:a + 20000]
            out.append(m(T(Xs[i]), T(vprof[i]), T(dist[i])).numpy().reshape(len(i), -1))
    return np.concatenate(out)


# ------------------------------------------------------------------ pilot (timing only; scores not read)


def pilot() -> None:
    """One fold of GLM-L (3 targets) and GLM-H on a 3% in-sample slice: checks the pipeline end to end and times it.
    Logged as kind 'pilot'; no score is printed or used."""
    from ai_trader.research.fpt.labels import load_hourly
    from ai_trader.research.nne.validity import blocked_kfold, inner_val

    t0 = time.time()
    df = load_hourly()
    rng = np.random.default_rng(20261206)
    df = df.filter(rng.random(df.height) < 0.03).sort("ts")
    sig = TG.sig_cols(df)
    Y = TG.touch_matrix(df, sig=sig)
    X, _names = TG.design(df)
    ts = df["ts"].to_numpy()
    folds = blocked_kfold(ts, k=5)
    f = folds[2]
    fit, val = inner_val(ts, f.train, f.test_lo)
    Xs = TG.standardise(X, fit)
    U, _ = TG.paths(df)
    z4 = df["r4"].to_numpy() / sig[4]
    tf = {h: A.fit_t((df[f"r{h}"].to_numpy() / sig[h])[fit]) for h in C.H_HOURS}
    OFF = t_offsets(tf, len(df))
    t1 = time.time()
    P, l2s = glm_l_fold(Xs, Y[:, :3], OFF[:, :3], fit, val, f.test)
    t2 = time.time()
    vprof, dist = glm_h_inputs(df, sig)
    PH = glm_h_fold(Xs, vprof, dist, Y, fit, val, f.test, nu=A.fit_t(z4[fit])["nu"], epochs=3)
    t3 = time.time()
    ok = bool(np.isfinite(P).all() and np.isfinite(PH).all() and PH.shape[1] == Y.shape[1])
    log_trial({"kind": "pilot", "model": "glm_l+glm_h", "rows": int(df.height), "fold": 2, "ok": ok,
               "sec_prep": round(t1 - t0, 1), "sec_glm_l_3targets": round(t2 - t1, 1), "sec_glm_h_3epochs": round(t3 - t2, 1),
               "l2_chosen": l2s, "note": "stage-0 pipeline/timing pilot on a 3% slice; scores not computed"})
    print(json.dumps({"ok": ok, "rows": df.height, "prep_s": round(t1 - t0, 1), "glm_l_3_targets_s": round(t2 - t1, 1),
                      "glm_h_3_epochs_s": round(t3 - t2, 1)}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["pilot"]:
        pilot()
