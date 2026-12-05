"""NNE interpretability hooks, run at every generation (search on in-sample folds; findings confirmed per the validity design).

capture            forward hooks: activations of named modules for a batch set.
unit_ablation      per-unit cost (QS with the unit set to its training mean or 0, minus intact QS) inside vs outside each
                   group (regime cell, vol state, weekend, event); the in-minus-out difference is the unit's specificity.
                   Activation check (NNX lesson, H-NNX-19): mean ablation of a unit that is OFF in a group injects its
                   average activation there, so the group's mean activation is reported next to every cost.
cluster_vs_regime  k-means on activations vs regime labels: adjusted mutual information and the contingency table, against
                   the same statistic for a random-init network of the same architecture (selectivity control).
SAE                sparse autoencoder (ReLU, L1, tied-norm decoder) on latents; per-feature group lift.
residual_table     "what the model misses most": QS by group (regime cell, hour, weekday, symbol, event flag) as a share of
                   the total loss and as excess over the reference model, with day-clustered standard errors; ranked.
groups_from_panel  standard group masks for in-sample rows: v0 cells R1..R9, vol tercile, weekend, |z| > 2 previous hour
                   (jump), funding extreme |fund_z90| > 2, OI build-up oi24 top decile, hour-of-day blocks. Order-flow events
                   (sweeps, cascades, OBI extremes) exist only from 2026-11 (flow_1m) and are forward-only.
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.nne import train as T
from ai_trader.research.nne import validity as V
from ai_trader.research.nne.models import nn, torch


def capture(model, batches: list[dict], names: list[str]) -> dict:
    mods = dict(model.named_modules())
    store: dict = {n: [] for n in names}
    hooks = []
    for n in names:
        def hk(_m, _i, o, n=n):
            store[n].append((o[0] if isinstance(o, tuple) else o).detach().numpy().astype(np.float32))
        hooks.append(mods[n].register_forward_hook(hk))
    model.eval()
    try:
        with torch.no_grad():
            for b in batches:
                model(b)
    finally:
        for h in hooks:
            h.remove()
    return {n: np.concatenate(v) for n, v in store.items()}


def mlp_acts(model, X: np.ndarray, chunk: int = 16384) -> list[np.ndarray]:
    """Post-ReLU activations per hidden layer of an MLPQ."""
    out: list[list] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            a = model.hidden_acts(torch.as_tensor(X[i:i + chunk]))
            if not out:
                out = [[] for _ in a]
            for k, t in enumerate(a):
                out[k].append(t.numpy())
    return [np.concatenate(o) for o in out]


def unit_ablation(model, X: np.ndarray, Y: np.ndarray, ts: np.ndarray, groups: dict, layer: int, units=None,
                  means: np.ndarray | None = None, mode: str = "mean") -> list[dict]:
    """For each unit of an MLPQ hidden layer: QS increase from ablation, inside vs outside every group, with a NW t (lag 5)
    of the daily in-minus-out difference and the group's mean activation."""
    acts = mlp_acts(model, X)[layer]
    units = range(acts.shape[1]) if units is None else units
    means = acts.mean(0) if means is None else means
    with torch.no_grad():
        base = T.qs_rows(Y, model({"x": torch.as_tensor(X)})["q"].numpy().astype(float))
    base = np.nanmean(base, 1)
    from ai_trader.ml import nnx as nx

    out = []
    for u in units:
        val = torch.as_tensor(np.array([0.0 if mode == "zero" else means[u]], dtype=np.float32))
        with torch.no_grad():
            q = model({"x": torch.as_tensor(X)}, ablate={layer: (torch.as_tensor([u]), val)})["q"].numpy().astype(float)
        d = np.nanmean(T.qs_rows(Y, q), 1) - base
        row = {"layer": layer, "unit": int(u), "cost_all": float(np.nanmean(d))}
        for g, m in groups.items():
            if m.sum() < 50 or (~m).sum() < 50:
                continue
            days_in, din = nx.per_day(np.where(m, d, np.nan), ts // V.DAY)
            days_out, dout = nx.per_day(np.where(~m, d, np.nan), ts // V.DAY)
            common, ia, ib = np.intersect1d(days_in, days_out, return_indices=True)
            r = nx.nw(din[ia] - dout[ib], lag=5)
            row[g] = {"cost_in": float(np.nanmean(d[m])), "cost_out": float(np.nanmean(d[~m])), "t": r["t"],
                      "act_in": float(acts[m, u].mean()), "act_out": float(acts[~m, u].mean()), "days": int(len(common))}
        out.append(row)
    return out


def ami(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_mutual_info_score

    return float(adjusted_mutual_info_score(a, b))


def cluster_vs_regime(acts: np.ndarray, labels: np.ndarray, k: int = 9, seed: int = 0, n_max: int = 50_000) -> dict:
    from sklearn.cluster import MiniBatchKMeans

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(acts), size=min(n_max, len(acts)), replace=False)
    A = acts[idx]
    A = (A - A.mean(0)) / (A.std(0) + 1e-6)
    km = MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=4096).fit(A)
    lab = labels[idx]
    tab = np.zeros((k, int(lab.max()) + 1), dtype=int)
    np.add.at(tab, (km.labels_, lab.astype(int)), 1)
    return {"ami": ami(km.labels_, lab), "table": tab.tolist(), "k": k, "n": int(len(idx))}


class SAE(nn.Module):
    """Sparse autoencoder on latents: z = relu(W_e (a - b_d) + b_e), a_hat = W_d z + b_d, decoder columns unit norm,
    loss = ||a - a_hat||^2 + l1 * ||z||_1 (Bricken et al. 2023)."""

    def __init__(self, d: int, m: int = 64, l1: float = 1e-3) -> None:
        super().__init__()
        self.enc = nn.Linear(d, m)
        self.dec = nn.Linear(m, d)
        self.l1 = l1

    def forward(self, a):
        z = torch.relu(self.enc(a - self.dec.bias))
        return self.dec(z), z

    def norm_dec(self) -> None:
        with torch.no_grad():
            self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True).clamp(min=1e-8))


def train_sae(acts: np.ndarray, m: int = 64, l1: float = 1e-3, epochs: int = 5, seed: int = 0, batch: int = 1024) -> tuple:
    torch.manual_seed(seed)
    mu, sd = acts.mean(0), acts.std(0) + 1e-6
    A = torch.as_tensor(((acts - mu) / sd).astype(np.float32))
    sae = SAE(A.shape[1], m, l1)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(A), generator=g)
        for i in range(0, len(A), batch):
            a = A[perm[i:i + batch]]
            ah, z = sae(a)
            loss = (a - ah).pow(2).mean() + l1 * z.abs().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.norm_dec()
    with torch.no_grad():
        ah, z = sae(A)
        fvu = float((A - ah).pow(2).sum() / (A - A.mean(0)).pow(2).sum())
        l0 = float((z > 0).float().sum(1).mean())
    return sae, {"fvu": fvu, "l0": l0, "m": m}, z.numpy()


def feature_lift(z: np.ndarray, groups: dict) -> list[dict]:
    """Per SAE feature: activation frequency and mean activation inside each group relative to overall (lift)."""
    out = []
    on = z > 0
    base = on.mean(0) + 1e-9
    for j in range(z.shape[1]):
        row = {"feature": j, "freq": float(on[:, j].mean())}
        for g, m in groups.items():
            if m.any():
                row[g] = float(on[m, j].mean() / base[j])
        out.append(row)
    return out


def residual_table(qs_model: np.ndarray, qs_ref: np.ndarray | None, ts: np.ndarray, keys: dict) -> list[dict]:
    """'What the model misses most'. For each grouping key (name -> integer/str labels per row) and level: rows, share of
    total loss, mean QS, excess over the overall mean, and (if given) the difference to the reference with a day-clustered
    NW t. Sorted by loss share x excess."""
    from ai_trader.ml import nnx as nx

    tot = np.nansum(qs_model)
    mean_all = np.nanmean(qs_model)
    out = []
    for key, lab in keys.items():
        for lev in np.unique(lab):
            m = lab == lev
            if m.sum() < 100:
                continue
            row = {"key": key, "level": str(lev), "rows": int(m.sum()), "share": float(np.nansum(qs_model[m]) / tot),
                   "qs": float(np.nanmean(qs_model[m])), "excess": float(np.nanmean(qs_model[m]) - mean_all)}
            if qs_ref is not None:
                _, dd = nx.per_day(np.where(m, qs_model - qs_ref, np.nan), ts // V.DAY)
                r = nx.nw(dd, lag=5)
                row["diff_ref"] = float(np.nanmean(qs_model[m] - qs_ref[m]))
                row["t_ref"] = r["t"]
            out.append(row)
    return sorted(out, key=lambda r: -r["share"] * max(r["excess"], 0) if np.isfinite(r["excess"]) else 0)


def groups_from_panel(P: dict, ti: np.ndarray, ni: np.ndarray) -> tuple[dict, dict]:
    """(boolean group masks, label keys for residual_table) for in-sample rows."""
    names = P["features"].tolist()
    X = lambda c: P["X"][ti, ni, names.index(c)].astype(float)  # noqa: E731
    cell = P["cell"][ti, ni].astype(int)
    ts = P["ts"][ti]
    lsig = X("lsig2")
    with np.errstate(invalid="ignore"):
        q1, q2 = np.nanquantile(lsig, [1 / 3, 2 / 3])
    vol = np.where(lsig <= q1, 0, np.where(lsig <= q2, 1, 2))
    dow = ((ts // V.DAY) + 3) % 7  # 0 = Monday
    hod = (ts // V.HOUR) % 24
    r1 = X("ret1_z")
    fz = X("fund_z90")
    oi = X("oi24")
    with np.errstate(invalid="ignore"):
        oi_hi = oi >= np.nanquantile(oi, 0.9)
    groups = {f"R{c}": cell == c for c in range(1, 10)}
    groups.update({"vol_hi": vol == 2, "vol_lo": vol == 0, "weekend": dow >= 5, "jump_prev": np.abs(r1) > 2,
                   "fund_ext": np.abs(fz) > 2, "oi_build": oi_hi})
    keys = {"cell": cell, "vol": vol, "dow": dow, "hod_block": hod // 4, "symbol": ni,
            "jump_prev": (np.abs(r1) > 2).astype(int), "fund_ext": (np.abs(fz) > 2).astype(int)}
    return groups, keys
