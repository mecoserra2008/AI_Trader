"""MACROSP_b / MACROSP_c transformers (H-MACROSP-24, 25, 29, 30): a small attention encoder (TRF) and an FNet-style
Fourier-mixing encoder (FTRF) over 24 months of the 8 hierarchical-cluster block factors and the four inflation m/m.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_transformer run      # needs block_factors.parquet

Protocol: origins = FRED-MD vintages (same as macrosp_national); the models are refit every 12 vintages on the data known
at that refit origin (expanding window), early-stopped on the last 15% of the training window (by time), and applied to the
next 12 origins with inputs as known at each origin. One model for the four targets (target embedding); outputs
c_h / h for h = 1, 3, 6, 12. Three seeds per architecture; the forecast is the seed mean, the seed spread is stored.
"""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research import macro_models as mm
from ai_trader.research import macrosp_data as dt
from ai_trader.research import macrosp_national as nat

HS = (1, 3, 6, 12)
LOOK = 24
SEEDS = (0, 1, 2)
REFIT = 12
TARGETS = list(dt.TARGETS)


def make_model(arch: str, n_in: int, d: int = 16, n_targets: int = 4, n_out: int = len(HS)):
    import torch
    from torch import nn

    class FNetBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))

        def forward(self, x):
            x = self.n1(x + torch.fft.fft2(x, dim=(-2, -1)).real)
            return self.n2(x + self.ff(x))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(n_in, d)
            self.pos = nn.Parameter(torch.zeros(LOOK, d))
            self.temb = nn.Embedding(n_targets, d)
            if arch == "TRF":
                self.enc = nn.TransformerEncoderLayer(d, nhead=2, dim_feedforward=2 * d, dropout=0.1, batch_first=True)
            else:
                self.enc = FNetBlock()
            self.head = nn.Linear(d, n_out)
            self.attn = None

        def forward(self, x, tid, keep_attn: bool = False):
            z = self.inp(x) + self.pos + self.temb(tid)[:, None, :]
            if keep_attn and isinstance(self.enc, nn.TransformerEncoderLayer):
                _, w = self.enc.self_attn(z, z, z, need_weights=True, average_attn_weights=True)
                self.attn = w.detach()
            z = self.enc(z)
            return self.head(z[:, -1])

    return Net()


def train(arch: str, X: np.ndarray, tid: np.ndarray, Y: np.ndarray, M: np.ndarray, seed: int, max_epochs: int = 200, patience: int = 15):
    """X (n, LOOK, f), tid (n,), Y (n, 4) targets (NaN-free, M mask of observed horizons). Time-ordered: the last 15% is
    the validation slice."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(X)
    cut = int(0.85 * n)
    Xt, Tt, Yt, Mt = (torch.tensor(a[:cut]) for a in (X, tid, Y, M))
    Xv, Tv, Yv, Mv = (torch.tensor(a[cut:]) for a in (X, tid, Y, M))
    net = make_model(arch, X.shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    best, state, bad = math.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(cut, generator=g)
        for j in range(0, cut, 64):
            b = perm[j:j + 64]
            opt.zero_grad()
            loss = (((net(Xt[b], Tt[b]) - Yt[b]) ** 2) * Mt[b]).sum() / Mt[b].sum()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float((((net(Xv, Tv) - Yv) ** 2) * Mv).sum() / Mv.sum())
        if vl < best - 1e-6:
            best, bad = vl, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net, {"val_loss": best, "epochs": ep + 1}


def features_at(V, B: pd.DataFrame, v: int, T: datetime) -> tuple[dict, np.ndarray, int, dict]:
    """Panel known at T: months EST_START..max L; columns = 8 block factors (vintage v, ffilled) + four target m/m
    (ffilled past each target's own last month). Returns (ell per target, feature matrix, first month, L per target)."""
    ell = {n: {k: 100 * math.log(x) for k, x in mm.series_asof(V, sid, T).items() if x > 0} for n, sid in dt.TARGETS.items()}
    Ls = {n: max(e) for n, e in ell.items()}
    k0, k1 = nat.EST_START, max(Ls.values())
    months = np.arange(k0, k1 + 1)
    bf = B[B.vintage == v].set_index("month")[[f"B{j + 1}" for j in range(8)]].reindex(months).ffill()
    pim = pd.DataFrame({n: pd.Series({k: e[k] - e[k - 1] for k in e if k - 1 in e}) for n, e in ell.items()}).reindex(months).ffill()
    Fm = np.column_stack([bf.to_numpy(), pim.to_numpy()])
    return ell, Fm, k0, Ls


def run(log=print) -> pd.DataFrame:
    import torch
    torch.set_num_threads(2)
    V = dt.lake_vintages(list(dt.TARGETS.values()))
    B = pd.read_parquet(dt.D / "block_factors.parquet")
    now = datetime.now(UTC)
    vint = sorted(v for v in B.vintage.unique() if dt.md_known(v) <= now)
    rows, info = [], []
    nets: dict = {}
    norm = None
    for i, v in enumerate(vint):
        T = dt.md_known(v)
        ell, Fm, k0, Ls = features_at(V, B, v, T)
        if i % REFIT == 0:
            # training samples: every target n, every month t with a full lookback; targets c_h / h where t + h <= L_n
            mu, sd = np.nanmean(Fm, 0), np.nanstd(Fm, 0)
            sd[sd == 0] = 1
            Fz = (Fm - mu) / sd
            Xs, Ts, Ys, Ms, Es = [], [], [], [], []
            for ti, n in enumerate(TARGETS):
                e = ell[n]
                for t in range(k0 + LOOK, Ls[n]):
                    if (t - 12) not in e:
                        continue
                    w = Fz[t - LOOK + 1 - k0:t + 1 - k0]
                    if not np.isfinite(w).all():
                        continue
                    y = [(e[t + h] - e[t]) / h if t + h <= Ls[n] else 0.0 for h in HS]
                    m = [1.0 if t + h <= Ls[n] else 0.0 for h in HS]
                    Xs.append(w)
                    Ts.append(ti)
                    Ys.append(y)
                    Ms.append(m)
                    Es.append(t)
            o = np.argsort(np.array(Es), kind="stable")  # time order across targets (window end month)
            X = np.array(Xs, np.float32)[o]
            Tt = np.array(Ts, np.int64)[o]
            Y = np.array(Ys, np.float32)[o]
            M = np.array(Ms, np.float32)[o]
            ys = Y[M > 0].std()
            norm = (mu, sd, ys)
            nets = {}
            for arch in ("TRF", "FTRF"):
                for s in SEEDS:
                    net, meta = train(arch, X, Tt, Y / ys, M, s)
                    nets[(arch, s)] = net
                    info.append({"refit_vintage": v, "arch": arch, "seed": s, "n_train": len(X), **meta})
            log(f"  refit {dt.im(v)} n={len(X)} val {[round(x['val_loss'], 3) for x in info[-6:]]}")
        mu, sd, ys = norm
        Fz = (Fm - mu) / sd
        for ti, n in enumerate(TARGETS):
            L = Ls[n]
            w = Fz[L - LOOK + 1 - k0:L + 1 - k0]
            if not np.isfinite(w).all():
                continue
            xb = torch.tensor(w[None].astype(np.float32))
            tb = torch.tensor([ti])
            for (arch, s), net in nets.items():
                with torch.no_grad():
                    out = net(xb, tb).numpy()[0] * ys
                for j, h in enumerate(HS):
                    c = float(out[j] * h)
                    yoy = 100 * (math.exp((ell[n][L] + c - ell[n][L + h - 12]) / 100) - 1)
                    rows.append((v, n, arch, s, h, L, L + h, c, yoy))
        if i % 24 == 0:
            log(f"  trf origin {dt.im(v)} ({i + 1}/{len(vint)})")
    df = pd.DataFrame(rows, columns=["vintage", "target", "model", "seed", "h", "L", "month", "f_c", "f_yoy"])
    df.to_parquet(dt.D / "trf_oos.parquet")
    pd.DataFrame(info).to_parquet(dt.D / "trf_train_info.parquet")
    # what the last attention model encodes: attention over lags and input-gradient saliency per feature
    names = [f"B{j + 1}" for j in range(8)] + [f"pi_{n}" for n in TARGETS]
    sal, att = [], []
    for (arch, s), net in nets.items():
        Xa = torch.tensor(((Fm - norm[0]) / norm[1])[-LOOK:][None].astype(np.float32).repeat(4, 0), requires_grad=True)
        out = net(Xa, torch.arange(4), keep_attn=(arch == "TRF"))
        out.sum().backward()
        g = (Xa.grad * Xa).abs().mean((0, 1)).detach().numpy()
        sal.append({"arch": arch, "seed": s, **dict(zip(names, (g / g.sum()).tolist()))})
        if arch == "TRF" and net.attn is not None:
            att.append(net.attn.mean(0)[-1].numpy())
    pd.DataFrame(sal).to_parquet(dt.D / "tables" / "trf_saliency.parquet")
    if att:
        pd.DataFrame({"lag": np.arange(LOOK - 1, -1, -1), "attention_from_last": np.mean(att, 0)}).to_parquet(dt.D / "tables" / "trf_attention.parquet")
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    run(lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
