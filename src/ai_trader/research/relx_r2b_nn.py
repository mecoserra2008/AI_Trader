"""RELX-R2b complexity challengers (CPU, small): H-RELX-38 (1-layer LSTM on 60 1m bars of (r, S, |r|) vs ridge and the
H-RELX-23 LP, subset S38) and H-RELX-39 (DLinear / 2-layer PatchTST on 48 h of hourly channels vs ridge and log-HAR).
Registered 8d6bdf2. Same 2-fold walk-forward and inputs as the linear comparators; normalisation, alpha choice and early
stopping inside the training fold (last 20 % by time = validation).

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.relx_r2b_nn h38 | h39
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ai_trader.research import relx_r2b_cp as C
from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_hourly import h1
from ai_trader.research.relx_r2b_lin import save

FIT_END = 1751328000000
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def torch_setup():
    import torch

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", 2)))
    torch.manual_seed(B.SEED)
    return torch


def folds(ts: np.ndarray) -> dict:
    return {"IS": (ts < FIT_END - B.DAY, (ts >= FIT_END) & (ts < B.CUT)), "HO": (ts < B.CUT - B.DAY, ts >= B.CUT)}


def split_val(idx: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = idx[np.argsort(ts[idx], kind="stable")]
    k = int(0.8 * len(o))
    return o[:k], o[k:]


def ridge_fit(XtX: np.ndarray, Xty: np.ndarray, alpha: float) -> np.ndarray:
    k = XtX.shape[0]
    pen = alpha * np.eye(k)
    pen[0, 0] = 0.0
    return np.linalg.solve(XtX + pen, Xty)


def daily_loss(e2: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    day = ts // B.DAY
    ud, inv = np.unique(day, return_inverse=True)
    return ud, np.bincount(inv, e2) / np.bincount(inv)


def train(model, Xget, y, tr, va, torch, epochs: int, batch: int, patience: int = 3, lr: float = 1e-3, wmask=None) -> dict:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(B.SEED)
    best, best_state, bad, hist = np.inf, None, 0, []

    def loss_on(ix):
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(ix), 8192):
                j = ix[a:a + 8192]
                p = model(torch.from_numpy(Xget(j)))
                t = torch.from_numpy(y[j])
                tot += float(((p - t) ** 2).mean(-1).sum()) if p.dim() > 1 else float(((p - t) ** 2).sum())
                n += len(j)
        return tot / n

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for a in range(0, len(perm), batch):
            j = perm[a:a + batch]
            p = model(torch.from_numpy(Xget(j)))
            t = torch.from_numpy(y[j])
            loss = ((p - t) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = loss_on(va)
        hist.append(v)
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"val_hist": hist, "epochs": len(hist), "best_val": best}


def predict(model, Xget, ix, torch) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(ix), 8192):
            out.append(model(torch.from_numpy(Xget(ix[a:a + 8192]))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ------------------------------------------------------------------ H-RELX-38


def h38() -> dict:
    torch = torch_setup()
    nn = torch.nn
    z = np.load(B.OUT / "s38.npz")
    X, y, ts = z["X"], z["y"].astype(np.float32), z["ts"]
    out = {"id": "H-RELX-38", "cells": [], "tables": {"n": len(y), "symbols": [str(s) for s in z["names"]]}}

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.LSTM(3, 32, batch_first=True)
            self.h = nn.Linear(32, 1)

        def forward(self, x):
            o, _ = self.l(x)
            return self.h(o[:, -1]).squeeze(-1)

    cell = {"cell": "lstm_beats_ridge_and_lp", "sign": 1, "claim": True, "rule": "intersection"}
    for seg, (ftr, fte) in folds(ts).items():
        itr = np.flatnonzero(ftr)
        ite = np.flatnonzero(fte)
        tr, va = split_val(itr, ts)
        mu = X[tr].reshape(-1, 3).mean(0)
        sd = X[tr].reshape(-1, 3).std(0)
        Xn = np.clip((X - mu) / sd, -10, 10).astype(np.float32)
        # ridge on the 180 flattened inputs (alpha on validation)
        Fm = lambda j: np.column_stack([np.ones(len(j)), Xn[j].reshape(len(j), -1)]).astype(np.float64)

        def gram(ix):
            G, V = np.zeros((181, 181)), np.zeros(181)
            for a in range(0, len(ix), 20_000):
                F = Fm(ix[a:a + 20_000])
                G += F.T @ F
                V += F.T @ y[ix[a:a + 20_000]]
            return G, V

        def pr(ix, b):
            return np.concatenate([Fm(ix[a:a + 20_000]) @ b for a in range(0, len(ix), 20_000)])

        XtX, Xty = gram(tr)
        va_mse = {a: float(np.mean((y[va] - pr(va, ridge_fit(XtX, Xty, a))) ** 2)) for a in ALPHAS}
        a_best = min(va_mse, key=va_mse.get)
        br = ridge_fit(*gram(itr), a_best)
        e_r = (y[ite] - pr(ite, br)) ** 2
        # LP (H-RELX-23 spec): S_t..S_t-5, r_t..r_t-4 (raw window values)
        L = np.column_stack([np.ones(len(y))] + [X[:, -1 - j, 1] for j in range(6)] + [X[:, -1 - j, 0] for j in range(5)])
        bl, *_ = np.linalg.lstsq(L[itr], y[itr], rcond=None)
        e_l = (y[ite] - L[ite] @ bl) ** 2
        model = LSTM()
        info = train(model, lambda j: Xn[j], y, tr, va, torch, epochs=20, batch=512)
        e_n = (y[ite] - predict(model, lambda j: Xn[j], ite, torch)) ** 2
        _, lr_ = daily_loss(e_r, ts[ite])
        _, ll_ = daily_loss(e_l, ts[ite])
        _, ln_ = daily_loss(e_n, ts[ite])
        d_r, d_l = C.dm_daily(lr_, ln_), C.dm_daily(ll_, ln_)
        sst = float(np.mean(y[ite] ** 2))
        tab = {"alpha": a_best, "val_mse": va_mse, "train": info, "params": int(sum(p.numel() for p in model.parameters())),
               "oos_r2": {"lstm": 1 - e_n.mean() / sst, "ridge": 1 - e_r.mean() / sst, "lp": 1 - e_l.mean() / sst},
               "dm_vs_ridge": d_r, "dm_vs_lp": d_l, "n_train": len(itr), "n_test": len(ite)}
        out["tables"][seg] = tab
        p = max(d_r["p"], d_l["p"])
        cell[seg] = {"est": float(tab["oos_r2"]["lstm"] - max(tab["oos_r2"]["ridge"], tab["oos_r2"]["lp"])), "p": float(p),
                     "p_opp": float(max(1 - d_r["p"], 1 - d_l["p"])), "oos_r2": tab["oos_r2"], "z": float(min(d_r["t"], d_l["t"]))}
        print(seg, json.dumps(tab, default=float)[:800], flush=True)
    out["cells"].append(cell)
    save("H-RELX-38", out)
    return out


# ------------------------------------------------------------------ H-RELX-39

L39 = 48
CH = ("z", "lrv_bn", "cumS", "dloi", "fund")
TG = ("y4", "y24", "y_lrv4", "y_lrv24")


def panel39() -> dict:
    d = h1(["sym", "ts", "member"] + list(CH) + list(TG) + ["lrv", "lrv24", "lrv168"])          # written per symbol, ts ascending
    ch = np.column_stack([d[c].to_numpy().astype(np.float32) for c in CH])
    ch[:, 3:] = np.nan_to_num(ch[:, 3:], nan=0.0)                    # OI / funding missing -> 0
    sym = d["sym"].to_numpy()
    ts = d["ts"].to_numpy()
    newsym = np.r_[True, sym[1:] != sym[:-1]]
    gid = np.cumsum(newsym) - 1
    # window validity: 48 consecutive hours of the same symbol, first three channels finite
    fin = np.isfinite(ch[:, :3]).all(1)
    cf = np.r_[0, np.cumsum(fin)]
    i = np.arange(len(ts))
    lo = i - (L39 - 1)
    okw = (lo >= 0)
    lo_c = np.maximum(lo, 0)
    okw &= (gid[lo_c] == gid) & ((ts - ts[lo_c]) == (L39 - 1) * B.HOUR) & ((cf[i + 1] - cf[lo_c]) == L39)
    Y = np.column_stack([d[c].to_numpy().astype(np.float32) for c in TG])
    har = np.column_stack([d[c].to_numpy().astype(np.float32) for c in ("lrv", "lrv24", "lrv168")])
    rows = np.flatnonzero(okw & d["member"].to_numpy() & np.isfinite(Y).all(1) & np.isfinite(har).all(1))
    return {"ch": np.nan_to_num(ch), "Y": Y, "har": har, "ts": ts, "rows": rows}


def h39(n_train: int = 300_000, only: str | None = None) -> dict:
    torch = torch_setup()
    nn = torch.nn
    P = panel39()
    ch, Y, har, ts_all, rows = P["ch"], P["Y"], P["har"], P["ts"], P["rows"]
    ts = ts_all[rows]
    offs = np.arange(-(L39 - 1), 1)
    out = {"id": "H-RELX-39", "cells": [], "tables": {"rows": len(rows)}}

    class DLinear(nn.Module):
        def __init__(self, k=25):
            super().__init__()
            self.k = k
            self.t = nn.Linear(L39 * len(CH), len(TG))
            self.s = nn.Linear(L39 * len(CH), len(TG))

        def forward(self, x):                                 # x (B, L, C)
            xp = torch.cat([x[:, :1].repeat(1, (self.k - 1) // 2, 1), x, x[:, -1:].repeat(1, self.k // 2, 1)], 1)
            tr = xp.unfold(1, self.k, 1).mean(-1)              # (B, L, C)
            se = x - tr
            return self.t(tr.flatten(1)) + self.s(se.flatten(1))

    class PatchTST(nn.Module):
        def __init__(self, p=8, d=32, h=4, layers=2, ff=64):
            super().__init__()
            self.p, self.np_ = p, L39 // p
            self.emb = nn.Linear(p, d)
            self.pos = nn.Parameter(torch.zeros(1, self.np_, d))
            enc = nn.TransformerEncoderLayer(d, h, ff, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(len(CH) * self.np_ * d, len(TG))

        def forward(self, x):                                 # (B, L, C)
            b = x.shape[0]
            u = x.permute(0, 2, 1).reshape(b * len(CH), self.np_, self.p)
            e = self.enc(self.emb(u) + self.pos)
            return self.head(e.reshape(b, -1))

    part = B.OUT / "res" / "h39_parts.json"
    prev = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {"tabs": {}, "cells": {}}
    tabs = prev["tabs"]
    cells = {(m, t): {"cell": f"{m}_{t}", "sign": 1, "claim": True} for m in ("dlinear", "patchtst") for t in TG}
    for k, v in prev["cells"].items():
        m_, t_ = k.split("|")
        cells[(m_, t_)].update(v)
    for seg, (ftr, fte) in folds(ts).items():
        if only and seg != only:
            continue
        rng = np.random.default_rng(B.SEED + (0 if seg == "IS" else 1))
        itr = np.flatnonzero(ftr)
        ite = np.flatnonzero(fte)
        samp = np.sort(rng.choice(itr, min(n_train, len(itr)), replace=False))
        tr, va = split_val(samp, ts)
        W = lambda j: ch[rows[j][:, None] + offs[None, :]]
        Xs = W(tr[:: max(1, len(tr) // 50_000)])
        mu = Xs.reshape(-1, len(CH)).mean(0)
        sd = Xs.reshape(-1, len(CH)).std(0) + 1e-8
        Xget = lambda j: np.clip((W(j) - mu) / sd, -10, 10).astype(np.float32)
        ym, ys = Y[rows[tr]].mean(0), Y[rows[tr]].std(0)
        Yn = ((Y[rows] - ym) / ys).astype(np.float32)
        # ridge (4 outputs sharing X'X), alpha per target on validation; then refit on the whole sample
        def gram(ix):
            G = np.zeros((1 + L39 * len(CH),) * 2)
            V = np.zeros((1 + L39 * len(CH), len(TG)))
            for a in range(0, len(ix), 20_000):
                j = ix[a:a + 20_000]
                F = np.column_stack([np.ones(len(j)), Xget(j).reshape(len(j), -1)])
                G += F.T @ F
                V += F.T @ Y[rows[j]]
            return G, V

        Gtr, Vtr = gram(tr)
        best_a = []
        Bva = {a: np.column_stack([ridge_fit(Gtr, Vtr[:, t], a) for t in range(len(TG))]) for a in ALPHAS}
        sse = {a: np.zeros(len(TG)) for a in ALPHAS}
        for c0 in range(0, len(va), 10_000):
            j = va[c0:c0 + 10_000]
            Fv = np.column_stack([np.ones(len(j)), Xget(j).reshape(len(j), -1)])
            for a in ALPHAS:
                sse[a] += ((Y[rows[j]] - Fv @ Bva[a]) ** 2).sum(0)
            del Fv
        for t in range(len(TG)):
            best_a.append(min(ALPHAS, key=lambda a: sse[a][t]))
        Gs, Vs = gram(samp)
        Bridge = np.column_stack([ridge_fit(Gs, Vs[:, t], best_a[t]) for t in range(len(TG))])
        pred = {"ridge": np.concatenate([np.column_stack([np.ones(len(j)), Xget(j).reshape(len(j), -1)]) @ Bridge
                                         for j in np.array_split(ite, max(1, len(ite) // 20_000))])}
        # log-HAR (RV targets) on the same sample
        Hs = np.column_stack([np.ones(len(samp)), har[rows[samp]]])
        Bh = np.linalg.lstsq(Hs, Y[rows[samp]][:, 2:], rcond=None)[0]
        pred["har"] = np.column_stack([np.ones(len(ite)), har[rows[ite]]]) @ Bh
        info = {}
        for nm, M in (("dlinear", DLinear()), ("patchtst", PatchTST())):
            torch.manual_seed(B.SEED)
            info[nm] = train(M, Xget, Yn, tr, va, torch, epochs=15, batch=1024)
            info[nm]["params"] = int(sum(p.numel() for p in M.parameters()))
            pred[nm] = predict(M, Xget, ite, torch) * ys + ym
            print(seg, nm, info[nm]["epochs"], info[nm]["best_val"], flush=True)
        yt = Y[rows[ite]]
        tab = {"alpha": best_a, "train": info, "n_sample": len(samp), "n_test": len(ite), "mse": {}, "dm": {}, "mcs": {}}
        for ti, t in enumerate(TG):
            comp = "ridge" if ti < 2 else "har"
            cpred = pred["ridge"][:, ti] if ti < 2 else pred["har"][:, ti - 2]
            _, lc = daily_loss((yt[:, ti] - cpred) ** 2, ts[ite])
            losses = {comp: lc}
            if ti >= 2:
                _, losses["ridge"] = daily_loss((yt[:, ti] - pred["ridge"][:, ti]) ** 2, ts[ite])
            for nm in ("dlinear", "patchtst"):
                _, lm = daily_loss((yt[:, ti] - pred[nm][:, ti]) ** 2, ts[ite])
                losses[nm] = lm
                dm = C.dm_daily(lc, lm)
                tab["dm"][f"{nm}_{t}"] = dm
                cells[(nm, t)][seg] = {"est": float(dm["mean"]), "z": dm["t"], "p": dm["p"], "p_opp": 1 - dm["p"] if np.isfinite(dm["p"]) else np.nan,
                                       "comparator": comp, "mse_model": float(lm.mean()), "mse_comp": float(lc.mean()), "days": dm["n"]}
            tab["mse"][t] = {k: float(v.mean()) for k, v in losses.items()}
            try:
                from arch.bootstrap import MCS

                names = list(losses)
                mcs = MCS(np.column_stack([losses[k] for k in names]), size=0.10, reps=999, block_size=5, method="R", seed=B.SEED)
                mcs.compute()
                tab["mcs"][t] = [names[i] for i in mcs.included]
            except Exception as ex:                          # pragma: no cover
                tab["mcs"][t] = str(ex)
        tabs[seg] = tab
        print(seg, json.dumps(tab["mse"], default=float), flush=True)
        part.write_text(json.dumps({"tabs": tabs, "cells": {f"{m}|{t}": {k: v for k, v in c.items() if k in ("IS", "HO")}
                                                             for (m, t), c in cells.items()}}, default=float), encoding="utf-8")
        del pred
    out["tables"].update(tabs)
    out["cells"] = list(cells.values())
    save("H-RELX-39", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h38", "h39"])
    ap.add_argument("--fold", default=None)
    a = ap.parse_args()
    r = h38() if a.cmd == "h38" else h39(only=a.fold)
    print(json.dumps([{k: v for k, v in c.items() if k in ("cell", "IS", "HO")} for c in r["cells"]], default=float)[:3000])


if __name__ == "__main__":
    main()
