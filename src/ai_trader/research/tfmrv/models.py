"""TFMRV forecasters (frozen at the premise commit). Every forecast is a variance for the UTC day starting at the origin t.

PANEL HAR (OSA-PANELHAR-L's frozen statement, 5fa9c7b): ln RV(d+1) = a_i + b_d ln RV_d + b_w ln RV_w + b_m ln RV_m + e (RV_w the
mean of the last 5 daily RV, RV_m of the last 22); b pooled by OLS over every coin with >= 180 complete days of history at
the fit time, on rows whose target day ends at or before the fit time; refitted every Monday 00:00 UTC and held for the week;
a_i = (n_i abar_i + 60 a_pool) / (n_i + 60), abar_i the coin's mean residual-implied intercept over its n_i available rows;
forecast exp(fit + s^2 / 2), s^2 the pooled residual variance. Implemented from per-coin cumulative cross-products, so pool
subsets (the premise's equal-accuracy pairs) cost nothing.

TRANSFORMER (the ideation's size): per origin, the 30 complete days before t; channels ln RV, ln log-range, ln(1 + quote
value) each centred and scaled by its own window mean / sd (per-window scaling, sd floored at 0.05), plus age as
ln(1 + age) / ln(731) clipped to [0, 1]; a linear embedding to d 16 plus a learned position embedding, 2 encoder layers (2 heads,
feed-forward 32, dropout 0.1), the last position to a Gaussian head (mean, log variance) of the scaled next-day ln RV; loss:
Gaussian NLL. Trained at each monthly origin on windows whose target day ends at or before the month start (purged), all
by1h-new coins of any age (pooled), up to 20,000 windows drawn uniformly with the seed, 4 epochs, AdamW (lr 2e-3, wd 1e-4),
batch 512, CPU, 1 thread. Forecast exp(m + s mu + s^2 exp(lv) / 2); the 5-seed ensemble is the mean of the 5 variance
forecasts. permute=True (the ideation's no-signal null): training windows are paired with targets of other random rows.

LightGBM (arm): ln RV(d+1) on the HAR inputs plus ln(1 + age); 200 trees, 15 leaves, lr 0.05, min 100 rows per leaf, subsample
0.8 (seeded), 1 thread; forecast exp(pred + s^2 / 2), s^2 the training residual variance; refitted monthly on the purged rows.
Ridge (arm): the same inputs, standardised, alpha 1.0, refitted monthly.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.tfmrv import common as C


# ============================================================================ panel HAR
def mondays(lo_ms: int, hi_ms: int) -> np.ndarray:
    m0 = datetime(2024, 12, 2, tzinfo=UTC)                  # a Monday
    t = C.ms(m0)
    out = []
    while t < hi_ms:
        if t >= lo_ms - 7 * C.DAY:
            out.append(t)
        t += 7 * C.DAY
    return np.asarray(out, np.int64)


class PanelHAR:
    def __init__(self, D, fit_times: np.ndarray):
        self.D = D
        self.F = np.asarray(fit_times, np.int64)
        Xh = D.har_x()
        self.Xh = Xh
        n = D.n
        y = np.full(n, np.nan)
        y[:-1] = np.where(D.has_next[:-1], D.lrv[1:], np.nan)
        ok = np.isfinite(Xh).all(axis=1) & np.isfinite(y)
        Z = np.column_stack([np.ones(n), Xh, y])
        Z[~ok] = 0.0
        T = D.day + 2 * C.DAY                                # target day end
        ncoin = len(D.syms)
        self.S = np.zeros((len(self.F), ncoin, 5, 5))
        self.hist = np.zeros((len(self.F), ncoin))
        for ci, s in enumerate(D.syms):
            a, b = D.start[s]
            zz = Z[a:b, :, None] * Z[a:b, None, :]
            cum = np.concatenate([np.zeros((1, 5, 5)), np.cumsum(zz, axis=0)])
            k = np.searchsorted(T[a:b], self.F, side="right")
            self.S[:, ci] = cum[k]
            kd = np.searchsorted(D.day[a:b] + C.DAY, self.F, side="right")   # complete days known at F
            ch = np.concatenate([[0], np.cumsum(np.isfinite(D.lrv[a:b]))])
            self.hist[:, ci] = ch[kd]

    def fits(self, pool_coins: np.ndarray | None = None) -> dict:
        """Per fit time: b (4,), s2, coin intercepts a_i (ncoin,). pool_coins: boolean mask over coins allowed in the pool."""
        pool = self.hist >= C.POOL_MIN_DAYS
        if pool_coins is not None:
            pool = pool & pool_coins[None, :]
        B = np.full((len(self.F), 4), np.nan)
        s2 = np.full(len(self.F), np.nan)
        A = np.full((len(self.F), self.S.shape[1]), np.nan)
        for k in range(len(self.F)):
            M = self.S[k][pool[k]].sum(axis=0)
            if M[0, 0] < 500:
                continue
            XtX, Xty, yty = M[:4, :4], M[:4, 4], M[4, 4]
            try:
                b = np.linalg.solve(XtX, Xty)
            except np.linalg.LinAlgError:
                continue
            B[k] = b
            s2[k] = (yty - 2 * b @ Xty + b @ XtX @ b) / max(M[0, 0] - 4, 1)
            Sk = self.S[k]
            ni = Sk[:, 0, 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                abar = (Sk[:, 0, 4] - Sk[:, 0, 1:4] @ b[1:]) / ni
            abar = np.where(ni > 0, abar, 0.0)
            A[k] = (ni * abar + C.SHRINK_K * b[0]) / (ni + C.SHRINK_K)
        return {"b": B, "s2": s2, "a": A}

    def forecast(self, rows: np.ndarray, fit: dict) -> np.ndarray:
        D = self.D
        t = D.t_origin[rows]
        k = np.searchsorted(self.F, t, side="right") - 1
        ci = D.coin[rows]
        good = k >= 0
        out = np.full(len(rows), np.nan)
        kk = np.where(good, k, 0)
        b = fit["b"][kk]
        lf = fit["a"][kk, ci] + (b[:, 1:] * self.Xh[rows]).sum(axis=1) + 0.5 * fit["s2"][kk]
        out[good] = np.exp(lf[good])
        return out


# ============================================================================ transformer
def _torch():
    import torch

    torch.set_num_threads(1)
    return torch


def windows(D, rows: np.ndarray):
    """(B, 30, 4) scaled inputs, window mean / sd of ln RV."""
    idx = rows[:, None] + np.arange(-(C.WIN - 1), 1)[None, :]
    x = D.X[idx].astype(np.float32)                           # (B, 30, 3)
    m = x.mean(axis=1, keepdims=True)
    s = np.maximum(x.std(axis=1, keepdims=True), 0.05)
    z = (x - m) / s
    age = np.clip(np.log1p(np.maximum(D.age[idx], 0.0)) / math.log(731.0), 0.0, 1.0).astype(np.float32)[..., None]
    return np.concatenate([z, age], axis=2), m[:, 0, 0], s[:, 0, 0]


def make_model(seed: int):
    torch = _torch()
    nn = torch.nn
    torch.manual_seed(seed)

    class TFM(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(4, C.TF["d_model"])
            self.pos = nn.Parameter(torch.zeros(C.WIN, C.TF["d_model"]))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(C.TF["d_model"], C.TF["nhead"], C.TF["ff"], dropout=C.TF["dropout"], batch_first=True)
            self.enc = nn.TransformerEncoder(layer, C.TF["layers"], enable_nested_tensor=False)
            self.head = nn.Linear(C.TF["d_model"], 2)

        def forward(self, x):
            h = self.enc(self.inp(x) + self.pos)
            o = self.head(h[:, -1])
            return o[:, 0], o[:, 1].clamp(-8.0, 4.0)

    return TFM()


def train_tfm(D, rows: np.ndarray, seed: int, permute: bool = False) -> tuple[object, dict]:
    torch = _torch()
    rng = np.random.default_rng(seed)
    if len(rows) > C.TF["max_train"]:
        rows = np.sort(rng.choice(rows, C.TF["max_train"], replace=False))
    tgt_rows = rows.copy()
    if permute:
        tgt_rows = rng.permutation(rows)
    x, m, s = windows(D, rows)
    _, m2, s2 = windows(D, tgt_rows) if permute else (None, m, s)
    y = D.lrv[tgt_rows + 1]
    yz = ((y - m2) / s2).astype(np.float32) if permute else ((y - m) / s).astype(np.float32)
    X = torch.from_numpy(x)
    Y = torch.from_numpy(yz)
    model = make_model(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=C.TF["lr"], weight_decay=C.TF["wd"])
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    losses = []
    model.train()
    for _ in range(C.TF["epochs"]):
        perm = torch.randperm(len(Y), generator=g)
        tot = 0.0
        for i in range(0, len(Y), C.TF["batch"]):
            j = perm[i:i + C.TF["batch"]]
            mu, lv = model(X[j])
            loss = 0.5 * (lv + (Y[j] - mu) ** 2 / lv.exp()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        losses.append(tot / len(Y))
    return model, {"n_train": int(len(Y)), "sec": time.perf_counter() - t0, "loss_by_epoch": losses,
                   "params": int(sum(p.numel() for p in model.parameters()))}


def predict_tfm(model, D, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(variance forecast, mean of ln RV, sd of ln RV) per row."""
    torch = _torch()
    model.eval()
    x, m, s = windows(D, rows)
    mus, lvs = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 4096):
            mu, lv = model(torch.from_numpy(x[i:i + 4096]))
            mus.append(mu.numpy())
            lvs.append(lv.numpy())
    mu = np.concatenate(mus) if mus else np.zeros(0)
    lv = np.concatenate(lvs) if lvs else np.zeros(0)
    mean = m + s * mu
    sd = s * np.exp(0.5 * lv)
    return np.exp(mean + 0.5 * sd**2), mean, sd


# ============================================================================ tabular arms
def tab_x(D, Xh: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.column_stack([Xh[rows], np.log1p(np.maximum(D.age[rows], 0.0))])


def fit_lgbm(D, Xh, rows_tr: np.ndarray, rows_te: np.ndarray, seed: int) -> np.ndarray:
    import lightgbm as lgb

    y = D.lrv[rows_tr + 1]
    m = lgb.LGBMRegressor(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=100, subsample=0.8, subsample_freq=1,
                          random_state=seed, n_jobs=1, verbose=-1)
    Xtr = tab_x(D, Xh, rows_tr)
    m.fit(Xtr, y)
    s2 = float(np.var(y - m.predict(Xtr)))
    return np.exp(m.predict(tab_x(D, Xh, rows_te)) + 0.5 * s2)


def fit_ridge(D, Xh, rows_tr: np.ndarray, rows_te: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = D.lrv[rows_tr + 1]
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    Xtr = tab_x(D, Xh, rows_tr)
    m.fit(Xtr, y)
    s2 = float(np.var(y - m.predict(Xtr)))
    return np.exp(m.predict(tab_x(D, Xh, rows_te)) + 0.5 * s2)
