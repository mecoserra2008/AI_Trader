"""NNE data: the NNX panel (research/nnx_data.py, same features, same point-in-time rules, same 2026-12-04 22:40 snapshot)
built into NNE's own cache, and the batches every NNE model reads.

    PYTHONIOENCODING=utf-8 uv run python scripts/ops/governor.py run --mb 1000 --slots light --threads 2 --name nne -- \
        uv run python -m ai_trader.research.nne.data build

Stage 1 stores ONLY the in-sample view (validity.insample_view: hours with t + 24 h <= 2026-07-01, targets masked per
horizon), X in float16, compressed: data/research/nne/cache/panel_is.npz. The full panel and the per-symbol row files are
deleted after the cut, so no stage-1 file holds a clean_holdout label. Generation 1 rebuilds the full panel when the
Thresholdout / confirm step needs it.

Row features: nnx_study.design (per-token X, market block M, sector one-hot; 68 inputs). Sequence features (per hour, per
token, SEQ_X from X plus SEQ_M from M broadcast): the window X[t-L+1 .. t] (all known at the open of hour t). Future window
(JEPA targets only, inside training folds): rows t+1 .. t+24 of the same features (bars t .. t+23). Regime gate inputs:
v0 1h cell one-hot (0..9), v0 vol state, UTC weekend flag.
"""

from __future__ import annotations

import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ai_trader.research import nnx_data as D
from ai_trader.research.nne import validity as V

SEQ_X = ("ret1_z", "rel1_z", "lu_1", "lsig2", "lfac", "jump24", "fund_z90", "oi4", "hod_sin", "hod_cos")
SEQ_M = ("mkt_r1_z", "mkt_lu1")
N_CELLS = 10


def root() -> Path:
    from ai_trader.core.config import load

    p = load().root / "data" / "research" / "nne"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache() -> Path:
    p = root() / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def nne_cache():
    """Redirect nnx_data's cache directory to NNE's (NNX's own cache, used by the running Kronos job, is never written)."""
    old = D.cache
    D.cache = cache
    try:
        yield
    finally:
        D.cache = old


def build() -> dict:
    out = cache() / "panel_is.npz"
    if out.is_file():
        return load_insample()
    with nne_cache():
        P = D.build()
    S = V.insample_view(P)
    del P
    keep = {k: v for k, v in S.items() if isinstance(v, np.ndarray)}
    keep["X"] = keep["X"].astype(np.float16)
    np.savez_compressed(out, **keep)
    meta = {"source": "nnx_data.build (redirected cache)", "as_of": D.AS_OF.isoformat(), "hours": int(len(keep["ts"])),
            "first": str(np.datetime64(int(keep["ts"][0]), "us")), "last": str(np.datetime64(int(keep["ts"][-1]), "us")),
            "symbols": keep["symbols"].tolist(), "X_dtype": "float16", "sealed": True,
            "data_hash": V.data_hash(keep["ts"], keep["present"], meta={"features": keep["features"].tolist()})}
    (cache() / "panel_is.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for f in list(cache().glob("rows_*.parquet")) + [cache() / "panel.npz"]:
        f.unlink(missing_ok=True)
    print(json.dumps(meta, indent=1), flush=True)
    return load_insample()


def load_insample() -> dict:
    d = np.load(cache() / "panel_is.npz", allow_pickle=False)
    P = {k: d[k] for k in d.files}
    V.assert_insample(P["ts"][np.isfinite(P["Z"][..., 2]).any(1)], 24)
    P["sealed"] = True
    return P


# ------------------------------------------------------------------ rows and batches


def rows(P: dict, sub: float | None = 1 / 3, seed: int = 20261112) -> tuple[np.ndarray, np.ndarray]:
    """Complete-case rows (present, z_1 label finite, desk sigma finite); deterministic subsample as NNX's training rows."""
    ok = P["present"] & np.isfinite(P["Z"][..., 0]) & np.isfinite(P["s"])
    if P.get("sealed"):
        ok &= V.insample_mask(P["ts"], V.MAX_H)[:, None]  # strict rule: every horizon's label closed by the cutoff
    ti, ni = np.nonzero(ok)
    if sub is not None:
        m = np.random.default_rng(seed).random(len(ti)) < sub
        ti, ni = ti[m], ni[m]
    return ti.astype(np.int64), ni.astype(np.int64)


def seq_cols(P: dict) -> tuple[list[int], list[int]]:
    names = P["features"].tolist()
    from ai_trader.ml import xs_net as xs

    return [names.index(c) for c in SEQ_X], [list(xs.MKT_FEATURES).index(c) for c in SEQ_M]


class Batcher:
    """Builds model batches for row indices. Standardisation statistics come from the fit rows only (`fit_idx`).

    The raw design (rows x inputs; nnx_study.design, optionally + `extra` columns) is kept once (float16 when shared via
    `design`) and standardised lazily per batch: (x - mu) / sd, missing -> 0, clip +/- clip (NNX's Std rule)."""

    def __init__(self, P: dict, ti: np.ndarray, ni: np.ndarray, fit_idx: np.ndarray, L: int = 0, future: bool = False,
                 regime: bool = False, ext: np.ndarray | None = None, clip: float = 6.0, design: np.ndarray | None = None,
                 extra: np.ndarray | None = None, v0vol: np.ndarray | None = None, SX: np.ndarray | None = None,
                 SM: np.ndarray | None = None) -> None:
        from ai_trader.research import nnx_study as ns

        self.P, self.ti, self.ni, self.L, self.future, self.regime, self.ext = P, ti, ni, L, future, regime, ext
        D = design if design is not None else ns.design(P, ti, ni)
        self.D, self.E = D, extra  # extra columns are kept separately (no concatenated copy: memory)
        n = D.shape[1] + (0 if extra is None else extra.shape[1])
        self.mu_x, self.sd_x = np.zeros(n, dtype=np.float32), np.ones(n, dtype=np.float32)
        for j in range(n):
            c = (D[fit_idx, j] if j < D.shape[1] else extra[fit_idx, j - D.shape[1]]).astype(np.float64)
            c = c[np.isfinite(c)]
            if len(c):
                sd = c.std()
                self.mu_x[j] = c.mean()
                self.sd_x[j] = sd if np.isfinite(sd) and sd > 0 else 1.0
        self.Y = P["Z"][ti, ni].astype(np.float32)
        self.ts = P["ts"][ti]
        self.clip = clip
        if L or future:
            cx, cm = seq_cols(P)
            self.cx, self.cm = cx, cm
            # (T, N, 10) compact copy: windows never touch the full X (shared from the caller when given)
            self.SX = SX if SX is not None else np.ascontiguousarray(P["X"][..., cx])
            self.SM = SM if SM is not None else np.ascontiguousarray(P["M"][:, cm])
            Xs = self.SX[ti[fit_idx], ni[fit_idx]].astype(np.float32)
            Ms = self.SM[ti[fit_idx]].astype(np.float32)
            S = np.concatenate([Xs, Ms], 1)
            self.mu = np.nanmean(S, 0)
            sd = np.nanstd(S, 0)
            self.sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        if regime:
            cell = P["cell"][ti, ni].astype(int)
            names = P["features"].tolist()
            vol = v0vol if v0vol is not None else P["X"][ti, ni, names.index("v0_vol")].astype(np.float32)
            dow = ((P["ts"][ti] // V.DAY) + 3) % 7  # 1970-01-01 was a Thursday (0 = Monday)
            R = np.zeros((len(ti), N_CELLS + 2), dtype=np.float32)
            R[np.arange(len(ti)), np.clip(cell, 0, N_CELLS - 1)] = 1
            R[:, N_CELLS] = np.nan_to_num(vol)
            R[:, N_CELLS + 1] = dow >= 5
            self.R = R

    @property
    def n_in(self) -> int:
        return int(self.D.shape[1] + (0 if self.E is None else self.E.shape[1]))

    def xs(self, idx: np.ndarray) -> np.ndarray:
        x = self.D[idx].astype(np.float32)
        if self.E is not None:
            x = np.concatenate([x, self.E[idx].astype(np.float32)], 1)
        x = (x - self.mu_x) / self.sd_x
        x[~np.isfinite(x)] = 0.0
        return np.clip(x, -self.clip, self.clip)

    @property
    def X(self) -> np.ndarray:
        """Full standardised matrix (small slices / tests only)."""
        return self.xs(np.arange(self.D.shape[0]))

    def _window(self, t: np.ndarray, n: np.ndarray, offs: np.ndarray) -> np.ndarray:
        T = self.SX.shape[0]
        tt = t[:, None] + offs[None, :]
        okt = (tt >= 0) & (tt < T)
        tc = np.clip(tt, 0, T - 1)
        xs = self.SX[tc, n[:, None]].astype(np.float32)
        ms = self.SM[tc].astype(np.float32)
        w = (np.concatenate([xs, ms], -1) - self.mu) / self.sd
        w[~okt] = 0.0
        w[~np.isfinite(w)] = 0.0
        return np.clip(w, -self.clip, self.clip)

    def batch(self, idx: np.ndarray) -> dict:
        torch = __import__("torch")
        b = {"x": torch.as_tensor(self.xs(idx)), "y": torch.as_tensor(self.Y[idx])}
        t, n = self.ti[idx], self.ni[idx]
        if self.L:
            b["seq"] = torch.as_tensor(self._window(t, n, np.arange(-self.L + 1, 1)))
        if self.future:
            b["fut"] = torch.as_tensor(self._window(t, n, np.arange(1, 25)))
        if self.regime:
            b["reg"] = torch.as_tensor(self.R[idx])
        if self.ext is not None:
            b["ext"] = torch.as_tensor(self.ext[idx].astype(np.float32))
        return b

    @property
    def fs(self) -> int:
        return len(SEQ_X) + len(SEQ_M)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build()
    elif sys.argv[1:2] == ["clean"]:
        shutil.rmtree(cache(), ignore_errors=True)
