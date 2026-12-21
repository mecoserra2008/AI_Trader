"""NNX-Q 4h dispersion ratio for the risk-inputs shadow (risk_inputs.v1). SHADOW ONLY.

At origin t = floor_hour(as_of) (inputs from bars closed by t, i.e. <= t-1, the NNX timing), for every universe-L token:
  q    = mean over the 3 seeds of the frozen quarterly NNX-Q (data/research/nnx/models/nnxq_<tag>.pt, newest tag <= as_of)
         quantiles of z_4h = R(t, 4) / (2 s_t) (TAUS 0.05 .. 0.95)
  B0   = the same quarter's desk Student-t for z_4h: scale_t exp(lfac4 / 2), nu (data/research/nnx/cache/walk/q_<tag>.npz b0)
  rho  = (q95 - q05)_NNX / (q95 - q05)_B0          (> 1: the network expects more 4h dispersion than the desk sigma prices)
Inputs are rebuilt point in time with the NNX feature code itself: nnx_data.symbol_rows (AS_OF patched to as_of, a temporary
cache directory, the origin row appended with fpt.forward.extend_to so that row t uses bars <= t-1 only) and
nnx_data.assemble32 on the last ASSEMBLE_H hours; standardisation with the model's own mu / sd, missing -> 0, clip 6.
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "data" / "research" / "nnx" / "models"
WALK = ROOT / "data" / "research" / "nnx" / "cache" / "walk"
ASSEMBLE_H = 3000      # fund_z90 needs 2160 + 1 lagged hours, betas 720
CLIP = 6.0
H4 = 1                 # horizon index of 4h in (1, 4, 24)


def origin_of(as_of: datetime) -> datetime:
    a = as_of.astimezone(UTC)
    return a.replace(minute=0, second=0, microsecond=0)


def model_for(as_of: datetime) -> tuple[str, Path]:
    """Newest frozen quarterly model whose quarter has started by as_of (it was trained on rows <= tag - 2 days)."""
    tags = sorted(p.stem.split("_", 1)[1] for p in MODELS.glob("nnxq_*.pt"))
    ok = [t for t in tags if datetime.fromisoformat(t).replace(tzinfo=UTC) <= as_of.astimezone(UTC)]
    if not ok:
        raise FileNotFoundError("no NNX-Q model at or before as_of")
    return ok[-1], MODELS / f"nnxq_{ok[-1]}.pt"


def b0_spread(nu: float, scale: float, lfac4: np.ndarray) -> np.ndarray:
    from scipy.stats import t as st

    return (st.ppf(0.95, nu) - st.ppf(0.05, nu)) * scale * np.exp(np.asarray(lfac4, float) / 2)


def rho_from(q4: np.ndarray, nu: float, scale: float, lfac4: np.ndarray) -> np.ndarray:
    """(N, 7) NNX-Q 4h quantiles -> dispersion ratio vs the desk t."""
    return (q4[:, 6] - q4[:, 0]) / b0_spread(nu, scale, lfac4)


def rows_at(as_of: datetime, lake) -> dict[str, pl.DataFrame]:
    """NNX token rows for every universe-L symbol, as known at as_of, with the origin row appended; last ASSEMBLE_H hours."""
    from ai_trader.research import nnx_data as D
    from ai_trader.research import xs_network_study as xsn
    from ai_trader.research.fpt.forward import extend_to

    org = origin_of(as_of)
    o_us = int(org.timestamp() * 1e6)
    lo = org - timedelta(hours=ASSEMBLE_H)
    saved = (D.AS_OF, D.cache, xsn.token_rows)
    orig_tr = xsn.token_rows
    out = {}
    with tempfile.TemporaryDirectory(prefix="risk_shadow_nnx_") as tmp:
        try:
            D.AS_OF = as_of.astimezone(UTC)
            D.cache = lambda: Path(tmp)
            xsn.token_rows = lambda base: orig_tr(extend_to(base.filter(pl.col("close_ts") <= org), o_us))
            for s in D.universe():
                if "SPY" in s.upper():
                    continue
                r = D.symbol_rows(s, lake)
                if r is None:
                    continue
                out[s] = r.filter(pl.col("event_ts") >= lo)
        finally:
            D.AS_OF, D.cache, xsn.token_rows = saved
    return out


def rho_at(as_of: datetime, lake=None) -> dict:
    import torch

    from ai_trader.ml import nnx as nx
    from ai_trader.ml import xs_net as xs
    from ai_trader.research import nnx_data as D
    from ai_trader.research import xs_network_study as xsn

    if lake is None:
        from ai_trader.storage.lake import Lake

        lake = Lake()
    tag, mp = model_for(as_of)
    ck = torch.load(mp, weights_only=False)
    nu, scale = (float(v) for v in np.load(WALK / f"q_{tag}.npz")["b0"][H4])
    org = origin_of(as_of)
    o_us = int(org.timestamp() * 1e6)
    rows = rows_at(as_of, lake)
    syms = [s for s in D.universe() if "SPY" not in s.upper()]
    P = D.assemble32(rows, syms, n_extra=len(D.TIER_A_EXTRA))
    oi = np.flatnonzero(P["ts"] == o_us)
    if not len(oi):
        return {"model": tag, "origin": org.isoformat(), "tokens": {}, "error": "origin row missing"}
    oi = int(oi[0])
    names = list(P["features"])
    n0 = len(names)
    X = P["X"][oi].astype(np.float64)                                   # (N, 38 + 5)
    for k, c in enumerate(D.TIER_A_EXTRA):
        for j, s in enumerate(syms):
            r = rows.get(s)
            if r is None:
                continue
            m = r.filter(pl.col("event_ts").dt.epoch("us") == o_us)
            X[j, n0 + k] = float(m[c][0]) if m.height and m[c][0] is not None else np.nan
    present = P["present"][oi]
    X[~present] = np.nan
    sec = [x if x in D.SECTORS else "other" for x in xsn.sectors(syms)]
    oh = np.zeros((len(syms), len(D.SECTORS)))
    oh[np.arange(len(syms)), [D.SECTORS.index(x) for x in sec]] = 1.0
    full = np.concatenate([X, np.broadcast_to(P["M"][oi], (len(syms), P["M"].shape[1])), oh], axis=1)
    want = [*names, *D.TIER_A_EXTRA, *xs.MKT_FEATURES, *[f"sec_{s}" for s in D.SECTORS]]
    if want != list(ck["inputs"]):
        raise ValueError("NNX-Q input order mismatch")
    Z = (full - np.asarray(ck["mu"])) / np.asarray(ck["sd"])
    Z = np.clip(np.where(np.isfinite(Z), Z, 0.0), -CLIP, CLIP).astype(np.float32)
    meta = {"n_in": int(ck["n_in"]), "hidden": tuple(ck["cfg"]["hidden"])}
    q = np.mean([nx.predict(nx.Fit("qnet", st, meta, 0.0, 0), Z) for st in ck["states"]], axis=0)   # (N, 3, 7)
    lf4 = X[:, names.index("lfac4")]
    rho = rho_from(q[:, H4], nu, scale, lf4)
    toks = {}
    for j, s in enumerate(syms):
        if present[j] and np.isfinite(rho[j]):
            toks[s] = {"rho": float(rho[j]), "q05": float(q[j, H4, 0]), "q95": float(q[j, H4, 6]), "lfac4": float(lf4[j])}
    return {"model": tag, "origin": org.isoformat(), "b0_4h": {"nu": nu, "scale": scale}, "n_present": int(present.sum()), "tokens": toks}
