"""AUD-NU: the frozen Student-t tails (config/settings.yaml risk_sigma.nu: 4h 3.53, 1d 3.57) with the stop sigma in force
(robust_bc: the H-SIGMA-1 switch gate failed on 2026-12-11), scored by the k-sigma breach count.

z_b = ln(C_b / C_{b-1}) / sigma_b, sigma_b = the robust_bc forecast for bar b made at the close of b - 1 (tailx.data
house_frame + standardise: the path D-TAILX-0 reproduced against risk.sigma.sigma_risk). Implied count = sum over valid
bars of P(|X| > k) for a unit-variance t with the frozen nu.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
     "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()


def zs(sym: str, freq: str, as_of: datetime = C.AS_OF) -> dict:
    from ai_trader.research.tailx.data import house_frame, lake_bars, standardise

    return standardise(house_frame(lake_bars(sym, freq, as_of=as_of)))


def reproduce_points() -> list[dict]:
    """risk.sigma.sigma_risk (spec in force) at 3 dates x 2 horizons vs the frame route's sigma for the bar open then."""
    from ai_trader.risk.sigma import sigma_risk

    out = []
    for sym, when in (("BTCUSDT", datetime(2023, 3, 15, 9, 30, tzinfo=UTC)), ("SOLUSDT", datetime(2025, 8, 4, 13, 10, tzinfo=UTC)),
                      ("LINKUSDT", datetime(2026, 11, 20, 2, 5, tzinfo=UTC))):
        for h in ("4h", "1d"):
            r = sigma_risk(sym, h, when)
            s = zs(sym, h)
            k = int(np.searchsorted(s["ev"], int(when.timestamp() * 1000), side="right")) - 1   # the bar open at `when`
            mine = float(s["sig"][k]) if 0 <= k < len(s["sig"]) else float("nan")
            # sig of the bar open at `when` is the forecast made at the close of the previous bar = sigma_risk's value
            # (when the bar open at `when` is not yet in the lake, standardise has no row for it: use the last row's next)
            if not (0 <= k < len(s["sig"])) or s["ev"][k] + {"4h": 4, "1d": 24}[h] * C.H1 <= int(when.timestamp() * 1000):
                mine = float("nan")
            out.append({"symbol": sym, "horizon": h, "as_of": when.isoformat(), "sigma_risk": r.sigma, "spec": r.spec, "nu": r.nu,
                        "frame": mine, "ok": bool(np.isfinite(mine) and abs(mine - r.sigma) <= 1e-9 * max(1.0, abs(r.sigma)))})
    return out


def panel(freq: str, symbols: list[str] = L) -> pl.DataFrame:
    rows = []
    for s in symbols:
        z = zs(s, freq)
        if len(z["ev"]) == 0:
            continue
        rows.append(pl.DataFrame({"symbol": [s] * len(z["ev"]), "ev": z["ev"], "z": z["z"], "valid": z["valid"]}))
    p = pl.concat(rows).filter(pl.col("valid"))
    return p.with_columns((pl.col("ev") // C.DAY).alias("day"), (pl.col("ev") // (7 * C.DAY)).alias("week"))


def counts() -> dict:
    out = {}
    for h in ("4h", "1d"):
        p = panel(h)
        for name, (lo, hi) in (("IS", C.NU_IS), ("HO", C.NU_HO)):
            q = p.filter((pl.col("ev") >= lo) & (pl.col("ev") < hi))
            out[f"{h}_{name}"] = {"bars": int(q.height), "days": int(q["day"].n_unique()), "symbols": int(q["symbol"].n_unique()),
                                  "implied_k4": float(q.height * C.t_tail(4.0, C.NU[h]))}
    return out


def ratio_stat(p: pl.DataFrame, h: str, lo: int, hi: int, *, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """Observed / implied breach ratio per k, block bootstrap by UTC day (4h) or UTC week (1d)."""
    q = p.filter((pl.col("ev") >= lo) & (pl.col("ev") < hi))
    grp = q["day" if h == "4h" else "week"].to_numpy()
    out = {"bars": int(q.height), "clusters": int(len(np.unique(grp))) if q.height else 0}
    az = np.abs(q["z"].to_numpy())
    for k in C.NU_KS:
        pk = C.t_tail(k, C.NU[h])
        obs = (az > k).astype(float)
        exp_ = np.full(len(az), pk)
        r = float(obs.sum() / exp_.sum()) if len(az) else float("nan")
        d = C.cluster_boot_ratio(obs, exp_, grp, n_boot=n_boot, seed=seed) if len(az) else np.array([np.nan])
        lo_b, hi_b = C.NU_BAND
        p_over = float((1 + np.sum(d <= hi_b)) / (len(d) + 1))     # H1 ratio > 1.25
        p_under = float((1 + np.sum(d >= lo_b)) / (len(d) + 1))    # H1 ratio < 0.8
        out[f"k{k:g}"] = {"observed": int(obs.sum()), "implied": float(exp_.sum()), "ratio": r, "ci90": [float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))],
                          "p_over": p_over, "p_under": p_under, "p": min(p_over, p_under), "direction": "over" if p_over <= p_under else "under",
                          "inside_band": bool(np.quantile(d, 0.05) >= lo_b and np.quantile(d, 0.95) <= hi_b),
                          "implied_rate": pk, "observed_rate": float(obs.mean()) if len(az) else None}
    # descriptive: the nu that would match the observed 4 sigma rate (unit-variance t)
    from scipy.optimize import brentq

    rate = out["k4"]["observed_rate"]
    try:
        out["nu_matching_k4"] = float(brentq(lambda v: C.t_tail(4.0, v) - rate, 2.05, 200.0)) if rate else None
    except ValueError:
        out["nu_matching_k4"] = None
    return out
