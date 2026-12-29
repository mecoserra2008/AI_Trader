"""D-TCAL-2 shadow path: the v2 option quoted half-spread next to OPTW2 v1. SHADOW ONLY.

Nothing in svix_fwd (research/svix/forward.py), any forward loop or the desk imports this module, and it must stay that way:
H-SVIX-F1 is a registered forward read on OPTW2 v1, and changing its cost model would void it (principle 8). Use it for
side-by-side columns in new, separately registered reads only.

Status after D-TCAL-2 (research/reports/tcal2_2026-12-29.md): v2 FAILED the out-of-sample criterion on the recorder
(7-day ATM median |log error| 0.81 BTC / 0.60 ETH against 0.20). It is not a recommended replacement.

    from ai_trader.research.tcal2 import shadow
    shadow.pair("BTC", day, mid, S, K, F, dte, iv, hour=8)   # {"v1": ..., "v2": ..., "ratio": v2 / v1}
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np

from ai_trader.research.optw2 import cost as CO
from ai_trader.research.tcal2 import common as C

STATUS = "shadow only; failed the D-TCAL-2 out-of-sample criterion; never wire into svix_fwd, a loop or the desk"
VERSIONS = {"v2": "models", "v2r": "alternate_v2r_trailing12"}
_CACHE: dict = {}


def model_v2(path=None) -> dict:
    key = str(path or C.MODEL_PATH)
    if key not in _CACHE:
        _CACHE[key] = json.loads(open(key, encoding="utf-8").read())
    return _CACHE[key]


def _month(models: dict, d: date) -> str:
    """d's month if fitted, else the latest fitted month (svix_fwd's registered fallback rule for v1)."""
    k = f"{d.year:04d}-{d.month:02d}"
    return k if k in models else max(models)


def beta_v2(coin: str, d: date, version: str = "v2", doc: dict | None = None) -> np.ndarray:
    doc = doc or model_v2()
    m = doc[VERSIONS[version]][coin]
    return np.asarray(m[_month(m, d)]["beta"], dtype=float)


def _half(b: np.ndarray, mid, S, K, F, dte, iv, hour: int, mult: float = 1.0) -> np.ndarray:
    """optw2.cost.half_vec's formula with explicit betas (nearest panel hour, half-tick floor)."""
    mid, K, F, dte, iv = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (mid, K, F, dte, iv))
    hp = min((0, 4, 8, 12, 16, 20), key=lambda h: min(abs(h - hour), 24 - abs(h - hour)))
    X = CO.design(np.log(K / F), dte, iv, np.full(len(K), hp))
    tick = np.where(mid / S >= 0.005, 0.0005, 0.0001)
    return np.maximum(mult * np.exp(X @ b) * mid, 0.5 * tick * S)


def half_vec_v2(coin: str, d: date, mid, S: float, K, F, dte, iv, hour: int, version: str = "v2", mult: float = 1.0,
                doc: dict | None = None) -> np.ndarray:
    """Quoted half-spread (USD) from the v2 model; same inputs and units as optw2.cost.half_vec."""
    return _half(beta_v2(coin, d, version, doc), mid, S, K, F, np.maximum(np.asarray(dte, dtype=float), 0.25), iv, hour, mult)


def half_vec_v1(coin: str, d: date, mid, S: float, K, F, dte, iv, hour: int, mult: float = 1.0) -> np.ndarray:
    """OPTW2 v1 (data/research/optw2/cost_model.json) with svix_fwd's month fallback; reads v1, never changes it."""
    m = CO.model()[coin]
    b = np.asarray(m[_month(m, d)]["beta"], dtype=float)
    return _half(b, mid, S, K, F, np.maximum(np.asarray(dte, dtype=float), 0.25), iv, hour, mult)


def pair(coin: str, d: date, mid, S: float, K, F, dte, iv, hour: int = 8, version: str = "v2", doc: dict | None = None) -> dict:
    v1 = half_vec_v1(coin, d, mid, S, K, F, dte, iv, hour)
    v2 = half_vec_v2(coin, d, mid, S, K, F, dte, iv, hour, version, doc=doc)
    with np.errstate(all="ignore"):
        ratio = v2 / v1
    return {"v1": v1, "v2": v2, "ratio": ratio, "version": version, "status": STATUS,
            "tool_version": (doc or model_v2()).get("tool_version", C.TOOL_VERSION)}
