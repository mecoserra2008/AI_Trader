"""OPTMS common definitions (registration a83abe9, 'COMMON DEFINITIONS')."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[4]
TICKS = ROOT / "data" / "research" / "deribit_ticks"
OUT = ROOT / "data" / "research" / "optms"
TCAL = ROOT / "data" / "research" / "tcal"
FIRST_DAY = date(2024, 11, 21)
LAST_DAY = date(2026, 12, 28)
CUT = date(2026, 7, 1)
COINS = ("BTC", "ETH")
MAX_NOTIONAL = 500_000.0
JUMP_LN = 0.0005
JUMP_MS = 1000
BAR = 0.75
TEN_B = ((0.0, 2.0, "t<=2d"), (2.0, 10.0, "t3-10d"), (10.0, 45.0, "t11-45d"), (45.0, 1e9, "t>45d"))
DEL_B = ((0.40, 0.61, "d40-60"), (0.25, 0.40, "d25-40"), (0.10, 0.25, "d10-25"), (0.0, 0.10, "d<10"), (0.61, 1.01, "itm>61"))
SIZE_B = ((0.0, 25_000.0, "s<25k"), (25_000.0, 100_000.0, "s25-100k"), (100_000.0, 500_000.0, "s100-500k"))
OPT_FEE, OPT_CAP = 0.0003, 0.125


def segment(d: date) -> str:
    return "llm_in_sample" if d < CUT else "clean_holdout"


def tcal_models() -> dict:
    return json.loads((TCAL / "half_model.json").read_text())


def volx_beta() -> list[float]:
    return json.loads((ROOT / "data" / "research" / "volx" / "half_model.json").read_text())["beta"]


# ---------------------------------------------------------------- Black-76 (F = index), vectorised
def d1(F, K, sig, T):
    v = sig * np.sqrt(T)
    return (np.log(F / K) + 0.5 * v * v) / v


def b76(F, K, sig, T, call):
    a = d1(F, K, sig, T)
    c = F * ndtr(a) - K * ndtr(a - sig * np.sqrt(T))
    return np.where(call, c, c - (F - K))


def absdelta(F, K, sig, T, call):
    a = ndtr(d1(F, K, sig, T))
    return np.abs(np.where(call, a, a - 1.0))


def vega_pt(F, K, sig, T):
    """USD per 1 vol point per contract (1 contract = 1 coin)."""
    a = d1(F, K, sig, T)
    return F * np.exp(-0.5 * a * a) / math.sqrt(2 * math.pi) * np.sqrt(T) / 100.0


# ---------------------------------------------------------------- half-spread models (USD per contract)
def tick_coin(rel):
    return np.where(rel >= 0.005, 0.0005, 0.0001)


def q_tcal(beta, mid, S, K, dte, iv):
    """Vectorised tcal.analyse.cal_half (TCAL calibrated quoted half-spread)."""
    mny = np.minimum(np.abs(np.log(K / S)), 0.5)
    share = np.exp(beta[0] + beta[1] * mny + beta[2] * np.log(np.clip(dte, 0.25, 120)) + beta[3] * np.log(np.clip(iv, 0.1, 3.0)))
    return np.maximum(share * mid, 0.5 * tick_coin(mid / S) * S)


def q_volx(beta, mid, S, K, dte, iv):
    """Vectorised optx_core.half_from_model (VOLX print-model proxy)."""
    mny = np.minimum(np.abs(np.log(K / S)), 0.10)
    d = np.clip(dte, 1.0, 30.0)
    share = np.exp(beta[0] + beta[1] * mny + beta[2] * np.log(d) + beta[3] * np.log(np.maximum(iv, 0.05)))
    return np.maximum(share * mid, 0.5 * tick_coin(mid / S) * S)


def option_fee(S, price_usd):
    return np.minimum(OPT_FEE * S, OPT_CAP * np.maximum(price_usd, 0.0))


# ---------------------------------------------------------------- inference
def nw_test(x, bar: float = 0.0, lag: int = 5) -> dict:
    """Mean of x minus bar with a Bartlett-kernel Newey-West SE, Student t(n - 1); one-sided p both ways."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"n": n, "mean": float(np.mean(x)) if n else float("nan"), "t": float("nan"), "p_lt": float("nan"), "p_gt": float("nan")}
    e = x - x.mean()
    s = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(s, 1e-300) / n)
    tt = (x.mean() - bar) / se
    return {"n": n, "mean": float(x.mean()), "bar": bar, "se": se, "sd": float(x.std(ddof=1)), "t": float(tt), "lag": lag,
            "p_lt": float(tdist.cdf(tt, n - 1)), "p_gt": float(tdist.sf(tt, n - 1))}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted((v, k) for k, v in p.items() if np.isfinite(v))
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    for k in p:
        out.setdefault(k, float("nan"))
    return out


def sidak(p: float, n: int) -> float:
    return float(1 - (1 - p) ** n) if np.isfinite(p) else float("nan")


def seg_verdict(mean: float, p_h1: float, p_other: float, h1_lower: bool, bar: float) -> str:
    """std rule for one segment; h1_lower = H1 is 'mean < bar'."""
    if not np.isfinite(mean):
        return "inconclusive"
    on_h1 = mean < bar if h1_lower else mean > bar
    if on_h1 and p_h1 < 0.05:
        return "supports"
    if (not on_h1) and p_other < 0.05:
        return "contradicts"
    return "inconclusive"


def overall(is_v: str, ho_v: str) -> str:
    if is_v == "supports" and ho_v == "supports":
        return "supports"
    if "contradicts" in (is_v, ho_v):
        return "contradicts"
    return "inconclusive"
