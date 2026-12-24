"""Book v1 specification as code (registered in research/hypotheses.yaml block BOOKV1, H-BOOKV1-F; docs/BOOK_V1.md).

Pure functions only (no file or network IO); `backtest.py` and `forward.py` feed them the BOOKX streams.

Construction (fixed before any statistic of the book was computed):
  v_i      every stream vol-scaled ex ante exactly as BOOKX (bookx.book.vol_scale: 10 % annual target, trailing 90 d std
           lagged one day, floors); NaN (outside a stream's span / not marked) = 0.
  c_k      cluster composite sum_i w_ik v_i (CRYPTO: equal per stream; FUT, CARRY: one stream each).
  L_k      cluster normaliser min(LEV_CAP, TGT / sd_60(c_k) lagged one day), 0 when undefined (< 20 obs or sd = 0).
  b        sum_k (1/K) L_k c_k  (equal risk per cluster).
  M        book multiplier min(LEV_CAP, TGT / sd_60(b) lagged one day), 0 when undefined.
  e_k      M / K, except the crypto cluster: min(M / K, CRYPTO_CAP)  (unused budget stays in cash).
  book     sum_k e_k L_k c_k.
Overlays (information only) multiply single crypto streams by g_i in [0, 1] and leave L_k, M, e_k unchanged, so they can
only cut size.

v1b (addendum b, H-BOOKV1-Fb, POST-HOC): clusters listed in `notional` (CARRY) are sized by notional: contrib_k = (1/K) x
the raw stream return on its own capital (not vol-scaled, L_k = 1, outside M); M is computed on the vol-scaled clusters only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TGT = 0.10 / math.sqrt(365)            # = bookx.book.TGT (10 % annual vol on calendar days)
LEV_CAP = 4.0
WIN, MIN_OBS = 60, 20
CRYPTO_CAP = 0.60                      # crypto cluster exposure cap (stand-alone ex-ante vol <= 6 % of capital)

COINS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
WS16 = tuple(f"WS16|spec_a|{c}" for c in COINS)
XTA = tuple(f"XTA|C|{c}" for c in COINS)            # sensitivity only (omits funding)
TRB = "TRB|hrp|4h"
FUT = "TRENDSR|FUT|V11_trendonly"
CARRY = "CARRY|grid1_P_HAR_zero"
CRYPTO = "CRYPTO"
NOTIONAL_B = ("CARRY",)                # v1b: carry sized by notional


def base_variant(variant: str) -> str:
    """v1b* -> the v1 cluster set it shares (v1b -> v1, v1bP -> v1P, v1b_xta -> v1_xta, v1b_nocap / v1b_wfgate -> v1)."""
    if variant.startswith("v1b"):
        v = "v1" + variant[3:]
        return "v1" if v in ("v1_nocap", "v1_wfgate") else v
    return "v1" if variant in ("v1_nocap", "v1_wfgate") else variant


def notional_of(variant: str) -> tuple[str, ...]:
    return NOTIONAL_B if variant.startswith("v1b") else ()


def clusters(variant: str = "v1") -> dict[str, dict[str, float]]:
    """Cluster -> {stream: within-cluster weight}. v1 = the spec; v1P = forward-producible (no TRB); v1_xta = XTA|C coins;
    v1_nocarry = without the carry cluster. Within-cluster weights are equal per stream."""
    coins = XTA if variant == "v1_xta" else WS16
    cr = list(coins) + ([] if variant == "v1P" else [TRB])
    out = {CRYPTO: {s: 1.0 / len(cr) for s in cr}, "FUT": {FUT: 1.0}, "CARRY": {CARRY: 1.0}}
    if variant == "v1_nocarry":
        out.pop("CARRY")
    return out


def all_streams(cl: dict[str, dict[str, float]]) -> list[str]:
    return [s for w in cl.values() for s in w]


def lagged_sd(x: pd.Series, win: int = WIN, min_obs: int = MIN_OBS) -> pd.Series:
    return x.rolling(win, min_periods=min_obs).std().shift(1)


def lev(x: pd.Series, cap: float = LEV_CAP) -> pd.Series:
    """min(cap, TGT / lagged sd), 0 where undefined."""
    sd = lagged_sd(x)
    return (TGT / sd.where(sd > 0)).clip(upper=cap).fillna(0.0)


def compose(V: pd.DataFrame, cl: dict[str, dict[str, float]], crypto_cap: float | None = CRYPTO_CAP,
            g: pd.DataFrame | None = None, active: pd.DataFrame | None = None, notional: tuple[str, ...] = (),
            raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily book from vol-scaled streams V (date x sid). Returns one row per date with, per cluster k: c_k, L_k, e_k,
    contrib_k (= e_k L_k c_k), and M, book; with `g` (date x sid multipliers in [0, 1], missing = 1) also contrib_k_ov and
    book_ov computed with the RAW L_k, M, e_k. `active` (date x sid booleans) switches streams off (walk-forward gate).
    Clusters in `notional` use the raw returns `raw` (own capital): contrib_k = c_k / K, L_k = 1, e_k = 1 / K, outside M."""
    cols = all_streams(cl)
    X = V.reindex(columns=cols).fillna(0.0)
    R = raw.reindex(index=X.index, columns=cols).fillna(0.0) if notional else None
    if active is not None:
        A = active.reindex(index=X.index, columns=X.columns).fillna(False).astype(float)
        X = X * A
        R = R * A if R is not None else None
    K = len(cl)
    out = pd.DataFrame(index=X.index)
    b = pd.Series(0.0, index=X.index)
    src = {k: (R if k in notional else X) for k in cl}
    for k, w in cl.items():
        c = src[k][list(w)] @ pd.Series(w)[list(w)].to_numpy()
        out[f"c_{k}"] = c
        if k in notional:
            out[f"L_{k}"] = 1.0
            continue
        L = lev(c)
        out[f"L_{k}"] = L
        b = b + L * c / K
    M = lev(b)
    out["M"] = M
    book = pd.Series(0.0, index=X.index)
    for k in cl:
        if k in notional:
            e = pd.Series(1.0 / K, index=X.index)
        else:
            e = M / K
            if k == CRYPTO and crypto_cap is not None:
                e = e.clip(upper=crypto_cap)
        out[f"e_{k}"] = e
        out[f"contrib_{k}"] = e * out[f"L_{k}"] * out[f"c_{k}"]
        book = book + out[f"contrib_{k}"]
    out["book"] = book
    if g is not None:
        G = g.reindex(index=X.index, columns=X.columns).fillna(1.0).clip(0.0, 1.0)
        bo = pd.Series(0.0, index=X.index)
        for k, w in cl.items():
            cg = (src[k][list(w)] * G[list(w)]) @ pd.Series(w)[list(w)].to_numpy()
            out[f"contrib_{k}_ov"] = out[f"e_{k}"] * out[f"L_{k}"] * cg
            bo = bo + out[f"contrib_{k}_ov"]
        out["book_ov"] = bo
    return out


# ====================================================================== statistics used by the kill rules / read
def max_dd(r: pd.Series | np.ndarray) -> float:
    """Max drawdown (negative fraction) of compounded simple returns."""
    x = np.nan_to_num(np.asarray(r, float))
    if len(x) == 0:
        return 0.0
    eq = np.cumprod(1 + x)
    return float(min(0.0, (eq / np.maximum.accumulate(eq) - 1).min()))


def rolling_window_maxdd(r: pd.Series, days: int = 182) -> pd.Series:
    """Max drawdown inside every rolling window of `days` calendar rows (indexed by window end)."""
    x = r.fillna(0.0).to_numpy()
    vals = [max_dd(x[i - days + 1:i + 1]) for i in range(days - 1, len(x))]
    return pd.Series(vals, index=r.index[days - 1:])


def dd_p95(r: pd.Series, days: int = 182) -> float:
    """95th percentile of the window max-drawdown MAGNITUDE (a positive fraction)."""
    w = -rolling_window_maxdd(r, days)
    return float(np.quantile(w.to_numpy(), 0.95)) if len(w) else float("nan")


def first_n_mean(n_per_day: pd.Series, r_per_day: pd.Series, n: int = 100) -> tuple[int, float | None]:
    """Trades counted day by day: (trades counted, mean R over the first n). Days are taken in order until the cumulative
    count reaches n (the last day is included whole). Returns the running mean when fewer than n trades exist."""
    d = pd.DataFrame({"n": n_per_day, "r": r_per_day}).sort_index()
    d = d[d["n"] > 0]
    if d.empty:
        return 0, None
    cn = d["n"].cumsum()
    k = int((cn < n).sum()) + 1
    sel = d.iloc[:k]
    tot = float(sel["n"].sum())
    return int(tot), float(sel["r"].sum() / tot)


def finalisable(d: pd.Timestamp, last_marked: dict[str, pd.Timestamp | None], today: pd.Timestamp, wait_days: int = 3) -> tuple[bool, list[str]]:
    """A book day d is final when every stream has a mark dated >= d, or `wait_days` after d with the missing ones flagged."""
    missing = [s for s, t in last_marked.items() if t is None or t < d]
    if not missing:
        return True, []
    return (today - d).days >= wait_days, missing


def infer_side(v: float, dlogp: float) -> int | None:
    """Position side from the stream's daily P&L sign and the coin's daily log return (None when either is ~0)."""
    if not (np.isfinite(v) and np.isfinite(dlogp)) or abs(v) < 1e-12 or abs(dlogp) < 1e-12:
        return None
    return int(np.sign(v) * np.sign(dlogp))
