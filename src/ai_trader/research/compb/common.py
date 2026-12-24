"""COMPB shared helpers: block verdicts (reuse INTAKE1), Book v1b recomposition for gates / enhancers, bootstraps.

Registered in research/hypotheses_pending/COMPB.yaml (01b3d12).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookx.book import _sb_index, nw_t, p_one, sharpe
from ai_trader.research.intake1.common import (CUT, by_seg, dsr, marginal, neighbourhood, seg_split, stats, tier3a,  # noqa: F401
                                               to_calendar)
from ai_trader.research.intake1.common import verdict_3a as _verdict_3a_raw

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "compb"
RES = OUT / "res"
EXT = ROOT / "data" / "raw" / "ext" / "compb"
N_DSR = 1932
IS0, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-12-22")


def save(name: str, obj: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(js(obj), indent=1))


def js(o):
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


# ====================================================================== Book v1b recomposition
_BOOK: dict = {}


def book_inputs():
    """BOOKX streams W, vol-scaled V, meta, v1b clusters (loaded once)."""
    if not _BOOK:
        from ai_trader.research.bookv1 import backtest as BT
        from ai_trader.research.bookv1 import spec as SP

        W, V, meta = BT.load_v()
        _BOOK.update(W=W, V=V, meta=meta, cl=SP.clusters("v1"))
    return _BOOK


def compose_v1b(W: pd.DataFrame | None = None, g: pd.DataFrame | None = None) -> pd.DataFrame:
    """Book v1b (v1 clusters, carry by notional, crypto cap) from W (raw streams; default the stored BOOKX W). With g:
    the overlay columns (raw L / M / e)."""
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as B

    bi = book_inputs()
    if W is None:
        V, Wr = bi["V"], bi["W"]
    else:
        Wr = W
        V = B.vol_scale(W, B.kind_of(bi["meta"].loc[W.columns]))
    bk = SP.compose(V, bi["cl"], crypto_cap=SP.CRYPTO_CAP, g=g, notional=SP.notional_of("v1b"), raw=Wr)
    return bk.loc[IS0:END]


def mdd(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def paired_gain(a: pd.Series, b: pd.Series, reps: int = 2000, seed: int = 20261224) -> dict:
    """Sharpe(a) - Sharpe(b) on common dates; stationary bootstrap (block 20) p(gain <= 0); IS / HO split."""
    df = pd.concat({"a": a, "b": b}, axis=1).dropna()
    out = {}
    for lab, seg in (("ALL", df), ("IS", df[df.index < CUT]), ("HO", df[df.index >= CUT])):
        if len(seg) < 60:
            out[lab] = {"n": int(len(seg))}
            continue
        x = seg.to_numpy()
        obs = sharpe(x[:, 0]) - sharpe(x[:, 1])
        rng = np.random.default_rng(seed)
        d = np.empty(reps)
        for r in range(reps):
            ix = _sb_index(len(x), 20.0, rng)
            d[r] = sharpe(x[ix, 0]) - sharpe(x[ix, 1])
        diff = seg["a"] - seg["b"]
        t = nw_t(diff.to_numpy(), 7)
        out[lab] = {"n": int(len(seg)), "sharpe_a": sharpe(x[:, 0]), "sharpe_b": sharpe(x[:, 1]), "gain": float(obs),
                    "p_gain_le0": float((d <= 0).mean()), "maxdd_a": mdd(seg["a"]), "maxdd_b": mdd(seg["b"]),
                    "diff_mean": float(diff.mean()), "diff_nw_t": t, "diff_p_one": p_one(t, len(diff))}
    return out


def boot_p_one(x: np.ndarray, ts: np.ndarray, reps: int = 2000, seed: int = 7) -> dict:
    """One-sided p for mean > 0 from a week-block bootstrap of the centred statistic (and p for mean < 0)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, ts = x[ok], np.asarray(ts)[ok]
    if len(x) < 5:
        return {"n": int(len(x))}
    wk = pd.to_datetime(ts).to_period("W").astype(str).to_numpy()
    u, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    m = float(x.mean())
    bm = np.empty(reps)
    for r in range(reps):
        ix = rng.integers(0, len(u), len(u))
        bm[r] = s[ix].sum() / max(c[ix].sum(), 1)
    se = float(bm.std(ddof=1))
    t = m / se if se > 0 else float("nan")
    import scipy.stats as st

    return {"n": int(len(x)), "weeks": int(len(u)), "mean": m, "se": se, "t": t,
            "p_one": float(1 - st.norm.cdf(t)) if np.isfinite(t) else float("nan"),
            "p_neg": float(st.norm.cdf(t)) if np.isfinite(t) else float("nan")}


def guard(v) -> list[str]:
    """Block rule (COMPB): a holdout 'supports' requires the in-sample test to pass ('supports'); otherwise the holdout
    verdict is capped at 'inconclusive'. 'contradicts' is never capped. Added 2026-12-24 (integrity fix, see diary)."""
    vi, vh = v[0], v[1]
    if vh == "supports" and vi != "supports":
        vh = "inconclusive"
    return [vi, vh]


def verdict_3a(s: dict, *, ho_min: int = 1) -> list[str]:
    """intake1.common.verdict_3a with the COMPB holdout guard."""
    return guard(_verdict_3a_raw(s, ho_min=ho_min))


def verdict_trade(is_: dict, ho: dict, thr: float = 0.15) -> tuple[str, str]:
    """Block rule on trade-level / event-level stats dicts with mean, p_one, p_neg, n."""
    def cls(d, th, nmin):
        if d.get("n", 0) < nmin or not np.isfinite(d.get("t", np.nan)):
            return "inconclusive"
        if d["mean"] > 0 and d["p_one"] < th:
            return "supports"
        if d["mean"] < 0 and d["p_neg"] < 0.05:
            return "contradicts"
        return "inconclusive"
    return tuple(guard((cls(is_, thr, 20), cls(ho, 0.05, 1))))


def event_stats(ret: np.ndarray, ts: np.ndarray) -> dict:
    """Event-level mean with week-clustered SE (events overlapping in a week share a cluster)."""
    return boot_p_one(ret, ts)
