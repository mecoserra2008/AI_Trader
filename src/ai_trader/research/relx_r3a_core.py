"""RELX-R3a core: the market crowding signal LS_mkt, TRB-convention book accounting with a cost decomposition, and the std
evaluation (walk-forward selection on IS, Holm, DSR, CPCV PBO, paired bootstrap vs a baseline, CVaR / drawdown).
Block RELX-R3a, registered 3942952 (statements from the 8b17705 draft + dated operational clarifications).

Everything here is deterministic and point-in-time: LS_mkt at a bar open t uses only ls_ratio rows with known_ts <= t.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import trb_core as K
from ai_trader.research.shmm_stats import holm, nw_mean
from ai_trader.research.trx_stage2 import dsr, pbo_cpcv

OUT = R.ROOT / "data" / "research" / "relx_r3a"
DAY, HOUR = R.DAY, R.HOUR
CUTOFF_MS = R.CUTOFF_MS
TAKER, MAKER = 5.5e-4, 2.0e-4
LS_WIN = 540                        # 90 days of 4h ls_ratio observations (R2a)
LS_MIN_MAJORS = 10
NW_LAG = 5
BOOT_REPS = 2000
SEED = 20261221
SEGS = ("llm_in_sample", "clean_holdout")


def ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


REFITS_MS = [ms(2022, 7, 1), ms(2023, 1, 1), ms(2023, 7, 1), ms(2024, 1, 1), ms(2024, 7, 1), ms(2025, 1, 1), ms(2025, 7, 1),
             ms(2026, 1, 1)]
WF_START_MS = REFITS_MS[0]


# ------------------------------------------------------------------ crowding signal


def ls_z_series(br: np.ndarray, w: int = LS_WIN) -> np.ndarray:
    """z of buy_ratio vs its trailing w observations incl. the current one (R2a relx_r2a_oi.build_feat); NaN before w obs."""
    br = np.asarray(br, dtype=float)
    cs = np.r_[0.0, np.cumsum(br)]
    cs2 = np.r_[0.0, np.cumsum(br * br)]
    i = np.arange(len(br))
    lo = np.maximum(0, i - (w - 1))
    cnt = i - lo + 1
    mu = (cs[i + 1] - cs[lo]) / cnt
    var = (cs2[i + 1] - cs2[lo]) / cnt - mu ** 2
    return np.where(cnt >= w, (br - mu) / np.sqrt(np.maximum(var, 1e-12)), np.nan)


def major_ls_z(t: np.ndarray, majors: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """(names, T x M matrix) of each major's ls_z known at the times t (asof on known_ts = event_ts + 4h)."""
    majors = majors or list(R.D.MAJORS)
    cols, names = [], []
    for s in majors:
        if "SPY" in s.upper():
            continue
        kn, br = R.ls_series(s)
        if len(kn) <= LS_WIN:
            cols.append(np.full(len(t), np.nan))
        else:
            cols.append(R.asof(kn, ls_z_series(br), np.asarray(t, dtype=np.int64)))
        names.append(s)
    return names, np.column_stack(cols)


def ls_mkt_from(Z: np.ndarray, min_n: int = LS_MIN_MAJORS) -> np.ndarray:
    """Plain cross-sectional mean of the finite per-major ls_z; NaN with fewer than min_n majors."""
    n = np.isfinite(Z).sum(1)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(np.where(np.isfinite(Z), Z, np.nan), axis=1) if Z.size else np.full(len(Z), np.nan)
    return np.where(n >= min_n, m, np.nan)


def ls_mkt(t: np.ndarray) -> np.ndarray:
    return ls_mkt_from(major_ls_z(t)[1])


def gate(lsm: np.ndarray, z0: float, width: float = 1.5) -> np.ndarray:
    """g = 1 - clip((LS_mkt - z0) / width, 0, 1); 1 where LS_mkt is undefined."""
    g = 1.0 - np.clip((lsm - z0) / width, 0.0, 1.0)
    return np.where(np.isfinite(lsm), g, 1.0)


def timing(lsm: np.ndarray, a: float, b: float) -> np.ndarray:
    """+1 if LS_mkt < a, 0 if a <= LS_mkt < b, -1 if >= b; 0 where undefined."""
    d = np.where(lsm < a, 1.0, np.where(lsm < b, 0.0, -1.0))
    return np.where(np.isfinite(lsm), d, 0.0)


# ------------------------------------------------------------------ accounting


def book_pnl(pos: np.ndarray, ret: np.ndarray, fund: np.ndarray, cost: np.ndarray, taker: float = TAKER) -> dict:
    """TRB convention per bar: gross = pos ret, funding = -pos fund, fees = -taker |d pos|, spread = -(cost - taker) |d pos|.
    pos, ret, fund, cost: T x N (pos at the bar open, held over the bar). Returns per-bar component vectors and net."""
    pos = np.nan_to_num(pos)
    dpos = np.abs(np.diff(np.vstack([np.zeros((1, pos.shape[1])), pos]), axis=0))
    hs = np.maximum(np.nan_to_num(cost) - taker, 0.0)
    out = {"gross": (pos * np.nan_to_num(ret)).sum(1), "funding": -(pos * np.nan_to_num(fund)).sum(1),
           "fees": -(taker * dpos).sum(1), "spread": -(hs * dpos).sum(1), "turnover": dpos.sum(1),
           "gross_long": (np.where(pos > 0, pos, 0.0) * np.nan_to_num(ret)).sum(1)}
    out["net"] = out["gross"] + out["funding"] + out["fees"] + out["spread"]
    return out


def net_at(comp: dict, mult: float = 1.0) -> np.ndarray:
    """Net with fees and paid spreads x mult (captured maker spread, if any, unchanged; funding unchanged)."""
    cap = comp.get("spread_captured", 0.0)
    return comp["gross"] + comp["funding"] + mult * comp["fees"] + mult * comp["spread"] + cap


def to_daily(ts: np.ndarray, x: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(days, daily sums) over bars with mask."""
    m = np.ones(len(ts), bool) if mask is None else mask
    d = (ts[m] // DAY).astype(np.int64)
    u, inv = np.unique(d, return_inverse=True)
    return u, np.bincount(inv, weights=x[m], minlength=len(u))


def day_seg(day: np.ndarray) -> np.ndarray:
    return (np.asarray(day) * DAY >= CUTOFF_MS).astype(np.int8)


# ------------------------------------------------------------------ risk metrics


def cvar(x: np.ndarray, q: float = 0.05) -> float:
    """Mean of the worst q share of x (a negative number for losses)."""
    x = np.sort(np.asarray(x, float))
    k = max(1, math.ceil(q * len(x)))
    return float(x[:k].mean())


def mdd(x: np.ndarray) -> float:
    """Max drawdown (positive number) of the cumulative sum of x."""
    c = np.cumsum(np.asarray(x, float))
    peak = np.maximum.accumulate(np.r_[0.0, c])[1:]
    return float(np.max(peak - c)) if len(c) else 0.0


def boot_diff(a: np.ndarray, b: np.ndarray, block: float, reps: int = BOOT_REPS, seed: int = SEED) -> dict:
    """Paired stationary bootstrap of Sharpe, CVaR95 and MDD differences (a - b); p_gt = share of reps with diff <= 0."""
    rng = np.random.default_rng(seed)
    n = len(a)
    obs = {"sharpe": K.sharpe(a) - K.sharpe(b), "cvar95": cvar(a) - cvar(b), "mdd": mdd(a) - mdd(b)}
    bs = {k: np.empty(reps) for k in obs}
    for i in range(reps):
        ix = K.stat_boot_idx(n, block, rng)
        bs["sharpe"][i] = K.sharpe(a[ix]) - K.sharpe(b[ix])
        bs["cvar95"][i] = cvar(a[ix]) - cvar(b[ix])
        bs["mdd"][i] = mdd(a[ix]) - mdd(b[ix])
    out = {}
    for k, v in obs.items():
        out[k] = {"diff": float(v), "p_gt": float(np.mean(bs[k] <= 0)), "p_lt": float(np.mean(bs[k] >= 0)),
                  "ci90": [float(np.quantile(bs[k], 0.05)), float(np.quantile(bs[k], 0.95))]}
    out["reps"] = reps
    out["block"] = block
    return out


def summary(daily: np.ndarray, ppy: float = 365.0) -> dict:
    """Daily-series summary: NW mean / t, annualised Sharpe, CVaR95, MDD at 10 % annual vol of the series itself."""
    x = np.asarray(daily, float)
    if len(x) < 3:
        return {"days": len(x)}
    r = nw_mean(x, NW_LAG)
    sd = x.std(ddof=1)
    sc = 0.10 / (sd * math.sqrt(ppy)) if sd > 0 else np.nan
    return {"days": len(x), "mean": r["mean"], "t": r["t"], "p_gt": r["p_gt"], "p_lt": r["p_lt"],
            "sharpe_ann": K.sharpe(x) * math.sqrt(ppy), "cvar95": cvar(x), "mdd": mdd(x),
            "mdd_10vol": mdd(x) * sc if np.isfinite(sc) else None, "ann_ret_10vol": float(x.mean() * ppy * sc) if np.isfinite(sc) else None}


# ------------------------------------------------------------------ walk-forward selection and std


def wf_select(days: np.ndarray, M: np.ndarray, refits_ms: list[int] = REFITS_MS, embargo_days: int = 5) -> tuple[np.ndarray, list]:
    """Walk-forward stream: for each refit date (IS only), pick the column with the highest Sharpe on IS days before
    refit - embargo; the stream from the first refit date takes that column until the next refit. HO days use the column
    picked on all IS days (never selected on HO). Returns (stream with NaN before the first refit, picks)."""
    seg = day_seg(days)
    stream = np.full(len(days), np.nan)
    picks = []
    is_end = int(CUTOFF_MS // DAY)
    edges = [int(r // DAY) for r in refits_ms] + [is_end]
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        tr = (days < a - embargo_days) & (seg == 0)
        if tr.sum() < 30:
            continue
        sh = [K.sharpe(M[tr, j]) for j in range(M.shape[1])]
        j = int(np.argmax(sh))
        picks.append({"from_day": a, "to_day": b, "pick": j, "train_days": int(tr.sum())})
        sel = (days >= a) & (days < b)
        stream[sel] = M[sel, j]
    tr = seg == 0
    j = int(np.argmax([K.sharpe(M[tr, c]) for c in range(M.shape[1])]))
    picks.append({"from_day": is_end, "to_day": None, "pick": j, "train_days": int(tr.sum()), "ho": True})
    stream[seg == 1] = M[seg == 1, j]
    return stream, picks


def std_eval(days: np.ndarray, M: np.ndarray, names: list[str], base: np.ndarray | None, block: float,
             bars: dict | None = None, n_all: int = 11) -> dict:
    """std pieces for a grid (columns of the daily matrix M): WF stream test IS, IS-picked variant on HO, DSR (N = grid,
    and n_all), CPCV PBO, beats-baseline bootstrap. `bars` optionally supplies bar-level series {name: (bar_days, x)} and
    a bar-level baseline for the bootstrap (4h bars, mean block 20); otherwise daily with `block`."""
    seg = day_seg(days)
    stream, picks = wf_select(days, M)
    wf_is = stream[(seg == 0) & np.isfinite(stream)]
    j = picks[-1]["pick"]
    out = {"names": names, "picks": [{**p, "pick_name": names[p["pick"]]} for p in picks], "pick_is": names[j]}
    out["wf_is"] = summary(wf_is)
    out["variants"] = {n: {s: summary(M[seg == i, c]) for i, s in enumerate(SEGS)} for c, n in enumerate(names)}
    out["picked_is"] = summary(M[seg == 0, j])
    out["picked_ho"] = summary(M[seg == 1, j])
    isM = M[seg == 0]
    trials = np.array([K.sharpe(isM[:, c]) for c in range(M.shape[1])])
    out["dsr"] = dsr(isM[:, j], trials, max(len(names), 2))
    out["dsr_n_all"] = dsr(isM[:, j], trials, n_all)
    out["pbo"] = pbo_cpcv(isM, groups=10, k=2, embargo=NW_LAG) if M.shape[1] > 1 else {"pbo": None}
    if base is not None:
        if bars is not None:
            bd, bx, bb = bars["days"], bars["x"][names[j]], bars["base"]
            bseg = day_seg(bd)
            out["vs_base"] = {s: boot_diff(bx[bseg == i], bb[bseg == i], bars["block"], seed=SEED + i) for i, s in enumerate(SEGS)}
        else:
            out["vs_base"] = {s: boot_diff(M[seg == i, j], base[seg == i], block, seed=SEED + i) for i, s in enumerate(SEGS)}
        out["base"] = {s: summary(base[seg == i]) for i, s in enumerate(SEGS)}
    return out


def std_verdict(e: dict, holm_p: float) -> dict:
    """std: IS WF mean > 0 with Holm p < 0.05, HO same sign and t >= 1, DSR >= 0.95, PBO < 0.5, beats baseline (IS
    bootstrap p < 0.05 and HO diff > 0). Recorded HO 'supports' additionally needs the one-sided HO p < 0.05 (D7a)."""
    is_ok = (e["wf_is"].get("mean", -1) > 0) and holm_p < 0.05
    ho = e["picked_ho"]
    ho_ok = (ho.get("mean", -1) > 0) and ((ho.get("t") or 0) >= 1)
    d_ok = e["dsr"]["dsr"] >= 0.95
    p = e["pbo"].get("pbo")
    p_ok = p is not None and p < 0.5
    vb = e.get("vs_base")
    b_ok = True if vb is None else (vb[SEGS[0]]["sharpe"]["diff"] > 0 and vb[SEGS[0]]["sharpe"]["p_gt"] < 0.05
                                    and vb[SEGS[1]]["sharpe"]["diff"] > 0)
    parts = {"is": bool(is_ok), "ho": bool(ho_ok), "dsr": bool(d_ok), "pbo": bool(p_ok), "beats_base": bool(b_ok)}
    std = all(parts.values())
    is_parts = parts["is"] and parts["dsr"] and parts["pbo"] and (vb is None or (vb[SEGS[0]]["sharpe"]["diff"] > 0 and vb[SEGS[0]]["sharpe"]["p_gt"] < 0.05))
    contra_is = (e["wf_is"].get("mean", 1) < 0) and (e["wf_is"].get("p_lt", 1) < 0.05)
    v_is = "supports" if is_parts else ("contradicts" if contra_is else "inconclusive")
    ho_p = ho.get("p_gt", 1.0)
    if v_is == "supports" and std and ho_p < 0.05:
        v_ho = "supports"
    elif contra_is and ho.get("mean", 1) < 0 and ho.get("p_lt", 1) < 0.05:
        v_ho = "contradicts"
    else:
        v_ho = "inconclusive"
    return {"holm_p": holm_p, "parts": parts, "std": bool(std), SEGS[0]: v_is, SEGS[1]: v_ho, "ho_one_sided_p": ho_p}


def holm_std(evals: dict[str, dict]) -> dict[str, float]:
    ks = list(evals)
    hp = holm([evals[k]["wf_is"].get("p_gt", 1.0) for k in ks])
    return dict(zip(ks, hp, strict=True))


def decomp_table(comp: dict, ts: np.ndarray, mask: np.ndarray) -> dict:
    """Per-segment sums of the components (bar-level), in book units, and per-day means."""
    seg = (ts >= CUTOFF_MS).astype(np.int8)
    out = {}
    for i, s in enumerate(SEGS):
        m = mask & (seg == i)
        nd = len(np.unique(ts[m] // DAY)) if m.any() else 0
        row = {k: float(np.sum(comp[k][m])) for k in ("gross", "fees", "spread", "funding", "net") if k in comp}
        if "spread_captured" in comp:
            row["spread_captured"] = float(np.sum(comp["spread_captured"][m]))
        row["turnover"] = float(np.sum(comp["turnover"][m])) if "turnover" in comp else None
        row["days"] = nd
        row["per_day"] = {k: (v / nd if nd else None) for k, v in row.items() if k in ("gross", "fees", "spread", "funding", "net", "spread_captured")}
        out[s] = row
    return out


def frame_daily(ts: np.ndarray, series: dict[str, np.ndarray], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = list(series)
    days = None
    cols = []
    for n in names:
        d, x = to_daily(ts, series[n], mask)
        days = d if days is None else days
        cols.append(x)
    return days, np.column_stack(cols), names


def as_pl(days: np.ndarray, M: np.ndarray, names: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"day": days, **{n: M[:, i] for i, n in enumerate(names)}})
