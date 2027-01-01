"""TSTOP core: the constant-stop walk with hold times, the censoring rule, the share statistic, the block bootstrap, the
real-noise design null and the verdict rule.

walk_symbol   gateaud.cap.Stepper (trend_sleeves.walk's state machine; frozen) run once per symbol from `start_ms` to the data
              end with a constant stop multiple k; closed trades as the Stepper records them, plus the position still open
              at the data end (the Stepper records only closed trades).
enrich        per closed trade: hold_h = (exit_ms - entry_ms) / 1 h; the final MFE in log units over the 1h bars from the entry
              close to the exit (longs: max high, shorts: min low); t80_h = hours from entry to the end of the first 1h bar
              whose favourable excursion reaches 80 % of the final MFE; r72 = net R marked at the close of the 1h bar ending
              entry + 72 h (trades held longer than 72 h only). Per open trade: elapsed_h to the last bar's end, the
              mark-to-market net R at the last close.
cell_sample   winners = closed trades with net R > 0, entered in [lo, hi); the CENSORING RULE adds each trade still open at
              the data end, entered in [lo, hi), with elapsed > 72 h and mark-to-market net R > 0 as a winner held > 72 h
              (its hold is at least its elapsed time); other open trades are excluded and counted.
boot_share    share of winners with hold > h, resampled by blocks of `block_days` consecutive UTC entry days counted from
              the cell's first entry day (block_days 1 = the entry-day bootstrap); B draws; q05 / q95.
world_null    the real-noise design null (PS-1(d)): a cell's real winners keep their entry days; their holds are replaced
              by uniform rank scores (ties broken at random, never printed); a world with true share p marks score > 1 - p
              as 'long'; a synthetic cell is a circular block resample of the cell's calendar days in world blocks of
              `world_days`; the candidate interval is applied to each synthetic cell.
"""

from __future__ import annotations

import numpy as np

from . import common as C


# ============================================================================ walk and trade metrics
def walk_symbol(sym: str, d: dict, k: float, start_ms: int, end_ms: int) -> tuple[list[dict], dict | None]:
    from ai_trader.research.gateaud import cap as GC

    sp = GC.Stepper(sym, d, start_ms)
    sp.advance(end_ms, lambda _t: k)
    op = None
    if sp.pos != 0:
        op = {"symbol": sym, "side": int(sp.pos), "entry_ms": int(sp.ets), "entry": float(sp.entry), "stop": float(sp.stop), "ebar": int(sp.ebar),
              "sigma": float(sp.esig)}
    return list(sp.trades), op


def _bars(d: dict, entry_ms: int, exit_ms: int | None):
    ts = np.asarray(d["path"]["ts"], np.int64)
    i0 = int(np.searchsorted(ts, entry_ms, side="left"))
    i1 = len(ts) if exit_ms is None else int(np.searchsorted(ts, exit_ms - C.H1, side="right"))
    return ts, i0, max(i0, i1)


def enrich(tr: dict, d: dict) -> dict:
    """hold_h, mfe (log), t80_h, r72 for one closed trade (see module doc)."""
    from ai_trader.agent.trend_sleeves import net_r

    side, e, stop = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    ent, ext = int(tr["entry_ms"]), int(tr["exit_ms"])
    ts, i0, i1 = _bars(d, ent, ext)
    hi, lo, cl = (np.asarray(d["path"][x], float)[i0:i1] for x in ("h", "l", "c"))
    out = {"symbol": tr["symbol"], "side": side, "entry_ms": ent, "exit_ms": ext, "why": tr["why"], "net_r": float(tr["net_r"]),
           "hold_h": (ext - ent) / C.H1, "mfe": None, "t80_h": None, "r72": None, "censored": False}
    if i1 > i0:
        fav = np.log(hi / e) if side > 0 else np.log(e / lo)
        run = np.maximum.accumulate(fav)
        mfe = float(run[-1])
        out["mfe"] = mfe
        if mfe > 0:
            j = int(np.argmax(fav >= C.T80 * mfe))
            out["t80_h"] = (int(ts[i0 + j]) + C.H1 - ent) / C.H1
        if out["hold_h"] > C.TS_H:
            j72 = int(np.searchsorted(ts, ent + int(C.TS_H) * C.H1 - C.H1, side="left"))
            if j72 < len(ts) and int(ts[j72]) == ent + int(C.TS_H) * C.H1 - C.H1:
                out["r72"] = float(net_r(side, e, stop, float(d["path"]["c"][j72])))
    return out


def enrich_open(op: dict, d: dict) -> dict:
    from ai_trader.agent.trend_sleeves import net_r

    ts = np.asarray(d["path"]["ts"], np.int64)
    last = len(ts) - 1
    return {"symbol": op["symbol"], "side": op["side"], "entry_ms": op["entry_ms"], "exit_ms": None, "why": "open", "censored": True,
            "elapsed_h": (int(ts[last]) + C.H1 - op["entry_ms"]) / C.H1, "m2m_r": float(net_r(op["side"], op["entry"], op["stop"], float(d["path"]["c"][last])))}


# ============================================================================ cells
def cell_sample(closed: list[dict], opened: list[dict], lo: int, hi: int, *, censor_rule: bool = True) -> dict:
    """Winners' entry_ms and hold_h for one segment (entries in [lo, hi)), with the censoring rule."""
    cw = [t for t in closed if lo <= t["entry_ms"] < hi and t["net_r"] > 0]
    cl = [t for t in closed if lo <= t["entry_ms"] < hi and t["net_r"] <= 0]
    op = [t for t in opened if lo <= t["entry_ms"] < hi]
    added = [t for t in op if t["elapsed_h"] > C.TS_H and t["m2m_r"] > 0] if censor_rule else []
    ent = np.asarray([t["entry_ms"] for t in cw] + [t["entry_ms"] for t in added], np.int64)
    hold = np.asarray([t["hold_h"] for t in cw] + [t["elapsed_h"] for t in added], float)
    return {"entry_ms": ent, "hold_h": hold, "n_closed_winners": len(cw), "n_losers": len(cl), "n_open": len(op), "n_open_added": len(added),
            "n_open_excluded": len(op) - len(added), "winners": cw, "losers": cl}


def _groups(entry_ms: np.ndarray, block_days: int) -> np.ndarray:
    day = entry_ms // C.DAY
    if len(day) == 0:
        return day
    return (day - day.min()) // max(int(block_days), 1)


def boot_share(ind: np.ndarray, entry_ms: np.ndarray, block_days: int = 1, *, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """Block bootstrap of the share mean(ind); blocks = `block_days` consecutive UTC entry days (only blocks with entries)."""
    ind = np.asarray(ind, float)
    n = len(ind)
    if n == 0:
        return {"share": None, "n": 0, "blocks": 0, "q05": None, "q95": None, "p_le_p0": None}
    g = _groups(np.asarray(entry_ms, np.int64), block_days)
    ug, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    sm = np.bincount(inv, weights=ind)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    sh = sm[pick].sum(1) / cnt[pick].sum(1)
    return {"share": float(ind.mean()), "n": int(n), "blocks": int(len(ug)), "block_days": int(block_days), "q05": float(np.quantile(sh, 0.05)),
            "q50": float(np.quantile(sh, 0.5)), "q95": float(np.quantile(sh, 0.95)), "p_le_p0": float((sh <= C.P0).mean()), "n_boot": n_boot, "seed": seed}


def verdict(b: dict) -> dict:
    """The ideation's bootstrap rule (lb90 > 0.5 / ub90 < 0.5); kept for the descriptive intervals only (see thr_verdict)."""
    lb, ub = b.get("q05"), b.get("q95")
    return {"pass": bool(lb is not None and lb > C.P0), "contra": bool(ub is not None and ub < C.P0)}


def thr_verdict(share: float | None, thr: dict) -> dict:
    """The registered rule (premise amendment 1): pass iff the share exceeds the cell's design-null q95 (hi), contradict iff
    it is below the design-null q05 (lo); hi / lo were fixed by the premise from the real cell's dependence (ranks only)."""
    if share is None:
        return {"pass": False, "contra": False}
    return {"pass": bool(share > thr["hi"]), "contra": bool(share < thr["lo"])}


def segment_verdicts(v: dict, is_keys: tuple[str, ...], ho_key: str = "HO") -> dict:
    """v: cell -> {'pass', 'contra'}. IS: supports iff every IS cell passes; contradicts iff some IS cell contradicts. HO:
    supports iff IS supports and HO passes; contradicts iff HO contradicts."""
    if any(v[e]["contra"] for e in is_keys):
        is_v = "contradicts"
    elif all(v[e]["pass"] for e in is_keys):
        is_v = "supports"
    else:
        is_v = "inconclusive"
    if v[ho_key]["contra"]:
        ho_v = "contradicts"
    elif is_v == "supports" and v[ho_key]["pass"]:
        ho_v = "supports"
    else:
        ho_v = "inconclusive"
    return {"cells": v, "llm_in_sample": is_v, "clean_holdout": ho_v}


def p_null(share: float | None, shares_null: list[float]) -> float | None:
    """One-sided design-null p: (1 + #null shares >= observed) / (N + 1)."""
    if share is None or not shares_null:
        return None
    x = np.asarray(shares_null, float)
    return float((1 + (x >= share).sum()) / (len(x) + 1))


def p_one_sided(b: dict) -> float | None:
    if b.get("p_le_p0") is None:
        return None
    return float((1 + round(b["p_le_p0"] * b["n_boot"])) / (b["n_boot"] + 1))


# ============================================================================ real-noise design null (PS-1(d))
def rank_scores(hold: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform scores in (0, 1) from the ranks of `hold`, ties broken at random. Only ranks are used; no location is kept."""
    n = len(hold)
    if n == 0:
        return np.asarray([], float)
    order = np.lexsort((rng.random(n), np.asarray(hold, float)))
    u = np.empty(n)
    u[order] = (np.arange(n) + 0.5) / n
    return u


def world_draw(entry_ms: np.ndarray, world_days: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A circular block resample of the cell's calendar days (blocks of world_days) covering its day span: (indices of the
    drawn items, their synthetic entry times; the k-th drawn calendar day, empty or not, becomes synthetic day k)."""
    day = entry_ms // C.DAY
    d0, d1 = int(day.min()), int(day.max())
    span = d1 - d0 + 1
    rel = day - d0
    order = np.argsort(rel, kind="stable")
    ud, starts = np.unique(rel[order], return_index=True)
    ends = np.r_[starts[1:], len(order)]
    by_day = {int(u_): order[a:b] for u_, a, b in zip(ud, starts, ends, strict=True)}
    picks, days, got = [], [], 0
    while got < span:
        s = int(rng.integers(0, span))
        for j in range(world_days):
            if got >= span:
                break
            ix = by_day.get((s + j) % span)
            if ix is not None:
                picks.append(ix)
                days.append(np.full(len(ix), got, np.int64))
            got += 1
    if not picks:
        return np.asarray([], np.int64), np.asarray([], np.int64)
    return np.concatenate(picks), np.concatenate(days) * C.DAY


def world_null(entry_ms: np.ndarray, hold: np.ndarray, *, p_true: float, world_days: int, block_days: tuple[int, ...], n_world: int, n_boot: int,
               seed: int) -> dict:
    """P(pass) and P(contra) and 90 % coverage of the candidate interval(s) under a world with true share p_true."""
    rng = np.random.default_rng(seed)
    entry_ms = np.asarray(entry_ms, np.int64)
    res = {b: {"pass": 0, "contra": 0, "cover": 0} for b in block_days}
    shares = []
    for w in range(n_world):
        u = rank_scores(hold, rng)
        long_ = (u > 1.0 - p_true).astype(float)
        p_pop = float(long_.mean())
        ii, e_new = world_draw(entry_ms, world_days, rng)
        if len(ii) == 0:
            continue
        x = long_[ii]
        shares.append(float(x.mean()))
        for b in block_days:
            bt = boot_share(x, e_new, b, n_boot=n_boot, seed=int(rng.integers(0, 2**31 - 1)))
            res[b]["pass"] += int(bt["q05"] > C.P0)
            res[b]["contra"] += int(bt["q95"] < C.P0)
            res[b]["cover"] += int(bt["q05"] <= p_pop <= bt["q95"])
    n = max(len(shares), 1)
    sh = np.asarray(shares, float)
    return {"p_true": p_true, "world_days": world_days, "n_world": len(shares), "share_sd": float(np.std(sh)) if shares else None,
            "share_q05": float(np.quantile(sh, 0.05)) if shares else None, "share_q95": float(np.quantile(sh, 0.95)) if shares else None,
            "shares": [round(float(x), 5) for x in sh],
            **{f"b{b}": {"p_pass": res[b]["pass"] / n, "p_contra": res[b]["contra"] / n, "coverage": res[b]["cover"] / n} for b in block_days}}


def within_day_icc(ind: np.ndarray, entry_ms: np.ndarray) -> float | None:
    """One-way ANOVA intra-class correlation of an indicator by UTC entry day (descriptive; a location-free dependence summary)."""
    x = np.asarray(ind, float)
    day = np.asarray(entry_ms, np.int64) // C.DAY
    ud, inv = np.unique(day, return_inverse=True)
    k, n = len(ud), len(x)
    if k < 2 or n <= k:
        return None
    cnt = np.bincount(inv).astype(float)
    mu = np.bincount(inv, weights=x) / cnt
    gm = x.mean()
    msb = float((cnt * (mu - gm) ** 2).sum() / (k - 1))
    msw = float(((x - mu[inv]) ** 2).sum() / (n - k))
    n0 = (n - (cnt ** 2).sum() / n) / (k - 1)
    den = msb + (n0 - 1) * msw
    return None if den <= 0 else float((msb - msw) / den)


def quantiles(x: np.ndarray, qs=(0.5, 0.75, 0.9)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"q{int(q * 100)}": (float(np.quantile(x, q)) if len(x) else None) for q in qs}


def share_after_72(winners: list[dict]) -> float | None:
    """Share of the winners' total net R earned after the 72 h mark (descriptive)."""
    tot = sum(t["net_r"] for t in winners)
    if tot <= 0:
        return None
    after = sum(t["net_r"] - t["r72"] for t in winners if t["hold_h"] > C.TS_H and t.get("r72") is not None)
    return float(after / tot)


def lognormal_check(n: int, n_days: int, p_true: float, *, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic winners' set with known share for unit tests: n winners on n_days days, log-hold normal with a day effect."""
    day = np.sort(rng.integers(0, n_days, n)).astype(np.int64)
    eff = rng.normal(0, 0.5, n_days)[day]
    z = eff + rng.normal(0, 1.0, n)
    from scipy.stats import norm

    thr = float(norm.ppf(1 - p_true) * np.sqrt(1.25))          # the population threshold (marginal sd sqrt(0.5^2 + 1))
    hold = C.TS_H * np.exp(z - thr)
    return day * C.DAY, hold
