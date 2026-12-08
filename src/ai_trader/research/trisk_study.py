"""TRISK: a book-level risk layer for the trend sleeves (H-TRISK-1..2, research/hypotheses.yaml block TRISK). Not alpha.

Registered before any overlay was computed (diary "XSD/TRISK design registered before results", 2026-12-08). Research only:
no orders, nothing in live code, data/live, risk limits or the desk contract.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trisk_study build                # trade layer + per-trade MTM
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trisk_study insample             # grids, llm_in_sample only
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trisk_study final [--record]     # gate, holdout read once

Stream: spec A (stress unit zoo_ensemble), spec B (trend_spec tsmom_30d) and the legacy trend_4h on universe L, base
parameters and execution, live costs + funding (stress.r_net), each trade marked to market at every 00:00 UTC 1h close
(port_study.mtm; per trade the increments sum to r_net). The overlays act on spec A trades at entry (the engine sizes at
entry); a skipped trade is not re-entered later.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "trisk"
AS_OF = datetime(2026, 12, 8, tzinfo=UTC)
CUTOFF = date(2026, 7, 1)
GRID_START = date(2021, 6, 1)
EPOCH = date(1970, 1, 1)
SEED = 20261208
N_BOOT, BLOCK = 5000, 20.0
UNITS = {"zoo_ensemble": "A", "trend_4h": "t4h"}
SPEC_B = "spec_b_tsmom30"
K_FLOOR = 0.25
WARM = 30
GRID1 = [(h, c) for h in (10.0, 20.0, 40.0) for c in (1.0, 2.0)]
GRID2 = [(v, w) for v in (2.0, 3.0, 4.5, 6.0) for w in (30, 60)]
PRIMARY1, PRIMARY2 = (20.0, 2.0), (3.0, 60)


# ====================================================================== build
def _mtm_per_trade(t: pl.DataFrame, rn: np.ndarray, mid_ms: np.ndarray, mid_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(trade row, day index, R) increments; per trade they sum to r_net (port_study.mtm, with trade ids)."""
    from ai_trader.research import port_study as P
    from ai_trader.research import stress as S

    kind = t["kind"].to_numpy()
    e, s, x, d = (t[k].to_numpy().astype(float) for k in ("entry", "stop", "exit", "side"))
    den = np.abs(e - s) + e * S.base_budget(kind)
    ems, xms = S._ms(t["entry_ts"]), S._ms(t["exit_ts"])
    ids, days, vals = [], [], []
    for i in range(t.height):
        a = int(np.searchsorted(mid_ms, ems[i], "right"))
        b = int(np.searchsorted(mid_ms, xms[i], "left"))
        px = np.r_[e[i], mid_px[a:b], x[i]]
        inc = d[i] * np.diff(px) / den[i]
        dd = np.r_[P._day(mid_ms[a:b]), P._day(xms[i])]
        inc[-1] += rn[i] - d[i] * (x[i] - e[i]) / den[i]
        ids.append(np.full(len(inc), i))
        days.append(dd)
        vals.append(inc)
    return np.concatenate(ids), np.concatenate(days), np.concatenate(vals)


def symbol_job(sym: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    from ai_trader.research import port_study as P
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    P._cap_duckdb()
    U = S.units()
    ctx = S.load_ctx(sym, AS_OF, need_rb=False, need_15m=False)
    if ctx is None:
        return pl.DataFrame(), pl.DataFrame()
    frames = []
    for n in UNITS:
        if U[n].symbols is None or sym in U[n].symbols:
            frames.append(S._norm(S.annotate(S.run_unit(ctx, U[n], S.base_params(n)), ctx, n, "base")))
    sig_b = TS.single_signal("tsmom_30d", ctx.f4)
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    frames.append(S._norm(S.annotate(TS.walk(sig_b, bars, TS.Spec("tsmom_30d", signal="tsmom_30d")), ctx, SPEC_B, "base")))
    tr = pl.concat([f for f in frames if f.height], how="vertical_relaxed")
    rn = S.r_net(tr)
    f1 = ctx.f1.filter((pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
    mid_ms, mid_px = S._ms(f1["close_ts"]), f1["close"].to_numpy().astype(float)
    ids, dd, vv = _mtm_per_trade(tr, rn, mid_ms, mid_px)
    trades = tr.select("unit", "symbol", "side", "entry_ts", "exit_ts", "entry", "stop", "exit", "why", "kind").with_columns(
        pl.Series("r_net", rn), pl.Series("row", np.arange(tr.height)))
    inc = pl.DataFrame({"row": ids, "day": dd, "r": vv}).group_by("row", "day").agg(pl.col("r").sum())
    return trades, inc


def build() -> dict:
    from ai_trader.research.trend_zoo_study import UNIVERSE

    OUT.mkdir(parents=True, exist_ok=True)
    T_all, I_all, log, off = [], [], [], 0
    for sym in UNIVERSE:
        t0 = time.time()
        tr, inc = symbol_job(sym)
        if tr.height == 0:
            continue
        tr = tr.with_columns((pl.col("row") + off).alias("tid"))
        inc = inc.with_columns((pl.col("row") + off).alias("tid"))
        off += tr.height
        T_all.append(tr.drop("row"))
        I_all.append(inc.drop("row"))
        log.append({"symbol": sym, "trades": tr.height, "secs": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
    trades = pl.concat(T_all, how="vertical_relaxed")
    inc = pl.concat(I_all)
    trades.write_parquet(OUT / "trades.parquet")
    inc.write_parquet(OUT / "inc.parquet")
    # check: sum of increments per trade = r_net
    chk = inc.group_by("tid").agg(pl.col("r").sum().alias("s")).join(trades.select("tid", "r_net"), on="tid")
    err = float((chk["s"] - chk["r_net"]).abs().max())
    meta = {"as_of": AS_OF.isoformat(), "symbols": log, "mtm_sum_max_abs_err": err, "built": datetime.now(UTC).isoformat()}
    (OUT / "build_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("mtm check max |sum - r_net|", err, flush=True)
    return meta


# ====================================================================== overlays
def cap_allows(k_open: int, rho: float, v_max: float) -> bool:
    """Equal-risk book variance (in R^2) with k_open + 1 positions and mean pairwise correlation rho stays <= v_max."""
    rp = max(0.0, rho) if np.isfinite(rho) else 0.0
    return (k_open + 1) * (1 + k_open * rp) <= v_max + 1e-12


def vol_multiplier(x: np.ndarray, hl: float, cap: float, floor: float = K_FLOOR, warm: int = WARM) -> np.ndarray:
    """k_t = clip(sigma*_t / sigma_hat_t, floor, cap): sigma_hat_t = sqrt(EWMA of x^2, half-life hl) over days < t,
    sigma*_t = the median of sigma_hat over days <= t (expanding, causal). k = 1 before `warm` days of history."""
    x = np.nan_to_num(np.asarray(x, float))
    n = len(x)
    a = 1 - 0.5 ** (1 / hl)
    v = np.full(n, np.nan)
    acc, wsum = 0.0, 0.0
    for t in range(n):
        if t >= warm and wsum > 0:
            v[t] = acc / wsum
        acc = (1 - a) * acc + a * x[t] ** 2
        wsum = (1 - a) * wsum + a
    s = np.sqrt(v)
    k = np.ones(n)
    hist: list[float] = []
    import bisect

    for t in range(n):
        if np.isfinite(s[t]) and s[t] > 0:
            bisect.insort(hist, s[t])
            med = hist[len(hist) // 2] if len(hist) % 2 else 0.5 * (hist[len(hist) // 2 - 1] + hist[len(hist) // 2])
            k[t] = min(max(med / s[t], floor), cap)
    return k


def load() -> tuple[pl.DataFrame, pl.DataFrame, list[date]]:
    trades = pl.read_parquet(OUT / "trades.parquet")
    inc = pl.read_parquet(OUT / "inc.parquet")
    grid = [GRID_START + timedelta(days=i) for i in range((AS_OF.date() - GRID_START).days)]
    return trades, inc, grid


def stream(inc: pl.DataFrame, tids: np.ndarray, w: np.ndarray | None, grid: list[date]) -> np.ndarray:
    """Daily R on the grid of the trades `tids`, each scaled by w (None = 1)."""
    g0 = (grid[0] - EPOCH).days
    sub = inc.filter(pl.col("tid").is_in(tids.tolist()))
    r = sub["r"].to_numpy()
    if w is not None:
        mp = dict(zip(tids.tolist(), w.tolist(), strict=True))
        r = r * np.array([mp[t] for t in sub["tid"].to_list()])
    d = sub["day"].to_numpy() - g0
    ok = (d >= 0) & (d < len(grid))
    return np.bincount(d[ok], weights=r[ok], minlength=len(grid))[: len(grid)]


def side_returns(syms: list[str], grid: list[date]) -> tuple[dict[str, np.ndarray], int]:
    """Daily log returns of each symbol on the grid (from the XSD lake panel: complete 1h days, 00:00 -> 00:00)."""
    from ai_trader.research import xsd_study as X

    p = X.load_panel("lake_L")
    R = X.daily_logret(p)
    g0 = (grid[0] - EPOCH).days
    out = {}
    for s in syms:
        j = p.syms.index(s)
        rows = g0 - p.d0 + np.arange(len(grid))
        v = np.full(len(grid), np.nan)
        ok = (rows >= 0) & (rows < R.shape[0])
        v[ok] = R[rows[ok], j]
        out[s] = v
    return out, g0


def corr_cap(A: pl.DataFrame, rets: dict[str, np.ndarray], g0: int, v_max: float | None, W: int, k_fixed: int | None = None) -> np.ndarray:
    """Taken mask over spec A trades (sorted by entry) under the correlation-aware cap (or a fixed cap k_fixed)."""
    ent = A["entry_ts"].to_list()
    ext = A["exit_ts"].to_list()
    sym = A["symbol"].to_list()
    side = A["side"].to_numpy().astype(float)
    taken = np.zeros(A.height, dtype=bool)
    open_: list[int] = []
    for i in range(A.height):
        open_ = [j for j in open_ if ext[j] > ent[i]]
        k = len(open_)
        if k_fixed is not None:
            ok = k < k_fixed
        elif k == 0:
            ok = True
        else:
            dday = (ent[i].date() - EPOCH).days - g0
            lo = max(dday - W, 0)
            M = np.column_stack([rets[sym[j]][lo:dday] * side[j] for j in [*open_, i]])
            M = M[np.all(np.isfinite(M), axis=1)]
            if len(M) < max(10, W // 2):
                rho = 1.0  # unknown correlation: treat as one bet (conservative)
            else:
                C = np.corrcoef(M, rowvar=False)
                n = C.shape[0]
                rho = float((C.sum() - np.trace(C)) / (n * (n - 1)))
            ok = cap_allows(k, rho, v_max)
        if ok:
            taken[i] = True
            open_.append(i)
    return taken


def concurrency(A: pl.DataFrame, mask: np.ndarray, grid: list[date]) -> dict:
    g = np.array([datetime(d.year, d.month, d.day, tzinfo=UTC) for d in grid])
    cnt = np.zeros(len(grid))
    ent = np.array(A["entry_ts"].to_list())[mask]
    ext = np.array(A["exit_ts"].to_list())[mask]
    for e, x in zip(ent, ext, strict=True):
        cnt += (g >= e) & (g < x)
    return {"mean": float(cnt.mean()), "p50": float(np.median(cnt)), "p90": float(np.percentile(cnt, 90)), "max": float(cnt.max())}


# ====================================================================== statistics
def seg_mask(grid: list[date], seg: str) -> np.ndarray:
    return np.array([(d < CUTOFF) == (seg == "llm_in_sample") for d in grid])


def sharpe(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def paired_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, list[float]]:
    """Sharpe(a) - Sharpe(b), stationary bootstrap (block 20, 5000 draws), one-sided p (H0 centred) and 95% CI."""
    from ai_trader.research.xsd_study import boot_idx

    d0 = sharpe(a) - sharpe(b)
    ds = []
    for k in range(0, N_BOOT, 500):
        ix = boot_idx(len(a), rng, min(500, N_BOOT - k), BLOCK)
        A, B = a[ix], b[ix]
        sa = A.mean(1) / A.std(1, ddof=1) * math.sqrt(365)
        sb = B.mean(1) / B.std(1, ddof=1) * math.sqrt(365)
        ds.append(sa - sb)
    ds = np.concatenate(ds)
    return float(d0), float(np.mean(ds - d0 >= d0)), [float(np.nanpercentile(ds, 2.5)), float(np.nanpercentile(ds, 97.5))]


def risk(x: np.ndarray, scale: float) -> dict:
    from ai_trader.research.xsd_study import cvar, max_dd

    z = x / scale
    return {"max_dd": max_dd(z), "cvar5": cvar(z), "ann_vol_scaled": float(np.std(z, ddof=1) * math.sqrt(365))}


def compare(base: np.ndarray, ov: np.ndarray, grid: list[date], rng: np.random.Generator) -> dict:
    out = {}
    act = np.cumsum(np.abs(base) > 0) > 0
    mis = seg_mask(grid, "llm_in_sample") & act
    sb, so = float(np.std(base[mis], ddof=1)), float(np.std(ov[mis], ddof=1))
    for sg in ("llm_in_sample", "clean_holdout"):
        m = seg_mask(grid, sg) & act
        d0, p, ci = paired_diff(ov[m], base[m], rng)
        rb, ro = risk(base[m], sb), risk(ov[m], so)
        out[sg] = {"days": int(m.sum()), "sharpe_base": sharpe(base[m]), "sharpe_overlay": sharpe(ov[m]), "diff": d0, "p_one": p, "ci95": ci,
                   "base": rb, "overlay": ro, "dd_smaller": ro["max_dd"] > rb["max_dd"], "cvar_smaller": ro["cvar5"] > rb["cvar5"]}
    return out


def verdicts(c: dict) -> tuple[str, str]:
    i, h = c["llm_in_sample"], c["clean_holdout"]
    is_ok = i["diff"] > 0 and i["p_one"] < 0.05 and i["dd_smaller"] and i["cvar_smaller"]
    is_bad = i["diff"] <= 0 and not i["dd_smaller"] and not i["cvar_smaller"]
    v_is = "supports" if is_ok else "contradicts" if is_bad else "inconclusive"
    ho_ok = is_ok and h["diff"] > 0 and h["p_holm"] < 0.05 and h["dd_smaller"] and h["cvar_smaller"]
    ho_bad = h["diff"] <= 0 and not h["dd_smaller"] and not h["cvar_smaller"]
    return v_is, ("supports" if ho_ok else "contradicts" if ho_bad else "inconclusive")


# ====================================================================== runs
def overlays() -> dict:
    trades, inc, grid = load()
    A = trades.filter(pl.col("unit") == "zoo_ensemble").sort("entry_ts", "symbol")
    tidA = A["tid"].to_numpy()
    base = stream(inc, tidA, None, grid)
    Tbook = stream(inc, trades["tid"].to_numpy(), None, grid)
    g0 = (grid[0] - EPOCH).days
    eday = np.array([(d.date() - EPOCH).days - g0 for d in A["entry_ts"].to_list()])
    o1, k1 = {}, {}
    for h, c in GRID1:
        k = vol_multiplier(Tbook, h, c)
        w = k[np.clip(eday, 0, len(grid) - 1)]
        w = np.where(eday >= 0, w, 1.0)
        o1[(h, c)] = stream(inc, tidA, w, grid)
        k1[(h, c)] = (k, w)
    rets, g0 = side_returns(sorted(A["symbol"].unique().to_list()), grid)
    o2, t2 = {}, {}
    for v, W in GRID2:
        tk = corr_cap(A, rets, g0, v, W)
        o2[(v, W)] = stream(inc, tidA[tk], None, grid)
        t2[(v, W)] = tk
    fixed = {}
    for kf in (2, 3):
        tk = corr_cap(A, rets, g0, None, 60, k_fixed=kf)
        fixed[kf] = (stream(inc, tidA[tk], None, grid), tk)
    return {"grid": grid, "A": A, "base": base, "T": Tbook, "o1": o1, "k1": k1, "o2": o2, "t2": t2, "fixed": fixed, "inc": inc, "tidA": tidA}


def _is_sharpes(d: dict, base: np.ndarray, grid: list[date]) -> dict:
    act = np.cumsum(np.abs(base) > 0) > 0
    m = seg_mask(grid, "llm_in_sample") & act
    return {k: sharpe(v[m]) for k, v in d.items()}


def insample() -> dict:
    o = overlays()
    base, grid = o["base"], o["grid"]
    act = np.cumsum(np.abs(base) > 0) > 0
    m = seg_mask(grid, "llm_in_sample") & act
    s1, s2 = _is_sharpes(o["o1"], base, grid), _is_sharpes(o["o2"], base, grid)
    out = {"base_is_sharpe": sharpe(base[m]), "H-TRISK-1": {str(k): v for k, v in s1.items()}, "H-TRISK-2": {str(k): v for k, v in s2.items()},
           "fixed_is_sharpe": {k: sharpe(v[0][m]) for k, v in o["fixed"].items()}}
    print(json.dumps(out, indent=1, default=float), flush=True)
    return out


def final(record: bool = False) -> dict:
    from ai_trader.research import econ_gate as G

    rng = np.random.default_rng(SEED)
    o = overlays()
    base, grid, A = o["base"], o["grid"], o["A"]
    act = np.cumsum(np.abs(base) > 0) > 0
    mis = seg_mask(grid, "llm_in_sample") & act
    res: dict = {"as_of": AS_OF.isoformat(), "base": {}, "hyp": {}}
    for sg in ("llm_in_sample", "clean_holdout"):
        m = seg_mask(grid, sg) & act
        res["base"][sg] = {"sharpe": sharpe(base[m]), "days": int(m.sum()), "trades": int(((A["entry_ts"].dt.date() < CUTOFF) == (sg == "llm_in_sample")).sum())}
    res["base"]["concurrency"] = concurrency(A, np.ones(A.height, bool), grid)
    mech = {"H-TRISK-1": "Volatility clusters while trend return per unit of risk is not higher in high-vol states; scaling risk inversely to the trend book's recent vol trims crowded high-vol episodes.",
            "H-TRISK-2": "Same-side crypto trend positions are near one bet; the k-th correlated position adds variance ~k x rho but little independent expected return."}
    for hid, key, prim in (("H-TRISK-1", "o1", PRIMARY1), ("H-TRISK-2", "o2", PRIMARY2)):
        d = o[key]
        s = _is_sharpes(d, base, grid)
        sel = max(s, key=lambda k: s[k] if np.isfinite(s[k]) else -9)
        V = np.column_stack([d[k][mis] for k in d])
        srs = [v.mean() / v.std(ddof=1) for v in V.T if v.std(ddof=1) > 0]
        var_sr = float(np.var(srs, ddof=1))
        spec = G.GateSpec(name=f"{hid}:llm_in_sample", horizon=1, step=1, expected_sign=1, mechanism=mech[hid], family="TRISK", hypothesis=hid,
                          n_trials=len(d), n_boot=999, n_placebo=499)
        card = G.strategy_gate(d[sel][mis], spec, dates=[g for g, k in zip(grid, mis, strict=True) if k], variants=V, var_sr=var_sr)
        card["segment"] = "llm_in_sample"
        G.write_card(card, OUT / "cards" / f"{hid}_llm_in_sample.json")
        print(G.summary_line(card), flush=True)
        cmp_sel = compare(base, d[sel], grid, rng)
        cmp_prim = compare(base, d[prim], grid, rng)
        cmp_fixed2 = compare(o["fixed"][2][0], d[sel], grid, rng)
        r = {"selected": str(sel), "primary": str(prim), "grid_is_sharpe": {str(k): v for k, v in s.items()}, "compare": cmp_sel,
             "primary_compare": cmp_prim, "vs_fixed2": cmp_fixed2, "gate": card["verdict"], "gate_checks": card["checks"],
             "dsr": card["multiple_testing"]["dsr"]}
        if hid == "H-TRISK-1":
            k, w = o["k1"][sel]
            r["k_entry_quantiles"] = [float(x) for x in np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])]
            r["daily_overlay"] = compare(base, base * k, grid, rng)
        else:
            tk = o["t2"][sel]
            rr = A["r_net"].to_numpy()
            seg_is = (A["entry_ts"].dt.date() < CUTOFF).to_numpy()
            r["skipped_share"] = {sg: float(1 - tk[m_].mean()) for sg, m_ in (("llm_in_sample", seg_is), ("clean_holdout", ~seg_is))}
            r["mean_R_taken_skipped"] = {sg: [float(rr[tk & m_].mean()), float(rr[~tk & m_].mean()) if (~tk & m_).any() else None]
                                         for sg, m_ in (("llm_in_sample", seg_is), ("clean_holdout", ~seg_is))}
            r["concurrency"] = concurrency(A, tk, grid)
            r["concurrency_fixed2"] = concurrency(A, o["fixed"][2][1], grid)
        res["hyp"][hid] = r
    res["fixed_caps_vs_base"] = {str(kf): compare(base, v[0], grid, rng) for kf, v in o["fixed"].items()}
    from ai_trader.research.econ_gate import holm

    for sg in ("llm_in_sample", "clean_holdout"):
        adj = holm({h: v["compare"][sg]["p_one"] for h, v in res["hyp"].items()})
        for h in res["hyp"]:
            res["hyp"][h]["compare"][sg]["p_holm"] = adj[h]
    for h, v in res["hyp"].items():
        v_is, v_ho = verdicts(v["compare"])
        if v["gate"] == "fail":
            v_is = "inconclusive" if v_is == "supports" else v_is
            v_ho = "inconclusive" if v_ho == "supports" else v_ho
        v["verdicts"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
        print(h, v["verdicts"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record:
        record_all(res)
    return res


def record_all(res: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = ("TRISK (src/ai_trader/research/trisk_study.py): spec A / spec B / trend_4h trade layer on universe L re-run as_of "
            "2026-12-08T00:00Z (stress base, live costs + funding), per-trade daily MTM; overlays at entry on spec A")
    for h, v in res["hyp"].items():
        for sg in ("llm_in_sample", "clean_holdout"):
            c = v["compare"][sg]
            m = {"selected": v["selected"], "primary": v["primary"], **{k: c[k] for k in ("days", "sharpe_base", "sharpe_overlay", "diff", "p_one", "ci95", "base", "overlay")},
                 "p_holm": c.get("p_holm"), "primary_compare": v["primary_compare"][sg], "vs_fixed2": v["vs_fixed2"][sg]}
            if sg == "llm_in_sample":
                m.update({"grid_is_sharpe": v["grid_is_sharpe"], "econ_gate": v["gate"], "gate_card": f"data/research/trisk/cards/{h}_llm_in_sample.json"})
            record(h, sg, v["verdicts"][sg], m, data=data, note="tested cell selected on llm_in_sample; holdout read once")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "insample", "final"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
    elif a.cmd == "insample":
        insample()
    else:
        final(a.record)


if __name__ == "__main__":
    main()
