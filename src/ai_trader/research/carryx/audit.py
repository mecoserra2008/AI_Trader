"""CARRYX Round 0: audit of the frozen CARRY-F cell (P_HAR_zero) and of its place in Book v1b. Descriptive only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 \
        --name carryx_audit -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.audit
        -> data/research/carryx/audit.json

The cell is re-simulated with the CARRY-F code and data (lake as_of 2026-12-08, cached public spot) and must reproduce the
stored stream data/research/carry/streams/grid1_P_HAR_zero.parquet exactly (the check is written into the output). The
event trace then gives what the stored stream cannot: episodes, per-name P&L, gate ON fractions, hurdles, the squeeze day.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.carry import sim as SIM
from ai_trader.research.carry import study as ST
from ai_trader.research.carry.data import DAY_MS, H_MS, OUT, ROOT

XOUT = ROOT / "data" / "research" / "carryx"
CELL = "P_HAR_zero"
EPOCH = date(1970, 1, 1)
CUT_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
IS_START = date(2021, 8, 12)   # the stored stream's common start (results.json stream_start)


def _d(ms: int) -> str:
    return str(datetime.fromtimestamp(ms / 1000, UTC).date())


def holdings(P, trace: list[dict]) -> np.ndarray:
    """(T, K) quantity held after the close of each row, rebuilt from the event trace."""
    T, K = P.perp_c.shape
    j_of = {s: P.syms.index(s) for s in P.syms}
    chg = []
    for e in trace:
        if e["ev"] in ("enter", "rebalance"):
            chg.append((P.row_of(e["ms"]) - 1, j_of[e["sym"]], e["q"]))
        elif e["ev"] in ("exit", "liquidation"):
            chg.append((P.row_of(e["ms"]) - 1, j_of[e["sym"]], 0.0))
    Q = np.full((T, K), np.nan)
    Q[0] = 0.0
    for h, j, q in chg:
        Q[h, j] = q
    for j in range(K):     # forward fill per name
        col = Q[:, j]
        idx = np.where(np.isfinite(col), np.arange(T), 0)
        np.maximum.accumulate(idx, out=idx)
        Q[:, j] = col[idx]
    return np.nan_to_num(Q)


def per_name(P, trace: list[dict], Q: np.ndarray) -> dict:
    """Funding, price (basis) P&L, costs and liquidation losses per name, split llm_in_sample / clean_holdout (per unit capital).
    Price P&L of row h = q held after row h-1 x (dS - dP); a liquidation hour is marked at the close (approximation: the
    residual against the stream total is reported)."""
    dS = np.vstack([np.zeros((1, Q.shape[1])), np.diff(P.spot_c, axis=0)])
    dP = np.vstack([np.zeros((1, Q.shape[1])), np.diff(P.perp_c, axis=0)])
    qprev = np.vstack([np.zeros((1, Q.shape[1])), Q[:-1]])
    pr = np.nan_to_num(qprev * (dS - dP))
    close_ms = P.t0 + (np.arange(P.T) + 1) * H_MS
    is_row = close_ms < CUT_MS
    out = {}
    for j, s in enumerate(P.syms):
        ev = [e for e in trace if e["sym"] == s]
        row = {}
        for seg, sel in (("llm_in_sample", lambda ms: ms < CUT_MS), ("clean_holdout", lambda ms: ms >= CUT_MS)):
            f = sum(e["amount"] for e in ev if e["ev"] == "funding" and sel(e["ms"]))
            c = sum(e["cost"] for e in ev if e["ev"] in ("enter", "exit", "rebalance", "liquidation") and sel(e["ms"]))
            lq = sum(e["lost"] for e in ev if e["ev"] == "liquidation" and sel(e["ms"]))
            p = float(pr[is_row if seg == "llm_in_sample" else ~is_row, j].sum())
            n = sum(1 for e in ev if e["ev"] == "enter" and sel(e["ms"]))
            row[seg] = {"entries": n, "funding": f, "price": p, "costs": c, "liq": lq, "net": f + p - c - lq,
                        "liquidations": sum(1 for e in ev if e["ev"] == "liquidation" and sel(e["ms"]))}
        out[s] = row
    return out


def gate_stats(B: dict, g) -> dict:
    """Per name: share of settlements with the entry condition true, the hurdle (c_rt annualised over the 7-day hold), the
    forecast distribution, per segment."""
    out = {}
    for s, S in B["ser"].items():
        f, c, en = g.forecast[s], B["crt"][s], g.entry[s]
        hurdle = c * 365.0 / 7.0
        r = {}
        for seg, m in (("llm_in_sample", (S.ts < CUT_MS) & (S.ts >= int(datetime(2021, 8, 12, tzinfo=UTC).timestamp() * 1000))),
                       ("clean_holdout", (S.ts >= CUT_MS) & (S.ts < int(ST.AS_OF.timestamp() * 1000)))):
            ok = m & np.isfinite(f) & np.isfinite(c)
            if not ok.any():
                r[seg] = None
                continue
            r[seg] = {"settlements": int(ok.sum()), "share_entry_true": float(en[ok].mean()), "share_f_pos": float((f[ok] > 0).mean()),
                      "hurdle_ann_median": float(np.median(hurdle[ok])), "f_ann_median": float(np.median(f[ok])),
                      "f_ann_p90": float(np.quantile(f[ok], 0.9)), "f_ann_max": float(np.max(f[ok])),
                      "realised_ann_mean": float(np.mean(S.a[ok]))}
        out[s] = r
    return out


def episodes(info: dict) -> dict:
    eps = info["episodes"]
    rows = [{"sym": e["sym"], "t_in": _d(e["t_in"]), "t_out": _d(e["t_out"]), "days": (e["t_out"] - e["t_in"]) / DAY_MS,
             "funding": e["funding"], "costs": e["costs"], "reason": e["reason"], "seg": "IS" if e["t_in"] < CUT_MS else "HO"} for e in eps]
    by_year: dict[str, int] = {}
    for e in rows:
        by_year[e["t_in"][:4]] = by_year.get(e["t_in"][:4], 0) + 1
    d = np.array([e["days"] for e in rows]) if rows else np.zeros(0)
    fc = np.array([e["funding"] - e["costs"] for e in rows]) if rows else np.zeros(0)
    return {"n": len(rows), "entries_by_year": by_year, "median_days": float(np.median(d)) if len(d) else None,
            "p90_days": float(np.quantile(d, 0.9)) if len(d) else None, "share_funding_gt_costs": float((fc > 0).mean()) if len(fc) else None,
            "reasons": {k: sum(1 for e in rows if e["reason"] == k) for k in {e["reason"] for e in rows}}, "list": rows}


def dd_anatomy(x: np.ndarray, days: np.ndarray) -> dict:
    dates = [EPOCH + timedelta(days=int(v)) for v in days]
    c = np.cumsum(x)
    dd = c - np.maximum.accumulate(np.r_[0.0, c])[1:]
    runs, s = [], None
    uw = dd < -1e-12
    for k, u in enumerate(uw):
        if u and s is None:
            s = k
        if not u and s is not None:
            runs.append({"start": str(dates[s]), "end": str(dates[k - 1]), "days": k - s, "depth": float(dd[s:k].min())})
            s = None
    if s is not None:
        runs.append({"start": str(dates[s]), "end": str(dates[-1]) + " (open)", "days": len(uw) - s, "depth": float(dd[s:].min())})
    q = np.sort(x)
    n = len(q)
    from scipy.stats import kurtosis, skew

    i25 = [k for k, d in enumerate(dates) if d == date(2025, 3, 2)]
    ex = np.delete(x, i25)
    return {"days": n, "ann_mean": float(x.mean() * 365), "ann_vol": float(x.std(ddof=1) * math.sqrt(365)),
            "sharpe": float(x.mean() / x.std(ddof=1) * math.sqrt(365)), "skew": float(skew(x)), "kurt_excess": float(kurtosis(x)),
            "max_dd": float(dd.min()), "share_days_underwater": float(uw.mean()), "cvar_1pct": float(q[: max(1, int(0.01 * n))].mean()),
            "cvar_5pct": float(q[: max(1, int(0.05 * n))].mean()), "worst_episodes": sorted(runs, key=lambda r: r["depth"])[:5],
            "longest_underwater": sorted(runs, key=lambda r: -r["days"])[:3],
            "ex_2025_03_02": {"sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(365)), "ann_mean": float(ex.mean() * 365),
                              "skew": float(skew(ex)), "max_dd": float((np.cumsum(ex) - np.maximum.accumulate(np.r_[0.0, np.cumsum(ex)])[1:]).min())}}


def squeeze_day(P, trace: list[dict], Q: np.ndarray, day: date = date(2025, 3, 2)) -> dict:
    d0 = int((day - EPOCH).days) * DAY_MS
    h0, h1 = P.row_of(d0), P.row_of(d0 + DAY_MS)
    held = {P.syms[j]: float(Q[h0 - 1, j]) for j in range(Q.shape[1]) if Q[h0 - 1, j] > 0}
    moves = {}
    for s in held:
        j = P.syms.index(s)
        moves[s] = {"perp_close_prev": float(P.perp_c[h0 - 1, j]), "perp_high_day": float(np.nanmax(P.perp_h[h0:h1, j])),
                    "perp_close_day": float(P.perp_c[h1 - 1, j]), "spot_close_prev": float(P.spot_c[h0 - 1, j]),
                    "spot_close_day": float(P.spot_c[h1 - 1, j]),
                    "max_rally_pct": float(np.nanmax(P.perp_h[h0:h1, j]) / P.perp_c[h0 - 1, j] - 1),
                    "basis_close_prev_bp": float(1e4 * math.log(P.perp_c[h0 - 1, j] / P.spot_c[h0 - 1, j])),
                    "basis_close_day_bp": float(1e4 * math.log(P.perp_c[h1 - 1, j] / P.spot_c[h1 - 1, j]))}
    ev = [{k: (v if not isinstance(v, float) else round(v, 8)) for k, v in e.items()} | {"t": datetime.fromtimestamp(e["ms"] / 1000, UTC).isoformat()}
          for e in trace if d0 <= e["ms"] <= d0 + DAY_MS and e["ev"] != "funding"]
    return {"held_at_start": held, "moves": moves, "events": ev}


def book_role() -> dict:
    import pandas as pd

    out = {}
    v1b = pd.read_parquet(ROOT / "data/research/bookv1/book_daily_v1b.parquet")
    v1 = pd.read_parquet(ROOT / "data/research/bookv1/book_daily.parquet")
    for nm, b in (("v1b", v1b), ("v1", v1)):
        if "__index_level_0__" in b.columns:
            b = b.set_index("__index_level_0__")
        b = b.loc["2021-01-01":"2026-12-22"]
        cov = float(np.cov(b["contrib_CARRY"], b["book"])[0, 1])
        out[nm] = {"carry_var_share": cov / float(b["book"].var()), "carry_contrib_ann": float(b["contrib_CARRY"].mean() * 365),
                   "carry_contrib_by_year": {str(y): float(g.sum()) for y, g in b["contrib_CARRY"].groupby(b.index.year)},
                   "corr_carry_rest": float(np.corrcoef(b["contrib_CARRY"], b["book"] - b["contrib_CARRY"])[0, 1]),
                   "book_2025_03_02": float(b.loc["2025-03-02", "book"]), "carry_2025_03_02": float(b.loc["2025-03-02", "contrib_CARRY"]),
                   "book_2024_11_10": float(b.loc["2024-11-10", "book"]),
                   "eff_carry_leverage_p50_p99_max": [float(x) for x in np.nanpercentile(b["e_CARRY"] * b["L_CARRY"], [50, 99, 100])]}
    bt = json.loads((ROOT / "data/research/bookv1/backtest.json").read_text())
    out["bookx_vol_scaled_carry_stream"] = bt["components"].get("CARRY|grid1_P_HAR_zero")
    out["v1_cluster_carry"] = bt["components"].get("cluster|CARRY")
    return out


def run() -> dict:
    XOUT.mkdir(parents=True, exist_ok=True)
    import time
    t0 = time.time()
    B = ST.build()
    print(f"built panel {time.time() - t0:.0f}s", flush=True)
    g = ST.gate_for(B, ST.GRID1[CELL])
    print(f"gate {time.time() - t0:.0f}s", flush=True)
    trace: list[dict] = []
    r = SIM.simulate(B["P"], B["ser"], g, B["cfg"], B["L"], trace=trace)
    st = pl.read_parquet(OUT / "streams" / f"grid1_{CELL}.parquet")
    a = pl.DataFrame({"day": r.days, "net_new": r.net, "n_new": r.n_held}).join(st.select("day", "net", "n_held"), on="day", how="inner")
    repro = {"days_compared": a.height, "max_abs_diff_net": float((a["net_new"] - a["net"]).abs().max()),
             "n_held_mismatch_days": int((a["n_new"] != a["n_held"]).sum()), "stored_days": st.height, "new_days": len(r.days),
             "entries": r.info["entries"], "liquidations": r.info["liquidations"], "rebalances": r.info["rebalances"]}
    print("reproduction:", repro, flush=True)
    P = B["P"]
    Q = holdings(P, trace)
    pn = per_name(P, trace, Q)
    m_is = (r.days >= (IS_START - EPOCH).days) & (r.days < (date(2026, 7, 1) - EPOCH).days)
    m_ho = (r.days >= (date(2026, 7, 1) - EPOCH).days) & (r.days <= ST.LAST_D)
    tot_is = float(r.net[m_is].sum())
    names_is = {s: v["llm_in_sample"]["net"] for s, v in pn.items()}
    pos = [s for s, v in names_is.items() if pn[s]["llm_in_sample"]["entries"] > 0]
    from scipy.stats import binomtest

    k = sum(1 for s in pos if names_is[s] > 0)
    out = {"as_of": ST.AS_OF.isoformat(), "cell": CELL, "reproduction": repro,
           "segments": {"llm_in_sample": [str(IS_START), "2026-06-30"], "clean_holdout": ["2026-07-01", str(EPOCH + timedelta(days=ST.LAST_D))]},
           "stream_is": dd_anatomy(r.net[m_is], r.days[m_is]),
           "time_in_market": {"is": float((r.n_held[m_is] > 0).mean()), "ho": float((r.n_held[m_ho] > 0).mean()),
                              "mean_slots_is": float(r.n_held[m_is].mean()), "max_slots": int(r.n_held.max())},
           "decomp_is": ST.decomposition(r, m_is), "episodes": episodes(r.info), "per_name": pn,
           "per_name_summary_is": {"names_traded": len(pos), "names_positive": k, "binom_p_one": float(binomtest(k, len(pos), 0.5, alternative="greater").pvalue) if pos else None,
                                   "sum_names_net": float(sum(names_is.values())), "stream_total_is": tot_is,
                                   "residual": float(sum(names_is.values()) - float(r.net[(r.days < (date(2026, 7, 1) - EPOCH).days)].sum()))},
           "gate": gate_stats(B, g), "squeeze_2025_03_02": squeeze_day(P, trace, Q), "squeeze_2024_11_10": squeeze_day(P, trace, Q, date(2024, 11, 10)),
           "book": book_role()}
    (XOUT / "audit.json").write_text(json.dumps(out, indent=1, default=ST._js), encoding="utf-8")
    return out


if __name__ == "__main__":
    o = run()
    print(json.dumps({k: o[k] for k in ("reproduction", "time_in_market", "per_name_summary_is")}, indent=1, default=str))
