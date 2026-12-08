"""CARRY-F study: H-CARRY-1..3 (registered 2026-12-08 in research/hypotheses.yaml, CARRY block, before any book).

    python scripts/ops/governor.py run --mb 1200 --slots heavy --threads 2 --name carry -- \
        .venv/Scripts/python.exe -m ai_trader.research.carry.study insample      # llm_in_sample only, nothing recorded
    ... -m ai_trader.research.carry.study final [--record]                         # reads the clean_holdout ONCE

Outputs under data/research/carry/: results_insample.json, results.json, cards/<H>.json (econ gate), streams/*.parquet,
and data/models/carry/carry_f_v1.json (the frozen selected configuration for the forward runner).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.carry import models as M
from ai_trader.research.carry import sim as SIM
from ai_trader.research.carry.data import DAY_MS, OUT, ROOT, Panel, lake_panel

AS_OF = datetime(2026, 12, 8, tzinfo=UTC)
CUTOFF = date(2026, 7, 1)
EPOCH = date(1970, 1, 1)
CUT_D = (CUTOFF - EPOCH).days
LAST_D = (AS_OF.date() - EPOCH).days - 1   # 2026-12-07
SEED = 20261208
NW_LAG = 5
N_BOOT, BLOCK = 5000, 20.0
CORR_MAX = 0.2
MODEL_DIR = ROOT / "data" / "models" / "carry"
SEGS = ("llm_in_sample", "clean_holdout")

GRID1 = {"T24_med": ("tercile", 24, "median"), "T24_zero": ("tercile", 24, "zero"), "T72_med": ("tercile", 72, "median"),
         "T72_zero": ("tercile", 72, "zero"), "P_AR1_zero": ("pred", "AR1", "zero"), "P_AR1_half": ("pred", "AR1", "half"),
         "P_HAR_zero": ("pred", "HAR", "zero"), "P_HAR_half": ("pred", "HAR", "half")}
GRID2 = {"HAR": "HAR", "HAR+basis": "HARX_b", "HAR+basis+dOI": "HARX"}
PRIMARY2 = "HAR+basis+dOI"
MECH1 = ("Leveraged long speculators pay shorts to hold perp exposure when demand is one-sided (perp above spot); a "
         "delta-neutral holder of spot + short perp is paid that premium for providing the leverage. It is large only in "
         "manias, so a gate that is ON only then avoids paying round-trip spot + perp costs through the flat regime.")
MECH2 = ("The next settlement is mechanically the TWAP of the premium (perp vs index) over the coming interval, which starts "
         "from the current basis; crowding (OI build-ups) mean-reverts. Persistence ignores both.")


# ====================================================================== stats


def seg_mask(days: np.ndarray, seg: str) -> np.ndarray:
    return (days < CUT_D) if seg == "llm_in_sample" else ((days >= CUT_D) & (days <= LAST_D))


def sharpe(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def nw_t(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    u = x - x.mean()
    v = u @ u / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_one(t: float) -> float:
    from scipy.stats import norm

    return float(norm.sf(t)) if np.isfinite(t) else float("nan")


def max_dd(x: np.ndarray) -> float:
    c = np.cumsum(np.nan_to_num(x))
    return float((c - np.maximum.accumulate(np.r_[0.0, c])[1:]).min()) if len(c) else float("nan")


def stream_stats(x: np.ndarray, days: np.ndarray) -> dict:
    yrs = np.array([(EPOCH + timedelta(days=int(d))).year for d in days])
    t = nw_t(x)
    return {"days": int(len(x)), "mean_day": float(np.mean(x)) if len(x) else float("nan"), "sharpe": sharpe(x),
            "ann_ret": float(np.mean(x) * 365) if len(x) else float("nan"),
            "ann_vol": float(np.std(x, ddof=1) * math.sqrt(365)) if len(x) > 1 else float("nan"), "nw_t": t, "t": t,
            "p_one": p_one(t), "max_dd": max_dd(x), "worst_day": float(np.min(x)) if len(x) else float("nan"),
            "by_year": {str(y): {"ann_ret": float(x[yrs == y].mean() * 365), "sharpe": sharpe(x[yrs == y]), "days": int((yrs == y).sum())}
                        for y in sorted(set(yrs.tolist()))}}


def decomposition(r: SIM.Result, m: np.ndarray) -> dict:
    n = max(int(m.sum()), 1)
    f = 365.0 / n
    d = {"funding": float(r.funding[m].sum() * f), "basis_price": float(r.price[m].sum() * f), "entry_exit_costs": float(-r.costs[m].sum() * f),
         "rebalance_costs": float(-r.rebal[m].sum() * f), "liquidation_losses": float(-r.liq[m].sum() * f), "net": float(r.net[m].sum() * f)}
    d["check_residual"] = d["net"] - (d["funding"] + d["basis_price"] + d["entry_exit_costs"] + d["rebalance_costs"] + d["liquidation_losses"])
    d["unit"] = "annualised return on capital (sum over the segment's days x 365 / days)"
    return d


def boot_idx(n: int, rng: np.random.Generator, nb: int, block: float = BLOCK) -> np.ndarray:
    p = 1.0 / max(block, 1.0)
    start = rng.integers(0, n, size=(nb, n))
    new = rng.random((nb, n)) < p
    new[:, 0] = True
    pos = np.arange(n)[None, :]
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(start, last, axis=1) + (pos - last)) % n


def corr_boot(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, block: float = BLOCK, nb: int = N_BOOT) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10 or a.std() == 0 or b.std() == 0:
        return {"n": int(len(a)), "corr": float("nan"), "ub95": float("nan"), "p_ge_max": float("nan")}
    c0 = float(np.corrcoef(a, b)[0, 1])
    cs = []
    for k in range(0, nb, 500):
        ix = boot_idx(len(a), rng, min(500, nb - k), block)
        A, B = a[ix], b[ix]
        A = A - A.mean(axis=1, keepdims=True)
        B = B - B.mean(axis=1, keepdims=True)
        den = np.sqrt((A * A).sum(axis=1) * (B * B).sum(axis=1))
        cs.append(np.where(den > 0, (A * B).sum(axis=1) / np.where(den > 0, den, 1), np.nan))
    cs = np.concatenate(cs)
    cs = cs[np.isfinite(cs)]
    return {"n": int(len(a)), "corr": c0, "ub95": float(np.percentile(cs, 95)), "p_ge_max": float((1 + (cs >= CORR_MAX).sum()) / (1 + len(cs)))}


# ====================================================================== build


def build() -> dict:
    P = lake_panel(AS_OF)
    ser = M.series(P)
    L = SIM.liquidity(P)
    cfg = SIM.Config()
    crt = SIM.round_trip(P, L, ser, cfg)
    return {"P": P, "ser": ser, "L": L, "crt": crt, "cfg": cfg, "fits": {}}


def gate_for(B: dict, cell: tuple, forecasts: dict | None = None) -> M.Gate:
    kind, a, b = cell
    if kind == "tercile":
        return M.tercile_gate(B["ser"], a, b)
    if forecasts is None:
        fc, fits = M.fit_forecasts(B["ser"], a)
        B["fits"][a] = fits
    else:
        fc = forecasts
    return M.predicted_gate(B["ser"], fc, B["crt"], b)


def run_grid1(B: dict) -> dict:
    out = {}
    for k, cell in GRID1.items():
        g = gate_for(B, cell)
        r = SIM.simulate(B["P"], B["ser"], g, B["cfg"], B["L"])
        out[k] = r
        print(f"  grid1 {k}: entries {r.info['entries']} rebal {r.info['rebalances']} liq {r.info['liquidations']}", flush=True)
    return out


def common_start(res: dict[str, SIM.Result]) -> int:
    """The stream starts on the first day any grid cell holds a position (same window for every cell)."""
    firsts = [int(r.days[np.argmax(r.n_held > 0)]) for r in res.values() if (r.n_held > 0).any()]
    return min(firsts)


def window(r: SIM.Result, d0: int, seg: str) -> np.ndarray:
    return (r.days >= d0) & seg_mask(r.days, seg)


def tbill(seg: str) -> float | None:
    """Mean 3-month T-bill (FRED TB3MS, percent -> fraction) over the segment's months, point in time (descriptive)."""
    try:
        from ai_trader.storage.lake import Lake

        f = Lake().read_asof("alt_series", AS_OF, filters={"source": "fred", "series_id": "TB3MS"}).select("event_ts", "value")
        f = f.with_columns(pl.col("event_ts").dt.date().alias("d"))
        lo, hi = (date(2021, 9, 1), CUTOFF) if seg == "llm_in_sample" else (CUTOFF, AS_OF.date())
        v = f.filter((pl.col("d") >= lo.replace(day=1)) & (pl.col("d") < hi))["value"].to_numpy()
        return float(np.mean(v) / 100) if len(v) else None
    except Exception:  # noqa: BLE001
        return None


def card_strategy(hid: str, x: np.ndarray, days: np.ndarray, W: np.ndarray, R: np.ndarray, V: np.ndarray | None, var_sr: float, n_trials: int, mech: str) -> dict:
    from ai_trader.research import econ_gate as G

    spec = G.GateSpec(name=hid, horizon=1, step=1, mechanism=mech, expected_sign=+1, family="CARRY", hypothesis=hid, n_trials=n_trials,
                      seed=SEED, notes={"stream": "daily net return on capital, llm_in_sample", "positions": "spot notional per name at day start",
                                        "returns": "unit hedged pair (funding + dlog spot - dlog perp)"})
    ds = [EPOCH + timedelta(days=int(d)) for d in days]
    card = G.strategy_gate(x, spec, dates=ds, positions=W, returns=R, variants=V, var_sr=var_sr)
    G.write_card(card, OUT / "cards" / f"{hid}.json")
    print(G.summary_line(card), flush=True)
    return card


# ====================================================================== H-CARRY-2 pieces


def forecast_panel(B: dict, fc: dict[str, np.ndarray]) -> pl.DataFrame:
    rows = []
    for s, S in B["ser"].items():
        f = fc[s]
        n = len(S.ts)
        if n < 2:
            continue
        rows.append(pl.DataFrame({"sym": [s] * (n - 1), "t": S.ts[:-1], "a": S.a[:-1], "y": S.a[1:], "f": f[:-1]}))
    d = pl.concat(rows).filter(pl.col("f").is_finite() & pl.col("y").is_finite() & pl.col("a").is_finite())
    return d.with_columns(((pl.col("y") - pl.col("f")) ** 2 - (pl.col("y") - pl.col("a")) ** 2).alias("d"),
                          (pl.col("t") // DAY_MS).alias("day"))


def dm_stats(d: pl.DataFrame) -> dict:
    g = d.group_by("t").agg(pl.col("d").mean()).sort("t")
    x = g["d"].to_numpy()
    t = nw_t(x)
    mse_p = float(((d["y"] - d["a"]) ** 2).mean()) if d.height else float("nan")
    mse_m = float(((d["y"] - d["f"]) ** 2).mean()) if d.height else float("nan")
    return {"n_times": int(len(x)), "n_obs": int(d.height), "mean_d": float(x.mean()) if len(x) else float("nan"), "t": t,
            "p_one_lt0": p_one(-t) if np.isfinite(t) else float("nan"), "mse_model": mse_m, "mse_persist": mse_p,
            "mse_ratio": mse_m / mse_p if mse_p > 0 else float("nan")}


def card_predictive(hid: str, d: pl.DataFrame, n_trials: int) -> dict:
    from ai_trader.research import econ_gate as G

    d = d.sort("t", "sym")
    y = (d["y"] - d["a"]).to_numpy()
    X = (d["f"] - d["a"]).to_numpy()
    t_ids = np.unique(d["t"].to_numpy(), return_inverse=True)[1].astype(np.int64)
    g_ids = np.unique(d["sym"].to_numpy(), return_inverse=True)[1].astype(np.int64)
    ds = [EPOCH + timedelta(days=int(v)) for v in d["day"].to_numpy()]
    spec = G.GateSpec(name=hid, horizon=1, step=1, mechanism=MECH2, expected_sign=+1, target_kind="return", family="CARRY", hypothesis=hid,
                      n_trials=n_trials, seed=SEED, n_boot=499, n_placebo=199,
                      notes={"target": "a_{t+1} - a_t (annualised funding change)", "feature": "f_t - a_t (forecast change)", "panel": "settlement time x name"})
    card = G.predictive_gate(y, X, spec, feature_names=["f_minus_a"], dates=ds, time_ids=t_ids, group_ids=g_ids)
    G.write_card(card, OUT / "cards" / f"{hid}.json")
    print(G.summary_line(card), flush=True)
    return card


# ====================================================================== in-sample selection (holdout untouched)


def insample(B: dict | None = None) -> dict:
    from ai_trader.research import econ_gate as G

    B = B or build()
    P: Panel = B["P"]
    res = run_grid1(B)
    d0 = common_start(res)
    B["d0"] = d0
    s_is = {k: stream_stats(r.net[window(r, d0, "llm_in_sample")], r.days[window(r, d0, "llm_in_sample")]) for k, r in res.items()}
    sel = max(s_is, key=lambda k: s_is[k]["sharpe"] if np.isfinite(s_is[k]["sharpe"]) else -9)
    r = res[sel]
    m = window(r, d0, "llm_in_sample")
    V = np.column_stack([res[k].net[window(res[k], d0, "llm_in_sample")] for k in res])
    srs = [v.mean() / v.std(ddof=1) for v in V.T if v.std(ddof=1) > 0]
    var_sr = float(np.var(srs, ddof=1))
    dsr = G.deflated_sharpe(r.net[m], len(GRID1), var_sr)
    R = SIM.unit_returns(P, B["ser"], r.days)
    card1 = card_strategy("H-CARRY-1", r.net[m], r.days[m], r.W[m], R[m], V, var_sr, len(GRID1), MECH1)
    out = {"as_of": AS_OF.isoformat(), "stream_start": str(EPOCH + timedelta(days=d0)),
           "H-CARRY-1": {"grid_is": {k: {kk: v[kk] for kk in ("sharpe", "ann_ret", "nw_t", "max_dd")} for k, v in s_is.items()},
                         "selected": sel, "stats": s_is[sel], "dsr": dsr, "var_sr_day": var_sr, "gate": card1["verdict"], "gate_checks": card1["checks"],
                         "decomp": decomposition(r, m), "time_in_market": float((r.n_held[m] > 0).mean()), "mean_names": float(r.n_held[m].mean()),
                         "info": {k: r.info[k] for k in ("entries", "exits", "rebalances", "liquidations")},
                         "perfect_hedge_same_positions": stream_stats(r.funding[m], r.days[m])}}
    # H-CARRY-2 (in-sample): forecasts, DM vs persistence, book difference
    fcs = {}
    s2 = {}
    for k, mdl in GRID2.items():
        fc, fits = M.fit_forecasts(B["ser"], mdl)
        fcs[k] = fc
        B["fits"][mdl] = fits
        d = forecast_panel(B, fc)
        s2[k] = dm_stats(d.filter(pl.col("day") < CUT_D))
        print(f"  grid2 {k}: {s2[k]}", flush=True)
    sel2 = min(s2, key=lambda k: s2[k]["mean_d"])
    persist = {s: S.a.copy() for s, S in B["ser"].items()}
    rb_m = SIM.simulate(P, B["ser"], M.predicted_gate(B["ser"], fcs[sel2], B["crt"], "zero"), B["cfg"], B["L"])
    rb_p = SIM.simulate(P, B["ser"], M.predicted_gate(B["ser"], persist, B["crt"], "zero"), B["cfg"], B["L"])
    mm = window(rb_m, d0, "llm_in_sample")
    diff = rb_m.net[mm] - rb_p.net[mm]
    tb = nw_t(diff)
    card2 = card_predictive("H-CARRY-2", forecast_panel(B, fcs[sel2]).filter(pl.col("day") < CUT_D), len(GRID2))
    out["H-CARRY-2"] = {"grid_is": s2, "selected": sel2, "primary": PRIMARY2, "dm": s2[sel2],
                        "book_diff": {"mean_day": float(diff.mean()), "ann": float(diff.mean() * 365), "t": tb, "p_one": p_one(tb),
                                      "model_book": stream_stats(rb_m.net[mm], rb_m.days[mm]), "persist_book": stream_stats(rb_p.net[mm], rb_p.days[mm])},
                        "p": max(s2[sel2]["p_one_lt0"], p_one(tb)), "gate": card2["verdict"], "gate_checks": card2["checks"],
                        "coef_last": B["fits"][GRID2[sel2]][-1] if B["fits"].get(GRID2[sel2]) else None}
    B.update(res=res, sel=sel, fcs=fcs, sel2=sel2, rb_m=rb_m, rb_p=rb_p, card1=card1, card2=card2, dsr=dsr, var_sr=var_sr)
    return out


# ====================================================================== sensitivities, H-C1 replica, capacity


def sensitivities(B: dict) -> dict:
    cell = GRID1[B["sel"]]
    out = {}
    g = gate_for(B, cell, forecasts=None if cell[0] == "tercile" else None)
    for nm, cfg in {"perp_maker": SIM.Config(perp_maker=True), "L1": SIM.Config(lev=1.0), "L3": SIM.Config(lev=3.0),
                    "no_rebalance": SIM.Config(rebalance=False), "ref_capital_100k": SIM.Config(ref_capital=100_000.0)}.items():
        r = SIM.simulate(B["P"], B["ser"], g, cfg, B["L"])
        out[nm] = {sg: {**{k: v for k, v in stream_stats(r.net[window(r, B["d0"], sg)], r.days[window(r, B["d0"], sg)]).items() if k in ("sharpe", "ann_ret")},
                        "liquidations": r.info["liquidations"], "rebalances": r.info["rebalances"]} for sg in SEGS}
    return out


def c1_replica(B: dict) -> dict:
    """H-C1's rule (Monday, trailing-7d mean > 0) through the real-cost simulator, 23 fixed slots, vs the perfect hedge on the
    same positions (funding only) and the H-C1 cost convention (funding - 10 bp per leg per change)."""
    g = M.weekly_c1_gate(B["ser"])
    r = SIM.simulate(B["P"], B["ser"], g, SIM.Config(slots=23), B["L"])
    out = {"entries": r.info["entries"], "rebalances": r.info["rebalances"], "liquidations": r.info["liquidations"]}
    for sg in SEGS:
        m = window(r, B["d0"], sg)
        out[sg] = {"real_net": stream_stats(r.net[m], r.days[m]), "perfect_hedge_funding_only": stream_stats(r.funding[m], r.days[m]),
                   "decomp": decomposition(r, m)}
        out[sg]["real_net"].pop("by_year")
        out[sg]["perfect_hedge_funding_only"].pop("by_year")
    return out


def feasibility(B: dict, sel_res: SIM.Result) -> dict:
    """Minimum sizes: Bybit minimums (spot 5 USD order value; perp min qty) and the share of fixed costs; per-trade costs in bp
    vs the funding earned per episode at the selected cell; capacity at 1 % of the trailing 30-day median daily spot turnover."""
    eps = sel_res.info["episodes"]
    is_eps = [e for e in eps if e["t_in"] // DAY_MS < CUT_D]
    f = np.array([e["funding"] for e in is_eps])
    c = np.array([e["costs"] for e in is_eps])
    dur = np.array([(e["t_out"] - e["t_in"]) / DAY_MS for e in is_eps])
    L = B["L"]
    d = min(L.spot_med.shape[0] - 1, int(AS_OF.timestamp() * 1000 // DAY_MS - L.d0) - 1)
    turn = {s: {"spot_med30_usd": float(L.spot_med[d, j]), "perp_med30_usd": float(L.perp_med[d, j]),
                "cap_1pct_spot_usd": float(0.01 * L.spot_med[d, j])} for j, s in enumerate(B["P"].syms)}
    return {"episodes_is": len(is_eps), "median_days_held": float(np.median(dur)) if len(dur) else None,
            "median_funding_per_episode_frac_of_slot": float(np.median(f) * B["cfg"].slots) if len(f) else None,
            "median_costs_per_episode_frac_of_slot": float(np.median(c) * B["cfg"].slots) if len(c) else None,
            "share_episodes_funding_gt_costs": float((f > c).mean()) if len(f) else None, "turnover_now": turn}


# ====================================================================== final (reads the holdout once)


def final(record: bool = False) -> dict:
    B = build()
    out = insample(B)
    rng = np.random.default_rng(SEED)
    d0 = B["d0"]
    r = B["res"][B["sel"]]
    h1 = out["H-CARRY-1"]
    mh = window(r, d0, "clean_holdout")
    mi = window(r, d0, "llm_in_sample")
    h1["holdout"] = {"stats": stream_stats(r.net[mh], r.days[mh]), "decomp": decomposition(r, mh), "time_in_market": float((r.n_held[mh] > 0).mean()),
                     "mean_names": float(r.n_held[mh].mean()), "perfect_hedge_same_positions": stream_stats(r.funding[mh], r.days[mh]),
                     "grid_ho_sharpe_context": {k: sharpe(v.net[window(v, d0, "clean_holdout")]) for k, v in B["res"].items()}}
    h1["tbill"] = {sg: tbill(sg) for sg in SEGS}
    # H-CARRY-2 holdout
    h2 = out["H-CARRY-2"]
    d = forecast_panel(B, B["fcs"][B["sel2"]])
    h2["holdout_dm"] = dm_stats(d.filter((pl.col("day") >= CUT_D) & (pl.col("day") <= LAST_D)))
    mm = window(B["rb_m"], d0, "clean_holdout")
    diff = B["rb_m"].net[mm] - B["rb_p"].net[mm]
    tb = nw_t(diff)
    h2["holdout_book_diff"] = {"mean_day": float(diff.mean()) if len(diff) else float("nan"), "ann": float(diff.mean() * 365) if len(diff) else float("nan"),
                               "t": tb, "p_one": p_one(tb)}
    h2["holdout_p"] = max(h2["holdout_dm"]["p_one_lt0"], p_one(tb)) if np.isfinite(tb) else h2["holdout_dm"]["p_one_lt0"]
    # H-CARRY-3: correlation with spec A
    from ai_trader.research import port_study as PS
    from ai_trader.research import xsd_study as X

    spec = X.spec_streams()
    df = pl.DataFrame({"date": [EPOCH + timedelta(days=int(v)) for v in r.days], "carry": r.net, "on": r.n_held > 0})
    z = PS.vol_std(df.select("date", "carry"), ["carry"]).rename({"carry": "carry_z"})
    j = z.join(df, on="date").join(spec, on="date", how="inner")
    h3 = {}
    for sg in SEGS:
        s = j.filter((pl.col("date") >= EPOCH + timedelta(days=d0)) & ((pl.col("date") < CUTOFF) if sg == "llm_in_sample" else ((pl.col("date") >= CUTOFF) & (pl.col("date") <= AS_OF.date() - timedelta(days=1)))))
        s = s.filter(pl.col("carry_z").is_finite() & pl.col("specA_z").is_finite())
        a, b = s["carry_z"].to_numpy(), s["specA_z"].to_numpy()
        btc = s["btc_r"].to_numpy().astype(float)
        thr = np.nanquantile(btc, 0.10) if np.isfinite(btc).any() else np.nan
        sd = np.isfinite(btc) & (btc <= thr)
        on = s["on"].to_numpy()
        h3[sg] = {"all": corr_boot(a, b, rng), "stress": corr_boot(a[sd], b[sd], rng, block=3.0), "on_days": corr_boot(a[on], b[on], rng),
                  "stress_thr_btc_r": float(thr), "corr_btc": float(np.corrcoef(a[np.isfinite(btc)], btc[np.isfinite(btc)])[0, 1]) if np.isfinite(btc).sum() > 10 else float("nan"),
                  "corr_specB": float(np.corrcoef(a, s["specB_z"].to_numpy())[0, 1]) if len(a) > 10 else float("nan")}
    out["H-CARRY-3"] = h3
    out["sensitivities"] = sensitivities(B)
    out["c1_replica"] = c1_replica(B)
    out["feasibility"] = feasibility(B, r)
    # ---- Holm within CARRY per segment, verdicts
    from ai_trader.research.econ_gate import holm

    p_is = {"H-CARRY-1": h1["stats"]["p_one"], "H-CARRY-2": h2["p"], "H-CARRY-3": h3["llm_in_sample"]["all"]["p_ge_max"]}
    p_ho = {"H-CARRY-1": h1["holdout"]["stats"]["p_one"], "H-CARRY-2": h2["holdout_p"], "H-CARRY-3": h3["clean_holdout"]["all"]["p_ge_max"]}
    adj = {"llm_in_sample": holm(p_is), "clean_holdout": holm(p_ho)}
    v = verdicts(out, adj)
    out["holm"] = adj
    out["verdicts"] = v
    for k, vv in v.items():
        print(k, vv, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")
    save_streams(B)
    freeze(B, out)
    if record:
        record_all(out)
    return out


def _le(a, b) -> bool:
    """a <= b with both finite. An undefined statistic (e.g. the Sharpe of a book that never traded) is no evidence either
    way: it cannot make a 'contradicts' (fix 2026-12-08: NaN Sharpe was read as <= 0)."""
    try:
        return math.isfinite(float(a)) and math.isfinite(float(b)) and float(a) <= float(b)
    except (TypeError, ValueError):
        return False


def verdicts(out: dict, adj: dict) -> dict:
    h1, h2, h3 = out["H-CARRY-1"], out["H-CARRY-2"], out["H-CARRY-3"]
    v = {}
    gate_ok1 = h1["gate"] != "fail"
    s_is, s_ho = h1["stats"], h1["holdout"]["stats"]
    is_ok = s_is["mean_day"] > 0 and s_is["p_one"] < 0.05 and (h1["dsr"].get("dsr") or 0) >= 0.95
    v_is = "supports" if is_ok else "contradicts" if _le(s_is["sharpe"], 0) else "inconclusive"
    ho_ok = is_ok and s_ho["mean_day"] > 0 and adj["clean_holdout"]["H-CARRY-1"] < 0.05
    v_ho = "supports" if ho_ok else "contradicts" if _le(s_ho["sharpe"], 0) else "inconclusive"
    if not gate_ok1:
        v_is, v_ho = ("inconclusive" if x == "supports" else x for x in (v_is, v_ho))
    v["H-CARRY-1"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    gate_ok2 = h2["gate"] != "fail"
    is_ok = h2["dm"]["mean_d"] < 0 and h2["p"] < 0.05
    v_is = "supports" if is_ok else "contradicts" if _le(0, h2["dm"]["mean_d"]) else "inconclusive"
    ho_ok = is_ok and h2["holdout_dm"]["mean_d"] < 0 and (h2["holdout_book_diff"]["mean_day"] or 0) > 0 and adj["clean_holdout"]["H-CARRY-2"] < 0.05
    v_ho = "supports" if ho_ok else "contradicts" if _le(0, h2["holdout_dm"]["mean_d"]) else "inconclusive"
    if not gate_ok2:
        v_is, v_ho = ("inconclusive" if x == "supports" else x for x in (v_is, v_ho))
    v["H-CARRY-2"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    a_is, a_ho = h3["llm_in_sample"], h3["clean_holdout"]
    is_ok = a_is["all"]["corr"] < CORR_MAX and a_is["all"]["ub95"] < CORR_MAX and a_is["stress"]["corr"] < CORR_MAX
    v_is = "supports" if is_ok else "contradicts" if _le(CORR_MAX, a_is["all"]["corr"]) else "inconclusive"
    ho_ok = is_ok and a_ho["all"]["corr"] < CORR_MAX and a_ho["stress"]["corr"] < CORR_MAX and adj["clean_holdout"]["H-CARRY-3"] < 0.05
    v_ho = "supports" if ho_ok else "contradicts" if _le(CORR_MAX, a_ho["all"]["corr"]) else "inconclusive"
    if not gate_ok1:
        v_is, v_ho = ("inconclusive" if x == "supports" else x for x in (v_is, v_ho))
    v["H-CARRY-3"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    return v


def record_all(out: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = ("lake bybit linear 1h + funding + OI 4h as_of 2026-12-08; Bybit public spot 1h klines (data/research/carry/raw); universe L; "
            "src/ai_trader/research/carry/study.py; cards data/research/carry/cards")
    h1, h2, h3, v, adj = out["H-CARRY-1"], out["H-CARRY-2"], out["H-CARRY-3"], out["verdicts"], out["holm"]
    m1 = {"selected": h1["selected"], "grid_n": len(GRID1), **{k: h1["stats"][k] for k in ("sharpe", "ann_ret", "nw_t", "t", "p_one", "max_dd", "days")},
          "dsr": h1["dsr"].get("dsr"), "p_holm": adj["llm_in_sample"]["H-CARRY-1"], "gate": h1["gate"], "decomp": h1["decomp"],
          "perfect_hedge_sharpe": h1["perfect_hedge_same_positions"]["sharpe"], "time_in_market": h1["time_in_market"]}
    record("H-CARRY-1", "llm_in_sample", v["H-CARRY-1"]["llm_in_sample"], m1, note="selected on llm_in_sample; econ gate card data/research/carry/cards/H-CARRY-1.json", data=data)
    s = h1["holdout"]["stats"]
    m1h = {"selected": h1["selected"], **{k: s[k] for k in ("sharpe", "ann_ret", "nw_t", "t", "p_one", "max_dd", "days")},
           "p_holm": adj["clean_holdout"]["H-CARRY-1"], "decomp": h1["holdout"]["decomp"], "perfect_hedge_sharpe": h1["holdout"]["perfect_hedge_same_positions"]["sharpe"],
           "time_in_market": h1["holdout"]["time_in_market"], "read": True}
    record("H-CARRY-1", "clean_holdout", v["H-CARRY-1"]["clean_holdout"], m1h, note="holdout read once for the selected cell", data=data)
    m2 = {"selected": h2["selected"], "grid_n": len(GRID2), "mean_d": h2["dm"]["mean_d"], "t": h2["dm"]["t"], "p_one": h2["p"], "mse_ratio": h2["dm"]["mse_ratio"],
          "book_diff_ann": h2["book_diff"]["ann"], "book_diff_t": h2["book_diff"]["t"], "p_holm": adj["llm_in_sample"]["H-CARRY-2"], "gate": h2["gate"]}
    record("H-CARRY-2", "llm_in_sample", v["H-CARRY-2"]["llm_in_sample"], m2, note="DM on per-settlement-time mean loss differential; card data/research/carry/cards/H-CARRY-2.json", data=data)
    m2h = {"selected": h2["selected"], "mean_d": h2["holdout_dm"]["mean_d"], "t": h2["holdout_dm"]["t"], "p_one": h2["holdout_p"], "mse_ratio": h2["holdout_dm"]["mse_ratio"],
           "book_diff_ann": h2["holdout_book_diff"]["ann"], "book_diff_t": h2["holdout_book_diff"]["t"], "p_holm": adj["clean_holdout"]["H-CARRY-2"], "read": True}
    record("H-CARRY-2", "clean_holdout", v["H-CARRY-2"]["clean_holdout"], m2h, note="holdout read once", data=data)
    for sg in SEGS:
        a = h3[sg]
        m3 = {"corr": a["all"]["corr"], "ub95": a["all"]["ub95"], "corr_stress": a["stress"]["corr"], "stress_days": a["stress"]["n"], "days": a["all"]["n"],
              "p_one": a["all"]["p_ge_max"], "p_holm": adj[sg]["H-CARRY-3"], "corr_on_days": a["on_days"]["corr"], "read": True if sg == "clean_holdout" else None}
        m3 = {k: x for k, x in m3.items() if x is not None}
        record("H-CARRY-3", sg, v["H-CARRY-3"][sg], m3, note="corr of H-CARRY-1's selected stream with spec A (PORT vol-standardised); card = H-CARRY-1's", data=data)


def save_streams(B: dict) -> None:
    (OUT / "streams").mkdir(parents=True, exist_ok=True)
    for k, r in B["res"].items():
        pl.DataFrame({"day": r.days, "net": r.net, "funding": r.funding, "price": r.price, "costs": r.costs, "rebal": r.rebal, "liq": r.liq,
                      "n_held": r.n_held}).write_parquet(OUT / "streams" / f"grid1_{k}.parquet")


def freeze(B: dict, out: dict) -> Path:
    """The forward runner's frozen configuration: the selected H-CARRY-1 cell and H-CARRY-2 model, coefficients fitted on
    targets settled before 2026-07-01 only (the llm_in_sample fit)."""
    cut_ms = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
    coefs = {}
    for mdl in {GRID1[B["sel"]][1] if GRID1[B["sel"]][0] == "pred" else None, GRID2[B["sel2"]]} - {None}:
        fits = [f for f in M.fit_forecasts(B["ser"], mdl)[1] if f["refit"] <= cut_ms]
        coefs[mdl] = {"names": list(M.FEATS[mdl]), "coef": fits[-1]["coef"], "refit": fits[-1]["refit"], "n": fits[-1]["n"]}
    cfg = B["cfg"]
    js = {"version": "carry_f_v1", "created": datetime.now(UTC).isoformat(), "as_of": AS_OF.isoformat(),
          "h1_cell": B["sel"], "h1_def": list(GRID1[B["sel"]]), "h2_model": GRID2[B["sel2"]], "coefs": coefs,
          "config": {"slots": cfg.slots, "lev": cfg.lev, "perp_maker": cfg.perp_maker, "ref_capital": cfg.ref_capital},
          "costs": {"spot_fee": SIM.SPOT_FEE, "perp_taker": SIM.PERP_TAKER, "spot_tiers": SIM.SPOT_TIERS, "perp_tiers": SIM.PERP_TIERS,
                    "impact_aV": SIM.IMPACT_AV, "mmr": SIM.MMR}, "universe": B["P"].syms,
          "verdicts": out.get("verdicts")}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    p = MODEL_DIR / "carry_f_v1.json"
    p.write_text(json.dumps(js, indent=1, default=_js), encoding="utf-8")
    return p


def _js(o):  # noqa: ANN001
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="carry.study")
    ap.add_argument("cmd", choices=["insample", "final"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "insample":
        out = insample()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "results_insample.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("stream_start",)}, default=_js))
        print(json.dumps(out["H-CARRY-1"]["grid_is"], indent=1, default=_js))
    else:
        final(record=a.record)


if __name__ == "__main__":
    main()
