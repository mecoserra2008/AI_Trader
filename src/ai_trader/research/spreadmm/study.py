"""SPREADMM study: calibration grid (11-07..11-30), registered evaluation (12-01..), econ gate, records.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.study cache            # pair frames -> parquet
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.study calibrate        # the declared grid, CAL only
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.study evaluate         # registered configs, EVAL
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.study gate             # econ gate cards + records

Every result here is in the clean_holdout era (after 2026-07-01). CAL is used for selection, so it is in-sample for the
chosen configurations; EVAL (12-01..12-07 23:59) is read once, after the SPREADMM registration.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.spreadmm import data as D
from ai_trader.research.spreadmm.engine import Engine, EngineCfg
from ai_trader.research.spreadmm.strategies import (ASCfg, ASQuote, MakeOne, MakerMaker, SigCfg, TakerTaker, adf_guard,
                                                    kappa_from_data, signal)

OUT = D.OUT
CAL = ("2026-11-07", "2026-12-01")
EVAL = ("2026-12-01", "2026-12-08")
WARM_FROM = "2026-11-07"
N_UNIT = 25.0  # USD per leg per spread unit in the simulation (results are reported per unit and in bp)
GAP_SHOCK = 0.116  # TSLA 2026-12-07 11:45 UTC one-minute move
CANDLES_PER_DAY = 28800

# declared calibration grid (diary 2026-12-08 "SPREADMM grid declared"): every run is a trial in trials.jsonl
GRID_H = (1200, 4800, 28800)  # 1 h, 4 h, 24 h EWMA halflife
GRID_ZIN = (1.5, 2.0, 2.5)
GRID_SKEW = (0.25, 0.5, 1.0)


def cache(pairs: list[str] | None = None) -> None:
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    for p in pairs or list(D.PAIRS):
        t0 = time.time()
        df = D.load_pair(p, WARM_FROM, EVAL[1], as_of=EVAL[1])
        df.to_parquet(OUT / "frames" / f"{p}.parquet")
        (OUT / "frames" / f"{p}.attrs.json").write_text(json.dumps(df.attrs, default=str), encoding="utf-8")
        fu = D.funding([df.attrs["A"], df.attrs["B"]], WARM_FROM, EVAL[1])
        fu.to_parquet(OUT / "frames" / f"{p}.funding.parquet")
        print(p, len(df), f"{time.time() - t0:.0f}s", flush=True)


def frame(pair: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cached joint frame up to `end` (exclusive): nothing after `end` is ever handed to a strategy."""
    df = pd.read_parquet(OUT / "frames" / f"{pair}.parquet")
    df.attrs.update(json.loads((OUT / "frames" / f"{pair}.attrs.json").read_text(encoding="utf-8")))
    te = int(pd.Timestamp(end, tz="UTC").timestamp())
    at = df.attrs
    df = df[df.t < te].reset_index(drop=True)
    df.attrs.update(at)
    fu = pd.read_parquet(OUT / "frames" / f"{pair}.funding.parquet")
    return df, fu[fu.t < te]


def maker_leg(pair: str) -> int:
    """The less liquid leg by CAL turnover (fixed from calibration data only)."""
    f = OUT / "roles.json"
    roles = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if pair not in roles:
        df, _ = frame(pair, CAL[1])
        va = float((df.buy_notional_a + df.sell_notional_a).sum())
        vb = float((df.buy_notional_b + df.sell_notional_b).sum())
        roles[pair] = {"maker_leg": 0 if va < vb else 1, "turnover_a": va, "turnover_b": vb}
        f.write_text(json.dumps(roles, indent=1), encoding="utf-8")
    return roles[pair]["maker_leg"]


def build(variant: str, sig: dict, c: SigCfg, L: int, opts: dict, df: pd.DataFrame):
    if variant == "a":
        return TakerTaker(sig, c, L, N_UNIT)
    if variant == "b":
        return MakeOne(sig, c, L, N_UNIT, hedge_batch=opts.get("hedge_batch", 0), exit_timeout=opts.get("exit_timeout", 200))
    if variant == "b_fee":  # make the zero-fee leg instead of the less liquid one (fee asymmetry, XAU/XAUT)
        return MakeOne(sig, c, 1 - L, N_UNIT, hedge_batch=opts.get("hedge_batch", 0), exit_timeout=opts.get("exit_timeout", 200))
    if variant == "c":
        return MakerMaker(sig, c, L, N_UNIT, leg_timeout=opts.get("leg_timeout", 20), exit_timeout=opts.get("exit_timeout", 200))
    if variant == "d":
        guard = None
        if opts.get("guard", True):
            guard, _ = adf_guard(df, sig["s"], p_max=opts.get("p_max", 0.2))
        asc = ASCfg(c_skew=opts.get("c_skew", 0.5), kappa=opts.get("kappa", 0.0), q_max=opts.get("q_max", 2),
                    guard=opts.get("guard", True), p_max=opts.get("p_max", 0.2))
        return ASQuote(sig, c, L, N_UNIT, asc=asc, guard_arr=guard, hedge_batch=opts.get("hedge_batch", 0))
    raise ValueError(variant)


def metrics(e: Engine, strat, sig: dict, window: tuple[str, str]) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Metrics over the window only (the run starts at WARM_FROM so the signal is warm; the window's P&L is the change
    of equity inside it, positions entering the window are marked at its first candle)."""
    t0, t1 = (int(pd.Timestamp(x, tz="UTC").timestamp()) for x in window)
    m = (e.t >= t0) & (e.t < t1)
    idx = np.where(m)[0]
    if len(idx) < 100:
        return {"n_candles": int(len(idx))}, pd.Series(dtype=float), pd.DataFrame()
    i0, i1 = idx[0], idx[-1]
    eq = e.eq
    base = eq[i0 - 1] if i0 > 0 else 0.0
    pnl = eq[i1] - base
    f = e.fills_frame()
    fw = f[(f.i >= i0) & (f.i <= i1)] if len(f) else f
    days = len(idx) * D.CANDLE_S / 86400
    # decomposition inside the window (fees, funding, edge from fills in the window; inventory = residual)
    fees = float(fw.fee.sum()) if len(fw) else 0.0
    edge = float((fw.side * (fw.ref_mid - fw.px) * fw.qty).sum()) if len(fw) else 0.0
    edge_maker = float((fw[fw.kind == "maker"].eval("side * (ref_mid - px) * qty")).sum()) if len(fw) else 0.0
    # funding inside the window: recompute from the position path
    fund = 0.0
    for j in (0, 1):
        ts, rs = e.fund[j]
        pos = e.posA if j == 0 else e.posB
        for tt, rr in zip(ts, rs, strict=False):
            if t0 <= tt < t1:
                k = int(np.searchsorted(e.t, tt, side="right")) - 1
                if 0 <= k < e.n:
                    kk = max(k - 1, 0)
                    fund += pos[kk] * e.mid[j][k] * rr
    inv = pnl - edge + fees + fund  # pnl is net of fees and funding: inventory = the mark-to-market residual
    traded = float(fw.notional.sum()) if len(fw) else 0.0
    mk = fw[fw.kind == "maker"] if len(fw) else fw
    tk = fw[fw.kind == "taker"] if len(fw) else fw

    def wmean(d: pd.DataFrame, c: str) -> float:
        return float(np.average(d[c], weights=d.notional)) if len(d) else float("nan")

    cost60 = float((fw.fee - fw.side * (fw.px * (1 + fw.side * fw["mo_60s"] / 1e4) - fw.px) * fw.qty).sum()) if len(fw) else 0.0
    # gap stress: loss from an adverse GAP_SHOCK move of either leg on the position held
    na, nb = e.posA[idx] * e.mid[0][idx], e.posB[idx] * e.mid[1][idx]
    gap_loss = GAP_SHOCK * np.maximum(np.abs(na), np.abs(nb))
    beta = sig["beta"][idx]
    units = (na / N_UNIT)
    unhedged = np.abs(beta * na + nb)  # hedged: n_B = -beta n_A
    eqw = eq[idx] - base
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, eqw]) - np.r_[0.0, eqw]))
    sd_day = float(np.sqrt(np.nanmedian(sig["var_c"][idx]) * CANDLES_PER_DAY))
    risk_unit = N_UNIT * sd_day
    lags = np.array(strat.hedge_lags, float) * D.CANDLE_S
    out = {
        "n_candles": int(len(idx)), "days_covered": days, "net_usd": pnl, "net_bp_per_day": pnl / N_UNIT * 1e4 / days,
        "net_risk_units_per_day": pnl / risk_unit / days if risk_unit > 0 else float("nan"), "spread_sd_1d": sd_day,
        "spread_capture_usd": edge, "maker_edge_usd": edge_maker, "inventory_usd": inv, "fees_usd": -fees, "funding_usd": -fund,
        "traded_notional": traded, "unit_round_trips": traded / (4 * N_UNIT),
        "cost_bp_per_rt": (fees - edge) / traded * 4e4 if traded > 0 else float("nan"),
        "cost60_bp_per_rt": cost60 / traded * 4e4 if traded > 0 else float("nan"),
        "n_maker_fills": int(len(mk)), "n_taker_fills": int(len(tk)),
        "maker_share": float(mk.notional.sum() / traded) if traded > 0 else float("nan"),
        "fill_rate": float(mk.notional.sum() / e.placed_notional) if e.placed_notional > 0 else float("nan"),
        "fills_through_share": float((mk.how == "through").mean()) if len(mk) else float("nan"),
        "n_places": e.n_places, "n_cancels": e.n_cancels, "n_rejects": e.n_rejects,
        "maker_edge_bp": wmean(mk, "edge_bp"), "taker_edge_bp": wmean(tk, "edge_bp"),
        "as_0_3s_bp": wmean(mk, "as_0-3s"), "as_9s_bp": wmean(mk, "as_9s"), "as_60s_bp": wmean(mk, "as_60s"),
        "mo_0_3s_bp": wmean(mk, "mo_0-3s"), "mo_9s_bp": wmean(mk, "mo_9s"), "mo_60s_bp": wmean(mk, "mo_60s"),
        "taker_mo_60s_bp": wmean(tk, "mo_60s"),
        "max_units": float(np.max(np.abs(units))) if len(units) else 0.0, "max_leg_usd": float(np.max(np.maximum(np.abs(na), np.abs(nb)))),
        "max_unhedged_usd": float(np.max(unhedged)), "mean_unhedged_usd": float(np.mean(unhedged)),
        "hedge_lag_med_s": float(np.median(lags)) if len(lags) else float("nan"),
        "hedge_lag_p90_s": float(np.percentile(lags, 90)) if len(lags) else float("nan"),
            "share_time_unhedged": float(np.mean(unhedged > max(0.5 * min(e.min_notional), max(e.step[j] * float(np.nanmedian(e.mid[j])) for j in (0, 1))) * 1.01)),
        "max_dd_usd": dd, "gap_loss_max_usd": float(gap_loss.max()), "gap_loss_max_per_unit_bp": float(gap_loss.max() / N_UNIT * 1e4) if gap_loss.max() > 0 else 0.0,
        "share_time_in_position": float(np.mean(np.abs(na) > 0.5 * e.min_notional[0])),
    }
    # hourly P&L stream (econ gate) on covered hours
    hrs = pd.Series(eqw, index=pd.to_datetime(e.t[idx], unit="s", utc=True))
    hourly = hrs.resample("1h").last().dropna()
    hourly = hourly.diff().fillna(hourly.iloc[0] if len(hourly) else 0.0)
    path = pd.DataFrame({"t": e.t[idx][::20], "units": units[::20], "unhedged": unhedged[::20], "eq": eqw[::20]})
    return out, hourly, path


def run_one(pair: str, variant: str, c: SigCfg, opts: dict, window: tuple[str, str], ecfg: EngineCfg | None = None,
            keep: bool = False) -> dict:
    df, fu = frame(pair, window[1])
    L = maker_leg(pair)
    sig = signal(df, c)
    if variant == "d" and opts.get("kappa") is None:
        opts = {**opts, "kappa": kappa_cal(pair, c, L)}
    strat = build(variant, sig, c, L, opts, df)
    t0 = time.time()
    e = Engine(df, fu, ecfg or EngineCfg()).run(strat)
    m, hourly, path = metrics(e, strat, sig, window)
    rec = {"pair": pair, "variant": variant, "sig": asdict(c), "opts": opts, "window": list(window),
           "engine": asdict(ecfg or EngineCfg()), "maker_leg": L, "secs": round(time.time() - t0, 1), **m}
    if keep:
        rec["_hourly"] = hourly
        rec["_path"] = path
        rec["_fills"] = e.fills_frame()
    return rec


def kappa_cal(pair: str, c: SigCfg, L: int) -> float:
    """kappa (per sd of distance) from CAL data only, cached per (pair, H)."""
    f = OUT / "kappa.json"
    kc = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    key = f"{pair}|{c.H}|{c.beta_every}"
    if key not in kc:
        df, _ = frame(pair, CAL[1])
        sig = signal(df, c)
        kc[key] = kappa_from_data(df, sig, L)
        f.write_text(json.dumps(kc, indent=1), encoding="utf-8")
    return float(kc[key]["kappa"])


def log_trial(rec: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}, default=float) + "\n")


def calibrate(pairs: list[str] | None = None) -> None:
    """The declared grid on CAL: (a)/(b)/(c) x 9 signal configs; (d) x 3 H x 3 skews; then (e) on the chosen (b)/(d)."""
    tf = OUT / "trials_cal.jsonl"
    done = set()
    if tf.exists():
        for ln in tf.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            done.add((r["pair"], r["variant"], json.dumps(r["sig"], sort_keys=True), json.dumps(r["opts"], sort_keys=True)))
    for pair in pairs or list(D.PAIRS):
        jobs = []
        for H in GRID_H:
            for zi in GRID_ZIN:
                c = SigCfg(H=H, z_in=zi, z_out=0.0, z_stop=zi + 2.5)
                for v in ("a", "b", "c"):
                    jobs.append((v, c, {}))
                if pair == "XAU_XAUT":
                    jobs.append(("b_fee", c, {}))
            for sk in GRID_SKEW:
                c = SigCfg(H=H, z_in=2.0, z_out=0.0, z_stop=4.5)
                jobs.append(("d", c, {"c_skew": sk, "q_max": 2, "guard": True, "p_max": 0.2}))
        for v, c, o in jobs:
            key = (pair, v, json.dumps(asdict(c), sort_keys=True), json.dumps(o, sort_keys=True))
            if key in done:
                continue
            rec = run_one(pair, v, c, dict(o), CAL)
            rec["opts"] = o
            log_trial(rec, tf)
            print(f"{pair} {v} H={c.H} zin={c.z_in} {o} net/day {rec.get('net_bp_per_day', float('nan')):+.1f}bp "
                  f"rt {rec.get('unit_round_trips', 0):.1f} cost60 {rec.get('cost60_bp_per_rt', float('nan')):.1f} ({rec['secs']}s)", flush=True)


def calibrate_sens(pairs: list[str] | None = None) -> None:
    """Stage 2b on CAL: engine sensitivities (taker one candle late; queue at 0.25 x L1) for the chosen (a), (c) and
    (b_fee) configurations (calibrate_e covers (b) and (d))."""
    sel = select(load_trials(OUT / "trials_cal.jsonl"))
    for pair in pairs or list(D.PAIRS):
        for v in ("a", "c", "b_fee"):
            k = f"{pair}|{v}"
            if k not in sel:
                continue
            for ec, lab in ((EngineCfg(taker_delay=1), "taker_delay_1"), (EngineCfg(queue_factor=0.25), "queue_0.25")):
                if v == "a" and lab == "queue_0.25":
                    continue
                rec = run_one(pair, v, SigCfg(**sel[k]["sig"]), dict(sel[k]["opts"]), CAL, ec)
                rec["opts"], rec["stage"] = sel[k]["opts"], lab
                log_trial(rec, OUT / "trials_cal_e.jsonl")
                print(f"{pair} {v} {lab} net/day {rec.get('net_bp_per_day', float('nan')):+.1f}bp", flush=True)


def calibrate_e(pairs: list[str] | None = None) -> None:
    """Stage 2 on CAL: (e) hedge batching x hedge-ratio refresh on the chosen (b) and (d) configurations, the guard
    ablation of (d), and the engine sensitivities (queue at a quarter of L1; takers one candle late)."""
    tf = OUT / "trials_cal.jsonl"
    sel = select(load_trials(tf))
    for pair in pairs or list(D.PAIRS):
        for v in ("b", "d"):
            k = f"{pair}|{v}"
            if k not in sel:
                continue
            base_sig, base_o = sel[k]["sig"], sel[k]["opts"]
            jobs = []
            for hb in (0, 2):
                for be in (0, 1200, 28800):
                    if hb == 0 and be == 0:
                        continue  # the chosen configuration itself
                    jobs.append(({**base_sig, "beta_every": be}, {**base_o, "hedge_batch": hb}, None, f"e_hb{hb}_be{be}"))
            if v == "d":
                jobs.append((base_sig, {**base_o, "guard": False}, None, "guard_off"))
            jobs.append((base_sig, base_o, EngineCfg(queue_factor=0.25), "queue_0.25"))
            jobs.append((base_sig, base_o, EngineCfg(taker_delay=1), "taker_delay_1"))
            for sg, o, ec, lab in jobs:
                rec = run_one(pair, v, SigCfg(**sg), dict(o), CAL, ec)
                rec["opts"], rec["stage"] = o, lab
                log_trial(rec, OUT / "trials_cal_e.jsonl")
                print(f"{pair} {v} {lab} net/day {rec.get('net_bp_per_day', float('nan')):+.1f}bp", flush=True)


MECH = ("XAU_XAUT", "CL_BZ")
CONTROL = "SPCX_TSLA"


def evaluate(window: tuple[str, str] = EVAL, tag: str = "eval") -> dict:
    """Run the frozen selected configurations (and the descriptive (e) / guard / latency variants) over `window`.
    Saves metrics, hourly streams, fills and inventory paths under data/research/spreadmm/<tag>/."""
    sel = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    od = OUT / tag
    od.mkdir(parents=True, exist_ok=True)
    rows, hourly, fills, paths = [], [], [], []
    jobs = []
    for k, v in sel.items():
        if k.startswith("_"):
            continue
        pair, var = k.split("|")
        jobs.append((pair, var, v["sig"], v["opts"], None, "selected"))
        if var in ("b", "d"):  # (e) descriptive: hedge-ratio refresh; (d) guard ablation
            for be in (1200, 28800):
                jobs.append((pair, var, {**v["sig"], "beta_every": be}, v["opts"], None, f"e_be{be}"))
            if var == "d":
                jobs.append((pair, var, v["sig"], {**v["opts"], "guard": False}, None, "guard_off"))
        jobs.append((pair, var, v["sig"], v["opts"], EngineCfg(taker_delay=1), "taker_delay_1"))
    for pair, var, sg, o, ec, lab in jobs:
        rec = run_one(pair, var, SigCfg(**sg), dict(o), window, ec, keep=True)
        rec["stage"] = lab
        h, f, pth = rec.pop("_hourly"), rec.pop("_fills"), rec.pop("_path")
        rows.append(rec)
        if len(h):
            hourly.append(pd.DataFrame({"t": h.index, "pnl_usd": h.to_numpy(), "pair": pair, "variant": var, "stage": lab}))
        if len(f):
            t0 = int(pd.Timestamp(window[0], tz="UTC").timestamp())
            f = f[f.t >= t0].assign(pair=pair, variant=var, stage=lab)
            fills.append(f)
        if lab == "selected":
            paths.append(pth.assign(pair=pair, variant=var))
        print(f"{tag} {pair} {var} {lab}: net/day {rec.get('net_bp_per_day', float('nan')):+.1f} bp, rt {rec.get('unit_round_trips', 0):.1f}", flush=True)
    pd.DataFrame(rows).to_json(od / "metrics.json", orient="records", indent=1, default_handler=str)
    if hourly:
        pd.concat(hourly).to_parquet(od / "hourly.parquet")
    if fills:
        pd.concat(fills).to_parquet(od / "fills.parquet")
    if paths:
        pd.concat(paths).to_parquet(od / "paths.parquet")
    return {"n": len(rows)}


def risk_units() -> dict[str, float]:
    """Spread-risk unit per pair: the sd (bp) of day-end to day-end changes of the spread on CAL days with data at
    both ends (a mean-reverting spread's daily risk is far below the random-walk scaling of its 3 s variance)."""
    f = OUT / "risk_units.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for p in D.PAIRS:
        df, _ = frame(p, CAL[1])
        s = pd.Series((df.lmid_a - df.lmid_b).to_numpy() * 1e4, index=pd.to_datetime(df.t, unit="s", utc=True))
        de = s.resample("1D").last().dropna()
        dd = de.diff()[de.index.to_series().diff() == pd.Timedelta("1D")]
        out[p] = float(dd.std(ddof=1))
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _boot_hour_mean(f: pd.DataFrame, col: str, B: int = 2000, seed: int = 7) -> np.ndarray:
    """Hour-cluster bootstrap of a notional-weighted mean."""
    rng = np.random.default_rng(seed)
    f = f.assign(h=f.t // 3600)
    g = f.groupby("h").apply(lambda d: pd.Series({"wx": float((d[col] * d.notional).sum()), "w": float(d.notional.sum())}),
                             include_groups=False)
    wx, w = g.wx.to_numpy(), g.w.to_numpy()
    n = len(g)
    out = np.empty(B)
    for b in range(B):
        ix = rng.integers(0, n, n)
        out[b] = wx[ix].sum() / w[ix].sum()
    return out


def gate(tag: str = "eval", record_results: bool = True, only: tuple[str, ...] = (), note_extra: str = "") -> dict:
    """Registered tests H-SPREADMM-1..7 on `tag`, econ gate cards for every candidate, Holm, records."""
    from ai_trader.research import econ_gate as G

    od = OUT / tag
    m = pd.read_json(od / "metrics.json")
    hr = pd.read_parquet(od / "hourly.parquet")
    fl = pd.read_parquet(od / "fills.parquet")
    hr["bp"] = hr.pnl_usd / N_UNIT * 1e4
    sel = hr[hr.stage == "selected"]
    fl = fl[fl.stage == "selected"].copy()
    fl["cost60_bp"] = fl.fee / fl.notional * 1e4 - fl["mo_60s"]
    res: dict = {"tag": tag}
    cards = {}
    # econ gate per candidate (pair x variant) and pooled mechanism streams
    for (pair, var), g in sel.groupby(["pair", "variant"]):
        x = g.sort_values("t").bp.to_numpy()
        spec = G.GateSpec(name=f"SPREADMM {pair} {var} {tag}", horizon=1, step=1, expected_sign=1, family="SPREADMM",
                          mechanism=D.PAIRS[pair]["mechanism"], n_trials=10 if var != "d" else 9)
        cards[f"{pair}|{var}"] = G.strategy_gate(x, spec, dates=list(g.sort_values("t").t), periods=8760)
    pooled = {}
    for var in ("a", "b", "c", "d"):
        g = sel[(sel.variant == var) & sel.pair.isin(MECH)].pivot_table(index="t", columns="pair", values="bp")
        if len(g):
            pooled[var] = g.mean(axis=1)
            spec = G.GateSpec(name=f"SPREADMM pooled mechanism {var} {tag}", expected_sign=1, family="SPREADMM",
                              mechanism="shared fundamental: " + "; ".join(D.PAIRS[p]["mechanism"] for p in MECH), n_trials=10)
            cards[f"pooled|{var}"] = G.strategy_gate(pooled[var].to_numpy(), spec, dates=list(pooled[var].index), periods=8760)
    for k, c in cards.items():
        G.write_card(c, od / "cards" / f"{k.replace('|', '_')}.json")
    res["cards"] = {k: G.summary_line(c) for k, c in cards.items()}

    tests = {}
    mech_f = fl[fl.pair.isin(MECH)]
    for hid, alt in (("H-SPREADMM-1", "b"), ("H-SPREADMM-2", "c")):
        fa, fb = mech_f[mech_f.variant == "a"], mech_f[mech_f.variant == alt]
        if len(fa) and len(fb):
            ca, cb = 4 * np.average(fa.cost60_bp, weights=fa.notional), 4 * np.average(fb.cost60_bp, weights=fb.notional)
            d = 4 * _boot_hour_mean(fa, "cost60_bp") - 4 * _boot_hour_mean(fb, "cost60_bp", seed=8)
            p = float((d <= 0).mean())
            tests[hid] = {"est": ca - cb, "cost60_rt_a": ca, f"cost60_rt_{alt}": cb, "p_one_sided": p, "ci90": [float(np.quantile(d, .05)), float(np.quantile(d, .95))],
                          "n_fills_a": int(len(fa)), f"n_fills_{alt}": int(len(fb))}
    for hid, var in (("H-SPREADMM-3", "a"), ("H-SPREADMM-4", "b"), ("H-SPREADMM-5", "d")):
        c = cards.get(f"pooled|{var}")
        if c and "inference" in c:
            x = pooled[var]
            tests[hid] = {"est": float(x.mean()), "est_bp_per_day": float(x.mean() * 24), "t_nw": c["inference"]["t_nw"],
                          "p_one_sided": c["inference"]["p_inference"], "n_hours": int(len(x)), "sharpe_ann": c["inference"].get("sharpe_ann"),
                          "gate_verdict": c["verdict"]}
        elif var in pooled:
            x = pooled[var]
            tests[hid] = {"est": float(x.mean()), "n_hours": int(len(x)), "p_one_sided": None, "note": c.get("reason") if c else "no card"}
    mk = mech_f[(mech_f.kind == "maker") & mech_f.variant.isin(["b", "c", "d"])]
    if len(mk):
        est = float(np.average(mk["as_60s"], weights=mk.notional))
        bs = _boot_hour_mean(mk, "as_60s")
        tests["H-SPREADMM-6"] = {"est": est, "p_one_sided": float((bs >= 0).mean()), "n_fills": int(len(mk)),
                                 "as_0_3s": float(np.average(mk["as_0-3s"], weights=mk.notional)),
                                 "as_9s": float(np.average(mk["as_9s"], weights=mk.notional)),
                                 "edge_bp": float(np.average(mk.edge_bp, weights=mk.notional))}
    # H-7: risk units (bp / the realised sd of daily spread changes on CAL, in bp)
    sd = risk_units()
    a = sel[sel.variant == "a"].pivot_table(index="t", columns="pair", values="bp")
    if CONTROL in a and all(p in a for p in MECH):
        mech = sum(a[p] / sd[p] for p in MECH) / len(MECH)
        diff = (mech - a[CONTROL] / sd[CONTROL]).dropna()
        inf = G.inference(diff.to_numpy(), np.ones((len(diff), 1)), 0, 1, 1, 1)
        tests["H-SPREADMM-7"] = {"est": float(diff.mean()), "t_nw": inf["t_nw"], "p_one_sided": inf["p_inference"], "n_hours": int(len(diff)),
                                 "mech_ru_per_hour": float(mech.mean()), "control_ru_per_hour": float((a[CONTROL] / sd[CONTROL]).mean()), "spread_sd_1d_bp": sd}
    ps = {h: t["p_one_sided"] for h, t in tests.items() if t.get("p_one_sided") is not None}
    holm = G.holm(ps)
    sign = {"H-SPREADMM-6": -1}
    for h, t in tests.items():
        right = (t["est"] < 0) if sign.get(h) == -1 else (t["est"] > 0)
        p = t.get("p_one_sided")
        if p is None or not (np.isfinite(t["est"]) and np.isfinite(p)):
            p = None  # a NaN estimate is not a verdict
        t["p_holm"] = holm.get(h)
        t["verdict"] = "inconclusive" if p is None else ("supports" if right and p < 0.05 else ("contradicts" if not right else "inconclusive"))
    res["tests"] = tests
    cov = {p: float(m[(m.pair == p) & (m.stage == "selected")].days_covered.max()) for p in D.PAIRS}
    res["days_covered"] = cov
    (od / "tests.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record_results and tag == "eval":
        from ai_trader.research.hypotheses import record

        for h, t in tests.items():
            if only and h not in only:
                continue
            record(h, "clean_holdout", t["verdict"], {k: v for k, v in t.items() if k != "verdict"},
                   note=f"eval 12-01..12-07 UTC, lake coverage {cov.get('XAU_XAUT', 0):.1f} / {cov.get('CL_BZ', 0):.1f} / {cov.get(CONTROL, 0):.1f} days "
                        "(XAU_XAUT / CL_BZ / SPCX_TSLA); short sample; CAL 11-07..11-30 used for selection" + note_extra,
                   data="data/research/spreadmm/eval/")
    return res


def select(trials: pd.DataFrame) -> dict:
    """Declared selection rule: per pair and variant, the CAL configuration with the highest net bp per day; ties go
    to the slower halflife. (e) and the guard ablation are evaluated on the chosen (b) and (d) configurations."""
    out = {}
    for (p, v), g in trials.groupby(["pair", "variant"]):
        g = g.assign(Hs=g.sig.map(lambda s: s["H"])).sort_values(["net_bp_per_day", "Hs"], ascending=[False, False])
        r = g.iloc[0]
        out[f"{p}|{v}"] = {"sig": r.sig, "opts": r.opts, "cal_net_bp_per_day": float(r.net_bp_per_day)}
    return out


def load_trials(path: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()])


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    cmd = argv[0] if argv else ""
    pairs = argv[1].split(",") if len(argv) > 1 and cmd in ("cache", "calibrate", "calibrate_e", "calibrate_sens") else None
    if cmd == "cache":
        cache(pairs)
    elif cmd == "calibrate":
        calibrate(pairs)
    elif cmd == "calibrate_e":
        calibrate_e(pairs)
    elif cmd == "calibrate_sens":
        calibrate_sens(pairs)
    elif cmd == "evaluate":
        evaluate(EVAL, "eval")
    elif cmd == "evaluate_cal":
        evaluate(CAL, "cal")
    elif cmd == "gate":
        only = tuple(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else ()
        note = argv[argv.index("--note") + 1] if "--note" in argv else ""
        print(json.dumps(gate(argv[1] if len(argv) > 1 else "eval", record_results="--record" in argv, only=only, note_extra=note), indent=1, default=float))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

_ = math
