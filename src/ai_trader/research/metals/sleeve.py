"""METALS sleeve (test 1; registered 2c6351b): MET-SA (the V11 engine on the five metals, nothing re-fitted), MET-ATTR
(metals P&L inside the full V11), leave-one-metal-out books, the cost grid and the shifted-signal / random-sign placebos.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name metals_s -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.metals.sleeve core      # -> data/research/metals/sleeve.json, streams
    ... -m ai_trader.research.metals.sleeve placebo                                       # -> placebo.npz / placebo.json

Cached yfinance raw only (trendsr.data.roll_frame 'cal'); costs = trendsr.run.set_costs('base').
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.metals import common as C


def _setup():
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    fr, meta0 = R.futures_frames("cal", "FS")
    meta = R.set_costs(meta0, "base")
    names = [n for n in fr if meta[n]["cls"] == "Metals"]
    assert sorted(names) == sorted(C.METALS), names
    return fr, meta, names, D.irx(), R.fx_dict(), E.Cfg(sleeves=("trend",))


def _sim(P, cfg, rf, cost_mult: float = 1.0) -> dict:
    from ai_trader.research.trendsr import engine as E

    return E.simulate(P, cfg, rf_next=E.rf_accrual(P.dates, rf), cost_mult=cost_mult)


def _series(s: dict, key: str = "net") -> pd.Series:
    return pd.Series(s[key], index=s["dates"]).iloc[s["t0"]:]


def panel(names=C.METALS):
    from ai_trader.research.trendsr import engine as E

    fr, meta, _, rf, fx, cfg = _setup()
    P = E.build_panel({n: fr[n] for n in names}, {n: meta[n] for n in names}, cfg, fx=fx)
    return P, fr, meta, rf, fx, cfg


def shift_signal(sig: np.ndarray, rng: np.random.Generator, min_off: int = 252) -> np.ndarray:
    """Circularly shift each column's finite span by an independent uniform offset in [min_off, n - min_off]."""
    out = sig.copy()
    for k in range(sig.shape[1]):
        fin = np.flatnonzero(np.isfinite(sig[:, k]))
        if len(fin) < 2 * min_off + 2:
            continue
        a, b = fin[0], fin[-1] + 1
        seg = sig[a:b, k]
        off = int(rng.integers(min_off, len(seg) - min_off + 1))
        out[a:b, k] = np.roll(seg, off)
    return out


def random_sign(sig: np.ndarray, rng: np.random.Generator, block: int = 63) -> np.ndarray:
    T, K = sig.shape
    nb = T // block + 1
    s = rng.choice([-1.0, 1.0], size=(nb, K))
    return sig * np.repeat(s, block, axis=0)[:T]


def core() -> dict:
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    C.OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    fr, meta, names, rf, fx, cfg = _setup()
    res["markets"] = {n: {"first": str(fr[n].index[0].date()), "last": str(fr[n].index[-1].date()), "rolls": int(fr[n]["roll"].sum())} for n in names}
    P = E.build_panel({n: fr[n] for n in names}, {n: meta[n] for n in names}, cfg, fx=fx)
    sigs = P.extras.pop("sigs", None)
    del sigs
    s = _sim(P, cfg, rf)
    met = _series(s)
    print(f"MET-SA {time.time() - t0:.0f}s", flush=True)
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "trendx" / "futures_streams.parquet")["METALS"]
    j = pd.concat([met, ref], axis=1, join="inner").dropna()
    res["reconcile_vs_trendx_metals"] = {"corr": float(j.corr().iloc[0, 1]), "max_abs": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()), "days": len(j)}
    if res["reconcile_vs_trendx_metals"]["corr"] < 0.999:
        raise SystemExit(f"MET-SA reconciliation failed: {res['reconcile_vs_trendx_metals']}")
    res["MET-SA"] = C.stand_alone(met)
    # gross / costs / turnover
    gross = _series(s, "gross")
    cost = pd.Series(s["cost"], index=s["dates"]).iloc[s["t0"]:]
    nav = pd.Series(s["nav"], index=s["dates"]).shift(1).iloc[s["t0"]:]
    tn = pd.Series(s["traded_notional"], index=s["dates"]).iloc[s["t0"]:]
    gn = pd.Series(s["gross_notional"], index=s["dates"]).iloc[s["t0"]:]
    isx = slice(C.F_IS0, C.CUT - pd.Timedelta(days=1))
    res["costs_IS"] = {"gross_sharpe": C.sharpe(gross.loc[isx], 252), "net_sharpe": C.sharpe(met.loc[isx], 252),
                       "cost_ann_frac_nav": float((cost / nav).loc[isx].mean() * 252),
                       "turnover_ann_x_gross_notional": float(tn.loc[isx].sum() / gn.loc[isx].mean() / (len(tn.loc[isx]) / 252)),
                       "gross_lev_mean": float((gn / nav).loc[isx].mean())}
    # per-metal attribution inside MET-SA and the roll-yield agreement share (payer iii)
    ip = pd.DataFrame(s["inst_pnl"], index=s["dates"], columns=s["names"]).iloc[s["t0"]:].div(nav, axis=0)
    res["per_metal"] = {n: {"IS": C.seg_stats(ip[n], C.F_IS0, C.CUT - pd.Timedelta(days=1)), "HO": C.seg_stats(ip[n], C.CUT, C.F_END),
                            "IS_sum": float(ip[n].loc[isx].sum()), "HO_sum": float(ip[n].loc[C.CUT:].sum())} for n in s["names"]}
    tot = sum(v["IS_sum"] for v in res["per_metal"].values())
    for n in s["names"]:
        res["per_metal"][n]["IS_share"] = res["per_metal"][n]["IS_sum"] / tot if tot else float("nan")
    N = pd.DataFrame(s["N"], index=s["dates"], columns=s["names"]).iloc[s["t0"]:]
    carry = pd.DataFrame({n: fr[n]["carry"] for n in s["names"]}).reindex(N.index).ffill()
    held = np.sign(N.shift(1))
    agree = (held * np.sign(carry)) > 0
    oppose = (held * np.sign(carry)) < 0
    is_ip = ip.loc[isx]
    res["carry_agreement_IS"] = {"share_days_agree": float(agree.loc[isx][held.loc[isx] != 0].stack().mean()),
                                 "pnl_agree": float(is_ip[agree.loc[isx]].sum().sum()), "pnl_oppose": float(is_ip[oppose.loc[isx]].sum().sum()),
                                 "pnl_total": float(is_ip.sum().sum())}
    # cost grid
    grid = {}
    for k in C.COST_GRID:
        grid[k] = _series(_sim(P, cfg, rf, cost_mult=k))
    res["cost_grid_IS_sharpe"] = {str(k): C.sharpe(v.loc[isx], 252) for k, v in grid.items()}
    res["kstar"] = C.kstar(C.COST_GRID, [res["cost_grid_IS_sharpe"][str(k)] for k in C.COST_GRID])
    # signal panel for the payer tests
    pd.DataFrame(P.SIGNAL, index=P.dates, columns=P.names).to_parquet(C.OUT / "signal.parquet")
    pd.DataFrame(P.contc, index=P.dates, columns=P.names).to_parquet(C.OUT / "adj_close.parquet")
    del P, s
    gc.collect()
    print(f"grid {time.time() - t0:.0f}s", flush=True)
    # leave-one-metal-out
    loo = {}
    streams = {C.MET: met, **{f"MET-SA|cost{k:g}": v for k, v in grid.items()}}
    for drop in names:
        keep = [n for n in names if n != drop]
        Pl = E.build_panel({n: fr[n] for n in keep}, {n: meta[n] for n in keep}, cfg, fx=fx)
        Pl.extras.pop("sigs", None)
        r = _series(_sim(Pl, cfg, rf))
        streams[f"LOO-{drop}"] = r
        loo[drop] = {"IS": C.seg_stats(r, C.F_IS0, C.CUT - pd.Timedelta(days=1)), "HO": C.seg_stats(r, C.CUT, C.F_END)}
        del Pl
        gc.collect()
    res["LOO"] = loo
    print(f"LOO {time.time() - t0:.0f}s", flush=True)
    # MET-ATTR: metals P&L inside the full V11 run
    fa, ma, _, _, _, _ = _setup()
    Pf, sf = R.run_book(fa, ma, cfg, fx, rf, tag="V11 full")
    full = R.series(sf)
    navf = pd.Series(sf["nav"], index=sf["dates"]).shift(1)
    ipf = pd.DataFrame(sf["inst_pnl"], index=sf["dates"], columns=sf["names"]).div(navf, axis=0).iloc[sf["t0"]:]
    attr = ipf[[n for n in names if n in ipf.columns]].sum(axis=1)
    del Pf, sf
    gc.collect()
    from ai_trader.research.bookx import streams as ST

    Wb, _ = ST.load()
    jj = pd.concat([full, Wb[C.FUT]], axis=1, join="inner").dropna()
    res["reconcile_full_v11_vs_bookx"] = {"corr": float(jj.corr().iloc[0, 1]), "days": len(jj)}
    streams[C.MET_ATTR] = attr
    streams["V11_full_rerun"] = full
    res["MET-ATTR"] = C.stand_alone(attr)
    res["corr_IS"] = {"MET-SA_vs_V11": float(pd.concat([met, full], axis=1).dropna().loc[isx].corr().iloc[0, 1]),
                      "MET-SA_vs_MET-ATTR": float(pd.concat([met, attr], axis=1).dropna().loc[isx].corr().iloc[0, 1]),
                      "V11ex_metals_vs_MET-SA": float(pd.concat([full - attr, met], axis=1).dropna().loc[isx].corr().iloc[0, 1])}
    pd.DataFrame(streams).to_parquet(C.OUT / "streams.parquet")
    res["elapsed_s"] = time.time() - t0
    (C.OUT / "sleeve.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def placebo(reps: int = 200) -> dict:
    t0 = time.time()
    P, fr, meta, rf, fx, cfg = panel()
    P.extras.pop("sigs", None)
    isx = slice(C.F_IS0, C.CUT - pd.Timedelta(days=1))
    real = _series(_sim(P, cfg, rf))
    real_is, real_ho = C.sharpe(real.loc[isx], 252), C.sharpe(real.loc[C.CUT:C.F_END], 252)
    out = {}
    for kind, fn in (("shift", shift_signal), ("rsign", random_sign)):
        rng = np.random.default_rng(C.SEED + (0 if kind == "shift" else 1))
        sis, sho = np.empty(reps), np.empty(reps)
        for i in range(reps):
            Pp = replace(P, SIGNAL=fn(P.SIGNAL, rng))
            r = _series(_sim(Pp, cfg, rf))
            sis[i], sho[i] = C.sharpe(r.loc[isx], 252), C.sharpe(r.loc[C.CUT:C.F_END], 252)
            if i % 25 == 0:
                print(f"{kind} {i} {time.time() - t0:.0f}s", flush=True)
        out[kind] = (sis, sho)
    np.savez(C.OUT / "placebo.npz", **{f"{k}_{s}": v[j] for k, v in out.items() for j, s in enumerate(("is", "ho"))})
    res = {"reps": reps, "real_IS": real_is, "real_HO": real_ho}
    for k, (sis, sho) in out.items():
        res[k] = {"IS_mean": float(np.nanmean(sis)), "IS_p95": float(np.nanquantile(sis, 0.95)), "IS_p90": float(np.nanquantile(sis, 0.90)),
                  "p": float(np.mean(sis >= real_is)), "HO_median": float(np.nanmedian(sho)), "HO_mean": float(np.nanmean(sho)),
                  "HO_share_ge_real": float(np.mean(sho >= real_ho))}
    res["elapsed_s"] = time.time() - t0
    (C.OUT / "placebo.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "core"
    r = core() if what == "core" else placebo(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    print(json.dumps({k: v for k, v in r.items() if k not in ("per_metal",)}, indent=1, default=float)[:6000])
