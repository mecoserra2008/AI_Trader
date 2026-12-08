"""SPREADS2 summary: fold distributions, CPCV + PBO, break-even fees, pooled streams through econ_gate, hypothesis verdicts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ai_trader.research import econ_gate as G
from ai_trader.research.spreads2 import core as C

MODELS = ("S", "C", "E")
MECH = ("No-arbitrage replication: arbitrageurs (mint / redeem, cross-margin, AP creation, cash and carry, daily-reset NAV "
        "arithmetic) bound d; the liquidity provider leaning against d is paid for warehousing it until they act.")


def load() -> dict[str, dict]:
    return {p.pid: json.loads((C.OUT / "pairs" / f"{p.pid}.json").read_text(encoding="utf-8"))
            for p in C.PAIRS if (C.OUT / "pairs" / f"{p.pid}.json").is_file()}


def fold_stats(evs: list[dict], model: str, lv: str) -> dict:
    o = [ev["models"][model][lv]["oos"] for ev in evs]
    sr = np.array([x["sharpe"] for x in o])
    pnl_d = np.array([x["pnl"] / max(x["days"], 1) for x in o])
    return {"n": len(o), "pnl_day_med": float(np.median(pnl_d)), "sharpe_med": float(np.median(sr)),
            "sharpe_min": float(sr.min()), "maxdd_med": float(np.median([x["maxdd"] for x in o])),
            "pos_frac": float(np.mean([x["pos"] for x in o])), "rt_day": float(np.mean([x["rt_day"] for x in o])),
            "hold_h": float(np.mean([x["hold_h"] for x in o])), "sharpes": sr.round(2).tolist()}


def passes(fs: dict) -> bool:
    return fs["sharpe_med"] > 0 and fs["pos_frac"] >= 2 / 3 - 1e-9


def breakeven(evs: list[dict], model: str) -> dict:
    g = np.array([ev["models"][model]["cells_gross"] for ev in evs]).sum(0)
    f = np.array([ev["models"][model]["cells_fills"] for ev in evs]).sum(0)
    fills = f.sum(1)
    be = np.where(fills > 0, g / np.maximum(fills, 1e-12), np.nan)
    return {"cells": np.round(be, 2).tolist(), "best": float(np.nanmax(be)), "median": float(np.nanmedian(be)),
            "b_over_a": float(f[:, 1].sum() / max(f[:, 0].sum(), 1e-12))}


def per_fill(levels: dict, ratio: float) -> dict:
    return {lv: (ca + ratio * cb) / (1 + ratio) for lv, (ca, cb) in levels.items()}


def daily_series(evs: list[dict], model: str, lv: str) -> pd.Series:
    parts = [pd.Series(ev["models"][model][lv]["daily"], index=pd.to_datetime(ev["days"])) for ev in evs]
    return pd.concat(parts).sort_index()


def cell_series(evs: list[dict], model: str, levels: dict, lv: str) -> pd.DataFrame:
    ca, cb = levels[lv]
    parts = []
    for ev in evs:
        m = ev["models"][model]
        g, fa, fb = (np.array(m[k]) for k in ("cells_daily_gross", "cells_daily_fa", "cells_daily_fb"))
        parts.append(pd.DataFrame((g - fa * ca - fb * cb).T, index=pd.to_datetime(ev["days"])))
    return pd.concat(parts).sort_index()


def pooled(R: dict, pids: list[str], model: str, lv: str, key: str = "kfold") -> tuple[pd.Series, pd.DataFrame]:
    s, v = [], []
    for pid in pids:
        evs = R[pid][key] if key == "kfold" else [R[pid]["holdout"]]
        s.append(daily_series(evs, model, lv).rename(pid))
        v.append(cell_series(evs, model, R[pid]["costs"]["levels"], lv))
    S = pd.concat(s, axis=1).mean(1)
    V = sum(x.reindex(S.index) for x in v) / pd.concat(s, axis=1).notna().sum(1).to_numpy()[:, None]
    return S, V.fillna(0.0)


def gate(name: str, hyp: str, S: pd.Series, V: pd.DataFrame) -> dict:
    spec = G.GateSpec(name=name, family="SPREADS2", hypothesis=hyp, mechanism=MECH, expected_sign=1, n_trials=27,
                      n_boot=499, n_placebo=199)
    card = G.strategy_gate(S.to_numpy(), spec, dates=[str(d.date()) for d in S.index], variants=V.to_numpy())
    C.OUT.joinpath("cards").mkdir(parents=True, exist_ok=True)
    G.write_card(card, C.OUT / "cards" / f"{name}.json")
    inf = card.get("inference", {})
    return {"verdict": card.get("verdict"), "p": inf.get("p_inference"), "mean_bp_day": float(S.mean()),
            "sharpe": C.sharpe(S.to_numpy()), "maxdd": C.max_dd(S.to_numpy()), "n_days": int(len(S)),
            "pbo": (card.get("multiple_testing") or {}).get("pbo", {}).get("pbo"),
            "dsr": (card.get("multiple_testing") or {}).get("dsr", {}).get("dsr"),
            "checks": card.get("checks")}


def summarize() -> dict:
    R = load()
    rows, be_rows, cp_rows, ho_rows, grid_rows = [], [], [], [], []
    for pid, r in R.items():
        lv_cost = r["costs"]["levels"]
        for m in MODELS:
            be = breakeven(r["kfold"], m)
            pf = per_fill(lv_cost, be["b_over_a"])
            be_rows.append({"pid": pid, "model": m, "be_best": be["best"], "be_median": be["median"], "cells": be["cells"],
                            **{f"cost_{k}": v for k, v in pf.items()}})
            for lv in C.LEVELS:
                fs = fold_stats(r["kfold"], m, lv)
                cs = fold_stats(r["cpcv"], m, lv)
                isr = np.array([ev["models"][m][lv]["is_sr"] for ev in r["cpcv"]])
                osr = np.array([ev["models"][m][lv]["oos_sr"] for ev in r["cpcv"]])
                rows.append({"pid": pid, "family": r["family"], "control": r["control"], "segment": r["segment"],
                             "K": r["K"], "model": m, "level": lv, **{f"kf_{k}": v for k, v in fs.items()},
                             "kf_pass": passes(fs), "cp_sharpe_med": cs["sharpe_med"], "cp_pos_frac": cs["pos_frac"],
                             "cp_n": cs["n"], "cp_pass": passes(cs), "pbo": C.pbo(isr, osr)})
                if "holdout" in r:
                    h = r["holdout"]["models"][m][lv]
                    ho_rows.append({"pid": pid, "model": m, "level": lv, "cell": h["cell"], **h["oos"]})
            fixed = np.array([ev["models"][m]["MM"]["oos_sr"] for ev in r["kfold"]])
            grid_rows.append({"pid": pid, "model": m, "cells": r["cells"], "median_sr_MM": np.median(fixed, 0).round(1).tolist()})
    df = pd.DataFrame(rows)
    # ---- hypotheses
    out: dict = {"n_pairs": len(R)}
    repl = [p for p in C.REPL if p in R]
    diffs = []
    for pid in repl:
        a = np.array([ev["models"]["C"]["MM"]["oos"]["sharpe"] for ev in R[pid]["kfold"]])
        b = np.array([ev["models"]["S"]["MM"]["oos"]["sharpe"] for ev in R[pid]["kfold"]])
        diffs.append(float(np.median(a - b)))
    w = wilcoxon(diffs, alternative="greater") if len(diffs) >= 5 else None
    out["H-S2-1"] = {"median_diff": float(np.median(diffs)), "per_pair": dict(zip(repl, np.round(diffs, 2).tolist())),
                     "p": float(w.pvalue) if w else None}
    diffs_e = []
    for pid in repl:
        a = np.array([ev["models"]["E"]["MM"]["oos"]["sharpe"] for ev in R[pid]["kfold"]])
        b = np.array([ev["models"]["S"]["MM"]["oos"]["sharpe"] for ev in R[pid]["kfold"]])
        diffs_e.append(float(np.median(a - b)))
    out["E_vs_S"] = {"median_diff": float(np.median(diffs_e)), "per_pair": dict(zip(repl, np.round(diffs_e, 2).tolist())),
                     "p": float(wilcoxon(diffs_e, alternative="greater").pvalue)}
    sel = df[(df.model == "S") & (df.level == "MM")]
    n_pass = int(sel[~sel.control & sel.pid.isin(repl)].kf_pass.sum())
    gates = {}
    for m in MODELS:
        for lv in ("TT", "MT", "MM"):
            S, V = pooled(R, repl, m, lv)
            gates[f"{m}_{lv}"] = gate(f"S2_pooled_{m}_{lv}", {("S", "MM"): "H-S2-2", ("S", "MT"): "H-S2-4"}.get((m, lv), ""), S, V)
    out["gates"] = gates
    g2 = gates["S_MM"]
    out["H-S2-2"] = {"n_pass": n_pass, "of": len(repl), "gate": g2,
                     "supports": n_pass >= 8 and g2["verdict"] == "pass" and (g2["p"] or 1) < 0.05}
    ctrl = sel[sel.control]
    out["H-S2-3"] = {"passing_controls": ctrl[ctrl.kf_pass].pid.tolist(), "supports": not bool(ctrl.kf_pass.any())}
    g4 = gates["S_MT"]
    out["H-S2-4"] = {"gate": g4, "supports": g4["verdict"] == "pass" and (g4["p"] or 1) < 0.05 and g4["mean_bp_day"] > 0}
    long_ = [p for p in C.LONG_REPL if p in R]
    S, V = pooled(R, long_, "S", "MM", key="holdout")
    g5 = gate("S2_holdout_S_MM", "H-S2-5", S, V)
    out["H-S2-5"] = {"gate": g5, "supports": (g5["p"] or 1) < 0.05 and g5["mean_bp_day"] > 0}
    for lv in ("TT", "MT"):
        S, V = pooled(R, long_, "S", lv, key="holdout")
        out[f"holdout_S_{lv}"] = {"mean_bp_day": float(S.mean()), "sharpe": C.sharpe(S.to_numpy()), "maxdd": C.max_dd(S.to_numpy())}
    ps = {"H-S2-1": out["H-S2-1"]["p"], "H-S2-2": g2["p"], "H-S2-4": g4["p"], "H-S2-5": g5["p"]}
    out["holm"] = G.holm({k: v for k, v in ps.items() if v is not None})
    out["table"] = rows
    out["breakeven"] = be_rows
    out["holdout"] = ho_rows
    out["grid"] = grid_rows
    (C.OUT / "summary.json").write_text(json.dumps(out, default=float, indent=1), encoding="utf-8")
    (C.OUT / "tables.md").write_text(tables(out, df), encoding="utf-8")
    return out


def _f(x, d=1):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def tables(out: dict, df: pd.DataFrame) -> str:
    L = []
    L.append("### Lead table: blocked K-fold OOS, median over folds (P&L bp/day of leg-A notional; MaxDD bp)\n")
    L.append("| pair | seg | model | MT P&L/d | MT Sharpe | MT MaxDD | MT %+ | MM P&L/d | MM Sharpe | MM MaxDD | MM %+ | TT Sharpe | VIP Sharpe | REB Sharpe | rt/day | hold h |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (pid, m), g in df.groupby(["pid", "model"], sort=False):
        x = {r.level: r for r in g.itertuples()}
        seg = "IS" if x["MM"].segment == "llm_in_sample" else "expl"
        L.append(f"| {pid}{' (ctrl)' if x['MM'].control else ''} | {seg} K{x['MM'].K} | {m} | {_f(x['MT'].kf_pnl_day_med)} | "
                 f"{_f(x['MT'].kf_sharpe_med)} | {_f(x['MT'].kf_maxdd_med, 0)} | {_f(100 * x['MT'].kf_pos_frac, 0)} | "
                 f"{_f(x['MM'].kf_pnl_day_med)} | {_f(x['MM'].kf_sharpe_med)} | {_f(x['MM'].kf_maxdd_med, 0)} | "
                 f"{_f(100 * x['MM'].kf_pos_frac, 0)} | {_f(x['TT'].kf_sharpe_med)} | {_f(x['VIP'].kf_sharpe_med)} | "
                 f"{_f(x['REB'].kf_sharpe_med)} | {_f(x['MM'].kf_rt_day)} | {_f(x['MM'].kf_hold_h)} |")
    L.append("\n### Full cost curve (K-fold median P&L bp/day / median Sharpe / % folds +)\n")
    L.append("| pair | model | " + " | ".join(C.LEVELS) + " |")
    L.append("|---|---|" + "---|" * len(C.LEVELS))
    for (pid, m), g in df.groupby(["pid", "model"], sort=False):
        x = {r.level: r for r in g.itertuples()}
        L.append(f"| {pid} | {m} | " + " | ".join(f"{_f(x[lv].kf_pnl_day_med)} / {_f(x[lv].kf_sharpe_med)} / {_f(100 * x[lv].kf_pos_frac, 0)}"
                                               for lv in C.LEVELS) + " |")
    L.append("\n### Break-even all-in cost per fill (bp; notional-weighted over both legs), K-fold OOS gross / fills\n")
    L.append("| pair | model | best cell | median cell | TT cost | MT cost | MM cost | VIP cost | REB cost |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in out["breakeven"]:
        L.append(f"| {r['pid']} | {r['model']} | {_f(r['be_best'], 2)} | {_f(r['be_median'], 2)} | {_f(r['cost_TT'], 2)} | "
                 f"{_f(r['cost_MT'], 2)} | {_f(r['cost_MM'], 2)} | {_f(r['cost_VIP'], 2)} | {_f(r['cost_REB'], 2)} |")
    L.append("\n### CPCV (2 test blocks) and PBO, at MT and MM\n")
    L.append("| pair | model | MT CPCV Sharpe med | MT %+ | MT PBO | MM CPCV Sharpe med | MM %+ | MM PBO | splits |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for (pid, m), g in df.groupby(["pid", "model"], sort=False):
        x = {r.level: r for r in g.itertuples()}
        L.append(f"| {pid} | {m} | {_f(x['MT'].cp_sharpe_med)} | {_f(100 * x['MT'].cp_pos_frac, 0)} | {_f(x['MT'].pbo, 2)} | "
                 f"{_f(x['MM'].cp_sharpe_med)} | {_f(100 * x['MM'].cp_pos_frac, 0)} | {_f(x['MM'].pbo, 2)} | {x['MM'].cp_n} |")
    L.append("\n### clean_holdout (>= 2026-07-01), long-history pairs, cell and model fitted on pre-cutoff history\n")
    L.append("| pair | model | level | P&L bp | P&L bp/day | Sharpe | MaxDD | rt/day | days |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in out["holdout"]:
        if r["level"] in ("TT", "MT", "MM"):
            L.append(f"| {r['pid']} | {r['model']} | {r['level']} | {_f(r['pnl'], 0)} | {_f(r['pnl'] / max(r['days'], 1))} | "
                     f"{_f(r['sharpe'])} | {_f(r['maxdd'], 0)} | {_f(r['rt_day'])} | {r['days']} |")
    L.append("\n### Fixed-cell grid, K-fold median OOS Sharpe at MM (cells z-major: z 1.5, 2, 3 x the family's 3 time stops)\n")
    L.append("| pair | model | 9 cells |")
    L.append("|---|---|---|")
    for r in out["grid"]:
        L.append(f"| {r['pid']} | {r['model']} | {' '.join(_f(x) for x in r['median_sr_MM'])} |")
    L.append("\n### Pooled replication streams (econ_gate)\n")
    L.append("| stream | mean bp/day | Sharpe | MaxDD | days | p | verdict |")
    L.append("|---|---|---|---|---|---|---|")
    for k, g in out["gates"].items():
        L.append(f"| K-fold {k} | {_f(g['mean_bp_day'], 2)} | {_f(g['sharpe'])} | {_f(g['maxdd'], 0)} | {g['n_days']} | {_f(g['p'], 4)} | {g['verdict']} |")
    g5 = out["H-S2-5"]["gate"]
    L.append(f"| holdout S_MM | {_f(g5['mean_bp_day'], 2)} | {_f(g5['sharpe'])} | {_f(g5['maxdd'], 0)} | {g5['n_days']} | {_f(g5['p'], 4)} | {g5['verdict']} |")
    return "\n".join(L) + "\n"
