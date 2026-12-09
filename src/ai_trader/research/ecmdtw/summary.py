"""ECMDTW summary: method x pair x cost tables, CPCV + PBO, walk-forward, holdout, price discovery, DTW similarity,
econ_gate cards, hypothesis verdicts H-ED-1..4 (research/hypotheses_pending/ECMDTW.yaml).

    python -m ai_trader.research.ecmdtw.summary   -> data/research/ecmdtw/summary.json, tables.md, cards/
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

from ai_trader.research import econ_gate as G
from ai_trader.research.ecmdtw import core as E
from ai_trader.research.ecmdtw.study import METHODS
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreads2.summary import fold_stats, passes

MECH = ("No-arbitrage replication bounds z = u_A - beta u_B; the VECM says which leg corrects and how fast, and the "
        "trade is taken only when the exp()-converted expected correction over the hold exceeds the round trip.")


def load() -> dict[str, dict]:
    return {pid: json.loads((E.OUT / "pairs" / f"{pid}.json").read_text(encoding="utf-8"))
            for pid in E.PAIRS if (E.OUT / "pairs" / f"{pid}.json").is_file()}


def _f(x, d=1):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _med_diff(evs, a, b, lv="MT", key="sharpe"):
    x = np.array([ev["models"][a][lv]["oos"][key] - ev["models"][b][lv]["oos"][key] for ev in evs])
    return float(np.median(x))


def _hit_diff(evs, a, b, lv="MT"):
    d = [ev["models"][a][lv]["hit"] - ev["models"][b][lv]["hit"] for ev in evs
         if ev["models"][a][lv]["hit"] is not None and ev["models"][b][lv]["hit"] is not None]
    return float(np.median(d)) if d else float("nan")


def _wil(x):
    x = np.array([v for v in x if np.isfinite(v)])
    nz = x[x != 0]
    if len(nz) < 5:
        return {"median": float(np.median(x)) if len(x) else None, "n": int(len(x)), "n_nonzero": int(len(nz)), "p": None}
    return {"median": float(np.median(x)), "n": int(len(x)), "n_nonzero": int(len(nz)),
            "p": float(wilcoxon(nz, alternative="greater").pvalue)}


def _gate(name, hyp, daily: pd.Series, V: pd.DataFrame | None) -> dict:
    spec = G.GateSpec(name=name, family="ECMDTW", hypothesis=hyp, mechanism=MECH, expected_sign=1, n_trials=36,
                      n_boot=499, n_placebo=199)
    if not np.nanstd(daily.to_numpy()) > 0:  # the method never traded: nothing to gate
        return {"verdict": "no_trades", "p": None, "mean_bp_day": float(daily.mean()), "sharpe": 0.0, "maxdd": 0.0,
                "n_days": int(len(daily)), "pbo": None, "dsr": None, "checks": None}
    card = G.strategy_gate(daily.to_numpy(), spec, dates=[str(d.date()) for d in daily.index],
                           variants=None if V is None else V.to_numpy())
    (E.OUT / "cards").mkdir(parents=True, exist_ok=True)
    G.write_card(card, E.OUT / "cards" / f"{name}.json")
    inf = card.get("inference", {}) or {}
    mt = card.get("multiple_testing") or {}
    return {"verdict": card.get("verdict"), "p": inf.get("p_inference"), "mean_bp_day": float(daily.mean()),
            "sharpe": C.sharpe(daily.to_numpy()), "maxdd": C.max_dd(daily.to_numpy()), "n_days": int(len(daily)),
            "pbo": (mt.get("pbo") or {}).get("pbo"), "dsr": (mt.get("dsr") or {}).get("dsr"), "checks": card.get("checks")}


def _series(evs, meth, lv="MT"):
    s = pd.concat([pd.Series(ev["models"][meth][lv]["daily"], index=pd.to_datetime(ev["days"])) for ev in evs]).sort_index()
    V = pd.concat([pd.DataFrame(np.array(ev["models"][meth]["MT"]["cells_daily"]).T, index=pd.to_datetime(ev["days"]))
                   for ev in evs]).sort_index()
    return s, V


def summarize() -> dict:
    R = load()
    rows = []
    for pid, r in R.items():
        for m in METHODS:
            for lv in C.LEVELS:
                fs, cs, ws = fold_stats(r["kfold"], m, lv), fold_stats(r["cpcv"], m, lv), fold_stats(r["wf"], m, lv)
                isr = np.array([ev["models"][m][lv]["is_sr"] for ev in r["cpcv"]])
                osr = np.array([ev["models"][m][lv]["oos_sr"] for ev in r["cpcv"]])
                hits = [ev["models"][m][lv]["hit"] for ev in r["kfold"] if ev["models"][m][lv]["hit"] is not None]
                row = {"pid": pid, "control": r["control"], "segment": r["segment"], "K": r["K"], "method": m, "level": lv,
                       **{f"kf_{k}": v for k, v in fs.items()}, "kf_pass": passes(fs),
                       "cp_sharpe_med": cs["sharpe_med"], "cp_pos_frac": cs["pos_frac"], "cp_pass": passes(cs),
                       "pbo": C.pbo(isr, osr), "wf_sharpe_med": ws["sharpe_med"], "wf_pnl_day_med": ws["pnl_day_med"],
                       "wf_pos_frac": ws["pos_frac"], "wf_n": ws["n"], "hit_med": float(np.median(hits)) if hits else None,
                       "trade_folds": float(np.mean([ev["models"][m][lv]["n_trades"] > 0 for ev in r["kfold"]]))}
                if "holdout" in r:
                    h = r["holdout"]["models"][m][lv]["oos"]
                    row.update(ho_pnl_day=h["pnl"] / max(h["days"], 1), ho_sharpe=h["sharpe"], ho_maxdd=h["maxdd"],
                               ho_rt_day=h["rt_day"])
                rows.append(row)
    df = pd.DataFrame(rows)
    repl = [p for p in R if not R[p]["control"]]
    out: dict = {"n_pairs": len(R), "repl": repl}
    # ---- H-ED-1
    d1 = {p: _med_diff(R[p]["kfold"], "ECM", "S") for p in repl}
    trades_ok = [p for p in repl if df[(df.pid == p) & (df.method == "ECM") & (df.level == "MT")].trade_folds.iloc[0] >= 2 / 3 - 1e-9]
    out["H-ED-1"] = {"per_pair": d1, **_wil(list(d1.values())),
                     "secondary": {"pairs": trades_ok, **_wil([d1[p] for p in trades_ok])},
                     "pnl_per_pair": {p: _med_diff(R[p]["kfold"], "ECM", "S", key="pnl") for p in repl}}
    # ---- H-ED-2
    d2 = {p: _med_diff(R[p]["kfold"], "ECMDTW", "ECM") for p in repl}
    extra = {p: [ev["fit"]["dtw_extra"] for ev in R[p]["kfold"]] for p in repl}
    out["H-ED-2"] = {"per_pair": d2, "dtw_extra_lag_by_fold": extra, **_wil(list(d2.values()))}
    # ---- H-ED-3
    d3 = {p: _hit_diff(R[p]["kfold"], "ECMG", "ECM") for p in repl}
    sel = df[(df.level == "MT") & df.pid.isin(repl)]
    pnl_g = float(sel[sel.method == "ECMG"].kf_pnl_day_med.sum())
    pnl_e = float(sel[sel.method == "ECM"].kf_pnl_day_med.sum())
    w3 = _wil(list(d3.values()))
    out["H-ED-3"] = {"per_pair": d3, **w3, "pnl_sum_gate": pnl_g, "pnl_sum_ecm": pnl_e,
                     "supports": bool((w3["p"] or 1) < 0.05 and w3["median"] > 0 and pnl_g >= pnl_e)}
    # ---- H-ED-4 price discovery
    atab = []
    for pid, r in R.items():
        a = r["alpha"]["hist"]
        thin = r["thin"]
        aA, aB = abs(a["alpha_A"]), abs(a["beta"] * a["alpha_B"])
        lead = "B" if a["gg_share_A"] < 0.5 else "A"
        atab.append({"pid": pid, "control": r["control"], "segment": r["segment"], "a": C.BY_ID[pid].a, "b": C.BY_ID[pid].b,
                     "thin": thin, **{k: a[k] for k in ("alpha_A", "se_A", "t_A", "alpha_B", "se_B", "t_B", "kappa",
                                                          "half_life_h", "gg_share_A", "p", "beta", "n")},
                     "leader": lead, "thin_corrects_more": bool((aA > aB) if thin == "a" else (aB > aA)),
                     "holdout": r["alpha"].get("holdout")})
    k4 = sum(x["thin_corrects_more"] for x in atab if not x["control"])
    n4 = sum(not x["control"] for x in atab)
    out["H-ED-4"] = {"k": int(k4), "n": int(n4), "p": float(binomtest(k4, n4, 0.5, alternative="greater").pvalue),
                     "supports": bool(k4 >= 9)}
    out["alpha"] = atab
    # ---- DTW similarity vs reliability of error correction
    sim = []
    for pid, r in R.items():
        rel = [ev["fit"]["reliability_1h"] for ev in r["kfold"] if ev["fit"]["reliability_1h"] is not None]
        sim.append({"pid": pid, "dtw": r["dtw"]["dtw_mean"], "euc": r["dtw"]["euc_mean"], "corr": r["dtw"]["corr_mean"],
                    "lag_median": r["dtw"]["lag_median"], "lag_mad": r["dtw"]["lag_mad"], "stable_share": r["dtw"]["stable_share"],
                    "valid": r["dtw"]["valid"], "windows": r["dtw"]["windows"],
                    "reliability": float(np.nanmedian(rel)) if rel else None,
                    "ecm_mt_sharpe": float(df[(df.pid == pid) & (df.method == "ECM") & (df.level == "MT")].kf_sharpe_med.iloc[0])})
    sd = pd.DataFrame(sim).dropna(subset=["dtw", "reliability"])
    out["similarity"] = {"rows": sim, "n": int(len(sd))}
    for col, sign in (("dtw", -1), ("euc", -1), ("corr", 1)):
        rho_r = spearmanr(sign * sd[col], sd.reliability)
        rho_s = spearmanr(sign * sd[col], sd.ecm_mt_sharpe)
        out["similarity"][col] = {"rho_reliability": float(rho_r.statistic), "p_reliability": float(rho_r.pvalue),
                                  "rho_ecm_sharpe": float(rho_s.statistic), "p_ecm_sharpe": float(rho_s.pvalue)}
    lm = E.OUT / "legs_dtw.json"
    if lm.is_file():
        L = json.loads(lm.read_text(encoding="utf-8"))
        out["legs_matrix"] = {"triangle_violations": L["triangle_violations"], "triangles": L["triangles"],
                              "nearest": _nearest(L)}
    # ---- econ gate: per pair x method at MT, pooled per method over the replication pairs
    gates = {}
    for pid, r in R.items():
        for m in METHODS:
            s, V = _series(r["kfold"], m)
            gates[f"{pid}_{m}"] = _gate(f"ED_{pid}_{m}_MT", "", s, V)
    for m in METHODS:
        ss, vv = zip(*(_series(R[p]["kfold"], m) for p in repl))
        S = pd.concat(ss, axis=1).mean(1)
        cnt = pd.concat(ss, axis=1).notna().sum(1).to_numpy()[:, None]
        V = (sum(v.reindex(S.index).fillna(0.0) for v in vv) / cnt)
        gates[f"pooled_{m}"] = _gate(f"ED_pooled_{m}_MT", {"ECM": "H-ED-1"}.get(m, ""), S, V)
    out["gates"] = gates
    # ---- candidates: an ECM variant that beats S at MT and survives CPCV / PBO / WF / gate
    cand = []
    mt = df[df.level == "MT"].set_index(["pid", "method"])
    for pid in R:
        s = mt.loc[(pid, "S")]
        for m in ("ECM", "ECMDTW", "ECMG"):
            x = mt.loc[(pid, m)]
            ok = (x.kf_sharpe_med > s.kf_sharpe_med and x.kf_pnl_day_med > s.kf_pnl_day_med and x.kf_pass and x.cp_pass
                  and x.pbo < 0.5 and x.wf_sharpe_med > 0)
            cand.append({"pid": pid, "method": m, "beats_S": bool(x.kf_sharpe_med > s.kf_sharpe_med),
                         "robust": bool(ok), "gate": gates[f"{pid}_{m}"]["verdict"], "gate_p": gates[f"{pid}_{m}"]["p"]})
    out["candidates"] = cand
    ps = {"H-ED-1": out["H-ED-1"]["p"], "H-ED-2": out["H-ED-2"]["p"], "H-ED-3": w3["p"], "H-ED-4": out["H-ED-4"]["p"]}
    out["holm"] = G.holm({k: v for k, v in ps.items() if v is not None})
    out["table"] = rows
    (E.OUT / "summary.json").write_text(json.dumps(out, default=float, indent=1), encoding="utf-8")
    (E.OUT / "tables.md").write_text(tables(out, df), encoding="utf-8")
    return out


def _nearest(L: dict) -> list[dict]:
    syms = L["syms"]
    res = []
    for key in ("dtw", "euc", "corr_dist"):
        M = np.array(L[key], float)
        np.fill_diagonal(M, np.nan)
        for i, s in enumerate(syms):
            if np.isfinite(M[i]).any():
                res.append({"metric": key, "sym": s, "nearest": syms[int(np.nanargmin(M[i]))], "d": float(np.nanmin(M[i]))})
    return res


def tables(out: dict, df: pd.DataFrame) -> str:
    L = ["### Lead table: blocked K-fold OOS, median over folds (P&L bp/day of leg-A notional; MaxDD bp; %+ = folds positive)\n",
         "| pair | seg | method | MT P&L/d | MT Sharpe | MT MaxDD | MT %+ | TT Sharpe | MM P&L/d | MM Sharpe | VIP Sharpe | REB Sharpe | rt/day | hold h | hit MT |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (pid, m), g in df.groupby(["pid", "method"], sort=False):
        x = {r.level: r for r in g.itertuples()}
        seg = "IS" if x["MT"].segment == "llm_in_sample" else "expl"
        L.append(f"| {pid}{' (ctrl)' if x['MT'].control else ''} | {seg} K{x['MT'].K} | {m} | {_f(x['MT'].kf_pnl_day_med)} | "
                 f"{_f(x['MT'].kf_sharpe_med)} | {_f(x['MT'].kf_maxdd_med, 0)} | {_f(100 * x['MT'].kf_pos_frac, 0)} | "
                 f"{_f(x['TT'].kf_sharpe_med)} | {_f(x['MM'].kf_pnl_day_med)} | {_f(x['MM'].kf_sharpe_med)} | "
                 f"{_f(x['VIP'].kf_sharpe_med)} | {_f(x['REB'].kf_sharpe_med)} | {_f(x['MT'].kf_rt_day)} | "
                 f"{_f(x['MT'].kf_hold_h)} | {_f(x['MT'].hit_med, 2)} |")
    L += ["\n### Full cost curve (K-fold median P&L bp/day / median Sharpe / % folds +)\n",
          "| pair | method | " + " | ".join(C.LEVELS) + " |", "|---|---|" + "---|" * len(C.LEVELS)]
    for (pid, m), g in df.groupby(["pid", "method"], sort=False):
        x = {r.level: r for r in g.itertuples()}
        L.append(f"| {pid} | {m} | " + " | ".join(f"{_f(x[lv].kf_pnl_day_med)} / {_f(x[lv].kf_sharpe_med)} / {_f(100 * x[lv].kf_pos_frac, 0)}"
                                               for lv in C.LEVELS) + " |")
    L += ["\n### CPCV, PBO and expanding walk-forward at MT\n",
          "| pair | method | CPCV Sharpe med | CPCV %+ | PBO | WF Sharpe med | WF P&L/d med | WF %+ | WF folds |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in df[df.level == "MT"].itertuples():
        L.append(f"| {r.pid} | {r.method} | {_f(r.cp_sharpe_med)} | {_f(100 * r.cp_pos_frac, 0)} | {_f(r.pbo, 2)} | "
                 f"{_f(r.wf_sharpe_med)} | {_f(r.wf_pnl_day_med)} | {_f(100 * r.wf_pos_frac, 0)} | {r.wf_n} |")
    ho = df[df.level.isin(["TT", "MT", "MM"])].dropna(subset=["ho_sharpe"]) if "ho_sharpe" in df else df.iloc[:0]
    L += ["\n### clean_holdout (>= 2026-07-01), long pairs, fitted on pre-cutoff history\n",
          "| pair | method | level | P&L bp/day | Sharpe | MaxDD | rt/day |", "|---|---|---|---|---|---|---|"]
    for r in ho.itertuples():
        L.append(f"| {r.pid} | {r.method} | {r.level} | {_f(r.ho_pnl_day)} | {_f(r.ho_sharpe)} | {_f(r.ho_maxdd, 0)} | {_f(r.ho_rt_day)} |")
    L += ["\n### Price discovery (full fold-history VECM, HAC SEs; alpha per 5 m bar; z = u_A - beta u_B)\n",
          "| pair | A | B | thin | alpha_A (t) | alpha_B (t) | kappa | half-life h | GG share A | leader | p | beta |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in out["alpha"]:
        L.append(f"| {a['pid']}{' (ctrl)' if a['control'] else ''} | {a['a']} | {a['b']} | {a['thin']} | {a['alpha_A']:.4f} ({a['t_A']:.1f}) | "
                 f"{a['alpha_B']:.4f} ({a['t_B']:.1f}) | {a['kappa']:.4f} | {_f(a['half_life_h'], 2)} | {_f(a['gg_share_A'], 2)} | "
                 f"{a['a'] if a['leader'] == 'A' else a['b']} | {a['p']} | {a['beta']:.3f} |")
    L += ["\n### DTW (6 h windows, band 30 bars, z-normalised log returns of the legs) and reliability of error correction\n",
          "| pair | valid windows | DTW dist | Euclid | corr | median lag (bars, > 0 = B leads) | lag MAD | stable share | reliability (corr fc vs realised dz, 1 h) | ECM MT Sharpe |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in out["similarity"]["rows"]:
        L.append(f"| {s['pid']} | {s['valid']}/{s['windows']} | {_f(s['dtw'], 3)} | {_f(s['euc'], 3)} | {_f(s['corr'], 3)} | "
                 f"{_f(s['lag_median'], 1)} | {_f(s['lag_mad'], 1)} | {_f(s['stable_share'], 2)} | {_f(s['reliability'], 3)} | {_f(s['ecm_mt_sharpe'])} |")
    L += ["\n### Econ gate at MT (K-fold OOS daily streams)\n", "| stream | mean bp/day | Sharpe | MaxDD | days | p | PBO | DSR | verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, g in out["gates"].items():
        L.append(f"| {k} | {_f(g['mean_bp_day'], 2)} | {_f(g['sharpe'])} | {_f(g['maxdd'], 0)} | {g['n_days']} | {_f(g['p'], 4)} | "
                 f"{_f(g['pbo'], 2)} | {_f(g['dsr'], 2)} | {g['verdict']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    o = summarize()
    print(json.dumps({k: o[k] for k in ("H-ED-1", "H-ED-2", "H-ED-3", "H-ED-4", "holm")}, default=float, indent=1)[:4000])
