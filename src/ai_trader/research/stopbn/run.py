"""MEC-STOPCAP-BN: GATEAUD's cap stepper on Binance by era (the registered statistic; refuses to start before D-STOPBN-P
passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stopbn.run

Per era (E1 2021-22, E2 2023-24H1, E3 2024H2-26H1; HO 2026-07-01 .. 2026-12-28): stopbn.core.era_replay(bn stream, era,
'exit', 0.05) restarted flat from the 4.0 prior; the era-end cap = the cap at the era's last Monday; the entry-day bootstrap
(B 2,000, seed common.SEED + era index) gives lb90 / ub90. Verdict rule core.segment_verdicts. Arms (no verdict weight): the
cohort selector (killmon.stopcap 'cohort') at floor 0.05; floors 0.25 / 0.5 (exit order). Descriptive: the 6-sigma truth q90
(gateaud.cap.truth_walk of the era's entries; GATEAUD's estimand), winners' raw MAE q90 and share below the floors,
leave-one-symbol-out cap range, the weekly cap path. Check: the primary cap path equals killmon.stopcap.replay_variant's
exactly. Holm over the programme's one tested id on the largest IS-era one-sided bootstrap p (share of cap* <= 4.0); Sidak at
origin's ledger N (FORECAST, PROGRAM).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C
from . import core as K

ARMS = (("cohort", 0.05), ("exit", 0.25), ("exit", 0.5))


def cell(st: dict, e: str, how: str, floor: float, *, with_truth: bool = False) -> dict:
    from ai_trader.research.gateaud import cap as GC

    lo, hi = C.ERAS[e]
    rp = K.era_replay(st, lo, hi, how, floor)
    fin = rp["final"]
    w = fin["winners"]
    mae = np.asarray([x["mae_sigma"] for x in w], float)
    ent = np.asarray([x["entry_ms"] for x in w], np.int64)
    bt = K.boot_days(mae, ent, floor, seed=C.SEED + C.SEGS.index(e))
    path_cap = rp["path"][-1]["cap"]
    out = {"era": e, "selector": how, "floor": floor, "last_monday": C.iso(fin["monday_ms"]), "cap_path_end": path_cap,
           "cap_boot_point_equal": bool(abs(bt["cap"] - path_cap) < 1e-12), **{k: bt[k] for k in ("cap", "n", "days", "q05", "q50", "q95", "p_gt4")},
           "p_one_sided": float((1 + round((1 - bt["p_gt4"]) * bt["n_boot"])) / (bt["n_boot"] + 1)) if bt.get("p_gt4") is not None else None,
           **K.era_verdict(bt), "trades": int(rp["trades"].height),
           "weeks": len(rp["path"]), "cap_max": max(p["cap"] for p in rp["path"]), "cap_min": min(p["cap"] for p in rp["path"]),
           "weeks_stop_binds_below_4": sum(1 for p in rp["path"] if p["cap"] * 0.99 < 4.0),
           "path": [{"monday": C.iso(p["monday_ms"]), "cap": p["cap"], "n": p["n_winners"]} for p in rp["path"][:: max(1, len(rp["path"]) // 30)]]}
    if how == "exit" and floor == C.FLOOR:
        out["winners_mae_q90_raw"] = float(np.quantile(mae, 0.9)) if len(mae) else None
        out["share_mae_lt"] = {str(f): float((mae < f).mean()) if len(mae) else None for f in (0.05, 0.25, 0.5)}
        syms = np.asarray([x["symbol"] for x in w])
        loo = {s: K.cap_fast(np.log(np.maximum(mae[syms != s], floor))) for s in np.unique(syms)}
        out["loo_symbol_cap"] = {"min": min(loo.values()), "max": max(loo.values()), "min_sym": min(loo, key=loo.get), "max_sym": max(loo, key=loo.get)}
        out["winners_by_symbol"] = {str(s): int((syms == s).sum()) for s in np.unique(syms)}
    if with_truth and rp["trades"].height:
        tr = rp["trades"].filter(pl.col("entry_ms") >= lo)
        truth = GC.truth_walk(st, tr)
        tw = truth.filter((pl.col("entry_ms") < fin["monday_ms"]) & (pl.col("net_r6") > 0)) if truth.height else truth
        out["truth_q90_6sigma"] = float(np.quantile(tw["mae6_sigma"].to_numpy(), 0.9)) if tw.height >= 10 else None
        out["truth_n"] = int(tw.height)
        out["truth_gap"] = (out["truth_q90_6sigma"] - path_cap) if out["truth_q90_6sigma"] is not None else None
    return out, rp


def main() -> dict:
    from ai_trader.research.killmon import stopcap as KS

    from . import data as D

    pr = C.gate()
    st = D.bn_stream()
    C.log(f"[run] bn stream {len(st['symbols'])} symbols (premise {len(pr['bn']['symbols'])})")
    assert st["symbols"] == pr["bn"]["symbols"]
    prim, arms, same_path = {}, {}, {}
    for e in C.SEGS:
        c, rp = cell(st, e, "exit", C.FLOOR, with_truth=True)
        lo, hi = C.ERAS[e]
        ref = KS.replay_variant(st, lo, hi, "exit", C.FLOOR)["path"]
        same_path[e] = bool(len(ref) == len(rp["path"]) and all(abs(a["cap"] - b["cap"]) < 1e-12 and a["n_winners"] == b["n_winners"] for a, b in zip(ref, rp["path"], strict=True)))
        prim[e] = c
        C.log(f"[run] {e} primary: cap {c['cap']:.3f} [{c['q05']:.3f}, {c['q95']:.3f}] n {c['n']} days {c['days']} pass {c['pass']} contra {c['contra']}; "
              f"truth {c.get('truth_q90_6sigma')}; same_path {same_path[e]}")
        for how, fl in ARMS:
            a, _ = cell(st, e, how, fl)
            arms.setdefault(f"{how}|{fl}", {})[e] = a
            C.log(f"[run] {e} arm {how}|{fl}: cap {a['cap']:.3f} [{a['q05']:.3f}, {a['q95']:.3f}] n {a['n']}")
    vd = K.segment_verdicts(prim)
    arm_v = {k: K.segment_verdicts(v) for k, v in arms.items()}
    p_id = max(prim[e]["p_one_sided"] for e in C.IS_ERAS)
    n_f, n_p = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    res = {"id": "MEC-STOPCAP-BN", "symbols": st["symbols"], "primary": prim, "arms": arms, "verdict": vd, "arm_verdicts": arm_v, "same_path_as_killmon": same_path,
           "p_id_largest_IS": p_id, "holm": C.holm({"MEC-STOPCAP-BN": p_id})["MEC-STOPCAP-BN"], "n_FORECAST": n_f, "n_PROGRAM": n_p,
           "sidak_FORECAST": C.sidak(p_id, n_f), "sidak_PROGRAM": C.sidak(p_id, n_p), "ledger_family": C.ledger_family("DESKAUD"),
           "bybit_comparator": pr["rb1"]}
    C.save("res.json", res)
    C.log("[run] verdict", vd["llm_in_sample"], vd["clean_holdout"], "p_id", p_id)
    return res


if __name__ == "__main__":
    main()
