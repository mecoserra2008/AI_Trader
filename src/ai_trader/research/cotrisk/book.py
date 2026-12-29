"""COTRISK H-COTR-5 / -5s (block COTR, registered f54827f): the crowding-aware cap on the V11 futures sleeve inside Book
v1c, run only if D-COTR-G opened (H-COTR-1, -3 or -4 IS supports).

Cap: in futtail.engine.simulate's scale hook, each market with a COT code whose latest usable report (release date < the
session date; stale > 16 weeks = missing) has |z| >= thr and sign(z) = sign(target) has its target scaled by 0.5. Judged
by FUT-TAIL's TRADE-OFF RULE (futtail.common.tradeoff through futtail.stage1.evaluate) with the section-3a walk-forward
gate, P-UNI (timing-matched uniform cut), P-RAND (z matrix shifted in time by one common offset >= 252 sessions, 200
engine runs) and the plain mean-matched cut; DSR at ledger.n_trials('TREND_OVERLAY') + K_COTR.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name cotrisk -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.book        # -> data/research/cotrisk/book.json
"""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.cotrisk import common as C
from ai_trader.research.cotrisk import v11 as V

THR, SCALE, N_RAND, MIN_SHIFT = 1.5, 0.5, 200, 252
NEIGHBOURS = (1.0, 2.0)


def session_z(pre) -> np.ndarray:
    return V.usable_z(V.cot_z_table(), pre.names, pre.dates)


def cap_fn(pre, Z: np.ndarray, thr: float = THR, scale: float = SCALE):
    """scale_fn(t, u) -> (per-market multipliers, phi_t = ex-ante risk ratio of the capped vs uncapped target units)."""
    iu, ju = pre.iu, pre.ju

    def quad(v: np.ndarray, t: int) -> float:
        cr = np.where(np.isfinite(pre.corr[t]), pre.corr[t], 1.0)
        return float((v * v).sum() + 2.0 * (v[iu] * v[ju] * cr).sum())

    def fn(t: int, u: np.ndarray):
        z = Z[t]
        flag = np.isfinite(z) & (np.abs(z) >= thr) & (np.sign(z) == np.sign(u)) & (u != 0)
        s = np.where(flag, scale, 1.0)
        if not flag.any():
            return s, 1.0
        den = quad(u, t)
        num = quad(s * u, t)
        return s, (math.sqrt(num / den) if den > 0 else 1.0)

    return fn


def flag_stats(pre, off, Z: np.ndarray, thr: float = THR) -> dict:
    N = off["N"]
    held = N != 0
    fl = np.isfinite(Z) & (np.abs(Z) >= thr) & (np.sign(Z) == np.sign(N)) & held
    isd = (pre.dates >= pd.Timestamp("2005-01-04")) & (pre.dates < C.CUT)
    cot = np.isfinite(Z)
    return {"share_held_cot_positions_flagged_IS": float(fl[isd].sum() / max((held & cot)[isd].sum(), 1)),
            "mean_flagged_markets_IS": float(fl[isd].sum(axis=1).mean()), "share_sessions_any_flag_IS": float((fl[isd].sum(axis=1) > 0).mean())}


def run() -> dict:
    from ai_trader.research import ledger as L
    from ai_trader.research.futtail import common as FC
    from ai_trader.research.futtail import engine as EN
    from ai_trader.research.futtail import stage1 as S1

    t0 = time.time()
    panel = json.loads(C.out("panel.json").read_text(encoding="utf-8"))
    v11r = json.loads(C.out("v11.json").read_text(encoding="utf-8"))
    bw = json.loads(C.out("badweeks.json").read_text(encoding="utf-8"))
    g1 = C.seg_verdict(panel["H-COTR-1"]["IS"]["beta_c"], panel["H-COTR-1"]["IS"]["p_gt0"], panel["H-COTR-1"]["IS"]["p_lt0"])
    sec = {"H-COTR-1o": panel["H-COTR-1o"]["IS"]["p_gt0"], "H-COTR-1a": panel["H-COTR-1a"]["IS"]["p_gt0"],
           "H-COTR-2": v11r["H-COTR-2"]["IS"]["p_lt0_holm2"][v11r["H-COTR-2"]["best"]], "H-COTR-3": v11r["H-COTR-3"]["IS"]["p_gt0"],
           "H-COTR-4": bw["H-COTR-4"]["IS"]["p_gt0"]}
    hs = C.holm(sec)
    g3 = "supports" if (v11r["H-COTR-3"]["IS"]["coef_a"] > 0 and hs["H-COTR-3"] < 0.05) else "no"
    g4 = "supports" if (bw["H-COTR-4"]["IS"]["diff"] > 0 and hs["H-COTR-4"] < 0.05) else "no"
    gate = {"H-COTR-1_IS": g1, "H-COTR-3_IS": g3, "H-COTR-4_IS": g4, "open": bool(g1 == "supports" or g3 == "supports" or g4 == "supports")}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "D-COTR-G": gate, "holm_secondaries": hs}
    print("gate", gate, flush=True)
    if not gate["open"]:
        res["note"] = "D-COTR-G closed: COTR-5 not run (registered rule)."
        C.out("book.json").write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8")
        return res
    ctx = S1.Ctx()
    pre = ctx.pre
    Z = session_z(pre)
    rng = np.random.default_rng(C.SEED)
    res["flags"] = flag_stats(pre, ctx.off, Z)
    tr = time.time()
    r = EN.simulate(pre, scale_fn=cap_fn(pre, Z))
    print("one capped run", round(time.time() - tr, 1), flush=True)
    cand, phi = r["net"], r["phi"]
    uni = EN.simulate(pre, phi=phi)["net"]
    act = S1.gate_years(cand, ctx.v11)
    wf_b = ctx.book(S1.splice(cand, ctx.v11, act))
    uni_b = ctx.book(S1.splice(uni, ctx.v11, act))
    al_b = ctx.book(cand)
    rand_s, rand_b = [], []
    T = len(pre.dates)
    for i in range(N_RAND):
        sh = int(rng.integers(MIN_SHIFT, T - MIN_SHIFT))
        rr = EN.simulate(pre, scale_fn=cap_fn(pre, np.roll(Z, sh, axis=0)))["net"]
        rand_s.append(rr)
        rand_b.append(ctx.book(S1.splice(rr, ctx.v11, act)))
        if i % 20 == 0:
            print("rand", i, round(time.time() - t0), flush=True)
    ev = S1.evaluate(ctx, "COTR5", cand, uni, rand_s, wf_b, uni_b, rand_b)
    isd = (pre.dates >= FC.S_IS0) & (pre.dates <= FC.S_IS1)
    extra_cost = float(r["cost"][isd].sum() - ctx.off["cost"][isd].sum())
    res["H-COTR-5s"] = ev["S"]
    res["H-COTR-5"] = ev["B"]
    res["info"] = {"gate_years": {str(k): v for k, v in act.items()}, "phi_IS_mean": float(phi[isd].mean()),
                   "traded_notional_ratio_IS": float(r["traded_notional"][isd].sum() / ctx.off["traded_notional"][isd].sum()),
                   "cost_ratio_IS": float(r["cost"][isd].sum() / ctx.off["cost"][isd].sum()), "extra_cost_IS_nav_units": extra_cost,
                   "always_on_book": {k: v for k, v in zip(("IS", "HO"), ctx.compare(al_b, ctx.v1c, "B"))},
                   "sleeve_per_year_dSR": {str(y): FC.sharpe(cand.loc[str(y)]) - FC.sharpe(ctx.v11.loc[str(y)]) for y in range(2005, 2027)}}
    # neighbourhood (reported, never selected)
    books = {"COTR5": wf_b}
    nb = {}
    for thr in NEIGHBOURS:
        c2 = EN.simulate(pre, scale_fn=cap_fn(pre, Z, thr=thr))["net"]
        a2 = S1.gate_years(c2, ctx.v11)
        b2 = ctx.book(S1.splice(c2, ctx.v11, a2))
        s_is, s_ho = ctx.compare(c2, ctx.v11, "S")
        b_is, b_ho = ctx.compare(b2, ctx.v1c, "B")
        nb[f"thr{thr}"] = {"sleeve": {"IS": {k: s_is[k] for k in ("dSR", "dES5", "dMDD", "p_sr_le0", "p_es_ge0")}, "HO": {k: s_ho[k] for k in ("dSR", "dES5")}},
                           "book_wf": {"IS": {k: b_is[k] for k in ("dSR", "dES5", "dMDD", "p_sr_le0", "p_es_ge0")}, "HO": {k: b_ho[k] for k in ("dSR", "dES5")}},
                           "gate_years": {str(a): v for a, v in a2.items()}}
        books[f"thr{thr}"] = b2
    res["neighbourhood"] = nb
    n_to = L.n_trials("TREND_OVERLAY")
    res["N"] = {"TREND_OVERLAY": n_to, "K_COTR": C.K_COTR, "used": n_to + C.K_COTR}
    srs = [FC.sharpe(S1.seg(b.reindex(ctx.v1c.index), FC.B_IS0, FC.B_IS1) - S1.seg(ctx.v1c, FC.B_IS0, FC.B_IS1), 365.0) for b in books.values()]
    res["dsr_book_increment"] = S1.dsr_inc(wf_b, ctx.v1c, srs, res["N"]["used"])
    pd.DataFrame({k: v.reindex(ctx.v1c.index) for k, v in books.items()} | {"v1c": ctx.v1c}).to_parquet(C.out("books.parquet"))
    pd.DataFrame({"cand": cand, "uni": uni, "v11": ctx.v11}).to_parquet(C.out("sleeves.parquet"))
    res["compute_s"] = round(time.time() - t0)
    C.out("book.json").write_text(json.dumps(C.jsonable(res), indent=1, default=float), encoding="utf-8")
    print("done", res["compute_s"], flush=True)
    return res


if __name__ == "__main__":
    run()
