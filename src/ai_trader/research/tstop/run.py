"""MEC-TSTOP-TRUTH and MEC-TSTOP-TRUTH-BY: the registered statistics (refuse to start before D-TSTOP-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstop.run

Per cell (bn: E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026-07-01 .. 2026-12-28; by: IS 2024-07-01 .. 2026-07-01, HO ..
2026-12-29; by entry): winners = closed trades with net R > 0 plus the censoring rule's additions (core.cell_sample);
share = mean(hold_h > 72). Verdict (premise amendment 1): core.thr_verdict against the premise's design-null thresholds
(hi = max of the 30- / 90-day worlds' q95 at a true 0.5, lo = min q05), core.segment_verdicts (every IS cell passes -> IS
supports; any IS cell contradicts -> IS contradicts; HO supports iff IS supports and HO passes; HO contradicts iff HO
contradicts). p per cell = core.p_null against the world (30 or 90 days) giving the larger p; the id's IS p = the largest
IS cell p (bn) / the IS p (by); Holm over the two ids; Sidak at origin's ledger N (FORECAST, PROGRAM).
Descriptive, no verdict weight: the 30-day block bootstrap interval and the ideation's entry-day interval (miscalibrated,
premise); arms 24 h / 120 h; the time to 80 % of the final MFE (share > 72 h, quantiles); losers' holds; winners' hold
q50 / q75 / q90; the share of winners' net R earned after 72 h; censored trades excluded; the other stream stop (bn 3.96 /
by 4.0); STOPBN's own winner set (stopbn.core.era_replay final winners; bn only); the equal-weight IS pool (bn).
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import core as K


def stats(closed: list[dict], opened: list[dict], lo: int, hi: int, thr: dict, nulls: dict, seed: int, *, full: bool = True) -> dict:
    s = K.cell_sample(closed, opened, lo, hi)
    hold, ent = s["hold_h"], s["entry_ms"]
    share = float((hold > C.TS_H).mean()) if len(hold) else None
    v = K.thr_verdict(share, thr)
    ps = [K.p_null(share, nulls[f"w{w}|p{C.P0}"]) for w in (30, 90)]
    out = {"n": int(len(hold)), "closed_winners": s["n_closed_winners"], "open_added": s["n_open_added"], "open_excluded": s["n_open_excluded"],
           "losers": s["n_losers"], "entry_days": int(len(np.unique(ent // C.DAY))) if len(ent) else 0, "share_gt72": share, "hi": thr["hi"], "lo": thr["lo"],
           **v, "p_null": max(p for p in ps if p is not None) if share is not None else None}
    if not full or not len(hold):
        return out
    ind = (hold > C.TS_H).astype(float)
    out["boot30"] = K.boot_share(ind, ent, 30, seed=seed)
    out["boot1_miscalibrated"] = K.boot_share(ind, ent, 1, seed=seed + 1)
    out["share_gt"] = {str(int(h)): float((hold > h).mean()) for h in C.ARM_H}
    out["hold_q"] = K.quantiles(hold)
    w = s["winners"]
    t80 = np.asarray([t["t80_h"] for t in w if t.get("t80_h") is not None], float)
    out["t80"] = {"n": int(len(t80)), "share_gt72": float((t80 > C.TS_H).mean()) if len(t80) else None, **K.quantiles(t80)}
    lh = np.asarray([t["hold_h"] for t in s["losers"]], float)
    out["losers_hold"] = {"n": int(len(lh)), "share_gt72": float((lh > C.TS_H).mean()) if len(lh) else None, **K.quantiles(lh)}
    out["r_after_72_share"] = K.share_after_72(w)
    cw = np.asarray([t["hold_h"] for t in w], float)
    out["arm_censored_excluded"] = {"n": int(len(cw)), "share_gt72": float((cw > C.TS_H).mean()) if len(cw) else None}
    out["arm_censored_all_long"] = {"n": int(len(cw) + s["n_open"]), "share_gt72": float(((cw > C.TS_H).sum() + s["n_open"]) / (len(cw) + s["n_open"])) if (len(cw) + s["n_open"]) else None}
    return out


def _bn(pr: dict) -> dict:
    from ai_trader.research.stopbn import core as SK

    from . import data as D

    closed, opened, info = D.bn_trades()
    st = info.pop("stream")
    assert st["symbols"] == pr["bn"]["symbols"]
    nulls = C.load("premise_nulls.json")
    thr = pr["ps1d"]["thresholds"]
    cells = {e: stats(closed, opened, *C.BN_ERAS[e], thr[f"bn:{e}"], nulls[f"bn:{e}"], C.SEED + 100 + i) for i, e in enumerate(C.SEGS)}
    # arm: stream stop 3.96
    c2, o2 = [], []
    for s in st["symbols"]:
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, C.BY_K, D.BN_START, C.BN_END + 10 * C.DAY)
        c2 += [K.enrich(t, d) for t in tr]
        if op is not None:
            o2.append(K.enrich_open(op, d))
    arm_k = {e: stats(c2, o2, *C.BN_ERAS[e], thr[f"bn:{e}"], nulls[f"bn:{e}"], C.SEED + 200 + i, full=False) for i, e in enumerate(C.SEGS)}
    # arm: STOPBN's own winner set (era replay restarted flat per era, winners closed before the era's last Monday)
    arm_sb = {}
    for e in C.SEGS:
        lo, hi = C.BN_ERAS[e]
        w = SK.era_replay(st, lo, hi, "exit", 0.05)["final"]["winners"]
        h = np.asarray([(x["exit_ms"] - x["entry_ms"]) / C.H1 for x in w], float)
        arm_sb[e] = {"n": int(len(h)), "share_gt72": float((h > C.TS_H).mean()) if len(h) else None}
    pool = float(np.mean([cells[e]["share_gt72"] for e in C.IS_ERAS]))
    vd = K.segment_verdicts({e: {"pass": cells[e]["pass"], "contra": cells[e]["contra"]} for e in C.SEGS}, C.IS_ERAS, "HO")
    return {"cells": cells, "arm_k3.96": arm_k, "arm_stopbn_winners": arm_sb, "is_pool_equal_weight": pool, "verdict": vd,
            "p_IS": max(cells[e]["p_null"] for e in C.IS_ERAS), "n_closed": len(closed), "n_open": len(opened)}


def _by(pr: dict) -> dict:
    from . import data as D

    syms = D.by_universe()
    nulls = C.load("premise_nulls.json")
    thr = pr["ps1d"]["thresholds"]
    closed, opened, info = D.by_trades(syms, tag="run by")
    cells = {seg: stats(closed, opened, lo, hi, thr[f"by:{seg}"], nulls[f"by:{seg}"], C.SEED + 300 + i) for i, (seg, (lo, hi)) in enumerate(C.BY_SEGS.items())}
    vd = K.segment_verdicts({k: {"pass": cells[k]["pass"], "contra": cells[k]["contra"]} for k in cells}, ("IS",), "HO")
    return {"cells": cells, "verdict": vd, "p_IS": cells["IS"]["p_null"], "n_closed": len(closed), "n_open": len(opened), "errors": len(info["errors"])}


def _by_arm_k4() -> dict:
    """Arm: the Bybit-only stream walked with stop 4.0 (the written claim's stop for the primary)."""
    from ai_trader.research.captrue import data as CD

    from . import data as D

    nulls = C.load("premise_nulls.json")
    thr = C.load("premise.json")["ps1d"]["thresholds"]
    closed, opened = [], []
    for s in D.by_universe():
        try:
            st, _i, _c = CD.coin_stream(s)
        except Exception:  # noqa: BLE001
            continue
        if st is None:
            continue
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, C.BN_K, C.BY_SEGS["IS"][0], C.BY_END + 10 * C.DAY)
        closed += [K.enrich(t, d) for t in tr]
        if op is not None:
            opened.append(K.enrich_open(op, d))
    return {seg: stats(closed, opened, lo, hi, thr[f"by:{seg}"], nulls[f"by:{seg}"], C.SEED + 400 + i, full=False) for i, (seg, (lo, hi)) in enumerate(C.BY_SEGS.items())}


def main() -> dict:
    pr = C.gate()
    bn = _bn(pr)
    C.log("[run] bn", {e: (bn["cells"][e]["n"], bn["cells"][e]["share_gt72"], bn["cells"][e]["pass"], bn["cells"][e]["contra"]) for e in C.SEGS}, bn["verdict"]["llm_in_sample"],
          bn["verdict"]["clean_holdout"])
    C.save("res_bn.json", bn)
    by = _by(pr)
    C.log("[run] by", {k: (by["cells"][k]["n"], by["cells"][k]["share_gt72"], by["cells"][k]["pass"], by["cells"][k]["contra"]) for k in by["cells"]}, by["verdict"]["llm_in_sample"],
          by["verdict"]["clean_holdout"])
    by["arm_k4.0"] = _by_arm_k4()
    C.save("res_by.json", by)
    p = {"MEC-TSTOP-TRUTH": bn["p_IS"], "MEC-TSTOP-TRUTH-BY": by["p_IS"]}
    n_f, n_p = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    res = {"p_IS": p, "holm": C.holm(p), "n_FORECAST": n_f, "n_PROGRAM": n_p, "sidak_FORECAST": {k: C.sidak(v, n_f) for k, v in p.items()},
           "sidak_PROGRAM": {k: C.sidak(v, n_p) for k, v in p.items()}, "ledger_family": C.ledger_family("DESKAUD"),
           "verdict": {"MEC-TSTOP-TRUTH": bn["verdict"], "MEC-TSTOP-TRUTH-BY": by["verdict"]}}
    C.save("res.json", res)
    C.log("[run] final", res)
    return res


if __name__ == "__main__":
    main()
