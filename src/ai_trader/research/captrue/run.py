"""MEC-STOPTRUTH-BYNEW and OSA-STOPCAP-SHADOW (refuses to start before D-CAPTRUE-P passed, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.captrue.run truth | shadow | final

truth   Bybit-only coins (captrue.data.coins_panel, with_mae=True; the premise's coin list): per segment (IS 2024-07-01 ..
        2026-07-01, HO 2026-07-01 .. 2026-12-29, by entry) the 6-sigma truth walk's winners (net R > 0) -> core.truth_boot
        (q90, entry-day bootstrap B 2,000, seed SEED + segment index) -> core.truth_verdict / truth_segments. Arms (no verdict
        weight): the 5-sigma truth; coins listed < 365 days at entry; the overlap control (by1h coins in DESKXR's primary
        Binance set); a symbol-cluster bootstrap. Descriptive: winners' q90 per listing-age tercile, share of 6-sigma winners
        beyond 4 / 5 sigma.
shadow  common.SH_SEGS: Binance E1 / E2 / E3 restarted flat, HO = the E3 replay continued to 2026-12-28 and marked from
        2026-07-01 (stopbn.data.bn_stream); Bybit universe L IS 2022-01-01 .. 2026-07-01 flat, HO = the IS replay continued to
        2026-12-29 and marked from 2026-07-01 (killmon.stopcap.load_stream_per_symbol): as-coded path = stopbn.core.era_replay(.., 'exit', 0.05); target T =
        core.truth_target (STOPBN's truth); shadow path = core.shadow_replay (n0 50, bounds [3.5, 5.0]); core.contest (B 2,000,
        seed SEED + 10 + segment index); verdict core.contest_segments on the equal-weight IS / HO pools (core.pooled). Arms: n0
        25 / 100.
final   Holm over the two tested ids (IS p: truth = the bootstrap share outside the band on the worse side, (1 + #) / (B + 1);
        shadow = the IS pool's max(p_D1, p_D2)); Sidak at origin's ledger N (FORECAST, PROGRAM) -> res.json.
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import polars as pl

from . import common as C
from . import core as K


def _truth_cells(tr: pl.DataFrame, lst: dict, seed0: int, arms: bool = True) -> dict:
    out = {}
    for i, (seg, (lo, hi)) in enumerate(C.BY_SEGS.items()):
        t = tr.filter((pl.col("entry_ms") >= lo) & (pl.col("entry_ms") < hi)) if tr.height else tr
        w = t.filter(pl.col("net_r6").is_not_null() & (pl.col("net_r6") > 0))
        mae, ent = w["mae6"].to_numpy().astype(float), w["entry_ms"].to_numpy().astype(np.int64)
        b = K.truth_boot(mae, ent, seed=seed0 + i)
        cell = {**b, **K.truth_verdict(b), "units": int(w["symbol"].n_unique()) if w.height else 0,
                "p_outside": float((1 + round(max(b.get("p_gt_band_hi") or 0, b.get("p_lt_band_lo") or 0) * C.N_BOOT)) / (C.N_BOOT + 1)) if b.get("q05") is not None else None}
        if arms and w.height:
            cell["share_gt4"] = float((mae > 4.0).mean())
            cell["share_gt5"] = float((mae > 5.0).mean())
            w5 = t.filter(pl.col("net_r5").is_not_null() & (pl.col("net_r5") > 0))
            b5 = K.truth_boot(w5["mae5"].to_numpy().astype(float), w5["entry_ms"].to_numpy().astype(np.int64), seed=seed0 + 50 + i)
            cell["arm_truth5"] = {**{k: b5[k] for k in ("q90", "n", "days", "q05", "q95")}, **K.truth_verdict(b5)}
            lt = np.asarray([lst.get(s) or -1 for s in w["symbol"].to_list()], np.int64)
            age = np.where(lt > 0, (ent - lt) / C.DAY, np.inf)
            yg = age < C.AGE_YOUNG_D
            by = K.truth_boot(mae[yg], ent[yg], seed=seed0 + 60 + i)
            cell["arm_young"] = {**{k: by[k] for k in ("q90", "n", "days", "q05", "q95")}, **K.truth_verdict(by)} if by.get("q05") is not None else {"n": int(yg.sum())}
            fin = np.isfinite(age)
            if fin.sum() >= 30:
                cuts = np.quantile(age[fin], [1 / 3, 2 / 3])
                cell["age_terciles"] = {f"t{j}": {"age_days_range": [float(x) for x in rng_], "q90": float(np.quantile(mae[fin][m], 0.9)) if m.sum() >= 10 else None,
                                                  "n": int(m.sum())}
                                        for j, (m, rng_) in enumerate(((age[fin] <= cuts[0], (age[fin].min(), cuts[0])),
                                                                       ((age[fin] > cuts[0]) & (age[fin] <= cuts[1]), (cuts[0], cuts[1])),
                                                                       (age[fin] > cuts[1], (cuts[1], age[fin].max())))))}
            cell["age_unknown_n"] = int((~fin).sum())
            # symbol-cluster bootstrap (arm)
            syms = w["symbol"].to_numpy()
            us, inv = np.unique(syms, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            g = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
            rng = np.random.default_rng(seed0 + 70 + i)
            qs = np.array([np.quantile(mae[np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])], 0.9) for _ in range(C.N_BOOT)])
            cell["arm_symbol_boot"] = {"q05": float(np.quantile(qs, 0.05)), "q95": float(np.quantile(qs, 0.95)), "units": int(len(us))}
        out[seg] = cell
    return out


def truth() -> dict:
    from . import data as D

    pr = C.gate()
    b = C.load("premise_b.json")
    new, ov = b["new"], b["overlap"]
    tr, info = D.coins_panel(new, with_mae=True, tag="truth new")
    lst = {s: v for s, v in b["listing_ms"].items()}
    cells = _truth_cells(tr, lst, C.SEED)
    vd = K.truth_segments(cells)
    n_check = {seg: cells[seg]["n"] == pr["by"]["counts"][seg]["winners6"] for seg in C.BY_SEGS}
    for seg, c in cells.items():
        C.log(f"[truth] new {seg}: q90 {c['q90']:.3f} [{c['q05']:.3f}, {c['q95']:.3f}] n {c['n']} days {c['days']} units {c['units']} pass {c['pass']} contra {c['contra']}")
    del tr
    gc.collect()
    tro, _ = D.coins_panel(ov, with_mae=True, tag="truth overlap")
    cells_o = _truth_cells(tro, {}, C.SEED + 100, arms=False)
    for seg, c in cells_o.items():
        C.log(f"[truth] overlap {seg}: q90 {c['q90']:.3f} [{c['q05']:.3f}, {c['q95']:.3f}] n {c['n']}")
    del tro
    gc.collect()
    res = {"id": "MEC-STOPTRUTH-BYNEW", "cells": cells, "verdict": vd, "overlap_control": cells_o, "winner_counts_equal_premise": n_check,
           "errors": {s: i["error"] for s, i in info.items() if "error" in i}}
    C.save("res_truth.json", res)
    C.log("[truth] verdict", vd)
    return res


def _shadow_seg(st: dict, key: str, lo: int, hi: int, idx: int, mark_from: int | None = None) -> dict:
    from ai_trader.research.stopbn import core as SK

    m0 = lo if mark_from is None else mark_from
    rp = SK.era_replay(st, lo, hi, "exit", C.FLOOR_CODED)
    tgt = K.truth_target(st, rp, m0)
    keep = [j for j, p in enumerate(rp["path"]) if p["monday_ms"] >= m0]
    coded = np.asarray([rp["path"][j]["cap"] for j in keep], float)
    out = {"segment": key, "replay": [C.iso(lo), C.iso(hi)], "marks_from": C.iso(m0), "T": tgt["T"], "T_n": tgt["n"], "coded_end": float(coded[-1]),
           "coded_mean": float(coded.mean()), "weeks": int(len(coded))}
    for n0 in (C.SH_N0, *C.SH_N0_ARMS):
        sh = K.shadow_replay(st, lo, hi, n0=n0)
        assert [p["monday_ms"] for p in sh["path"]] == [p["monday_ms"] for p in rp["path"]]
        sp = [sh["path"][j] for j in keep]
        s = np.asarray([p["cap"] for p in sp], float)
        r = K.contest(s, coded, tgt["T"], tgt["entry_ms"], tgt["mae6"], seed=C.SEED + 10 + idx, draws=True)
        r |= {"shadow_end": float(s[-1]), "shadow_mean": float(s.mean()), "shadow_min": float(s.min()), "shadow_max": float(s.max()),
              "n_shadow_end": sp[-1]["n_shadow"],
              "path": [{"monday": C.iso(p["monday_ms"]), "shadow": p["cap"], "n": p["n_shadow"], "coded": float(coded[j])} for j, p in enumerate(sp)][:: max(1, len(s) // 26)]}
        out["primary" if n0 == C.SH_N0 else f"arm_n0_{n0}"] = r
        C.log(f"[shadow] {key} n0 {n0}: T {tgt['T']:.3f} err shadow {r['err_shadow']:.3f} coded {r['err_coded']:.3f} pinned {r['err_pinned4']:.3f}; "
              f"d1 {r['d1']:.3f} [{r['d1_q05']:.3f}, {r['d1_q95']:.3f}] d2 {r['d2']:.3f} [{r['d2_q05']:.3f}, {r['d2_q95']:.3f}] pass {r['pass']} contra {r['contra']}")
    return out


def shadow() -> dict:
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.research.stopbn import data as SD

    C.gate()
    cells = {}
    keys = list(C.SH_SEGS)
    for stream in ("bn", "byL"):
        st = SD.bn_stream() if stream == "bn" else KS.load_stream_per_symbol()
        for key in keys:
            sname, lo, hi, m0 = C.SH_SEGS[key]
            if sname == stream:
                cells[key] = _shadow_seg(st, key, lo, hi, keys.index(key), m0)
        del st
        gc.collect()
    pools, verds = {}, {}
    arms = ("primary", *(f"arm_n0_{n}" for n in C.SH_N0_ARMS))
    for a in arms:
        sub = {k: v[a] for k, v in cells.items()}
        pools[a] = {"IS": K.pooled(sub, C.SH_IS), "HO": K.pooled(sub, C.SH_HO)}
        verds[a] = K.contest_segments(sub, pools[a]["IS"], pools[a]["HO"])
        verds[a]["every_segment_rule_IS"] = "supports" if all(sub[k]["pass"] for k in C.SH_IS) else "not"
        pi, ph = pools[a]["IS"], pools[a]["HO"]
        C.log(f"[shadow] {a} pools IS D1 {pi['D1']:.3f} [{pi['D1_q05']:.3f}, {pi['D1_q95']:.3f}] D2 {pi['D2']:.3f} [{pi['D2_q05']:.3f}, {pi['D2_q95']:.3f}]; "
              f"HO D1 {ph['D1']:.3f} [{ph['D1_q05']:.3f}, {ph['D1_q95']:.3f}] D2 {ph['D2']:.3f} [{ph['D2_q05']:.3f}, {ph['D2_q95']:.3f}] -> {verds[a]}")
    for v in cells.values():
        for a in arms:
            v[a].pop("_d1", None)
            v[a].pop("_d2", None)
    vd = verds["primary"]
    arm_v = {a: verds[a] for a in arms if a != "primary"}
    res = {"id": "OSA-STOPCAP-SHADOW", "cells": cells, "pools": pools, "verdict": vd, "arm_verdicts": arm_v}
    C.save("res_shadow.json", res)
    C.log("[shadow] verdict", vd, "arms", arm_v)
    return res


def final() -> dict:
    t, s = C.load("res_truth.json"), C.load("res_shadow.json")
    p_t = t["cells"]["IS"]["p_outside"]
    p_s = max(s["pools"]["primary"]["IS"]["p_D1"], s["pools"]["primary"]["IS"]["p_D2"])
    ps = {"MEC-STOPTRUTH-BYNEW": p_t, "OSA-STOPCAP-SHADOW": p_s}
    n_f, n_p = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    res = {"p_IS": ps, "holm": C.holm(ps), "n_FORECAST": n_f, "n_PROGRAM": n_p, "sidak_FORECAST": {k: C.sidak(v, n_f) for k, v in ps.items()},
           "sidak_PROGRAM": {k: C.sidak(v, n_p) for k, v in ps.items()}, "ledger_family": C.ledger_family("DESKAUD"),
           "verdicts": {"MEC-STOPTRUTH-BYNEW": t["verdict"], "OSA-STOPCAP-SHADOW": s["verdict"]}}
    C.save("res.json", res)
    C.log("[final]", res)
    return res


if __name__ == "__main__":
    for step in sys.argv[1:] or ["truth", "shadow", "final"]:
        {"truth": truth, "shadow": shadow, "final": final}[step]()
