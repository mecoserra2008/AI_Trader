"""D-SPRT-STUD: does a studentized sequential statistic hold its false-kill rate across eras?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name killscale --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.stud run [sleeve]
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.stud summarise

Design (D-SPRT-XREG's): KILLMON's pooled day-bootstrap sequences (seed [20261231, j], B 1,000) and KILLFUT's era sequences
(era A 2020-04 .. 2023-06, era B 2023-07 .. 2026-06; seed [KILLFUT SEED + 500, sleeve, era, j], B 1,000), m in {+0.10, 0, -0.10,
-0.30}, horizon = the 1,000th trade. On every path, seqs.path_stats: Z(d) = S(d) / (s_u sqrt(N(d) deff_u)) with s, deff from the
path's own closed trades (expanding, >= 50; arm trailing 365 days), re-estimated weekly; arm Y(d) = S(d) / (s_u sqrt(deff_u)).
Boundary b at 10 % false kills (m +0.10) on the pooled / era A / era B paths; read on every pool. RB-1 inside the run: max(-S)
equals seq_summary.npz (pooled) and the era c equals D-SPRT-XREG's c_own exactly (refuses otherwise).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from . import common as C
from . import seqs as Q

SHIFTS = (0.10, 0.0, -0.10, -0.30)
STATS = ("Z_exp", "Z_trail", "Y_exp", "Y_trail")
POOLS = ("pooled", "A", "B")
SCALE_ERR = (0.75, 0.80, 0.90, 1.10, 1.25)


def _labels():
    return [("m_" + f"{m:+.2f}", m) for m in SHIFTS]


def run_sleeve(sleeve: str, n_seq: int = 1000) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K
    from ai_trader.research.killfut import common as KFC
    from ai_trader.research.killfut import sprt as KFS
    from ai_trader.research.killmon import cohort as KC

    trades, offs, vals = Q.sleeve_inputs(sleeve)
    z = np.load(C.R / "killmon" / "seq_summary.npz")
    xreg = C.load_json(C.R / "killfut" / "D-SPRT-XREG.json")["sleeves"][sleeve]
    si = KC.SLEEVES.index(sleeve)
    out = {"sleeve": sleeve, "pools": {}, "rb": {}}
    packs = {}
    S = K.DaySampler(trades, TS.MIN_BLOCK_DAYS)
    for j, (lab, m) in enumerate(_labels()):
        t0 = time.time()
        rows, short = Q.sequences_ext(S, offs, vals, m, n_seq, [K.SEED, j])
        p = Q.pack(rows)
        if n_seq == K.B_SEQ:
            ref = z[f"{sleeve}|{lab}|max_negS"].astype(np.float32)
            dmax = float(np.max(np.abs(p["max_negS"].astype(np.float32) - ref)))
            out["rb"][f"pooled|{lab}"] = {"max_abs_diff": dmax, "equal": dmax == 0.0}
            if dmax != 0.0:
                raise SystemExit(f"RB-1 failed: pooled {sleeve} {lab} max(-S) differs by {dmax}")
        packs[("pooled", lab)] = p
        C.log(f"[stud] {sleeve} pooled {lab}: {len(rows)} paths ({short} short) {time.time() - t0:.0f}s")
    for ei, (era, (lo, hi)) in enumerate(KFS.ERAS.items()):
        Se, o2, v2, sub = KFS.era_sampler(trades, offs, vals, lo, hi)
        for j, (lab, m) in enumerate(_labels()):
            t0 = time.time()
            rows, short = Q.sequences_ext(Se, o2, v2, m, n_seq, [KFC.SEED + 500, si, ei, j])
            p = Q.pack(rows)
            packs[(era[0], lab)] = p
            C.log(f"[stud] {sleeve} era {era[0]} {lab}: {len(rows)} paths ({short} short) {time.time() - t0:.0f}s")
        if n_seq == 1000:
            c = float(np.quantile(packs[(era[0], "m_+0.10")]["max_negS"].astype(np.float32).astype(np.float64), 0.9))
            cref = xreg["c_own"][era]
            out["rb"][f"era_{era[0]}_c"] = {"c": c, "c_ref": cref, "equal": abs(c - cref) < 1e-9}
            if abs(c - cref) >= 1e-9:
                raise SystemExit(f"RB-1 failed: era {era[0]} c {c} vs {cref}")
    np.savez_compressed(C.guard(C.OUT / f"stud_paths_{sleeve}.npz"), **{f"{pool}|{lab}|{k}": v for (pool, lab), p in packs.items() for k, v in p.items()})
    C.save(f"stud_rb_{sleeve}.json", out)
    return out


def _load(sleeve: str) -> dict:
    z = np.load(C.OUT / f"stud_paths_{sleeve}.npz")
    return {tuple(k.split("|")): z[k] for k in z.files}


def summarise() -> dict:
    from ai_trader.research.killmon import cohort as KC

    out = {"id": "D-SPRT-STUD", "check_days": list(Q.CHECK_DAYS) + ["horizon"], "sleeves": {}}
    xreg_all = C.load_json(C.R / "killfut" / "D-SPRT-XREG.json")["sleeves"]
    for sleeve in KC.SLEEVES:
        P = _load(sleeve)
        rb = C.load(f"stud_rb_{sleeve}.json")["rb"]
        res = {"rb": rb, "stats": {}, "context": {}}
        for pool in POOLS:
            p = {k[2]: v for k, v in P.items() if k[0] == pool and k[1] == "m_+0.10"}
            res["context"][pool] = {"median_horizon_days": float(np.median(p["d_h"])), "median_s_end_exp": float(np.nanmedian(p["s_end_exp"])),
                                    "median_deff_end_exp": float(np.nanmedian(p["deff_end_exp"])), "median_N_end": float(np.median(p["N_end"]))}
        for st in STATS:
            b = {pool: Q.calib(P[(pool, "m_+0.10", st)][:, -1]) for pool in POOLS}
            cells = {}
            for cal in POOLS:
                for rd in POOLS:
                    cell = {"b": b[cal]}
                    for lab, _m in _labels():
                        mv = P[(rd, lab, st)]
                        cell[f"P_kill_{lab}"] = Q.p_kill(mv[:, -1], b[cal])
                        cell[f"P_kill_365d_{lab}"] = Q.p_kill(mv[:, 1], b[cal])
                        cell[f"P_kill_181d_{lab}"] = Q.p_kill(mv[:, 0], b[cal])
                    cells[f"{cal}->{rd}"] = cell
            err = {}
            for f in SCALE_ERR:
                err[f"scale_x{f:.2f}"] = {f"pooled->pooled_{lab}": Q.p_kill(P[("pooled", lab, st)][:, -1], b["pooled"] * f) for lab in ("m_+0.10", "m_-0.30")}
                err[f"scale_x{f:.2f}"].update({f"pooled->B_{lab}": Q.p_kill(P[("B", lab, st)][:, -1], b["pooled"] * f) for lab in ("m_+0.10", "m_-0.30")})
            res["stats"][st] = {"b": b, "b_ratio_A_over_B": b["A"] / b["B"], "cells": cells, "scale_error_map": err}
        # the fixed-c SPRT on the same paths (D-SPRT-XREG's cells, recomputed from max(-S) for the side-by-side table)
        c = {pool: float(np.quantile(P[(pool, "m_+0.10", "max_negS")].astype(np.float32).astype(np.float64), 0.9)) for pool in POOLS}
        fx = {}
        for cal in POOLS:
            for rd in POOLS:
                fx[f"{cal}->{rd}"] = {"c": c[cal], **{f"P_kill_{lab}": float(np.mean(P[(rd, lab, "max_negS")] >= c[cal])) for lab, _ in _labels()}}
        res["fixed_c"] = {"c": c, "c_ratio_A_over_B": c["A"] / c["B"], "cells": fx, "xreg_c_own": xreg_all[sleeve]["c_own"]}
        out["sleeves"][sleeve] = res
    out["result"] = "descriptive"
    C.save("D-SPRT-STUD.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        from ai_trader.research.killmon import cohort as KC

        for s in (sys.argv[2:] or KC.SLEEVES):
            run_sleeve(s)
    elif cmd == "summarise":
        summarise()
