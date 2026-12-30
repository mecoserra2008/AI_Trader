"""D-SPRT-XREG: does KILLMON's SPRT calibration (D-KILL-SEQ) hold across eras?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name killfut --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.sprt rb      # RB-1
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.sprt run     # -> D-SPRT-XREG.json

RB-1: KILLMON's SPRT paths are rebuilt with killmon.cohort's own pieces (deskfix9.kill.DaySampler, seed 20261231, the same
draw loop and short-draw redraws, killmon.cohort.Draw and seq_path, the horizon = the day the 1,000th trade is entered):
every path's max(-S) equals seq_summary.npz to float32 and c = 249.53 / 206.36 R is reproduced.
Eras: DaySampler on the sleeve's trades (closed by FORWARD_START, KILLMON's marks) with entry in era A 2020-04-01 ..
2023-06-30 or era B 2023-07-01 .. 2026-06-30 only (R de-meaned within the era, shifted to m; block = the era's p90 holding
time or MIN_BLOCK_DAYS). c is set on one era's m = +0.10 paths (90th percentile of max(-S), P(false kill) = 0.10 in that
era) and the operating characteristics are read on the other era's paths at m in {+0.10, 0, -0.10, -0.30}, and the reverse;
the own-era c is reported beside it. B 1,000 per (sleeve, era, m).
"""

from __future__ import annotations

import math
import sys
import time
from datetime import UTC, datetime

import numpy as np

from . import common as C

ERAS = {"A_2020-04..2023-06": (datetime(2020, 4, 1, tzinfo=UTC), datetime(2023, 7, 1, tzinfo=UTC)),
        "B_2023-07..2026-06": (datetime(2023, 7, 1, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC))}
SHIFTS = (0.10, 0.0, -0.10, -0.30)
B_ERA = 1000
SEED_ERA = C.SEED + 500


def sequences(S, offs, vals, m, n_seq: int, seed_pair, k: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """max(-S(d)) per path, the day of the minimum, the horizon (days), using killmon.cohort's Draw / seq_path and
    deskfix9.kill.simulate's draw loop (short draws redrawn)."""
    from ai_trader.research.killmon import cohort as KC

    n_days = int(math.ceil(1.6 * k / S.rate)) + 30
    rng = np.random.default_rng(seed_pair)
    mx, am, hz, short = [], [], [], 0
    while len(mx) < n_seq:
        need = n_seq - len(mx)
        draws = S.day_draws(n_days, need, rng)
        for days in draws:
            if S.sequence(days, m, k) is None:
                short += 1
                continue
            D = KC.Draw(S, days, m, offs, vals)
            eo = D.entry_order
            t_h = int(D.ent[eo[min(999, D.n - 1)]])
            d_h = int(t_h // C.DAY_MS) + 1
            p = KC.seq_path(D, d_h)
            mx.append(float(np.max(-p)))
            am.append(int(np.argmin(p)) + 1)
            hz.append(d_h)
    return np.asarray(mx, np.float32), np.asarray(am), np.asarray(hz), short


def rb1() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K
    from ai_trader.research.killmon import cohort as KC

    ref = C.load_json(C.R / "killmon" / "D-KILL-COHORT_SEQ.json")
    z = np.load(C.R / "killmon" / "seq_summary.npz")
    d = KC.er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    out = {"sleeves": {}}
    ok_all = True
    for sleeve in KC.SLEEVES:
        trades = K.sleeve_trades(d, sleeve, fs)
        S = K.DaySampler(trades, TS.MIN_BLOCK_DAYS)
        offs, vals = KC.load_marks(sleeve)
        keys = [("m_" + f"{m:+.2f}", m) for m in K.SHIFTS] + [("unshifted", None)]
        res = {}
        mx_cal = None
        for j, (lab, m) in enumerate(keys):
            t0 = time.time()
            mx, _am, _hz, short = sequences(S, offs, vals, m, K.B_SEQ, [K.SEED, j])
            refmx = z[f"{sleeve}|{lab}|max_negS"].astype(np.float32)
            dmax = float(np.max(np.abs(mx - refmx)))
            if j == 0:
                mx_cal = mx
            res[lab] = {"max_abs_diff_max_negS": dmax, "short": short, "equal": dmax == 0.0}
            C.log(f"[rb] {sleeve} {lab}: max |diff| {dmax} ({time.time() - t0:.0f}s)")
        c = float(np.quantile(mx_cal.astype(np.float64), 0.9))         # float64 as killmon.cohort.sprt_c (float32 quantiles differ by ~1e-6)
        cref = ref["seq"][sleeve]["sprt_c"]
        for lab in res:
            mx = z[f"{sleeve}|{lab}|max_negS"].astype(np.float32)
            res[lab]["P_kill_rebuilt"] = float(np.mean(mx >= c))
            res[lab]["P_kill_ref"] = ref["seq"][sleeve]["by_m"][lab]["sprt"]["P_kill"]
        ok = all(v["equal"] for v in res.values()) and abs(c - cref) < 1e-6 and all(v["P_kill_rebuilt"] == v["P_kill_ref"] for v in res.values())
        ok_all &= ok
        out["sleeves"][sleeve] = {"c_rebuilt": c, "c_ref": cref, "cells": res, "ok": ok}
    out["ok"] = bool(ok_all)
    C.save("D-SPRT-XREG_rb1.json", out)
    return out


def era_sampler(trades: list[dict], offs: np.ndarray, vals: np.ndarray, lo: datetime, hi: datetime):
    """DaySampler on the trades entered in [lo, hi) and the matching slice of KILLMON's marks (same order)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K

    a, b = C.ms(lo), C.ms(hi)
    keep = [i for i, t in enumerate(trades) if a <= t["entry_ms"] < b]
    sub = [trades[i] for i in keep]
    lens = np.array([offs[i + 1] - offs[i] for i in keep], np.int64)
    o2 = np.r_[0, np.cumsum(lens)]
    v2 = np.concatenate([vals[offs[i]:offs[i + 1]] for i in keep])
    return K.DaySampler(sub, TS.MIN_BLOCK_DAYS), o2, v2, sub


def run() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K
    from ai_trader.research.killmon import cohort as KC

    rb = C.load("D-SPRT-XREG_rb1.json")
    if not rb.get("ok"):
        raise SystemExit("D-SPRT-XREG: RB-1 has not passed (run `rb` first)")
    d = KC.er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    out = {"id": "D-SPRT-XREG", "rb1_ok": True, "eras": {k: [v[0].date().isoformat(), v[1].date().isoformat()] for k, v in ERAS.items()}, "sleeves": {}}
    for si, sleeve in enumerate(KC.SLEEVES):
        trades = K.sleeve_trades(d, sleeve, fs)
        offs, vals = KC.load_marks(sleeve)
        mxs, info = {}, {}
        for ei, (era, (lo, hi)) in enumerate(ERAS.items()):
            S, o2, v2, sub = era_sampler(trades, offs, vals, lo, hi)
            info[era] = {"trades": len(sub), "days": S.nd, "rate_per_day": S.rate, "block_days": S.block, "era_mean_R": S.mean,
                         "sd_R": float(np.std(S.r, ddof=1))}
            for j, m in enumerate(SHIFTS):
                t0 = time.time()
                mx, am, hz, short = sequences(S, o2, v2, m, B_ERA, [SEED_ERA, si, ei, j])
                mxs[(era, m)] = mx
                info[era][f"m_{m:+.2f}"] = {"short": short, "median_horizon_days": float(np.median(hz)), "median_argmin_day": float(np.median(am))}
                C.log(f"[xreg] {sleeve} {era} m {m:+.2f}: {len(mx)} paths ({short} short), horizon {np.median(hz):.0f} d ({time.time() - t0:.0f}s)")
            C.save("D-SPRT-XREG.json", {**out, "partial": {sleeve: info}})
        eras = list(ERAS)
        cs = {e: float(np.quantile(mxs[(e, 0.10)].astype(np.float64), 0.9)) for e in eras}
        cells = {}
        for cal in eras:
            for rd in eras:
                c = cs[cal]
                cells[f"cal_{cal[0]}|read_{rd[0]}"] = {"c": c, **{f"P_kill_m{m:+.2f}": float(np.mean(mxs[(rd, m)] >= c)) for m in SHIFTS}}
        # KILLMON's full-sample c applied to each era
        c_km = rb["sleeves"][sleeve]["c_rebuilt"]
        for rd in eras:
            cells[f"cal_KILLMON_full|read_{rd[0]}"] = {"c": c_km, **{f"P_kill_m{m:+.2f}": float(np.mean(mxs[(rd, m)] >= c_km)) for m in SHIFTS}}
        drift = {"false_kill_+0.10_cross_minus_own": {f"read_{rd[0]}": cells[f"cal_{o[0]}|read_{rd[0]}"]["P_kill_m+0.10"] - 0.10 for rd, o in ((eras[0], eras[1]), (eras[1], eras[0]))},
                 "power_-0.30_cross_minus_own": {f"read_{rd[0]}": cells[f"cal_{o[0]}|read_{rd[0]}"]["P_kill_m-0.30"] - cells[f"cal_{rd[0]}|read_{rd[0]}"]["P_kill_m-0.30"]
                                                 for rd, o in ((eras[0], eras[1]), (eras[1], eras[0]))},
                 "c_ratio_A_over_B": cs[eras[0]] / cs[eras[1]]}
        out["sleeves"][sleeve] = {"eras": info, "c_own": cs, "c_killmon_full": c_km, "cells": cells, "drift": drift}
        C.save("D-SPRT-XREG.json", out)
    out["result"] = "descriptive"
    C.save("D-SPRT-XREG.json", out)
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        r = {"rb": rb1, "run": run}[a]()
        C.log(a, "ok" if r.get("ok", True) else "FAILED")
