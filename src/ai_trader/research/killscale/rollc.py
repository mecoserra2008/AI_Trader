"""D-SPRT-ROLLC: does re-setting the SPRT's c each quarter from the trailing year's trades fix the era transfer?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name killscale --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.rollc run [sleeve]
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.rollc summarise

Quarter starts q = 2021-07-01 .. 2025-07-01 (17; the read window must end by 2026-07-01). For each sleeve and q:
  c_q       the 90th percentile of max(-S) (S = D-KILL-SEQ's statistic, killfut.sprt.sequences, horizon the 1,000th trade) on
            B_CAL m = +0.10 sequences from a DaySampler of the trades entered in [q - 365 d, q) and closed before q (as of q).
  c_exp_q   arm: the same from every trade entered before q and closed before q (expanding).
  read      B_READ sequences at m in {+0.10, 0, -0.30} from a DaySampler of the trades entered in [q, q + 365 d) (the conditions
            that followed; KILLMON's set of trades closed by FORWARD_START). P(kill) = P(max(-S) >= c) for c_q, c_exp_q,
            KILLMON's whole-sample c (249.53 / 206.36) and KILLFUT's era c (160.4 / 315.3, 128.8 / 251.6).
Summaries: P(false kill) and power at -0.30 averaged over the quarters whose read starts in era A (q <= 2023-04) and era B
(q >= 2023-07), the drift of c_q (ratio to four quarters earlier), and c_q against the read window's own 10 % c.
Seeds [SEED, 300, sleeve, quarter, k]; B_CAL = B_READ = 500 (Monte Carlo SE 0.013 at 0.10).
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import seqs as Q

B_CAL = 500
B_READ = 500
READ_M = (0.10, 0.0, -0.30)
YEAR = 365 * C.DAY_MS


def quarters() -> list[datetime]:
    out, y, m = [], 2021, 7
    while (y, m) <= (2025, 7):
        out.append(datetime(y, m, 1, tzinfo=UTC))
        m += 3
        if m > 12:
            m, y = m - 12, y + 1
    return out


def c_of(mx: np.ndarray) -> float:
    return float(np.quantile(np.asarray(mx, np.float32).astype(np.float64), 0.9))


def run_sleeve(sleeve: str, b_cal: int = B_CAL, b_read: int = B_READ, qs: list[datetime] | None = None) -> dict:
    from ai_trader.research.killfut import sprt as KFS
    from ai_trader.research.killmon import cohort as KC

    trades, offs, vals = Q.sleeve_inputs(sleeve)
    si = KC.SLEEVES.index(sleeve)
    qs = quarters() if qs is None else qs
    first_entry = min(t["entry_ms"] for t in trades)
    out = {"sleeve": sleeve, "quarters": {}}
    for qi, q0 in enumerate(qs):
        t0 = time.time()
        a = C.ms(q0)
        row = {}
        Sc, oc, vc, subc = Q.window_sampler(trades, offs, vals, a - YEAR, a, exit_before_ms=a)
        Se, oe, ve, sube = Q.window_sampler(trades, offs, vals, first_entry, a, exit_before_ms=a)
        Sr, orr, vr, subr = Q.window_sampler(trades, offs, vals, a, a + YEAR)
        if Sc is None or Sr is None:
            out["quarters"][q0.date().isoformat()] = {"ok": False}
            continue
        mx, _am, hz, short = KFS.sequences(Sc, oc, vc, 0.10, b_cal, [C.SEED, 300, si, qi, 0])
        row["c_trail"] = c_of(mx)
        row["cal_trades"] = len(subc)
        row["cal_rate"] = Sc.rate
        row["cal_sd_R"] = float(np.std(Sc.r, ddof=1))
        row["cal_median_horizon_days"] = float(np.median(hz))
        mx, _am, hz, short = KFS.sequences(Se, oe, ve, 0.10, b_cal, [C.SEED, 300, si, qi, 9])
        row["c_exp"] = c_of(mx)
        row["exp_trades"] = len(sube)
        row["read_trades"] = len(subr)
        row["read_rate"] = Sr.rate
        row["read_sd_R"] = float(np.std(Sr.r, ddof=1))
        reads = {}
        for k, m in enumerate(READ_M):
            mx, _am, hz, short = KFS.sequences(Sr, orr, vr, m, b_read, [C.SEED, 300, si, qi, 1 + k])
            reads[f"{m:+.2f}"] = mx.astype(np.float64)
            row[f"read_median_horizon_days_{m:+.2f}"] = float(np.median(hz))
        row["c_read_own"] = c_of(reads["+0.10"])
        row["max_negS"] = {k: v.tolist() for k, v in reads.items()}
        row["ok"] = True
        out["quarters"][q0.date().isoformat()] = row
        C.log(f"[rollc] {sleeve} {q0.date()}: c_trail {row['c_trail']:.1f} c_exp {row['c_exp']:.1f} c_read_own {row['c_read_own']:.1f} "
              f"(cal {row['cal_trades']}, read {row['read_trades']}) {time.time() - t0:.0f}s")
        C.save(f"rollc_rows_{sleeve}.json", out)
    return out


def summarise() -> dict:
    from ai_trader.research.killmon import cohort as KC

    xreg = C.load_json(C.R / "killfut" / "D-SPRT-XREG.json")["sleeves"]
    km = C.load_json(C.R / "killfut" / "D-SPRT-XREG_rb1.json")["sleeves"]
    out = {"id": "D-SPRT-ROLLC", "sleeves": {}}
    for sleeve in KC.SLEEVES:
        rows = C.load(f"rollc_rows_{sleeve}.json")["quarters"]
        fixed = {"KILLMON_full": km[sleeve]["c_rebuilt"], "era_A": xreg[sleeve]["c_own"]["A_2020-04..2023-06"], "era_B": xreg[sleeve]["c_own"]["B_2023-07..2026-06"]}
        per_q = {}
        keys = sorted(k for k, v in rows.items() if v.get("ok"))
        for k in keys:
            v = rows[k]
            mx = {m: np.asarray(x) for m, x in v["max_negS"].items()}
            cs = {"c_trail": v["c_trail"], "c_exp": v["c_exp"], **fixed}
            cell = {nm: {f"P_kill_{m}": float(np.mean(mx[m] >= c)) for m in mx} | {"c": c} for nm, c in cs.items()}
            per_q[k] = {"cells": cell, "c_read_own": v["c_read_own"], "c_trail_over_read_own": v["c_trail"] / v["c_read_own"],
                        "cal_trades": v["cal_trades"], "read_trades": v["read_trades"], "cal_rate": v["cal_rate"], "read_rate": v["read_rate"],
                        "cal_sd_R": v["cal_sd_R"], "read_sd_R": v["read_sd_R"]}
        for i, k in enumerate(keys):
            per_q[k]["c_trail_ratio_4q_earlier"] = per_q[k]["cells"]["c_trail"]["c"] / per_q[keys[i - 4]]["cells"]["c_trail"]["c"] if i >= 4 else None
        agg = {}
        for era, sel in (("A", [k for k in keys if k <= "2023-04-01"]), ("B", [k for k in keys if k >= "2023-07-01"]), ("all", keys)):
            agg[era] = {"quarters": len(sel)}
            for nm in ("c_trail", "c_exp", "KILLMON_full", "era_A", "era_B"):
                fk = [per_q[k]["cells"][nm]["P_kill_+0.10"] for k in sel]
                pw = [per_q[k]["cells"][nm]["P_kill_-0.30"] for k in sel]
                z0 = [per_q[k]["cells"][nm]["P_kill_+0.00"] for k in sel]
                agg[era][nm] = {"mean_false_kill": float(np.mean(fk)), "max_false_kill": float(np.max(fk)), "min_false_kill": float(np.min(fk)),
                                "mean_P_kill_0": float(np.mean(z0)), "mean_power_-0.30": float(np.mean(pw)), "min_power_-0.30": float(np.min(pw))}
            agg[era]["mean_abs_log_c_trail_over_read_own"] = float(np.mean([abs(np.log(per_q[k]["c_trail_over_read_own"])) for k in sel]))
        out["sleeves"][sleeve] = {"fixed_c": fixed, "per_quarter": per_q, "by_era": agg,
                                  "c_trail_path": {k: per_q[k]["cells"]["c_trail"]["c"] for k in keys}}
    out["result"] = "descriptive"
    C.save("D-SPRT-ROLLC.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        from ai_trader.research.killmon import cohort as KC

        for s in (sys.argv[2:] or KC.SLEEVES):
            run_sleeve(s)
    elif cmd == "summarise":
        summarise()
