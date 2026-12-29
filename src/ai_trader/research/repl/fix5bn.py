"""H-REP-FIX5-BN (primary of block REPL): H-FIX-5 on Binance USDT-M funding-interval shortenings.

Definitions follow H-FIX-5 verbatim (fix.common.detect, N_STAND 3, GRID {60, 120, 240, 480}; confirmed onsets; cap gate
|r_prev| >= 0.002; batch exclusion; payer s = sign(r_tau); P = s x sum r over (tau, tau + 24 h]; D = |r_tau| x 1440 / m_new
= desk.xs.annualise(|r_tau|, m_new / 60) / 36,500; z = ln clip(P / D, 0.01, 100); median z < 0 by the centred day-cluster
bootstrap, B 10,000, seed 20261229), on data/research/relx/binance_funding. Window end T_END = the last settlement every
trading Binance perp has (2026-11-30 16:00 UTC).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name repl_fix5 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.fix5bn
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.fix import common as FC
from ai_trader.research.repl import common as C

GATE = 0.002
BATCH = 10
CAP_BN = 0.02
B = 10_000
T_END = C.ms(2026, 11, 30, 16)          # premise: the last settlement every still-trading perp has
H24 = 24 * C.H1


def clip_log(x: np.ndarray) -> np.ndarray:
    from ai_trader.research.fix.study import clip_log as f

    return f(x)


def window_sum(ts: np.ndarray, r: np.ndarray, t0: int, t1: int) -> tuple[float, int]:
    a = int(np.searchsorted(ts, t0, side="right"))
    b = int(np.searchsorted(ts, t1, side="right"))
    return float(r[a:b].sum()), b - a


def back_switch(ts: np.ndarray, j: int, m_new: int) -> int | None:
    s = FC.spacings(ts)
    k = np.where(s[j + 1:] > m_new)[0]
    return int(ts[j + 1 + k[0]]) if len(k) else None


def events(n_stand: int = FC.N_STAND, t_lo: int | None = None, t_hi: int = T_END) -> pl.DataFrame:
    """All confirmed onsets with the H-FIX-5 metrics; `event` marks gate + batch; full windows only (tau + 24 h <= t_hi)."""
    rows = []
    for sym in C.bn_symbols():
        ts, r = C.bn_funding(sym)
        for e in FC.detect(ts, n_stand):
            if e["j"] is None:
                continue
            i, j, tau = e["i"], e["j"], e["tau"]
            if t_lo is not None and tau < t_lo:
                continue
            row = {"sym": sym, "t_on": e["t_on"], "tau": tau, "m_prev": e["m_prev"], "m_new": e["m_new"], "r_prev": float(r[i - 1]),
                   "r_tau": float(r[j]), "last_ts": int(ts[-1])}
            s_pay = float(np.sign(row["r_tau"]))
            a = abs(row["r_tau"])
            row.update(s=s_pay, F=a * 1440 / e["m_prev"], D=a * 1440 / e["m_new"], F_prev=abs(row["r_prev"]) * 1440 / e["m_prev"])
            for h in (8, 24, 72):
                t1 = tau + h * C.H1
                sm, n = window_sum(ts, r, tau, t1)
                row[f"P{h}"] = s_pay * sm if t1 <= t_hi else float("nan")
                row[f"n{h}"] = n
                row[f"trunc{h}"] = bool(t1 <= t_hi and int(ts[-1]) < t1)
            a0, b0 = int(np.searchsorted(ts, tau, side="right")), int(np.searchsorted(ts, tau + H24, side="right"))
            row["cap_share24"] = float(np.mean(np.abs(r[a0:b0]) >= 0.9 * abs(row["r_prev"]))) if b0 > a0 else float("nan")
            row["max_abs_r24"] = float(np.max(np.abs(r[a0:b0]))) if b0 > a0 else float("nan")
            bs = back_switch(ts, j, e["m_new"])
            row["hours_to_back"] = (bs - tau) / C.H1 if bs is not None else float("nan")
            rows.append(row)
    E = pl.DataFrame(rows, infer_schema_length=None).with_columns((pl.col("t_on") // C.DAY).alias("on_day"))
    E = E.with_columns(pl.len().over(["on_day", "m_prev", "m_new"]).alias("batch_n"))
    E = E.with_columns(((pl.col("r_prev").abs() >= GATE) & (pl.col("batch_n") < BATCH)).alias("event"),
                       (pl.col("r_prev").abs() >= CAP_BN - 1e-4).alias("cap_hit"),
                       pl.when(pl.col("tau") < C.CUT).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"),
                       (pl.col("tau") // C.DAY).alias("day"), (pl.col("tau") >= C.BN_RULE_2025).alias("post_rule"))
    E = E.filter(pl.col("P24").is_not_nan())
    z = clip_log(E["P24"].to_numpy() / E["D"].to_numpy())
    y = clip_log(E["P24"].to_numpy() / E["F"].to_numpy())
    return E.with_columns(pl.Series("z", z), pl.Series("y", y))


def boot(z: np.ndarray, g: np.ndarray, reps: int = B) -> dict:
    from ai_trader.research.fix.study import boot as fb

    return fb(z, g, "median", 0.0, seed=C.SEED, reps=reps)


def test(E: pl.DataFrame, reps: int = B) -> dict:
    out = {}
    for s in ("IS", "HO"):
        d = E.filter(pl.col("seg") == s)
        b = boot(d["z"].to_numpy(), d["day"].to_numpy(), reps)
        cm = C.cluster_mean(d["z"].to_numpy(), d["day"].to_numpy())
        out[s] = {**b, "cluster_t": cm.get("t"), "cluster_mean": cm.get("mean"), "perps": d["sym"].n_unique(),
                  "ratio_median": float(math.exp(b["stat"])) if b.get("stat") is not None else None,
                  "share_P_le_0": float((d["P24"] <= 0).mean()) if d.height else None, "n_trunc": int(d["trunc24"].sum())}
    return out


def descriptives(E: pl.DataFrame) -> dict:
    o = {}
    for s in ("IS", "HO"):
        d = E.filter(pl.col("seg") == s)
        if d.height == 0:
            continue
        q = lambda x, qs=(0.1, 0.25, 0.5, 0.75, 0.9): {str(k): float(np.quantile(x, k)) for k in qs}  # noqa: E731
        o[s] = {"P24_pct_q": {k: 100 * v for k, v in q(d["P24"].to_numpy()).items()}, "D_pct_median": 100 * float(d["D"].median()),
                "F_pct_median": 100 * float(d["F"].median()), "median_y_vs_F": float(d["y"].median()),
                "median_z_8h_scaled": float(np.median(clip_log(d["P8"].to_numpy() / (d["D"].to_numpy() / 3)))),
                "median_z_72h_scaled": float(np.nanmedian(clip_log(d["P72"].to_numpy() / (d["D"].to_numpy() * 3)))) if d["P72"].is_not_nan().any() else None,
                "median_z_rprev": float(np.median(clip_log(d["P24"].to_numpy() / (d["r_prev"].abs().to_numpy() * 1440 / d["m_new"].to_numpy())))),
                "cap_share24_median": float(d["cap_share24"].median()), "max_abs_r24_median": float(d["max_abs_r24"].median()),
                "hours_to_back_q": {str(k): float(np.nanquantile(d["hours_to_back"].to_numpy(), k)) for k in (0.25, 0.5, 0.75)},
                "no_back_switch_share": float(d["hours_to_back"].is_nan().mean()),
                "by_transition": {f"{a}->{b}": {"n": g.height, "median_z": float(g["z"].median())} for (a, b), g in d.group_by(["m_prev", "m_new"])},
                "by_side": {("longs_pay" if k[0] > 0 else "shorts_pay"): {"n": g.height, "median_z": float(g["z"].median())} for k, g in d.group_by(["s"])},
                "cap_hit": {"n": int(d["cap_hit"].sum()), "median_z": float(d.filter("cap_hit")["z"].median()) if d["cap_hit"].any() else None},
                "post_rule_only": {"n": int(d["post_rule"].sum()), "median_z": float(d.filter("post_rule")["z"].median()) if d["post_rule"].any() else None}}
    return o


def run() -> dict:
    from ai_trader.research.repl.repro import gate

    gate(("fix5", "pit"))
    A = events()
    A.write_parquet(C.out("fix5_events_all.parquet"))
    E = A.filter(pl.col("event") & (pl.col("r_tau") != 0))
    n0 = int(A.filter(pl.col("event") & (pl.col("r_tau") == 0)).height)
    res = {"n_events": {s: int((E["seg"] == s).sum()) for s in ("IS", "HO")}, "n_r_tau_zero_dropped": n0, "t_end": T_END,
           "test": test(E), "desc": descriptives(E)}
    # sensitivities (no verdict): cap-hit subset, post-2025-05-02 rule only, N_STAND 1 / 2 / 6
    res["sens"] = {"cap_hit": test(E.filter("cap_hit"), 2000), "post_rule": test(E.filter("post_rule"), 2000)}
    for k in (1, 2, 6):
        Ek = events(k).filter(pl.col("event") & (pl.col("r_tau") != 0))
        res["sens"][f"n_stand_{k}"] = test(Ek, 2000)
    C.save("fix5.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("n_events", "test")}), indent=1, default=str))
