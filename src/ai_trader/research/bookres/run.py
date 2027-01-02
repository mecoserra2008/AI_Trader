"""BOOKRES run (after registration): MEC-LIQ-BOOKRES and MEC-LIQ-PERMIMP on Part A (2026-11-08 .. 12-05) and Part B
(12-06 .. 2027-01-01), all clean holdout, with the frozen design (common.FROZEN) and lines from the same four null families
as the premise (F1 control-vs-control, F2 shifted events, F3 symbol-day bootstrap of the real event rows, F4 labels redrawn
among equal-|r|-bin minutes), widest centred q025 / q975.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name bookres -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookres.run
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np
import polars as pl

from ai_trader.research.bookres import common as C

W = {"F1": 300, "F2": 200, "F4": 300}
B3 = 1000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def evaluate(win: C.Window, cfg: C.Cfg, res: dict, seed: int = C.SEED + 7) -> dict:
    ev = res["events"]
    ws = res["worlds"]
    parts = [p[0] for p in win.parts]
    rng = np.random.default_rng(seed)
    out = {"n_events": ev.height, "n_symbols": ev["symbol"].n_unique() if ev.height else 0,
           "n_event_symbol_days": ev.select("symbol", "day").n_unique() if ev.height else 0,
           "events_by_part": ev.group_by("part").agg(pl.len().alias("n")).sort("part").to_dicts() if ev.height else []}
    for hid, name, fn, sign in (("MEC-LIQ-BOOKRES", "R10", C.delta_R, 1), ("MEC-LIQ-PERMIMP", "P", C.delta_P, -1)):
        st = C.by_part(ev, fn, name, win.parts)
        fam = {}
        for f in ("F1", "F2", "F4"):
            fam[f] = C.stat_from_sums(name, ws[(name, f)].sum(1))
        fam["F3"] = C.cluster_boot(ev, name, B3, rng)
        L = C.lines(fam)
        v = C.verdict(st["pooled"][0], [st[p][0] for p in parts], L["lo"], L["hi"], sign)
        # one-sided bootstrap p (symbol-day, centred) as a diagnostic
        f3 = fam["F3"][np.isfinite(fam["F3"])]
        d = st["pooled"][0]
        p_diag = float(np.mean(f3 >= d)) if sign > 0 else float(np.mean(f3 <= d))
        out[hid] = {"metric": name, "stat": {k: {"value": x[0], "n": x[1]} for k, x in st.items()}, "lines": L,
                    "verdict": v, "p_boot_one_sided": p_diag}
    # arms (never a verdict): delta with a centred symbol-day band
    arms = {}

    def band(df, name):
        b = C.cluster_boot(df, name, 500, rng)
        b = b[np.isfinite(b)]
        return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))] if len(b) > 20 else None

    for name in ("R2", "R5", "R10", "R30", "RS10", "R100", "O10"):
        d, n = C.delta_R(ev, name)
        arms[name] = {"delta": d, "n": n, "band": band(ev, name),
                      "ev_mean": float(np.nanmean(ev[f"{name}_e"].to_numpy())) if n else None,
                      "ctl_mean": float(np.nanmean(ev[f"{name}_c"].to_numpy())) if n else None}
    for name in ("P", "PH"):
        d, n = C.delta_P(ev, name)
        a, b = C.P_PAIRS[name]
        e = ev.drop_nans([f"{a}_e", f"{b}_e", f"{a}_c", f"{b}_c"])
        arms[name] = {"delta": d, "n": n, "band": band(ev, name),
                      "P_ev": float(e[f"{a}_e"].sum() / e[f"{b}_e"].sum()) if e.height else None,
                      "P_ctl": float(e[f"{a}_c"].sum() / e[f"{b}_c"].sum()) if e.height else None}
    d, n = C.delta_R(ev, "ratio")
    arms["ratio_trimmed"] = {"delta": d, "n": n, "band": band(ev, "ratio")}
    d, n = C.delta_R(ev, "absr_R")
    arms["balance_absr_R10pool"] = {"delta": d, "n": n}
    for grp, expr in (("side_long", pl.col("side") == "long"), ("side_short", pl.col("side") == "short"),
                      ("btc_eth", pl.col("symbol").is_in(list(C.MAJORS))), ("rest", ~pl.col("symbol").is_in(list(C.MAJORS)))):
        sub = ev.filter(expr)
        arms[grp] = {"R10": C.delta_R(sub, "R10"), "P": C.delta_P(sub, "P"), "R10_band": band(sub, "R10") if sub.height > 30 else None,
                     "P_band": band(sub, "P") if sub.height > 30 else None}
    out["arms"] = arms
    return out


def main() -> None:
    cfg = C.FROZEN
    pr = json.loads(C.out("premise.json").read_text(encoding="utf-8"))
    if json.loads(json.dumps(asdict(cfg))) != pr["cfg"]:
        raise SystemExit("BOOKRES: common.FROZEN differs from the premise's decided design")
    log("cfg", asdict(cfg))
    res = C.process(C.MAIN, cfg, names=("R10", "P"), W=W, log=log)
    ev = res["events"]
    ev.write_parquet(C.out("events.parquet"))
    o = {"cfg": asdict(cfg), "window": str(C.MAIN), "n_used": res["n_used"], "l0_ms": res["l0_ms"]}
    o.update(evaluate(C.MAIN, cfg, res))
    cov = res["cov"].group_by("part").agg(pl.col("minutes").sum(), pl.col("present").sum(), pl.col("good").sum())
    o["coverage"] = cov.sort("part").to_dicts()
    C.save("res.json", o)
    log(json.dumps(C.jsonable({k: o[k] for k in ("n_events", "MEC-LIQ-BOOKRES", "MEC-LIQ-PERMIMP")}))[:4000])
    log(json.dumps(C.jsonable(o["arms"]))[:4000])


if __name__ == "__main__":
    main()
