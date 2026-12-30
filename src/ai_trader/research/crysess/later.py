"""CRYSESS IP-1 later read TRT-USOPEN-CRY-L (frozen at the premise commit; registered with the block).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name crysess_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crysess.later read [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.crysess.later record <registration commit>

Refuses before 2027-07-06 00:00 UTC, unless the CRYSESS premise passed (RB-1), and when a pinned source, constant or table
changed since the premise (--allow-changed runs anyway and records every changed pin as a deviation).

Universe: premise.json's later_universe (the lake's crypto 1h perps at registration that are by1h coins; pegged tokens and
SPYUSDT out). A refresh of casclong/by1h (data gap 4) is NOT part of this read: a 500-coin read would be a new id.
W1 (predictor) = bar opens [2025-07-01, 2026-12-18) from the frozen by1h tables (data/research/crysess/days.parquet and
halves.parquet, window LW1) with SIGAUD's daily table for the controls (origins whose window ends by 2026-12-18).
W2 (target) = bar opens [2027-01-04, 2027-06-26) from Lake.read_asof('bars', 2027-07-06 01:00 UTC), bybit LAST 1h, bars
opening from 2026-11-01 and closing by 2027-07-06 00:00 UTC, through the same house path (sigaud.data.house_series: 30-day
burn-in from the first bar read, so W2 is past it) and the same labels (NYSE 2027 calendar in common.HOLIDAYS); W2 controls
from vovrep.data.coin_daily_from_bars on the lake bars (turnover as quote volume) with the listing times frozen in the
premise (SIGAUD's daily table), through sigaud.run.half_table.
Units: universe coins with >= 30 full daily origins, positive turnover and age, >= 30 valid open bars and finite g and
controls in each window. Statistic: TRT-USOPEN-CRY's (mean |z| of the bar opening 09:00 ET on NYSE days; partial Spearman of the
W1 / W2 residuals on [b, ln turnover, mean ln s24, ln age]). Supports iff rho >= 0.2 and the coin-bootstrap P*(rho* <= 0.1) <
0.10; contradicts iff the bootstrap 95th percentile and the Fisher ub95 are both below 0.1; inconclusive otherwise and with
fewer than 10 units. Data-failed (run false, inconclusive) if no universe coin has a bar opening on or after 2027-06-25.
One clean_holdout row. Read regardless of the parent's verdict.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.crysess import common as C
from ai_trader.research.crysess import data as D


def _now_ms() -> int:
    from ai_trader.core.time import now

    return int(now().timestamp() * 1000)


def lake_w2(universe: list[str], launch: dict) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """W2 tables from the lake: days / halves (window LW2) and SIGAUD-style daily rows (full origins with a listing time)."""
    from ai_trader.research.sigaud.data import house_series
    from ai_trader.research.vovrep.data import coin_daily_from_bars
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    dd, hh, ff, last = [], [], [], {}
    for s in universe:
        b = lk.read_asof("bars", C.dt(C.L_AS_OF), symbols=[s], start=C.dt(C.L_LAKE_START), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "open", "high", "low", "close", "turnover", "known_ts"])
        if b.height == 0:
            continue
        b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("ts") + C.H1 <= C.L_READ)
        raw = b.select("ts", "open", "high", "low", "close", pl.col("turnover").alias("qv")).sort("ts").unique("ts", keep="last").sort("ts")
        if raw.height == 0:
            continue
        last[s] = int(raw["ts"].max())
        d, h = D.coin_tables(s, house_series(raw), {"LW2": C.L_W2})
        if d.height:
            dd.append(d)
            hh.append(h)
        f = coin_daily_from_bars(raw, s, launch.get(s), C.L_W2[1])
        if f.height:
            ff.append(f)
    info = {"symbols_with_bars": len(last), "max_last_bar": C.iso(max(last.values())) if last else None,
            "data_ok": bool(last and max(last.values()) >= C.L_LAST_BAR)}
    F2 = pl.concat(ff).with_columns(pl.col("age_d").fill_nan(None)).filter(pl.col("full") & pl.col("age_d").is_not_null()) if ff else pl.DataFrame()
    return (pl.concat(dd) if dd else pl.DataFrame(schema=D.DAY_SCHEMA)), (pl.concat(hh) if hh else pl.DataFrame()), F2, info


def read(allow_changed: bool = False) -> dict:
    pr = C.gate()
    if _now_ms() < C.L_READ:
        raise SystemExit("TRT-USOPEN-CRY-L: read on or after 2027-07-06")
    from ai_trader.research.crysess.premise import frozen_pins

    now = frozen_pins()
    changed = sorted(k for k, v in pr["pins"].items() if now.get(k) != v)
    if changed and not allow_changed:
        raise SystemExit(f"TRT-USOPEN-CRY-L: pins changed since the premise: {changed} (--allow-changed records them as deviations)")
    U = list(pr["later_universe"])
    launch = {k: int(v) for k, v in pr["later_launch_ms"].items()}
    Dy, Hv, F = D.load(D.DAYS, pr["days_sha256"]), D.load(D.HALVES_T, pr["halves_sha256"]), D.sigaud_frame()
    Dy, Hv, F = Dy.filter(pl.col("sym").is_in(U)), Hv.filter(pl.col("sym").is_in(U)), F.filter(pl.col("sym").is_in(U))
    D2, H2, F2, info = lake_w2(U, launch)
    out = {"universe_n": len(U), "lake": info, "deviations": changed}
    if not info["data_ok"] or F2.height == 0:
        out |= {"run": False, "verdict": "inconclusive", "reason": "data-failed: no universe coin has a bar opening on or after 2027-06-25"}
        C.save("later_usopen.json", out)
        return out
    a = D.half_stats(Dy, Hv, F, "LW1", *C.L_W1)
    b = D.half_stats(D2, H2, F2, "LW2", *C.L_W2)
    j = a.join(b, on="sym", suffix="_2").filter(
        (pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("n_2") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0) & (pl.col("qv_2") > 0) & (pl.col("age") > 0)
        & (pl.col("age_2") > 0) & (pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_open_2") >= C.MIN_OPENS) & pl.col("g").is_finite() & pl.col("g_2").is_finite()
        & pl.col("b").is_finite() & pl.col("b_2").is_finite() & pl.col("lsig").is_finite() & pl.col("lsig_2").is_finite()).sort("sym")
    t = C.trait_test(j["g"].to_numpy(), D.X_open(j), j["g_2"].to_numpy(), D.X_open(j, "_2"), seed=C.SEED + 5000) if j.height >= 10 else {"rho": None, "n": j.height}
    r = C.rule(t)
    out |= {"run": True, "units": j["sym"].to_list(), "n_units": j.height, "test": t,
            "verdict": "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive"),
            "decisive_p": r["decisive_p"], "decisive_p_analytic": r["decisive_p_analytic"]}
    C.save("later_usopen.json", out)
    return out


def record(reg_commit: str) -> dict:
    x = C.load("later_usopen.json")
    t = x.get("test") or {}
    m = {"registered": reg_commit, "run": x.get("run", False), "n_units": x.get("n_units"), "rho": t.get("rho"), "boot": t.get("boot"),
         "fisher_lb": t.get("fisher_lb"), "fisher_contra": t.get("fisher_contra"), "decisive_p": x.get("decisive_p"),
         "decisive_p_analytic": x.get("decisive_p_analytic"), "deviations": x.get("deviations"), "lake": x.get("lake"), "family": "TRAIT"}
    note = f"CRYSESS TRT-USOPEN-CRY-L clean_holdout: {x['verdict']}; partial {t.get('rho')} on {x.get('n_units')} coins (W1 2025-07 .. 2026-12 by1h vs W2 2027 H1 lake)"
    return C.record("TRT-USOPEN-CRY-L", "clean_holdout", x["verdict"], m, note=note, data="data/research/crysess/later_usopen.json")


if __name__ == "__main__":
    a = sys.argv[1:] or ["read"]
    if a[0] == "read":
        read("--allow-changed" in a)
    elif a[0] == "record":
        record(a[1])
    C.log(a[0], "done")
